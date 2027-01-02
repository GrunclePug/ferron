// What cells learn from a picture, and the end of those that nobody wants any more.
//
// This is cut into steps, too, so that no cell waits for another that has more to do: `probe` and `probe_new` measure
// how much surface is in each, `look_up` follows rays from there to the sky, and `settle` puts all in the notes.

// What the first steps found out about a cell. In the order of the list of those at work.
struct Find {
    area: f32,          // the mean of the probes
    probes: u32,
    rays: u32,          // to the sky, which are next to each other in `jobs`
    first: u32,
}

// A ray to the sky.
struct Job {
    light: vec4<u32>,   // first the place where it starts, then the light as the bits of f32
    towards: u32,       // by `pack_direction`
    sunny: f32,         // the part of the light that comes from the Sun
    cell: u32,          // and in the highest two bits, which ray of it this is
    pad: u32,
}

@group(2) @binding(19) var<storage, read_write> finds: array<Find>;
@group(2) @binding(20) var<storage, read_write> jobs: array<Job>;

// Where in `wanted` other lists begin with their lengths: cells that look for walls, new ones, only the length of
// `jobs`, and all cells at work.
fn walls_list() -> u32 {
    return (live.buckets + 1u) * SLOTS + 3u;
}

fn new_list() -> u32 {
    return 2u * (live.buckets + 1u) * SLOTS + 4u;
}

fn jobs_count() -> u32 {
    return 3u * (live.buckets + 1u) * SLOTS + 5u;
}

// How many of those have been taken.
fn jobs_taken() -> u32 {
    return 4u * (live.buckets + 1u) * SLOTS + 7u;
}

// How many rays to the sky each new cell gets.
fn rays_for_new() -> u32 {
    return guides_used() + 2u;
}

fn work_list() -> u32 {
    return 3u * (live.buckets + 1u) * SLOTS + 6u;
}

fn take_light(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&catches[c].light[band], 0u)) * unit_of(c);
}

fn take_quick(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&catches[c].quick[band], 0u)) * unit_of(c);
}

fn take_was(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&catches[c].was[band], 0u)) * unit_of(c);
}

// How much of a place counts, from 0 to 1. What is under a carpet or behind a skirting board belongs to the
// same cell as what is next to it, but no light gets there, and no ray sees it.
fn open_part(spot: Spot, size: f32) -> f32 {
    let met = first_met_of(SOLID, off(spot.at, spot.flat, spot.skin), spot.flat, 0.0, size * 4.0);
    if met.distance < 0.0 {
        return 1.0;
    }
    let thing = things[met.placed];
    let i = corners_of(thing, met.part);
    let across = cross(corners[i.y].at - corners[i.x].at, corners[i.z].at - corners[i.x].at);
    let mirrored = dot(thing.x.xyz, cross(thing.y.xyz, thing.z.xyz));
    let cofactors = mat3x3(cross(thing.y.xyz, thing.z.xyz), cross(thing.z.xyz, thing.x.xyz), cross(thing.x.xyz, thing.y.xyz));
    if matters[thing.matter].thin == 1u {
        return 1.0;
    }
    if thing.closed != 0u && dot(across * cofactors, spot.flat) * mirrored > 0.0 {
        // Inside of something.
        return 0.0;
    }
    return min(32.0 * met.distance / size, 1.0);
}

// The surface in a cell, from a ray straight through at a place by chance: on average, what it meets is
// as large as the surface is. Returns the area, and in `found` one of the places, more often where there is
// more of it. `before` is the area that came before this one. In grass and leaves, a ray meets many layers.
fn measure(note: Note, at: vec2<f32>, before: f32, dice: ptr<function, vec4<u32>>, found: ptr<function, vec3<u32>>) -> f32 {
    let thing = things[note.thing];
    let c = columns(thing);
    let u = mat3x3(normalize(c[0]), normalize(c[1]), normalize(c[2]));
    let size = size_of(note.code);
    let side = note.code >> 8u & 7u;
    let axis = side % 3u;
    let is_low = side >= 3u;
    var place = vec3<f32>(note.at) - GRID;
    place[axis] += select(1.0, 0.0, is_low);
    place[(axis + 1u) % 3u] += at.x;
    place[(axis + 2u) % 3u] += at.y;
    let start = vec3(thing.x.w, thing.y.w, thing.z.w) + u * (place * size);
    let down = u[axis] * select(-1.0, 1.0, is_low);
    let across = size * size * abs(dot(u[0], cross(u[1], u[2])));
    var area = 0.0;
    var from_here = 0.0;
    for (var i = 0u; i < 6u; i++) {
        let met = first_met_of(ALL_KINDS, start, down, from_here, size);
        if met.distance < 0.0 {
            break;
        }
        from_here = met.distance + size * 1e-4;
        if met.placed != note.thing {
            continue;
        }
        let spot = look_at(met, down, 0.0);
        if spot.solid <= 0.0 {
            continue;
        }
        let kind = note.code & (FINE | WIDE) | kind_of(spot.front, clear_around(off(spot.at, spot.flat, spot.skin)));
        let there = where_is(note.thing, spot.at, spot.flat, kind, 0);
        if all(there.at == note.at) && there.code == (note.code & ~TURN)
            && is_beyond(note.shares, place_of(there)) == ((note.code & TURN) != 0u) {
            let more = spot.solid * across / max(abs(dot(spot.flat, down)), 0.05) * open_part(spot, size);
            area += more;
            if roll(dice).x * (before + area) < more {
                *found = vec3(bitcast<vec2<u32>>(met.across), met.part);
            }
        }
    }
    return area;
}

fn take_sky(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&catches[c].sky[band], 0u));
}

// A ray to the sky, from a place on a surface or in the air. Where it meets something, it looks up what falls there.
struct Climb {
    start: vec3<f32>,
    along: vec3<f32>,
    inside: vec2<u32>,
    left: Light,
    light: Light,       // that it found on its way
    sunny: f32,         // of which so much comes from the Sun, for all bands together
    hue: u32,
    steps: u32,
    turned: u32,        // how often by haze
    in_air: bool,       // where it began
    in_sun: bool,       // where haze turned it first, if nothing was on the way there
    dice: vec4<u32>,
    // What its light is worth for the place where it began, and for its guide.
    worth: Light,
    lesson: f32,
    guide: u32,
    job: u32,
}

// The part of the rays from the air that go where haze sends most of the light to the eye from.
const AHEAD = 0.5;

// The place on a surface where a ray begins.
fn spot_of(job: Job) -> Spot {
    // The probe that found it came from above.
    let note = &notes[job.cell & 0x3fffffffu];
    let side = (*note).code >> 8u & 7u;
    let down = normalize(columns(things[(*note).thing])[side % 3u]) * select(-1.0, 1.0, side >= 3u);
    return look_at(Met(0.0, (*note).thing, job.light.z, bitcast<vec2<f32>>(job.light.xy)), down, 0.0);
}

fn begin_climb(number: u32) -> Climb {
    let job = jobs[number];
    let c = job.cell & 0x3fffffffu;
    let code = notes[c].code;
    var climb: Climb;
    climb.job = number;
    climb.left = Light(1.0);
    climb.hue = NONE;
    climb.inside = IN_AIR;
    climb.in_air = is_in_air(code);
    var dice = vec4(atomicLoad(&keys[c]), 96u + (job.cell >> 30u), live.frame, live.seed << 16u);
    if climb.in_air {
        climb.start = bitcast<vec3<f32>>(job.light.xyz);
        climb.guide = guide_in_air(climb.start);
        // What comes from behind the cell, as the eye sees it, goes nearly straight on to the eye, and can count 60 times as
        // much as what comes from the side.
        let view = normalize(climb.start - live.eye + vec3(0.0, 0.0, 1e-6));
        let same = 0.9 * select(world.smoke_means.x, world.haze_soft_means.x, world.everywhere != 0u);
        let turn = roll(&dice);
        if turn.x < AHEAD {
            climb.along = turned_a_little(view, same, turn.yz);
        } else {
            climb.along = guided_way_in_air(climb.guide, roll(&dice));
        }
        let chance = mix(guided_chance_in_air(climb.guide, climb.along), haze_lobe(dot(view, climb.along), same, 0.0), AHEAD);
        climb.worth = Light(1.0 / chance);
        climb.lesson = 1.0 / sqrt(chance);
    } else {
        let spot = spot_of(job);
        climb.start = off(spot.at, spot.flat, spot.skin);
        climb.guide = guide_at(spot.thing, spot.at, spot.flat, spot.front);
        climb.along = guided_way(climb.guide, spot.flat, roll(&dice));
        let cosine = dot(spot.flat, climb.along);
        if cosine > 0.0 {
            let chance = guided_chance(climb.guide, cosine, climb.along);
            climb.worth = cosine / chance * taken(look_of(spot, climb.along));
            climb.lesson = cosine / sqrt(chance);
        }
        if (code & WET) != 0u {
            climb.inside = clear_around(climb.start);
        }
    }
    climb.dice = dice;
    jobs[number].towards = pack_direction(climb.along);
    return climb;
}

// The part of the light of a ray that stays in its cell. Others around it get the rest, if it is far more than usual.
fn share_sky(job: Job, light: Light, sunny: f32, dice: ptr<function, vec4<u32>>) -> f32 {
    let c = job.cell & 0x3fffffffu;
    let extent = extent_of(notes[c].code);
    let lumens = all_of(light) * extent;
    if is_in_air(notes[c].code) || !is_heavy(c, lumens, true) {
        return 1.0;
    }
    let spot = spot_of(job);
    let kind = notes[c].code & ~(0x7ffu | TURN);
    var stays = 0.0;
    for (var i = 0u; i < SHARES; i++) {
        let other = cell_for_share(c, i, lumens, true, spot, kind, roll(dice));
        // One that nobody wants doesn't send any rays, so it has nothing to give back.
        if other == c || atomicLoad(&cells[other].wants) == 0u && cells[other].last != live.frame {
            stays += 1.0 / f32(SHARES);
            continue;
        }
        let steps = min(light * extent / f32(SHARES) / unit_of(other), vec4(1e9));
        let turn = roll(dice);
        for (var band = 0u; band < 4u; band++) {
            atomicAdd(&catches[other].sky[band], u32(steps[band] + turn[band]));
        }
        atomicAdd(&catches[other].sky_sunny, u32(all_of(steps) * sunny + roll(dice).x));
    }
    return stays;
}

fn end_climb(climb: ptr<function, Climb>) {
    if (*climb).guide != NONE && (*climb).lesson > 0.0 {
        var dice = (*climb).dice;
        teach_guide((*climb).guide, way_of(unpack_direction(jobs[(*climb).job].towards)), bright((*climb).light) * (*climb).lesson, roll(&dice).x);
    }
    let light = (*climb).light * (*climb).worth;
    let sunny = (*climb).sunny / max(all_of((*climb).light), 1e-30);
    var turn = (*climb).dice ^ vec4(0u, 0x5bd1u, 0u, 0u);
    let stays = share_sky(jobs[(*climb).job], light, sunny, &turn);
    jobs[(*climb).job].light = bitcast<vec4<u32>>(stays * light);
    jobs[(*climb).job].sunny = sunny;
}

// How much light of the Sun haze sends back along a ray, if that is a rare find or not.
//
// Haze sends most light nearly straight on. So a ray that by chance has been turned to look right past the Sun finds 45 times
// as much as others there. In open haze, each ray meets the Sun at every turn, and that is simply what it looks like around
// the Sun. But few rays from a dark hall get out of a window. A single one like that was most of the light that its cell
// knew, and it glowed for a hundred pictures. So for a ray that began in the shade, the Sun is as blurred as if haze had
// turned its light once more, by a lobe with the same mean cosine. From everywhere, that made haze beside a low Sun 15% too
// dark.
fn sends_sun(cosine: f32, is_rare: bool) -> f32 {
    if !is_rare {
        return haze_sends(cosine, SOFT);
    }
    let same = haze_means().x;
    return haze_lobe(cosine, same * same, 0.0);
}

// Add what it finds beyond the world. `left` is what gets from there to its start.
fn see_far(climb: ptr<function, Climb>, left: Light, at: vec3<f32>, along: vec3<f32>, dice: vec4<f32>) {
    let mist = left * mist_light(at, along);
    (*climb).light += left * far_light_wide(at, along, dice) + mist;
    (*climb).sunny += live.sunny * all_of(mist);
}

// How the light of the sky has changed since a cell was settled.
fn since_last(c: u32) -> Since {
    return live.since[clamp(waited(c) + live.frame - cells[c].last, 1u, AGO) - 1u];
}

// Follow it to the next thing, or to where haze turns it. Returns whether it goes on.
fn climb_on(climb: ptr<function, Climb>) -> bool {
    if (*climb).worth.x + (*climb).worth.y + (*climb).worth.z + (*climb).worth.w <= 0.0
        // Haze turns light many times.
        || (*climb).steps >= 6u + min((*climb).turned, 40u) {
        return false;
    }
    (*climb).steps++;
    let start = (*climb).start;
    let along = (*climb).along;
    var left = (*climb).left;
    var dice = (*climb).dice;
    let met = find(start, along, 0.0, 0.001);
    if has_haze() {
        let far = meet_haze(start, along, way_in_haze(met, (*climb).inside, way_out(start, along)), SOFT, &left, roll(&dice));
        if far >= 0.0 {
            let at = start + far * along;
            // It doesn't end at a cell in the air that knows its light already. That saves hardly any time, and whatever a
            // cell got wrong would come back to it from its neighbours.
            let next = haze_turn(along, SOFT, &dice);
            let leaves = is_far(at);
            if leaves {
                see_far(climb, left, at, next, roll(&dice));
            }
            (*climb).start = at;
            (*climb).along = next;
            (*climb).left = left;
            (*climb).turned++;
            if world.sun_radius > 0.0 {
                // Haze shines in the Sun. Photons don't bring this light, because too few of them get through
                // thick fog.
                let sun = from_hazy_sun(at, roll(&dice));
                (*climb).dice = dice;
                let is_first = (*climb).turned == 1u;
                let more = left * sun.light * sends_sun(dot(along, sun.along), !is_first && !(*climb).in_sun)
                    * lets_through(at, sun.along, 0.0, IN_AIR, sun, SOFT);
                if is_first {
                    (*climb).in_sun = (*climb).steps == 1u && all_of(more) > 0.0;
                }
                (*climb).light += more;
                (*climb).sunny += all_of(more);
            } else {
                (*climb).dice = dice;
            }
            return !leaves;
        }
    }
    if met.distance < 0.0 {
        let out = start + way_out(start, along) * along;
        if has_haze() && ((*climb).turned > 0u || (*climb).in_air) {
            see_far(climb, left, out, along, roll(&dice));
        } else {
            (*climb).light += left * far_light(out, along, 1.0);
        }
        return false;
    }
    left *= left_of(met, (*climb).inside);
    let what = roll(&dice);
    var next: vec3<f32>;
    if what.x < met.clear * (1.0 - met.metal) {
        var hue = (*climb).hue;
        let way = scatter_clear(met, -along, &hue, QUICK, 1.0, 0.0, roll(&dice));
        left *= way.light;
        next = way.along;
        (*climb).hue = hue;
        (*climb).inside = inside_after(met, next, (*climb).inside);
    } else {
        let look = look_of(met, -along);
        let lobe = choose_lobe(look, roll(&dice));
        if lobe.base {
            let c = seek_on(where_is(met.thing, met.at, met.flat, kind_of(met.front, (*climb).inside), 0));
            if c != NONE {
                let shown = bitcast<vec4<f32>>(notes[c].sky_shown);
                if shown.x >= 0.0 {
                    // It doesn't know yet how the sky has changed.
                    let since = since_last(c);
                    let sunny = notes[c].sunny.x;
                    let same = left * worth_there(look, c) / look.chances.y * shown;
                    (*climb).light += mix(since.sky, since.sun, sunny) * same;
                    (*climb).sunny += sunny * since.sun * all_of(same);
                    return false;
                }
            }
        }
        left *= lobe.light;
        next = lobe.along;
    }
    (*climb).start = off(met.at, met.flat * select(-1.0, 1.0, dot(next, met.flat) > 0.0), met.skin);
    (*climb).along = next;
    (*climb).left = left;
    (*climb).dice = dice;
    return any(left > vec4(0.0));
}

// How many pictures light counts for that is from both sides of a wall.
const MIXED = 0.001;

// How many photons as heavy as the heaviest one would bring all light that a cell knows.
fn equal_photons_of(note: Note) -> f32 {
    return min(all_of(note.light + note.quick * note.area) / max(note.heaviest, 1e-20), note.hits);
}

// Lumens of a photon that a cell shows as this many times what looks white.
fn bright_photon(note: Note, much: f32) -> f32 {
    return much * 4.0 * PI * live.white * note.area;
}

// How bright the light of a single photon may be in a cell that knows much. On surfaces, others around take their shares of
// it, so what is still that bright has found none. Nobody does that in the air.
fn most_by_one(note: Note) -> f32 {
    return select(0.3, 5.0, is_in_air(note.code));
}

// The part of the light of photons that a cell shows. If one of them brought most of it, all rays that end there would be
// flashes, and a new cell would have its colour: one from the garden made a green patch on a white curtain. So that one
// counts for no more than nobody would notice, unless there are others like it (in the spirit of Zirr and others 2018).
// Dark corners get some of their light that way, though. So it counts where a cell knows more pictures than it remembers
// while anything moves, as long as it isn't a flash.
fn believed(note: Note) -> f32 {
    let all = max(all_of(note.light + note.quick * note.area), 1e-20);
    let most = bright_photon(note, mix(NOT_NOTICED, most_by_one(note), smoothstep(64.0, 128.0, note.frames)));
    return believed_of(all, note.heaviest, note.alike, most);
}

// `heaviest` and `alike` after more light has come, `now` of it by its heaviest photon.
fn with_heaviest(before: vec2<f32>, now: f32) -> vec2<f32> {
    let most = max(before.x, now);
    let parts = vec2(before.x, now) / max(most, 1e-20);
    return vec2(most, before.y * square(parts.x) + square(parts.y));
}

// The part of the light of rays to the sky that a cell shows, by the same rule. Few rays from a wall find a small window. If
// one of the first of a new cell does, it brings most of what the cell knows, and that was a spot on the wall until enough
// others had come. After so many rays, a single one can't do that in the air, and on a surface it may bring a bit more.
//
// Where the eye has just come from elsewhere, all cells are new. Then it would be dark for a second, and nobody can know yet
// how it should look.
const FEW_RAYS = 16.0;
const MANY_RAYS = 48.0;
fn believed_rays_on(note: Note) -> f32 {
    let knows = smoothstep(FEW_RAYS, MANY_RAYS, note.rays);
    let much = mix(NOT_NOTICED, most_by_one(note), knows);
    let part = believed_of(max(all_of(note.sky), 1e-20), note.heaviest_ray, 1.0, much * 4.0 * PI * live.white * note.rays);
    let counts = select(1.0, 1.0 - knows, is_in_air(note.code)) * smoothstep(64.0, 128.0, f32(live.frame - live.arrived));
    return mix(1.0, part, counts);
}

// All light on a cell.
fn light_in(note: Note) -> Light {
    // Where probes hardly met anything, photons did, so there is more than that.
    let least = clamp(2.0 / max(note.probes, 1.0), 0.02, 0.3);
    let area = max(note.area, least * extent_of(note.code) * note.frames);
    return believed(note) * (select(Light(0.0), note.light / area, note.frames > 0.0) + note.quick)
        + believed_rays_on(note) * note.sky / max(note.rays, 1.0);
}

fn shorten(note: ptr<function, Note>, most: f32) {
    if (*note).frames > most {
        let share = most / (*note).frames;
        (*note).frames = most;
        (*note).light *= share;
        (*note).area *= share;
        (*note).hits *= share;
        (*note).heaviest *= share;
        (*note).towards *= share;
        (*note).orders *= share;
        (*note).brought *= share;
    }
    shorten_rays(note, most);
}

fn shorten_rays(note: ptr<function, Note>, most: f32) {
    if (*note).rays > most {
        (*note).sky *= most / (*note).rays;
        (*note).heaviest_ray *= most / (*note).rays;
        (*note).rays = most;
    }
}

// The Sun and the sky are brighter or darker now than when this was settled, so long ago in pictures. If each cell only
// waited for new light, all of them would be late while a cloud goes by, and if they began anew, they would be noisy.
fn follow_the_sky(note: ptr<function, Note>, since: Since) {
    let rays = mix(since.sky, since.sun, (*note).sunny.x);
    (*note).sky *= rays;
    (*note).heaviest_ray *= rays;
    let part = select(0.0, (*note).sunny.x * since.sun / rays, rays > 0.0);
    var stays = since.stays;
    if is_in_air((*note).code) {
        // It also knows where the light comes from. That is somewhere else now.
        stays *= exp(-2.0 * abs(part - (*note).sunny.x));
    }
    (*note).sunny.x = part;
    let left = max(stays, min(4.0 / max((*note).rays, 1.0), 1.0));
    (*note).sky *= left;
    (*note).heaviest_ray *= left;
    (*note).rays *= left;

    if since.photons > 1.25 && (*note).hits < 20.0 * since.photons {
        // It can't be sure how much of its light that is.
        shorten(note, 16.0);
    }
    let photons = 1.0 + (*note).sunny.y * (since.photons - 1.0);
    if photons == 1.0 {
        return;
    }
    (*note).light *= photons;
    (*note).heaviest *= photons;
    (*note).towards *= photons;
    (*note).orders *= photons;
    (*note).brought *= photons;
    (*note).quick_light *= photons;
    (*note).noise *= photons * photons;
    (*note).sunny.y *= select(0.0, since.photons / photons, photons > 0.0);
}

// Whether this is the part of a cell on a surface that is beyond its lines. It gets them from the other part.
fn is_other_side(code: u32) -> bool {
    return (code & (FINE | TURN)) == TURN && !is_in_air(code);
}

// For how many pictures it has rested.
fn waited(c: u32) -> u32 {
    return cells[c].rest / WAITED;
}

// Counts pictures, and begins somewhere else for each cell. All keys are odd.
fn turn_of(c: u32) -> u32 {
    return live.frame + (atomicLoad(&keys[c]) >> 1u);
}

// A cell on a surface looks for walls that go through it when it is new, and after that in every 64th picture.
fn looks_for_walls(c: u32) -> bool {
    let code = notes[c].code;
    return (code & (FINE | TURN)) == 0u && !is_in_air(code)
        && (notes[c].frames == 0.0 || turn_of(c) % 64u == 0u);
}

// It has another shape now. What it knew was from both sides.
fn part_cell(c: u32, lines: u32) {
    let old = notes[c];
    var note = Note();
    note.at = old.at;
    note.code = old.code;
    note.thing = old.thing;
    note.anchor = old.anchor;
    // Others still look at the old ones.
    note.sky_shown = old.sky_shown;
    note.moving = -1.0;
    note.shares = lines;
    notes[c] = note;
}

// Whether the light of the sky or the Sun has changed so much that one could see cells lag that rest. One may be from
// before a cloud came, if nothing wanted it since then.
fn is_late(c: u32) -> bool {
    let since = since_last(c);
    return any(abs(vec3(since.sky, since.sun, since.photons) - 1.0) > vec3(0.01));
}

// Whether a cell can rest in this picture, because one more changes little of what it knows. Its photons wait for the
// next one, so that none gets lost. It is most of the work of `settle` to read and write the notes.
fn rests(c: u32) -> bool {
    let rest = cells[c].rest;
    let most = rest & 3u;
    if rest / WAITED >= most || turn_of(c) % (most + 1u) == 0u || live.cut != 0u || is_late(c) {
        return false;
    }
    return (rest & IS_BEYOND) == 0u || atomicLoad(&cells[c].anchor) == cells[c].lines;
}

// Whether light that moves or flickers is so much of all light here that one could see it lag. Hardly any place is
// without a single photon from the ripples of a pool.
fn is_quick(note: Note) -> bool {
    return note.quick_mean > 0.02 * bright(light_in(note));
}

// For how many pictures in a row. All that a cell knows is from many, and from the picture before one that rests.
fn may_rest(note: Note) -> u32 {
    if note.frames < 8.0 || note.probes < 32.0 || is_quick(note)
        || !is_in_air(note.code) && moves(things[note.thing]) {
        return 0u;
    }
    // The next power of two is the period.
    return select(1u, 3u, note.frames >= 32.0) | select(0u, IS_BEYOND, is_other_side(note.code));
}

// Whether one more photon as heavy as the heaviest one would change little, compared with what it knows or what looks
// white.
fn is_sure_of(note: Note) -> bool {
    let share = note.area / max(extent_of(note.code) * note.frames, 1e-20);
    return share > 0.1 && share * note.probes >= 4.0
        && (equal_photons_of(note) >= TRUSTED || note.frames >= 16.0 && note.heaviest < bright_photon(note, 0.3));
}

// A list of cells at work, and one of those that look for walls, so that they look side by side. If they did it in
// `settle`, the others would have to wait for them, because a graphics card does the same for many at a time.
@compute @workgroup_size(64)
fn choose(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&wanted[0]) {
        return;
    }
    let c = atomicLoad(&wanted[1u + id.x]);
    if rests(c) {
        cells[c].rest += WAITED;
        atomicStore(&cells[c].wants, 0u);
        atomicStore(&cells[c].anchor, 0u);
        cells[c].last = live.frame;
        return;
    }
    let work = work_list();
    atomicStore(&wanted[work + 1u + atomicAdd(&wanted[work], 1u)], c);
    if looks_for_walls(c) {
        if notes[c].frames == 0.0 {
            notes[c].anchor = atomicLoad(&cells[c].anchor);
        }
        let list = walls_list();
        atomicStore(&wanted[list + 1u + atomicAdd(&wanted[list], 1u)], c);
    } else if is_other_side(notes[c].code) {
        let lines = atomicLoad(&cells[c].anchor);
        if lines != notes[c].shares {
            part_cell(c, lines);
        }
    }
}

// So many cells at a time, with a thread for each place. If one thread went from place to place, a graphics card would
// mostly wait for the slowest one.
const AT_ONCE = 4u;
var<workgroup> found: array<array<u32, PLACES>, AT_ONCE>;

@compute @workgroup_size(48)
fn look_for_walls(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let list = walls_list();
    let number = group.x * AT_ONCE + i / PLACES;
    let is_there = number < atomicLoad(&wanted[list]);
    var c = 0u;
    var shift = vec2(0.0);
    if is_there {
        c = atomicLoad(&wanted[list + 1u + number]);
        var dice = vec4(atomicLoad(&keys[c]), 35u, live.frame, live.seed << 16u);
        shift = roll(&dice).xy;
        found[i / PLACES][i % PLACES] = line_at(c, part_of(i % PLACES, shift));
    }
    workgroupBarrier();
    if is_there && i % PLACES == 0u {
        let old = notes[c].shares;
        let lines = lines_from(found[i / PLACES], old, shift);
        if lines != old {
            part_cell(c, lines);
        }
    }
}

// A probe of a cell, and in `found` a place there: of a surface what `look_at` needs, or else the bits of the place in
// the air. `before` is the area that came before this one.
fn probe_at(c: u32, i: u32, before: f32, dice: ptr<function, vec4<u32>>, found: ptr<function, vec3<u32>>) -> f32 {
    let note = notes[c];
    let name = atomicLoad(&keys[c]);
    // Places that fill the cell evenly, going on from picture to picture (Roberts 2018).
    let shift = vec4<f32>(hash(vec4(name, 5u, 0u, live.seed)) >> vec4(8u)) * 0x1p-24;
    var next = u32(note.probes) + i;
    if is_in_air(note.code) || moves(things[note.thing]) {
        // Here `probes` stops, because the cell has to notice changes, and it would always be the same place. So pictures
        // count. The first one has the places before it, so that none comes twice. If a picture has two, the other one
        // goes on somewhere else.
        let pictures = turn_of(c) / ((cells[c].rest & 3u) + 1u);
        next = pictures + select(4099u * i, 65536u - i, note.frames == 0.0);
    }
    let turn = f32((name + next) % 65536u);
    if is_in_air(note.code) {
        // How much of the cell sees the place that wanted it.
        let part = fract(shift.xyz + turn * vec3(0.8191725134, 0.6710436067, 0.5497004779));
        let at = (vec3<f32>(note.at) + part) * size_of(note.code) - SHIFTED;
        // Photons bring nothing to places without haze, nor to those outside of the ball around everything.
        if distance(at, live.middle) > live.radius || !may_have_haze(at) || !sees(anchor_of(c), at) {
            return 0.0;
        }
        *found = bitcast<vec3<u32>>(at);
        return extent_of(note.code);
    }
    return measure(note, fract(shift.xy + turn * vec2(0.7548776662, 0.5698402910)), before, dice, found);
}

fn looks_up(c: u32) -> bool {
    return live.sky != 0u && (notes[c].code & FINE) == 0u;
}

// Where a new cell in the air belongs to: the place that wanted it. The large one for light that glass and mirrors
// bring together gets that of the other one at its place, so that they are on the same side of a wall.
fn first_anchor(c: u32) -> u32 {
    if (notes[c].code & WIDE) != 0u {
        let other = seek(plain_place(air_of(c)));
        if other != NONE {
            return select(atomicLoad(&cells[other].anchor), notes[other].anchor & ~IS_CUT, notes[other].frames > 0.0);
        }
    }
    return atomicLoad(&cells[c].anchor);
}

// After this many probes, the area of a cell is known well.
const ENOUGH_PROBES = 128.0;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&wanted[work_list()]) {
        return;
    }
    let c = atomicLoad(&wanted[work_list() + 1u + id.x]);
    if notes[c].frames == 0.0 {
        if is_in_air(notes[c].code) {
            notes[c].anchor = first_anchor(c);
        }
        let list = new_list();
        atomicStore(&wanted[list + 1u + atomicAdd(&wanted[list], 1u)], id.x);
        return;
    }
    // The place of a cell in the table isn't the same in each run, but its key is.
    var dice = vec4(atomicLoad(&keys[c]), 33u, live.frame, live.seed << 16u);
    let count = select(1u, 2u, notes[c].probes < ENOUGH_PROBES);
    var area = 0.0;
    var found = vec3(0u);
    for (var i = 0u; i < count; i++) {
        area += probe_at(c, i, area, &dice, &found);
    }
    var find = Find(area / f32(count), count, 0u, 0u);
    if area > 0.0 && looks_up(c) {
        // One for each picture.
        let rays = 1u + waited(c);
        let first = atomicAdd(&wanted[jobs_count()], rays);
        if first + rays <= arrayLength(&jobs) {
            for (var ray = 0u; ray < rays; ray++) {
                jobs[first + ray] = Job(vec4(found, 0u), 0u, 0.0, c | ray << 30u, 0u);
            }
            find.rays = rays;
            find.first = first;
        }
    }
    finds[id.x] = find;
}

// What a new cell takes over from others counts as so many pictures: from the larger one that was there before it, or from
// a smaller one or one next to it, which know less about its place.
const FROM_LARGER = 32.0;
const FROM_OTHERS = 8.0;

// A cell of the same kind for a place in this one, by so many powers of two larger. `at` is the place in metres along the
// axes of the thing or the world, and `step` goes to other cells of that size.
fn cell_like(c: u32, at: vec3<f32>, larger: i32, step: vec3<i32>) -> u32 {
    let note = &notes[c];
    let in_air = is_in_air((*note).code);
    // Without the bit for the other side of a wall.
    let kind = (*note).code & ~(0xffu | select(TURN, 0x100u, in_air));
    let code = kind | u32(i32((*note).code & 0xffu) + larger);
    let place = select(at / size_of(code) + GRID, (at + SHIFTED) / size_of(code), in_air);
    let there = Where(vec3<i32>(floor(place)) + step, code, (*note).thing, anchor_bits(place));
    if !in_air {
        return seek_on(there);
    }
    // Where a wall goes through it, the part on this side.
    for (var turn = 0u; turn < 2u; turn++) {
        let other = seek(Where(there.at, code | turn << 8u, NONE, there.anchor));
        if other == NONE || !is_cut(other) || sees(at, anchor_of(other)) {
            return other;
        }
    }
    return NONE;
}

fn knows_enough(c: u32) -> bool {
    return c != NONE && notes[c].frames >= 4.0 && notes[c].area > 0.0 && live.frame - cells[c].last < 8u;
}

// While the eye comes closer, smaller cells take the place of larger ones all the time. If each began with nothing, a few
// rays and photons would say how bright it is, and fog would be full of spots that come and go. So a new cell begins with
// what others know. `settle` does the rest, and until then `frames` is below 0, so that no other one takes this for more.
fn take_over(c: u32) {
    if is_other_side(notes[c].code) {
        // It doesn't know a place on its side.
        return;
    }
    let at = anchor_of(c);
    var from_there = NONE;
    // The larger one, a smaller one, and in the air those next to it.
    let others = select(2u, 8u, is_in_air(notes[c].code));
    for (var i = 0u; i < others; i++) {
        var step = vec3(0);
        if i > 1u {
            step[i % 3u] = select(-1, 1, i > 4u);
        }
        from_there = cell_like(c, at, select(select(0, -1, i == 1u), 1, i == 0u), step);
        if knows_enough(from_there) {
            break;
        }
        from_there = NONE;
    }
    if from_there == NONE {
        return;
    }
    let is_larger = (notes[from_there].code & 0xffu) > (notes[c].code & 0xffu);
    var note = notes[from_there];
    shorten(&note, select(FROM_OTHERS, FROM_LARGER, is_larger));
    let own = &notes[c];
    note.at = (*own).at;
    note.code = (*own).code;
    note.anchor = (*own).anchor;
    if !is_in_air(note.code) {
        note.shares = (*own).shares;
    }
    note.probes = 0.0;
    note.quiet = 0.0;
    note.area /= note.frames;
    note.frames = -note.frames;
    notes[c] = note;
    cells[c].last = cells[from_there].last - waited(from_there);
}

// A new cell needs so many probes to find some surface: then, light by area is right on average. Each has its thread.
const PROBES = 16u;
const RAYS = 4u;
const MOST_JOBS = 1048576u;     // `JOBS` in `live.rs`
var<workgroup> areas: array<array<f32, PROBES>, 4>;
var<workgroup> places: array<array<vec3<u32>, PROBES>, 4>;
// Groups in a row, because in the first picture there are more than one may have.
const ROW = 1024u;

@compute @workgroup_size(64)
fn probe_new(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let list = new_list();
    let own = i / PROBES;
    let number = (group.y * ROW + group.x) * 4u + own;
    let is_there = number < atomicLoad(&wanted[list]);
    var w = 0u;
    var c = 0u;
    var dice = vec4(0u);
    if is_there {
        w = atomicLoad(&wanted[list + 1u + number]);
        c = atomicLoad(&wanted[work_list() + 1u + w]);
        dice = vec4(atomicLoad(&keys[c]), 64u + i % PROBES, live.frame, live.seed << 16u);
        var found = vec3(0u);
        areas[own][i % PROBES] = probe_at(c, i % PROBES, 0.0, &dice, &found);
        places[own][i % PROBES] = found;
    }
    workgroupBarrier();
    if !is_there || i % PROBES != 0u {
        return;
    }
    var area = 0.0;
    for (var j = 0u; j < PROBES; j++) {
        area += areas[own][j];
    }
    if area > 0.0 {
        take_over(c);
    }
    var find = Find(area / f32(PROBES), PROBES, 0u, 0u);
    let rays = atomicLoad(&wanted[rays_for_new()]);
    if area > 0.0 && looks_up(c) && rays > 0u {
        let first = atomicAdd(&wanted[jobs_count()], rays);
        if first + rays <= arrayLength(&jobs) {
            for (var ray = 0u; ray < rays; ray++) {
                // More often where there is more of it.
                var left = area * roll(&dice).x;
                var j = 0u;
                for (; j < PROBES - 1u; j++) {
                    if left < areas[own][j] && areas[own][j] > 0.0 {
                        break;
                    }
                    left -= areas[own][j];
                }
                if areas[own][j] <= 0.0 {
                    // Rounding has left it behind the last one.
                    for (j = 0u; j < PROBES - 1u; j++) {
                        if areas[own][j] > 0.0 {
                            break;
                        }
                    }
                }
                jobs[first + ray] = Job(vec4(places[own][j], 0u), 0u, 0.0, c | ray << 30u, 0u);
            }
            find.rays = rays;
            find.first = first;
        }
    }
    finds[w] = find;
}

// Follow rays to the sky. A thread takes the next one whenever one ends, because in haze some have a long way.
@compute @workgroup_size(64)
fn look_up() {
    let count = min(atomicLoad(&wanted[jobs_count()]), arrayLength(&jobs));
    var climb: Climb;
    var goes_on = false;
    for (var round = 0u; round < ROUNDS; round++) {
        if !goes_on {
            let number = atomicAdd(&wanted[jobs_taken()], 1u);
            if number >= count {
                break;
            }
            climb = begin_climb(number);
        }
        goes_on = climb_on(&climb);
        if !goes_on {
            end_climb(&climb);
        }
    }
}

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&wanted[work_list()]) {
        return;
    }
    let c = atomicLoad(&wanted[work_list() + 1u + id.x]);
    var dice = vec4(atomicLoad(&keys[c]), 34u, live.frame, live.seed << 16u);
    let find = finds[id.x];
    var note = notes[c];
    var light = vec4(take_light(c, 0u), take_light(c, 1u), take_light(c, 2u), take_light(c, 3u));
    let in_air = is_in_air(note.code);
    atomicStore(&cells[c].anchor, 0u);
    // From another cell, for the surface or the air that is in this one.
    let took_over = note.frames < 0.0;
    if took_over {
        let part = find.area / note.area;
        note.frames = -note.frames;
        note.light *= part;
        note.towards *= part;
        note.orders *= part;
        note.brought *= part;
        note.hits *= part;
        note.heaviest *= part;
        note.quick_light *= part;
        note.noise /= max(part, 1e-3);
        note.area = find.area * note.frames;
    }
    // So many bring their light.
    let pictures = 1.0 + f32(waited(c));
    // Whether the photons of this picture didn't know yet that a wall goes through this cell.
    var is_mixed = !in_air && (note.code & (FINE | TURN)) == 0u && cells[c].lines != note.shares;
    let is_new = note.frames == 0.0;
    follow_the_sky(&note, since_last(c));

    // One that nobody has asked for, for a while, may be wrong by now.
    shorten(&note, max(live.most - f32(live.frame - cells[c].last), 8.0));
    if live.frame < 24u {
        // Until photons know where to go, single ones bring far too much.
        shorten(&note, 3.0);
    }
    if (live.cut & LAMPS_CHANGED) != 0u {
        // Each photon brought the light that its lamp has now, and what it had before. The part by which that changed is
        // less noisy than either (Schied and others 2018 use this for pictures).
        let was = vec4(take_was(c, 0u), take_was(c, 1u), take_was(c, 2u), take_was(c, 3u));
        if all(light + was <= vec4(0.0)) {
            shorten(&note, 4.0);
        } else if any(abs(light - was) > 0.02 * was) {
            let old = all_of(note.light);
            let photon = 1.0 / max(equal_photons_of(note), 1e-6);
            // But in one picture, all photons here may be from the lamp that changed, while others light this place, too.
            // Then they were less before than what usually comes. The rest is what a few others would bring, and didn't
            // change. Light that vanishes can't do as much harm as light that wasn't there.
            let more = all_of(light) > all_of(was);
            let same = clamp(old / max(note.frames, 1.0) - all_of(was), 0.0, select(1.0, 4.0, more) * photon * old);
            let whole = (all_of(light) + same) / max(all_of(was) + same, 1e-20);
            // Bands of which nothing came change as the others do.
            let usual = photon * note.light;
            note.light *= (light + whole * usual) / max(was + usual, vec4(1e-20));
            note.heaviest *= whole;
            note.towards *= whole;
            note.orders *= whole;
            note.brought *= whole;
            note.quick_light *= whole;
            // If there is much more light now, it hardly knows that.
            shorten(&note, clamp(16.0 / max(whole, 1e-3), 1.0, 16.0));
        }
    }
    if (live.cut & SKY_CHANGED) != 0u {
        shorten_rays(&note, 2.0);
    }
    if (live.cut & LAMP_GONE) != 0u {
        shorten(&note, 3.0);
    }
    if !in_air && moves(things[note.thing]) {
        shorten(&note, 8.0);
    }
    let raw_hits = atomicExchange(&catches[c].hits, 0u);
    if (raw_hits & FROM_MOVING) != 0u {
        note.moving = 0.0;
    } else if note.moving >= 0.0 {
        note.moving += pictures;
    }
    if note.moving >= 0.0 {
        if is_quick(note) {
            // The rest has to be ready for when that thing stops.
            shorten(&note, 8.0);
        }
        if (live.any_quick & 2u) == 0u || note.moving > 8.0 {
            // It did. What it sent goes on as the light of something at rest.
            note.light += note.quick * note.area;
            note.quick = Light(0.0);
            note.moving = -1.0;
        }
    }

    if in_air {
        // Doors open.
        note.probes = min(note.probes, ENOUGH_PROBES);
    } else if moves(things[note.thing]) {
        // It may bend.
        note.probes = min(note.probes, 16.0);
    }
    let known = note.area / max(note.frames, MIXED);
    note.probes += f32(find.probes);
    let area = mix(known, find.area, f32(find.probes) / note.probes);
    var quick = vec4(take_quick(c, 0u), take_quick(c, 1u), take_quick(c, 2u), take_quick(c, 3u));
    is_mixed = is_mixed || in_air && (is_new || took_over) && area < 0.99 * extent_of(note.code);
    // Then their light is that of all of it.
    var part = select(1.0, area / extent_of(note.code), is_mixed);
    light *= part;
    quick *= part;
    var hits = f32(raw_hits & ~FROM_MOVING);
    var heaviest = part * bitcast<f32>(atomicExchange(&catches[c].heaviest, 0u));
    if is_mixed && took_over {
        // What it knows from before is better.
        is_mixed = false;
        part = 0.0;
        hits = 0.0;
        heaviest = 0.0;
        light = note.light / note.frames * pictures;
        quick = note.quick * area * pictures;
    }
    // Small cells have a large one that says it.
    if (note.code & (FINE | WIDE)) != FINE {
        let equal = min(all_of(note.light + light + quick) / max(max(note.heaviest, heaviest), 1e-20), note.hits + hits);
        let shown = at_once(equal / (note.frames + pictures));
        light += (1.0 - shown) * quick;
        quick *= shown;
    }

    let is_first = note.frames < 1.0;
    // Did the light change? Compare the last few pictures with all of them.
    let before = bright(note.light) / max(note.area, 1e-20);
    if !is_new && note.area > 0.0 {
        let now = bright(light) / pictures * note.frames / note.area;
        note.noise = mix(note.noise, pictures * square(now - before), 0.1 * pictures);
        note.quick_light = mix(note.quick_light, bright(light) / pictures, pictures / 6.0);
        let quick = note.quick_light * note.frames / note.area;
        // Where few photons fall, or a single one brings most of the light, none for a while means nothing.
        let all = all_of(note.light + note.quick * note.area);
        let equal = min(all / max(note.heaviest, 1e-20), note.hits) / note.frames;
        if equal * note.quiet > 8.0 {
            // By chance, that would happen once in 3,000 times.
            shorten(&note, 3.0);
            note.light = Light(0.0);
        } else if note.frames > 12.0 && equal * 11.0 > 16.0
            && abs(quick - before) > 3.0 * sqrt(note.noise / 11.0) + 0.05 * before {
            shorten(&note, 6.0);
            note.light = select(note.light * (quick / before), light * 6.0 / pictures, before <= 0.0);
            note.heaviest = select(note.heaviest * (quick / before), 0.0, before <= 0.0);
        }
    } else {
        note.quick_light = bright(light) / pictures;
        note.noise = square(bright(light) / pictures / max(area, 1e-20));
    }
    if (live.cut & LAMPS_CHANGED) == 0u {
        // What waited is from up to three pictures ago, and the Sun shines more or less now.
        var sunlight = part * take_was(c, 0u);
        var then = 1.0;
        let late = min(waited(c), 3u);
        for (var i = 0u; i < late; i++) {
            then += 1.0 / max(live.since[i].photons, 1e-6);
        }
        let brighter = (1.0 + f32(late)) / then;
        let sunny = min(sunlight / max(all_of(light), 1e-20), 1.0);
        light *= 1.0 + sunny * (brighter - 1.0);
        sunlight *= brighter;
        note.sunny.y = clamp((note.sunny.y * all_of(note.light) + sunlight) / max(all_of(note.light + light), 1e-20), 0.0, 1.0);
    }
    note.light += light;
    note.frames += pictures;
    note.area = area * note.frames;
    note.hits += hits;
    note.quiet = select(note.quiet + pictures, 0.0, hits > 0.0);
    let heavy = with_heaviest(vec2(note.heaviest, note.alike), heaviest);
    note.heaviest = heavy.x;
    note.alike = heavy.y;
    // Also when their light is rounded to nothing. What stays here would go to the next cell at this place.
    if raw_hits != 0u {
        note.towards += part * unit_of(c) * vec3(
            f32(atomicExchange(&catches[c].towards[0], 0)),
            f32(atomicExchange(&catches[c].towards[1], 0)),
            f32(atomicExchange(&catches[c].towards[2], 0)),
        );
        note.orders += part * unit_of(c)
            * vec2(f32(atomicExchange(&catches[c].orders[0], 0)), f32(atomicExchange(&catches[c].orders[1], 0)));
        note.brought += all_of(light + quick);
    }
    // Light that changes all the time gets a short memory.
    if live.any_quick != 0u {
        let lux = quick / pictures * note.frames / max(note.area, 0.02 * extent_of(note.code) * note.frames);
        // With many photons, one picture says enough.
        note.quick = mix(note.quick, lux, select(max(0.3, hits / (hits + 20.0)), 1.0, is_first));
        note.quick_mean = mix(note.quick_mean, bright(lux), select(pictures / 32.0, 1.0, is_first));
    } else {
        note.quick = Light(0.0);
        note.quick_mean = 0.0;
    }

    if is_mixed {
        // Better than none in this picture, but it shouldn't count for longer.
        shorten(&note, MIXED);
    }

    // How often probes find any surface. There are rays only when they do.
    let finds = 1.0 - pow(1.0 - min(area / extent_of(note.code), 1.0), f32(find.probes));
    if find.rays > 0u {
        // The place stands for all that was found with it.
        let much = clamp(find.area / area, 0.1, 10.0);
        // But no ray says more than another one because there is little surface in the cell. While the eye comes closer, new
        // cells begin with a small part of theirs, and one ray counted as much as ten others.
        let counts = much * finds;
        for (var i = 0u; i < find.rays; i++) {
            let job = jobs[find.first + i];
            let sky = counts * bitcast<vec4<f32>>(job.light);
            let towards = unpack_direction(job.towards);
            note.heaviest_ray = max(note.heaviest_ray, all_of(sky));
            note.sunny.x = mix(note.sunny.x, job.sunny, all_of(sky) / max(all_of(note.sky + sky), 1e-20));
            if in_air {
                add_from(&note, towards, sky, roll(&dice));
                continue;
            }
            note.sky += sky;
            let lumens = all_of(sky) / finds * area * pictures / f32(find.rays);
            note.towards += lumens * towards;
            note.brought += lumens;
        }
        note.rays += counts * f32(find.rays);
    }
    if !in_air {
        // What rays of other cells brought.
        let unit = unit_of(c) / extent_of(note.code);
        let sky = unit * vec4(take_sky(c, 0u), take_sky(c, 1u), take_sky(c, 2u), take_sky(c, 3u));
        let sunny = unit * f32(atomicExchange(&catches[c].sky_sunny, 0u));
        note.sky += sky;
        let share = all_of(sky) / max(all_of(note.sky), 1e-20);
        note.sunny.x = clamp(mix(note.sunny.x, sunny / max(all_of(sky), 1e-20), share), 0.0, 1.0);
    }
    shorten(&note, live.most);
    // So they are from as many pictures as the photons, if that is enough of them.
    shorten_rays(&note, max(live.most * finds, MANY_RAYS));

    if in_air {
        let is_cut = note.area < 0.99 * extent_of(note.code) * note.frames;
        note.anchor = (note.anchor & ~IS_CUT) | select(0u, IS_CUT, is_cut);
    } else {
        // Rays from other cells may look at this from the next picture on.
        note.sky_shown = bitcast<vec4<u32>>(select(vec4(-1.0), note.sky / max(note.rays, 1e-20), note.rays > 0.0));
        cells[c].lines = note.shares;
    }
    let mean = select(vec3(0.0), note.towards / max(note.brought, 1e-30), note.brought > 0.0);
    cells[c].mean = pack4x8snorm(vec4(select(mean, normalize(mean), in_air && any(mean != vec3(0.0))), 0.0));
    cells[c].last = live.frame;
    cells[c].rest = may_rest(note) | select(0u, IS_SOUND, note.area > 0.3 * extent_of(note.code) * note.frames)
        | select(0u, IS_SURE, is_sure_of(note));
    cells[c].light = pack_light(light_in(note));
    catches[c].usual = (bright(note.light) + bright(note.quick) * note.area) / max(note.frames, 0.001);
    catches[c].unit = unit_for(note.code, catches[c].usual);
    atomicStore(&cells[c].wants, 0u);
    notes[c] = note;
}

// Before lamps change, cells take the light that waits from the old ones.
@compute @workgroup_size(64)
fn flush(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&wanted[0]) {
        return;
    }
    let c = atomicLoad(&wanted[1u + id.x]);
    if waited(c) == 0u {
        return;
    }
    let note = &notes[c];
    let light = vec4(take_light(c, 0u), take_light(c, 1u), take_light(c, 2u), take_light(c, 3u));
    let quick = vec4(take_quick(c, 0u), take_quick(c, 1u), take_quick(c, 2u), take_quick(c, 3u));
    let more = f32(waited(c));
    let hits = f32(atomicExchange(&catches[c].hits, 0u) & ~FROM_MOVING);
    let sunlight = (*note).sunny.y * all_of((*note).light) + take_was(c, 0u);
    (*note).light += light;
    (*note).sunny.y = clamp(sunlight / max(all_of((*note).light), 1e-20), 0.0, 1.0);
    (*note).area *= ((*note).frames + more) / (*note).frames;
    (*note).frames += more;
    (*note).hits += hits;
    (*note).quiet = select((*note).quiet + more, 0.0, hits > 0.0);
    let heavy = with_heaviest(vec2((*note).heaviest, (*note).alike), bitcast<f32>(atomicExchange(&catches[c].heaviest, 0u)));
    (*note).heaviest = heavy.x;
    (*note).alike = heavy.y;
    (*note).towards += unit_of(c) * vec3(
        f32(atomicExchange(&catches[c].towards[0], 0)),
        f32(atomicExchange(&catches[c].towards[1], 0)),
        f32(atomicExchange(&catches[c].towards[2], 0)),
    );
    (*note).orders += unit_of(c)
        * vec2(f32(atomicExchange(&catches[c].orders[0], 0)), f32(atomicExchange(&catches[c].orders[1], 0)));
    (*note).brought += all_of(light + quick);
    cells[c].rest %= WAITED;
}

// Free the places of cells that nothing has wanted for long.
@compute @workgroup_size(64)
fn sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    let count = (live.buckets + 1u) * SLOTS;
    if c >= count || atomicLoad(&keys[c]) == 0u {
        return;
    }
    if live.frame - cells[c].last <= atomicLoad(&wanted[count + 2u]) {
        atomicAdd(&wanted[count + 1u], 1u);
        return;
    }
    atomicStore(&keys[c], 0u);
    let home = hash_of(Where(notes[c].at, notes[c].code, notes[c].thing, 0u)).x;
    if home != c / SLOTS * SLOTS {
        atomicSub(&keys[away_from(home)], 1u);
    }
    let has_light = waited(c) != 0u;
    cells[c].lines = 0u;
    cells[c].light = vec2(0u);
    cells[c].mean = 0u;
    cells[c].rest = 0u;
    catches[c].usual = 0.0;
    catches[c].unit = 0.0;
    if has_light {
        for (var i = 0u; i < 4u; i++) {
            atomicStore(&catches[c].light[i], 0u);
            atomicStore(&catches[c].quick[i], 0u);
            atomicStore(&catches[c].was[i], 0u);
            atomicStore(&catches[c].sky[i], 0u);
            atomicStore(&catches[c].towards[i % 3u], 0);
            atomicStore(&catches[c].orders[i % 2u], 0);
        }
        atomicStore(&catches[c].hits, 0u);
        atomicStore(&catches[c].heaviest, 0u);
        atomicStore(&catches[c].sky_sunny, 0u);
    }
    // While the next one at this place gets made, others may look at it already.
    notes[c] = Note();
}

@group(2) @binding(12) var<storage, read_write> groups: array<u32>;

// Work for `choose`. If the table gets full, cells that nothing wants leave it sooner.
@compute @workgroup_size(1)
fn count_wanted() {
    let count = (live.buckets + 1u) * SLOTS;
    let load = f32(atomicExchange(&wanted[count + 1u], 0u)) / f32(count);
    atomicStore(&wanted[count + 2u], u32(clamp((0.5 - load) * 480.0, 4.0, 120.0)));
    let guided = f32(atomicExchange(&wanted[guides_used()], 0u)) / f32(GUIDES);
    atomicStore(&wanted[guides_used() + 1u], u32(clamp((0.75 - guided) * 240.0, 4.0, 60.0)));
    atomicStore(&wanted[walls_list()], 0u);
    atomicStore(&wanted[new_list()], 0u);
    atomicStore(&wanted[jobs_count()], 0u);
    atomicStore(&wanted[jobs_taken()], 0u);
    atomicStore(&wanted[work_list()], 0u);
    groups[0] = (atomicLoad(&wanted[0]) + 63u) / 64u;
    groups[1] = 1u;
    groups[2] = 1u;
}

// The same for `look_for_walls` and `settle`.
@compute @workgroup_size(1)
fn count_walls() {
    groups[0] = (atomicLoad(&wanted[work_list()]) + 63u) / 64u;
    // Not more than a dispatch may have.
    groups[3] = min((atomicLoad(&wanted[walls_list()]) + AT_ONCE - 1u) / AT_ONCE, 65535u);
    groups[4] = 1u;
    groups[5] = 1u;
}

// For `probe_new`.
@compute @workgroup_size(1)
fn count_new() {
    let new_ones = atomicLoad(&wanted[new_list()]);
    // If there isn't room for all rays, each gets fewer. Otherwise the last ones would get none, which are others in
    // each run.
    let room = min((live.buckets + 1u) * SLOTS, MOST_JOBS);
    let left = room - min(atomicLoad(&wanted[jobs_count()]), room);
    atomicStore(&wanted[rays_for_new()], min(left / max(new_ones, 1u), RAYS));
    let count = (new_ones + 3u) / 4u;
    groups[3] = min(count, ROW);
    groups[4] = (count + ROW - 1u) / ROW;
}

// And for `look_up`.
@compute @workgroup_size(1)
fn count_jobs() {
    // Two for each thread, which are enough at a time.
    groups[3] = min((atomicLoad(&wanted[jobs_count()]) + 127u) / 128u, 65535u);
    groups[4] = 1u;
}
