// What cells learn from a picture, and the end of those that nobody wants any more.

fn take_light(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&cells[c].light[band], 0u)) * live.unit;
}

fn take_quick(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&cells[c].quick[band], 0u)) * live.unit;
}

fn take_was(c: u32, band: u32) -> f32 {
    return f32(atomicExchange(&cells[c].was[band], 0u)) * live.unit;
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
fn measure(note: Note, at: vec2<f32>, before: f32, dice: ptr<function, vec4<u32>>, found: ptr<function, Spot>) -> f32 {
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
                *found = spot;
            }
        }
    }
    return area;
}

// Light from the sky on a place. Where a ray meets something else, it looks up what falls there.
// `towards` gets its direction.
fn sky_on(spot: Spot, is_wet: bool, dice: ptr<function, vec4<u32>>, towards: ptr<function, vec3<f32>>) -> Light {
    let guide = guide_at(spot.thing, spot.at, spot.flat, spot.front);
    let first = guided_way(guide, spot.flat, roll(dice));
    let cosine = dot(spot.flat, first);
    *towards = first;
    if cosine <= 0.0 {
        return Light(0.0);
    }
    let chance = guided_chance(guide, cosine, first);
    let light = sky_from(off(spot.at, spot.flat, spot.skin), is_wet, first, dice);
    if guide != NONE {
        teach_guide(guide, way_of(first), bright(light) * cosine / sqrt(chance), roll(dice).x);
    }
    return light * cosine / chance * taken(look_of(spot, first));
}

// The same for a place in the air. Returns the light over the chance of its direction.
fn sky_in_air(at: vec3<f32>, dice: ptr<function, vec4<u32>>, along: ptr<function, vec3<f32>>) -> Light {
    let guide = guide_in_air(at);
    *along = guided_way_in_air(guide, roll(dice));
    let chance = guided_chance_in_air(guide, *along);
    let light = sky_from(at, false, *along, dice);
    if guide != NONE {
        teach_guide(guide, way_of(*along), bright(light) / sqrt(chance), roll(dice).x);
    }
    return light / chance;
}

// How often a ray ends at a cell in the air that already knows its light. If all did, thick fog would mostly look at
// itself: whatever a cell got wrong would come back to it from its neighbours, larger each time, and stay as a bright
// patch for hundreds of pictures. Those that go on find the sky instead.
const ENDS = 0.25;

fn sky_from(first_start: vec3<f32>, is_wet: bool, first: vec3<f32>, dice: ptr<function, vec4<u32>>) -> Light {
    var along = first;
    var start = first_start;
    var inside = IN_AIR;
    if is_wet {
        inside = clear_around(start);
    }
    var light = Light(0.0);
    var left = Light(1.0);
    var hue = NONE;
    // Haze turns light many times.
    var turned = 0u;
    for (var i = 0u; i < 6u + min(turned, 40u); i++) {
        let met = find(start, along, 0.0, 0.001);
        if has_haze() {
            let far = meet_haze(start, along, way_in_haze(met, inside, way_out(start, along)), SOFT, &left, roll(dice));
            if far >= 0.0 {
                start += far * along;
                let c = seek_air(start, 0u);
                if world.sun_radius > 0.0 {
                    // Haze shines in the Sun. Photons don't bring this light, because too few of them get through
                    // thick fog.
                    let sun = from_hazy_sun(start, roll(dice));
                    light += left * sun.light * haze_sends(dot(along, sun.along), SOFT)
                        * lets_through(start, sun.along, 0.0, IN_AIR, sun, SOFT);
                }
                if c != NONE && notes[c].sky_shown.x >= 0.0 && roll(dice).x < ENDS {
                    return light + left * notes[c].sky_shown * turned_shown(c, along);
                }
                along = haze_turn(along, SOFT, dice);
                turned++;
                if is_far(start) {
                    return light + left * far_light(start, along, 1.0);
                }
                continue;
            }
        }
        if met.distance < 0.0 {
            return light + left * far_light(start + way_out(start, along) * along, along, 1.0);
        }
        left *= left_of(met, inside);
        let what = roll(dice);
        if what.x < met.clear * (1.0 - met.metal) {
            let way = scatter_clear(met, -along, &hue, QUICK, roll(dice));
            left *= way.light;
            along = way.along;
            inside = inside_after(met, along, inside);
        } else {
            let look = look_of(met, -along);
            let lobe = choose_lobe(look, roll(dice));
            if lobe.base {
                let c = seek_on(where_is(met.thing, met.at, met.flat, kind_of(met.front, inside), 0));
                if c != NONE && notes[c].sky_shown.x >= 0.0 {
                    return light + left * worth_from(look, unpack4x8snorm(notes[c].shown_from.y).xyz)
                        / look.chances.y * notes[c].sky_shown;
                }
            }
            left *= lobe.light;
            along = lobe.along;
        }
        if all(left <= vec4(0.0)) {
            break;
        }
        start = off(met.at, met.flat * select(-1.0, 1.0, dot(along, met.flat) > 0.0), met.skin);
    }
    return light;
}

// After this many probes, the area of a cell is known well.
const ENOUGH_PROBES = 128.0;

// How many pictures light counts for that is from both sides of a wall.
const MIXED = 0.001;

fn shorten(note: ptr<function, Note>, most: f32) {
    if (*note).frames > most {
        let share = most / (*note).frames;
        (*note).frames = most;
        (*note).light *= share;
        (*note).area *= share;
        (*note).hits *= share;
        (*note).heaviest *= share;
        (*note).towards *= share;
        (*note).brought *= share;
    }
    if (*note).rays > most {
        (*note).sky *= most / (*note).rays;
        (*note).rays = most;
    }
}

// Whether this is the part of a cell on a surface that is beyond its lines. It gets them from the other part.
fn is_other_side(code: u32) -> bool {
    return (code & (FINE | TURN)) == TURN && !is_in_air(code);
}

// A cell on a surface looks for walls that go through it when it is new, and after that in every 64th picture.
fn looks_for_walls(c: u32) -> bool {
    let code = notes[c].code;
    return (code & (FINE | TURN)) == 0u && !is_in_air(code)
        && (notes[c].frames == 0.0 || (live.frame + atomicLoad(&cells[c].key)) % 64u == 0u);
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
    note.shown_from = old.shown_from;
    note.moving = -1.0;
    note.shares = lines;
    notes[c] = note;
}

// A list of cells that look for walls, after that of all, so that they look side by side. If they did it in `settle`,
// the others would have to wait for them, because a graphics card does the same for many at a time.
@compute @workgroup_size(64)
fn choose_walls(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&wanted[0]) {
        return;
    }
    let c = atomicLoad(&wanted[1u + id.x]);
    if looks_for_walls(c) {
        if notes[c].frames == 0.0 {
            notes[c].anchor = atomicLoad(&cells[c].anchor);
        }
        let list = (live.buckets + 1u) * SLOTS + 3u;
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
    let list = (live.buckets + 1u) * SLOTS + 3u;
    let number = group.x * AT_ONCE + i / PLACES;
    let is_there = number < atomicLoad(&wanted[list]);
    var c = 0u;
    var shift = vec2(0.0);
    if is_there {
        c = atomicLoad(&wanted[list + 1u + number]);
        var dice = vec4(atomicLoad(&cells[c].key), 35u, live.frame, live.seed << 16u);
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

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&wanted[0]) {
        return;
    }
    let c = atomicLoad(&wanted[1u + id.x]);
    // The place of a cell in the table isn't the same in each run, but its key is.
    let name = atomicLoad(&cells[c].key);
    var dice = vec4(name, 33u, live.frame, live.seed << 16u);
    var note = notes[c];
    var light = vec4(take_light(c, 0u), take_light(c, 1u), take_light(c, 2u), take_light(c, 3u));
    let is_fine = (note.code & FINE) != 0u;
    let in_air = is_in_air(note.code);
    let anchor = atomicExchange(&cells[c].anchor, 0u);
    if in_air && note.frames == 0.0 {
        note.anchor = anchor;
        notes[c].anchor = anchor;
    }
    let shift = vec4<f32>(hash(vec4(name, 5u, 0u, live.seed)) >> vec4(8u)) * 0x1p-24;
    // Whether the photons of this picture didn't know yet that a wall goes through this cell.
    var is_mixed = !in_air && (note.code & (FINE | TURN)) == 0u && cells[c].lines != note.shares;
    let is_new = note.frames == 0.0;

    // One that nobody has asked for, for a while, may be wrong by now.
    shorten(&note, max(live.most - f32(live.frame - note.last), 8.0));
    if live.frame < 24u {
        // Until photons know where to go, single ones bring far too much.
        shorten(&note, 3.0);
    }
    if (live.cut & LAMPS_CHANGED) != 0u {
        // Each photon brought the light that its lamp has now, and what it had before. The part by which
        // that changed is less noisy than either (Schied and others 2018 use this for pictures).
        let was = vec4(take_was(c, 0u), take_was(c, 1u), take_was(c, 2u), take_was(c, 3u));
        if all(was <= vec4(0.0)) {
            shorten(&note, select(1.0, 4.0, all(light <= vec4(0.0))));
        } else if any(abs(light - was) > 0.02 * was) {
            let change = select(Light(1.0), light / was, was > vec4(0.0));
            note.light *= change;
            let whole = all_of(light) / all_of(was);
            note.heaviest *= whole;
            note.towards *= whole;
            note.brought *= whole;
            note.quick_light *= bright(light) / bright(was);
            shorten(&note, 16.0);
        }
    }
    if (live.cut & SKY_CHANGED) != 0u && note.rays > 2.0 {
        note.sky *= 2.0 / note.rays;
        note.rays = 2.0;
    }
    if (live.cut & LAMP_GONE) != 0u {
        shorten(&note, 3.0);
    }
    if !in_air && moves(things[note.thing]) {
        shorten(&note, 8.0);
    }
    let raw_hits = atomicExchange(&cells[c].hits, 0u);
    if (raw_hits & FROM_MOVING) != 0u {
        note.moving = 0.0;
    } else if note.moving >= 0.0 {
        note.moving += 1.0;
    }
    if note.moving >= 0.0 {
        // The rest has to be ready for when that thing stops.
        shorten(&note, 8.0);
        if (live.any_quick & 2u) == 0u || note.moving > 8.0 {
            // It did. What it sent goes on as the light of something at rest.
            note.light += note.quick * note.area;
            note.quick = Light(0.0);
            note.moving = -1.0;
        }
    }

    var spot: Spot;
    spot.distance = -1.0;
    // Places that fill the cell evenly, going on from picture to picture (Roberts 2018). A new cell needs
    // as many as it takes to find some surface a few times: then, light by area is right on average.
    var area = 0.0;
    var found = 0u;
    let fewest = select(select(1u, 2u, note.probes < ENOUGH_PROBES), 8u, is_new);
    let most = select(fewest, 16u, is_new);
    var probes = 0u;
    while probes < fewest || found < 8u && probes < most {
        let turn = f32((u32(note.probes) + probes + name) % 65536u);
        probes++;
        if in_air {
            // How much of the cell sees the place that wanted it.
            let part = fract(shift.xyz + turn * vec3(0.8191725134, 0.6710436067, 0.5497004779));
            let at = (vec3<f32>(note.at) - GRID + part) * size_of(note.code);
            if sees(anchor_of(c), at) {
                area += extent_of(note.code);
                found++;
                spot.at = at;
                spot.distance = 0.0;
            }
            continue;
        }
        let more = measure(note, fract(shift.xy + turn * vec2(0.7548776662, 0.5698402910)), area, &dice, &spot);
        area += more;
        found += u32(more > 0.0);
    }
    if in_air {
        // Doors open.
        note.probes = min(note.probes, ENOUGH_PROBES);
    } else if moves(things[note.thing]) {
        // It may bend.
        note.probes = min(note.probes, 16.0);
    }
    let known = note.area / max(note.frames, MIXED);
    note.probes += f32(probes);
    let found_here = area / f32(probes);
    area = mix(known, found_here, f32(probes) / note.probes);
    var quick = vec4(take_quick(c, 0u), take_quick(c, 1u), take_quick(c, 2u), take_quick(c, 3u));
    is_mixed = is_mixed || in_air && is_new && area < 0.99 * extent_of(note.code);
    if is_mixed {
        // Then their light is that of all of it.
        light *= area / extent_of(note.code);
        quick *= area / extent_of(note.code);
    }

    let is_first = note.frames < 1.0;
    // Did the light change? Compare the last few pictures with all of them.
    let before = bright(note.light) / max(note.area, 1e-20);
    if !is_new && note.area > 0.0 {
        let now = bright(light) * note.frames / note.area;
        note.noise = mix(note.noise, square(now - before), 0.1);
        note.quick_light = mix(note.quick_light, bright(light), 1.0 / 6.0);
        let quick = note.quick_light * note.frames / note.area;
        // Where few photons fall, or a single one brings most of the light, none for a while means nothing.
        let equal = min(all_of(note.light) / max(note.heaviest, 1e-20), note.hits) / note.frames;
        if equal * note.quiet > 8.0 {
            // By chance, that would happen once in 3,000 times.
            shorten(&note, 3.0);
            note.light = Light(0.0);
        } else if note.frames > 12.0 && equal * 11.0 > 16.0
            && abs(quick - before) > 3.0 * sqrt(note.noise / 11.0) + 0.05 * before {
            shorten(&note, 6.0);
            note.light = select(note.light * (quick / before), light * 6.0, before <= 0.0);
            note.heaviest = select(note.heaviest * (quick / before), 0.0, before <= 0.0);
        }
    } else {
        note.quick_light = bright(light);
        note.noise = square(bright(light) / max(area, 1e-20));
    }
    note.light += light;
    note.frames += 1.0;
    note.area = area * note.frames;
    let hits = f32(raw_hits & ~FROM_MOVING);
    note.hits += hits;
    note.quiet = select(note.quiet + 1.0, 0.0, hits > 0.0);
    note.heaviest = max(note.heaviest, bitcast<f32>(atomicExchange(&cells[c].heaviest, 0u)));
    // Light that changes all the time gets a short memory.
    if any(light + quick > vec4(0.0)) {
        note.towards += live.unit * vec3(
            f32(atomicExchange(&cells[c].towards[0], 0)),
            f32(atomicExchange(&cells[c].towards[1], 0)),
            f32(atomicExchange(&cells[c].towards[2], 0)),
        );
        note.brought += all_of(light + quick);
    }
    if live.any_quick != 0u {
        let lux = quick * note.frames / max(note.area, 0.02 * extent_of(note.code) * note.frames);
        // With many photons, one picture says enough.
        note.quick = mix(note.quick, lux, select(max(0.3, hits / (hits + 20.0)), 1.0, is_first));
    } else {
        note.quick = Light(0.0);
    }

    if is_mixed {
        // Better than none in this picture, but it shouldn't count for longer.
        shorten(&note, MIXED);
    }

    if live.sky != 0u && !is_fine && spot.distance >= 0.0 {
        // The place stands for all that was found with it.
        let much = clamp(found_here / area, 0.1, 10.0);
        let rays = select(1u, 4u, is_new);
        for (var i = 0u; i < rays; i++) {
            if in_air {
                var along: vec3<f32>;
                let sky = much * sky_in_air(spot.at, &dice, &along);
                add_from(&note, along, sky, roll(&dice));
                continue;
            }
            var towards: vec3<f32>;
            let light = much * sky_on(spot, (note.code & WET) != 0u, &dice, &towards);
            note.sky += light;
            let lumens = all_of(light) * area / f32(rays);
            note.towards += lumens * towards;
            note.brought += lumens;
        }
        note.rays += much * f32(rays);
    }
    shorten(&note, live.most);

    note.last = live.frame;
    atomicStore(&cells[c].wants, 0u);
    notes[c] = note;
}

// Free the places of cells that nothing has wanted for long.
@compute @workgroup_size(64)
fn sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    let count = (live.buckets + 1u) * SLOTS;
    if c >= count || atomicLoad(&cells[c].key) == 0u {
        return;
    }
    if live.frame - notes[c].last <= atomicLoad(&wanted[count + 2u]) {
        atomicAdd(&wanted[count + 1u], 1u);
        return;
    }
    atomicStore(&cells[c].key, 0u);
    let thing = select(notes[c].thing, NONE, is_in_air(notes[c].code));
    let home = hash_of(Where(notes[c].at, notes[c].code, thing, 0u)).x;
    if home != c / SLOTS * SLOTS {
        atomicSub(&cells[home].away, 1u);
    }
    cells[c].lines = 0u;
    // While the next one at this place gets made, others may look at it already.
    notes[c] = Note();
}

// Let others see the light from the sky and what is in a cell, after all have looked.
@compute @workgroup_size(64)
fn publish(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < atomicLoad(&wanted[0]) {
        let c = atomicLoad(&wanted[1u + id.x]);
        notes[c].sky_shown = select(vec4(-1.0), notes[c].sky / max(notes[c].rays, 1e-20), notes[c].rays > 0.0);
        if !is_in_air(notes[c].code) {
            let mean = select(vec3(0.0), notes[c].towards / max(notes[c].brought, 1e-30), notes[c].brought > 0.0);
            notes[c].shown_from.y = pack4x8snorm(vec4(mean, 0.0));
            cells[c].lines = notes[c].shares;
            return;
        }
        if notes[c].rays > 0.0 {
            show_from(c);
        }
        let is_cut = notes[c].area < 0.99 * extent_of(notes[c].code) * notes[c].frames;
        notes[c].anchor = (notes[c].anchor & ~IS_CUT) | select(0u, IS_CUT, is_cut);
    }
}

@group(0) @binding(12) var<storage, read_write> groups: array<u32>;

// Work for `settle`. If the table gets full, cells that nothing wants leave it sooner.
@compute @workgroup_size(1)
fn count_wanted() {
    let count = (live.buckets + 1u) * SLOTS;
    let load = f32(atomicExchange(&wanted[count + 1u], 0u)) / f32(count);
    atomicStore(&wanted[count + 2u], u32(clamp((0.5 - load) * 480.0, 4.0, 120.0)));
    atomicStore(&wanted[count + 3u], 0u);
    groups[0] = (atomicLoad(&wanted[0]) + 63u) / 64u;
    groups[1] = 1u;
    groups[2] = 1u;
}

// The same for `look_for_walls`.
@compute @workgroup_size(1)
fn count_walls() {
    // Not more than a dispatch may have.
    groups[3] = min((atomicLoad(&wanted[(live.buckets + 1u) * SLOTS + 3u]) + AT_ONCE - 1u) / AT_ONCE, 65535u);
    groups[4] = 1u;
    groups[5] = 1u;
}
