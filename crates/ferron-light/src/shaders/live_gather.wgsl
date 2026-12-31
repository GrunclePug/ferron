// Light from the lamps on what each pixel sees, and one ray to find out from where the rest comes.
// Where it ends, it asks for a cell.
//
// A graphics card does the same for many pixels at a time, and all of them wait for the one that takes longest. So
// this is cut into short steps with lists of the pixels that still need them (Laine and others 2013, "Megakernels
// Considered Harmful"). `gather` starts the rays, and `bounce` follows each of them to the first thing. Where they need
// to know which lamps they see, they leave a question for `ask`. Between those, `go_on` follows them through mirrors
// and glass until they have ended or have another question. Its threads take another ray whenever that happens (Aila and
// Laine 2009). After a few rounds, `rest` does everything for the few rays that aren't done.

// A ray on its way.
struct Flight {
    start: vec3<f32>,
    cone: f32,
    along: vec3<f32>,
    chance: f32,
    left: vec2<u32>,
    // The last surface whose light from lamps was found without this ray: how far away it is, and its guide.
    gone: f32,
    known_by: u32,
    inside: vec2<u32>,
    wide_sky: f32,          // how much of the sky it sees
    is: u32,                // some of the following, the hue from bit 8 on, rolls from bit 16 on, and steps from bit 28 on
}

const ALL_FOUND = 1u;       // that surface has only light from there that counts in no other way
const ALL_BROUGHT = 2u;     // photons have brought what mirrors and glass send there
const FIRE_FOUND = 4u;
const BENT = 8u;            // a mirror or glass changed the way since then
const STEPPED = 16u;
const SHARP_FIRST = 32u;    // it began at something smooth
const FROM_SHINE = 64u;     // it left the shine of what the eye sees, which is rough, and met nothing like it so far
const NO_HUE = 127u;

// A place that a ray has met, and what of the light of lamps to look for there.
struct Asked {
    left: vec2<u32>,        // how much it counts
    across: vec2<f32>,
    thing: u32,
    part: u32,
    along: u32,
    cone: f32,
    inside: u32,
    guide_what: u32,        // the guide, and in the highest two bits what to look for, or WHOLE for nothing
}

const NO_GUIDE = 0x3fffffffu;
const MOST_STEPS = 12u;

@group(2) @binding(16) var<storage, read_write> flights: array<Flight>;
@group(2) @binding(17) var<storage, read_write> questions: array<Asked>;
@group(2) @binding(22) var<storage, read_write> founds: array<Found>;
// The chance of the same for a lamp that a ray has met.
fn met_lamp_chance(guide: u32, spot: Spot, along: vec3<f32>, far: f32) -> f32 {
    let shiner = things[spot.thing].shiner;
    if shiner == NONE {
        return 0.0;
    }
    return shiner_chance(guide, shiner) / shiners[shiner].area * square(far)
        / max(abs(dot(spot.flat, along)), 1e-6);
}

fn weigh(chance: f32, other: f32) -> f32 {
    let a = chance * chance;
    return select(a / (a + other * other), 1.0, other <= 0.0 || a > 1e30);
}

// What to count of the light of lamps: everything that a surface sends on, only its matte part, only its
// shine, or only that of varnish. The parts also find lamps by themselves, unless it is only the matte one.
const WHOLE = 0u;
const BASE = 1u;
const SHINY = 2u;
const COAT = 3u;
// The matte part of a second place, from which the ray that goes on finds lamps, too. Right beside a lamp, a place on it
// that was chosen by chance can be so close that it seems to be thousands of times too bright.
const STEP = 4u;

fn are_hazy(look: Look) -> vec2<bool> {
    return vec2(is_hazy(look), is_coat_hazy(look));
}

// The chance that a ray leaves what the eye sees into a direction, by its matte part or by rough shine: see `leave`.
// `matte` is that of the matte part.
fn chance_together(look: Look, matte: f32, shines: Shines) -> f32 {
    let rough = select(vec2(0.0), look.chances.xw * vec2(shines.shine_chance, shines.coat_chance), are_hazy(look));
    return look.chances.y * matte + rough.x + rough.y;
}

// What of a beam goes on to the eye.
fn worth(look: Look, beam: Beam, guide: u32, part: u32) -> Light {
    if beam.chance <= 0.0 {
        return Light(0.0);
    }
    var light = Light(0.0);
    let is_above = dot(look.flat, beam.along) > 0.0;
    // Where a ray has met something, another one looks for the light that shines through it.
    var guided = 0.0;
    if (part == WHOLE || part == STEP) && is_above {
        guided = guided_chance(guide, dot(look.normal, beam.along), beam.along);
    }
    var together = guided;
    if part != BASE && part != STEP && is_above {
        let shines = shines_of(look, beam.along);
        // If only one of them counts, it was chosen before.
        let chances = select(vec2(1.0), look.chances.xw, part == WHOLE) * vec2(shines.shine_chance, shines.coat_chance);
        together = chance_together(look, guided, shines);
        let others = select(chances, vec2(together), vec2<bool>(part == WHOLE) & are_hazy(look));
        if part != COAT {
            light += shines.shine * weigh(beam.chance, others.x);
        }
        if part != SHINY {
            light += shines.coat * weigh(beam.chance, others.y);
        }
    }
    if part == WHOLE || (part == BASE || part == STEP) && is_above {
        let dull = dull_of(look, beam.along);
        light += dull.light * weigh(beam.chance, select(look.chances.z * dull.chance, together, is_above));
    }
    return light * beam.light;
}

// A beam that was chosen among others, by chances like `much`, the most that it brings in any band. All
// brought `sum` on average.
struct Choice {
    beam: Beam,
    light: Light,
    much: f32,
    sum: f32,
}

// Of a few places on lamps, one, more often a bright one (Talbot and others 2005).
fn choose_beam(look: Look, at: vec3<f32>, guide: u32, part: u32, tries: u32, dice: ptr<function, vec4<u32>>) -> Choice {
    var choice: Choice;
    if world.shiners == 0u {
        return choice;
    }
    let turn = roll(dice).x;
    for (var i = 0u; i < tries; i++) {
        // Places that are spread evenly over all lamps.
        let beam = from_known_lamp(guide, at, (f32(i) + turn) / f32(tries), dice);
        let value = worth(look, beam, guide, part);
        let much = most_of(value);
        choice.sum += much;
        if much > 0.0 && roll(dice).x * choice.sum < much {
            choice.beam = beam;
            choice.light = value;
            choice.much = much;
        }
    }
    choice.sum /= f32(tries);
    return choice;
}

// Beams from a lamp and the Sun to a place, and what each brings if nothing is between. Of a fire, it is the direction
// and how much its light counts.
struct Beams {
    lamp: Beam,
    lamp_light: Light,
    sun: Beam,
    sun_light: Light,
    fire: vec3<f32>,
    fire_share: Light,
}

fn beams_to(look: Look, at: vec3<f32>, guide: u32, part: u32, dice: ptr<function, vec4<u32>>) -> Beams {
    var beams: Beams;
    let choice = choose_beam(look, at, guide, part, tries_for(guide, 6u), dice);
    if choice.much > 0.0 {
        beams.lamp = choice.beam;
        beams.lamp_light = choice.light * (choice.sum / choice.much);
    }
    if world.sun_radius > 0.0 {
        beams.sun = from_hazy_sun(at, roll(dice));
        beams.sun_light = worth(look, beams.sun, guide, part);
    }
    if has_fire() {
        let beam = from_fire(at, roll(dice));
        beams.fire = beam.along;
        beams.fire_share = worth(look, beam, guide, part);
    }
    return beams;
}

// `left` is how much of it the eye gets.
fn light_of(beams: Beams, at: vec3<f32>, flat: vec3<f32>, skin: f32, inside: u32, left: Light, dice: f32) -> Light {
    var light = Light(0.0);
    let counts = stands_for(left * beams.lamp_light, dice);
    if counts > 0.0 {
        light += counts * beams.lamp_light * lets_through(at, flat, skin, vec2(inside, NONE), beams.lamp, SOFT);
    }
    if any(beams.sun_light > vec4(0.0)) {
        light += beams.sun_light * lets_through(at, flat, skin, vec2(inside, NONE), beams.sun, SOFT);
    }
    if HAS_FIRE && any(beams.fire_share > vec4(0.0)) {
        light += beams.fire_share * fire_seen(at, flat, skin, vec2(inside, NONE), beams.fire, SOFT);
    }
    return light;
}

// Light that comes straight from lamps, fire and the Sun to a place that isn't seen itself, with a single ray.
// Shine finds no fire here: only the ray that goes on does. Code to look for it both ways would take 1.6 ms of a
// picture, even if it hardly ever ran.
fn straight_light_there(look: Look, at: vec3<f32>, inside: u32, guide: u32, part: u32, dice: ptr<function, vec4<u32>>) -> Light {
    var choice = choose_beam(look, at, guide, part, tries_for(guide, 3u), dice);
    if world.sun_radius > 0.0 {
        let beam = from_hazy_sun(at, roll(dice));
        let value = worth(look, beam, guide, part);
        let much = most_of(value);
        choice.sum += much;
        if much > 0.0 && roll(dice).x * choice.sum < much {
            choice.beam = beam;
            choice.light = value;
            choice.much = much;
        }
    }
    if has_fire() && part == STEP {
        let beam = spot_in_fire(at, roll(dice));
        let value = worth(look, beam, guide, part);
        let much = most_of(value);
        choice.sum += much;
        if much > 0.0 && roll(dice).x * choice.sum < much {
            choice.beam = beam;
            choice.light = value;
            choice.much = much;
        }
    }
    if choice.much <= 0.0 {
        return Light(0.0);
    }
    return choice.light * (choice.sum / choice.much)
        * lets_through(at, look.flat, look.skin, vec2(inside, NONE), choice.beam, SOFT);
}

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= live.width || id.y >= live.height {
        return;
    }
    let number = id.y * live.width + id.x;
    let pixel = pixels[number];
    if pixel.thing == NONE {
        return;
    }
    let pixel_along = unpack_direction(pixel.along);
    let pixel_left = unpack_light(pixel.left);
    var light = unpack_light(pixel.light);
    var fine = NONE;
    var wide = NONE;
    var lesson = NONE;
    var worth_it = Light(0.0);
    var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 1000u);
    var spot = look_at(Met(0.0, pixel.thing, pixel.part, pixel.across), pixel_along, pixel.cone);
    var look = look_of(spot, -pixel_along);
    let face = kind_of(spot.front, vec2(pixel.inside, NONE));
    if live.caustics != 0u && (look.chances.y > 0.0 || is_hazy(look) || is_coat_hazy(look)) {
        let aside = roll(&dice);
        wide = touch(where_is(spot.thing, beside(spot.at, spot.flat, size_at(spot.at, FINE | WIDE, 0), aside.zw),
            spot.flat, FINE | WIDE | face, 0), 16u);
        if fills_small(wide) {
            fine = touch(where_is(spot.thing, beside(spot.at, spot.flat, size_at(spot.at, FINE, 0), aside.xy),
                spot.flat, FINE | face, 0), 16u);
        }
    }
    var guide = guide_at(spot.thing, beside(spot.at, spot.flat, size_at(spot.at, 0u, GUIDE_LARGER), roll(&dice).xy),
        spot.flat, spot.front);
    let is_deep = goes_under(spot, pixel.cone);
    var first_left = pixel_left;
    if is_deep {
        look = without_base(look);
    }
    // Their rays come last. Otherwise the graphics card would have to keep everything else for as long as they take,
    // and that took longer than the rays (0.7 of 1.8 ms).
    let at = spot.at;
    let flat = spot.flat;
    let skin = spot.skin;
    let beams = beams_to(look, at, guide, WHOLE, &dice);

    var chosen = roll(&dice);
    var is_door = false;
    if is_deep {
        // Light of the base comes from another place nearby.
        let door = walk_under(spot, 8u, &dice);
        let left = pixel_left * door.light * look.lets * (1.0 - spot.metal);
        if any(left > vec4(0.0)) {
            let out = door_of(door.spot);
            let guide_there = guide_at(door.spot.thing, beside(door.spot.at, door.spot.flat,
                size_at(door.spot.at, 0u, GUIDE_LARGER), roll(&dice).xy), door.spot.flat, door.spot.front);
            light += left * light_of(beams_to(out, door.spot.at, guide_there, BASE, &dice), door.spot.at, out.flat,
                out.skin, pixel.inside, left, roll(&dice).x);
            if chosen.x >= 1.0 - look.chances.z {
                is_door = true;
                first_left = left / look.chances.z;
                look = out;
                spot = door.spot;
                guide = guide_there;
                chosen = vec4(0.5, roll(&dice).yzw);
            }
        } else if chosen.x >= 1.0 - look.chances.z {
            first_left = Light(0.0);
        }
    }
    let leaves = leave(look, guide, spot.at, chosen, roll(&dice));
    let lobe = leaves.lobe;
    if lobe.base && guide != NONE {
        lesson = lesson_of(guide, way_of(lobe.along), leaves.chance);
        let first = first_left * lobe.light * sqrt(leaves.chance);
        worth_it = select(Light(0.0), dot(look.normal, lobe.along) / first, first > vec4(1e-6));
    }
    let left = first_left * lobe.light;
    var flight: Flight;
    flight.left = pack_light(left);
    flight.along = lobe.along;
    flight.chance = lobe.chance;
    flight.start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(lobe.along, spot.flat) > 0.0), spot.skin);
    flight.cone = pixel.cone;
    // The ray sees a point of each picture, because the mean of many isn't the light through a coloured window.
    // Only of the sky does it see as much as fits its surface.
    flight.wide_sky = live.spread + spread_for(select(1.0, lobe.rough, lobe.sharp));
    flight.known_by = guide;
    flight.is = NO_HUE << 8u | (dice.w - first_roll()) << 16u | FIRE_FOUND | select(0u, ALL_FOUND, is_door) | select(0u, SHARP_FIRST, lobe.sharp)
        | select(0u, ALL_BROUGHT, lobe.base || lobe.shines && lobe.hazy) | select(0u, FROM_SHINE, lobe.shines && lobe.hazy);
    flight.inside = vec2(pixel.inside, NONE);
    pixels[number].lesson = lesson;
    pixels[number].fine = fine;
    pixels[number].wide = wide;
    pixels[number].worth = pack_light(worth_it);
    if any(left > vec4(0.0)) {
        flights[number] = flight;
        put(0u, number);
    } else {
        founds[number] = NOTHING_FOUND;
    }
    pixels[number].light = pack_light(light + pixel_left * light_of(beams, at, flat, skin, pixel.inside, pixel_left, roll(&dice).x));
}

// A ray that leaves what the eye sees, and the chance of its direction.
struct Leaves {
    lobe: Lobe,
    chance: f32,
}

// Few rays leave by rough shine, so each would stand for many. If one met the holder of a lamp by chance, that was a white dot
// on the wall. But the matte part sends rays there, too, and its guide knows where to look. So a direction counts by the
// chance of all of them together (Veach and Guibas 1995), whichever chose it. Then one of them takes the ray, by how
// much it shows of that direction, because photons bring other light to shine than to the matte part.
fn leave(look: Look, guide: u32, at: vec3<f32>, dice: vec4<f32>, more: vec4<f32>) -> Leaves {
    let hazy = are_hazy(look);
    let shines = dice.x < look.chances.x + look.chances.w;
    let coat = dice.x >= look.chances.x;
    if shines && !select(hazy.x, hazy.y, coat) || !shines && dice.x >= 1.0 - look.chances.z {
        return Leaves(choose_lobe(look, dice), 0.0);
    }
    var lobe: Lobe;
    if !shines {
        lobe.along = aimed_way(guide, at, look.normal, more);
    } else if coat {
        lobe.along = varnish_way(look, dice.yz);
    } else {
        lobe.along = shine_way(look, dice.yzw);
    }
    if dot(lobe.along, look.flat) <= 0.0 {
        return Leaves(lobe, 0.0);
    }
    let parts = shines_of(look, lobe.along);
    let light = array(dull_of(look, lobe.along).light, select(Light(0.0), parts.shine, hazy.x),
        select(Light(0.0), parts.coat, hazy.y));
    let much = vec3(bright(light[0]), bright(light[1]), bright(light[2]));
    let cosine = dot(look.normal, lobe.along);
    let chance = chance_together(look, aimed_chance(guide, at, cosine, lobe.along), parts);
    let all = much.x + much.y + much.z;
    if !(all > 0.0 && chance > 0.0) {
        return Leaves(lobe, 0.0);
    }
    let i = select(0u, 1u, more.w * all >= much.x) + select(0u, 1u, more.w * all >= much.x + much.y && much.z > 0.0);
    lobe.base = i == 0u;
    lobe.shines = i > 0u;
    lobe.coat = i == 2u;
    lobe.hazy = i > 0u;
    lobe.rough = array(1.0, look.rough, sqrt(look.coat.alpha))[i];
    lobe.light = light[i] * (all / much[i] / chance);
    // `worth` counts lamps by this one.
    lobe.chance = chance_together(look, guided_chance(guide, cosine, lobe.along), parts);
    return Leaves(lobe, chance);
}

// `gather` counts its rolls from here.
fn first_roll() -> u32 {
    return (live.seed << 16u) + 1000u;
}

// Whether to follow a ray on after so many steps. What a polished thing shows comes from the first two. The third one only
// adds a little to how bright that is, but in a bar full of bottles, it and all after it took a sixth of the time. So only
// some of those go on, and count for more. For what falls on matte things, that would make sparks.
fn is_followed(left: ptr<function, Light>, steps: u32, sharp_first: bool, dice: ptr<function, vec4<u32>>) -> bool {
    if steps >= MOST_STEPS || all(*left <= vec4(0.0)) {
        return false;
    }
    if steps == LATE && sharp_first {
        *left /= STAYS;
        return roll(dice).x < STAYS;
    }
    return true;
}
const LATE = 2u;
const STAYS = 0.5;

// Follow a ray to the next thing. Returns whether it goes on from there.
fn follow(number: u32, flight: ptr<function, Flight>, asked: ptr<function, Asked>) -> bool {
    let pixel = &founds[number];
    var dice = vec4(number % live.width, number / live.width, live.frame, first_roll() + ((*flight).is >> 16u & 0xfffu));
    var left = unpack_light((*flight).left);
    var along = (*flight).along;
    var start = (*flight).start;
    var chance = (*flight).chance;
    var gone = (*flight).gone;
    var known_by = (*flight).known_by;
    // Mirrors and glass that bend it make this wrong, but then nothing asks for it.
    let known_at = start - gone * along;
    var inside = (*flight).inside;
    var hue = (*flight).is >> 8u & 127u;
    hue = select(hue, NONE, hue == NO_HUE);
    let steps = ((*flight).is >> 28u) + 1u;
    var all_found = ((*flight).is & ALL_FOUND) != 0u;
    var all_brought = ((*flight).is & ALL_BROUGHT) != 0u;
    var fire_found = ((*flight).is & FIRE_FOUND) != 0u;
    var bent = ((*flight).is & BENT) != 0u;
    var stepped = ((*flight).is & STEPPED) != 0u;
    let sharp_first = ((*flight).is & SHARP_FIRST) != 0u;
    var from_shine = ((*flight).is & FROM_SHINE) != 0u;
    (*asked).guide_what = WHOLE;
    // Light that it finds itself on this part of its way.
    var ray = Light(0.0);
    let met = find(start, along, (*flight).cone, live.spread);
    // How much a lamp counts whose chance to be found otherwise is `other`.
    var counts = 1.0;
    if bent {
        counts = select(1.0, 0.0, all_brought);
    } else if all_found {
        counts = 0.0;
    }
    let shares = !bent && !all_found && chance > 0.0;
    if has_haze() {
        let hazy_way = way_in_haze(met, inside, way_out(start, along));
        if counts > 0.0 && has_fire() {
            var rest = left;
            let light = fire_along(start, along, hazy_way, SOFT, &rest);
            if any(light > vec4(0.0)) {
                ray += light * select(1.0, weigh(chance, fire_chance(known_at, along)), shares && fire_found);
            }
        }
        let far = meet_haze(start, along, hazy_way, SOFT, &left, roll(&dice));
        if far >= 0.0 {
            // Haze sends the light elsewhere.
            add_ray(number, ray);
            let known = select(0.0, gone + far, live.caustics != 0u && all_brought && !bent);
            flights[number] = Flight(start + far * along, 0.0, along, smoky, pack_light(left), known, 0u, vec2(0u), 0.0,
                (dice.w - first_roll()) << 16u);
            put(IN_HAZE, number);
            return false;
        }
    }
    if met.distance < 0.0 {
        let end = start + way_out(start, along) * along;
        ray += left * far_light(end, along, (*flight).wide_sky);
        if counts > 0.0 {
            let sun = bright_sun(along);
            if any(sun.light > vec4(0.0)) {
                ray += left * sun.light * sun_passes(end) * haze_lets(end, along, FAR, SOFT)
                    * select(1.0, weigh(chance, sun.chance), shares);
            }
        }
        add_ray(number, ray);
        return false;
    }
    if steps == 1u {
        (*pixel).spot = spot_name(start, met.at);
    }
    let cone = (*flight).cone + live.spread * met.distance;
    (*flight).cone = cone;
    left *= left_of(met, inside);
    gone += met.distance;
    if any(met.glow > vec4(0.0)) && counts > 0.0 {
        let other = met_lamp_chance(known_by, met, along, gone);
        let light = left * met.glow;
        ray += light * select(1.0, weigh(chance, other), shares);
        if shares && !stepped && known_by != NONE {
            // Photons only tell what a lamp sends to a surface, and not how bright its shine is from here. So count this
            // as if all of what the pixel sees of the surface was as bright.
            meet_lamp(known_by, met.thing, PI * bright(light) * square((*flight).cone), roll(&dice).x);
        }
    }
    add_ray(number, ray);
    let what = roll(&dice);
    if what.x < met.clear * (1.0 - met.metal) {
        let way = scatter_clear(met, -along, &hue, QUICK, select((*flight).wide_sky, 1.0, stepped), 0.0, roll(&dice));
        left *= way.light;
        if !(matters[met.matter].thin == 1u && met.rough < MIRROR && dot(way.along, along) > 0.9999) {
            bent = true;
        }
        along = way.along;
        inside = inside_after(met, along, inside);
        let goes_on = is_followed(&left, steps, sharp_first, &dice);
        (*flight).left = pack_light(left);
        (*flight).along = along;
        (*flight).start = off(met.at, met.flat * select(-1.0, 1.0, dot(along, met.flat) > 0.0), met.skin);
        (*flight).gone = gone;
        (*flight).inside = inside;
        (*flight).is = (*flight).is & 0xffu | select(0u, BENT, bent) | min(hue, NO_HUE) << 8u | (dice.w - first_roll()) << 16u | steps << 28u;
        return goes_on;
    }
    var there = look_of(met, -along);
    // Very rough shine is as good as matte for what a matte surface sees. That saves the few rays that shine sends on, of
    // which each would count for many.
    var raise = Light(1.0);
    if all_brought && live.caustics != 0u {
        raise = even_out(&there);
    }
    let bounce = roll(&dice);
    let aside = roll(&dice);
    let shiny = there.chances.x + there.chances.w;
    let shines = bounce.x < shiny;
    // Light that shines through a sheet falls on its other side.
    var sides = there.chances.yz;
    if !shines && sides.x > 0.0 && sides.y > 0.0 {
        sides = sides_by_light(there, met, inside);
    }
    let behind = !shines && what.y * (1.0 - shiny) >= sides.x;
    let may_step = !shines && !stepped && !behind && (*pixel).mirrored_wide == NONE;
    // So close, or in a mirror, the light on a cell isn't the light on this place. Take one more step.
    var steps_on = may_step && (sharp_first || gone < 1.5 * size_at(met.at, 0u, 0));
    var next: Lobe;
    if shines {
        next = choose_lobe(there, bounce);
    }
    // To look for lamps here would only help the few rays that shine sends on, and each of those would bring far too
    // much. Photons have already brought all of this light to where the ray comes from. But on shine, those lose too much
    // of its shape.
    let is_brought = shines && all_brought && !from_shine && live.caustics != 0u;
    let hazy = shines && !next.sharp && !is_brought;

    // Cells that this place needs, in one go for all ways to go on. If each did it on its own, the threads of a graphics
    // card would do one after the other, because rays next to each other go different ways.
    let side = select(met.flat, -met.flat, behind);
    let face = kind_of(met.front != behind, inside);
    var cells_here = vec2(NONE);
    var places: array<Where, 2>;
    var ends = !shines && !steps_on;
    if ends {
        places[0] = where_is(met.thing, met.at, side, face, 0);
        cells_here[0] = touch_on(places[0], 1u);
        // One that few photons have reached is much too dark, or far too bright. So look for the light here instead.
        if may_step && !is_sure(cells_here[0]) {
            steps_on = true;
            ends = false;
        }
    }
    let is_known = live.caustics != 0u && (steps_on || hazy);
    let first_kind = face | select(FINE | WIDE, 0u, ends);
    let other_kind = face | select(0u, FINE, steps_on);
    let wanted_here = vec2(ends || is_known, ends || is_known && steps_on && sharp_first);
    let kinds = vec2(first_kind, other_kind);
    for (var i = 0u; i < 2u; i++) {
        if wanted_here[i] && (i == 0u || ends || fills_small(cells_here.x)) && !(i == 0u && ends) {
            var at = met.at;
            if i == 1u || steps_on {
                at = beside(at, side, size_at(at, kinds[i], 0), select(aside.xy, aside.zw, i == 1u));
            }
            places[i] = where_is(met.thing, at, side, kinds[i], 0);
            cells_here[i] = touch_on(places[i], 16u);
        }
    }
    if steps_on || hazy {
        known_by = guide_at(met.thing, met.at, met.flat, met.front);
    }
    var much: Worth;
    if is_known {
        much = bent_worth(there, cells_here.x, false);
        (*pixel).mirrored_wide = cells_here.x;
    }

    // What of the light of lamps to look for at this place, and how much it counts.
    var asks = WHOLE;
    var part_asked = Light(0.0);
    var is_last = false;
    if shines {
        let own = select(there.chances.x, there.chances.w, next.coat);
        left /= own;
        if !hazy {
            bent = true;
        } else {
            asks = select(SHINY, COAT, next.coat);
            part_asked = left;
            fire_found = false;
            chance = next.chance / own;
            gone = 0.0;
            bent = false;
            all_found = false;
            all_brought = is_known;
            from_shine = false;
            if is_known {
                (*pixel).mirrored = pack_light(left * select(much.shine, much.coat, next.coat));
            }
        }
        left *= own * next.light;
        along = next.along;
        start = off(met.at, met.flat, met.skin);
        (*flight).wide_sky = max((*flight).wide_sky, live.spread + spread_for(next.rough));
    } else if steps_on {
        stepped = true;
        asks = BASE;
        part_asked = left * raise / sides.x;
        along = aimed_way(known_by, met.at, met.normal, roll(&dice));
        let cosine = dot(met.normal, along);
        if is_known {
            (*pixel).mirrored = pack_light(part_asked * much.matte);
            (*pixel).mirrored_fine = cells_here.y;
        }
        if cosine <= 0.0 || dot(along, met.flat) <= 0.0 {
            is_last = true;
        } else {
            let taken_in = lets_from(there, cosine, max(dot(there.coat.normal, along), 0.0)) / there.lets_mean;
            left *= dull(there) * raise / sides.x * taken_in * cosine
                / aimed_chance(known_by, met.at, cosine, along);
            start = off(met.at, met.flat, met.skin);
            gone = 0.0;
            bent = false;
            all_found = false;
            fire_found = true;
            chance = guided_chance(known_by, cosine, along);
            all_brought = is_known;
            from_shine = false;
        }
    } else {
        (*pixel).plain = cells_here.x;
        (*pixel).cell = same_side(places[0], places[1], cells_here);
        var share = left * raise * worth_there(there, cells_here.x) / sides.x;
        if behind {
            share = left * there.through * there.lets / PI / sides.y;
        }
        (*pixel).share = pack_light(share);
        is_last = true;
    }
    if asks != WHOLE {
        *asked = Asked(pack_light(part_asked), met.across, met.thing, met.part, pack_direction((*flight).along), cone,
            inside.x, min(known_by, NO_GUIDE) | asks << 30u);
    }
    let goes_on = !is_last && is_followed(&left, steps, sharp_first, &dice);
    (*flight).left = pack_light(left);
    (*flight).along = along;
    (*flight).start = start;
    (*flight).chance = chance;
    (*flight).gone = gone;
    (*flight).known_by = known_by;
    (*flight).is = select(0u, ALL_FOUND, all_found) | select(0u, ALL_BROUGHT, all_brought)
        | select(0u, FIRE_FOUND, fire_found) | select(0u, BENT, bent) | select(0u, STEPPED, stepped)
        | select(0u, SHARP_FIRST, sharp_first) | select(0u, FROM_SHINE, from_shine) | min(hue, NO_HUE) << 8u | (dice.w - first_roll()) << 16u | steps << 28u;
    return goes_on;
}

// The chances to look for light on this side of a thin sheet, and for that which shines through it. The inside of the shade
// of a lamp is much brighter than its outside, so they follow what is known about both.
fn sides_by_light(look: Look, spot: Spot, inside: vec2<u32>) -> vec2<f32> {
    let here = light_on(seek(where_is(spot.thing, spot.at, spot.flat, kind_of(spot.front, inside), 0)));
    let there = light_on(seek(where_is(spot.thing, spot.at, -spot.flat, kind_of(!spot.front, inside), 0)));
    let bring = vec2(bright(look.dull * here), bright(look.through * look.lets * there));
    let sum = bring.x + bring.y;
    let sides = look.chances.yz;
    return select(sides, mix(sides, (sides.x + sides.y) * bring / sum, 0.9), sum > 0.0);
}

fn add_ray(number: u32, more: Light) {
    if any(more > vec4(0.0)) {
        founds[number].ray = pack_light(unpack_light(founds[number].ray) + more);
    }
}

// Light that comes straight from lamps to a place that a ray has met in this round.
fn answer(number: u32, asked: Asked, round: u32) -> Light {
    var dice = vec4(number % live.width, number / live.width, live.frame, (live.seed << 16u) + 20000u + 64u * round);
    let along = unpack_direction(asked.along);
    let spot = look_at(Met(0.0, asked.thing, asked.part, asked.across), along, asked.cone);
    let look = look_of(spot, -along);
    let by = asked.guide_what & NO_GUIDE;
    let what = asked.guide_what >> 30u;
    return unpack_light(asked.left) * straight_light_there(look, spot.at, asked.inside,
        select(by, NONE, by == NO_GUIDE), select(what, STEP, what == BASE), &dice);
}

fn note_question(number: u32, asked: Asked) {
    questions[number] = asked;
    put(QUESTIONS, number);
}

// A dispatch has at most 65535 groups in each direction. So those for one of each pixel have rows, as in `live.rs`.
const ROW = 1024u;

fn place_in_list(id: vec3<u32>) -> u32 {
    return id.y * ROW * 64u + id.x;
}

// Follow each ray to the first thing.
@compute @workgroup_size(64)
fn bounce(@builtin(global_invocation_id) id: vec3<u32>) {
    let place = place_in_list(id);
    if place >= atomicLoad(&lists[0]) {
        return;
    }
    let number = atomicLoad(&lists[list_start(0u) + place]);
    var flight = flights[number];
    var asked: Asked;
    founds[number] = NOTHING_FOUND;
    if follow(number, &flight, &asked) {
        flights[number] = flight;
        put(1u, number);
    }
    if asked.guide_what >> 30u != WHOLE {
        note_question(number, asked);
    }
}

// Follow rays until they end or ask something. A thread takes the next one whenever that happens.
@compute @workgroup_size(64)
fn go_on() {
    let list = atomicLoad(&lists[ROUND]) & 1u;
    let count = atomicLoad(&lists[list]);
    var number = 0u;
    var flight: Flight;
    var goes_on = false;
    for (var round = 0u; round < ROUNDS; round++) {
        if !goes_on {
            if !take_next(list, count, &number) {
                break;
            }
            flight = flights[number];
        }
        var asked: Asked;
        goes_on = follow(number, &flight, &asked);
        if asked.guide_what >> 30u != WHOLE {
            note_question(number, asked);
            if goes_on {
                flights[number] = flight;
                put(1u - list, number);
                goes_on = false;
            }
        }
    }
}

@compute @workgroup_size(64)
fn ask(@builtin(global_invocation_id) id: vec3<u32>) {
    let place = place_in_list(id);
    if place < atomicLoad(&lists[AT_WORK]) {
        let number = atomicLoad(&lists[list_start(QUESTIONS) + place]);
        add_ray(number, answer(number, questions[number], atomicLoad(&lists[ROUND])));
    }
}

// Where a ray ended in haze, lamps and the Sun send light, and a cell in the air knows what else comes there.
@compute @workgroup_size(64)
fn in_air() {
    if !has_haze() {
        return;
    }
    let count = atomicLoad(&lists[AT_WORK]);
    var number = 0u;
    for (var taken = 0u; taken < count; taken++) {
        if !take_next(IN_HAZE, count, &number) {
            break;
        }
        let flight = flights[number];
        let pixel = &founds[number];
        smoky = flight.chance;
        let at = flight.start;
        let left = unpack_light(flight.left);
        var dice = vec4(number % live.width, number / live.width, live.frame, first_roll() + (flight.is >> 16u & 0xfffu));
        var there: Where;
        for (var bent_too = 0u; bent_too < 2u; bent_too++) {
            var c: u32;
            if bent_too == 0u {
                c = touch_air(at, 0u, roll(&dice).xyz, &there);
            } else {
                c = touch(bent_place(there), 16u);
            }
            let part = left * turned_all(c, flight.along);
            if bent_too == 0u {
                (*pixel).plain = c;
                (*pixel).cell = c;
                (*pixel).share = pack_light(part);
                if !may_be_bent(c) || (*pixel).mirrored_wide != NONE {
                    break;
                }
            } else {
                (*pixel).mirrored_wide = c;
                (*pixel).mirrored = pack_light(part);
            }
        }
        add_ray(number, straight_in_air(at, flight.along, flight.gone, left, &dice));
    }
}

@compute @workgroup_size(1)
fn count_in_air() {
    hand_out(IN_HAZE);
}

// Everything for the few rays that aren't done after the rounds.
@compute @workgroup_size(64)
fn rest() {
    let list = atomicLoad(&lists[ROUND]) & 1u;
    let count = atomicLoad(&lists[list]);
    var number = 0u;
    for (var taken = 0u; taken < count; taken++) {
        if !take_next(list, count, &number) {
            break;
        }
        var flight = flights[number];
        for (var i = 1u; i < MOST_STEPS; i++) {
            var asked: Asked;
            let goes_on = follow(number, &flight, &asked);
            if asked.guide_what >> 30u != WHOLE {
                add_ray(number, answer(number, asked, atomicLoad(&lists[ROUND]) + i));
            }
            if !goes_on {
                break;
            }
        }
    }
}

// Work for `ask`, and then for `go_on` or `rest`.
@compute @workgroup_size(1)
fn count_rays() {
    let old = atomicLoad(&lists[ROUND]) & 1u;
    atomicStore(&lists[old], 0u);
    atomicAdd(&lists[ROUND], 1u);
    share_rays(atomicLoad(&lists[1u - old]));
    let questions = atomicExchange(&lists[QUESTIONS], 0u);
    atomicStore(&lists[AT_WORK], questions);
    let count = (questions + 63u) / 64u;
    groups[9] = min(count, ROW);
    groups[10] = (count + ROW - 1u) / ROW;
    groups[11] = 1u;
}
