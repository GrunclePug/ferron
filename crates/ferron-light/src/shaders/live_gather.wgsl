// Light from the lamps on what each pixel sees, and one ray to find out from where the rest comes.
// Where it ends, it asks for a cell.

// Light from a place on some lamp. `chance` is over directions.
fn from_known_lamp(guide: u32, at: vec3<f32>, turn: f32, dice: ptr<function, vec4<u32>>) -> Beam {
    let first = roll(dice);
    let second = roll(dice);
    let shiner = choose_shiner(guide, vec2(turn, first.x));
    if shiner == NONE {
        return Beam();
    }
    return from_shiner(shiner, shiner_chance(guide, shiner), at, vec2(first.w, second.x), second.yz);
}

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

// What to count of the light of lamps: everything that a surface sends on, only its matte part, or only
// its shine. The parts also find lamps by themselves, unless it is only the matte one.
const WHOLE = 0u;
const BASE = 1u;
const SHINE = 2u;

// What of a beam goes on to the eye.
fn worth(look: Look, beam: Beam, guide: u32, part: u32) -> Light {
    if beam.chance <= 0.0 {
        return Light(0.0);
    }
    let parts = parts_of(look, beam.along);
    if part == BASE {
        return parts.matte * beam.light;
    }
    if part == SHINE {
        return parts.shine * beam.light * weigh(beam.chance, parts.shine_chance);
    }
    var base = look.chances.z * parts.matte_chance;
    if dot(look.flat, beam.along) > 0.0 {
        base = look.chances.y * guided_chance(guide, dot(look.normal, beam.along), beam.along);
    }
    return beam.light * (parts.matte * weigh(beam.chance, base)
        + parts.shine * weigh(beam.chance, look.chances.x * parts.shine_chance));
}

// A beam that was chosen among others, by chances like `much`, the most that it brings in any band. All
// brought `sum` on average.
struct Choice {
    beam: Beam,
    light: Light,
    much: f32,
    sum: f32,
}

fn most_of(light: Light) -> f32 {
    return max(max(light.x, light.y), max(light.z, light.w));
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

// Light that comes straight from lamps and the Sun.
fn straight_light(look: Look, at: vec3<f32>, inside: u32, guide: u32, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    let choice = choose_beam(look, at, guide, WHOLE, 6u, dice);
    if choice.much > 0.0 {
        light += choice.light * (choice.sum / choice.much) * lets_through(at, look.flat, look.skin, vec2(inside, NONE), choice.beam);
    }
    if world.sun_radius > 0.0 {
        let beam = from_sun(roll(dice).xy);
        let value = worth(look, beam, guide, WHOLE);
        if any(value > vec4(0.0)) {
            light += value * lets_through(at, look.flat, look.skin, vec2(inside, NONE), beam);
        }
    }
    return light;
}

// The same for a place that isn't seen itself, with a single ray.
fn straight_light_there(look: Look, at: vec3<f32>, inside: u32, guide: u32, part: u32, dice: ptr<function, vec4<u32>>) -> Light {
    var choice = choose_beam(look, at, guide, part, 3u, dice);
    if world.sun_radius > 0.0 {
        let beam = from_sun(roll(dice).xy);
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
    return choice.light * (choice.sum / choice.much) * lets_through(at, look.flat, look.skin, vec2(inside, NONE), choice.beam);
}

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= live.width || id.y >= live.height {
        return;
    }
    let number = id.y * live.width + id.x;
    var pixel = pixels[number];
    if pixel.thing == NONE {
        return;
    }
    var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 1000u);
    let spot = look_at(Met(0.0, pixel.thing, pixel.part, pixel.across), pixel.along, pixel.cone);
    let look = look_of(spot, -pixel.along);
    let face = kind_of(spot.front, vec2(pixel.inside, NONE));
    if live.caustics != 0u && (look.chances.y > 0.0 || is_hazy(look)) {
        let here = where_is(spot.thing, spot.at, spot.flat, FINE | face, 0);
        pixel.fine = touch(where_is(spot.thing, beside(spot.at, spot.flat, here.code, roll(&dice).xy),
            spot.flat, FINE | face, 0), 16u);
        let around = where_is(spot.thing, spot.at, spot.flat, FINE | WIDE | face, 0);
        pixel.wide = touch(where_is(spot.thing, beside(spot.at, spot.flat, around.code, roll(&dice).xy),
            spot.flat, FINE | WIDE | face, 0), 16u);
    }
    let wide = where_is(spot.thing, spot.at, spot.flat, face, GUIDE_LARGER);
    let guide = guide_at(spot.thing, beside(spot.at, spot.flat, wide.code, roll(&dice).xy), spot.flat, spot.front);
    pixel.light += pixel.left * straight_light(look, spot.at, pixel.inside, guide, &dice);

    var lobe = choose_lobe(look, spot.rough, roll(&dice));
    if lobe.base && guide != NONE {
        lobe.along = guided_way(guide, spot.normal, roll(&dice));
        let cosine = dot(spot.normal, lobe.along);
        let chance = guided_chance(guide, cosine, lobe.along);
        lobe.chance = look.chances.y * chance;
        lobe.light = Light(0.0);
        if dot(lobe.along, spot.flat) > 0.0 && cosine > 0.0 {
            lobe.light = parts_of(look, lobe.along).matte / lobe.chance;
            pixel.lesson = guide * WAYS + way_of(lobe.along);
            let first = pixel.left * lobe.light * sqrt(chance);
            pixel.worth = select(Light(0.0), cosine / first, first > vec4(1e-6));
        }
    }
    var left = pixel.left * lobe.light;
    var along = lobe.along;
    var chance = lobe.chance;
    var start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0), spot.skin);
    var cone = pixel.cone;
    var spread = live.spread + spread_for(select(1.0, spot.rough, lobe.sharp));
    // The last surface whose light from lamps was found without this ray: its guide, how far away it is,
    // whether only that light counts, and whether photons have brought what mirrors and glass send there.
    var known_by = guide;
    var gone = 0.0;
    var all_found = false;
    var all_brought = lobe.base || lobe.shines && is_hazy(look);
    // Whether a mirror or glass changed the way since then.
    var bent = false;
    var stepped = false;
    var hue = NONE;
    var inside = vec2(pixel.inside, NONE);
    for (var i = 0u; i < 12u; i++) {
        if all(left <= vec4(0.0)) {
            break;
        }
        let met = find(start, along, cone, spread);
        // How much a lamp counts whose chance to be found otherwise is `other`.
        var counts = 1.0;
        if bent {
            counts = select(1.0, 0.0, all_brought);
        } else if all_found {
            counts = 0.0;
        }
        let shares = !bent && !all_found && chance > 0.0;
        if met.distance < 0.0 {
            pixel.ray += left * sky_light(along);
            if world.sun_radius > 0.0 && counts > 0.0 && dot(along, world.sun_towards) > cos(world.sun_radius) {
                let share = sun_share();
                pixel.ray += left * world.sun / share * select(1.0, weigh(chance, 1.0 / share), shares);
            }
            break;
        }
        cone += spread * met.distance;
        left *= left_of(met, inside);
        gone += met.distance;
        if any(met.glow > vec4(0.0)) && counts > 0.0 {
            let other = met_lamp_chance(known_by, met, along, gone);
            pixel.ray += left * met.glow * select(1.0, weigh(chance, other), shares);
        }
        let what = roll(&dice);
        if what.x < met.clear * (1.0 - met.metal) {
            let way = scatter_clear(met, -along, &hue, QUICK, roll(&dice));
            left *= way.light;
            if !(matters[met.matter].thin == 1u && met.rough < MIRROR && dot(way.along, along) > 0.9999) {
                bent = true;
            }
            along = way.along;
            inside = inside_after(met, along, inside);
            start = off(met.at, met.flat * select(-1.0, 1.0, dot(along, met.flat) > 0.0), met.skin);
            continue;
        }
        let there = look_of(met, -along);
        let bounce = roll(&dice);
        let is_shine = bounce.x < there.chances.x;
        // Light that shines through a sheet falls on its other side.
        let keep = 1.0 - there.chances.x;
        let behind = what.y * keep >= there.chances.y;
        let face_there = kind_of(met.front != behind, inside);
        let side = select(met.flat, -met.flat, behind);
        let here = where_is(met.thing, met.at, side, face_there, 0);
        let around = where_is(met.thing, met.at, met.flat, FINE | WIDE | kind_of(met.front, inside), 0);
        // What of the light of lamps to look for at this place, and how much it counts.
        var asks = WHOLE;
        var part_asked = Light(0.0);
        var is_last = false;
        if is_shine {
            left /= there.chances.x;
            let next = choose_lobe(there, met.rough, bounce);
            if next.sharp {
                bent = true;
            } else {
                known_by = guide_at(met.thing, met.at, met.flat, met.front);
                asks = SHINE;
                part_asked = left;
                chance = next.chance / there.chances.x;
                gone = 0.0;
                bent = false;
                all_found = false;
                all_brought = false;
                if live.caustics != 0u {
                    if pixel.mirrored_wide != NONE {
                        // The second one like this on the way counts as even.
                        pixel.share = left * there.kept / PI;
                        pixel.plain = touch(where_is(met.thing, met.at, met.flat, kind_of(met.front, inside), 0), 16u);
                        pixel.cell = pixel.plain;
                        is_last = true;
                    } else {
                        pixel.mirrored_wide = touch(around, 16u);
                        pixel.mirrored = left * bent_worth(there, pixel.mirrored_wide).shine;
                        all_brought = true;
                    }
                }
            }
            left *= there.chances.x * next.light;
            along = next.along;
            start = off(met.at, met.flat, met.skin);
            spread = max(spread, live.spread + spread_for(met.rough));
        } else if !stepped && !behind && pixel.mirrored_wide == NONE
            && (lobe.sharp || gone < 1.5 * size_of(here.code)) {
            // So close, or in a mirror, the light on a cell isn't the light on this place. Take one more
            // step.
            stepped = true;
            known_by = guide_at(met.thing, met.at, met.flat, met.front);
            asks = BASE;
            part_asked = left / there.chances.y;
            along = guided_way(known_by, met.normal, roll(&dice));
            let cosine = dot(met.normal, along);
            if cosine <= 0.0 || dot(along, met.flat) <= 0.0 {
                is_last = true;
            } else {
                left *= dull(there) / there.chances.y * taken(look_of(met, along)) * cosine
                    / guided_chance(known_by, cosine, along);
                start = off(met.at, met.flat, met.skin);
                gone = 0.0;
                bent = false;
                all_found = true;
                all_brought = false;
                if live.caustics != 0u {
                    pixel.mirrored_wide = touch(where_is(met.thing,
                        beside(met.at, met.flat, around.code, roll(&dice).xy), met.flat, FINE | WIDE | face_there, 0), 16u);
                    pixel.mirrored = part_asked * bent_worth(there, pixel.mirrored_wide).matte;
                    if lobe.sharp {
                        let fine = where_is(met.thing, met.at, met.flat, FINE | face_there, 0);
                        pixel.mirrored_fine = touch(where_is(met.thing,
                            beside(met.at, met.flat, fine.code, roll(&dice).xy), met.flat, FINE | face_there, 0), 16u);
                    }
                    all_brought = true;
                }
            }
        } else {
            pixel.plain = touch(here, 1u);
            pixel.share = left * worth_there(there, pixel.plain) / there.chances.y;
            if behind {
                pixel.share = left * there.through * (1.0 - there.kept) / PI / there.chances.z;
            }
            pixel.cell = touch(where_is(met.thing, beside(met.at, met.flat, here.code, what.zw), side, face_there, 0), 16u);
            is_last = true;
        }
        // At one place for both, so that neighbours look for lamps at the same time.
        if asks != WHOLE {
            pixel.ray += part_asked * straight_light_there(there, met.at, inside.x, known_by, asks, &dice);
        }
        if is_last {
            break;
        }
    }
    pixels[number] = pixel;
}
