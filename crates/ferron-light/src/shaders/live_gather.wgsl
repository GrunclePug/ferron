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

// What to count of the light of lamps: everything that a surface sends on, only its matte part, only its
// shine, or only that of varnish. The parts also find lamps by themselves, unless it is only the matte one.
const WHOLE = 0u;
const BASE = 1u;
const SHINY = 2u;
const COAT = 3u;

// What of a beam goes on to the eye.
fn worth(look: Look, beam: Beam, guide: u32, part: u32) -> Light {
    if beam.chance <= 0.0 {
        return Light(0.0);
    }
    var light = Light(0.0);
    let is_above = dot(look.flat, beam.along) > 0.0;
    if part <= BASE {
        let dull = dull_of(look, beam.along);
        var other = 0.0;
        if part == WHOLE && is_above {
            other = look.chances.y * guided_chance(guide, dot(look.normal, beam.along), beam.along);
        } else if part == WHOLE {
            other = look.chances.z * dull.chance;
        }
        light = dull.light * weigh(beam.chance, other);
    }
    if part != BASE && is_above {
        let shines = shines_of(look, beam.along);
        // If only one of them counts, it was chosen before.
        let chances = select(vec2(1.0), look.chances.xw, part == WHOLE);
        if part != COAT {
            light += shines.shine * weigh(beam.chance, chances.x * shines.shine_chance);
        }
        if part != SHINY {
            light += shines.coat * weigh(beam.chance, chances.y * shines.coat_chance);
        }
    }
    return light * beam.light;
}

// Light that comes straight from lamps and the Sun. Of a few places on lamps, one gets a ray, more
// often a bright one (Talbot and others 2005).
fn straight_light(look: Look, at: vec3<f32>, guide: u32, part: u32, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    const TRIES = 6u;
    var best: Beam;
    var worth_best = Light(0.0);
    var bright_best = 0.0;
    var sum = 0.0;
    var sun: Beam;
    var worth_sun = Light(0.0);
    let turn = roll(dice).x;
    // The Sun comes last.
    for (var i = select(TRIES, 0u, world.shiners > 0u); i <= TRIES; i++) {
        var beam: Beam;
        if i < TRIES {
            // Places that are spread evenly over all lamps.
            beam = from_known_lamp(guide, at, (f32(i) + turn) / f32(TRIES), dice);
        } else {
            beam = from_sun(at, roll(dice).xy);
        }
        let value = worth(look, beam, guide, part);
        if i == TRIES {
            sun = beam;
            worth_sun = value;
            break;
        }
        let much = max(max(value.x, value.y), max(value.z, value.w));
        sum += much;
        if much > 0.0 && roll(dice).x * sum < much {
            best = beam;
            worth_best = value;
            bright_best = much;
        }
    }
    if any(worth_sun > vec4(0.0)) {
        light = worth_sun * lets_through(at, look.flat, sun);
    }
    if bright_best > 0.0 {
        light += worth_best * (sum / (f32(TRIES) * bright_best)) * lets_through(at, look.flat, best);
    }
    return light;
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
    var spot = look_at(Met(0.0, pixel.thing, pixel.part, pixel.across), pixel.along, pixel.cone);
    var look = look_of(spot, -pixel.along);
    let face = face_of(spot.front);
    if live.caustics != 0u && (look.chances.y > 0.0 || is_hazy(look) || is_coat_hazy(look)) {
        let here = where_is(spot.thing, spot.at, spot.flat, FINE | face, 0);
        pixel.fine = touch(where_is(spot.thing, beside(spot.at, spot.flat, here.code, roll(&dice).xy),
            spot.flat, FINE | face, 0), 16u);
        let around = where_is(spot.thing, spot.at, spot.flat, FINE | WIDE | face, 0);
        pixel.wide = touch(where_is(spot.thing, beside(spot.at, spot.flat, around.code, roll(&dice).xy),
            spot.flat, FINE | WIDE | face, 0), 16u);
    }
    let wide = where_is(spot.thing, spot.at, spot.flat, face, GUIDE_LARGER);
    var guide = guide_at(spot.thing, beside(spot.at, spot.flat, wide.code, roll(&dice).xy), spot.flat, spot.front);
    let is_deep = goes_under(spot, pixel.cone);
    var first_left = pixel.left;
    if is_deep {
        look = without_base(look);
    }
    pixel.light += pixel.left * straight_light(look, spot.at, guide, WHOLE, &dice);

    var chosen = roll(&dice);
    var is_door = false;
    if is_deep {
        // Light of the base comes from another place nearby.
        let door = walk_under(spot, 8u, &dice);
        let left = pixel.left * door.light * look.lets * (1.0 - spot.metal);
        if any(left > vec4(0.0)) {
            let out = door_of(door.spot);
            let wide_there = where_is(door.spot.thing, door.spot.at, door.spot.flat, face, GUIDE_LARGER);
            let guide_there = guide_at(door.spot.thing, beside(door.spot.at, door.spot.flat, wide_there.code,
                roll(&dice).xy), door.spot.flat, door.spot.front);
            pixel.light += left * straight_light(out, door.spot.at, guide_there, BASE, &dice);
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
    var lobe = choose_lobe(look, chosen);
    if lobe.base && guide != NONE {
        lobe.along = guided_way(guide, spot.normal, roll(&dice));
        let cosine = dot(spot.normal, lobe.along);
        let chance = guided_chance(guide, cosine, lobe.along);
        lobe.chance = look.chances.y * chance;
        lobe.light = Light(0.0);
        if dot(lobe.along, spot.flat) > 0.0 && cosine > 0.0 {
            lobe.light = dull_of(look, lobe.along).light / lobe.chance;
            pixel.lesson = guide * WAYS + way_of(lobe.along);
            let first = first_left * lobe.light * sqrt(chance);
            pixel.worth = select(Light(0.0), cosine / first, first > vec4(1e-6));
        }
    }
    var left = first_left * lobe.light;
    var along = lobe.along;
    var chance = lobe.chance;
    var start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0));
    var cone = pixel.cone;
    var spread = live.spread + spread_for(select(1.0, lobe.rough, lobe.sharp));
    // The last surface whose light from lamps was found without this ray: its guide, how far away it is,
    // whether only that light counts, and whether photons have brought what mirrors and glass send there.
    var known_by = guide;
    var gone = 0.0;
    var all_found = is_door;
    var all_brought = lobe.base || lobe.shines && lobe.hazy;
    // Whether a mirror or glass changed the way since then.
    var bent = false;
    var stepped = false;
    var hue = NONE;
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
            pixel.ray += left * sky_seen(start, along, spread);
            let sun = sun_seen(start, along);
            if counts > 0.0 && any(sun > vec4(0.0)) {
                pixel.ray += left * sun * select(1.0, weigh(chance, 1.0 / sun_share()), shares);
            }
            break;
        }
        cone += spread * met.distance;
        if !met.front && matters[met.matter].thin == 0u && matters[met.matter].clear > 0.0 {
            left *= deep(met.matter, met.distance);
        }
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
            start = off(met.at, met.flat * select(-1.0, 1.0, dot(along, met.flat) > 0.0));
            continue;
        }
        let there = look_of(met, -along);
        let bounce = roll(&dice);
        let shiny = there.chances.x + there.chances.w;
        if bounce.x < shiny {
            let next = choose_lobe(there, bounce);
            let own = select(there.chances.x, there.chances.w, next.coat);
            if next.sharp {
                bent = true;
            } else {
                known_by = guide_at(met.thing, met.at, met.flat, met.front);
                pixel.ray += left / own
                    * straight_light(there, met.at, known_by, select(SHINY, COAT, next.coat), &dice);
                chance = next.chance / own;
                gone = 0.0;
                bent = false;
                all_found = false;
                all_brought = false;
                if live.caustics != 0u {
                    let around = where_is(met.thing, met.at, met.flat, face_of(met.front) | FINE | WIDE, 0);
                    if pixel.mirrored_wide != NONE {
                        // The second one like this on the way counts as even.
                        pixel.share = left / own * select(there.kept, Light(there.coat.kept), next.coat) / PI;
                        pixel.plain = touch(where_is(met.thing, met.at, met.flat, face_of(met.front), 0), 16u);
                        pixel.cell = pixel.plain;
                        break;
                    }
                    pixel.mirrored_wide = touch(around, 16u);
                    let much = bent_worth(there, pixel.mirrored_wide);
                    pixel.mirrored = left / own * select(much.shine, much.coat, next.coat);
                    all_brought = true;
                }
            }
            left *= next.light;
            along = next.along;
            start = off(met.at, met.flat);
            spread = max(spread, live.spread + spread_for(next.rough));
            continue;
        }
        // Light that shines through a sheet falls on its other side.
        let behind = what.y * (1.0 - shiny) >= there.chances.y;
        var part = dull(there) / there.chances.y;
        var side = met.flat;
        if behind {
            part = there.through * there.lets / PI / there.chances.z;
            side = -met.flat;
        }
        let face_there = face_of(met.front != behind);
        let here = where_is(met.thing, met.at, side, face_there, 0);
        if !stepped && !behind && pixel.mirrored_wide == NONE
            && (lobe.sharp || gone < 1.5 * size_of(here.code)) {
            // So close, or in a mirror, the light on a cell isn't the light on this place. Take one more
            // step.
            stepped = true;
            known_by = guide_at(met.thing, met.at, met.flat, met.front);
            pixel.ray += left / there.chances.y * straight_light(there, met.at, known_by, BASE, &dice);
            let before = left / there.chances.y;
            along = guided_way(known_by, met.normal, roll(&dice));
            let cosine = dot(met.normal, along);
            if cosine <= 0.0 || dot(along, met.flat) <= 0.0 {
                break;
            }
            left *= part * taken(look_of(met, along)) * cosine / guided_chance(known_by, cosine, along);
            start = off(met.at, met.flat);
            gone = 0.0;
            bent = false;
            all_found = true;
            all_brought = false;
            if live.caustics != 0u {
                let around = where_is(met.thing, met.at, met.flat, FINE | WIDE | face_there, 0);
                pixel.mirrored_wide = touch(where_is(met.thing,
                    beside(met.at, met.flat, around.code, roll(&dice).xy), met.flat, FINE | WIDE | face_there, 0), 16u);
                pixel.mirrored = before * bent_worth(there, pixel.mirrored_wide).matte;
                if lobe.sharp {
                    let fine = where_is(met.thing, met.at, met.flat, FINE | face_there, 0);
                    pixel.mirrored_fine = touch(where_is(met.thing,
                        beside(met.at, met.flat, fine.code, roll(&dice).xy), met.flat, FINE | face_there, 0), 16u);
                }
                all_brought = true;
            }
            continue;
        }
        pixel.share = left * part;
        pixel.plain = touch(here, 1u);
        pixel.cell = touch(where_is(met.thing, beside(met.at, met.flat, here.code, what.zw), side, face_there, 0), 16u);
        break;
    }
    pixels[number] = pixel;
}
