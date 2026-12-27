// Light from the lamps on what each pixel sees, and one ray to find out from where the rest comes.
// Where it ends, it asks for a cell.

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

// Light that comes straight from a fire.
fn fire_on(look: Look, at: vec3<f32>, inside: u32, guide: u32, part: u32, dice: ptr<function, vec4<u32>>) -> Light {
    if !has_fire() {
        return Light(0.0);
    }
    let beam = from_fire(at, roll(dice));
    let value = worth(look, beam, guide, part);
    if all(value <= vec4(0.0)) {
        return Light(0.0);
    }
    return value * fire_seen(at, look.flat, look.skin, vec2(inside, NONE), beam.along, SOFT);
}

// Light that comes straight from lamps, fire and the Sun.
fn straight_light(look: Look, at: vec3<f32>, inside: u32, guide: u32, part: u32, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    let choice = choose_beam(look, at, guide, part, 6u, dice);
    if choice.much > 0.0 {
        light += choice.light * (choice.sum / choice.much) * lets_through(at, look.flat, look.skin, vec2(inside, NONE), choice.beam, SOFT);
    }
    if world.sun_radius > 0.0 {
        let beam = from_hazy_sun(at, roll(dice));
        let value = worth(look, beam, guide, part);
        if any(value > vec4(0.0)) {
            light += value * lets_through(at, look.flat, look.skin, vec2(inside, NONE), beam, SOFT);
        }
    }
    return light + fire_on(look, at, inside, guide, part, dice);
}

// The same for a place that isn't seen itself, with a single ray. Shine finds no fire here: only the ray that goes on
// does. Code to look for it both ways would take 1.6 ms of a picture, even if it hardly ever ran.
fn straight_light_there(look: Look, at: vec3<f32>, inside: u32, guide: u32, part: u32, dice: ptr<function, vec4<u32>>) -> Light {
    var choice = choose_beam(look, at, guide, part, 3u, dice);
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
    if has_fire() && part == BASE {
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
    var pixel = pixels[number];
    if pixel.thing == NONE {
        return;
    }
    var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 1000u);
    var spot = look_at(Met(0.0, pixel.thing, pixel.part, pixel.across), pixel.along, pixel.cone);
    var look = look_of(spot, -pixel.along);
    let face = kind_of(spot.front, vec2(pixel.inside, NONE));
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
    pixel.light += pixel.left * straight_light(look, spot.at, pixel.inside, guide, WHOLE, &dice);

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
            pixel.light += left * straight_light(out, door.spot.at, pixel.inside, guide_there, BASE, &dice);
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
    var start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0), spot.skin);
    var cone = pixel.cone;
    // The ray sees a point of each picture, because the mean of many isn't the light through a coloured window.
    // Only of the sky does it see as much as fits its surface.
    var wide_sky = live.spread + spread_for(select(1.0, lobe.rough, lobe.sharp));
    // The last surface whose light from lamps was found without this ray: its guide, its place, how far away it is,
    // whether only that light counts, and whether photons have brought what mirrors and glass send there.
    var known_by = guide;
    var known_at = spot.at;
    var gone = 0.0;
    var all_found = is_door;
    var all_brought = lobe.base || lobe.shines && lobe.hazy;
    var fire_found = true;
    // Whether a mirror or glass changed the way since then.
    var bent = false;
    var stepped = false;
    var hue = NONE;
    var inside = vec2(pixel.inside, NONE);
    for (var i = 0u; i < 12u; i++) {
        if all(left <= vec4(0.0)) {
            break;
        }
        let met = find(start, along, cone, live.spread);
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
                    pixel.ray += light * select(1.0, weigh(chance, fire_chance(known_at, along)), shares && fire_found);
                }
            }
            let far = meet_haze(start, along, hazy_way, SOFT, &left, roll(&dice));
            if far >= 0.0 {
                // Haze sends the light elsewhere. A cell in the air knows what comes there.
                let at = start + far * along;
                pixel.ray += left * straight_in_air(at, along, guide_in_air(at), &dice);
                for (var bent_too = 0u; bent_too < 2u; bent_too++) {
                    let c = touch_air(at, bent_too * (FINE | WIDE), roll(&dice).xyz);
                    let part = left * turned_all(c, along);
                    if bent_too == 0u {
                        pixel.plain = c;
                        pixel.cell = c;
                        pixel.share = part;
                        if live.caustics == 0u || pixel.mirrored_wide != NONE {
                            break;
                        }
                    } else {
                        pixel.mirrored_wide = c;
                        pixel.mirrored = part;
                    }
                }
                break;
            }
        }
        if met.distance < 0.0 {
            let end = start + way_out(start, along) * along;
            pixel.ray += left * far_light(end, along, wide_sky);
            let sun = sun_seen(end, along) * haze_lets(end, along, FAR, SOFT);
            if counts > 0.0 && any(sun > vec4(0.0)) {
                pixel.ray += left * sun * select(1.0, weigh(chance, 1.0 / sun_share()), shares);
            }
            break;
        }
        cone += live.spread * met.distance;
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
        let shiny = there.chances.x + there.chances.w;
        let is_shine = bounce.x < shiny;
        // Light that shines through a sheet falls on its other side.
        let behind = what.y * (1.0 - shiny) >= there.chances.y;
        let face_there = kind_of(met.front != behind, inside);
        let side = select(met.flat, -met.flat, behind);
        let here = where_is(met.thing, met.at, side, face_there, 0);
        let around = where_is(met.thing, met.at, met.flat, FINE | WIDE | kind_of(met.front, inside), 0);
        // What of the light of lamps to look for at this place, and how much it counts.
        var asks = WHOLE;
        var part_asked = Light(0.0);
        var is_last = false;
        if is_shine {
            let next = choose_lobe(there, bounce);
            let own = select(there.chances.x, there.chances.w, next.coat);
            left /= own;
            if next.sharp {
                bent = true;
            } else {
                known_by = guide_at(met.thing, met.at, met.flat, met.front);
                known_at = met.at;
                asks = select(SHINY, COAT, next.coat);
                part_asked = left;
                fire_found = false;
                chance = next.chance / own;
                gone = 0.0;
                bent = false;
                all_found = false;
                all_brought = false;
                if live.caustics != 0u {
                    if pixel.mirrored_wide != NONE {
                        // The second one like this on the way counts as even.
                        pixel.share = left * select(there.kept, Light(there.coat.kept), next.coat) / PI;
                        pixel.plain = touch_on(where_is(met.thing, met.at, met.flat, kind_of(met.front, inside), 0), 16u);
                        pixel.cell = pixel.plain;
                        is_last = true;
                    } else {
                        pixel.mirrored_wide = touch(around, 16u);
                        let much = bent_worth(there, pixel.mirrored_wide);
                        pixel.mirrored = left * select(much.shine, much.coat, next.coat);
                        all_brought = true;
                    }
                }
            }
            left *= own * next.light;
            along = next.along;
            start = off(met.at, met.flat, met.skin);
            wide_sky = max(wide_sky, live.spread + spread_for(next.rough));
        } else if !stepped && !behind && pixel.mirrored_wide == NONE
            && (lobe.sharp || gone < 1.5 * size_of(here.code)) {
            // So close, or in a mirror, the light on a cell isn't the light on this place. Take one more
            // step.
            stepped = true;
            known_by = guide_at(met.thing, met.at, met.flat, met.front);
            known_at = met.at;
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
            let both = touch_both(met.thing, met.at, side, face_there, what.zw);
            pixel.plain = both.x;
            pixel.cell = both.y;
            pixel.share = left * worth_there(there, pixel.plain) / there.chances.y;
            if behind {
                pixel.share = left * there.through * there.lets / PI / there.chances.z;
            }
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
