// Light from the lamps on what each pixel sees, and one ray to find out from where the rest comes.
// Where it ends, it asks for a cell.

// Chance to choose a thing that shines, for a place in a cell. Some are chosen because photons came
// straight from there before.
fn shiner_chance(own: u32, shiner: u32) -> f32 {
    let chance = shiners[shiner].chance;
    if own == NONE {
        return chance;
    }
    let hits = notes[own].hits;
    let sum = dot(hits, vec4(1.0));
    if sum <= 0.0 {
        return chance;
    }
    let mine = select(vec4(0.0), hits, notes[own].lamps == vec4(shiners[shiner].thing));
    return mix(chance, dot(mine, vec4(1.0)) / sum, TOLD);
}

fn choose_shiner(own: u32, dice: vec3<f32>) -> u32 {
    if own != NONE && dice.x < TOLD {
        let hits = notes[own].hits;
        let sum = dot(hits, vec4(1.0));
        if sum > 0.0 {
            var rest = dice.y * sum;
            var i = 0u;
            while i < 3u && rest >= hits[i] {
                rest -= hits[i];
                i++;
            }
            let thing = notes[own].lamps[i];
            return select(things[min(thing, arrayLength(&things) - 1u)].shiner, NONE, thing == NONE);
        }
    }
    let at = min(u32(dice.y * f32(world.shiners)), world.shiners - 1u);
    return select(shiners[at].alias_to, at, dice.z < shiners[at].keep);
}

// Light from a place on some lamp. `chance` is over directions.
fn from_known_lamp(own: u32, at: vec3<f32>, dice: ptr<function, vec4<u32>>) -> Beam {
    var beam: Beam;
    let first = roll(dice);
    let second = roll(dice);
    let shiner = choose_shiner(own, first.xyz);
    if shiner == NONE {
        return beam;
    }
    let row = shiners[shiner];
    let try_at = min(u32(first.w * f32(row.count)), row.count - 1u);
    let lamp_at = row.first
        + select(lamps[row.first + try_at].own_alias_to, try_at, second.x < lamps[row.first + try_at].own_keep);
    let lamp = lamps[lamp_at];
    let across = on_triangle(second.yz);
    let to = lamp.corner + across.x * lamp.side + across.y * lamp.other - at;
    let d2 = max(dot(to, to), 1e-12);
    beam.distance = sqrt(d2);
    beam.along = to / beam.distance;
    var cosine = -dot(lamp.normal, beam.along);
    if matters[things[lamp.thing].matter].thin == 1u {
        cosine = abs(cosine);
    }
    if cosine <= 0.0 {
        return beam;
    }
    beam.chance = shiner_chance(own, shiner) / row.area * d2 / cosine;
    beam.light = lamp_glow(lamp, across, cosine) / beam.chance;
    return beam;
}

// The chance of the same for a lamp that a ray has met.
fn met_lamp_chance(own: u32, spot: Spot, along: vec3<f32>, far: f32) -> f32 {
    let shiner = things[spot.thing].shiner;
    if shiner == NONE {
        return 0.0;
    }
    return shiner_chance(own, shiner) / shiners[shiner].area * square(far)
        / max(abs(dot(spot.flat, along)), 1e-6);
}

fn weigh(chance: f32, other: f32) -> f32 {
    let a = chance * chance;
    return select(a / (a + other * other), 1.0, other <= 0.0 || a > 1e30);
}

// What of a beam goes on to the eye. The two parts of the surface also find lamps by themselves.
fn worth(look: Look, beam: Beam, guide: u32, alone: bool) -> Light {
    if beam.chance <= 0.0 {
        return Light(0.0);
    }
    let parts = parts_of(look, beam.along);
    if alone {
        return parts.matte * beam.light;
    }
    var base = look.chances.z * parts.matte_chance;
    if dot(look.flat, beam.along) > 0.0 {
        base = look.chances.y * guided_chance(guide, dot(look.normal, beam.along), beam.along);
    }
    return beam.light * (parts.matte * weigh(beam.chance, base)
        + parts.shine * weigh(beam.chance, look.chances.x * parts.shine_chance));
}

// Light that comes straight from lamps and the Sun. Of a few places on lamps, one gets a ray, more
// often a bright one (Talbot and others 2005).
fn straight_light(look: Look, at: vec3<f32>, own: u32, guide: u32, alone: bool, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    if world.shiners > 0u {
        const TRIES = 6u;
        var best: Beam;
        var worth_best = Light(0.0);
        var bright_best = 0.0;
        var sum = 0.0;
        for (var i = 0u; i < TRIES; i++) {
            let beam = from_known_lamp(own, at, dice);
            let value = worth(look, beam, guide, alone);
            let much = max(max(value.x, value.y), max(value.z, value.w));
            sum += much;
            if much > 0.0 && roll(dice).x * sum < much {
                best = beam;
                worth_best = value;
                bright_best = much;
            }
        }
        if bright_best > 0.0 {
            light += worth_best * (sum / (f32(TRIES) * bright_best)) * lets_through(at, look.flat, best);
        }
    }
    if world.sun_radius > 0.0 {
        let beam = from_sun(roll(dice).xy);
        let value = worth(look, beam, guide, alone);
        if any(value > vec4(0.0)) {
            light += value * lets_through(at, look.flat, beam);
        }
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
    let spot = look_at(Met(0.0, pixel.thing, pixel.part, pixel.across), pixel.along, pixel.cone);
    let look = look_of(spot, -pixel.along);
    let own = touch(where_is(spot.thing, spot.at, spot.flat, false, 0), 1u);
    if live.caustics != 0u {
        let here = where_is(spot.thing, spot.at, spot.flat, true, 0);
        pixel.fine = touch(where_is(spot.thing, beside(spot.at, spot.flat, here.code, roll(&dice).xy),
            spot.flat, true, 0), 16u);
    }
    var guide = NONE;
    if look.chances.y > 0.0 {
        let here = where_is(spot.thing, spot.at, spot.flat, false, GUIDE_LARGER);
        guide = guide_at(spot.thing, beside(spot.at, spot.flat, here.code, roll(&dice).xy), spot.flat);
    }
    pixel.light += pixel.left * straight_light(look, spot.at, own, guide, false, &dice);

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
    var start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0));
    var cone = pixel.cone;
    let spread = live.spread + spread_for(select(1.0, spot.rough, lobe.sharp));
    var gone = 0.0;
    // Whether a mirror or glass changed the way, and whether lamps were asked again on it.
    var bent = false;
    var again = false;
    var hue = NONE;
    for (var i = 0u; i < 10u; i++) {
        if all(left <= vec4(0.0)) {
            break;
        }
        let met = find(start, along, cone, spread);
        // Photons have brought what lamps send through glass to matte surfaces.
        let counts = !bent || lobe.sharp || again;
        if met.distance < 0.0 {
            pixel.ray += left * sky_light(along);
            if world.sun_radius > 0.0 && counts && dot(along, world.sun_towards) > cos(world.sun_radius) {
                let share = sun_share();
                let weight = select(weigh(chance, 1.0 / share), select(1.0, 0.0, again), bent || again);
                pixel.ray += left * world.sun / share * weight;
            }
            break;
        }
        cone += spread * met.distance;
        if !met.front && matters[met.matter].thin == 0u && matters[met.matter].clear > 0.0 {
            left *= deep(met.matter, met.distance);
        }
        gone += met.distance;
        if any(met.glow > vec4(0.0)) && counts {
            var weight = 1.0;
            if !bent {
                weight = select(weigh(chance, met_lamp_chance(own, met, along, gone)), 0.0, again);
            }
            pixel.ray += left * met.glow * weight;
        }
        let what = roll(&dice);
        if what.x < met.clear * (1.0 - met.metal) {
            let way = scatter_clear(met, -along, &hue, false, roll(&dice));
            left *= way.light;
            if !(matters[met.matter].thin == 1u && met.rough < MIRROR && dot(way.along, along) > 0.9999) {
                bent = true;
            }
            along = way.along;
            start = off(met.at, met.flat * select(-1.0, 1.0, dot(along, met.flat) > 0.0));
            continue;
        }
        let there = look_of(met, -along);
        var bounce = roll(&dice);
        var keep = 1.0;
        if met.rough < SHARP {
            if bounce.x < there.chances.x {
                let next = choose_lobe(there, met.rough, bounce);
                left *= next.light;
                along = next.along;
                bent = true;
                start = off(met.at, met.flat);
                continue;
            }
            keep = 1.0 - there.chances.x;
        }
        if keep <= 0.0 {
            break;
        }
        // Light that shines through a sheet falls on its other side.
        let base = there.chances.y + select(there.chances.x, 0.0, met.rough < SHARP);
        let behind = what.y * (base + there.chances.z) >= base;
        var part = dull(there, met.rough);
        var side = met.flat;
        if behind {
            part = there.through * (1.0 - there.kept) / PI * ((base + there.chances.z) / there.chances.z);
            side = -met.flat;
        } else if there.chances.z > 0.0 {
            part *= (base + there.chances.z) / base;
        }
        let here = where_is(met.thing, met.at, side, false, 0);
        let size = size_of(here.code);
        if i == 0u && !lobe.sharp && !behind && met.distance < 1.5 * size {
            // So close, the light on a cell isn't the light on this place. Take one more step.
            again = true;
            let own_there = seek(here);
            let guide_there = guide_at(met.thing, met.at, met.flat);
            pixel.ray += left / keep * straight_light(there, met.at, own_there, guide_there, true, &dice);
            along = guided_way(guide_there, met.normal, roll(&dice));
            let cosine = dot(met.normal, along);
            if cosine <= 0.0 || dot(along, met.flat) <= 0.0 {
                break;
            }
            left *= part / keep * taken(look_of(met, along), met.rough) * cosine
                / guided_chance(guide_there, cosine, along);
            start = off(met.at, met.flat);
            gone = 0.0;
            continue;
        }
        pixel.share = left * part / keep;
        pixel.plain = touch(here, 1u);
        pixel.cell = touch(where_is(met.thing, beside(met.at, met.flat, here.code, what.zw), side, false, 0), 16u);
        break;
    }
    pixels[number] = pixel;
}
