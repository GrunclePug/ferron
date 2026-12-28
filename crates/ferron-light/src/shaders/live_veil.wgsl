// Light that haze turns towards the eye: straight from the lamps and the Sun by rays, and all other from
// cells in the air.

// Light on the way to a place in the haze, if nothing is between them.
struct Lit {
    at: vec3<f32>,
    beam: Beam,
    light: Light,       // that goes on to the eye
}

// Of a few places on lamps and on the way of the eye, one gets a ray, more often a bright one. Half of the
// places on the way are where the angle around the lamp is even, because light is much stronger close to
// it (Kulla and Fajardo 2012), and half where the haze is.
fn from_lamps(veil: Veil, guide: u32, dice: ptr<function, vec4<u32>>) -> Lit {
    // Twice as many don't make a picture less noisy that one can measure, and each reads a lamp from far away in the
    // memory.
    const TRIES = 4u;
    let mean = haze_mean();
    let whole = dot(haze_depth(veil.start, veil.along, veil.far), mean);
    var best: Lit;
    if whole <= 0.0 {
        return best;
    }
    let is_thin = whole < 1e-3;
    let all = 1.0 - exp(-whole);
    var bright_best = 0.0;
    var sum = 0.0;
    let turn = roll(dice);
    for (var i = 0u; i < TRIES; i++) {
        let first = roll(dice);
        let second = roll(dice);
        let chosen = choose_shiner(guide, vec2((f32(i) + turn.x) / f32(TRIES), first.x));
        if chosen.shiner == NONE {
            continue;
        }
        let row = shiners[chosen.shiner];
        let lamp = lamps[any_lamp(row, first.yz)];
        let across = on_triangle(second.xy);
        let place = lamp.corner + across.x * lamp.side + across.y * lamp.other;
        let to = place - veil.start;
        let middle = dot(to, veil.along);
        let beside = max(length(to - middle * veil.along), 1e-3);
        let low = atan(-middle / beside);
        let high = atan((veil.far - middle) / beside);
        let part = fract(turn.y + (f32(i) + second.z) / f32(TRIES));
        var far = middle + beside * tan(mix(low, high, part));
        if i % 2u == 1u {
            far = haze_place(veil.start, veil.along, veil.far, part).far;
        }
        far = clamp(far, 0.0, veil.far);
        let at = veil.start + far * veil.along;
        let depth = haze_depth(veil.start, veil.along, far);
        let thick = haze_at(at);
        let even = beside / (max(high - low, 1e-6) * (square(far - middle) + square(beside)));
        let hazy = dot(thick, mean) * select(exp(-dot(depth, mean)) / all, 1.0 / whole, is_thin);
        let way = place - at;
        let d2 = max(dot(way, way), 1e-8);
        let along = way / sqrt(d2);
        var cosine = -dot(lamp.normal, along);
        let matter = &matters[things[lamp.thing].matter];
        if (*matter).thin == 1u {
            cosine = abs(cosine);
        }
        if cosine <= 0.0 {
            continue;
        }
        let chance = 0.5 * (even + hazy) * chosen.chance / row.area * d2 / cosine;
        let value = lamp_glow((*matter).glow, lamp, across, cosine) * haze_to_eye(dot(veil.along, along), thick, depth)
            / chance;
        let much = max(max(value.x, value.y), max(value.z, value.w));
        sum += much;
        if much > 0.0 && roll(dice).x * sum < much {
            best.beam.along = along;
            best.beam.distance = sqrt(d2);
            best.at = at;
            best.light = value;
            bright_best = much;
        }
    }
    best.light *= sum / (f32(TRIES) * max(bright_best, 1e-30));
    return best;
}

// Places on the way that fill it evenly from picture to picture.
fn turn_for(at: vec2<u32>) -> f32 {
    let own = f32(hash(vec4(at, 91u, live.seed)).x >> 8u) * 0x1p-24;
    return fract(own + f32(live.frame % 65536u) * 0.6180339887);
}

// Rays to lamps, the Sun and a fire.
@compute @workgroup_size(8, 8)
fn haze(@builtin(global_invocation_id) id: vec3<u32>) {
    if !has_haze() || id.x >= live.width || id.y >= live.height {
        return;
    }
    let number = id.y * live.width + id.x;
    let veil = veils[number];
    if veil.far <= 0.0 {
        return;
    }
    var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 2000u);
    smoke_pace = 1.0;
    let turn = turn_for(id.xy);
    var light = Light(0.0);
    // A place in the light of the Sun, and one on a lamp. Two in the light of the Sun make no picture less noisy that
    // one can measure.
    const PLACES = 1u;
    for (var i = 0u; i < PLACES + 1u; i++) {
        var from_there: Lit;
        if i < PLACES {
            if world.sun_radius <= 0.0 {
                continue;
            }
            let place = haze_place(veil.start, veil.along, veil.far, (f32(i) + turn) / f32(PLACES));
            if place.chance <= 0.0 {
                continue;
            }
            from_there.at = veil.start + place.far * veil.along;
            from_there.beam = from_hazy_sun(from_there.at, roll(&dice));
            from_there.light = from_there.beam.light
                * haze_to_eye(dot(veil.along, from_there.beam.along), place.much, place.depth)
                / (place.chance * f32(PLACES));
        } else if world.shiners > 0u {
            let there = veil.start + haze_place(veil.start, veil.along, veil.far, turn).far * veil.along;
            let guide = guide_in_air(there);
            let all = 1.0 - exp(-dot(haze_depth(veil.start, veil.along, veil.far), haze_mean()));
            let chance = lamps_count(guide, there, all);
            if roll(&dice).x >= chance {
                continue;
            }
            from_there = from_lamps(veil, guide, &dice);
            from_there.light /= chance;
        }
        if any(from_there.light > vec4(0.0)) {
            smoke_pace = 2.0;
            light += from_there.light * lets_through(from_there.at, from_there.beam.along, 0.0, IN_AIR, from_there.beam, SOFT);
            smoke_pace = 1.0;
        }
    }
    if has_fire() {
        let place = haze_place(veil.start, veil.along, veil.far, turn);
        let at = veil.start + place.far * veil.along;
        let beam = from_fire(at, roll(&dice));
        if place.chance > 0.0 && beam.chance > 0.0 {
            smoke_pace = 2.0;
            light += haze_to_eye(dot(veil.along, beam.along), place.much, place.depth) / place.chance * beam.light
                * fire_seen(at, beam.along, 0.0, IN_AIR, beam.along, SOFT);
        }
    }
    if any(light > vec4(0.0)) {
        glows[number].known = pack_light(unpack_light(glows[number].known) + unpack_light(veil.left) * light);
    }
}

// One place on the way for the light that cells know.
@compute @workgroup_size(8, 8)
fn haze_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    if !has_haze() || id.x >= live.width || id.y >= live.height {
        return;
    }
    let number = id.y * live.width + id.x;
    let start = veils[number].start;
    let along = veils[number].along;
    let far = veils[number].far;
    if far <= 0.0 {
        return;
    }
    var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 2500u);
    smoke_pace = 1.0;
    let place = haze_place(start, along, far, turn_for(id.xy));
    if place.chance <= 0.0 {
        // There is no smoke on this way.
        veils[number].far = 0.0;
        return;
    }
    veils[number].left = pack_light(unpack_light(veils[number].left) * turns_at(place.much, SOFT)
        * left_behind(place.depth, SOFT) / place.chance);
    veils[number].smoky = smoky;
    let at = start + place.far * along;
    var found = array(NONE, NONE);
    var wide = NONE;
    var there: Where;
    for (var i = 0u; i < 2u; i++) {
        found[i] = touch_air(at, i * FINE, roll(&dice).xyz, &there);
        if i == 0u && may_be_bent(found[0]) {
            wide = touch(bent_place(there), 16u);
        }
        if !fills_small(wide) {
            break;
        }
    }
    veils[number].cell = found[0];
    veils[number].wide = wide;
    veils[number].fine = found[1];
}
