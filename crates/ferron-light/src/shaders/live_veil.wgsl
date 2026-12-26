// Light that haze turns towards the eye: straight from the lamps and the Sun by rays, and all other from
// cells in the air.

@group(0) @binding(15) var<storage, read_write> veils: array<Veil>;

fn has_light(c: u32) -> bool {
    return c != NONE && (notes[c].hits > 0.0 || any(notes[c].quick > vec4(0.0)));
}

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
    const TRIES = 8u;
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
        let shiner = choose_shiner(guide, vec2((f32(i) + turn.x) / f32(TRIES), first.x));
        if shiner == NONE {
            continue;
        }
        let row = shiners[shiner];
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
        let chance = 0.5 * (even + hazy) * shiner_chance(guide, shiner) / row.area * d2 / cosine;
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

@compute @workgroup_size(8, 8)
fn haze(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= live.width || id.y >= live.height {
        return;
    }
    let number = id.y * live.width + id.x;
    var veil = veils[number];
    if veil.far <= 0.0 {
        return;
    }
    var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 2000u);
    smoke_pace = 1.0;
    // Places on the way that fill it evenly from picture to picture.
    let own = f32(hash(vec4(id.xy, 91u, live.seed)).x >> 8u) * 0x1p-24;
    let turn = fract(own + f32(live.frame % 65536u) * 0.6180339887);
    var light = Light(0.0);
    // Places in the light of the Sun, one place on a lamp, and one for the cells.
    const PLACES = 3u;
    var place: Place;
    for (var i = 0u; i <= PLACES; i++) {
        var from_there: Lit;
        if i < PLACES {
            if world.sun_radius <= 0.0 {
                continue;
            }
            place = haze_place(veil.start, veil.along, veil.far, (f32(i) + turn) / f32(PLACES));
            if place.chance <= 0.0 {
                continue;
            }
            from_there.at = veil.start + place.far * veil.along;
            from_there.beam = from_hazy_sun(from_there.at, roll(&dice));
            from_there.light = from_there.beam.light
                * haze_to_eye(dot(veil.along, from_there.beam.along), place.much, place.depth)
                / (place.chance * f32(PLACES));
        } else {
            place = haze_place(veil.start, veil.along, veil.far, turn);
            if world.shiners > 0u {
                from_there = from_lamps(veil, guide_in_air(veil.start + place.far * veil.along), &dice);
            }
        }
        if any(from_there.light > vec4(0.0)) {
            smoke_pace = 2.0;
            light += from_there.light * lets_through(from_there.at, from_there.beam.along, 0.0, IN_AIR, from_there.beam, SOFT);
            smoke_pace = 1.0;
        }
    }
    if place.chance > 0.0 && has_fire() {
        let at = veil.start + place.far * veil.along;
        let beam = from_fire(at, roll(&dice));
        if beam.chance > 0.0 {
            smoke_pace = 2.0;
            light += haze_to_eye(dot(veil.along, beam.along), place.much, place.depth) / place.chance * beam.light
                * fire_seen(at, beam.along, 0.0, IN_AIR, beam.along, SOFT);
            smoke_pace = 1.0;
        }
    }
    veil.known += veil.left * light;
    if place.chance <= 0.0 {
        // There is no smoke on this way.
        veil.far = 0.0;
        veils[number] = veil;
        return;
    }
    veil.left *= turns_at(place.much, SOFT) * left_behind(place.depth, SOFT) / place.chance;
    veil.smoky = smoky;
    let at = veil.start + place.far * veil.along;
    var kinds = array(0u, FINE | WIDE, FINE);
    var found = array(NONE, NONE, NONE);
    for (var i = 0u; i < 3u; i++) {
        // Small ones only where there is light that glass and mirrors bring together.
        if (i == 1u && live.caustics == 0u) || (i == 2u && !has_light(found[1])) {
            break;
        }
        found[i] = touch_air(at, kinds[i], roll(&dice).xyz);
    }
    veil.cell = found[0];
    veil.wide = found[1];
    veil.fine = found[2];
    veils[number] = veil;
}
