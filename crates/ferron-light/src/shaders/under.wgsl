// Light that goes a short way under a surface before it comes out again, as in skin, wax, marble and milk.

// Whether light comes out somewhere else than it went in. `wide` is how much of the surface matters: if light goes only
// a small part of that, the surface is as good as matte.
fn goes_under(spot: Spot, wide: f32) -> bool {
    if !HAS_UNDER {
        return false;
    }
    let matter = matters[spot.matter];
    return most_of(matter.under) > 0.2 * wide && matter.thin == 0u && spot.metal < 1.0;
}

// A look without its matte base. The chance to choose the base is in `chances.z` then, which only thin sheets need
// otherwise.
fn without_base(whole: Look) -> Look {
    var look = whole;
    let base = look.chances.y * bright(look.matte * look.lets) / max(bright(look.dull), 1e-9);
    look.chances.y = max(look.chances.y - base, 0.0);
    look.chances.z = base;
    look.matte = Light(0.0);
    return look;
}

// The place where light goes in or out. It is white, because the colour comes from the way below it, and lets as much
// light through as a matte base gets under the same layers.
fn door_of(spot: Spot) -> Look {
    var look = look_of(spot, spot.normal);
    look.is_door = true;
    look.chances = vec4(0.0, 1.0, 0.0, 0.0);
    look.through = Light(0.0);
    return look;
}

struct Door {
    spot: Spot,
    light: Light,   // what is left of light on its way under the surface
}

// What a ray meets first of one thing, through all others.
fn met_of(thing: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, far: f32) -> Met {
    var near = nearest;
    for (var i = 0u; i < 8u; i++) {
        let met = first_met_of(ALL_KINDS, start, along, near, far);
        if met.distance < 0.0 || met.placed == thing {
            return met;
        }
        near = met.distance * 1.000001 + 1e-7;
    }
    return Met(-1.0, 0u, 0u, vec2(0.0));
}

// How much of the light is left each time that it is scattered, so that a flat surface has this colour in the end (van
// de Hulst's formula, solved by Kutz and others for OpenPBR).
fn left_each_time(colour: Light) -> Light {
    let s = 4.09712 + 4.20863 * colour - sqrt(9.59217 + 41.6808 * colour + 17.7126 * colour * colour);
    return clamp(1.0 - s * s, Light(0.0), Light(1.0));
}

// Light goes along a line through a point below the surface, which ends at the surface on both sides: how much comes out
// at an end. `near` is how far that end is and `whole` how long the line, in lengths over which light fades. In a flat
// layer, the mean over all directions is what diffusion says, sinh(whole - near) / sinh(whole).
fn comes_out(near: Light, whole: Light) -> Light {
    let twice = 2.0 * max(whole, Light(0.03));
    let one = 0.5 * twice * near / whole;
    let other = twice - one;
    let again = exp(-twice);
    let rest = 1.0 / (1.0 - again);
    let more = twice * again * rest * rest;
    return max(exp(-one) * ((1.0 + one) * rest + more) - exp(-other) * ((1.0 + other) * rest + more), Light(0.0));
}

// The rest of a long way in one step: along a line to either side, by diffusion.
fn leap_out(spot: Spot, at: vec3<f32>, along: vec3<f32>, dense: Light, left: Light, light: Light, dice_at: f32) -> Door {
    var door: Door;
    door.light = Light(0.0);
    // Light fades by this for each free way (the root of atanh(k) / k = 1 / left, off by less than 0.2%).
    let x = 1.0 - left;
    let fades = dense * sqrt(max(3.0 * x * (1.0 + x * (-0.76842 + x * (-0.14885 + x * 0.24987))), Light(1e-10)));
    let far = 16.0 / min(min(fades.x, fades.y), min(fades.z, fades.w));
    var ends: array<Spot, 2>;
    var lengths: array<Light, 2>;
    var deep = vec2(1e9);
    var there = vec2(false);
    for (var i = 0u; i < 2u; i++) {
        let way = select(along, -along, i == 1u);
        let met = met_of(spot.thing, at, way, 0.0, far);
        lengths[i] = far * fades;
        if met.distance >= 0.0 {
            there[i] = true;
            ends[i] = look_at(met, -way, 0.0);
            // Diffusion ends a bit outside the surface: 0.7104 free ways (Milne).
            let slope = max(abs(dot(ends[i].flat, way)), 1e-4);
            lengths[i] = fades * (met.distance + 0.7104 / (dense * slope));
            deep[i] = slope * met.distance;
        }
    }
    let whole = lengths[0] + lengths[1];
    let first = select(Light(0.0), light * comes_out(lengths[0], whole), there.x);
    let second = select(Light(0.0), light * comes_out(lengths[1], whole), there.y);
    let chance = dot(first, Light(1.0)) / max(dot(first + second, Light(1.0)), 1e-20);
    var end = 0u;
    if dice_at < chance {
        door.light = first / chance;
    } else if there.y {
        door.light = second / (1.0 - chance);
        end = 1u;
    } else {
        return door;
    }
    door.spot = ends[end];
    // Where diffusion ends, the line is further to the side than at the surface. In a thin thing, that would be too far.
    let parts = door.light / dot(door.light, Light(1.0));
    let thick = max(1.0 - 2.0 * deep[end] / max(deep.x + deep.y, 1e-20), 0.0);
    let beyond = thick * 0.7104 * dot(parts, 1.0 / dense);
    if beyond > 0.0 {
        let way = select(along, -along, end == 1u);
        let out = door.spot.at + way * beyond / max(abs(dot(door.spot.flat, way)), 0.01);
        let met = met_of(spot.thing, out, -door.spot.flat, 0.0, 3.0 * beyond);
        if met.distance >= 0.0 {
            door.spot = look_at(met, -door.spot.flat, 0.0);
        }
    }
    return door;
}

// Follow light below the surface until it comes out. After `most` steps, the rest of the way is one leap: with 8, all
// numbers are within 1% of the exact ones for flat layers.
fn walk_under(spot: Spot, most_steps: u32, dice: ptr<function, vec4<u32>>) -> Door {
    var door: Door;
    let dense = 1.0 / max(matters[spot.matter].under, Light(1e-7));
    let left = left_each_time(min(spot.colour, Light(0.995)));
    var light = Light(1.0);
    var at = spot.at;
    var along = around(-spot.flat, roll(dice).xy);
    // Close to the surface, numbers aren't exact enough to tell its sides.
    var near = 1e-7 + 1e-6 * max(abs(at.x), max(abs(at.y), abs(at.z)));
    for (var i = 0u; i < most_steps; i++) {
        let chosen = roll(dice);
        // A band by how much light it has, and a distance that is right for it. All bands count by the chance that any
        // of them had chosen the same.
        let parts = light / dot(light, Light(1.0));
        var one = dense.w;
        if chosen.x < parts.x {
            one = dense.x;
        } else if chosen.x < parts.x + parts.y {
            one = dense.y;
        } else if chosen.x < parts.x + parts.y + parts.z {
            one = dense.z;
        }
        let far = -log(max(1.0 - chosen.y, 1e-12)) / one;
        let met = met_of(spot.thing, at, along, near, far);
        if met.distance >= 0.0 {
            let lets = exp(-dense * met.distance);
            door.light = light * lets / dot(parts, lets);
            door.spot = look_at(met, -along, 0.0);
            return door;
        }
        let lets = dense * exp(-dense * far);
        light *= left * lets / dot(parts, lets);
        at += along * far;
        near = 0.0;
        let up = 2.0 * chosen.z - 1.0;
        let turn = 2.0 * PI * chosen.w;
        along = vec3(sqrt(max(1.0 - up * up, 0.0)) * vec2(cos(turn), sin(turn)), up);
        let most = most_of(light);
        if most < 0.1 {
            if roll(dice).x * 0.1 >= most {
                break;
            }
            light *= 0.1 / most;
        }
        if i + 1u == most_steps {
            return leap_out(spot, at, along, dense, left, light, roll(dice).x);
        }
    }
    door.light = Light(0.0);
    return door;
}
