// Clouds with a depth, for everything that looks at the sky: pictures of half the sky, and how much sunlight they leave
// for the land. `cloudscape.rs` makes them. Two of them are shown at a time, and one becomes the other.

// A picture, and how to find a place in it.
struct Shown {
    // How far the wind has moved the clouds since it was made, in metres.
    wind: vec2<f32>,
    // For the map of shadows: how far light goes to the side for each metre up, and where the middle of the fine
    // half is and how far it goes.
    slant: vec2<f32>,
    middle: vec2<f32>,
    reach: f32,
    // Where its numbers begin.
    first: u32,
}

struct Scape {
    // 0 if there are no such clouds.
    on: u32,
    // Pixels on a side of the pictures, of the maps of shadows, and where the map of light begins.
    side: u32,
    shade_side: u32,
    map: u32,
    // How much of the second picture is shown.
    blend: f32,
    // How high the bottom of the clouds is, and after which way they repeat, in metres.
    high: f32,
    period: f32,
    // What a small light behind the clouds keeps, as a power of what a wide one keeps.
    small: f32,
    shown: array<Shown, 2>,
    pad: array<vec4<f32>, 10>,
    numbers: array<vec2<u32>>,
}

@group(1) @binding(26) var<storage, read> scape: Scape;

// Four numbers of a picture between its pixels. Outside of it, its edge goes on, or it repeats.
fn between_pixels(first: u32, side: u32, place: vec2<f32>, repeats: bool) -> vec4<f32> {
    let at = place * f32(side) - 0.5;
    let low = floor(at);
    let share = at - low;
    var sum = vec4(0.0);
    for (var i = 0u; i < 4u; i++) {
        let step = vec2(i & 1u, i >> 1u);
        var p = vec2<i32>(low) + vec2<i32>(step);
        if repeats {
            p = (p % i32(side) + i32(side)) % i32(side);
        }
        p = clamp(p, vec2(0), vec2(i32(side) - 1));
        let two = scape.numbers[first + u32(p.y) * side + u32(p.x)];
        let part = select(1.0 - share, share, step == vec2(1u));
        sum += vec4(unpack2x16float(two.x), unpack2x16float(two.y)) * part.x * part.y;
    }
    return sum;
}

// The way back from `dome_direction` in `clouds_field.wgsl`.
fn on_dome(along: vec3<f32>) -> vec2<f32> {
    let radius = sqrt(max(1.0 - along.y, 0.0));
    let a = abs(along.xz);
    let turn = select(atan2(a.y, a.x) * (4.0 / PI) - 1.0, 0.0, all(a == vec2(0.0)));
    let q = 0.5 * radius * vec2(1.0 - turn, 1.0 + turn) * select(vec2(-1.0), vec2(1.0), along.xz >= vec2(0.0));
    return 0.5 * vec2(q.x + q.y, q.x - q.y) + 0.5;
}

// What a ray sees of the clouds: light for each lux of the Sun, light for an even sky of 1 above them, and what they
// leave of a wide light behind them. The pictures are for an eye in the middle of the world and clouds that don't move.
// So this looks for the place in them where the cloud is that the ray meets. `far` is where it meets the bottoms.
fn clouds_seen(start: vec3<f32>, along: vec3<f32>, far: f32) -> vec3<f32> {
    var seen = array(vec3(0.0), vec3(0.0));
    for (var i = 0u; i < 2u; i++) {
        let shown = scape.shown[i];
        let first = shown.first + scape.shade_side * scape.shade_side;
        let from_there = start - vec3(shown.wind.x, 0.0, shown.wind.y);
        var place = on_dome(up_there(from_there + along * far));
        for (var j = 0u; j < 2u; j++) {
            let p = min(vec2<u32>(place * f32(scape.side)), vec2(scape.side - 1u));
            let away = unpack2x16float(scape.numbers[first + p.y * scape.side + p.x].y).y;
            place = on_dome(up_there(from_there + along * (far * away)));
        }
        seen[i] = between_pixels(first, scape.side, place, false).xyz;
    }
    return mix(seen[0], seen[1], scape.blend);
}

fn up_there(at: vec3<f32>) -> vec3<f32> {
    return normalize(vec3(at.x, max(at.y, 0.0), at.z));
}

// How much of the Sun's light gets through the clouds to a place: 1 without any.
fn sun_passes(at: vec3<f32>) -> f32 {
    if scape.on == 0u {
        return 1.0;
    }
    var passes = array(0.0, 0.0);
    for (var i = 0u; i < 2u; i++) {
        let shown = scape.shown[i];
        let foot = at.xz - shown.wind - shown.slant * (at.y - scape.high);
        let fine = (foot - shown.middle) / shown.reach;
        if all(abs(fine) < vec2(0.98)) {
            passes[i] = between_pixels(shown.first, scape.shade_side, 0.5 * fine + 0.5, false).x;
        } else {
            passes[i] = between_pixels(shown.first, scape.shade_side, fract(foot / scape.period + 0.5), true).y;
        }
    }
    return mix(passes[0], passes[1], scape.blend);
}
