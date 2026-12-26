// X-ray pictures and slices. After `hot.wgsl`.

struct Film {
    corner: vec2<f32>,      // from the upper left, in parts of the picture
    span: vec2<f32>,
    size: vec2<u32>,
    steps: vec2<u32>,       // to the next pixel, and to the next row
    window: vec2<f32>,      // what is black and white
    first: u32,
    second: u32,            // the same place in the picture that harder light made
    tone: u32,
    reach: f32,
    _pad: vec2<u32>,
    // What plastic, aluminium and iron do to harder light where softer light is as weak as this.
    curves: array<vec4<f32>, 64>,
}

@group(0) @binding(0) var<uniform> film: Film;
@group(0) @binding(1) var<storage, read> values: array<f32>;

const LIGHT = 0u;
const VALUE = 1u;
const HOT = 3u;

struct Corner {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
}

@vertex
fn corner(@builtin(vertex_index) i: u32) -> Corner {
    let at = vec2(f32(i & 1u), f32(i >> 1u));
    let place = film.corner + at * film.span;
    return Corner(vec4(place * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0), at);
}

fn value(first: u32, at: vec2<u32>) -> f32 {
    return values[first + at.x * film.steps.x + at.y * film.steps.y];
}

fn smoothly(first: u32, at: vec2<f32>) -> f32 {
    let last = vec2<f32>(film.size - 1u);
    let place = clamp(at * vec2<f32>(film.size) - 0.5, vec2(0.0), last);
    let low = vec2<u32>(place);
    let high = min(low + 1u, film.size - 1u);
    let t = place - vec2<f32>(low);
    return mix(
        mix(value(first, low), value(first, vec2(high.x, low.y)), t.x),
        mix(value(first, vec2(low.x, high.y)), value(first, high), t.x),
        t.y,
    );
}

// From 0 for the first number of the window to 1 for the second.
fn toned(value: f32) -> f32 {
    return clamp((value - film.window.x) / (film.window.y - film.window.x), 0.0, 1.0);
}

// How much something is like plastic (0), aluminium (1) or iron (2).
fn kind_of(soft: f32, hard: f32) -> f32 {
    let place = clamp(soft / film.reach, 0.0, 1.0) * 63.0;
    let low = u32(place);
    let line = mix(film.curves[low], film.curves[min(low + 1u, 63u)], fract(place));
    if hard > line.y {
        return clamp((line.x - hard) / max(line.x - line.y, 1e-6), 0.0, 1.0);
    }
    return 1.0 + clamp((line.y - hard) / max(line.y - line.z, 1e-6), 0.0, 1.0);
}

@fragment
fn fill(in: Corner) -> @location(0) vec4<f32> {
    let seen = smoothly(film.first, in.at);
    if film.tone == VALUE {
        let grey = toned(seen);
        return vec4(vec3(grey * grey), 1.0);
    }
    if film.tone == HOT {
        return vec4(hot(toned(seen)), 1.0);
    }
    let soft = -log(max(seen, 1e-6));
    if film.tone == LIGHT {
        // A screen's curve is close to a square, and film has a breath of blue.
        let grey = toned(soft);
        return vec4(grey * grey * vec3(0.90, 0.96, 1.0) + vec3(0.0015, 0.002, 0.0035), 1.0);
    }
    let hard = -log(max(smoothly(film.second, in.at), 1e-6));
    let kind = kind_of(soft, hard);
    let orange = vec3(0.95, 0.30, 0.02);
    let green = vec3(0.10, 0.48, 0.08);
    let blue = vec3(0.03, 0.12, 0.62);
    var own = mix(orange, green, smoothstep(0.35, 0.95, kind));
    own = mix(own, blue, smoothstep(1.1, 1.75, kind));
    let thick = toned(hard);
    // White where nothing is, then its own colour, and black where hardly any light gets through.
    let clear = exp(-3.0 * soft);
    return vec4(mix(own * (1.0 - 0.93 * thick * thick), vec3(0.93), clear), 1.0);
}
