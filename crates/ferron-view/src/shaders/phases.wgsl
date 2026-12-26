// A complex field on a flat grid, such as light seen across its way: how bright it is, and its phase
// as a hue.

struct Phases {
    // The middle of the picture in the world, and half its size.
    centre: vec2<f32>,
    half: vec2<f32>,
    // How wide a pixel and a cell are.
    pixel: f32,
    spacing: f32,
    size: vec2<u32>,
    // One over the brightness that looks strong.
    strong: f32,
    // How much of the hue shows, from 0 to 1.
    hues: f32,
    // How much brightness looks like hills with light from one side.
    relief: f32,
    _pad: f32,
    background: vec4<f32>,
}

@group(0) @binding(0) var<uniform> phases: Phases;
// The real and the imaginary part of each cell.
@group(0) @binding(1) var<storage, read> values: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> ramp: array<vec4<f32>>;

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn index(at: vec2<i32>) -> u32 {
    let inside = vec2<u32>(clamp(at, vec2(0), vec2<i32>(phases.size) - 1));
    return inside.x + phases.size.x * inside.y;
}

// Weights of Catmull and Rom for four values in a row, and how they change.
fn weights(t: f32) -> mat4x2<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return mat4x2(
        vec2(-0.5 * t + t2 - 0.5 * t3, -0.5 + 2.0 * t - 1.5 * t2),
        vec2(1.0 - 2.5 * t2 + 1.5 * t3, -5.0 * t + 4.5 * t2),
        vec2(0.5 * t + 2.0 * t2 - 1.5 * t3, 0.5 + 4.0 * t - 4.5 * t2),
        vec2(-0.5 * t2 + 0.5 * t3, -t + 1.5 * t2),
    );
}

// Linear sRGB for a colour of Ottosson's OKLab.
fn from_oklab(lab: vec3<f32>) -> vec3<f32> {
    let l = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let cube = vec3(l * l * l, m * m * m, s * s * s);
    return vec3(
        dot(cube, vec3(4.0767416621, -3.3077115913, 0.2309699292)),
        dot(cube, vec3(-1.2684380046, 2.6097574011, -0.3413193965)),
        dot(cube, vec3(-0.0041960863, -0.7034186147, 1.7076147010)),
    );
}

fn colour_at(at: f32) -> vec3<f32> {
    let place = clamp(at * 256.0 - 0.5, 0.0, 255.0);
    let low = u32(place);
    return mix(ramp[low].rgb, ramp[min(low + 1u, 255u)].rgb, fract(place));
}

fn picture_at(world: vec2<f32>) -> vec3<f32> {
    let place = world / phases.spacing;
    if any(place < vec2(0.0)) || any(place >= vec2<f32>(phases.size)) {
        return phases.background.rgb;
    }
    // Between the cells the field is smooth, but its phase isn't: it jumps, and has no value in the
    // middle of a vortex.
    let low = floor(place - 0.5);
    let part = place - 0.5 - low;
    let across = weights(part.x);
    let up = weights(part.y);
    var field = vec2(0.0);
    var along_x = vec2(0.0);
    var along_y = vec2(0.0);
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let value = values[index(vec2<i32>(low) + vec2(i - 1, j - 1))];
            field += across[i].x * up[j].x * value;
            along_x += across[i].y * up[j].x * value;
            along_y += across[i].x * up[j].y * value;
        }
    }
    let bright = dot(field, field) * phases.strong;
    let way = field / max(length(field), 1e-20);
    // Hues that all look equally bright.
    let hue = max(from_oklab(vec3(0.76, 0.135 * way)), vec3(0.0));
    var colour = mix(colour_at(bright), hue * min(bright, 1.6), phases.hues);
    if phases.relief > 0.0 {
        // Light falls in from the upper left.
        let slope = 2.0 * vec2(dot(field, along_x), dot(field, along_y)) * phases.strong;
        let light = dot(slope, vec2(0.55, -0.83)) * phases.relief;
        colour *= clamp(1.0 + light, 0.35, 2.2);
        colour += vec3(max(light - 0.35, 0.0) * 0.12);
    }
    return colour;
}

@fragment
fn fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let from_middle = vec2(pixel.x, -pixel.y) * phases.pixel
        + vec2(-phases.half.x, phases.half.y);
    let world = phases.centre + from_middle;
    // More than one sample if a pixel covers more than a cell.
    let many = u32(clamp(ceil(phases.pixel / phases.spacing - 0.2), 1.0, 3.0));
    var sum = vec3(0.0);
    for (var i = 0u; i < many * many; i++) {
        let part = (vec2(f32(i % many), f32(i / many)) + 0.5) / f32(many) - 0.5;
        sum += picture_at(world + part * phases.pixel);
    }
    return vec4(sum / f32(many * many), 1.0);
}
