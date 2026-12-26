// Numbers on a grid as hills and valleys, with light from one side and shadows.

struct Relief {
    camera: mat4x4<f32>,
    eye: vec3<f32>,
    // How high a value of 1 is.
    tall: f32,
    towards_light: vec3<f32>,
    spacing: f32,
    // Where the middle of the grid is, at a value of 0.
    centre: vec3<f32>,
    gloss: f32,
    background: vec3<f32>,
    // The values at both ends of the ramp.
    low: f32,
    size: vec2<u32>,
    high: f32,
    // How far apart lines of the grid are, or 0.
    lines: f32,
    // Where the relief ends, as a radius around the middle.
    reach: f32,
}

@group(0) @binding(0) var<uniform> relief: Relief;
@group(0) @binding(1) var<storage, read> heights: array<f32>;
@group(0) @binding(2) var<storage, read> ramp: array<vec4<f32>>;

struct Corner {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) value: f32,
}

fn value_at(cell: vec2<i32>) -> f32 {
    let size = vec2<i32>(relief.size);
    let inside = clamp(cell, vec2(0), size - 1);
    return heights[inside.y * size.x + inside.x];
}

// One strip for each row.
@vertex
fn corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) row: u32) -> Corner {
    let cell = vec2(i32(vertex >> 1u), i32(row + (vertex & 1u)));
    let value = value_at(cell);
    let from_middle = vec2<f32>(cell) - 0.5 * vec2<f32>(relief.size);
    var out: Corner;
    // Rows go away from the front.
    out.at = relief.centre
        + vec3(from_middle.x * relief.spacing, value * relief.tall, -from_middle.y * relief.spacing);
    let slope = vec2(
        value_at(cell + vec2(1, 0)) - value_at(cell - vec2(1, 0)),
        value_at(cell + vec2(0, 1)) - value_at(cell - vec2(0, 1)),
    ) * relief.tall / (2.0 * relief.spacing);
    out.normal = normalize(vec3(-slope.x, 1.0, slope.y));
    out.value = value;
    out.clip = relief.camera * vec4(out.at, 1.0);
    return out;
}

// The height of the relief at a place, between its corners.
fn height(at: vec2<f32>) -> f32 {
    let place = vec2(at.x - relief.centre.x, relief.centre.z - at.y) / relief.spacing
        + 0.5 * vec2<f32>(relief.size);
    let low = vec2<i32>(floor(place));
    let t = fract(place);
    let a = mix(value_at(low), value_at(low + vec2(1, 0)), t.x);
    let b = mix(value_at(low + vec2(0, 1)), value_at(low + vec2(1, 1)), t.x);
    return relief.centre.y + mix(a, b, t.y) * relief.tall;
}

// How much of the light gets here, past higher places on its way.
fn lit(at: vec3<f32>) -> f32 {
    let light = relief.towards_light;
    var open = 1.0;
    var far = 1.5 * relief.spacing;
    for (var i = 0; i < 22; i++) {
        let there = at + light * far;
        let above = there.y - height(there.xz);
        // The edge of a shadow gets softer with the distance.
        open = min(open, 0.5 + 0.5 * above / (0.06 * far + 0.1 * relief.spacing));
        far *= 1.22;
    }
    return smoothstep(0.0, 1.0, clamp(open, 0.0, 1.0));
}

fn colour_at(value: f32) -> vec3<f32> {
    let part = clamp((value - relief.low) / (relief.high - relief.low), 0.0, 1.0);
    let place = clamp(part * 256.0 - 0.5, 0.0, 255.0);
    let low = u32(place);
    return mix(ramp[low].rgb, ramp[min(low + 1u, 255u)].rgb, fract(place));
}

@fragment
fn fill(in: Corner) -> @location(0) vec4<f32> {
    var normal = normalize(in.normal);
    let towards_eye = normalize(relief.eye - in.at);
    if dot(normal, towards_eye) < 0.0 {
        normal = -normal;
    }
    let light = relief.towards_light;
    var colour = colour_at(in.value);
    if relief.lines > 0.0 {
        let place = (in.at.xz - relief.centre.xz) / relief.lines;
        let wide = max(fwidth(place), vec2(1e-6));
        let off = abs(fract(place - 0.5) - 0.5) / wide;
        let on = clamp(1.0 - off, vec2(0.0), vec2(1.0)) * clamp(1.0 - 3.0 * wide, vec2(0.0), vec2(1.0));
        colour = mix(colour, vec3(0.75, 0.85, 1.0), 0.12 * max(on.x, on.y));
    }
    let facing = dot(normal, light);
    var direct = 0.0;
    var shine = 0.0;
    if facing > 0.0 {
        direct = facing * lit(in.at);
        let halfway = normalize(light + towards_eye);
        shine = direct * pow(max(dot(normal, halfway), 0.0), 60.0);
    }
    // The sky as a mirror sees it, brighter above.
    let mirrored = reflect(-towards_eye, normal);
    let sky = mix(0.05, 0.75, smoothstep(-0.2, 1.0, mirrored.y));
    let edge = 0.04 + 0.96 * pow(1.0 - max(dot(normal, towards_eye), 0.0), 5.0);
    var seen = colour * (0.30 + 0.12 * normal.y + 0.85 * direct);
    seen += relief.gloss * (colour * 0.6 * sky + vec3(0.25 * edge * sky) + (0.3 + 0.7 * colour) * 1.4 * shine);
    let away = distance(in.at.xz, relief.centre.xz) / relief.reach;
    return vec4(mix(seen, relief.background, smoothstep(0.78, 1.0, away)), 1.0);
}
