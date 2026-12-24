// Things that shine in the dark: dots with a halo, and lines.

struct Glow {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    size: vec2<f32>,    // of the picture in pixels
    halo: f32,          // how bright a halo is next to its dot
}

struct Dot {
    place: vec3<f32>,
    radius: f32,
    colour: vec3<f32>,
    smallest: f32,      // radius in pixels
}

struct Line {
    from_place: vec3<f32>,
    width: f32,         // in pixels
    to_place: vec3<f32>,
    from_colour: vec3<f32>,
    to_colour: vec3<f32>,
}

// Radius of a halo, in those of its dot.
const REACH: f32 = 9.0;

@group(0) @binding(0) var<uniform> glow: Glow;
@group(0) @binding(1) var<storage, read> dots: array<Dot>;
@group(0) @binding(2) var<storage, read> lines: array<Line>;

struct DotCorner {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,       // 1 is the edge of the dot
    @location(1) @interpolate(flat) colour: vec3<f32>,
}

fn dot_corner(vertex: u32, i: u32, reach: f32) -> DotCorner {
    let centre = glow.view * vec4(dots[i].place, 1.0);
    let w = (glow.projection * centre).w;
    // Pixels for each unit of length at this distance.
    let scale = glow.projection[1][1] * glow.size.y * 0.5 / w;
    let radius = max(dots[i].radius * scale, dots[i].smallest) / scale;
    // One pixel of room for a smooth edge.
    let quad = radius * reach + 1.0 / scale;
    let side = vec2(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
    var out: DotCorner;
    out.clip = glow.projection * (centre + vec4(side * quad, 0.0, 0.0));
    if w <= 0.0 {
        // Behind the camera.
        out.clip = vec4(0.0, 0.0, 2.0, 1.0);
    }
    out.at = side * quad / radius;
    out.colour = dots[i].colour;
    return out;
}

@vertex
fn disc_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> DotCorner {
    return dot_corner(vertex, i, 1.0);
}

@fragment
fn disc(in: DotCorner) -> @location(0) vec4<f32> {
    let inside = 1.0 - length(in.at);
    let cover = clamp(inside / fwidth(inside) + 0.5, 0.0, 1.0);
    if cover <= 0.0 {
        discard;
    }
    // Darker towards the edge, as stars are.
    let up = sqrt(max(1.0 - dot(in.at, in.at), 0.0));
    return vec4(in.colour * (0.45 + 0.55 * up), cover);
}

@vertex
fn halo_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> DotCorner {
    return dot_corner(vertex, i, REACH);
}

@fragment
fn halo(in: DotCorner) -> @location(0) vec4<f32> {
    let away = max(length(in.at), 1.0);
    // 1 at the dot and 0 at the end.
    let strength = (1.0 / (away * away) - 1.0 / (REACH * REACH)) / (1.0 - 1.0 / (REACH * REACH));
    return vec4(in.colour * glow.halo * max(strength, 0.0), 1.0);
}

struct LineCorner {
    @builtin(position) clip: vec4<f32>,
    @location(0) colour: vec3<f32>,
    // How many pixels from the middle of the line, times the depth, and the depth. Their ratio
    // changes evenly across the picture. `@interpolate(linear)` would do that too, but lavapipe
    // breaks it for lines that leave the picture.
    @location(1) across: vec2<f32>,
    @location(2) @interpolate(flat) half: f32,
}

@vertex
fn line_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> LineCorner {
    let line = lines[i];
    let to_clip = glow.projection * glow.view;
    var a = to_clip * vec4(line.from_place, 1.0);
    var b = to_clip * vec4(line.to_place, 1.0);
    var out: LineCorner;
    // The part that is in front of the camera.
    let near = 1e-4 * max(abs(a.w), abs(b.w));
    if max(a.w, b.w) <= near {
        out.clip = vec4(0.0, 0.0, 2.0, 1.0);
        return out;
    }
    if a.w < near {
        a = mix(a, b, (near - a.w) / (b.w - a.w));
    } else if b.w < near {
        b = mix(b, a, (near - b.w) / (a.w - b.w));
    }
    let along = (b.xy / b.w - a.xy / a.w) * glow.size;
    let long = length(along);
    let forward = select(vec2(1.0, 0.0), along / long, long > 1e-6);
    let side = f32(vertex & 1u) * 2.0 - 1.0;
    // One pixel of room for smooth edges. Lines thinner than a pixel get fainter instead.
    let wide = max(line.width, 1.0);
    out.half = wide * 0.5;
    let across = side * (out.half + 1.0);
    let end = (vertex >> 1u) == 1u;
    let place = select(a, b, end);
    let offset = vec2(-forward.y, forward.x) * across * 2.0 / glow.size;
    out.clip = vec4(place.xy + offset * place.w, place.zw);
    out.across = vec2(across, 1.0) * place.w;
    out.colour = select(line.from_colour, line.to_colour, end) * (line.width / wide);
    return out;
}

@fragment
fn line(in: LineCorner) -> @location(0) vec4<f32> {
    let cover = clamp(in.half + 0.5 - abs(in.across.x / in.across.y), 0.0, 1.0);
    return vec4(in.colour * cover, 1.0);
}
