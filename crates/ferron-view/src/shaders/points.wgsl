// Round points from a buffer of positions, flat in 2D and lit like small balls in 3D.

struct Points {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    radius: f32,
    height: f32,        // of the picture in pixels
    fade_start: f32,    // distance from the camera where points start to get darker
    fade_end: f32,      // and where they are darkest
    ahead: f32,         // seconds since the positions and velocities were true
    colours: array<vec4<f32>, 16>,
}

// Smallest radius of a point in pixels. Smaller ones are drawn this large, and in 2D fainter.
const SMALLEST: f32 = 0.75;

@group(0) @binding(0) var<uniform> points: Points;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> velocities: array<f32>;
@group(0) @binding(3) var<storage, read> labels: array<u32>;

struct Corner {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,       // 1 is the edge of the point
    @location(1) @interpolate(flat) colour: vec4<f32>,
}

@vertex
fn corner(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) point: u32,
) -> Corner {
    var position = vec4(0.0, 0.0, 0.0, 1.0);
    for (var axis = 0u; axis < DIM; axis++) {
        let i = point * DIM + axis;
        position[axis] = positions[i] + velocities[i] * points.ahead;
    }
    var centre = points.view * position;
    let w = (points.projection * centre).w;

    // Pixels for each unit of length at this distance.
    let scale = points.projection[1][1] * points.height * 0.5 / w;
    let pixels = points.radius * scale;
    let radius = max(pixels, SMALLEST) / scale;
    // One pixel of room for a smooth edge.
    let quad = radius + 1.0 / scale;
    let side = vec2(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;

    var out: Corner;
    out.clip = points.projection * (centre + vec4(side * quad, 0.0, 0.0));
    if w <= 0.0 {
        // Behind the camera.
        out.clip = vec4(0.0, 0.0, 2.0, 1.0);
    }
    out.at = side * quad / radius;
    // Balls hide each other, so in 3D the only thing between hidden and visible is the edge.
    let faint = select(min(pixels / SMALLEST, 1.0), 1.0, DIM == 3u);
    let far = smoothstep(points.fade_start, points.fade_end, -centre.z);
    let colour = points.colours[labels[point] & 15u].rgb * (1.0 - 0.85 * far);
    out.colour = vec4(colour, faint * faint);
    return out;
}

@fragment
fn fill(in: Corner) -> @location(0) vec4<f32> {
    let distance = length(in.at);
    let cover = clamp((1.0 - distance) / fwidth(distance) + 0.5, 0.0, 1.0);
    if cover <= 0.0 {
        discard;
    }
    var colour = in.colour.rgb;
    if DIM == 3u {
        let normal = vec3(in.at, sqrt(max(1.0 - distance * distance, 0.0)));
        let light = max(dot(normal, normalize(vec3(-0.4, 0.6, 0.7))), 0.0);
        colour *= 0.25 + 0.75 * light;
    }
    return vec4(colour, in.colour.a * cover);
}
