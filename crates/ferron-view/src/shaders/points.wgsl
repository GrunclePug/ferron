// Points from a buffer of positions, flat in 2D and lit in 3D. They are round, or darts that
// point where they are going.

struct Points {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    radius: f32,
    height: f32,        // of the picture in pixels
    fade_start: f32,    // distance from the camera where points start to get darker
    fade_end: f32,      // and where they are darkest
    ahead: f32,         // time since the positions and velocities were true
    dart: u32,          // whether they are darts
    by_direction: u32,  // whether the colour is the direction instead of the label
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
    // Of the picture's x axis in `at`, for the light.
    @location(2) @interpolate(flat) turn: vec2<f32>,
}

const TAU: f32 = 6.283185307179586;

// The colour of a direction, which has a length of 1.
fn direction_colour(d: vec3<f32>) -> vec3<f32> {
    let across = select(d.y, d.z, DIM == 3u);
    let place = fract(atan2(across, d.x) / TAU + 1.0) * 16.0;
    let i = u32(place) & 15u;
    let around = mix(points.colours[i].rgb, points.colours[(i + 1u) & 15u].rgb, fract(place));
    if DIM == 2u {
        return around;
    }
    // Straight up and down there is no way around, so the hue fades there.
    return mix(around, vec3(select(0.08, 0.9, d.y > 0.0)), d.y * d.y * d.y * d.y);
}

@vertex
fn corner(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) point: u32,
) -> Corner {
    var position = vec4(0.0, 0.0, 0.0, 1.0);
    var velocity = vec4(0.0);
    for (var axis = 0u; axis < DIM; axis++) {
        let i = point * DIM + axis;
        velocity[axis] = velocities[i];
        position[axis] = positions[i] + velocities[i] * points.ahead;
    }
    let speed = length(velocity);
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
    // Along x and y of the picture. Darts turn.
    var forward = vec2(1.0, 0.0);
    // How long a dart looks: shorter when it comes this way or goes away.
    var long = 1.0;
    if points.dart == 1u && speed > 0.0 {
        let seen = (points.view * velocity).xy / speed;
        let shown = length(seen);
        if shown > 1e-4 {
            forward = seen / shown;
        }
        long = max(shown, 0.45);
    }
    let corner = side * quad * vec2(long, 1.0);
    let place = corner.x * forward + corner.y * vec2(-forward.y, forward.x);
    out.turn = vec2(forward.x, -forward.y);
    out.clip = points.projection * (centre + vec4(place, 0.0, 0.0));
    if w <= 0.0 {
        // Behind the camera.
        out.clip = vec4(0.0, 0.0, 2.0, 1.0);
    }
    out.at = side * quad / radius;
    // Balls hide each other, so in 3D the only thing between hidden and visible is the edge.
    let faint = select(min(pixels / SMALLEST, 1.0), 1.0, DIM == 3u);
    let far = smoothstep(points.fade_start, points.fade_end, -centre.z);
    var colour = points.colours[labels[point] & 15u].rgb;
    if points.by_direction == 1u && speed > 0.0 {
        colour = direction_colour(velocity.xyz / speed);
    }
    out.colour = vec4(colour * (1.0 - 0.85 * far), faint * faint);
    return out;
}

@fragment
fn fill(in: Corner) -> @location(0) vec4<f32> {
    // How far inside the outline.
    var inside = 1.0 - length(in.at);
    var normal = vec3(in.at, sqrt(max(1.0 - dot(in.at, in.at), 0.0)));
    if points.dart == 1u {
        // The tip is at (1, 0), the ends of the wings at (-0.8, +-0.6), and the notch between
        // them at (-0.45, 0).
        let y = abs(in.at.y);
        let edge = ((1.0 - in.at.x) * 0.6 - y * 1.8) / 1.897;
        let notch = ((in.at.x + 0.45) * 0.6 + y * 0.35) / 0.695;
        inside = min(edge, notch);
        // Folded along the middle.
        normal = normalize(vec3(0.0, sign(in.at.y) * 0.7, 1.0));
    }
    let cover = clamp(inside / fwidth(inside) + 0.5, 0.0, 1.0);
    if cover <= 0.0 {
        discard;
    }
    var colour = in.colour.rgb;
    if DIM == 3u {
        let seen = vec3(
            dot(normal.xy, in.turn),
            normal.y * in.turn.x - normal.x * in.turn.y,
            normal.z,
        );
        let light = max(dot(seen, normalize(vec3(-0.4, 0.6, 0.7))), 0.0);
        colour *= 0.25 + 0.75 * light;
    }
    return vec4(colour, in.colour.a * cover);
}
