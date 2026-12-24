// Very many stars, as small spots of light that add up.

struct Stars {
    // From the bodies to the camera.
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    size: vec2<f32>,    // of the picture in pixels
    // How long a unit of length is in the picture.
    scale: f32,
    axes: u32,
    // How far along their velocities to draw them.
    ahead: f32,
    // Everything moves away from the origin at this rate, which doesn't count as speed.
    flow: f32,
}

// Those that look alike.
struct Group {
    // For the slow, those in between, and the fast.
    colours: array<vec4<f32>, 3>,
    slow: f32,
    fast: f32,
    radius: f32,
    // How bright each is, times its area.
    light: f32,
}

@group(0) @binding(0) var<uniform> stars: Stars;
@group(0) @binding(1) var<storage, read> places: array<f32>;
@group(0) @binding(2) var<storage, read> velocities: array<f32>;
@group(0) @binding(3) var<uniform> look: Group;

// Radius of the smallest spot in pixels. Any smaller, and they would flicker as they move.
const SMALLEST: f32 = 1.3;

struct Corner {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) colour: vec3<f32>,
}

@vertex
fn corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> Corner {
    var place = vec3(0.0);
    var velocity = vec3(0.0);
    for (var axis = 0u; axis < stars.axes; axis++) {
        place[axis] = places[i * stars.axes + axis];
        velocity[axis] = velocities[i * stars.axes + axis];
    }
    let centre = stars.view * vec4(place + velocity * stars.ahead, 1.0);
    let w = (stars.projection * centre).w;
    // Pixels for each unit of length at this distance.
    let scale = stars.projection[1][1] * stars.size.y * 0.5 / w;
    let real = look.radius * stars.scale;
    let radius = max(real, SMALLEST / scale);
    let side = vec2(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
    var out: Corner;
    out.clip = stars.projection * (centre + vec4(side * radius, 0.0, 0.0));
    if w <= 0.0 {
        // Behind the camera.
        out.clip = vec4(0.0, 0.0, 2.0, 1.0);
    }
    out.at = side;

    let speed = length(velocity - place * stars.flow);
    let part = clamp((speed - look.slow) / (look.fast - look.slow), 0.0, 1.0) * 2.0;
    let colour = select(
        mix(look.colours[1], look.colours[2], part - 1.0),
        mix(look.colours[0], look.colours[1], part),
        part < 1.0,
    );
    // The same light in all, however large the spot is. A spot holds a third of what a disc that
    // is as bright as its middle would.
    out.colour = colour.rgb * (3.0 * look.light * stars.scale * stars.scale
        / (3.14159265 * radius * radius));
    return out;
}

@fragment
fn spot(in: Corner) -> @location(0) vec4<f32> {
    let left = max(1.0 - dot(in.at, in.at), 0.0);
    return vec4(in.colour * (left * left), 1.0);
}
