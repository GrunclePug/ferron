// Draws what is smaller than a pixel: stars, and planets far away. Each has the light that it
// should have, spread over a small spot. What is in front of them dims them.

struct Dots {
    // The camera's right, up and back in space.
    right: vec4<f32>,
    up: vec4<f32>,
    back: vec4<f32>,
    // Half of the picture's width and height at a distance of 1, and one over its size in pixels.
    half: vec4<f32>,
    // How much brighter to draw all but the Sun.
    more: vec4<f32>,
}

struct Dot {
    // Its direction in space.
    place: vec4<f32>,
    // Its light, against sunlight at the distance of the Earth, and 1 for the Sun.
    light: vec4<f32>,
}

@group(0) @binding(0) var<uniform> dots: Dots;
@group(0) @binding(1) var<storage, read> list: array<Dot>;

struct Corner {
    @builtin(position) place: vec4<f32>,
    // From the middle of the spot, in pixels.
    @location(0) off: vec2<f32>,
    @location(1) @interpolate(flat) light: vec3<f32>,
}

const REACH: f32 = 4.0;
const PI: f32 = 3.14159265;

@vertex
fn spread(@builtin(vertex_index) corner: u32, @builtin(instance_index) index: u32) -> Corner {
    let it = list[index];
    let ahead = -dot(it.place.xyz, dots.back.xyz);
    if ahead <= 1e-6 {
        return Corner(vec4(0.0, 0.0, 2.0, 1.0), vec2(0.0), vec3(0.0));
    }
    let place = vec2(dot(it.place.xyz, dots.right.xyz), dot(it.place.xyz, dots.up.xyz))
        / (ahead * dots.half.xy);
    let off = (vec2<f32>(vec2(corner & 1u, corner >> 1u)) * 2.0 - 1.0) * REACH;
    // The angle that a pixel covers.
    let pixel = 4.0 * dots.half.x * dots.half.y * dots.half.z * dots.half.w;
    return Corner(
        vec4(place + off * dots.half.zw * 2.0, 0.0, 1.0),
        off,
        it.light.rgb * mix(dots.more.x, 1.0, it.light.w) * PI / pixel,
    );
}

@fragment
fn glow(at: Corner) -> @location(0) vec4<f32> {
    const WIDE: f32 = 0.7;
    let part = exp(-dot(at.off, at.off) / (2.0 * WIDE * WIDE)) / (2.0 * PI * WIDE * WIDE);
    return vec4(at.light * part, 0.0);
}
