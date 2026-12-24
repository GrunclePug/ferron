// What drawing matter made of grains has in common in 2D and 3D. `DIM` comes from `prelude`.

// `Look` in `matter.rs`.
struct Look {
    colour: vec3<f32>,
    // How much brighter or darker single grains are.
    grainy: f32,
    // How far the surface is smoothed, in radii of a grain.
    soft: f32,
    gloss: f32,
    // How deep one can look into it. 0 if it is opaque.
    clear: f32,
    // How much of the light that it stops comes back out.
    milky: f32,
}

// `Uniform` in `matter.rs`.
struct Scene {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    // From the camera to the world.
    back: mat4x4<f32>,
    // From the world to the shadow map.
    light: mat4x4<f32>,
    towards_light: vec3<f32>,
    // Of a grain.
    radius: f32,
    background: vec3<f32>,
    // Height of the floor.
    floor: f32,
    centre: vec3<f32>,
    // How far from the centre things cast shadows.
    reach: f32,
    // Of the picture before it is made smaller, in pixels.
    size: vec2<f32>,
    // Side of a pixel of the shadow map in the world.
    texel: f32,
    // The speed with the last colour of the ramp, or 0 to show the colours of the grains.
    top_speed: f32,
    // Distance between the lines on the floor.
    lines: f32,
    // How many of the pixels along each side become one.
    fine: u32,
    _pad: vec2<f32>,
    looks: array<Look, 16>,
}

@group(0) @binding(0) var<uniform> scene: Scene;

@group(1) @binding(0) var<storage, read> positions: array<f32>;
@group(1) @binding(1) var<storage, read> velocities: array<f32>;
// The material in the lowest 4 bits, and the number of the grain from the 8th bit on.
@group(1) @binding(2) var<storage, read> labels: array<u32>;
// For each number a colour, as strong as its fourth part says.
@group(1) @binding(3) var<storage, read> colours: array<u32>;

@group(2) @binding(0) var first: texture_2d<f32>;
@group(2) @binding(1) var second: texture_2d<f32>;

fn place(grain: u32) -> vec3<f32> {
    var out = vec3(0.0);
    for (var axis = 0u; axis < DIM; axis++) {
        out[axis] = positions[grain * DIM + axis];
    }
    return out;
}

fn speed(grain: u32) -> f32 {
    var sum = 0.0;
    for (var axis = 0u; axis < DIM; axis++) {
        let v = velocities[grain * DIM + axis];
        sum += v * v;
    }
    return sqrt(sum);
}

// A number from 0 to 1 that looks random (the finisher of MurmurHash3).
fn random(number: u32) -> f32 {
    var h = number + 1u;
    h = (h ^ (h >> 16u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    return f32((h ^ (h >> 16u)) >> 8u) / 16777216.0;
}

// From dark blue for what rests to yellow for what is fast.
fn ramp(part: f32) -> vec3<f32> {
    var stops = array(
        vec3(0.03, 0.05, 0.24), vec3(0.03, 0.25, 0.48), vec3(0.10, 0.55, 0.38),
        vec3(0.75, 0.75, 0.10), vec3(1.0, 0.95, 0.65),
    );
    let at = clamp(part, 0.0, 1.0) * 4.0;
    let i = min(u32(at), 3u);
    return mix(stops[i], stops[i + 1u], at - f32(i));
}

fn colour_of(grain: u32) -> vec3<f32> {
    let label = labels[grain];
    let number = label >> 8u;
    let look = scene.looks[label & 15u];
    let own = unpack4x8unorm(colours[number]);
    var colour = mix(look.colour, own.rgb * own.rgb, own.a);
    if scene.top_speed > 0.0 {
        colour = ramp(speed(grain) / scene.top_speed);
    }
    return colour * (1.0 + look.grainy * (2.0 * random(number) - 1.0));
}

// The colour of a grain, and its material as the fourth part. Dark colours get more of the 8 bits.
fn tint_of(grain: u32) -> vec4<f32> {
    let material = f32(labels[grain] & 15u);
    return vec4(sqrt(clamp(colour_of(grain), vec3(0.0), vec3(1.0))), material / 15.0);
}

fn material_of(tint: vec4<f32>) -> u32 {
    return u32(round(tint.a * 15.0));
}

// `Vertex` and `Solid` in `solids.rs`.
struct Corner {
    @location(0) core: vec3<f32>,
    @location(1) round: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) part: f32,
    @location(4) position: vec3<f32>,
    @location(5) radius: f32,
    @location(6) rotation: vec4<f32>,
    @location(7) half: vec3<f32>,
    @location(8) border: f32,
    @location(9) colour: vec3<f32>,
}

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// A triangle that covers the picture.
@vertex
fn all_of_it(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2(f32((vertex & 1u) << 2u), f32((vertex & 2u) << 1u));
    return vec4(corner - 1.0, 0.0, 1.0);
}

// The mean of the pixels that become one.
@fragment
fn finish(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let corner = vec2<u32>(at.xy) * scene.fine;
    var sum = vec3(0.0);
    for (var y = 0u; y < scene.fine; y++) {
        for (var x = 0u; x < scene.fine; x++) {
            // What is too bright for the screen would make edges rough.
            sum += clamp(textureLoad(first, corner + vec2(x, y), 0).rgb, vec3(0.0), vec3(1.0));
        }
    }
    return vec4(sum / f32(scene.fine * scene.fine), 1.0);
}
