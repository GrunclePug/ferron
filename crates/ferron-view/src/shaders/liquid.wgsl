// Particles of a liquid as one surface: what both 2D and 3D need.

const LOOKS: u32 = 8u;

struct Scene {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    // From the world to what the light sees. 3D only.
    light: mat4x4<f32>,
    eye: vec3<f32>,
    // Between particles.
    spacing: f32,
    towards_light: vec3<f32>,
    floor: f32,
    background: vec3<f32>,
    // Distance between the lines on the floor.
    tile: f32,
    centre: vec3<f32>,
    // How far things are from the centre.
    reach: f32,
    size: vec2<f32>,        // of the picture in pixels
    ahead: f32,             // time since the positions and velocities were true
    things: u32,            // how many
    deep: f32,              // how much liquid light passes to get the colours below
    haze: f32,              // how much of the light that it loses comes back
    fast: f32,              // the speed at which it is whitest, in 2D
    turned: u32,            // whether the picture is for the light
    colours: array<vec4<f32>, LOOKS>,
}

// `Solid` in `solids.rs`: a box with round edges.
struct Thing {
    position: vec3<f32>,
    radius: f32,
    rotation: vec4<f32>,
    half: vec3<f32>,
    border: f32,
    colour: vec3<f32>,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> things: array<Thing>;
@group(0) @binding(2) var<storage, read> positions: array<f32>;
@group(0) @binding(3) var<storage, read> velocities: array<f32>;
@group(0) @binding(4) var<storage, read> labels: array<u32>;

struct Particle {
    at: vec4<f32>,
    speed: f32,
    look: u32,
}

fn particle(i: u32) -> Particle {
    var out: Particle;
    out.at = vec4(0.0, 0.0, 0.0, 1.0);
    var velocity = vec3(0.0);
    for (var axis = 0u; axis < DIM; axis++) {
        velocity[axis] = velocities[i * DIM + axis];
        out.at[axis] = positions[i * DIM + axis] + velocity[axis] * scene.ahead;
    }
    out.speed = length(velocity);
    out.look = labels[i] & 0xffu;
    return out;
}

// Where nothing is drawn.
const NOWHERE = vec4(0.0, 0.0, 2.0, 1.0);

fn side_of(vertex: u32) -> vec2<f32> {
    return vec2(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
}

// One triangle that covers the picture.
@vertex
fn everywhere(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(vertex & 1u) * 4.0 - 1.0, f32(vertex >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn turn_back(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return turn(vec4(-q.xyz, q.w), v);
}

// How far a point is from the surface of a thing, as seen from the thing.
fn outside(thing: Thing, at: vec3<f32>) -> f32 {
    let q = abs(at) - thing.half;
    return length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - thing.radius;
}
