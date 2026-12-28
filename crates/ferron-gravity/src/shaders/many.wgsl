// What all shaders for many bodies share, and the step itself.
//
// Nothing changes for good before the last pass, `finish`. If something ran out of room on the
// way there, the step does nothing at all.

// `Settings` in many.rs.
struct Settings {
    count: u32,
    // Planes of nodes, without the root above them.
    planes: u32,
    // Most bodies in a node of the lowest plane.
    leaf: u32,
    time_step: f32,
    gravity: f32,
    softening_squared: f32,
    // Two nodes are looked at more closely when their sizes together, by their distance, have at
    // least this square.
    opening_squared: f32,
    // 1, or 0 for only finding out what the bodies feel.
    counts: u32,
}

// More than there can be of anything. Loops that skip some say with it that they end: see `Doubts` in ferron-gpu.
const MOST: u32 = 1u << 30u;

@group(0) @binding(0) var<uniform> settings: Settings;
// Sorted along the curve, with the mass at the end.
@group(0) @binding(2) var<storage, read_write> bodies: array<vec4<f32>>;
@group(0) @binding(17) var<storage, read_write> order: array<u32>;
// These are in the order of the caller.
@group(0) @binding(18) var<storage, read_write> places: array<f32>;
@group(0) @binding(19) var<storage, read_write> masses: array<f32>;
@group(0) @binding(20) var<storage, read_write> velocities: array<f32>;
// With the potential at the end.
@group(0) @binding(21) var<storage, read_write> accelerations: array<vec4<f32>>;
// The same, but sorted and without the constant of gravity.
@group(0) @binding(16) var<storage, read_write> forces: array<vec4<f32>>;

// The first numbers in `tree`: how many nodes each plane has.
// Then whether something ran out of room, and how many steps are done.
const FAILED: u32 = 16u;
const STEPS: u32 = 17u;
// How many nodes each plane would need, and how long its list would be.
const NEEDED_NODES: u32 = 32u;
const NEEDED_LIST: u32 = 48u;
// From here on, where the children of each node start. Those of the lowest plane are bodies.
const CHILDREN: u32 = 64u;
@group(0) @binding(6) var<storage, read_write> tree: array<u32>;

fn velocity_of(i: u32) -> Vec {
    var velocity: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        velocity[axis] = velocities[i * DIM + axis];
    }
    return velocity;
}

// Where a body is at the end of the step.
fn ahead(i: u32) -> Vec {
    var place: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        place[axis] = places[i * DIM + axis];
    }
    let half = 0.5 * settings.time_step;
    return place + (velocity_of(i) + part(accelerations[i]) * half) * settings.time_step;
}

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < settings.count {
        let i = order[id.x];
        bodies[id.x] = whole(ahead(i), masses[i]);
    }
}

@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.count || tree[FAILED] != 0u {
        return;
    }
    let i = order[id.x];
    let place = part(bodies[id.x]);
    let force = forces[id.x] * settings.gravity;
    let half = 0.5 * settings.time_step;
    let velocity = velocity_of(i) + (part(accelerations[i]) + part(force)) * half;
    for (var axis = 0u; axis < DIM; axis++) {
        places[i * DIM + axis] = place[axis];
        velocities[i * DIM + axis] = velocity[axis];
    }
    accelerations[i] = force;
    if id.x == 0u {
        tree[STEPS] += settings.counts;
    }
}

// What a body does to another: the acceleration, and the potential. Nothing at all to one in the
// same place, so that a body can be asked about itself.
fn pull(from_here: Vec, mass: f32) -> vec4<f32> {
    let squared = dot(from_here, from_here);
    let near = select(0.0, inverseSqrt(squared + settings.softening_squared), squared > 0.0);
    let potential = mass * near;
    return whole(from_here * (potential * near * near), potential);
}

// Four at once keep a graphics card far busier than one.
fn pull_four(place: Vec, a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> vec4<f32> {
    return pull(part(a) - place, a.w) + pull(part(b) - place, b.w)
        + pull(part(c) - place, c.w) + pull(part(d) - place, d.w);
}

// A copy of some bodies that is close to all threads (Nyland, Harris and Prins 2007).
var<workgroup> tile: array<vec4<f32>, 256>;

// The plain way: every body and every other.
@compute @workgroup_size(256)
fn each_pair(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let place = part(bodies[id.x]);
    var force = vec4(0.0);
    for (var first = 0u; first < min(settings.count, MOST); first += 256u) {
        tile[thread] = vec4(0.0);
        if first + thread < settings.count {
            tile[thread] = bodies[first + thread];
        }
        workgroupBarrier();
        for (var j = 0u; j < 256u; j += 4u) {
            force += pull_four(place, tile[j], tile[j + 1u], tile[j + 2u], tile[j + 3u]);
        }
        workgroupBarrier();
    }
    if id.x < settings.count {
        forces[id.x] = force;
    }
}
