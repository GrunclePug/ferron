// Letting parked particles back in.

struct Spout {
    place: vec4<f32>,
    velocity: vec4<f32>,
    kind: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct Spouts {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    places: array<Spout>,
}

@group(0) @binding(33) var<storage, read_write> waiting: array<u32>;
@group(0) @binding(34) var<storage, read> spouts: Spouts;

// A prefix sum then turns this into how many are ahead in the queue.
@compute @workgroup_size(256)
fn queue(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < liquid.count {
        waiting[id.x] = u32((labels[id.x] & 0xffu) == PARKED);
    }
}

@compute @workgroup_size(256)
fn pour(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count || (labels[i] & 0xffu) != PARKED || waiting[i] >= spouts.count {
        return;
    }
    let spout = spouts.places[waiting[i]];
    for (var axis = 0u; axis < DIM; axis++) {
        positions[i * DIM + axis] = spout.place[axis];
        velocities[i * DIM + axis] = spout.velocity[axis];
    }
    labels[i] = (labels[i] & 0xffffff00u) | spout.kind;
    memory[i] = vec2(0.0);
}
