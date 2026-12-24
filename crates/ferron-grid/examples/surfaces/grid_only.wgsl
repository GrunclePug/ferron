// Ways to find or improve a surface that only look at nodes.
//
// Needs FACTOR in front.

struct Task {
    lower: vec4<f32>,  // the first node, and the distance between nodes
    nodes: vec4<u32>,  // along each axis, and the number of particles
    spacing: f32,
    reach: f32,
    level: f32,
    around: f32,
}

@group(0) @binding(1) var<uniform> task: Task;
@group(0) @binding(4) var<storage, read> positions: array<f32>;
@group(0) @binding(7) var<storage, read_write> values: array<f32>;
@group(0) @binding(8) var<storage, read_write> others: array<f32>;
@group(0) @binding(9) var<storage, read_write> counts: array<atomic<u32>>;

fn node_of(at: vec3<i32>) -> u32 {
    let inside = vec3<u32>(clamp(at, vec3(0), vec3<i32>(task.nodes.xyz) - 1));
    return inside.x + task.nodes.x * (inside.y + task.nodes.y * inside.z);
}

// One step of smoothing: every node moves towards the mean of its neighbours, or away from it.
// Doing both in turn keeps the volume (Taubin 1995).
@compute @workgroup_size(64)
fn even_out(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= task.nodes.xyz) {
        return;
    }
    let at = vec3<i32>(id);
    let own = others[node_of(at)];
    var sum = 0.0;
    for (var axis = 0u; axis < 3u; axis++) {
        var step = vec3(0);
        step[axis] = 1;
        sum += others[node_of(at - step)] + others[node_of(at + step)];
    }
    values[node_of(at)] = own + FACTOR * (sum / 6.0 - own);
}

// Counting particles (Quispe and Paiva 2022).
@compute @workgroup_size(256)
fn tally(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < task.nodes.w {
        let place = vec3(positions[3u * i], positions[3u * i + 1u], positions[3u * i + 2u]);
        let at = vec3<i32>(floor((place - task.lower.xyz) / task.lower.w + 0.5));
        atomicAdd(&counts[node_of(at)], 1u);
    }
}

// How many particles there are in a full cell, or 1 if cells are smaller than that.
fn usual() -> f32 {
    let nodes = task.lower.w / task.spacing;
    return max(nodes * nodes * nodes, 1.0);
}

@compute @workgroup_size(64)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= task.nodes.xyz) {
        return;
    }
    var sum = 0.0;
    for (var k = 0u; k < 27u; k++) {
        let to = vec3<i32>(vec3(k % 3u, k / 3u % 3u, k / 9u)) - 1;
        let count = f32(atomicLoad(&counts[node_of(vec3<i32>(id) + to)]));
        sum += min(count, usual()) / usual();
    }
    others[node_of(vec3<i32>(id))] = sum / 27.0;
}

@compute @workgroup_size(64)
fn soften(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= task.nodes.xyz) {
        return;
    }
    var sum = 0.0;
    var weights = 0.0;
    for (var k = 0u; k < 125u; k++) {
        let to = vec3<i32>(vec3(k % 5u, k / 5u % 5u, k / 25u)) - 2;
        let weight = exp(-0.5 * f32(dot(to, to)) / (1.2 * 1.2));
        sum += weight * others[node_of(vec3<i32>(id) + to)];
        weights += weight;
    }
    let part = task.lower.w / task.spacing;
    let whole = min(part * part * part, 1.0);
    values[node_of(vec3<i32>(id))] = (task.level - sum / weights / whole) * task.spacing;
}
