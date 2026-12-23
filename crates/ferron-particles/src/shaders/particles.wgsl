// What all particle simulations share. A step is:
//
// 1. drift: move the particles for the first half of the step, if the rules do that.
// 2. The grid sorts the particles by cell.
// 3. gather: copy them in that order, so that neighbours are next to each other in memory.
// 4. interact: look at the neighbours of each particle, and move it.
//
// The particles stay in the order of the last sort. Their numbers move along with them. `drift`
// and `interact` are in the shader of the rules, with their uniform at binding 1.

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(2) var<storage, read_write> positions: array<f32>;
@group(0) @binding(3) var<storage, read_write> velocities: array<f32>;
// Species in the lowest 8 bits, then the number of the particle.
@group(0) @binding(4) var<storage, read_write> labels: array<u32>;
@group(0) @binding(5) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read> starts: array<u32>;
@group(0) @binding(7) var<storage, read_write> near: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> speeds: array<f32>;

struct Motion {
    position: Vec,
    velocity: Vec,
}

fn particle_count() -> u32 {
    return arrayLength(&positions) / DIM;
}

fn load(i: u32) -> Motion {
    var m: Motion;
    for (var axis = 0u; axis < DIM; axis++) {
        m.position[axis] = positions[i * DIM + axis];
        m.velocity[axis] = velocities[i * DIM + axis];
    }
    return m;
}

fn store(i: u32, m: Motion) {
    for (var axis = 0u; axis < DIM; axis++) {
        positions[i * DIM + axis] = m.position[axis];
        velocities[i * DIM + axis] = m.velocity[axis];
    }
}

// Move by `way` for each unit of speed. Walls bounce particles back.
fn moved(start: Motion, way: f32) -> Motion {
    var m = Motion(start.position + start.velocity * way, start.velocity);
    for (var axis = 0u; axis < DIM; axis++) {
        let lower = grid.lower[axis];
        let size = grid.size[axis];
        let x = m.position[axis] - lower;
        if grid.wrap[axis] == 1u {
            m.position[axis] -= floor(x / size) * size;
        } else if x < 0.0 {
            m.position[axis] = lower + min(-x, size);
            m.velocity[axis] = -m.velocity[axis];
        } else if x > size {
            m.position[axis] = lower + max(2.0 * size - x, 0.0);
            m.velocity[axis] = -m.velocity[axis];
        }
    }
    return m;
}

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= particle_count() {
        return;
    }
    let from_slot = order[i];
    var copy = vec4(0u, 0u, 0u, labels[from_slot]);
    for (var axis = 0u; axis < DIM; axis++) {
        copy[axis] = bitcast<u32>(positions[from_slot * DIM + axis]);
        speeds[i * DIM + axis] = velocities[from_slot * DIM + axis];
    }
    near[i] = copy;
}

fn position_of(copy: vec4<u32>) -> Vec {
    let position = bitcast<vec4<f32>>(copy);
    var p: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        p[axis] = position[axis];
    }
    return p;
}

fn speed_of(j: u32) -> Vec {
    var v: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        v[axis] = speeds[j * DIM + axis];
    }
    return v;
}

