// Particle life. One step is half a drift, a kick by the forces at that point, and the other half
// of the drift. That is second-order accurate and needs the forces only once.
//
// 1. drift: move every particle for half a step.
// 2. The grid sorts the particles by cell.
// 3. gather: copy them in that order, so that neighbours are next to each other in memory.
// 4. interact: add up the forces on each particle, kick it, and move it for the other half.
//
// The particles stay in the order of the last sort. Their numbers move along with them.

struct Life {
    radius: f32,      // particles further apart don't notice each other
    core: f32,        // closer than this fraction of the radius, all particles repel
    kick: f32,        // change of speed for a force of 1
    drift: f32,       // way in half a step for a speed of 1, with friction
    decay: f32,       // what friction leaves of the speed after half a step
    count: u32,
    pad0: u32,
    pad1: u32,
    // Row by row, how much each species is drawn to each other species.
    attraction: array<vec4<f32>, ROW * MAX_SPECIES>,
}

const MAX_SPECIES: u32 = 16u;
const ROW: u32 = MAX_SPECIES / 4u;

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<uniform> life: Life;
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

// Move for half a step. Friction is solved exactly, so its strength doesn't depend on the time
// step. Walls bounce particles back.
fn half_drift(start: Motion) -> Motion {
    var m = Motion(start.position + start.velocity * life.drift, start.velocity * life.decay);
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

fn store(i: u32, m: Motion) {
    for (var axis = 0u; axis < DIM; axis++) {
        positions[i * DIM + axis] = m.position[axis];
        velocities[i * DIM + axis] = m.velocity[axis];
    }
}

@compute @workgroup_size(256)
fn drift(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= life.count {
        return;
    }
    var m: Motion;
    for (var axis = 0u; axis < DIM; axis++) {
        m.position[axis] = positions[i * DIM + axis];
        m.velocity[axis] = velocities[i * DIM + axis];
    }
    store(i, half_drift(m));
}

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= life.count {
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

// The pull towards a particle at `distance`, as a fraction of the radius.
fn pull(distance: f32, attraction: f32) -> f32 {
    if distance < life.core {
        return distance / life.core - 1.0;
    }
    return attraction * (1.0 - abs(2.0 * distance - 1.0 - life.core) / (1.0 - life.core));
}

@compute @workgroup_size(256)
fn interact(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= life.count {
        return;
    }
    let p = position_of(near[i]);
    let label = near[i].w;
    let species = label & 0xffu;
    var row: array<vec4<f32>, ROW>;
    for (var k = 0u; k < ROW; k++) {
        row[k] = life.attraction[species * ROW + k];
    }

    var force: Vec;
    let home = grid_coord(grid, p);
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let other = near[j];
            let offset = grid_offset(grid, p, position_of(other));
            let squared = dot(offset, offset);
            // Particles in exactly the same place don't push each other: there is no direction
            // to do it in. This also skips the particle itself.
            if squared < life.radius * life.radius && squared > 0.0 {
                let whom = other.w & 0xffu;
                let distance = sqrt(squared);
                force += offset / distance
                    * pull(distance / life.radius, row[whom / 4u][whom % 4u]);
            }
        }
    }

    var m: Motion;
    m.position = p;
    for (var axis = 0u; axis < DIM; axis++) {
        m.velocity[axis] = speeds[i * DIM + axis];
    }
    m.velocity += force * life.kick;
    store(i, half_drift(m));
    labels[i] = label;
}
