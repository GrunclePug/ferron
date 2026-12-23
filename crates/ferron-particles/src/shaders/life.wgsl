// Particle life. One step is half a drift, a kick by the forces at that point, and the other half
// of the drift. That is second-order accurate and needs the forces only once.

struct Life {
    radius: f32,      // particles further apart don't notice each other
    core: f32,        // closer than this fraction of the radius, all particles repel
    kick: f32,        // change of speed for a force of 1
    drift: f32,       // way in half a step for a speed of 1, with friction
    decay: f32,       // what friction leaves of the speed after half a step
    pad0: u32,
    pad1: u32,
    pad2: u32,
    // Row by row, how much each species is drawn to each other species.
    attraction: array<vec4<f32>, ROW * MAX_SPECIES>,
}

const MAX_SPECIES: u32 = 16u;
const ROW: u32 = MAX_SPECIES / 4u;

@group(0) @binding(1) var<uniform> life: Life;

// Move for half a step. Friction is solved exactly, so its strength doesn't depend on the time
// step.
fn half_drift(start: Motion) -> Motion {
    var m = moved(start, life.drift);
    m.velocity *= life.decay;
    return m;
}

@compute @workgroup_size(256)
fn drift(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < particle_count() {
        store(id.x, half_drift(load(id.x)));
    }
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
    if i >= particle_count() {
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

    store(i, half_drift(Motion(p, speed_of(i) + force * life.kick)));
    labels[i] = label;
}
