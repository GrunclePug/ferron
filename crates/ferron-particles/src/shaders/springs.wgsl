// Particles tied to each other by springs. One step is half a drift, a kick by the forces at that
// point, and the other half of the drift.

struct Springs {
    gravity: vec4<f32>,
    pull_at: vec4<f32>,      // a point that something pulls towards
    pull_along: vec4<f32>,   // the direction of a line through it, or zero
    pull_velocity: vec4<f32>,
    pull_reach: f32,
    pull_strength: f32,
    pull_drag: f32,
    radius: f32,             // particles closer than this push each other away
    contact: f32,            // how hard they do
    damping: f32,            // force for each unit of speed along a bond or contact
    longest: f32,            // a bond breaks beyond this many times its own length
    time_step: f32,
    drift: f32,              // way in half a step for a speed of 1, with drag
    decay: f32,              // what drag leaves of the speed after half a step
    stiffness: f32,          // multiplies that of all bonds
    pad: u32,
}

@group(0) @binding(1) var<uniform> springs: Springs;
// For each particle, by number, where it is now in the order of the grid.
@group(0) @binding(9) var<storage, read_write> places: array<u32>;
// For each particle, by number: where its bonds begin in this array, and 1 / mass. One more
// beginning after the last. Then three values for each end of a bond: the number of the other
// particle, the length, which is below 0 if the bond is broken, and the stiffness. A hinge has six
// values for each of its three particles: the first four are the number of one of the others with
// HINGE, the length, the stiffness, and the number of the last one. For the particle in the middle
// the first one also has MIDDLE. For the others, the first one is that in the middle.
@group(0) @binding(10) var<storage, read_write> ties: array<u32>;

const HINGE = 1u << 31u;
const MIDDLE = 1u << 30u;

fn half_drift(start: Motion) -> Motion {
    var m = moved(start, springs.drift);
    m.velocity *= springs.decay;
    return m;
}

@compute @workgroup_size(256)
fn drift(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < particle_count() {
        store(id.x, half_drift(load(id.x)));
    }
}

@compute @workgroup_size(256)
fn place(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&near) {
        places[near[id.x].w >> 8u] = id.x;
    }
}

// The acceleration towards the point or line that something pulls to, for a particle at p with
// the velocity v.
fn pulled(p: Vec, v: Vec) -> Vec {
    var way: Vec;
    var along: Vec;
    var change: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        way[axis] = springs.pull_at[axis] - p[axis];
        along[axis] = springs.pull_along[axis];
        change[axis] = springs.pull_velocity[axis] - v[axis];
    }
    way -= along * dot(way, along);
    return (way * springs.pull_strength + change * springs.pull_drag)
        * max(1.0 - length(way) / springs.pull_reach, 0.0);
}

// What the hinge in these ties does to a particle at p.
fn bent(p: Vec, t: u32) -> Vec {
    let rest = bitcast<f32>(ties[t + 1u]);
    if rest < 0.0 {
        return Vec();
    }
    let first = position_of(near[places[ties[t] & ~(HINGE | MIDDLE)]]);
    let second = position_of(near[places[ties[t + 3u]]]);
    let to_first = grid_offset(grid, p, first);
    let in_middle = (ties[t] & MIDDLE) != 0u;
    // The two parts. All three particles see the same lengths, and break together.
    var other = grid_offset(grid, first, second);
    if in_middle {
        other = grid_offset(grid, p, second);
    }
    if max(length(to_first), length(other)) > rest * springs.longest {
        ties[t + 1u] = bitcast<u32>(-1.0);
        return Vec();
    }
    let stiffness = bitcast<f32>(ties[t + 2u]) * springs.stiffness;
    if in_middle {
        return 2.0 * stiffness * (to_first + other);
    }
    return stiffness * (to_first - other);
}

@compute @workgroup_size(256)
fn interact(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= particle_count() {
        return;
    }
    let p = position_of(near[i]);
    var v = speed_of(i);
    let label = near[i].w;
    let number = label >> 8u;

    var force: Vec;
    var next = ties[2u * number];
    let end = ties[2u * number + 2u];
    for (var tie = 0u; tie < 0xffffffffu && next < end; tie++) {
        let t = next;
        next += 3u;
        if (ties[t] & HINGE) != 0u {
            force += bent(p, t);
            next += 3u;
            continue;
        }
        let rest = bitcast<f32>(ties[t + 1u]);
        if rest < 0.0 {
            continue;
        }
        let j = places[ties[t]];
        let offset = grid_offset(grid, p, position_of(near[j]));
        let distance = length(offset);
        if distance > rest * springs.longest {
            // The other end sees the same distance and does the same.
            ties[t + 1u] = bitcast<u32>(-1.0);
            continue;
        }
        if distance > 0.0 {
            let direction = offset / distance;
            let stiffness = bitcast<f32>(ties[t + 2u]) * springs.stiffness;
            force += direction * (stiffness * (distance - rest)
                + springs.damping * dot(speed_of(j) - v, direction));
        }
    }

    let home = grid_coord(grid, p);
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let offset = grid_offset(grid, p, position_of(near[j]));
            let squared = dot(offset, offset);
            // Particles in exactly the same place have no direction to push each other in. This
            // also skips the particle itself.
            if squared < springs.radius * springs.radius && squared > 0.0 {
                let distance = sqrt(squared);
                let direction = offset / distance;
                force += direction * (springs.contact * (distance - springs.radius)
                    + springs.damping * dot(speed_of(j) - v, direction));
            }
        }
    }

    let lightness = bitcast<f32>(ties[2u * number + 1u]);
    if lightness > 0.0 {
        var change = force * lightness + pulled(p, v);
        for (var axis = 0u; axis < DIM; axis++) {
            change[axis] += springs.gravity[axis];
        }
        v += change * springs.time_step;
    }
    store(i, half_drift(Motion(p, v)));
    labels[i] = label;
}
