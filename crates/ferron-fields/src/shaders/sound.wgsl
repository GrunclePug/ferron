// Sound: pressure in the middles of cells, and velocity on their faces. Comes after
// `slopes.wgsl`.
//
// A material is the time step by the spacing, divided by the density, and times the stiffness. A
// wall has zeros there, and then how well it takes in sound.

// Inverse density on a face, from what touches it. Densities are averaged there, and in cells
// with two materials. Compliances are averaged, too (Moczo et al. 2002).
fn ease(cell: u32) -> vec2<f32> {
    let share = f32(cell >> 16u & 0xffu) / 255.0;
    let first = cell & 0xffu;
    let second = cell >> 8u & 0xffu;
    if share == 0.0 || is_solid(second) {
        return materials[first].xy;
    }
    if is_solid(first) {
        return materials[second].xy;
    }
    return 1.0 / mix(1.0 / materials[first].xy, 1.0 / materials[second].xy, share);
}

// The same for cell `i`, which has this mark. Most cells hold one material.
fn own_ease(i: u32, mark: u32) -> vec2<f32> {
    if (mark >> BLENDED & 1u) != 0u {
        return ease(cells[i]);
    }
    return materials[mark >> MATERIAL].xy;
}

@compute @workgroup_size(64)
fn push(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    let mark = marks[i];
    for (var axis = 0u; axis < AXES; axis++) {
        if (mark >> axis & 1u) != 0u {
            continue;
        }
        var lightness = materials[mark >> MATERIAL].x;
        if (mark >> (MIXED + axis) & 1u) != 0u {
            let below = step_from(i, id[axis], axis, false, axis).cell;
            lightness = 2.0 / (1.0 / ease(cells[i]).x + 1.0 / ease(cells[below]).x);
        }
        let slope = slope_of_middles(0u, i, id[axis], axis, axis);
        waves[(1u + axis) * count() + i] -= lightness * stretched(slope, id, axis, 0u, 1u);
    }
}

// How much of the sound the walls around a cell take in.
fn soft(id: vec3<u32>, i: u32) -> f32 {
    var sum = 0.0;
    for (var axis = 0u; axis < AXES; axis++) {
        for (var side = 0u; side < 2u; side++) {
            let next = step_from(i, id[axis], axis, side == 1u, axis);
            if !next.wall {
                continue;
            }
            if !wraps(axis) && id[axis] == side * (lattice.size[axis] - 1u) {
                sum += select(lattice.below[axis], lattice.above[axis], side == 1u);
            } else {
                sum += materials[mostly(cells[next.cell])].z;
            }
        }
    }
    return sum;
}

@compute @workgroup_size(64)
fn pull(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    let mark = marks[i];
    if (mark >> SOLID & 1u) != 0u {
        waves[i] = 0.0;
        return;
    }
    var spread = 0.0;
    for (var axis = 0u; axis < AXES; axis++) {
        let slope = slope_of_faces((1u + axis) * count(), i, id[axis], axis, axis);
        spread += stretched(slope, id, axis, 1u, 0u);
    }
    let own = own_ease(i, mark);
    var loss = 0.0;
    if (mark >> BESIDE & 1u) != 0u {
        loss = 0.5 * sqrt(own.x * own.y) * soft(id, i);
    }
    waves[i] = (waves[i] * (1.0 - loss) - own.y * spread) / (1.0 + loss);
}

// Twice the energy in a cell, in units of the spacing by the time step: what is in the pressure
// and what is in the motion. The velocity is half a step behind, so this takes it before and
// after, and gives the sum that the method keeps. Third the highest pressure.
fn measure(id: vec3<u32>, i: u32) -> vec4<f32> {
    let mark = marks[i];
    let own = own_ease(i, mark);
    var motion = 0.0;
    for (var axis = 0u; axis < AXES; axis++) {
        if (mark >> axis & 1u) == 0u {
            var lightness = own.x;
            if (mark >> (MIXED + axis) & 1u) != 0u {
                let below = step_from(i, id[axis], axis, false, axis).cell;
                lightness = 2.0 / (1.0 / own.x + 1.0 / ease(cells[below]).x);
            }
            let speed = waves[(1u + axis) * count() + i];
            let slope = slope_of_middles(0u, i, id[axis], axis, axis);
            motion += speed * (speed / lightness - slope);
        }
    }
    if (mark >> SOLID & 1u) != 0u {
        return vec4(0.0, motion, 0.0, 0.0);
    }
    return vec4(waves[i] * waves[i] / own.y, motion, abs(waves[i]), 0.0);
}

// The power that goes through the lower face of a cell across an axis.
fn flow(id: vec3<u32>, i: u32, axis: u32) -> f32 {
    return on_face(0u, id, axis) * waves[(1u + axis) * count() + i];
}

fn brightness(i: u32) -> f32 {
    return waves[i] * waves[i];
}
