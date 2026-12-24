// Slopes of a wave along an axis. Comes after `lattice.wgsl`.
//
// Behind a wall the wave goes on as in a mirror. That keeps its energy, whatever form the walls
// have, and is exact for flat ones.

@group(0) @binding(3) var<storage, read_write> marks: array<u32>;

// The cell behind the upper or lower face of a cell.
struct Step {
    face: u32,
    cell: u32,
    at: u32,
    wall: bool,
}

fn step_from(i: u32, at: u32, axis: u32, up: bool, part: u32) -> Step {
    let far = stride(axis);
    let last = lattice.size[axis] - 1u;
    var next: Step;
    if up {
        next.at = select(at + 1u, 0u, at == last);
        next.cell = select(i + far, i - last * far, at == last);
        next.face = next.cell;
        next.wall = at == last && !wraps(axis);
    } else {
        next.at = select(at - 1u, last, at == 0u);
        next.cell = select(i - far, i + last * far, at == 0u);
        next.face = i;
    }
    next.wall = next.wall || (marks[next.face] >> part & 1u) != 0u;
    return next;
}

// The slope in the middle of cell `i`, which is number `at` along `axis`, of the values on faces
// that start at `first`. They are 0 where bit `part` of a mark is set.
fn slope_of_faces(first: u32, i: u32, at: u32, axis: u32, part: u32) -> f32 {
    var sum = 0.0;
    if (marks[i] >> (CLEAR + axis) & 1u) != 0u {
        let far = stride(axis);
        let own = first + i;
        for (var j = 0u; j < REACH; j++) {
            sum += lattice.weights[j] * (waves[own + (j + 1u) * far] - waves[own - j * far]);
        }
        return sum;
    }
    for (var side = 0u; side < 2u; side++) {
        var up = side == 0u;
        var sign = select(-1.0, 1.0, up);
        var here = i;
        var number = at;
        for (var j = 0u; j < REACH; j++) {
            let next = step_from(here, number, axis, up, part);
            if next.wall {
                up = !up;
                sign = -sign;
            } else {
                sum += lattice.weights[j] * sign * waves[first + next.face];
                here = next.cell;
                number = next.at;
            }
        }
    }
    return sum;
}

// The same on the lower face of the cell, which isn't a wall, for values in the middles of cells.
fn slope_of_middles(first: u32, i: u32, at: u32, axis: u32, part: u32) -> f32 {
    var sum = 0.0;
    if (marks[i] >> (CLEAR + axis) & 1u) != 0u {
        let far = stride(axis);
        let own = first + i;
        for (var j = 0u; j < REACH; j++) {
            sum += lattice.weights[j] * (waves[own + j * far] - waves[own - (j + 1u) * far]);
        }
        return sum;
    }
    for (var side = 0u; side < 2u; side++) {
        var up = side == 0u;
        let sign = select(-1.0, 1.0, up);
        var here = i;
        var number = at;
        if !up {
            let below = step_from(i, at, axis, false, part);
            here = below.cell;
            number = below.at;
        }
        for (var j = 0u; j < REACH; j++) {
            sum += lattice.weights[j] * sign * waves[first + here];
            let next = step_from(here, number, axis, up, part);
            if next.wall {
                up = !up;
            } else {
                here = next.cell;
                number = next.at;
            }
        }
    }
    return sum;
}

// A slope as it is in an open edge, where waves fade away without coming back (Roden and Gedney
// 2000). `slot` tells apart the slopes that need their own memory. `side` is 0 in the middle of a
// cell and 1 on its lower face.
fn stretched(slope: f32, id: vec3<u32>, axis: u32, slot: u32, side: u32) -> f32 {
    let at = id[axis];
    let deep = lattice.depth;
    let size = lattice.size[axis];
    var k = 0u;
    if (lattice.edges >> (2u * axis) & 1u) != 0u && at < deep {
        k = at;
    } else if (lattice.edges >> (2u * axis + 1u) & 1u) != 0u && at + deep >= size {
        k = at + 2u * deep - size;
    } else {
        return slope;
    }
    let a = (axis + 1u) % 3u;
    let b = (axis + 2u) % 3u;
    let across = id[a] + lattice.size[a] * (id[b] + lattice.size[b] * slot);
    let i = lattice.memory[axis] + across * 2u * deep + k;
    let layer = layers[2u * k + side];
    let kept = layer.x * memory[i] + layer.y * slope;
    memory[i] = kept;
    return layer.z * slope + kept;
}

// What values in the middles of cells are on the lower face of a cell, far from walls.
fn on_face(first: u32, id: vec3<u32>, axis: u32) -> f32 {
    const WEIGHTS = array<f32, 4>(1225.0 / 2048.0, -245.0 / 2048.0, 49.0 / 2048.0, -5.0 / 2048.0);
    let size = lattice.size[axis];
    var sum = 0.0;
    for (var j = 0u; j < 4u; j++) {
        var above = id;
        var below = id;
        above[axis] = id[axis] + j;
        below[axis] = id[axis] + size - j - 1u;
        if wraps(axis) {
            above[axis] %= size;
            below[axis] %= size;
        } else {
            above[axis] = min(above[axis], size - 1u);
            below[axis] = max(below[axis], size) - size;
        }
        sum += WEIGHTS[j] * (waves[first + index(above)] + waves[first + index(below)]);
    }
    return sum;
}
