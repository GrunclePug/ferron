// Cloth in the air, after the immersed boundary method of Peskin. Air and cloth stick together
// where they meet: both get the velocity in between that keeps their momentum.
//
// The numbers are in the units of the air's grid: cells, steps, and the mass of the air in a cell.

struct Wind {
    cells: vec4<u32>,
    // Cells in a row of `solids`, which has one more where there are sides.
    rows: vec4<u32>,
    // 1 for the axes where the box wraps around.
    wraps: vec4<u32>,
    count: u32,
    // From a length and from a speed outside.
    length: f32,
    speed: f32,
    // What one divided by a mass is multiplied with.
    lightness: f32,
    // From momentum in a step to a force on each volume outside.
    force: f32,
    pad: vec3<u32>,
}

@group(0) @binding(0) var<uniform> wind: Wind;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> velocities: array<f32>;
@group(0) @binding(3) var<storage, read_write> labels: array<u32>;
// One divided by the mass, for the number of a particle.
@group(0) @binding(4) var<storage, read_write> lightness: array<f32>;
@group(0) @binding(5) var<storage, read_write> flow: array<f32>;
@group(0) @binding(6) var<storage, read_write> solids: array<u32>;
// For each cell the momentum it gets, and how much cloth is there.
@group(0) @binding(7) var<storage, read_write> sums: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> pushes: array<f32>;

const SCALE = 4194304.0;
const REACH: u32 = select(9u, 27u, DIM == 3u);

struct Meeting {
    // The place in `flow` by cell, or below 0 for none.
    cells: array<i32, REACH>,
    weights: array<f32, REACH>,
}

// How much a cell that is this far away counts. Three cells always add up to 1.
fn part(way: f32) -> f32 {
    let far = abs(way);
    if far <= 0.5 {
        return (1.0 + sqrt(1.0 - 3.0 * far * far)) / 3.0;
    }
    let rest = 1.0 - far;
    return max(5.0 - 3.0 * far - sqrt(max(1.0 - 3.0 * rest * rest, 0.0)), 0.0) / 6.0;
}

// The cells around a particle that have air in them.
fn meet(i: u32) -> Meeting {
    var meeting: Meeting;
    var nearest: IVec;
    var x: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        x[axis] = positions[i * DIM + axis] * wind.length - 0.5;
        nearest[axis] = i32(round(x[axis]));
    }
    var all = 0.0;
    for (var k = 0u; k < REACH; k++) {
        var rest = k;
        var weight = 1.0;
        var place = 0u;
        var solid = 0u;
        var row = 1u;
        var long = 1u;
        for (var axis = 0u; axis < DIM; axis++) {
            var cell = nearest[axis] + i32(rest % 3u) - 1;
            rest /= 3u;
            weight *= part(x[axis] - f32(cell));
            let cells = i32(wind.cells[axis]);
            if wind.wraps[axis] == 1u {
                cell = ((cell % cells) + cells) % cells;
            } else if cell < 0 || cell >= cells {
                weight = 0.0;
                cell = 0;
            }
            place += u32(cell) * row;
            // The layer for the sides comes last.
            solid += u32(cell) * long;
            row *= wind.cells[axis];
            long *= wind.rows[axis];
        }
        // The lowest 16 bits are the distance to something solid.
        let inside = extractBits(bitcast<i32>(solids[solid]), 0u, 16u) <= 0;
        meeting.cells[k] = i32(place);
        meeting.weights[k] = select(weight, 0.0, inside);
        all += meeting.weights[k];
    }
    if all > 0.0 {
        for (var k = 0u; k < REACH; k++) {
            meeting.weights[k] /= all;
        }
    }
    return meeting;
}

@compute @workgroup_size(64)
fn weigh(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= wind.count {
        return;
    }
    let meeting = meet(id.x);
    for (var k = 0u; k < REACH; k++) {
        let place = u32(meeting.cells[k]) * (DIM + 1u) + DIM;
        atomicAdd(&sums[place], i32(round(meeting.weights[k] * SCALE)));
    }
}

@compute @workgroup_size(64)
fn touch(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= wind.count {
        return;
    }
    let meeting = meet(id.x);
    var air: Vec;
    var given = 0.0;
    for (var k = 0u; k < REACH; k++) {
        let place = u32(meeting.cells[k]) * (DIM + 1u);
        for (var axis = 0u; axis < DIM; axis++) {
            air[axis] += meeting.weights[k] * flow[place + axis] * wind.speed;
        }
        given += meeting.weights[k] * f32(atomicLoad(&sums[place + DIM])) / SCALE;
    }
    if given <= 0.0 {
        return;
    }
    // If all cloth around gets the same push, the air here gets faster by `given` for each unit
    // of it, and the particle by `light`. The air moves on with half of its push, and that is
    // what has to be as fast as the cloth: with all of it, wind would seep through.
    let light = lightness[labels[id.x] >> 8u] * wind.lightness;
    var push: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        push[axis] = (air[axis] - velocities[id.x * DIM + axis] * wind.speed) / (0.5 * given + light);
    }
    // The particle gets what the cells lose, to the last digit.
    var got: vec3<i32>;
    for (var k = 0u; k < REACH; k++) {
        let place = u32(meeting.cells[k]) * (DIM + 1u);
        for (var axis = 0u; axis < DIM; axis++) {
            let whole = i32(round(meeting.weights[k] * push[axis] * SCALE));
            got[axis] += whole;
            atomicSub(&sums[place + axis], whole);
        }
    }
    for (var axis = 0u; axis < DIM; axis++) {
        velocities[id.x * DIM + axis] += f32(got[axis]) / SCALE * light / wind.speed;
    }
}

@compute @workgroup_size(256)
fn give(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.y * 65535u * 256u + id.x;
    if cell >= arrayLength(&pushes) / DIM {
        return;
    }
    for (var axis = 0u; axis < DIM; axis++) {
        let whole = atomicLoad(&sums[cell * (DIM + 1u) + axis]);
        pushes[cell * DIM + axis] = f32(whole) / SCALE * wind.force;
    }
}
