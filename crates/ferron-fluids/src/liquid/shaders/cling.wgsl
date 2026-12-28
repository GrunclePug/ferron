// Solids that the liquid moves, in a liquid that is so thick that viscosity has to be solved for.
//
// Like the pressure, the drag would throw light solids around if it came one step late. But here all
// equations are linear, so the speed of the solids can be taken out of them. For given velocities of
// the liquid, a solid with the velocity u ends up with
//
//     u + answer * drag(velocities, u)
//
// where the answer is a matrix that says what an impulse does to a solid that is also held back by
// the drag. With that in every round, conjugate gradients never see the solids at all.

// Six numbers for each sample, in their first order: how much the drag on it grows with its speed.
// It only acts along the line to each particle, so that is a symmetric matrix: xx, yy and zz, then
// xy, xz and yz. The fourth number is 1 for samples of free solids with a particle nearby.
struct Cling {
    straight: vec4<f32>,
    across: vec4<f32>,
}

@group(0) @binding(40) var<storage, read_write> clings: array<Cling>;
// Rows of six numbers for each solid.
@group(0) @binding(41) var<storage, read_write> answers: array<array<array<f32, 6>, 6>>;

// The impulse on a sample for a particle at -x that moves like this, seen from the sample.
fn dragged(j: u32, x: Vec, difference: Vec, sample: vec4<f32>, motion: vec4<f32>) -> Vec {
    let sticky = liquid.kinds[kind_of(near[j])].viscosity
        * unpack2x16unorm(bitcast<u32>(motion.w)).y;
    let q = length(x) / liquid.reach;
    return -wall_drag(x, q, difference, sticky) * (sample.w * liquid.volume * liquid.time_step);
}

@compute @workgroup_size(256)
fn cling(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= liquid.walls {
        return;
    }
    let slot = wall_order[id.x];
    var sums: Cling;
    if heaves[owners[slot]].inverse_mass.w > 0.0 {
        let sample = wall_near[id.x];
        let at = vec_of(sample);
        let home = grid_coord(grid, at);
        for (var k = 0u; k < RANGES; k++) {
            let cells = grid_range(grid, home, k);
            for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
                let x = -way(position_of(near[j]), at);
                let squared = dot(x, x);
                if squared < liquid.reach * liquid.reach && !is_parked(near[j]) {
                    // The drag on something that moves with x is along x, too.
                    let drag = dragged(j, x, x, sample, wall_speed[id.x]);
                    let size = dot(drag, x) / max(squared * squared, 1e-30);
                    let v = wide(x, 0.0).xyz;
                    sums.straight += vec4(v * v * size, 0.0);
                    sums.across += vec4(vec3(v.x * v.y, v.x * v.z, v.y * v.z) * size, 0.0);
                    sums.straight.w = 1.0;
                }
            }
        }
    }
    clings[slot] = sums;
}

var<workgroup> tallies: array<array<f32, 21>, 64>;

// One workgroup for each solid.
@compute @workgroup_size(64)
fn answer(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let solid = group.x;
    if heaves[solid].inverse_mass.w == 0.0 {
        return;
    }
    // By how much each speed of the solid is held back by each: first along, then around the axes.
    let stretch = stretches[solid];
    let middle = heaves[solid].middle.xyz - poses[solid].place.xyz;
    var sums: array<f32, 21>;
    for (var i = stretch.first + thread; i < min(stretch.end, MOST); i += 64u) {
        let c = clings[i];
        if c.straight.w == 0.0 {
            continue;
        }
        let r = arm_of(i) - middle;
        let hold = mat3x3(
            c.straight.x, c.across.x, c.across.y,
            c.across.x, c.straight.y, c.across.z,
            c.across.y, c.across.z, c.straight.z,
        );
        // Turning around each axis moves the sample like this.
        let moves = array(
            vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0),
            vec3(0.0, -r.z, r.y), vec3(r.z, 0.0, -r.x), vec3(-r.y, r.x, 0.0),
        );
        var n = 0u;
        for (var a = 0u; a < 6u; a++) {
            let held = hold * moves[a];
            for (var b = 0u; b < a + 1u; b++) {
                sums[n] += dot(held, moves[b]);
                n++;
            }
        }
    }
    tallies[thread] = sums;
    workgroupBarrier();
    if thread != 0u {
        return;
    }
    for (var other = 1u; other < 64u; other++) {
        for (var n = 0u; n < 21u; n++) {
            sums[n] += tallies[other][n];
        }
    }
    var drag: array<array<f32, 6>, 6>;
    var n = 0u;
    for (var a = 0u; a < 6u; a++) {
        for (var b = 0u; b < a + 1u; b++) {
            drag[a][b] = sums[n];
            drag[b][a] = sums[n];
            n++;
        }
    }
    // The inverse of the mass, and one plus the drag times that.
    var right: array<array<f32, 6>, 6>;
    for (var a = 0u; a < 3u; a++) {
        right[a][a] = heaves[solid].inverse_mass[a];
        for (var b = 0u; b < 3u; b++) {
            right[a + 3u][b + 3u] = heaves[solid].inverse_inertia[a][b];
        }
    }
    var left: array<array<f32, 6>, 6>;
    for (var a = 0u; a < 6u; a++) {
        for (var b = 0u; b < 6u; b++) {
            var sum = select(0.0, 1.0, a == b);
            for (var k = 0u; k < 6u; k++) {
                sum += right[a][k] * drag[k][b];
            }
            left[a][b] = sum;
        }
    }
    // Gauss and Jordan. No row has to be swapped, because this is like a matrix that is symmetric and
    // positive.
    for (var k = 0u; k < 6u; k++) {
        let share = 1.0 / left[k][k];
        for (var b = 0u; b < 6u; b++) {
            left[k][b] *= share;
            right[k][b] *= share;
        }
        for (var a = 0u; a < 6u; a++) {
            let factor = left[a][k];
            if a == k || factor == 0.0 {
                continue;
            }
            for (var b = 0u; b < 6u; b++) {
                left[a][b] -= left[k][b] * factor;
                right[a][b] -= right[k][b] * factor;
            }
        }
    }
    answers[solid] = right;
}

// The drag on samples from the velocities of the liquid, if the solids had their speed from before.
@compute @workgroup_size(256)
fn hold_back(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= liquid.walls {
        return;
    }
    let slot = wall_order[id.x];
    let near_some = clings[slot].straight.w;
    var impulse: Vec;
    if near_some > 0.0 {
        let sample = wall_near[id.x];
        let motion = wall_speed[id.x];
        let at = vec_of(sample);
        let home = grid_coord(grid, at);
        for (var k = 0u; k < RANGES; k++) {
            let cells = grid_range(grid, home, k);
            for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
                let x = -way(position_of(near[j]), at);
                if dot(x, x) < liquid.reach * liquid.reach && !is_parked(near[j]) {
                    impulse += dragged(j, x, vec_of(speed[j]) - vec_of(motion), sample, motion);
                }
            }
        }
    }
    thrust[slot] = wide(impulse, near_some);
}

// The same for the change that conjugate gradients try in this round.
@compute @workgroup_size(256)
fn hold_course(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= liquid.walls || control.is_done == 1u {
        return;
    }
    let slot = wall_order[id.x];
    let near_some = thrust[slot].w;
    if near_some == 0.0 {
        return;
    }
    let sample = wall_near[id.x];
    let at = vec_of(sample);
    let home = grid_coord(grid, at);
    var impulse: Vec;
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let x = -way(position_of(near[j]), at);
            if dot(x, x) < liquid.reach * liquid.reach && !is_parked(near[j]) {
                impulse += dragged(j, x, vec_of(course[j]), sample, wall_speed[id.x]);
            }
        }
    }
    thrust[slot] = wide(impulse, near_some);
}

// What the drag on all samples does to a solid.
fn give_in(solid: u32) {
    let push = heaves[solid];
    let arm = push.middle.xyz - poses[solid].place.xyz;
    let turning = push.spin.xyz - cross(arm, push.velocity.xyz);
    let impulse = array(
        push.velocity.x, push.velocity.y, push.velocity.z, turning.x, turning.y, turning.z,
    );
    var change: array<f32, 6>;
    for (var a = 0u; a < 6u; a++) {
        for (var b = 0u; b < 6u; b++) {
            change[a] += answers[solid][a][b] * impulse[b];
        }
    }
    heaves[solid].velocity = vec4(change[0], change[1], change[2], 0.0);
    heaves[solid].spin = vec4(change[3], change[4], change[5], 0.0);
}

fn given(solid: u32, thread: u32) {
    if heaves[solid].inverse_mass.w == 0.0 {
        return;
    }
    let sums = summed(solid, thread);
    if thread == 0u {
        heaves[solid].velocity = vec4(sums.impulse, 0.0);
        heaves[solid].spin = vec4(sums.turning, 0.0);
        give_in(solid);
    }
}

// One workgroup for each solid.
@compute @workgroup_size(256)
fn give(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    given(group.x, thread);
}

@compute @workgroup_size(256)
fn give_course(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    if control.is_done == 0u {
        given(group.x, thread);
    }
}

// Let the samples have their new speed for a while. `arrange` takes it back.
@compute @workgroup_size(256)
fn lend(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < liquid.walls {
        wall_speed[id.x] = vec4(wall_speed[id.x].xyz + wall_push[id.x].xyz, wall_speed[id.x].w);
    }
}
