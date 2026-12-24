// Finding the pressures of divergence-free SPH (Bender and Koschier 2017), once for the velocities
// and once for shifts of the particles. In the paper both change the velocities, but then every
// error in the density turns into motion. Shifts are from Kugelstadt et al. (2019).
//
// Pressure must not be negative, because a liquid would rather tear than be pulled. So this is not
// a system of equations but a set of conditions: where the pressure is above 0, the density error
// is 0, and where it is 0, there is no crowding. Each round goes towards that from where the last
// two rounds lead to (Nesterov 1983), and starts over when that goes the wrong way (O'Donoghue and
// Candes 2015). The step from one round to the next is the one of the paper.

// How fast the density around a particle grows because of the velocities.
fn density_rate(i: u32) -> f32 {
    let p = position_of(near[i]);
    let first = list_start(i);
    var rate = dot(vec_of(speed[i]), vec_of(slopes[i])) - facts[i].wall_flux;
    for (var n = first; n < list_end(first, wet_of(facts[i].counts)); n += LANES) {
        let j = list[n];
        let x = -way(p, position_of(near[j]));
        rate -= dot(slope_of(x), vec_of(speed[j])) * liquid.volume;
    }
    return rate;
}

// How much denser a particle gets during a step because of the velocities. This is exact for a flow
// that changes evenly from place to place, in two ways in which the rate above isn't.
//
// The slopes around a particle don't add up right unless its neighbours are in a perfect pattern. The
// pressure would then change a flow that has nothing wrong with it. So this divides by what they do
// add up to (Bonet and Lok 1999), which only works with neighbours on all sides, not at the surface.
//
// And particles go straight ahead for the whole step. When they turn around each other, this takes
// them apart, although the rate is 0. So this looks at the volume that a piece of the liquid has
// after the step: the determinant of how it gets deformed.
//
// Without either of them, eddies die down much too fast.
//
// The second number is how much is missing around the particle for a full density. It is below 0 if
// there is too much.
fn growth_in_step(i: u32) -> vec2<f32> {
    let p = position_of(near[i]);
    let v = vec_of(speed[i]);
    let counts = facts[i].counts;
    let first = list_start(i);
    let wet = list_end(first, wet_of(counts));
    var matrix: array<vec3<f32>, 3>;
    var change: array<vec3<f32>, 3>;
    var shares = weight(0.0);
    var full = weight(0.0) * facts[i].density;
    for (var n = first; n < list_end(wet, dry_of(counts)); n += LANES) {
        var x: Vec;
        var difference: Vec;
        var volume = liquid.volume;
        if n < wet {
            x = -way(p, position_of(near[list[n]]));
            difference = v - vec_of(speed[list[n]]);
            let share = weight(length(x) / liquid.reach);
            shares += share;
            full += share * facts[list[n]].density;
        } else {
            let sample = wall_near[list[n]];
            x = -way(p, vec_of(sample));
            difference = v - vec_of(wall_speed[list[n]]);
            volume = sample.w;
        }
        let s = wide(slope_of(x) * volume, 0.0).xyz;
        let to = wide(x, 0.0);
        let d = wide(difference, 0.0) * liquid.time_step;
        for (var axis = 0u; axis < 3u; axis++) {
            matrix[axis] -= s * to[axis];
            change[axis] += s * d[axis];
        }
    }
    let plain = change[0].x + change[1].y + change[2].z;
    if DIM == 2u {
        matrix[2].z = 1.0;
    }
    // Both are 1 inside the liquid, and about a half at its surface.
    let whole = min(facts[i].density, determinant(mat3x3(matrix[0], matrix[1], matrix[2])));
    let inside = clamp((whole - 0.6) * 10.0, 0.0, 1.0);
    let gap = 1.0 - full / shares;
    if inside == 0.0 {
        return vec2(plain, gap);
    }
    let a = -solve(matrix, change[0]);
    let b = -solve(matrix, change[1]);
    let c = -solve(matrix, change[2]);
    // The determinant of one plus this, minus one. Particles that shake have large squares, too, and
    // making up for all of them would shake them more.
    let ab = fma(a.x, b.y, -a.y * b.x);
    let bc = fma(b.y, c.z, -b.z * c.y);
    let ac = fma(a.x, c.z, -a.z * c.x);
    let squares = ab + bc + ac + dot(a, cross(b, c));
    let larger = a.x + b.y + c.z + clamp(squares, -0.02, 0.02);
    return vec2(mix(plain, -larger, inside), gap);
}

fn start_over(i: u32, goal: f32) {
    if i == 0u {
        control = Control(0u, 0u, 0.0, 0.0, 1.0, 0.0, goal, 0.0);
    }
}

// The velocities must not make the liquid denser.
@compute @workgroup_size(256)
fn aim_rate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    start_over(i, liquid.tolerance);
    let growth = growth_in_step(i);
    // This goes by the mean density of the neighbours, because single particles are always a little
    // off. Gaps have to close, but tiny ones only slowly, or all of the water in a deep tank would
    // fall into them.
    //
    // Where it is too dense, the velocities have to take some of that away. The shifts alone can't
    // hold a deep tank up: the water would go on sinking while they push it back, faster and faster.
    // Its weight does that, so this is a few times as much as gravity can do in a step. Without
    // gravity there is no need for it.
    let gap = growth.y;
    var give = gap * min(20.0 * gap, 1.0);
    if gap < 0.0 {
        let fall = length(liquid.gravity) * liquid.time_step * liquid.time_step / liquid.spacing;
        give = 5.0 * fall * max(20.0 * gap, -1.0);
    }
    facts[i].target_error = growth.x - give;
}

// What is still too dense after the step has to be shifted. Errors in this don't matter as much,
// because the next steps make up for them, while an error in the velocities stays.
@compute @workgroup_size(256)
fn aim_shift(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    start_over(i, 10.0 * liquid.tolerance);
    facts[i].target_error = facts[i].density - 1.0 + density_rate(i) * liquid.time_step;
    pressure[i] = vec2(warm[i].y);
}

// What pressure does to the velocity of a particle in a step.
fn pressed(i: u32, last: bool) -> Vec {
    let own = near[i];
    let p = position_of(own);
    let first = list_start(i);
    var sum = vec_of(slopes[i]) * select(pressure[i].x, pressure[i].y, last);
    for (var n = first; n < list_end(first, wet_of(facts[i].counts)); n += LANES) {
        let j = list[n];
        let x = -way(p, position_of(near[j]));
        sum += slope_of(x) * (liquid.volume * select(pressure[j].x, pressure[j].y, last));
    }
    return sum * (-liquid.time_step / liquid.kinds[kind_of(own)].density);
}

@compute @workgroup_size(256)
fn press(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count || control.is_done == 1u {
        return;
    }
    if is_parked(near[i]) {
        push[i] = vec4(0.0);
        return;
    }
    push[i] = wide(pressed(i, false), 0.0);
}

@compute @workgroup_size(256)
fn correct(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    if control.is_done == 1u {
        return;
    }
    let i = id.x;
    var share = vec4(0.0);
    if i < liquid.count && !is_parked(near[i]) {
        let p = position_of(near[i]);
        let first = list_start(i);
        var rate = dot(vec_of(push[i]), vec_of(slopes[i])) - push[i].w;
        for (var n = first; n < list_end(first, wet_of(facts[i].counts)); n += LANES) {
            let j = list[n];
            let x = -way(p, position_of(near[j]));
            rate -= dot(slope_of(x), vec_of(push[j])) * liquid.volume;
        }
        let error = facts[i].target_error + rate * liquid.time_step;
        let yielding = slopes[i].w + max(facts[i].yielding, 0.0);
        let give = yielding * liquid.time_step * liquid.time_step;
        let old = pressure[i];
        var next = 0.0;
        // Next to nothing to push against: a particle on its own.
        if slopes[i].w * liquid.reach * liquid.reach > 1e-9 {
            next = max(old.x + f32(facts[i].counts >> 16u) / 65535.0 * error / give, 0.0);
        }
        pressure[i] = vec2(next + control.ahead * (next - old.y), next);
        // Too much pressure is as wrong as too little: it would throw the liquid up.
        let off = select(max(error, 0.0), abs(error), next > 0.0);
        share = vec4(off * off, (old.x - next) * give * (next - old.y), 1.0, 0.0);
    }
    shares[thread] = share;
    add_up(thread, group.x);
}

@compute @workgroup_size(256)
fn judge(@builtin(local_invocation_index) thread: u32) {
    let sum = total(thread);
    if thread != 0u || control.is_done == 1u {
        return;
    }
    control.rounds += 1u;
    // A few particles that are far off count for more than many that are almost right.
    control.error = sqrt(sum.x / max(sum.z, 1.0));
    if control.error <= control.goal && control.rounds >= 2u {
        control.is_done = 1u;
    }
    if sum.y > 0.0 {
        control.momentum = 1.0;
    }
    let old = control.momentum;
    control.momentum = 0.5 + sqrt(0.25 + old * old);
    control.ahead = (old - 1.0) / control.momentum;
}

@compute @workgroup_size(256)
fn finish_rate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < liquid.count && !is_parked(near[i]) {
        speed[i] += wide(pressed(i, true), 0.0);
        warm[i].x = pressure[i].y;
    }
}

// The particles move by this in addition to their velocity, which stays the same. So shifts don't
// stir up the liquid.
@compute @workgroup_size(256)
fn finish_shift(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < liquid.count && !is_parked(near[i]) {
        // Where a lot is wrong at once, it is put right over a few steps.
        let shift = pressed(i, true);
        let most = 0.1 * liquid.spacing / liquid.time_step;
        push[i] = wide(shift * min(1.0, most / max(length(shift), 1e-30)), 0.0);
        warm[i].y = pressure[i].y;
    }
}
