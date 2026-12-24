// Viscosity that is too strong to just add its force: find the velocities for which it is right at
// the end of the step (Weiler et al. 2018), with conjugate gradients.

@group(0) @binding(21) var<storage, read_write> rest: array<vec4<f32>>;
@group(0) @binding(22) var<storage, read_write> course: array<vec4<f32>>;
@group(0) @binding(23) var<storage, read_write> image: array<vec4<f32>>;
// One divided by the diagonal of the matrix.
@group(0) @binding(24) var<storage, read_write> scale: array<vec4<f32>>;

// How far off the velocities are: the momentum they are missing.
@compute @workgroup_size(256)
fn thicken(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let own = near[i];
    if is_parked(own) {
        rest[i] = vec4(0.0);
        scale[i] = vec4(0.0);
        return;
    }
    let p = position_of(own);
    let v = vec_of(speed[i]);
    let kind = liquid.kinds[kind_of(own)];
    let counts = facts[i].counts;
    let first = list_start(i);
    let wet = list_end(first, wet_of(counts));
    var force: Vec;
    var diagonal: Vec;
    for (var n = first; n < wet; n += LANES) {
        let j = list[n];
        let x = -way(p, position_of(near[j]));
        let q = length(x) / liquid.reach;
        let theirs = liquid.kinds[kind_of(near[j])].viscosity;
        force += viscous(x, q, v - vec_of(speed[j]), kind.viscosity, theirs) * liquid.volume;
        diagonal -= viscous(x, q, x, kind.viscosity, theirs) * x
            * (liquid.volume / max(dot(x, x), 1e-30));
    }
    for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
        let sample = wall_near[list[n]];
        let motion = wall_speed[list[n]];
        let x = -way(p, vec_of(sample));
        let q = length(x) / liquid.reach;
        let sticky = kind.viscosity * unpack2x16unorm(bitcast<u32>(motion.w)).y;
        force += wall_drag(x, q, v - vec_of(motion), sticky) * sample.w;
        diagonal -= wall_drag(x, q, x, sticky) * x * (sample.w / max(dot(x, x), 1e-30));
    }
    rest[i] = wide(force * liquid.time_step, 0.0);
    scale[i] = wide(1.0 / (kind.density + diagonal * liquid.time_step), 0.0);
}

@compute @workgroup_size(256)
fn set_out(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let i = id.x;
    var share = vec4(0.0);
    if i < liquid.count {
        let z = rest[i] * scale[i];
        course[i] = z;
        let v = speed[i] / max(scale[i], vec4(1e-30));
        share = vec4(dot(rest[i], z), dot(speed[i].xyz, v.xyz), 0.0, 0.0);
    }
    shares[thread] = share;
    add_up(thread, group.x);
}

@compute @workgroup_size(256)
fn judge_start(@builtin(local_invocation_index) thread: u32) {
    let sum = total(thread);
    if thread == 0u {
        // Off by a ten thousandth of the speed.
        let goal = 1e-8 * sum.y;
        control = Control(u32(sum.x <= goal), 0u, 0.0, 0.0, 0.0, sum.x, goal, 0.0);
    }
}

@compute @workgroup_size(256)
fn apply(@builtin(global_invocation_id) id: vec3<u32>) {
    applied(id.x);
}

fn applied(i: u32) {
    if i < liquid.count && control.is_done == 0u && !is_parked(near[i]) {
        let own = near[i];
        let p = position_of(own);
        let v = vec_of(course[i]);
        let kind = liquid.kinds[kind_of(own)];
        let counts = facts[i].counts;
        let first = list_start(i);
        let wet = list_end(first, wet_of(counts));
        var force: Vec;
        for (var n = first; n < wet; n += LANES) {
            let j = list[n];
            let x = -way(p, position_of(near[j]));
            let theirs = liquid.kinds[kind_of(near[j])].viscosity;
            force += viscous(
                x,
                length(x) / liquid.reach,
                v - vec_of(course[j]),
                kind.viscosity,
                theirs,
            ) * liquid.volume;
        }
        for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
            let sample = wall_near[list[n]];
            let motion = wall_push[list[n]];
            let x = -way(p, vec_of(sample));
            let sticky = kind.viscosity * unpack2x16unorm(bitcast<u32>(motion.w)).y;
            let difference = v - vec_of(motion);
            force += wall_drag(x, length(x) / liquid.reach, difference, sticky) * sample.w;
        }
        image[i] = wide(v * kind.density - force * liquid.time_step, 0.0);
    }
}

@compute @workgroup_size(256)
fn weigh(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    if control.is_done == 1u {
        return;
    }
    var share = vec4(0.0);
    if id.x < liquid.count {
        share.x = dot(course[id.x], image[id.x]);
    }
    shares[thread] = share;
    add_up(thread, group.x);
}

@compute @workgroup_size(256)
fn judge_way(@builtin(local_invocation_index) thread: u32) {
    let sum = total(thread);
    if thread == 0u && control.is_done == 0u {
        control.way = select(0.0, control.size / sum.x, sum.x > 0.0);
    }
}

@compute @workgroup_size(256)
fn follow(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    if control.is_done == 1u {
        return;
    }
    let i = id.x;
    var share = vec4(0.0);
    if i < liquid.count && scale[i].x > 0.0 {
        speed[i] += course[i] * control.way;
        rest[i] -= image[i] * control.way;
        share.x = dot(rest[i], rest[i] * scale[i]);
    }
    shares[thread] = share;
    add_up(thread, group.x);
}

@compute @workgroup_size(256)
fn judge_rest(@builtin(local_invocation_index) thread: u32) {
    let sum = total(thread);
    if thread == 0u && control.is_done == 0u {
        control.rounds += 1u;
        control.ahead = select(0.0, sum.x / control.size, control.size > 0.0);
        control.size = sum.x;
        control.error = sqrt(sum.x / max(control.goal, 1e-30)) * 1e-4;
        control.is_done = u32(sum.x <= control.goal);
    }
}

@compute @workgroup_size(256)
fn turn(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < liquid.count && control.is_done == 0u {
        course[i] = rest[i] * scale[i] + course[i] * control.ahead;
    }
}
