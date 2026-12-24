// Moving the samples of solids, and what the liquid does to them.

struct Pose {
    place: vec4<f32>,    // w: half of one plus the cosine of the contact angle
    rotation: vec4<f32>, // quaternion
    velocity: vec4<f32>, // w: how much liquid sticks to it
    spin: vec4<f32>,
}

struct Load {
    impulse: vec4<f32>,
    turning: vec4<f32>,
}

struct Stretch {
    first: u32, // samples of a solid
    end: u32,
}

// As seen from their solid, with the volume.
@group(0) @binding(25) var<storage, read> samples: array<vec4<f32>>;
@group(0) @binding(26) var<storage, read> owners: array<u32>;
@group(0) @binding(27) var<storage, read> poses: array<Pose>;
@group(0) @binding(28) var<storage, read_write> wall_places: array<f32>;
@group(0) @binding(29) var<storage, read> wall_order: array<u32>;
// The impulse on each sample since the last tally, in their first order.
@group(0) @binding(30) var<storage, read_write> blows: array<vec4<f32>>;
@group(0) @binding(31) var<storage, read> stretches: array<Stretch>;
@group(0) @binding(32) var<storage, read_write> loads: array<Load>;

fn rotated(v: vec3<f32>, by: vec4<f32>) -> vec3<f32> {
    let t = 2.0 * cross(by.xyz, v);
    return v + by.w * t + cross(by.xyz, t);
}

// The way from the origin of its solid to a sample.
fn arm_of(sample: u32) -> vec3<f32> {
    return rotated(samples[sample].xyz, poses[owners[sample]].rotation);
}

@compute @workgroup_size(256)
fn place(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= liquid.walls {
        return;
    }
    let p = arm_of(id.x) + poses[owners[id.x]].place.xyz;
    for (var axis = 0u; axis < DIM; axis++) {
        wall_places[id.x * DIM + axis] = p[axis];
    }
}

@compute @workgroup_size(256)
fn arrange(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= liquid.walls {
        return;
    }
    let sample = wall_order[id.x];
    let pose = poses[owners[sample]];
    let arm = arm_of(sample);
    wall_near[id.x] = vec4(arm + pose.place.xyz, samples[sample].w);
    let manners = pack2x16unorm(vec2(pose.place.w, pose.velocity.w));
    wall_speed[id.x] = vec4(pose.velocity.xyz + cross(pose.spin.xyz, arm), bitcast<f32>(manners));
}

// Forces apart from pressure, from the velocities for which viscosity was worked out.
@compute @workgroup_size(256)
fn feel(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= liquid.walls {
        return;
    }
    let sample = wall_near[id.x];
    let motion = wall_speed[id.x];
    let sticky = unpack2x16unorm(bitcast<u32>(motion.w)).y;
    let at = vec_of(sample);
    let home = grid_coord(grid, at);
    var force: Vec;
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let other = near[j];
            let x = -way(position_of(other), at);
            if dot(x, x) >= liquid.reach * liquid.reach || is_parked(other) {
                continue;
            }
            let kind = liquid.kinds[kind_of(other)];
            let v = vec_of(speed[j]);
            force -= wall_pull(j, position_of(other), v, kind, sample, motion);
            if liquid.simple == 0u {
                let q = length(x) / liquid.reach;
                force -= wall_drag(x, q, v - vec_of(motion), kind.viscosity * sticky) * sample.w;
            }
        }
    }
    blows[wall_order[id.x]] += wide(force * (liquid.volume * liquid.time_step), 0.0);
}

// The middle of a particle must stay outside of solids. Pressure takes care of that inside a liquid,
// but a drop on its own is not dense enough for any pressure, and the solver may stop when a few
// particles are still far from right. So this looks at what solids add to the density, which says
// how far away they are, and takes away the speed that would take the particle too close.
@compute @workgroup_size(256)
fn stop(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let counts = facts[i].counts;
    let wet = list_end(list_start(i), wet_of(counts));
    let p = position_of(near[i]);
    var closeness = -liquid.contact;
    var steep: Vec;
    for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
        let sample = wall_near[list[n]];
        let x = -way(p, vec_of(sample));
        closeness += weight(length(x) / liquid.reach) * sample.w;
        steep += slope_of(x) * sample.w;
    }
    facts[i].target_error = warm[i].x;
    let squared = dot(steep, steep);
    if squared * liquid.reach * liquid.reach < 1e-4 {
        return;
    }
    // What the velocity makes of it, and then what the correction of the places does.
    let flux = facts[i].wall_flux;
    let v = vec_of(speed[i]);
    let growth = (dot(steep, v) - flux) * liquid.time_step;
    let off = max(min(growth, closeness + growth), 0.0) / (liquid.time_step * squared);
    let next = v - steep * off;
    speed[i] = wide(next, 0.0);
    let density = liquid.kinds[kind_of(near[i])].density;
    facts[i].target_error += off * density / liquid.time_step;

    let shift = vec_of(push[i]);
    let slant = sqrt(squared);
    let inwards = (dot(steep, next + shift) - flux) * liquid.time_step / slant;
    // Right between the samples of a solid there is no telling which way is out, and how far.
    let back = min(closeness / slant, 0.25 * liquid.spacing) + inwards;
    push[i] = wide(shift - steep * (max(back, 0.0) / (slant * liquid.time_step)), 0.0);
}

// The pressure of the liquid, and what stopped it. The correction of the places is not a force.
@compute @workgroup_size(256)
fn bear(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= liquid.walls {
        return;
    }
    let sample = wall_near[id.x];
    let at = vec_of(sample);
    let home = grid_coord(grid, at);
    var force: Vec;
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let x = -way(position_of(near[j]), at);
            if dot(x, x) < liquid.reach * liquid.reach && !is_parked(near[j]) {
                force += slope_of(x) * (facts[j].target_error * sample.w);
            }
        }
    }
    blows[wall_order[id.x]] += wide(force * (liquid.volume * liquid.time_step), 0.0);
}

var<workgroup> moments: array<vec3<f32>, 256>;

// One workgroup for each solid.
@compute @workgroup_size(256)
fn tally(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let stretch = stretches[group.x];
    var impulse = vec3(0.0);
    var turning = vec3(0.0);
    for (var i = stretch.first + thread; i < stretch.end; i += 256u) {
        impulse += blows[i].xyz;
        turning += cross(arm_of(i), blows[i].xyz);
        blows[i] = vec4(0.0);
    }
    shares[thread] = vec4(impulse, 0.0);
    moments[thread] = turning;
    workgroupBarrier();
    if thread == 0u {
        for (var i = 1u; i < 256u; i++) {
            impulse += shares[i].xyz;
            turning += moments[i];
        }
        loads[group.x].impulse += vec4(impulse, 0.0);
        loads[group.x].turning += vec4(turning, 0.0);
    }
}
