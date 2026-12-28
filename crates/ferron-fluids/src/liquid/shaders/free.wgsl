// Solids that the liquid moves.
//
// How fast such a solid moves after a step depends on the pressure, and the pressure depends on how
// fast it moves. If they took turns, a solid that is light for its size would be thrown around: the
// liquid would stop it as if nothing could ever move it, which takes far more than its momentum. So
// they are found together (as in Gissler et al. 2019). In every round of the solver, the pressure
// pushes the solids like it pushes the particles, and what that does to their speed counts for the
// density of the liquid around them.
//
// That connects every particle at a solid with all others there. The solver only works if a round
// doesn't go too far, so those particles have to go in smaller steps: small enough for all of them
// to push at once. That is Gershgorin's bound for the largest eigenvalue.

struct Freedom {
    inverse_mass: vec4<f32>,              // for each axis; w: 1 if the liquid moves the solid
    middle: vec4<f32>,                    // centre of mass, as seen from the solid
    inverse_inertia: array<vec4<f32>, 3>, // around it, as seen from the solid
    pull: vec4<f32>,                      // acceleration from everything but the liquid
    twist: vec4<f32>,                     // and how that turns it
}

// What a push does to a solid, and what the pushes so far have done.
struct Heave {
    middle: vec4<f32>,                    // where the centre of mass is; w: sum of all `heft`
    inverse_mass: vec4<f32>,              // w: 1 if the liquid moves the solid
    inverse_inertia: array<vec4<f32>, 3>,
    velocity: vec4<f32>,                  // change of its speed
    spin: vec4<f32>,
}

@group(0) @binding(36) var<storage, read> freedoms: array<Freedom>;
@group(0) @binding(37) var<storage, read_write> heaves: array<Heave>;
// The impulse on each sample in this round, in their first order. In w, the sum of `heft`.
@group(0) @binding(38) var<storage, read_write> thrust: array<vec4<f32>>;
// How the speed of each sample changes, in the order of their grid. In w the same as `wall_speed`.
@group(0) @binding(39) var<storage, read_write> wall_push: array<vec4<f32>>;

fn times(rows: array<vec4<f32>, 3>, v: vec3<f32>) -> vec3<f32> {
    return vec3(dot(rows[0].xyz, v), dot(rows[1].xyz, v), dot(rows[2].xyz, v));
}

// What everything but the liquid does to the solids during the step.
@compute @workgroup_size(256)
fn foresee(@builtin(local_invocation_index) solid: u32) {
    if solid >= arrayLength(&freedoms) {
        return;
    }
    let free = freedoms[solid];
    let pose = poses[solid];
    let arm = rotated(free.middle.xyz, pose.rotation);
    let back = vec4(-pose.rotation.xyz, pose.rotation.w);
    var rows: array<vec4<f32>, 3>;
    for (var axis = 0u; axis < 3u; axis++) {
        var unit = vec3(0.0);
        unit[axis] = 1.0;
        rows[axis] = vec4(rotated(times(free.inverse_inertia, rotated(unit, back)), pose.rotation), 0.0);
    }
    heaves[solid] = Heave(
        vec4(pose.place.xyz + arm, 0.0), free.inverse_mass, rows, vec4(0.0), vec4(0.0),
    );
    if free.inverse_mass.w == 0.0 {
        return;
    }
    let spin = pose.spin.xyz + free.twist.xyz * liquid.time_step;
    let velocity = pose.velocity.xyz + cross(pose.spin.xyz, arm) + free.pull.xyz * liquid.time_step;
    poses[solid].velocity = vec4(velocity - cross(spin, arm), pose.velocity.w);
    poses[solid].spin = vec4(spin, 0.0);
}

// How much a solid gives way to a push at a place: the root of the energy that an impulse gives it,
// times two.
fn heft(solid: u32, at: Vec, push: Vec) -> f32 {
    let p = wide(push, 0.0).xyz;
    let turning = cross(wide(at, 0.0).xyz - heaves[solid].middle.xyz, p);
    return sqrt(dot(p, p * heaves[solid].inverse_mass.xyz)
        + dot(turning, times(heaves[solid].inverse_inertia, turning)));
}

@compute @workgroup_size(256)
fn grasp(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= liquid.walls {
        return;
    }
    let sample = wall_near[id.x];
    let slot = wall_order[id.x];
    let solid = owners[slot];
    var sum = 0.0;
    if heaves[solid].inverse_mass.w > 0.0 {
        let at = vec_of(sample);
        let home = grid_coord(grid, at);
        for (var k = 0u; k < RANGES; k++) {
            let cells = grid_range(grid, home, k);
            for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
                let x = -way(position_of(near[j]), at);
                if dot(x, x) < liquid.reach * liquid.reach && !is_parked(near[j]) {
                    sum += heft(solid, at, slope_of(x) * sample.w);
                }
            }
        }
    }
    thrust[slot] = vec4(0.0, 0.0, 0.0, sum);
}

// One workgroup for each solid.
@compute @workgroup_size(256)
fn haul(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let stretch = stretches[group.x];
    var sum = 0.0;
    for (var i = stretch.first + thread; i < min(stretch.end, MOST); i += 256u) {
        sum += thrust[i].w;
    }
    shares[thread] = vec4(sum);
    workgroupBarrier();
    if thread == 0u {
        for (var i = 1u; i < 256u; i++) {
            sum += shares[i].x;
        }
        heaves[group.x].middle.w = sum;
    }
}

@compute @workgroup_size(256)
fn brace(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count || dry_of(facts[i].counts) == 0u {
        return;
    }
    let p = position_of(near[i]);
    let counts = facts[i].counts;
    let wet = list_end(list_start(i), wet_of(counts));
    var sum = 0.0;
    for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
        let solid = owners[wall_order[list[n]]];
        if heaves[solid].inverse_mass.w > 0.0 {
            let sample = wall_near[list[n]];
            let x = -way(p, vec_of(sample));
            sum += heft(solid, vec_of(sample), slope_of(x) * sample.w) * heaves[solid].middle.w;
        }
    }
    facts[i].yielding = sum * liquid.volume;
}

// What the pressure does to a sample. Those that no particle is near have nothing in w.
fn tugged(id: u32, last: bool) {
    let slot = wall_order[id];
    let sum = thrust[slot].w;
    if sum == 0.0 {
        return;
    }
    let sample = wall_near[id];
    let at = vec_of(sample);
    let home = grid_coord(grid, at);
    var force: Vec;
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let x = -way(position_of(near[j]), at);
            if dot(x, x) < liquid.reach * liquid.reach && !is_parked(near[j]) {
                force += slope_of(x) * (select(pressure[j].x, pressure[j].y, last) * sample.w);
            }
        }
    }
    // With the other forces of this step, which are in there already.
    let impulse = wide(force * (liquid.volume * liquid.time_step), 0.0) + blows[slot];
    thrust[slot] = vec4(impulse.xyz, sum);
}

@compute @workgroup_size(256)
fn tug(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < liquid.walls && control.is_done == 0u {
        tugged(id.x, false);
    }
}

@compute @workgroup_size(256)
fn tug_last(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < liquid.walls {
        tugged(id.x, true);
    }
}

struct Sums {
    impulse: vec3<f32>,
    turning: vec3<f32>, // around the origin of the solid
}

// Add up `thrust` for a solid. Only thread 0 gets the sum.
fn summed(solid: u32, thread: u32) -> Sums {
    let stretch = stretches[solid];
    var impulse = vec3(0.0);
    var turning = vec3(0.0);
    for (var i = stretch.first + thread; i < min(stretch.end, MOST); i += 256u) {
        impulse += thrust[i].xyz;
        turning += cross(arm_of(i), thrust[i].xyz);
    }
    shares[thread] = vec4(impulse, 0.0);
    moments[thread] = turning;
    workgroupBarrier();
    if thread == 0u {
        for (var i = 1u; i < 256u; i++) {
            impulse += shares[i].xyz;
            turning += moments[i];
        }
    }
    return Sums(impulse, turning);
}

fn heaved(solid: u32, thread: u32) {
    if heaves[solid].inverse_mass.w == 0.0 {
        return;
    }
    let sums = summed(solid, thread);
    if thread == 0u {
        push_solid(solid, sums.impulse, sums.turning);
    }
}

// What an impulse does, with its turning around the origin of the solid.
fn push_solid(solid: u32, impulse: vec3<f32>, turning: vec3<f32>) {
    let arm = heaves[solid].middle.xyz - poses[solid].place.xyz;
    let around_middle = turning - cross(arm, impulse);
    heaves[solid].velocity = vec4(impulse * heaves[solid].inverse_mass.xyz, 0.0);
    heaves[solid].spin = vec4(times(heaves[solid].inverse_inertia, around_middle), 0.0);
}

// One workgroup for each solid.
@compute @workgroup_size(256)
fn heave(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    if control.is_done == 0u {
        heaved(group.x, thread);
    }
}

@compute @workgroup_size(256)
fn heave_last(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    heaved(group.x, thread);
}

fn shoved(id: u32) {
    let solid = owners[wall_order[id]];
    // Others were sorted to this place before.
    var change = vec3(0.0);
    if heaves[solid].inverse_mass.w > 0.0 {
        let arm = wall_near[id].xyz - heaves[solid].middle.xyz;
        change = heaves[solid].velocity.xyz + cross(heaves[solid].spin.xyz, arm);
    }
    wall_push[id] = vec4(change, wall_push[id].w);
}

@compute @workgroup_size(256)
fn shove(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < liquid.walls && control.is_done == 0u {
        shoved(id.x);
    }
}

@compute @workgroup_size(256)
fn shove_last(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < liquid.walls {
        shoved(id.x);
    }
}

// How much slower a particle gets denser because solids give way.
fn carried(i: u32) -> f32 {
    let p = position_of(near[i]);
    let counts = facts[i].counts;
    let wet = list_end(list_start(i), wet_of(counts));
    var flux = 0.0;
    for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
        let sample = wall_near[list[n]];
        let x = -way(p, vec_of(sample));
        flux += dot(slope_of(x), vec_of(wall_push[list[n]])) * sample.w;
    }
    return flux;
}

@compute @workgroup_size(256)
fn carry(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < liquid.count && control.is_done == 0u && dry_of(facts[i].counts) > 0u {
        push[i].w = carried(i);
    }
}

@compute @workgroup_size(256)
fn carry_last(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < liquid.count && dry_of(facts[i].counts) > 0u {
        facts[i].wall_flux += carried(i);
        // The solids stay where they are while particles are shifted. `stop` still needs it.
        facts[i].yielding = -facts[i].yielding;
    }
}

// Take the solids to where they are after the step, with everything the liquid did to them.
@compute @workgroup_size(256)
fn ride(@builtin(local_invocation_index) solid: u32) {
    if solid >= arrayLength(&heaves) || heaves[solid].inverse_mass.w == 0.0 {
        return;
    }
    let pose = poses[solid];
    let before = heaves[solid].middle.xyz - pose.place.xyz;
    push_solid(solid, heaves[solid].velocity.xyz, heaves[solid].spin.xyz);
    let spin = pose.spin.xyz + heaves[solid].spin.xyz;
    let velocity = pose.velocity.xyz + cross(pose.spin.xyz, before) + heaves[solid].velocity.xyz;
    let turn = vec4(spin * liquid.time_step / 2.0, 1.0);
    let old = pose.rotation;
    let rotation = normalize(vec4(
        turn.w * old.xyz + old.w * turn.xyz + cross(turn.xyz, old.xyz),
        turn.w * old.w - dot(turn.xyz, old.xyz),
    ));
    let after = rotated(freedoms[solid].middle.xyz, rotation);
    let middle = heaves[solid].middle.xyz + velocity * liquid.time_step;
    poses[solid] = Pose(
        vec4(middle - after, pose.place.w),
        rotation,
        vec4(velocity - cross(spin, after), pose.velocity.w),
        vec4(spin, 0.0),
    );
}
