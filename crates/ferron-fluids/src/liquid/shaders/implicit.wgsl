// Implicit Position-Based Fluids (Diaz et al. 2025), without the term for momentum, as the authors
// recommend. A step moves the particles by their velocity first. Then each round moves every
// particle towards where the sum of the squared density errors around it would be the least, by
// Newton's method. The velocity follows from where it ends up.

// How far to go in each round. The paper goes halfway, but then the rounds don't bring the error of
// a jittered block below a few percent, because all neighbours do the same.
const STEP: f32 = 0.12;

// Where the particles are after a step without pressure.
@compute @workgroup_size(256)
fn leap(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count || (labels[i] & 0xffu) == PARKED {
        return;
    }
    for (var axis = 0u; axis < DIM; axis++) {
        positions[i * DIM + axis] += velocities[i * DIM + axis] * liquid.time_step;
    }
}

// How much too dense it is around each particle.
@compute @workgroup_size(256)
fn measure(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let p = position_of(near[i]);
    let counts = facts[i].counts;
    let first = list_start(i);
    let wet = list_end(first, wet_of(counts));
    var density = weight(0.0) * liquid.volume;
    var all: Vec;
    for (var n = first; n < wet; n += LANES) {
        let x = -way(p, position_of(near[list[n]]));
        density += weight(length(x) / liquid.reach) * liquid.volume;
        all += slope_of(x) * liquid.volume;
    }
    for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
        let sample = wall_near[list[n]];
        let x = -way(p, vec_of(sample));
        density += weight(length(x) / liquid.reach) * sample.w;
        all += slope_of(x) * sample.w;
    }
    facts[i].density = density;
    slopes[i] = wide(all, max(density - 1.0, 0.0));
}

// The matrix of second derivatives of a weight, reduced to the lengths of its columns.
fn bend(x: Vec) -> Vec {
    let r = length(x);
    let q = r / liquid.reach;
    if q >= 1.0 {
        return Vec();
    }
    let scale = liquid.norm / (liquid.reach * liquid.reach);
    // The slope is x * even, and even changes with q at the rate `change`.
    var even = 6.0 * (3.0 * q - 2.0);
    var change = 18.0;
    if q >= 0.5 {
        even = -6.0 * (1.0 - q) * (1.0 - q) / q;
        change = 6.0 * (1.0 / (q * q) - 1.0);
    }
    var lengths: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        var column = x * (x[axis] * change / max(r * liquid.reach, 1e-30));
        column[axis] += even;
        lengths[axis] = length(column);
    }
    return lengths * scale;
}

@compute @workgroup_size(256)
fn descend(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let own = near[i];
    push[i] = vec4(0.0);
    if is_parked(own) {
        return;
    }
    // In units of the reach, so that nothing gets too large or small for f32.
    let p = position_of(own);
    let reach = liquid.reach;
    let counts = facts[i].counts;
    let first = list_start(i);
    let wet = list_end(first, wet_of(counts));
    let mine = slopes[i].w;
    var force = -slopes[i].xyz * reach * mine;
    var curve: Vec;
    var matrix: array<vec3<f32>, 3>;
    for (var axis = 0u; axis < 3u; axis++) {
        if mine > 0.0 {
            matrix[axis] = slopes[i].xyz * (slopes[i][axis] * reach * reach);
        }
    }
    for (var n = first; n < wet; n += LANES) {
        let j = list[n];
        let x = -way(p, position_of(near[j]));
        let theirs = slopes[j].w;
        curve += bend(x) * ((mine + theirs) * liquid.volume * reach * reach);
        if theirs > 0.0 {
            let s = wide(slope_of(x) * (liquid.volume * reach), 0.0).xyz;
            force -= s * theirs;
            for (var axis = 0u; axis < 3u; axis++) {
                matrix[axis] += s * s[axis];
            }
        }
    }
    var closeness = -liquid.contact;
    var steep: Vec;
    for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
        let sample = wall_near[list[n]];
        let x = -way(p, vec_of(sample));
        curve += bend(x) * (mine * sample.w * reach * reach);
        closeness += weight(length(x) / reach) * sample.w;
        steep += slope_of(x) * sample.w;
    }
    for (var axis = 0u; axis < 3u; axis++) {
        matrix[axis][axis] += select(1.0, 1e-7, axis < DIM);
        if axis < DIM {
            matrix[axis][axis] += curve[axis];
        }
    }
    var shift = vec_of(vec4(solve(matrix, force) * (reach * STEP), 0.0));
    // Stay outside of solids, like in `stop`.
    let squared = dot(steep, steep);
    if squared * reach * reach > 1e-4 {
        let slant = sqrt(squared);
        let back = min(closeness / slant, 0.25 * liquid.spacing) + dot(steep, shift) / slant;
        shift -= steep * (max(back, 0.0) / slant);
    }
    push[i] = wide(shift, 0.0);
}

@compute @workgroup_size(256)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let p = position_of(near[i]) + vec_of(push[i]);
    for (var axis = 0u; axis < DIM; axis++) {
        near[i][axis] = bitcast<u32>(p[axis]);
    }
    speed[i] += push[i] / liquid.time_step;
}

// The particles have already moved.
@compute @workgroup_size(256)
fn stay(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    keep(i, near[i], vec_of(speed[i]), vec2(0.0));
}
