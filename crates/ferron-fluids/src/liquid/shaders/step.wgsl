// The passes that every step needs, whichever way the pressure is found.

// Copy the particles in the order of the grid, so that neighbours are next to each other in
// memory.
@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let slot = order[i];
    var particle = vec4(0u, 0u, 0u, labels[slot]);
    var v = vec4(0.0);
    for (var axis = 0u; axis < DIM; axis++) {
        particle[axis] = bitcast<u32>(positions[slot * DIM + axis]);
        v[axis] = velocities[slot * DIM + axis];
    }
    near[i] = particle;
    speed[i] = v;
    warm[i] = memory[slot];
}

// Find the neighbours of each particle, and how full the space around it is.
@compute @workgroup_size(256)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let own = near[i];
    if is_parked(own) {
        facts[i] = Facts();
        slopes[i] = vec4(0.0);
        return;
    }
    let p = position_of(own);
    let first = list_start(i);
    var found = 0u;
    var density = weight(0.0) * liquid.volume;
    var all: Vec;
    var squares = 0.0;
    let home = grid_coord(grid, p);
    // Without room for the samples of a solid, a crowded particle would fall through it.
    let most = liquid.room - select(0u, liquid.room / 3u, liquid.walls > 0u);
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let other = near[j];
            let x = -way(p, position_of(other));
            let squared = dot(x, x);
            if squared >= liquid.reach * liquid.reach || j == i {
                continue;
            }
            let q = sqrt(squared) / liquid.reach;
            // All of them count here, or nothing would push a crowd apart.
            density += weight(q) * liquid.volume;
            if found == most {
                continue;
            }
            let s = slope(x, q) * liquid.volume;
            all += s;
            squares += dot(s, s) / liquid.kinds[kind_of(other)].density;
            list[list_end(first, found)] = j;
            found++;
        }
    }
    let wet = found;
    // How far to go in a round towards the pressure that would be right by itself. The more
    // neighbours do the same, the less.
    var ease = max(liquid.relaxation, 1.0 / (1.0 + 12.0 * (density - weight(0.0) * liquid.volume)));
    var flux = 0.0;
    if liquid.walls > 0u {
        for (var k = 0u; k < RANGES; k++) {
            let cells = grid_range(grid, home, k);
            for (var j = wall_starts[cells.first]; j < wall_starts[cells.end]; j++) {
                let sample = wall_near[j];
                let x = -way(p, vec_of(sample));
                let squared = dot(x, x);
                if squared >= liquid.reach * liquid.reach || found == liquid.room {
                    continue;
                }
                let q = sqrt(squared) / liquid.reach;
                let s = slope(x, q) * sample.w;
                density += weight(q) * sample.w;
                all += s;
                flux += dot(s, vec_of(wall_speed[j]));
                list[list_end(first, found)] = j;
                found++;
            }
        }
    }
    let give = dot(all, all) / liquid.kinds[kind_of(own)].density + squares;
    slopes[i] = wide(all, give);
    // Crowded particles have more neighbours, too.
    ease /= max(density, 1.0);
    facts[i] = Facts(density, 0.0, wet | ((found - wet) << 8u) | (u32(ease * 65535.0) << 16u), flux, 0.0);
}

// Fit a velocity that changes evenly to those of the neighbours, with least squares.
//
// And find out where the surface is, as described below.
@compute @workgroup_size(256)
fn fit(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let p = position_of(near[i]);
    let counts = facts[i].counts;
    let first = list_start(i);
    let wet = list_end(first, wet_of(counts));
    let own = kind_of(near[i]);
    var full = hold(0.0);
    var gradient: Vec;
    var spread: array<vec3<f32>, 3>;
    var mixed: array<vec3<f32>, 3>;
    for (var n = first; n < wet; n += LANES) {
        let j = list[n];
        let x = -way(p, position_of(near[j])) / liquid.reach;
        let share = weight(length(x)) * liquid.volume;
        let other = kind_of(near[j]);
        gradient += slope_of(x * liquid.reach) * (liquid.kinds[other].tension * liquid.volume);
        full += hold(length(x)) * liking(own, other);
        let to = wide(x, 0.0).xyz;
        let difference = speed[i].xyz - speed[j].xyz;
        for (var axis = 0u; axis < 3u; axis++) {
            spread[axis] += to * (to[axis] * share);
            mixed[axis] += to * (difference[axis] * share);
        }
    }
    var pull = 0.0;
    var stress: Stress;
    if own != PARKED && liquid.skin > 0.0 {
        let tension = liquid.kinds[own].tension;
        var solid: Vec;
        var stick = 0.0;
        var close = 0.0;
        for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
            let sample = wall_near[list[n]];
            let x = -way(p, vec_of(sample));
            let share = hold(length(x) / liquid.reach) * sample.w / liquid.volume;
            solid += slope_of(x) * sample.w;
            stick += share * stick_of(wall_speed[list[n]]);
            close += share;
        }
        full += close;
        pull = liquid.clasp * tension * max(liquid.whole - full, 0.0);
        stress = along(wide(gradient + solid * tension, 0.0).xyz * liquid.skin, 1.0, stress);
        if close > 1e-6 {
            let dry = wide(solid, 0.0).xyz * liquid.skin * tension;
            stress = along(dry, -stick / close, stress);
        }
    }
    around[i].surface = vec4(stress.rest, pull);
    // Directions without neighbours don't count. With all of them it is about 0.09.
    for (var axis = 0u; axis < 3u; axis++) {
        spread[axis][axis] += select(1.0, 0.002, axis < DIM);
    }
    for (var axis = 0u; axis < 3u; axis++) {
        around[i].strain[axis] = vec4(solve(spread, mixed[axis]) / liquid.reach, stress.diagonal[axis]);
    }
}

// Surface tension comes in two parts, because neither works well by itself.
//
// Most of it is a stress that pulls along the surface, but not across it (Lafaurie et al. 1994).
// Think of a number at every place: the tension of the liquid that is there, and 0 in the air. It
// jumps by the tension at every surface, also between two liquids, where Antonow's rule says that
// the tension is the difference of theirs. So its gradient says where the surfaces are, which way
// they face and how much they pull. This makes smooth surfaces, but nothing in it keeps a particle
// from leaving.
//
// The rest is an energy that grows with the square of how much liquid is missing around a particle.
// It holds the outermost particles, and there is none of it inside. If all of the tension came from
// this, the outermost layers would be so tight that drops keep any shape.
//
// For both, a solid is like more of the same liquid, so that the surface would meet it at a right
// angle. Between the liquid and the solid there is a tension of its own on top of that, which is
// negative if the liquid likes to spread. Young's equation gives it: the tension of the liquid times
// the cosine of the contact angle, with the opposite sign.

// A stress is the same on both sides of its diagonal, so it takes six numbers.
struct Stress {
    diagonal: vec3<f32>,
    rest: vec3<f32>, // xy, xz, yz
}

// Add the stress along a surface, from the gradient across it: the length of the gradient in all
// directions, without its share in the direction across.
//
// The fma are here so that every number is rounded once. For the obvious version, NVIDIA's driver
// has two programs that round in different ways, and it goes back and forth between them while a
// liquid runs.
fn along(gradient: vec3<f32>, factor: f32, stress: Stress) -> Stress {
    let jump = length(gradient);
    if jump == 0.0 {
        return stress;
    }
    let g = gradient;
    let s = gradient * (factor / jump);
    return Stress(
        fma(s.yxx, g.yxx, fma(s.zzy, g.zzy, stress.diagonal)),
        fma(-s.xxy, g.yzz, stress.rest),
    );
}

// The cosine of the contact angle at a sample of a solid.
fn stick_of(motion: vec4<f32>) -> f32 {
    return 2.0 * unpack2x16unorm(bitcast<u32>(motion.w)).x - 1.0;
}

// What the stress around a particle does along a slope.
fn stressed(i: u32, s: Vec) -> Vec {
    let a = around[i];
    let v = wide(s, 0.0);
    return vec_of(vec4(
        a.strain[0].w * v.x + a.surface.x * v.y + a.surface.y * v.z,
        a.surface.x * v.x + a.strain[1].w * v.y + a.surface.z * v.z,
        a.surface.y * v.x + a.surface.z * v.y + a.strain[2].w * v.z,
        0.0,
    ));
}

// How well one liquid takes the place of another. The energy between them then is the difference of
// theirs.
fn liking(own: u32, other: u32) -> f32 {
    if own == other || own == PARKED || other == PARKED {
        return 1.0;
    }
    let ratio = liquid.kinds[other].tension / max(liquid.kinds[own].tension, 1e-30);
    return 1.0 - sqrt(max(1.0 - ratio, 0.0));
}

// The part of the difference between two velocities that the fits around both can't explain.
fn noise(i: u32, j: u32, x: Vec) -> Vec {
    let to = wide(x, 0.0);
    var difference = speed[i] - speed[j];
    for (var axis = 0u; axis < 3u; axis++) {
        difference[axis] -= 0.5 * dot(around[i].strain[axis] + around[j].strain[axis], to);
    }
    return vec_of(difference);
}

// The solution of m * x = f for a symmetric matrix, given by its columns.
fn solve(m: array<vec3<f32>, 3>, f: vec3<f32>) -> vec3<f32> {
    let a = cross(m[1], m[2]);
    let determinant = dot(m[0], a);
    if !(abs(determinant) > 0.0) {
        return vec3(0.0);
    }
    return vec3(dot(f, a), dot(m[0], cross(f, m[2])), dot(m[0], cross(m[1], f))) / determinant;
}

// Everything that changes the velocities except pressure, and viscosity if that is strong.
@compute @workgroup_size(256)
fn drive(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    let own = near[i];
    if is_parked(own) {
        push[i] = vec4(0.0);
        return;
    }
    let p = position_of(own);
    let v = vec_of(speed[i]);
    let kind = liquid.kinds[kind_of(own)];
    let counts = facts[i].counts;
    let first = list_start(i);
    let wet = list_end(first, wet_of(counts));
    var force: Vec;
    for (var n = first; n < wet; n += LANES) {
        let j = list[n];
        let other = near[j];
        let x = -way(p, position_of(other));
        let r = length(x);
        let q = r / liquid.reach;
        let theirs = liquid.kinds[kind_of(other)];
        if liquid.skin > 0.0 {
            let s = slope(x, max(q, 1e-6)) * liquid.volume;
            force += stressed(i, s) + stressed(j, s);
            let ours = around[i].surface.w * liking(kind_of(own), kind_of(other));
            let others = around[j].surface.w * liking(kind_of(other), kind_of(own));
            force += hold_slope(x, q) * (ours + others);
        }
        if liquid.simple == 1u {
            force += viscous(x, q, v - vec_of(speed[j]), kind.viscosity, theirs.viscosity)
                * liquid.volume;
        }
        if liquid.settling > 0.0 {
            let thickness = liquid.settling * vec2(kind.density, theirs.density);
            force += viscous(x, q, noise(i, j, x), thickness.x, thickness.y) * liquid.volume;
        }
    }
    for (var n = wet; n < list_end(wet, dry_of(counts)); n += LANES) {
        let sample = wall_near[list[n]];
        let motion = wall_speed[list[n]];
        force += wall_pull(i, p, v, kind, sample, motion);
    }
    var next = v + (vec_of(liquid.gravity) + force / kind.density) * liquid.time_step;

    // The hand.
    let reach = liquid.hand_at.w;
    if reach > 0.0 {
        var offset = way(p, vec_of(liquid.hand_at));
        let along = vec_of(liquid.hand_along);
        offset -= along * dot(offset, along);
        let away = length(offset);
        if away < reach {
            let rest = 1.0 - away * away / (reach * reach);
            next += (vec_of(liquid.hand_velocity) - next) * (liquid.grip * rest);
            next += offset / max(away, 0.1 * reach)
                * (liquid.hand_along.w * rest * liquid.time_step);
        }
    }
    push[i] = wide(next, 0.0);
}

// The viscous force of a neighbour for each unit of both volumes. It is along the line between the
// two, so that they don't start to turn around each other (Monaghan 1992). `kernel.rs` explains the
// shape.
fn viscous(x: Vec, q: f32, difference: Vec, a: f32, b: f32) -> Vec {
    let thickness = 2.0 * a * b / max(a + b, 1e-30);
    let far = max(q * liquid.reach * (dot(x, x) + liquid.softening), 1e-30);
    return x * (-liquid.friction * thickness * max(1.0 - q * q, 0.0) * dot(difference, x) / far);
}

// What a sample of a solid does to particle i, apart from pressure, for each unit of the volume of
// the particle.
fn wall_pull(i: u32, p: Vec, v: Vec, kind: Kind, sample: vec4<f32>, motion: vec4<f32>) -> Vec {
    let x = -way(p, vec_of(sample));
    let manners = unpack2x16unorm(bitcast<u32>(motion.w));
    let q = length(x) / liquid.reach;
    // The cosine of the contact angle: Young's equation. Pushing drops away here as well would make
    // them roll off far too early, so above a right angle there is only the stress.
    let stick = liquid.stick * kind.tension * max(stick_of(motion), 0.0);
    var force = stressed(i, slope_of(x)) * sample.w
        + hold_slope(x, q) * ((around[i].surface.w + stick) * sample.w / liquid.volume);
    if liquid.simple == 1u {
        force += wall_drag(x, q, v - vec_of(motion), kind.viscosity * manners.y) * sample.w;
    }
    return force;
}

// The surface of a solid is halfway between a sample and the particle that touches it. So the
// speed changes over half of the distance, and the force is twice as strong.
fn wall_drag(x: Vec, q: f32, difference: Vec, viscosity: f32) -> Vec {
    return 2.0 * viscous(x, q, difference, viscosity, viscosity);
}

// Take on the new velocities. The pressure starts from the one of the last step.
@compute @workgroup_size(256)
fn adopt(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < liquid.count {
        speed[id.x] = push[id.x];
        pressure[id.x] = vec2(warm[id.x].x);
    }
}

// The parking place of the particle with this number.
fn parking_place(number: u32) -> Vec {
    let rows = liquid.parking_rows;
    var spot = vec3(number % rows.x, number / rows.x, 0u);
    if DIM == 3u {
        spot = vec3(number % rows.x, number / (rows.x * rows.z), (number / rows.x) % rows.z);
    }
    let away = (vec3<f32>(spot) + 0.5) * liquid.spacing;
    return vec_of(liquid.parking + vec4(away.x, -away.y, away.z, 0.0));
}

// Write a particle back, in the order of this step.
fn keep(i: u32, own: vec4<u32>, velocity: Vec, pressures: vec2<f32>) {
    var label = own.w;
    var p = position_of(own);
    var v = velocity;
    var remembered = pressures;
    if !is_parked(own) {
        for (var axis = 0u; axis < DIM; axis++) {
            if grid.wrap[axis] == 1u {
                let x = p[axis] - grid.lower[axis];
                p[axis] -= floor(x * grid.inverse[axis]) * grid.size[axis];
            }
        }
        for (var k = 0u; k < liquid.drains; k++) {
            let box = liquid.drain_boxes[k];
            if all(p >= vec_of(box.lower)) && all(p <= vec_of(box.upper)) {
                label |= PARKED;
                p = parking_place(label >> 8u);
                v = Vec();
                remembered = vec2(0.0);
                break;
            }
        }
    }
    for (var axis = 0u; axis < DIM; axis++) {
        positions[i * DIM + axis] = p[axis];
        velocities[i * DIM + axis] = v[axis];
    }
    labels[i] = label;
    memory[i] = remembered;
}

@compute @workgroup_size(256)
fn move_on(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= liquid.count {
        return;
    }
    var own = near[i];
    let v = vec_of(speed[i]);
    if !is_parked(own) {
        let p = position_of(own) + (v + vec_of(push[i])) * liquid.time_step;
        for (var axis = 0u; axis < DIM; axis++) {
            own[axis] = bitcast<u32>(p[axis]);
        }
    }
    keep(i, own, v, warm[i]);
}
