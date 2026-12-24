// Solid things. What includes this has `motions` and `forces`, says in `goes_around` how many
// cells there are along an axis that wraps, or 0, and in `sums_of` where the sums for a body start
// in `forces`, and has `FORCE_SCALE` and `TORQUE_SCALE`.

// How a body moves: velocity, a point that turns with it, and its spin, in cells and steps.
struct Motion {
    velocity: vec4<f32>,
    centre: vec4<f32>,
    spin: vec4<f32>,
}

// A ball, a block or a capsule: everything that is close enough to a block that can be flat.
struct Shape {
    // Its middle, and how close that is.
    place: vec4<f32>,
    // How it is turned.
    turn: vec4<f32>,
    // Half of the size of the block, and the number of its body.
    half: vec4<f32>,
}

// The word of a cell has the distance to something solid in quarters of a cell in its low 16 bits,
// and what that is in the 15 above.
fn distance_of(solid: u32) -> f32 {
    return unpack2x16snorm(solid).x * 4.0;
}

fn is_solid(solid: u32) -> bool {
    return extractBits(bitcast<i32>(solid), 0u, 16u) <= 0;
}

fn body_of(solid: u32) -> u32 {
    return (solid >> 16u) & 0x7fffu;
}

fn solid_word(distance: f32, body: u32) -> u32 {
    return (pack2x16snorm(vec2(0.25 * distance, 0.0)) & 0xffffu) | (body << 16u);
}

// The way from one place to another, the short way around if the box wraps.
fn way_between(start: vec4<f32>, end: Vec) -> vec3<f32> {
    var way = vec3(0.0);
    for (var axis = 0u; axis < DIM; axis++) {
        let around = goes_around(axis);
        way[axis] = end[axis] - start[axis];
        if around > 0.0 {
            way[axis] -= around * round(way[axis] / around);
        }
    }
    return way;
}

// The velocity of something solid at a place.
fn motion_at(body: u32, place: Vec) -> Vec {
    let motion = motions[body];
    let speed = motion.velocity.xyz + cross(motion.spin.xyz, way_between(motion.centre, place));
    var out: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        out[axis] = speed[axis];
    }
    return out;
}

// Sums of 64 bits don't depend on their order, unlike sums of `f32`.
fn add(place: u32, value: i32) {
    let low = bitcast<u32>(value);
    let old = atomicAdd(&forces[place], low);
    let carry = select(0u, 1u, old + low < old);
    let high = select(0u, 0xffffffffu, value < 0) + carry;
    if high != 0u {
        atomicAdd(&forces[place + 1u], high);
    }
}

fn add_force(body: u32, place: Vec, force: Vec) {
    var all = vec3(0.0);
    for (var axis = 0u; axis < DIM; axis++) {
        all[axis] = force[axis];
    }
    let turn = cross(way_between(motions[body].centre, place), all);
    let sums = sums_of(body);
    for (var axis = 0u; axis < 3u; axis++) {
        add(sums + 2u * axis, i32(round(all[axis] * FORCE_SCALE)));
        add(sums + 2u * axis + 6u, i32(round(turn[axis] * TORQUE_SCALE)));
    }
}

// How far the surface of a shape is.
fn away_from(shape: Shape, at: Vec) -> f32 {
    let way = way_between(shape.place, at);
    // Turn the way back instead of the shape.
    let side = 2.0 * cross(way, shape.turn.xyz);
    let own = way + shape.turn.w * side + cross(side, shape.turn.xyz);
    let out = abs(own) - shape.half.xyz;
    return length(max(out, vec3(0.0))) + min(max(out.x, max(out.y, out.z)), 0.0) - shape.place.w;
}
