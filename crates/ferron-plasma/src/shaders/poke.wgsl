// Doing something to the gas at a place: pushing it, heating it, adding some, and adding a ring of
// field. All of it fades out like a bell around the place.

/// `RawPoke` in `tools.rs`.
struct Poke {
    /// In x, y and z, also around a hole.
    at: vec3f,
    radius: f32,
    push: vec3f,
    heat: f32,
    /// What the field turns around, times its strength.
    turn: vec3f,
    mass: f32,
}

@group(0) @binding(5) var<storage, read_write> edges: array<i32>;
@group(0) @binding(16) var<uniform> poke: Poke;

/// A place in x, y and z, and the three directions of the grid there.
struct Spot {
    at: vec3f,
    ways: mat3x3f,
    /// How long a step of 1 in each coordinate is.
    long: vec3f,
}

fn spot(at: vec3i, half: vec3f) -> Spot {
    let own = vec3f(at) + half;
    if !CURVED {
        let place = select(own * SPACING, poke.at, CELLS == vec3i(1));
        return Spot(place, mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), vec3f(1.0));
    }
    let radii = radius_place(at.x);
    let r = select(radii.y, radii.x, half.x > 0.0);
    let row = row_place(at.y, u32(half.y == 0.0));
    let phi = select(own.z * SPACING.z, 0.0, CELLS.z == 1);
    let across = vec3f(cos(phi), sin(phi), 0.0);
    let around = vec3f(-across.y, across.x, 0.0);
    let out = row.x * across + vec3f(0.0, 0.0, row.y);
    let south = row.y * across - vec3f(0.0, 0.0, row.x);
    return Spot(r * out, mat3x3f(out, south, around), vec3f(r, r * row.z, r * row.x));
}

fn bell(at: vec3f) -> f32 {
    var away = at - poke.at;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        // The nearest one, where the ends of an axis follow each other.
        if !CURVED && border_of(axis, 0u) == EDGE_WRAP {
            let long = f32(CELLS[axis]) * SPACING[axis];
            away[axis] -= long * round(away[axis] / long);
        }
    }
    let far = dot(away, away) / (poke.radius * poke.radius);
    return select(0.0, exp(-far), far < 16.0);
}

@compute @workgroup_size(64)
fn poke_edges(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if any(at > min(CELLS, CELLS * PADS)) {
        return;
    }
    let index = 3u * index_of(at);
    for (var axis = 0u; axis < 3u; axis += 1u) {
        var half = vec3f(0.0);
        half[axis] = 0.5;
        let place = spot(at, half);
        let strength = bell(place.at) * poke.radius * dot(poke.turn, place.ways[axis]);
        // The faces lose what turns around them.
        edges[index + axis] = -i32(round(strength * place.long[axis] * SPACING[axis] / UNIT));
    }
}

@compute @workgroup_size(64)
fn poke_gas(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if !is_inside(at) {
        return;
    }
    let index = index_of(at);
    let place = spot(at, vec3f(0.5));
    let share = bell(place.at);
    if share == 0.0 {
        return;
    }
    var q = gas_in(index);
    q.density *= exp(share * poke.mass);
    q.pressure *= exp(share * poke.heat);
    q.speed += share * (poke.push * place.ways);
    write_gas(index, q);
}
