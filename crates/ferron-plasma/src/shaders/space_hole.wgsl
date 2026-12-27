// Space around a rotating hole, as in `hole.rs`: even parts of vectors, and the way from them to
// parts at right angles and back.

@group(0) @binding(6) var<storage, read> places: array<vec4f>;

fn space_of(radius: f32, row: vec4f) -> Space {
    let sin = row.x;
    let cos = row.y;
    let a2 = SPIN * SPIN;
    let r2 = radius * radius;
    let sigma = r2 + a2 * cos * cos;
    let pull = 2.0 * radius / sigma;
    let more = 1.0 + pull;
    let root = sqrt(more);
    let lapse = 1.0 / root;
    let rp = -SPIN * sin * more / radius;
    let tt = sigma / r2;
    let pp = (r2 + a2 + pull * a2 * sin * sin) / r2;
    let around = sqrt(pp);
    return Space(
        radius,
        sin,
        cos,
        row.z,
        lapse,
        -pull / (root * (1.0 + root)),
        pull / more,
        sqrt(more * sigma / (pp * r2)),
        around,
        rp / around,
        sqrt(tt),
        sqrt(sigma / r2),
        root,
        rp / root,
        sigma * root,
        sigma,
    );
}

fn radius_place(i: i32) -> vec4f {
    return places[u32(i + PADS.x)];
}

fn row_place(j: i32, face: u32) -> vec4f {
    return places[u32(PADDED.x + 1 + 2 * (j + PADS.y)) + face];
}

/// In the middle of a cell.
fn space_in(at: vec3i) -> Space {
    return space_of(radius_place(at.x).x, row_place(at.y, 0u));
}

/// On its lower face across an axis.
fn space_on(at: vec3i, axis: u32) -> Space {
    let radius = radius_place(at.x);
    return space_of(select(radius.x, radius.y, axis == 0u), row_place(at.y, u32(axis == 1u)));
}

/// How many cells around the axis act as one.
fn merged_in(j: i32) -> i32 {
    if CELLS.z == 1 || j < 0 || j >= CELLS.y {
        return 1;
    }
    return i32(row_place(j, 0u).w);
}

fn local(space: Space, axis: u32, v: vec3f) -> vec3f {
    let across = v.y * space.south;
    if axis == 2u {
        return vec3f(v.z * space.normal2, v.x * space.outward + v.z * space.lean2, across);
    }
    let radial = v.x * space.normal;
    let around = v.z * space.around + v.x * space.lean;
    if axis == 0u {
        return vec3f(radial, across, around);
    }
    return vec3f(across, around, radial);
}

fn even(space: Space, v: vec3f) -> vec3f {
    let radial = v.x / space.normal;
    return vec3f(radial, v.y / space.south, (v.z - radial * space.lean) / space.around);
}

fn lower(space: Space, axis: u32, m: vec3f) -> vec3f {
    if axis == 2u {
        return vec3f(
            m.y * space.outward,
            m.z * space.south,
            m.x * space.normal2 + m.y * space.lean2,
        );
    }
    let part = turned_back(axis, m);
    return vec3f(
        part.x * space.normal + part.z * space.lean,
        part.y * space.south,
        part.z * space.around,
    );
}

fn raise(space: Space, m: vec3f) -> vec3f {
    let around = m.z / space.around;
    return vec3f((m.x - around * space.lean) / space.normal, m.y / space.south, around);
}
