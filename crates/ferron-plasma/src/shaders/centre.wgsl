// The field in the middle of a cell, from what goes through its faces.

fn through(slot: u32, at: vec3i, axis: u32) -> f32 {
    return f32(faces[3u * (slot * COUNT + index_of(at)) + axis]) * UNIT;
}

fn face_area(axis: u32) -> f32 {
    let d = turned(axis, SPACING);
    return d.y * d.z;
}

/// The field across the lower face along `θ`, around a hole. On the axis, where the face has no
/// area, it is what both sides agree on.
fn south_face(slot: u32, at: vec3i) -> f32 {
    var near = at;
    if at.y == 0 {
        near.y = 1;
    } else if at.y == CELLS.y {
        near.y = CELLS.y - 1;
    }
    let space = space_on(near, 1u);
    let area = space.volume * space.sin * face_area(1u);
    let own = through(slot, near, 1u) / area;
    if near.y == at.y {
        return own;
    }
    near.z = (at.z + CELLS.z / 2 + CELLS.z) % CELLS.z;
    return 0.5 * (own - through(slot, near, 1u) / area);
}

/// Half the field through both faces along an axis, by their size in the coordinates.
fn mean_through(slot: u32, at: vec3i, axis: u32) -> f32 {
    if CELLS[axis] == 1 {
        return through(slot, at, axis) / face_area(axis);
    }
    var first = at;
    var next = at + unit(axis);
    if CURVED && axis == 2u {
        let merged = merged_in(at.y);
        first.z = at.z / merged * merged;
        next.z = first.z + merged;
    }
    return 0.5 * (through(slot, first, axis) + through(slot, next, axis)) / face_area(axis);
}

fn field_in(slot: u32, at: vec3i, space: Space) -> vec3f {
    if !CURVED {
        return vec3f(
            mean_through(slot, at, 0u),
            mean_through(slot, at, 1u),
            mean_through(slot, at, 2u),
        );
    }
    return vec3f(
        mean_through(slot, at, 0u) / (space.volume * space.sin * space.grow),
        0.5 * (south_face(slot, at) + south_face(slot, at + vec3i(0, 1, 0))),
        mean_through(slot, at, 2u) / (space.volume * space.grow),
    );
}
