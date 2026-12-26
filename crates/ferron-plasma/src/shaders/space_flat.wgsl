// Space without a hole. The same functions as in `space_hole.wgsl`.

const FLAT = Space(
    1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
);

fn space_in(at: vec3i) -> Space {
    return FLAT;
}

fn space_on(at: vec3i, axis: u32) -> Space {
    return FLAT;
}

fn merged_in(j: i32) -> i32 {
    return 1;
}

fn local(space: Space, axis: u32, v: vec3f) -> vec3f {
    return turned(axis, v);
}

fn even(space: Space, v: vec3f) -> vec3f {
    return v;
}

fn lower(space: Space, axis: u32, m: vec3f) -> vec3f {
    return turned_back(axis, m);
}

fn raise(space: Space, m: vec3f) -> vec3f {
    return m;
}

// Only around a hole.
fn radius_place(i: i32) -> vec2f {
    return vec2f(1.0);
}

fn row_place(j: i32, face: u32) -> vec4f {
    return vec4f(1.0);
}
