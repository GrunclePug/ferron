// Small functions that most passes call for every neighbour. They are here once for each number of
// dimensions, because loops over the axes take a GPU several times as long.

fn vec_of(v: vec4<f32>) -> Vec {
    return v.xyz;
}

fn wide(v: Vec, last: f32) -> vec4<f32> {
    return vec4(v, last);
}

// The way from a to b, or to the nearest copy of b if the space wraps around.
fn way(a: Vec, b: Vec) -> Vec {
    let offset = b - a;
    let turn = grid.inverse.xyz * vec3<f32>(grid.wrap.xyz);
    return offset - round(offset * turn) * grid.size.xyz;
}
