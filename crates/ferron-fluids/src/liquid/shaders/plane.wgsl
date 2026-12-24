// What `space.wgsl` does, for 2D.

fn vec_of(v: vec4<f32>) -> Vec {
    return v.xy;
}

fn wide(v: Vec, last: f32) -> vec4<f32> {
    return vec4(v, 0.0, last);
}

fn way(a: Vec, b: Vec) -> Vec {
    let offset = b - a;
    let turn = grid.inverse.xy * vec2<f32>(grid.wrap.xy);
    return offset - round(offset * turn) * grid.size.xy;
}
