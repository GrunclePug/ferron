@group(0) @binding(1) var<storage, read_write> prims: array<vec4f>;

fn gas_in(index: u32) -> State {
    let a = prims[2u * index];
    let b = prims[2u * index + 1u];
    return State(a.x, a.y, vec3f(a.zw, b.x), b.yzw);
}

fn write_gas(index: u32, q: State) {
    prims[2u * index] = vec4f(q.density, q.pressure, q.speed.xy);
    prims[2u * index + 1u] = vec4f(q.speed.z, q.field);
}
