// The electric field in the middle of each cell.

@group(0) @binding(10) var<storage, read_write> inner: array<vec4f>;

@compute @workgroup_size(64)
fn electric(@builtin(global_invocation_id) id: vec3u) {
    let out = min(PADS, vec3i(1));
    let at = vec3i(id) - out;
    if any(at >= CELLS + out) {
        return;
    }
    let index = index_of(at);
    let q = gas_in(index);
    var v = q.speed;
    var scale = vec3f(1.0);
    if FAST {
        let space = space_in(at);
        let u = local(space, 0u, v);
        v = space.lapse * v / sqrt(1.0 + dot(u, u));
        v.x -= space.shift;
        if CURVED {
            scale = space.volume / space.radius * vec3f(1.0, space.grow, space.sin);
        }
    }
    inner[index] = vec4f(scale * cross(q.field, v), 0.0);
}
