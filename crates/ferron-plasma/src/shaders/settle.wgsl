// The field in cells from that through their faces, and what there is in them, at the start or
// after something was done to them.

@group(0) @binding(3) var<storage, read> faces: array<i32>;

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if !is_inside(at) {
        return;
    }
    let index = index_of(at);
    let space = space_in(at);
    var q = gas_in(index);
    q.field = field_in(0u, at, space);
    write_gas(index, q);
    write_stock(0u, index, stock_of(space, q));
}
