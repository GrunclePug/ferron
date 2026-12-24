// Adds up what `measure(id, i)` returns for all cells, always in the same order. The third part
// of it is the largest instead. Comes after a shader with `measure`, `index` and `lattice.size`.

@group(0) @binding(8) var<storage, read_write> rows: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> total: array<vec4<f32>>;

fn joined(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4(a.xy + b.xy, max(a.z, b.z), a.w + b.w);
}

@compute @workgroup_size(64)
fn add_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = lattice.size;
    if id.x >= size.y * size.z {
        return;
    }
    let first = vec3(0u, id.x % size.y, id.x / size.y);
    var sum = vec4(0.0, 0.0, -1e30, 0.0);
    for (var x = 0u; x < size.x; x++) {
        let at = first + vec3(x, 0u, 0u);
        sum = joined(sum, measure(at, index(at)));
    }
    rows[id.x] = sum;
}

var<workgroup> parts: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn add_all(@builtin(local_invocation_index) id: u32) {
    let many = lattice.size.y * lattice.size.z;
    let each = (many + 63u) / 64u;
    var sum = vec4(0.0, 0.0, -1e30, 0.0);
    for (var i = id * each; i < min((id + 1u) * each, many); i++) {
        sum = joined(sum, rows[i]);
    }
    parts[id] = sum;
    workgroupBarrier();
    if id == 0u {
        for (var i = 1u; i < 64u; i++) {
            sum = joined(sum, parts[i]);
        }
        total[0] = sum;
    }
}
