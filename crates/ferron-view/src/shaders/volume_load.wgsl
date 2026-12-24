// Copies a field and what is in its cells to textures, which the card can sample quickly.

struct Load {
    size: vec3<u32>,
    first: u32,
}

@group(0) @binding(0) var<uniform> load: Load;
@group(0) @binding(1) var<storage, read> values: array<f32>;
// As in `fields.wgsl`.
@group(0) @binding(2) var<storage, read> cells: array<u32>;
@group(0) @binding(3) var<storage, read> looks: array<vec4<f32>>;
// The value, and how much of the cell is full.
@group(0) @binding(4) var field: texture_storage_3d<rgba16float, write>;
// The colour of what it is full of, and how much that covers.
@group(0) @binding(5) var things: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(4, 4, 4)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= load.size) {
        return;
    }
    let i = id.x + load.size.x * (id.y + load.size.y * id.z);
    let cell = cells[i];
    let share = f32(cell >> 16u & 0xffu) / 255.0;
    var sum = vec4(0.0);
    var full = 0.0;
    for (var k = 0u; k < 2u; k++) {
        let look = looks[cell >> (8u * k) & 0xffu];
        let much = select(1.0 - share, share, k == 1u);
        if look.a > 0.0 {
            sum += much * look;
            full += much;
        }
    }
    textureStore(field, id, vec4(values[load.first + i], full, 0.0, 0.0));
    textureStore(things, id, sum / max(full, 1e-6));
}
