// Copies amplitudes to textures, which the card can sample quickly. Their squares go along, because
// half way between two phases an amplitude is too small.

struct Load {
    size: vec3<u32>,
    first: u32,
}

@group(0) @binding(0) var<uniform> load: Load;
@group(0) @binding(1) var<storage, read> values: array<vec2<f32>>;
@group(0) @binding(2) var into: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= load.size) {
        return;
    }
    let value = values[load.first + id.x + load.size.x * (id.y + load.size.y * id.z)];
    let square = dot(value, value);
    // Small numbers don't fit into 16 bits, but only the phase is needed here.
    let phase = value / max(sqrt(square), 1e-30);
    textureStore(into, id, vec4(phase * min(square, 60000.0), min(square, 60000.0), 0.0));
}
