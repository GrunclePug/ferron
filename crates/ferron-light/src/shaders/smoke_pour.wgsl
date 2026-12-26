// Smoke from a buffer into a texture, and the same at half the size.

struct Pour {
    cells: vec3<u32>,
    stride: u32,
}

@group(0) @binding(0) var<uniform> settings: Pour;
@group(0) @binding(1) var<storage, read> cells: array<f32>;
@group(0) @binding(2) var fine: texture_3d<f32>;
@group(0) @binding(3) var smoke_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn pour(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= settings.cells) {
        return;
    }
    let number = (id.z * settings.cells.y + id.y) * settings.cells.x + id.x;
    let much = cells[number * settings.stride];
    // Neither below 0 nor broken.
    textureStore(smoke_out, id, vec4(select(0.0, min(much, 6e4), much > 0.0), 0.0, 0.0, 0.0));
}

// The mean of eight cells. What is left over at an odd end goes into the last ones.
@compute @workgroup_size(4, 4, 4)
fn halve(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = max(settings.cells / 2u, vec3(1u));
    if any(id >= size) {
        return;
    }
    let low = id * settings.cells / size;
    let high = max((id + 1u) * settings.cells / size, low + 1u);
    var sum = 0.0;
    var count = 0.0;
    for (var z = low.z; z < high.z; z++) {
        for (var y = low.y; y < high.y; y++) {
            for (var x = low.x; x < high.x; x++) {
                sum += textureLoad(fine, vec3(x, y, z), 0).x;
                count += 1.0;
            }
        }
    }
    textureStore(smoke_out, id, vec4(sum / count, 0.0, 0.0, 0.0));
}
