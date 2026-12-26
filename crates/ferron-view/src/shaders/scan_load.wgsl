// Copies a scan and its slopes to a texture, which the card can sample quickly.

struct Load {
    size: vec3<u32>,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> load: Load;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var scan: texture_storage_3d<rgba16float, write>;

fn value(at: vec3<i32>) -> f32 {
    let p = vec3<u32>(clamp(at, vec3(0), vec3<i32>(load.size) - 1));
    return values[p.x + load.size.x * (p.y + load.size.y * p.z)];
}

@compute @workgroup_size(4, 4, 4)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= load.size) {
        return;
    }
    let at = vec3<i32>(id);
    let slope = vec3(
        value(at + vec3(1, 0, 0)) - value(at - vec3(1, 0, 0)),
        value(at + vec3(0, 1, 0)) - value(at - vec3(0, 1, 0)),
        value(at + vec3(0, 0, 1)) - value(at - vec3(0, 0, 1)),
    );
    textureStore(scan, id, vec4(slope, value(at)));
}
