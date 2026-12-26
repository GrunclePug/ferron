// One pass as a picture for a denoiser: parts of white, and the first thing in w.

struct Settings {
    // One over white.
    scale: vec3<f32>,
    width: u32,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> film: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> splats: array<u32>;
@group(0) @binding(3) var light: texture_storage_2d<rgba16float, write>;

// The splats have 16 bits behind the point.
fn splat(slot: u32) -> f32 {
    return f32(splats[slot + 1]) * 65536.0 + f32(splats[slot]) / 65536.0;
}

@compute @workgroup_size(8, 8)
fn live(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(light)) {
        return;
    }
    let pixel = id.y * settings.width + id.x;
    let found = film[pixel];
    let xyz = found.xyz + vec3(splat(6 * pixel), splat(6 * pixel + 2), splat(6 * pixel + 4));
    // The largest that the texture holds. An opening can take a little too much from a bright pixel.
    textureStore(light, id.xy, vec4(clamp(xyz * settings.scale, vec3(0.0), vec3(65504.0)), found.w));
}
