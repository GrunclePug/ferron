// Pass 2: the light of one ray for each pixel -> linear HDR Rgba16Float target, after
// `kerr_hit.wgsl` and `kerr_light.wgsl`.

@group(0) @binding(1) var<storage, read> ray_hits: array<RayHit>;
@group(0) @binding(2) var<storage, read> ray_skies: array<vec4<f32>>;
@group(0) @binding(5) var hdr_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = look.dims.x;
    let height = look.dims.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    let idx = gid.y * width + gid.x;
    let hit = ray_hits[idx];
    let sky = ray_skies[idx];
    var foot = 0.002;

    if (hit_status(hit.flags) == STATUS_ESCAPED) {
        let dir = sky.xyz;
        // Estimate sky angular footprint from Escaped neighbor finite differences,
        // strictly masking out non-Escaped neighbors at shadow/disk boundaries.
        var accum = 0.0;
        var count = 0.0;
        if (gid.x + 1u < width) {
            let n_idx = idx + 1u;
            if (hit_status(ray_hits[n_idx].flags) == STATUS_ESCAPED) {
                accum = accum + length(ray_skies[n_idx].xyz - dir);
                count = count + 1.0;
            }
        }
        if (gid.x > 0u) {
            let n_idx = idx - 1u;
            if (hit_status(ray_hits[n_idx].flags) == STATUS_ESCAPED) {
                accum = accum + length(ray_skies[n_idx].xyz - dir);
                count = count + 1.0;
            }
        }
        if (gid.y + 1u < height) {
            let n_idx = idx + width;
            if (hit_status(ray_hits[n_idx].flags) == STATUS_ESCAPED) {
                accum = accum + length(ray_skies[n_idx].xyz - dir);
                count = count + 1.0;
            }
        }
        if (gid.y > 0u) {
            let n_idx = idx - width;
            if (hit_status(ray_hits[n_idx].flags) == STATUS_ESCAPED) {
                accum = accum + length(ray_skies[n_idx].xyz - dir);
                count = count + 1.0;
            }
        }
        if (count > 0.0) {
            foot = accum / count;
        }
    }
    textureStore(hdr_out, vec2<i32>(gid.xy), vec4<f32>(shade(hit, sky, foot), 1.0));
}
