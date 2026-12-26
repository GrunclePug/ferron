// Pass 1: one ray through the middle of each pixel, after `kerr_hit.wgsl` and `kerr_rays.wgsl`.
//
// Split 4K-safe SoA outputs: `ray_hits` (16 B/px) and `ray_skies` (16 B/px).

@group(0) @binding(1) var<storage, read_write> ray_hits: array<RayHit>;
@group(0) @binding(2) var<storage, read_write> ray_skies: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.dims.x;
    let height = u.dims.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    let idx = gid.y * width + gid.x;
    let traced = trace(vec2<f32>(gid.xy) + 0.5);
    ray_hits[idx] = traced.hit;
    ray_skies[idx] = traced.sky;
}
