// A second look, with 16 rays where the ray of a pixel ends in something else than those around it,
// and with 64 on the edge of the shadow: images of the disk that went around the hole once more are
// thinner than a pixel there. After `kerr_hit.wgsl`, `kerr_rays.wgsl` and `kerr_light.wgsl`. All
// other pixels stay as they are.

@group(0) @binding(1) var<storage, read> ray_hits: array<RayHit>;
@group(0) @binding(5) var hdr_out: texture_storage_2d<rgba16float, write>;
// How many pixels get 16 rays and how many get 64, and then which: the first ones from the front,
// and the others from the end.
@group(0) @binding(7) var<storage, read_write> list: array<atomic<u32>>;
// A dispatch for each kind.
@group(0) @binding(8) var<storage, read_write> wanted: array<atomic<u32>, 6>;

// Workgroups side by side in a dispatch.
const ROW: u32 = 1024u;

fn is_dark(flags: u32) -> bool {
    let status = hit_status(flags);
    return status != STATUS_DISK_HIT && status != STATUS_ESCAPED;
}

/// If rays end in different things, or went around the hole a different number of times. The plane
/// of the disk also goes on outside it, where nothing is to be seen.
fn differ(one: u32, other: u32) -> bool {
    let orders = (vec2<u32>(one, other) >> vec2<u32>(2u)) & vec2<u32>(3u);
    let seen = hit_status(one) == STATUS_DISK_HIT || max(orders.x, orders.y) > 1u;
    return hit_status(one) != hit_status(other) || (seen && orders.x != orders.y);
}

@compute @workgroup_size(8, 8)
fn pick(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(look.dims.xy);
    let here = vec2<i32>(id.xy);
    if any(here >= size) {
        return;
    }
    let index = id.y * look.dims.x + id.x;
    let own = ray_hits[index].flags;
    var some = false;
    var edge = false;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = clamp(here + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            let other = ray_hits[at.y * size.x + at.x].flags;
            some = some || differ(own, other);
            edge = edge || is_dark(own) != is_dark(other);
        }
    }
    if !some && !edge {
        return;
    }
    let kind = u32(edge);
    let place = atomicAdd(&list[kind], 1u);
    atomicStore(&list[select(place + 2u, arrayLength(&list) - 1u - place, edge)], index);
    atomicMax(&wanted[3u * kind], min(place + 1u, ROW));
    atomicMax(&wanted[3u * kind + 1u], place / ROW + 1u);
}

var<workgroup> rays: array<Traced, 64>;
var<workgroup> lights: array<vec3<f32>, 64>;

/// Where in the pixel a ray goes through. No two of them are in the same row or column
/// (Hammersley 1960), so that thin rings don't fall between them.
fn inside(part: u32, bits: u32) -> vec2<f32> {
    let cell = vec2<u32>(part, reverseBits(part) >> (32u - bits));
    return (vec2<f32>(cell) + 0.5) / f32(1u << bits);
}

fn follow(index: u32, part: u32, bits: u32) {
    let corner = vec2<u32>(index % look.dims.x, index / look.dims.x);
    rays[part] = trace(vec2<f32>(corner) + inside(part, bits));
}

/// The light of one ray. How much of the sky it stands for follows from the others that are close.
fn light(part: u32, bits: u32) {
    let own = rays[part];
    // The change of the direction for each pixel.
    var change = 0.002;
    if hit_status(own.hit.flags) == STATUS_ESCAPED {
        var sum = vec2<f32>(0.0);
        for (var other = 0u; other < (1u << bits); other++) {
            let apart = length(inside(other, bits) - inside(part, bits));
            let near = other != part && apart * f32(1u << (bits / 2u)) < 2.0;
            if near && hit_status(rays[other].hit.flags) == STATUS_ESCAPED {
                sum += vec2<f32>(length(rays[other].sky.xyz - own.sky.xyz) / apart, 1.0);
            }
        }
        if sum.y > 0.0 {
            change = sum.x / sum.y;
        }
    }
    lights[part] = shade(own.hit, own.sky, change / f32(1u << (bits / 2u)));
}

fn finish(index: u32, bits: u32) {
    let count = 1u << bits;
    var sum = vec3<f32>(0.0);
    for (var each = 0u; each < count; each++) {
        sum += lights[each];
    }
    let at = vec2<u32>(index % look.dims.x, index / look.dims.x);
    textureStore(hdr_out, at, vec4<f32>(sum / f32(count), 1.0));
}

@compute @workgroup_size(16)
fn refine(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) part: u32,
) {
    let place = group.y * ROW + group.x;
    let some = place < atomicLoad(&list[0]);
    let index = atomicLoad(&list[place + 2u]);
    if some {
        follow(index, part, 4u);
    }
    workgroupBarrier();
    if some {
        light(part, 4u);
    }
    workgroupBarrier();
    if some && part == 0u {
        finish(index, 4u);
    }
}

@compute @workgroup_size(64)
fn refine_edge(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) part: u32,
) {
    let place = group.y * ROW + group.x;
    let some = place < atomicLoad(&list[1]);
    let index = atomicLoad(&list[arrayLength(&list) - 1u - place]);
    if some {
        follow(index, part, 6u);
    }
    workgroupBarrier();
    if some {
        light(part, 6u);
    }
    workgroupBarrier();
    if some && part == 0u {
        finish(index, 6u);
    }
}
