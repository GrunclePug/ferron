// Between the levels of the network: the largest of four pixels on the way down, and adding what was
// there before on the way up. Before this come LEVEL, the finer one, and WORDS for each pixel. Each run
// makes four pixels of a word.

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> source: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> target_: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> earlier: array<vec4<u32>>;

fn largest(a: u32, b: u32, c: u32, d: u32) -> u32 {
    return pack4xU8(max(max(unpack4xU8(a), unpack4xU8(b)), max(unpack4xU8(c), unpack4xU8(d))));
}

@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = settings.padded >> vec2(LEVEL + 1);
    let small = size / 2;
    let pixel = vec2(4 * id.x, id.y);
    if any(pixel >= small) || id.z >= WORDS {
        return;
    }
    let at = id.z * plane(size) + in_plane(size, 2 * pixel);
    let below = at + plane_row(size);
    let a = source[at];
    let b = source[at + 1];
    let c = source[below];
    let d = source[below + 1];
    // There may be less than four pixels. The empty border makes more empty border.
    target_[id.z * plane(small) + in_plane(small, pixel)] =
        vec4(largest(a.x, a.y, c.x, c.y), largest(a.z, a.w, c.z, c.w),
            largest(b.x, b.y, d.x, d.y), largest(b.z, b.w, d.z, d.w));
}

fn added(a: u32, b: u32) -> u32 {
    return pack4xU8Clamp(unpack4xU8(a) + unpack4xU8(b));
}

@compute @workgroup_size(8, 8)
fn grow(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = settings.padded >> vec2(LEVEL + 1);
    let pixel = vec2(4 * id.x, id.y);
    if any(pixel >= size) || id.z >= WORDS {
        return;
    }
    let small = size / 2;
    let coarse = source[id.z * plane(small) + in_plane(small, pixel / 2)];
    let half = select(coarse.zw, coarse.xy, id.x % 2 == 0);
    let at = id.z * plane(size) + in_plane(size, pixel);
    let fine = earlier[at];
    target_[at] = vec4(added(half.x, fine.x), added(half.x, fine.y), added(half.y, fine.z),
        added(half.y, fine.w));
}
