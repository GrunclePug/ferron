// A second look with 16 rays where one for each pixel isn't enough, and with 64 on the edge of a
// shadow: images that went around the hole once more are thinner than a pixel, and single rays hit or
// miss them. The shader before this one has `light_through`, `first`, `plain`, `differs` and `fell`.

// The picture, with one ray for a pixel or with more.
@group(0) @binding(4) var<storage, read_write> fine_out: array<vec4<f32>>;
// How many pixels get 16 rays and how many get 64, and then which: the first ones from the front,
// and the others from the end.
@group(0) @binding(5) var<storage, read_write> list: array<atomic<u32>>;
// A dispatch for each kind.
@group(0) @binding(6) var<storage, read_write> wanted: array<atomic<u32>, 6>;

fn beside(id: vec2<u32>, side: vec2<i32>) -> vec4<f32> {
    let at = vec2<u32>(clamp(vec2<i32>(id) + side, vec2<i32>(0), vec2<i32>(s.size.xy) - 1));
    return first(at.y * s.size.x + at.x);
}

@compute @workgroup_size(8, 8)
fn pick(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= s.size.xy) {
        return;
    }
    let index = id.y * s.size.x + id.x;
    let own = first(index);
    fine_out[index] = plain(own);
    let sides = array<vec2<i32>, 4>(
        vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1), vec2<i32>(1, -1),
    );
    var some = false;
    var edge = false;
    for (var side = 0; side < 4; side++) {
        let one = beside(id.xy, sides[side]);
        let other = beside(id.xy, -sides[side]);
        some = some || differs(own, one, other);
        edge = edge || fell(one) != fell(own) || fell(other) != fell(own);
    }
    if !some && !edge {
        return;
    }
    let kind = u32(edge);
    let place = atomicAdd(&list[kind], 1u);
    atomicStore(&list[select(place + 2u, arrayLength(&list) - 1u - place, edge)], index);
    atomicMax(&wanted[3u * kind], min(place + 1u, 1024u));
    atomicMax(&wanted[3u * kind + 1u], place / 1024u + 1u);
}

var<workgroup> parts: array<vec4<f32>, 64>;

/// Look again at one pixel, with some rays side by side. No two of them are in the same row or
/// column (Hammersley 1960), so that thin rings don't fall between them.
fn look_again(index: u32, part: u32, bits: u32) {
    let inside = vec2<f32>(vec2<u32>(part, reverseBits(part) >> (32u - bits))) + 0.5;
    let corner = vec2<u32>(index % s.size.x, index / s.size.x);
    parts[part] = light_through(vec2<f32>(corner) + inside / f32(1u << bits));
}

fn finish(index: u32, bits: u32) {
    let count = 1u << bits;
    var sum = vec4<f32>(0.0);
    for (var each = 0u; each < count; each++) {
        sum += parts[each];
    }
    fine_out[index] = sum / f32(count);
}

@compute @workgroup_size(16)
fn refine(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) part: u32,
) {
    let place = group.y * 1024u + group.x;
    let some = place < atomicLoad(&list[0]);
    let index = atomicLoad(&list[place + 2u]);
    if some {
        look_again(index, part, 4u);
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
    let place = group.y * 1024u + group.x;
    let some = place < atomicLoad(&list[1]);
    let index = atomicLoad(&list[arrayLength(&list) - 1u - place]);
    if some {
        look_again(index, part, 6u);
    }
    workgroupBarrier();
    if some && part == 0u {
        finish(index, 6u);
    }
}
