// A second look with 16 rays where one for each pixel isn't enough: images that went around the hole
// once more are thinner than a pixel, and single rays hit or miss them. The shader before this one
// has `light_through`, `first` and `differs`.

// The picture, with one ray for a pixel or with more.
@group(0) @binding(4) var<storage, read_write> fine_out: array<vec4<f32>>;
// How many pixels get more rays, and then which, and a dispatch for them.
@group(0) @binding(5) var<storage, read_write> list: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> wanted: array<atomic<u32>, 3>;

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
    fine_out[index] = own;
    let sides = array<vec2<i32>, 4>(
        vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1), vec2<i32>(1, -1),
    );
    for (var side = 0; side < 4; side++) {
        if differs(own, beside(id.xy, sides[side]), beside(id.xy, -sides[side])) {
            let place = atomicAdd(&list[0], 1u);
            atomicStore(&list[place + 1u], index);
            atomicMax(&wanted[0], min(place + 1u, 1024u));
            atomicMax(&wanted[1], place / 1024u + 1u);
            return;
        }
    }
}

var<workgroup> parts: array<vec4<f32>, 16>;

/// Look again at one pixel, with 16 rays side by side.
@compute @workgroup_size(16)
fn refine(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) part: u32,
) {
    let place = group.y * 1024u + group.x;
    let some = place < atomicLoad(&list[0]);
    var index = 0u;
    if some {
        index = atomicLoad(&list[place + 1u]);
        let inside = vec2<f32>(vec2<u32>(part % 4u, part / 4u)) * 0.25 + 0.125;
        let corner = vec2<u32>(index % s.size.x, index / s.size.x);
        parts[part] = light_through(vec2<f32>(corner) + inside);
    }
    workgroupBarrier();
    if some && part == 0u {
        var sum = vec4<f32>(0.0);
        for (var each = 0; each < 16; each++) {
            sum += parts[each];
        }
        fine_out[index] = sum / 16.0;
    }
}
