// Finds which places were hidden in the picture before, from their depths. After Open Image Denoise 3
// by Intel, Apache License 2.0.

@group(0) @binding(0) var<uniform> settings: Settings;
// Motion in pixels, depth, and how much deeper it was before.
@group(0) @binding(1) var motion: texture_2d<f32>;
// Smallest depth around each pixel, in this picture and the one before.
@group(0) @binding(2) var<storage, read> nearest_before: array<f32>;
@group(0) @binding(3) var<storage, read_write> nearest_now: array<f32>;
// For each pixel: the motion of the nearest place around it, how much of it was seen before from 0 to
// 1, and how far it is behind the nearest one, as a part of its depth.
@group(0) @binding(4) var<storage, read_write> surfaces: array<vec4<f32>>;

fn motion_at(place: vec2<i32>) -> vec4<f32> {
    return textureLoad(motion, clamp(place, vec2(0), vec2<i32>(settings.input) - 1), 0);
}

fn usable(depth: f32) -> f32 {
    // Written so that anything that isn't a number counts as far away, too.
    if depth > 0.0 && depth < LARGEST {
        return depth;
    }
    return LARGEST;
}

fn seen_before(place: vec2<i32>, depth: f32) -> f32 {
    let size = settings.input_before;
    if any(place < vec2(0)) || any(place >= vec2<i32>(size)) {
        return 0.0;
    }
    let was = nearest_before[u32(place.y) * size.x + u32(place.x)];
    return select(0.0, 1.0, abs((depth - was) / max(was, 1e-7)) < settings.same_depth);
}

@compute @workgroup_size(SIDE, SIDE)
fn surfaces_of(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.input) {
        return;
    }
    let here = vec2<i32>(id.xy);
    let own = motion_at(here);
    let depth = usable(own.z);
    var nearest = depth;
    var moved = own.xy;
    // The same with the depths as they were before.
    var nearest_then = depth + own.w;
    //# for y in 0..3
    //# for x in 0..3
    {
        let there = motion_at(here + vec2($x, $y) - 1);
        let its = usable(there.z);
        if its < nearest {
            nearest = its;
            moved = there.xy;
        }
        nearest_then = min(nearest_then, its + there.w);
    }
    //# end
    //# end
    moved *= settings.before;
    nearest_then = min(nearest_then, LARGEST);

    // The picture before may have had another size.
    let larger = vec2<f32>(settings.input_before) / vec2<f32>(settings.input);
    let at = (vec2<f32>(id.xy) + moved - settings.shift + 0.5) * larger - 0.5 + settings.shift_before;
    let corner = floor(at);
    let part = at - corner;
    let first = vec2<i32>(corner);
    let seen = (1.0 - part.y) * ((1.0 - part.x) * seen_before(first, nearest_then)
            + part.x * seen_before(first + vec2(1, 0), nearest_then))
        + part.y * ((1.0 - part.x) * seen_before(first + vec2(0, 1), nearest_then)
            + part.x * seen_before(first + vec2(1, 1), nearest_then));

    let index = id.y * settings.input.x + id.x;
    nearest_now[index] = nearest;
    surfaces[index] = vec4(moved, max(seen, 0.0) * settings.before, (depth - nearest) / depth);
}
