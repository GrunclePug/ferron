// From two smooth fields to one distance.

struct List {
    groups: vec3<u32>,
    count: u32,
}

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read> lists: array<List, 4>;
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
@group(0) @binding(4) var<storage, read> narrow: array<u32>;
@group(0) @binding(5) var<storage, read> wide: array<f32>;
@group(0) @binding(6) var<storage, read_write> distances: array<f32>;
@group(0) @binding(7) var<storage, read_write> balls: array<u32>;

// The sum of the differences to a neighbour, for both fields. One that nobody knows counts as
// equal.
fn slope(at: vec3<u32>, own: vec2<f32>) -> vec2<f32> {
    if any(at >= field.nodes.xyz)
        || (flags[brick_index(field, at / BRICK)] & DONE) == 0u {
        return vec2(0.0);
    }
    let node = node_index(field, at);
    let there = vec2(narrow_pair(field, narrow[node]).x, wide[node]);
    return select(there - own, vec2(0.0), there == vec2(UNKNOWN));
}

@compute @workgroup_size(64)
fn finish(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = group.x + 256u * group.y;
    if slot >= lists[DONE_LIST].count {
        return;
    }
    let at = brick_at(field, bricks[DONE_LIST * field.bricks.w + slot]) * BRICK + in_brick(thread);
    if any(at >= field.nodes.xyz) {
        return;
    }
    let node = node_index(field, at);
    balls[node] = 0xffffffffu;
    let widths = vec2(field.narrow, field.wide);
    let pair = narrow_pair(field, narrow[node]);
    let own = min(vec2(pair.x, wide[node]), FAR * widths);
    let x = vec3(1u, 0u, 0u);
    let y = vec3(0u, 1u, 0u);
    let z = vec3(0u, 0u, 1u);
    var bend = slope(at - x, own) + slope(at + x, own) + slope(at - y, own) + slope(at + y, own);
    if DIM == 3u {
        bend += slope(at - z, own) + slope(at + z, own);
    }
    bend = clamp(bend / (field.step * field.step), -1.5 / widths, 1.5 / widths);
    // A blur pulls a bent surface inwards, and so do the straight lines between nodes. This is
    // how far, for a small bend.
    let sharp = own - (0.5 * widths * widths + field.step * field.step / 12.0) * bend;

    // The wide field is calm, so it decides unless the narrow one differs by more than noise.
    // Next to something solid it has less to go by, which makes it more noisy.
    let limit = 0.6 * field.spacing;
    let near = clamp(sharp, vec2(-limit), vec2(limit));
    let detail = near.y - near.x;
    let noise = 0.1 * field.spacing * (1.0 + 4.0 * pair.y);
    let trust = smoothstep(noise, 4.0 * noise, abs(detail));
    distances[node] = sharp.y - detail * trust;
}
