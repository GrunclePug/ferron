// A smooth field, along one axis after the other. The last axis turns fullness into distance.

struct List {
    groups: vec3<u32>,
    count: u32,
}

struct Kernel {
    weights: array<vec4<f32>, 4>, // for nodes 0, 1, 2 and so on away
    width: f32,                   // of the field, with what the particles already have
    pairs: u32,                   // how many nodes away it ends
    narrow: u32,                  // 1 for the narrow field
    pad: u32,
}

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<uniform> kernel: Kernel;
@group(0) @binding(2) var<storage, read> lists: array<List, 4>;
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
@group(0) @binding(4) var<storage, read> before: array<u32>;
@group(0) @binding(5) var<storage, read_write> after: array<u32>;

// Beyond the grid everything is unknown.
fn load(row: u32, stride: u32, at: u32) -> vec2<f32> {
    if at < field.nodes[AXIS] {
        return unpack2x16unorm(before[row + stride * at]);
    }
    return vec2(0.0, 1.0);
}

fn two(row: u32, stride: u32, at: u32, k: u32) -> vec2<f32> {
    // Below 0 is a huge number, which is outside, too.
    return load(row, stride, at - k) + load(row, stride, at + k);
}

fn blurred(at: vec3<u32>) -> vec2<f32> {
    let node = node_index(field, at);
    var stride = 1u;
    if AXIS > 0u {
        stride = field.nodes.x;
    }
    if AXIS > 1u {
        stride *= field.nodes.y;
    }
    let row = node - stride * at[AXIS];
    let own = at[AXIS];
    var sum = kernel.weights[0].x * load(row, stride, own);
    for (var i = 0u; i < (kernel.pairs + 3u) / 4u; i++) {
        let k = 4u * i;
        let here = kernel.weights[i];
        let next = kernel.weights[i + 1u].x;
        sum += here.y * two(row, stride, own, k + 1u);
        sum += here.z * two(row, stride, own, k + 2u);
        sum += here.w * two(row, stride, own, k + 3u);
        sum += next * two(row, stride, own, k + 4u);
    }
    return sum;
}

// How many widths from the middle of a normal distribution a share of it ends. Made for this file
// with a fit that is off by at most 0.000015 for shares between -LAST and LAST, counted from the
// middle.
fn widths(share: f32) -> f32 {
    let q = clamp(share, -LAST, LAST);
    let r = q * q;
    let above = 2.50687328 + r * (-19.470134 + r * (43.94948322 - 23.82857832 * r));
    let below = 1.0 + r * (-8.80925528 + r * (24.36457694 - 20.36730962 * r));
    return q * above / below;
}

// The share of a normal distribution between its middle and FAR widths away from it.
const LAST: f32 = 0.48609655;

@compute @workgroup_size(64)
fn blur(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = group.x + 256u * group.y;
    if slot >= lists[LIST].count {
        return;
    }
    let at = brick_at(field, bricks[LIST * field.bricks.w + slot]) * BRICK + in_brick(thread);
    if any(at >= field.nodes.xyz) {
        return;
    }
    let pair = blurred(at);
    let node = node_index(field, at);
    if AXIS + 1u < DIM {
        after[node] = pack2x16unorm(pair);
        return;
    }
    let full = min(pair.x * field.most / max(1.0 - pair.y, 1.0 - ALL), 1.0);
    let away = widths(0.5 - full);
    if kernel.narrow == 1u {
        after[node] = pack2x16snorm(vec2(away / FAR, pair.y));
    } else {
        after[node] = bitcast<u32>(select(kernel.width * away, UNKNOWN, pair.y > ALL));
    }
}
