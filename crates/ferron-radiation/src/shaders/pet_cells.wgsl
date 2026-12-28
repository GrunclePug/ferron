// What a PET picture needs for each of its cells, and for each bin of lines.

struct Cells {
    size: vec3<u32>,
    axis: u32,              // that `blur` goes along. For `expect_turned` 1 if times don't count.
    many: f32,
    share: f32,             // that `improve` and `expect_turned` multiply with
    sigma: f32,             // of the bell curve [cells]
    radius: f32,            // nothing is further from the axis [cells]
}

@group(0) @binding(0) var<uniform> cells: Cells;
@group(0) @binding(1) var<storage, read> before: array<f32>;
@group(0) @binding(2) var<storage, read_write> after: array<f32>;
@group(0) @binding(3) var<storage, read_write> sums: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> seen: array<f32>;
// For each bin of lines: the straight and the turned pairs of a scan, and what came through of a tracer
// that is everywhere.
@group(0) @binding(5) var<storage, read> counts: array<u32>;
@group(0) @binding(6) var<storage, read> open: array<u32>;

const UNIT = 65536.0;
const OPEN_UNIT = 4096.0;
const LINE_BINS = vec4<u32>(32u, 12u, 24u, 20u);

fn number(id: vec3<u32>) -> u32 {
    return (id.z * cells.size.y + id.y) * cells.size.x + id.x;
}

// Turn sums back into numbers, and begin new ones.
@compute @workgroup_size(4, 4, 4)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= cells.size) {
        return;
    }
    let i = number(id);
    after[i] = f32(atomicExchange(&sums[i], 0u)) / UNIT;
}

// A bell curve along one axis. At the edges it is as if the last cells went on.
@compute @workgroup_size(4, 4, 4)
fn blur(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= cells.size) {
        return;
    }
    let reach = i32(ceil(3.0 * cells.sigma));
    let end = i32(cells.size[cells.axis]) - 1;
    var sum = 0.0;
    var whole = 0.0;
    for (var i = -reach; i < reach + 1; i++) {
        var at = id;
        at[cells.axis] = u32(clamp(i32(id[cells.axis]) + i, 0, end));
        let off = f32(i) / max(cells.sigma, 1e-6);
        let part = exp(-0.5 * off * off);
        sum += part * before[number(at)];
        whole += part;
    }
    after[number(id)] = sum / whole;
}

fn is_inside(id: vec3<u32>) -> bool {
    let off = vec2<f32>(id.xy) + 0.5 - 0.5 * vec2<f32>(cells.size.xy);
    return length(off) <= cells.radius;
}

// The first picture is the same everywhere.
@compute @workgroup_size(4, 4, 4)
fn begin(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= cells.size) {
        return;
    }
    after[number(id)] = select(0.0, 1.0, is_inside(id));
}

@compute @workgroup_size(4, 4, 4)
fn improve(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= cells.size) {
        return;
    }
    let i = number(id);
    let well = seen[i];
    // What is hardly seen would only be noise.
    if well < 1e-7 || !is_inside(id) {
        after[i] = 0.0;
        return;
    }
    after[i] *= before[i] * cells.share / well;
}

// How many turned pairs a line expects: as many as there are in its bin and those next to it, over what
// lines in them see.
@compute @workgroup_size(64)
fn expect_turned(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let bins = LINE_BINS;
    if i >= bins.x * bins.y * bins.z * bins.w {
        return;
    }
    let bin = vec4<u32>(i % bins.x, i / bins.x % bins.y, i / (bins.x * bins.y) % bins.z, i / (bins.x * bins.y * bins.z));
    // Turned pairs, and the tracer that is everywhere.
    var came = vec2(0.0);
    for (var k = 0u; k < 27u; k++) {
        let step = vec3<i32>(i32(k % 3u), i32(k / 3u % 3u), i32(k / 9u)) - 1;
        let near = vec3<i32>(i32(bin.x), i32(bin.z), i32(bin.w)) + step;
        if any(near < vec3(0)) || any(near >= vec3<i32>(vec3(bins.x, bins.z, bins.w))) {
            continue;
        }
        let other = ((u32(near.z) * bins.z + u32(near.y)) * bins.y + bin.y) * bins.x + u32(near.x);
        let part = select(1.0, 4.0, all(step == vec3(0)));
        came += part * vec2(f32(counts[2u * other + 1u]), f32(open[other]) / OPEN_UNIT);
    }
    if cells.axis == 1u {
        // Everything along these lines together.
        came = vec2(0.0);
        for (var k = 0u; k < bins.z; k++) {
            let other = ((bin.w * bins.z + k) * bins.y + bin.y) * bins.x + bin.x;
            came += vec2(f32(counts[2u * other + 1u]), f32(open[other]) / OPEN_UNIT);
        }
    }
    after[i] = cells.share * came.x / max(came.y, 1.0);
}
