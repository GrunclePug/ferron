// Measures what goes through gates, and the mean of a square over time. Comes after the shader
// of a kind of wave, with its `flow` and `brightness`, and after HALF: whether this is before (0)
// or after (1) the second half of a step.

struct Meter {
    axis: u32,
    at: u32,
    lower: vec2<u32>,
    upper: vec2<u32>,
    scale: f32,
    _pad: u32,
}

struct Span {
    // The step it began after.
    start: u32,
    // How many steps count.
    steps: f32,
}

@group(0) @binding(14) var<storage, read_write> clock: array<u32>;
@group(0) @binding(17) var<storage, read> meters: array<Meter>;
@group(0) @binding(18) var<storage, read_write> flows: array<f32>;
@group(0) @binding(19) var<storage, read_write> average: array<f32>;
@group(0) @binding(20) var<storage, read> span: Span;

var<workgroup> shares: array<f32, 64>;

@compute @workgroup_size(64)
fn gauge(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) k: u32) {
    let meter = meters[group.x];
    let size = meter.upper - meter.lower;
    let many = size.x * size.y;
    let each = (many + 63u) / 64u;
    var sum = 0.0;
    for (var n = k * each; n < min((k + 1u) * each, many); n++) {
        var id: vec3<u32>;
        id[meter.axis] = meter.at;
        id[(meter.axis + 1u) % 3u] = meter.lower.x + n % size.x;
        id[(meter.axis + 2u) % 3u] = meter.lower.y + n / size.x;
        sum += flow(id, index(id), meter.axis);
    }
    shares[k] = sum;
    workgroupBarrier();
    if k != 0u {
        return;
    }
    for (var n = 1u; n < 64u; n++) {
        sum += shares[n];
    }
    // One of the fields is half a step off. Half of the flow is with what the other one was
    // before that, and half with what it is after it.
    let gates = arrayLength(&meters);
    let samples = arrayLength(&flows) / gates;
    let here = clock[1] % samples * gates + group.x;
    let before = select(0.0, flows[here], HALF == 1u);
    flows[here] = before + 0.5 * meter.scale * sum;
}

@compute @workgroup_size(64)
fn blend(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    let share = 1.0 / clamp(f32(clock[1] - span.start), 1.0, span.steps);
    average[i] = mix(average[i], brightness(i), share);
}
