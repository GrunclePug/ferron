// Exclusive prefix sum in two passes: add up each block, then number the elements of each block
// starting from the sum of all earlier blocks. The block sums get the same treatment one level up.

const THREADS: u32 = 256u;
const PER_THREAD: u32 = 4u;
const BLOCK: u32 = THREADS * PER_THREAD;

@group(0) @binding(0) var<storage, read_write> values: array<u32>;
@group(0) @binding(1) var<storage, read_write> blocks: array<u32>;

var<workgroup> sums: array<u32, THREADS>;

// Make sums[i] the sum of sums[0..=i].
fn accumulate(thread: u32) {
    for (var bit = 0u; bit < 8u; bit++) {
        workgroupBarrier();
        if ((thread >> bit) & 1u) == 1u {
            sums[thread] += sums[((thread >> bit) << bit) - 1u];
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(THREADS)
fn sum_blocks(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let first = group.x * BLOCK + thread * PER_THREAD;
    var sum = 0u;
    for (var i = first; i < min(first + PER_THREAD, arrayLength(&values)); i++) {
        sum += values[i];
    }
    sums[thread] = sum;
    accumulate(thread);
    if thread == 0u {
        blocks[group.x] = sums[THREADS - 1u];
    }
}

@compute @workgroup_size(THREADS)
fn number_elements(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let first = group.x * BLOCK + thread * PER_THREAD;
    let end = min(first + PER_THREAD, arrayLength(&values));
    var sum = 0u;
    for (var i = first; i < end; i++) {
        sum += values[i];
    }
    sums[thread] = sum;
    accumulate(thread);

    var next = blocks[group.x];
    if thread > 0u {
        next += sums[thread - 1u];
    }
    for (var i = first; i < end; i++) {
        let value = values[i];
        values[i] = next;
        next += value;
    }
}
