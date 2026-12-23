// Stable radix sort, lowest digit first. BITS comes from the program.
//
// For each digit: count how often each value occurs in every block, turn the counts into places
// with a prefix sum over all blocks of value 0, then of value 1 and so on, and move the elements
// there. Threads of a workgroup find those with the same digit through one bit mask per value.

const THREADS: u32 = 256u;
const WORDS: u32 = THREADS / 32u;
const ROUNDS: u32 = 16u;
const BLOCK: u32 = THREADS * ROUNDS;
const VALUES: u32 = 1u << BITS;

struct Digit {
    shift: u32,
    blocks: u32,
    first: u32,
    pad: u32,
}

@group(0) @binding(0) var<storage, read_write> keys_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> order_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(3) var<storage, read_write> order_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> places: array<u32>;
@group(0) @binding(5) var<uniform> digit: Digit;

fn digit_of(key: u32) -> u32 {
    return (key >> digit.shift) & (VALUES - 1u);
}

var<workgroup> histogram: array<atomic<u32>, VALUES>;

@compute @workgroup_size(THREADS)
fn count_digits(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    for (var round = 0u; round < ROUNDS; round++) {
        let i = group.x * BLOCK + round * THREADS + thread;
        if i < arrayLength(&keys_in) {
            atomicAdd(&histogram[digit_of(keys_in[i])], 1u);
        }
    }
    workgroupBarrier();
    if thread < VALUES {
        places[thread * digit.blocks + group.x] = atomicLoad(&histogram[thread]);
    }
}

var<workgroup> next: array<u32, VALUES>;
var<workgroup> masks: array<atomic<u32>, VALUES * WORDS>;

@compute @workgroup_size(THREADS)
fn move_elements(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    if thread < VALUES {
        next[thread] = places[thread * digit.blocks + group.x];
    }
    let word = thread / 32u;
    let bit = thread % 32u;
    for (var round = 0u; round < ROUNDS; round++) {
        for (var i = thread; i < VALUES * WORDS; i += THREADS) {
            atomicStore(&masks[i], 0u);
        }
        workgroupBarrier();

        let i = group.x * BLOCK + round * THREADS + thread;
        let valid = i < arrayLength(&keys_in);
        var key = 0u;
        var value = 0u;
        if valid {
            key = keys_in[i];
            value = digit_of(key);
            atomicOr(&masks[value * WORDS + word], 1u << bit);
        }
        workgroupBarrier();

        if valid {
            var place = next[value];
            for (var w = 0u; w < word; w++) {
                place += countOneBits(atomicLoad(&masks[value * WORDS + w]));
            }
            place += countOneBits(atomicLoad(&masks[value * WORDS + word]) & ((1u << bit) - 1u));
            keys_out[place] = key;
            if digit.first == 1u {
                order_out[place] = i;
            } else {
                order_out[place] = order_in[i];
            }
        }
        workgroupBarrier();

        if thread < VALUES {
            for (var w = 0u; w < WORDS; w++) {
                next[thread] += countOneBits(atomicLoad(&masks[thread * WORDS + w]));
            }
        }
        workgroupBarrier();
    }
}

// Count the elements with each key, for the start of each key.
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;

@compute @workgroup_size(THREADS)
fn count_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&keys_in) {
        atomicAdd(&counts[keys_in[id.x]], 1u);
    }
}
