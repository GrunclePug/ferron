// Stable counting sort. Each stage is a dispatch of its own, because WGSL only orders memory
// between the threads of one workgroup.
//
// 1. count: count the elements with each key. The counter also hands every element a slot among
//    those with its key, in whatever order the threads arrive.
// 2. A prefix sum turns the counts into the start of each key.
// 3. place: put every element in its slot.
// 4. rank: order the elements of each key by index, so the arrival order no longer matters.

@group(0) @binding(0) var<storage, read_write> keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> starts: array<u32>;
@group(0) @binding(2) var<storage, read_write> slots: array<u32>;
@group(0) @binding(3) var<storage, read_write> placed: array<u32>;
@group(0) @binding(4) var<storage, read_write> order: array<u32>;

@compute @workgroup_size(256)
fn count(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&keys) {
        slots[id.x] = atomicAdd(&counts[keys[id.x]], 1u);
    }
}

@compute @workgroup_size(256)
fn place(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&keys) {
        placed[starts[keys[id.x]] + slots[id.x]] = id.x;
    }
}

@compute @workgroup_size(256)
fn rank(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&placed) {
        return;
    }
    let element = placed[id.x];
    let key = keys[element];
    let start = starts[key];
    let end = starts[key + 1u];
    var earlier = 0u;
    for (var i = start; i < end; i++) {
        earlier += u32(placed[i] < element);
    }
    order[start + earlier] = element;
}
