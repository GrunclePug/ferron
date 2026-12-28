// Building the tree, after Stücker and Foldal 2026 (arXiv:2609.09307).
//
// Bodies are sorted along a curve that visits one box after the other. A node is a box that comes
// from halving space again and again, first along one axis and then along the next, so it is a
// range of the sorted bodies. The tree is a few planes of ever larger nodes. On each plane the
// nodes are the largest boxes with no more bodies than that plane allows. So bodies `i - 1` and
// `i` are in different nodes just when the smallest box around both has more bodies than that.

// `Plane` in tree.rs.
struct Plane {
    number: u32,
    // Where its nodes begin in the list of all nodes, and those of the planes next to it.
    first: u32,
    below: u32,
    above: u32,
    // How many nodes there can be, and how many below. Below the lowest plane are the bodies.
    room: u32,
    room_below: u32,
    list_room: u32,
    // How many threads work on each node together.
    team: u32,
}

@group(0) @binding(1) var<uniform> plane: Plane;
@group(0) @binding(3) var<storage, read_write> keys: array<vec2<u32>>;
// How many planes have a new node that begins with each body.
@group(0) @binding(4) var<storage, read_write> levels: array<u32>;
// The first body of each node.
@group(0) @binding(5) var<storage, read_write> starts: array<u32>;
// For each node of the plane below: how many nodes of this plane begin before it.
@group(0) @binding(7) var<storage, read_write> rank: array<u32>;
@group(0) @binding(22) var<storage, read_write> blocks: array<vec4<f32>>;
// The lowest corner of all bodies, and how many cells fit in a length.
@group(0) @binding(23) var<storage, read_write> space: vec4<f32>;

const PER_THREAD: u32 = 4u;
const BLOCK: u32 = 256u * PER_THREAD;
const FAR: f32 = 3.4e38;

var<workgroup> lowest: array<Vec, 256>;
var<workgroup> highest: array<Vec, 256>;

// Bring what each thread found together in thread 0.
fn join(thread: u32) {
    for (var i = 0u; i < 8u; i++) {
        let step = 1u << i;
        workgroupBarrier();
        if thread % (2u * step) == 0u {
            lowest[thread] = min(lowest[thread], lowest[thread + step]);
            highest[thread] = max(highest[thread], highest[thread + step]);
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn bounds(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    var low = Vec(FAR);
    var high = Vec(-FAR);
    let first = group.x * BLOCK + thread * PER_THREAD;
    for (var i = first; i < min(first + PER_THREAD, settings.count); i++) {
        let place = ahead(i);
        low = min(low, place);
        high = max(high, place);
    }
    lowest[thread] = low;
    highest[thread] = high;
    join(thread);
    if thread == 0u {
        blocks[2u * group.x] = whole(lowest[0], 0.0);
        blocks[2u * group.x + 1u] = whole(highest[0], 0.0);
    }
}

@compute @workgroup_size(256)
fn bounds_of_all(@builtin(local_invocation_index) thread: u32) {
    var low = Vec(FAR);
    var high = Vec(-FAR);
    for (var i = thread; i < min(arrayLength(&blocks) / 2u, MOST); i += 256u) {
        low = min(low, part(blocks[2u * i]));
        high = max(high, part(blocks[2u * i + 1u]));
    }
    lowest[thread] = low;
    highest[thread] = high;
    join(thread);
    if thread == 0u {
        let size = highest[0] - lowest[0];
        let far = max(abs(lowest[0]), abs(highest[0]));
        var side = 1e-30;
        for (var axis = 0u; axis < DIM; axis++) {
            side = max(side, max(size[axis], 1e-7 * far[axis]));
        }
        space = whole(lowest[0], f32(1u << BITS) / side);
    }
}

// The number of the cell a body is in, along the curve.
@compute @workgroup_size(256)
fn find_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.count {
        return;
    }
    let from_corner = (ahead(id.x) - part(space)) * space.w;
    let cell = min(UVec(max(from_corner, Vec(0.0))), UVec((1u << BITS) - 1u));
    var key = vec2(0u);
    for (var bit = 0u; bit < BITS; bit++) {
        for (var axis = 0u; axis < DIM; axis++) {
            let to = bit * DIM + axis;
            key[to / 32u] |= ((cell[axis] >> bit) & 1u) << (to % 32u);
        }
    }
    keys[id.x] = key;
}

// The highest bit that is set, or -1.
fn highest_bit(key: vec2<u32>) -> i32 {
    if key.y != 0u {
        return 32 + i32(firstLeadingBit(key.y));
    }
    return i32(firstLeadingBit(key.x));
}

// How many bodies before (or after) body `i` are in the same box, which is all keys that only
// differ up to `bit`. Stops counting somewhere past `most`.
fn reach(i: u32, after: bool, bit: i32, most: u32) -> u32 {
    let room = select(i, settings.count - 1u - i, after);
    let key = keys[i];
    var far = 1u;
    for (var round = 0u; round < 32u && far <= min(most, room); round++) {
        let other = select(i - far, i + far, after);
        if highest_bit(keys[other] ^ key) > bit {
            break;
        }
        far *= 2u;
    }
    // `inside` is in the box. `outside` is not, or is too far.
    var inside = far / 2u;
    var outside = min(far, min(most, room) + 1u);
    for (var round = 0u; round < 32u && outside - inside > 1u; round++) {
        let middle = (inside + outside) / 2u;
        let other = select(i - middle, i + middle, after);
        if highest_bit(keys[other] ^ key) > bit {
            outside = middle;
        } else {
            inside = middle;
        }
    }
    return inside;
}

// The most bodies that a node can have.
fn largest(number: u32) -> u32 {
    return settings.leaf << (GROWTH * number);
}

@compute @workgroup_size(256)
fn find_levels(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= settings.count {
        return;
    }
    if i == 0u {
        // A new node on every plane, and the root.
        levels[0] = settings.planes + 1u;
        return;
    }
    let bit = highest_bit(keys[i - 1u] ^ keys[i]);
    let most = largest(settings.planes - 1u);
    let bodies_inside = 2u + reach(i - 1u, false, bit, most) + reach(i, true, bit, most);
    var level = 0u;
    for (; level < settings.planes && bodies_inside > largest(level); level++) {}
    levels[i] = level;
}

// 1 for each node below that is the first in a node of this plane. A prefix sum follows.
@compute @workgroup_size(256)
fn mark(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x > plane.room_below {
        return;
    }
    var is_first = false;
    if plane.number == 0u {
        is_first = id.x < settings.count && levels[id.x] > 0u;
    } else if id.x < tree[plane.number - 1u] {
        is_first = levels[starts[plane.below + id.x]] > plane.number;
    }
    rank[id.x] = u32(is_first);
}

// Write down where the nodes begin, and after the last one where it ends.
@compute @workgroup_size(256)
fn begin_nodes(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    var below = settings.count;
    if plane.number > 0u {
        below = tree[plane.number - 1u];
    }
    if i >= below {
        return;
    }
    let node = rank[i];
    if rank[i + 1u] != node && node <= plane.room {
        if plane.number == 0u {
            starts[plane.first + node] = i;
            tree[CHILDREN + plane.first + node] = i;
        } else {
            starts[plane.first + node] = starts[plane.below + i];
            tree[CHILDREN + plane.first + node] = plane.below + i;
        }
    }
    if i == below - 1u {
        let nodes = rank[i + 1u];
        if nodes <= plane.room {
            starts[plane.first + nodes] = settings.count;
            tree[CHILDREN + plane.first + nodes] = select(plane.below, 0u, plane.number == 0u) + below;
        }
        tree[plane.number] = min(nodes, plane.room);
        tree[NEEDED_NODES + plane.number] = nodes;
        if nodes > plane.room {
            tree[FAILED] = 1u;
        }
    }
}
