// Adding up what nodes do to each other, after Stücker and Foldal 2026 (arXiv:2609.09307).
//
// Upwards, each node gets the moments of its children. Downwards, each node looks at all nodes
// next to its parent, and their children. What is far enough away counts as one, and what isn't
// goes on a list for the plane below. On the lowest plane the bodies themselves are left.
//
// Every node adds up what it feels on its own and always in the same order, so there are no
// atomics, and the same bodies give the same bytes.

// For each node of this plane: how many nodes of the plane above begin before it.
@group(0) @binding(8) var<storage, read_write> rank_above: array<u32>;
// Two for each node: its middle and its size, and how far it goes along each axis from there.
@group(0) @binding(9) var<storage, read_write> boxes: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> moments: array<f32>;
@group(0) @binding(11) var<storage, read_write> locals: array<f32>;
// What is on the list of node `i` is from `list_starts[i]` up to `list_starts[i + 1]`.
@group(0) @binding(12) var<storage, read_write> list_starts_above: array<u32>;
@group(0) @binding(13) var<storage, read_write> list_above: array<u32>;
@group(0) @binding(14) var<storage, read_write> list_starts: array<u32>;
@group(0) @binding(15) var<storage, read_write> list: array<u32>;

// The size of a node that is a single point. It only has to be above 0.
const SMALLEST: f32 = 1e-15;

fn save_box(node: u32, low: Vec, high: Vec) -> f32 {
    let reach = 0.5 * (high - low);
    let size = max(length(reach), SMALLEST);
    boxes[2u * node] = whole(0.5 * (low + high), size);
    boxes[2u * node + 1u] = whole(reach, 0.0);
    return size;
}

@compute @workgroup_size(64)
fn gather_leaves(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= tree[plane.number] {
        return;
    }
    let node = plane.first + id.x;
    let first = tree[CHILDREN + node];
    let end = tree[CHILDREN + node + 1u];
    var low = Vec(FAR);
    var high = Vec(-FAR);
    for (var i = first; i < end; i++) {
        let place = part(bodies[i]);
        low = min(low, place);
        high = max(high, place);
    }
    let size = save_box(node, low, high);
    let middle = 0.5 * (low + high);
    for (var i = first; i < end; i++) {
        let body = bodies[i];
        add_body((part(body) - middle) / size, body.w);
    }
    for (var i = 0u; i < TERMS; i++) {
        moments[node * TERMS + i] = moment[i];
    }
}

@compute @workgroup_size(64)
fn gather_nodes(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= tree[plane.number] {
        return;
    }
    let node = plane.first + id.x;
    let first = tree[CHILDREN + node];
    let end = tree[CHILDREN + node + 1u];
    var low = Vec(FAR);
    var high = Vec(-FAR);
    for (var child = first; child < end; child++) {
        let place = part(boxes[2u * child]);
        let reach = part(boxes[2u * child + 1u]);
        low = min(low, place - reach);
        high = max(high, place + reach);
    }
    let size = save_box(node, low, high);
    let middle = 0.5 * (low + high);
    for (var child = first; child < end; child++) {
        let box = boxes[2u * child];
        add_child(child, (part(box) - middle) / size, box.w / size);
    }
    for (var i = 0u; i < TERMS; i++) {
        moments[node * TERMS + i] = moment[i];
    }
}

// Whether two nodes are too large for their distance.
fn too_close(away: Vec, reach: Vec) -> bool {
    return dot(reach, reach) >= settings.opening_squared * dot(away, away);
}

@compute @workgroup_size(64)
fn interact(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x > plane.room {
        return;
    }
    if id.x >= tree[plane.number] {
        list_starts[id.x] = 0u;
        return;
    }
    let node = plane.first + id.x;
    let middle = part(boxes[2u * node]);
    let size = boxes[2u * node].w;
    let reach = part(boxes[2u * node + 1u]);

    let parent = rank_above[id.x + 1u] - 1u;
    let above = boxes[2u * (plane.above + parent)];
    inherit(plane.above + parent, (middle - part(above)) / above.w, size / above.w);

    var opened = 0u;
    for (var i = list_starts_above[parent]; i < list_starts_above[parent + 1u]; i++) {
        let first = tree[CHILDREN + list_above[i]];
        let end = tree[CHILDREN + list_above[i] + 1u];
        for (var other = first; other < end; other++) {
            let box = boxes[2u * other];
            let away = part(box) - middle;
            if too_close(away, reach + part(boxes[2u * other + 1u])) {
                opened++;
            } else {
                attract(other, away, size, box.w);
            }
        }
    }
    list_starts[id.x] = opened;
    for (var i = 0u; i < TERMS; i++) {
        locals[node * TERMS + i] = local[i];
    }
}

// Put the nodes that `interact` left out on the list.
@compute @workgroup_size(64)
fn write_list(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= tree[plane.number] {
        return;
    }
    let node = plane.first + id.x;
    let middle = part(boxes[2u * node]);
    let reach = part(boxes[2u * node + 1u]);
    let parent = rank_above[id.x + 1u] - 1u;
    var to = list_starts[id.x];
    for (var i = list_starts_above[parent]; i < list_starts_above[parent + 1u]; i++) {
        let first = tree[CHILDREN + list_above[i]];
        let end = tree[CHILDREN + list_above[i] + 1u];
        for (var other = first; other < end; other++) {
            let away = part(boxes[2u * other]) - middle;
            if too_close(away, reach + part(boxes[2u * other + 1u])) {
                if to < plane.list_room {
                    list[to] = other;
                }
                to++;
            }
        }
    }
}

@compute @workgroup_size(1)
fn check_list() {
    let needed = list_starts[plane.room];
    tree[NEEDED_LIST + plane.number] = needed;
    if needed > plane.list_room {
        tree[FAILED] = 1u;
    }
}

// What far nodes do to a body, and each of the bodies near it.
@compute @workgroup_size(256)
fn come_near(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.count {
        return;
    }
    let leaf = rank[id.x + 1u] - 1u;
    let place = part(bodies[id.x]);
    let box = boxes[2u * (plane.first + leaf)];
    var force = feel(plane.first + leaf, (place - part(box)) / box.w, box.w);
    for (var i = list_starts[leaf]; i < list_starts[leaf + 1u]; i++) {
        let first = tree[CHILDREN + list[i]];
        let end = tree[CHILDREN + list[i] + 1u];
        for (var j = first; j < end; j++) {
            if j != id.x {
                let other = bodies[j];
                force += pull(part(other) - place, other.w);
            }
        }
    }
    forces[id.x] = force;
}
