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

// What each thread found, before it is added up. TEAM threads work on a node together, because on
// the higher planes there are far fewer nodes than threads, and each has a lot to do.
var<workgroup> found: array<array<f32, TERMS>, THREADS>;
var<workgroup> found_open: array<u32, THREADS>;

@compute @workgroup_size(THREADS)
fn interact(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let number = group.x * (THREADS / plane.team) + thread / plane.team;
    let mate = thread % plane.team;
    let node = plane.first + number;
    var opened = 0u;
    if number < tree[plane.number] {
        let middle = part(boxes[2u * node]);
        let size = boxes[2u * node].w;
        let reach = part(boxes[2u * node + 1u]);
        let parent = rank_above[number + 1u] - 1u;
        if mate == 0u {
            let above = boxes[2u * (plane.above + parent)];
            inherit(plane.above + parent, (middle - part(above)) / above.w, size / above.w);
        }
        // Mates take turns with the nodes there are to look at.
        var turn = mate;
        for (var i = list_starts_above[parent]; i < list_starts_above[parent + 1u]; i++) {
            let first = tree[CHILDREN + list_above[i]];
            let end = tree[CHILDREN + list_above[i] + 1u];
            var other = first + turn;
            for (var turns = 0u; turns < MOST && other < end; turns++) {
                let box = boxes[2u * other];
                let away = part(box) - middle;
                if too_close(away, reach + part(boxes[2u * other + 1u])) {
                    opened++;
                } else {
                    attract(other, away, size, box.w);
                }
                other += plane.team;
            }
            turn = other - end;
        }
    }
    found[thread] = local;
    found_open[thread] = opened;
    for (var round = 0u; round < 8u && (1u << round) < plane.team; round++) {
        let step = 1u << round;
        workgroupBarrier();
        if mate % (2u * step) == 0u {
            for (var i = 0u; i < TERMS; i++) {
                found[thread][i] += found[thread + step][i];
            }
            found_open[thread] += found_open[thread + step];
        }
    }
    if mate == 0u && number <= plane.room {
        list_starts[number] = found_open[thread];
        if number < tree[plane.number] {
            for (var i = 0u; i < TERMS; i++) {
                locals[node * TERMS + i] = found[thread][i];
            }
        }
    }
}

// Put the nodes that `interact` left out on the list. Each mate first counts its own, so that it
// knows where they go.
@compute @workgroup_size(THREADS)
fn write_list(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let number = group.x * (THREADS / plane.team) + thread / plane.team;
    let mate = thread % plane.team;
    let node = plane.first + number;
    let there = number < tree[plane.number];
    var middle: Vec;
    var reach: Vec;
    var from_entry = 0u;
    var to_entry = 0u;
    if there {
        middle = part(boxes[2u * node]);
        reach = part(boxes[2u * node + 1u]);
        let parent = rank_above[number + 1u] - 1u;
        from_entry = list_starts_above[parent];
        to_entry = list_starts_above[parent + 1u];
    }
    var to = 0u;
    // Those who work alone know where to start.
    for (var round = select(0u, 1u, plane.team == 1u); round < 2u; round++) {
        if round == 1u {
            to = 0u;
            if there {
                to = list_starts[number];
                for (var i = thread - mate; i < thread; i++) {
                    to += found_open[i];
                }
            }
        }
        var turn = mate;
        for (var i = from_entry; i < to_entry; i++) {
            let first = tree[CHILDREN + list_above[i]];
            let end = tree[CHILDREN + list_above[i] + 1u];
            var other = first + turn;
            for (var turns = 0u; turns < MOST && other < end; turns++) {
                let away = part(boxes[2u * other]) - middle;
                if too_close(away, reach + part(boxes[2u * other + 1u])) {
                    if round == 1u && to < plane.list_room {
                        list[to] = other;
                    }
                    to++;
                }
                other += plane.team;
            }
            turn = other - end;
        }
        if round == 0u {
            found_open[thread] = to;
            workgroupBarrier();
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

// Most nodes that one thread goes through. A node with few bodies next to a dense cluster can have
// all of that cluster on its list, and everybody would have to wait for its threads. So other
// threads help out with what is left.
const ENOUGH: u32 = 128u;

// For each node of the lowest plane: where its helpers begin.
@group(0) @binding(24) var<storage, read_write> helpers: array<u32>;
// Which node each helper helps.
@group(0) @binding(25) var<storage, read_write> helped: array<u32>;
// What a helper found, for each of the bodies that can be in a node.
@group(0) @binding(26) var<storage, read_write> help: array<vec4<f32>>;

@compute @workgroup_size(64)
fn count_helpers(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x > plane.room {
        return;
    }
    helpers[id.x] = 0u;
    if id.x < tree[plane.number] {
        let long = list_starts[id.x + 1u] - list_starts[id.x];
        helpers[id.x] = (max(long, 1u) - 1u) / ENOUGH;
    }
}

@compute @workgroup_size(64)
fn send_helpers(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= tree[plane.number] {
        return;
    }
    for (var i = helpers[id.x]; i < min(helpers[id.x + 1u], arrayLength(&helped)); i++) {
        helped[i] = id.x;
    }
}

// A body, or nothing from `end` on.
fn body_before(j: u32, end: u32) -> vec4<f32> {
    let body = bodies[j];
    return vec4(body.xyz, select(0.0, body.w, j < end));
}

// What the bodies on a part of the list of a leaf do to body `i`.
fn pull_of(i: u32, from_entry: u32, to_entry: u32) -> vec4<f32> {
    let place = part(bodies[i]);
    var force = vec4(0.0);
    for (var entry = from_entry; entry < to_entry; entry++) {
        let first = tree[CHILDREN + list[entry]];
        let end = tree[CHILDREN + list[entry] + 1u];
        for (var j = first; j < min(end, MOST); j += 4u) {
            force += pull_four(
                place,
                bodies[j],
                body_before(j + 1u, end),
                body_before(j + 2u, end),
                body_before(j + 3u, end),
            );
        }
    }
    return force;
}

@compute @workgroup_size(256)
fn give_help(@builtin(global_invocation_id) id: vec3<u32>) {
    let helper = id.x / settings.leaf;
    if helper >= min(helpers[plane.room], arrayLength(&helped)) {
        return;
    }
    let leaf = helped[helper];
    let i = tree[CHILDREN + plane.first + leaf] + id.x % settings.leaf;
    if i < tree[CHILDREN + plane.first + leaf + 1u] {
        let start = list_starts[leaf] + (helper - helpers[leaf] + 1u) * ENOUGH;
        help[id.x] = pull_of(i, start, min(start + ENOUGH, list_starts[leaf + 1u]));
    }
}

// What far nodes do to a body, and each of the bodies near it.
@compute @workgroup_size(256)
fn come_near(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.count {
        return;
    }
    let leaf = rank[id.x + 1u] - 1u;
    let box = boxes[2u * (plane.first + leaf)];
    let start = list_starts[leaf];
    let end = min(start + ENOUGH, list_starts[leaf + 1u]);
    forces[id.x] = feel(plane.first + leaf, (part(bodies[id.x]) - part(box)) / box.w, box.w)
        + pull_of(id.x, start, end);
}

@compute @workgroup_size(256)
fn take_help(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.count {
        return;
    }
    let leaf = rank[id.x + 1u] - 1u;
    let own = id.x - tree[CHILDREN + plane.first + leaf];
    var force = vec4(0.0);
    for (var i = helpers[leaf]; i < min(helpers[leaf + 1u], arrayLength(&helped)); i++) {
        force += help[i * settings.leaf + own];
    }
    forces[id.x] += force;
}
