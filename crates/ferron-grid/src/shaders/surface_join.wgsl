// The nodes next to walls and solids, before and after the blurs.
//
// From here on a node has two numbers in one `u32`: how full it is, and how much of what is
// around it is unknown because it lies in something solid. Both are 0 for a node in empty space.

struct List {
    groups: vec3<u32>,
    count: u32,
}

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> lists: array<List, 4>;
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
@group(0) @binding(4) var<storage, read> solids: array<Solid>;
@group(0) @binding(5) var<storage, read> near: array<u32>;
@group(0) @binding(6) var<storage, read_write> sums: array<u32>;
@group(0) @binding(7) var<storage, read> narrow: array<u32>;

// A brick counts as full from three quarters on. Matter at rest is never that thin, and a bubble
// that could be seen always leaves more room.
const FULL_FROM: u32 = 48u * 1024u;

// Matter fills three quarters of what is around a node this many widths inside of it, and one
// quarter as far outside.
const SOAKED: f32 = 0.6745;

// Deep inside of something solid only a few particles say how wet it is, so they count less if
// less than this is known. A sharp limit would flicker when a solid moves.
const SURE: f32 = 0.05;

var<workgroup> total: atomic<u32>;

fn unknown_at(brick: u32, place: vec3<f32>) -> f32 {
    let low = (place - field.low_walls.xyz) / field.step;
    let high = (field.high_walls.xyz - place) / field.step;
    var known = share(low.x) * share(high.x) * share(low.y) * share(high.y);
    if DIM == 3u {
        known *= share(low.z) * share(high.z);
    }
    return 1.0 - known * share(solid_distance(brick, place) / field.step);
}

// Puts both numbers together.
@compute @workgroup_size(64)
fn join(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = group.x + 256u * group.y;
    if slot >= lists[JOIN_LIST].count {
        return;
    }
    let brick = bricks[JOIN_LIST * field.bricks.w + slot];
    let at = brick_at(field, brick) * BRICK + in_brick(thread);
    let edge = (atomicLoad(&flags[brick]) & EDGE) != 0u;
    if all(at < field.nodes.xyz) {
        let node = node_index(field, at);
        let full = min(f32(sums[node]) / WHOLE, field.most);
        var unknown = 0.0;
        if edge {
            unknown = unknown_at(brick, place_of(field, at));
        }
        sums[node] = pack2x16unorm(vec2(full / field.most, unknown));
        atomicAdd(&total, u32(full * 1024.0));
    } else {
        // Nothing is known about places beyond the grid, and nothing depends on them.
        atomicAdd(&total, 1024u);
    }
    workgroupBarrier();
    if thread == 0u && !edge && atomicLoad(&total) >= FULL_FROM {
        atomicOr(&flags[brick], FULL);
    }
}

// Lets matter go on into the walls and solids that it touches, so that the wide field doesn't
// draw it towards those that it doesn't touch.
@compute @workgroup_size(64)
fn soak(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = group.x + 256u * group.y;
    if slot >= lists[DONE_LIST].count {
        return;
    }
    let brick = bricks[DONE_LIST * field.bricks.w + slot];
    let at = brick_at(field, brick) * BRICK + in_brick(thread);
    if (atomicLoad(&flags[brick]) & EDGE) == 0u || any(at >= field.nodes.xyz) {
        return;
    }
    let node = node_index(field, at);
    let pair = unpack2x16unorm(sums[node]);
    let around = narrow_pair(field, narrow[node]);
    if pair.y > 0.0 && around.x < UNKNOWN {
        let wet = smoothstep(-SOAKED, SOAKED, -around.x / field.narrow);
        let sure = smoothstep(1.0 - ALL, SURE, 1.0 - around.y);
        sums[node] = pack2x16unorm(
            vec2(pair.x + pair.y * wet * sure / field.most, pair.y * (1.0 - sure)));
    }
}
