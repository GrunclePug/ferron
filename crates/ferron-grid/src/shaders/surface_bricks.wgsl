// Which bricks of nodes have work to do. Nearly everything in a tank is full or empty, and only
// what is close to the surface needs an exact distance.

struct List {
    groups: array<atomic<u32>, 3>,
    count: atomic<u32>,
}

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> lists: array<List, 4>;
@group(0) @binding(3) var<storage, read_write> bricks: array<u32>;
@group(0) @binding(4) var<storage, read> solids: array<Solid>;
@group(0) @binding(5) var<storage, read_write> near: array<u32>;

fn enlist(list: u32, brick: u32) {
    let slot = atomicAdd(&lists[list].count, 1u);
    bricks[list * field.bricks.w + slot] = brick;
    // Rows of 256 workgroups, because there can be more than fit along one axis.
    if slot % 256u == 0u {
        atomicAdd(&lists[list].groups[1], 1u);
    }
}

// Finds the walls and solids that are close enough to matter.
@compute @workgroup_size(64)
fn survey(@builtin(global_invocation_id) id: vec3<u32>) {
    let brick = id.x;
    if brick >= field.bricks.w {
        return;
    }
    let half = 0.5 * vec3<f32>(BRICK - 1u) * field.step;
    let middle = place_of(field, brick_at(field, brick) * BRICK) + half;
    let margin = 1.5 * field.step;
    var edge = any(middle - half - margin < field.low_walls.xyz)
        || any(middle + half + margin > field.high_walls.xyz);
    var word = 0u;
    for (var i = 0u; i < field.solids; i++) {
        if distance_to(solids[i], middle) < length(half) + margin {
            word |= 1u << (i % 32u);
            edge = true;
        }
        if i % 32u == 31u || i + 1u == field.solids {
            near[brick * NEAR_WORDS + i / 32u] = word;
            word = 0u;
        }
    }
    if edge {
        atomicOr(&flags[brick], EDGE);
    }
    if edge || atomicLoad(&flags[brick]) != 0u {
        enlist(JOIN_LIST, brick);
    }
}

// Finds the bricks around the surface.
@compute @workgroup_size(64)
fn choose(@builtin(global_invocation_id) id: vec3<u32>) {
    let brick = id.x;
    if brick >= field.bricks.w {
        return;
    }
    let at = vec3<i32>(brick_at(field, brick));
    var full = false;
    var empty = false;
    var other = false;
    for (var k = 0u; k < NEIGHBOURS; k++) {
        let layer = select(i32(k / 9u) - 1, 0, DIM == 2u);
        let to = at + vec3(vec2<i32>(vec2(k, k / 3u) % 3u) - 1, layer);
        if any(to < vec3(0)) || any(to >= vec3<i32>(field.bricks.xyz)) {
            continue;
        }
        let flag = atomicLoad(&flags[brick_index(field, vec3<u32>(to))]);
        if (flag & FULL) != 0u {
            full = true;
        } else if (flag & TOUCHED) == 0u {
            empty = true;
        } else {
            other = true;
        }
    }
    if other || (full && empty) {
        atomicOr(&flags[brick], MIXED);
    }
}

fn any_around(brick: u32, reach: vec3<i32>, flag: u32) -> bool {
    let at = vec3<i32>(brick_at(field, brick));
    let low = max(at - reach, vec3(0));
    let high = min(at + reach, vec3<i32>(field.bricks.xyz) - 1);
    for (var z = low.z; z < high.z + 1; z++) {
        for (var y = low.y; y < high.y + 1; y++) {
            for (var x = low.x; x < high.x + 1; x++) {
                if (atomicLoad(&flags[brick_index(field, vec3<u32>(vec3(x, y, z)))]) & flag) != 0u {
                    return true;
                }
            }
        }
    }
    return false;
}

// Walls and solids close to the surface get distances, too, to find out how far matter fills them.
@compute @workgroup_size(64)
fn add_edges(@builtin(global_invocation_id) id: vec3<u32>) {
    let brick = id.x;
    if brick >= field.bricks.w {
        return;
    }
    let reach = vec3(i32(field.reach));
    let flag = atomicLoad(&flags[brick]);
    if (flag & MIXED) != 0u || ((flag & EDGE) != 0u && any_around(brick, reach, MIXED)) {
        atomicOr(&flags[brick], DONE);
        enlist(DONE_LIST, brick);
    }
}

// What a blur along z reads has to be there first, and what the one before that reads.
@compute @workgroup_size(64)
fn add_before_z(@builtin(global_invocation_id) id: vec3<u32>) {
    let brick = id.x;
    if brick < field.bricks.w && any_around(brick, vec3(0, 0, i32(field.reach)), DONE) {
        atomicOr(&flags[brick], BEFORE_Y);
        enlist(Y_LIST, brick);
    }
}

@compute @workgroup_size(64)
fn add_before_y(@builtin(global_invocation_id) id: vec3<u32>) {
    let brick = id.x;
    let flag = select(BEFORE_Y, DONE, DIM == 2u);
    if brick < field.bricks.w && any_around(brick, vec3(0, i32(field.reach), 0), flag) {
        enlist(X_LIST, brick);
    }
}
