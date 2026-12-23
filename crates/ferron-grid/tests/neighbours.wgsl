// For every particle: the number of neighbours, and the sum of a number made from each of them,
// which only comes out right if they are the right ones.

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> starts: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read_write> sorted: array<f32>;
@group(0) @binding(5) var<storage, read_write> found: array<vec2<u32>>;

@compute @workgroup_size(256)
fn rearrange(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&order) {
        for (var axis = 0u; axis < DIM; axis++) {
            sorted[id.x * DIM + axis] = positions[order[id.x] * DIM + axis];
        }
    }
}

fn position(i: u32) -> Vec {
    var p: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        p[axis] = sorted[i * DIM + axis];
    }
    return p;
}

@compute @workgroup_size(256)
fn search(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&order) {
        return;
    }
    let p = position(id.x);
    let home = grid_coord(grid, p);
    var count = 0u;
    var sum = 0u;
    for (var k = 0u; k < NEIGHBOURS; k++) {
        let cell = grid_neighbour(grid, home, k);
        if cell == NO_CELL {
            continue;
        }
        for (var i = starts[cell]; i < starts[cell + 1u]; i++) {
            let offset = grid_offset(grid, p, position(i));
            if dot(offset, offset) < RADIUS * RADIUS && i != id.x {
                count += 1u;
                sum += (order[i] + 1u) * 2654435761u;
            }
        }
    }
    found[order[id.x]] = vec2(count, sum);
}
