// Find the cell of every particle.

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> cells: array<u32>;

@compute @workgroup_size(256)
fn assign_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&cells) {
        return;
    }
    var p: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        p[axis] = positions[i * DIM + axis];
    }
    cells[i] = grid_cell(grid, grid_coord(grid, p));
}
