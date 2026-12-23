// Walking the grid from another shader. Needs the dimension prelude of ferron-gpu in front.

struct GridParams {
    lower: vec4<f32>,  // corner of the box with the smallest coordinates
    size: vec4<f32>,   // length of each side of the box
    scale: vec4<f32>,  // cells for each unit of length
    cells: vec4<u32>,  // cells along each axis
    wrap: vec4<u32>,   // 1 if the axis wraps around
}

// What grid_neighbour returns behind a wall.
const NO_CELL: u32 = 0xffffffffu;

// The cell that holds position p, counted along each axis. Positions behind a wall belong to
// the cell next to it.
fn grid_coord(g: GridParams, p: Vec) -> UVec {
    var coord: UVec;
    for (var axis = 0u; axis < DIM; axis++) {
        let cells = f32(g.cells[axis]);
        var c = (p[axis] - g.lower[axis]) * g.scale[axis];
        if g.wrap[axis] == 1u {
            c -= floor(c / cells) * cells;
        }
        // Converting to u32 turns anything below 0 into 0.
        coord[axis] = min(u32(c), g.cells[axis] - 1u);
    }
    return coord;
}

// The number of the cell at coord.
fn grid_cell(g: GridParams, coord: UVec) -> u32 {
    var cell = 0u;
    for (var axis = DIM; axis > 0u; axis--) {
        cell = cell * g.cells[axis - 1u] + coord[axis - 1u];
    }
    return cell;
}

// The number of the neighbour k, from 0 to NEIGHBOURS - 1, of the cell at coord. The cell itself
// is one of them. NO_CELL if there is a wall in between.
fn grid_neighbour(g: GridParams, coord: UVec, k: u32) -> u32 {
    var neighbour: UVec;
    var rest = k;
    for (var axis = 0u; axis < DIM; axis++) {
        let cells = g.cells[axis];
        // One too far, so that it can't go below 0.
        let c = coord[axis] + rest % 3u;
        rest /= 3u;
        if g.wrap[axis] == 1u {
            neighbour[axis] = (c + cells - 1u) % cells;
        } else if c == 0u || c > cells {
            return NO_CELL;
        } else {
            neighbour[axis] = c - 1u;
        }
    }
    return grid_cell(g, neighbour);
}

// The way from a to b, or to the nearest copy of b if the box wraps around.
fn grid_offset(g: GridParams, a: Vec, b: Vec) -> Vec {
    var offset = b - a;
    for (var axis = 0u; axis < DIM; axis++) {
        if g.wrap[axis] == 1u {
            offset[axis] -= round(offset[axis] / g.size[axis]) * g.size[axis];
        }
    }
    return offset;
}
