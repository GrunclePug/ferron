// Walking the grid from another shader. Needs the dimension prelude of ferron-gpu in front.

struct GridParams {
    lower: vec4<f32>,   // corner of the box with the smallest coordinates
    size: vec4<f32>,    // length of each side of the box
    scale: vec4<f32>,   // cells for each unit of length
    inverse: vec4<f32>, // 1 / size
    cells: vec4<u32>,   // cells along each axis
    wrap: vec4<u32>,    // 1 if the axis wraps around
}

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

// Cells next to each other in memory: from the number `first` up to, but not including, `end`.
struct CellRange {
    first: u32,
    end: u32,
}

const RANGES: u32 = NEIGHBOURS / 3u * 2u;

// All cells around the one at coord, itself included, in ranges numbered from 0 to RANGES - 1.
// Some are empty.
//
// Cells are numbered along x first, so the three in a row are one range. Every second range is
// for the cell on the other side of the box, if the row wraps around right there.
fn grid_range(g: GridParams, coord: UVec, k: u32) -> CellRange {
    let across = g.cells.x;
    var first = max(coord.x, 1u) - 1u;
    var end = min(coord.x + 2u, across);
    if k % 2u == 1u {
        if g.wrap.x == 0u || (coord.x > 0u && coord.x < across - 1u) {
            return CellRange(0u, 0u);
        }
        first = select(0u, across - 1u, coord.x == 0u);
        end = first + 1u;
    }

    var row = 0u;
    var stride = across;
    var rest = k / 2u;
    for (var axis = 1u; axis < DIM; axis++) {
        let cells = g.cells[axis];
        // One too far, so that it can't go below 0.
        var c = coord[axis] + rest % 3u;
        rest /= 3u;
        if g.wrap[axis] == 1u {
            c = (c + cells - 1u) % cells;
        } else if c == 0u || c > cells {
            return CellRange(0u, 0u);
        } else {
            c -= 1u;
        }
        row += c * stride;
        stride *= cells;
    }
    return CellRange(row + first, row + end);
}

// The way from a to b, or to the nearest copy of b if the box wraps around.
fn grid_offset(g: GridParams, a: Vec, b: Vec) -> Vec {
    var offset = b - a;
    for (var axis = 0u; axis < DIM; axis++) {
        if g.wrap[axis] == 1u {
            offset[axis] -= round(offset[axis] * g.inverse[axis]) * g.size[axis];
        }
    }
    return offset;
}
