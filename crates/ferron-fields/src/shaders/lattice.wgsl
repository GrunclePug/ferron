// A grid on which waves live half on the middles of cells and half on their faces, with a time in
// between, as in Yee's scheme. What is on a face is 0 where that face is a wall.
//
// Before this comes `size.wgsl`-like text with REACH, the number of values on each side of a
// slope, AXES, and PARTS, the number of values for each cell.

struct Lattice {
    size: vec3<u32>,
    // Bits 2a and 2a + 1: axis a has an open edge below and above. Bit 8 + a: it wraps around.
    edges: u32,
    weights: vec4<f32>,
    // Where the memory of the open edges across each axis starts.
    memory: vec3<u32>,
    // How many cells deep an open edge is.
    depth: u32,
    // For the walls around the grid, below and above on each axis. What they mean is up to the
    // simulation.
    below: vec4<f32>,
    above: vec4<f32>,
    // One bit for each material that is a wall.
    solid: array<vec4<u32>, 2>,
}

@group(0) @binding(0) var<uniform> lattice: Lattice;
// All values of the first kind, then all of the second, and so on.
@group(0) @binding(1) var<storage, read_write> waves: array<f32>;
@group(0) @binding(2) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> memory: array<f32>;
// Three factors for the middle and three for the lower face of each cell in an open edge.
@group(0) @binding(5) var<storage, read> layers: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> materials: array<vec4<f32>>;

// Bit a of a mark: the wave's part a is 0 on this face, because it is on a wall.
const CLEAR: u32 = 3u; // Bit 3 + a: there is no wall along axis a in reach.
const MIXED: u32 = 6u; // Bit 6 + a: more than one material touches that face.
const BESIDE: u32 = 9u; // One of its faces is a wall.
const BLENDED: u32 = 10u; // It holds two materials.
const SOLID: u32 = 11u; // It is a wall.
const MATERIAL: u32 = 16u;

fn wraps(axis: u32) -> bool {
    return (lattice.edges >> (8u + axis) & 1u) != 0u;
}

fn count() -> u32 {
    return lattice.size.x * lattice.size.y * lattice.size.z;
}

fn stride(axis: u32) -> u32 {
    return select(select(lattice.size.x * lattice.size.y, lattice.size.x, axis == 1u), 1u, axis == 0u);
}

fn index(at: vec3<u32>) -> u32 {
    return at.x + lattice.size.x * (at.y + lattice.size.y * at.z);
}

fn is_solid(material: u32) -> bool {
    return (lattice.solid[material >> 7u][material >> 5u & 3u] >> (material & 31u) & 1u) != 0u;
}

// The material that fills most of a cell.
fn mostly(cell: u32) -> u32 {
    return select(cell, cell >> 8u, (cell >> 16u & 0xffu) * 2u > 255u) & 0xffu;
}
