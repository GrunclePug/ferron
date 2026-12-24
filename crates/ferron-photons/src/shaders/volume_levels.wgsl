// Finds the cells of a level that its surface goes through, so that rays can skip the others. Each
// group of threads looks at a block of 8 by 8 by 8 cells.

struct Level {
    nodes: vec3<u32>,
    // The first word of its blocks. The distances come after them.
    first: u32,
}

@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var<storage, read_write> levels: array<u32>;

var<workgroup> marks: array<atomic<u32>, 16>;

@compute @workgroup_size(8, 8)
fn mark_cells(
    @builtin(workgroup_id) block: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    let blocks = (level.nodes + 6u) / 8u;
    let count = blocks.x * blocks.y * blocks.z;
    // Each thread has a row of cells along x, with four rows of nodes around it.
    let row = vec2(block.y, block.z) * 8u + local.xy;
    if row.x + 1u < level.nodes.y && row.y + 1u < level.nodes.z {
        let first = level.first + 17u * count + 8u * block.x;
        let y = level.nodes.x;
        let z = level.nodes.x * level.nodes.y;
        let start = first + row.x * y + row.y * z;
        // For each place along x, one bit if some of the four nodes there are inside, and one if some
        // are outside.
        var inside = 0u;
        var outside = 0u;
        let last = min(8u, level.nodes.x - 1u - 8u * block.x);
        for (var x = 0u; x <= last; x++) {
            let at = start + x;
            let around = bitcast<vec4<f32>>(vec4(
                levels[at], levels[at + y], levels[at + z], levels[at + y + z],
            ));
            inside |= select(0u, 1u, any(around < vec4(0.0))) << x;
            outside |= select(0u, 1u, any(around >= vec4(0.0))) << x;
        }
        let both = (inside | (inside >> 1u)) & (outside | (outside >> 1u)) & ((1u << last) - 1u);
        atomicOr(&marks[2u * local.y + local.x / 4u], both << (8u * (local.x % 4u)));
    }
    workgroupBarrier();
    let number = block.x + blocks.x * (block.y + blocks.y * block.z);
    if index < 16u {
        levels[level.first + count + 16u * number + index] = atomicLoad(&marks[index]);
    } else if index == 16u {
        var any_mark = 0u;
        for (var i = 0u; i < 16u; i++) {
            any_mark |= atomicLoad(&marks[i]);
        }
        levels[level.first + number] = any_mark;
    }
}
