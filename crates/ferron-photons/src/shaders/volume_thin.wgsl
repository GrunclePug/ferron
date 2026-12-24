// Where light is focused, thousands of marks can fall into one cell of the grid. Sorting them
// takes time that grows with the square of their number, and a few hundred show the same
// brightness. So a crowded cell keeps some by chance, and each of those counts for more.

@group(0) @binding(3) var<storage, read_write> marks: array<Mark>;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> crowds: array<atomic<u32>>;

// Marks that a cell keeps on average, at most.
const CROWD: u32 = 128u;

@compute @workgroup_size(256)
fn count_crowds(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = settings.first + id.x;
    if slot < settings.paths * settings.slots && keys[slot] < settings.cells {
        atomicAdd(&crowds[keys[slot]], 1u);
    }
}

@compute @workgroup_size(256)
fn thin_crowds(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = settings.first + id.x;
    if slot >= settings.paths * settings.slots || keys[slot] >= settings.cells {
        return;
    }
    let crowd = atomicLoad(&crowds[keys[slot]]);
    if crowd <= CROWD {
        return;
    }
    // Keep one of 2^times.
    let times = 32u - countLeadingZeros((crowd - 1u) / CROWD);
    let chance = random_at(vec2(settings.seed, slot ^ 0x40000000u), vec2(settings.pass_number, 0u));
    if (chance.x >> (32u - times)) == 0u {
        marks[slot].about |= times << 24u;
    } else {
        // It can still be joined by a line.
        keys[slot] = settings.cells + slot / 64u;
    }
}
