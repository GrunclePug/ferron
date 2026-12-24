// How much of the light of the gas comes from where, so that paths can aim at the brightest parts.
//
// Along a row, `x` of each block is the sum of the light up to its end, and `y` is its own light.
// For a row in its slice and for a slice in the whole, `x` is such a sum as well, and `y` is the sum
// of the squares. The first number of all is the whole light, and the second one a length.
//
// Each pass has its own sums, because the cells move and the wavelengths change. At the edge of a
// flame, the light of two cells side by side can differ by a factor of thousands.

@group(0) @binding(3) var<storage, read_write> sums: array<vec2<f32>>;

// Light of one block at the four wavelengths together.
fn light_of(gas: u32, blocks: Blocks, block: vec3<u32>) -> f32 {
    let thing = scene.things[gas];
    var cells = enter_cells(gas, thing.place, vec3(0.0, 1.0, 0.0));
    var sum = 0.0;
    var filled = 0.0;
    for (var i = 0u; i < blocks.side * blocks.side * blocks.side; i++) {
        let within = vec3(i % blocks.side, i / blocks.side % blocks.side, i / (blocks.side * blocks.side));
        cells.cell = vec3<i32>(block * blocks.side + within);
        if all(cells.cell < cells.count) {
            let there = gas_in(cells);
            sum += there.x * dot(black_body(gas, there.y), Light(1.0));
            filled += 1.0;
        }
    }
    let size = corners_of(gas, blocks, block).size;
    return sum / filled * size.x * size.y * size.z;
}

@compute @workgroup_size(64)
fn sum_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let gas = settings.aim_gas - 1u;
    let blocks = blocks_of(gas);
    if id.x >= blocks.count.y * blocks.count.z {
        return;
    }
    let y = id.x % blocks.count.y;
    let z = id.x / blocks.count.y;
    var sum = 0.0;
    var squares = 0.0;
    for (var x = 0u; x < blocks.count.x; x++) {
        let light = light_of(gas, blocks, vec3(x, y, z));
        sum += light;
        squares += light * light;
        sums[block_of(blocks, vec3(x, y, z))] = vec2(sum, light);
    }
    sums[row_of(blocks, y, z)] = vec2(sum, squares);
}

@compute @workgroup_size(64)
fn sum_slices(@builtin(global_invocation_id) id: vec3<u32>) {
    let blocks = blocks_of(settings.aim_gas - 1u);
    if id.x >= blocks.count.z {
        return;
    }
    var sum = vec2(0.0);
    for (var y = 0u; y < blocks.count.y; y++) {
        let row = row_of(blocks, y, id.x);
        sum += sums[row];
        sums[row] = sum;
    }
    sums[1u + id.x] = sum;
}

@compute @workgroup_size(1)
fn sum_all() {
    let gas = settings.aim_gas - 1u;
    let blocks = blocks_of(gas);
    var sum = vec2(0.0);
    for (var z = 0u; z < blocks.count.z; z++) {
        sum += sums[1u + z];
        sums[1u + z] = sum;
    }
    // Gas that glows less than a thousand millionth of a cell of smoke at 1800 K isn't worth it.
    let least = 1e-9 * dot(black_body(gas, 1800.0 / SURROUNDINGS - 1.0), Light(1.0));
    let glows = sum.x > least && sum.y > 0.0;
    let side = f32(blocks.side);
    let volume = sum.x / sum.y * sum.x * side * side * side * cell_volume(gas);
    sums[0] = select(vec2(0.0), vec2(sum.x, pow(volume, 1.0 / 3.0)), glows);
}
