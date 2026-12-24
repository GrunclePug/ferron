
@group(0) @binding(1) var<storage, read_write> populations: array<f32>;

fn take(slot: u32, n: u32) -> f32 {
    return populations[slot * air.cells.w + n];
}

fn give(slot: u32, n: u32, value: f32) {
    populations[slot * air.cells.w + n] = value;
}
