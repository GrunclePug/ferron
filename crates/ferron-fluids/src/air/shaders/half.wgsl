
// Two numbers in each word, a sign, 4 bits of exponent and 11 of mantissa each: between -2 and 2
// with steps of 2^-11 of their size, down to 2^-25 (Lehmann and others 2022, FP16C).
@group(0) @binding(1) var<storage, read_write> populations: array<atomic<u32>>;

fn widen(half: u32) -> f32 {
    let bits = (half & 0x7fffu) << 12u;
    // The smallest numbers have no leading 1.
    let small = bitcast<f32>(bits | 0x38800000u) - 6.103515625e-5;
    let size = select(bitcast<f32>(bits + 0x38000000u), small, bits < 0x00800000u);
    return select(size, -size, (half & 0x8000u) != 0u);
}

// Slow air changes by less than half of a step at a time, so rounding to the closest number would
// stop it from changing at all. This rounds up as often as the rest is large, decided by the bits
// of the value itself, so it is right on average and the same every time.
fn narrow(value: f32) -> u32 {
    let size = min(abs(value), 1.9995);
    let dither = (bitcast<u32>(size) * 2654435769u) >> 20u;
    let small = u32(size * 33554432.0 + f32(dither) / 4096.0);
    let bits = (bitcast<u32>(size) + dither - 0x38000000u) >> 12u;
    return select(bits, small, size < 6.103515625e-5) | select(0u, 0x8000u, value < 0.0);
}

fn take(slot: u32, n: u32) -> f32 {
    let place = slot * air.cells.w + n;
    return widen(atomicLoad(&populations[place / 2u]) >> (16u * (place % 2u)));
}

// Another cell may write the other half of the word at the same time.
fn give(slot: u32, n: u32, value: f32) {
    let place = slot * air.cells.w + n;
    let shift = 16u * (place % 2u);
    let old = (atomicLoad(&populations[place / 2u]) >> shift) & 0xffffu;
    atomicXor(&populations[place / 2u], (old ^ narrow(value)) << shift);
}
