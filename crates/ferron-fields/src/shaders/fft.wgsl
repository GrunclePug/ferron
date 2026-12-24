// Fourier's transform of all rows or columns of a grid of complex numbers, in place (Cooley and
// Tukey 1965). A whole line fits into the memory of a work group. Before this come LONG, how
// many numbers a line has, and BITS, its logarithm; BESIDE, how far a number is from the next one
// in its line, and NEXT, how far the lines are from each other; and SIGN, -1 or 1 for the way
// back.

@group(0) @binding(0) var<storage, read_write> field: array<vec2<f32>>;
// exp(-2 pi i n / LONG) for the first half of a turn.
@group(0) @binding(1) var<storage, read> turns: array<vec2<f32>>;

var<workgroup> line: array<vec2<f32>, LONG>;

@compute @workgroup_size(64)
fn transform(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) k: u32,
) {
    let first = group.x * NEXT;
    for (var i = k; i < LONG; i += 64u) {
        line[reverseBits(i) >> (32u - BITS)] = field[first + i * BESIDE];
    }
    workgroupBarrier();
    for (var stage = 0u; stage < BITS; stage++) {
        let half = 1u << stage;
        for (var pair = k; pair < LONG / 2u; pair += 64u) {
            let low = pair & (half - 1u);
            let even = (pair - low) * 2u + low;
            let turn = turns[low << (BITS - 1u - stage)] * vec2(1.0, -SIGN);
            let a = line[even];
            let b = line[even + half];
            let turned = vec2(b.x * turn.x - b.y * turn.y, b.x * turn.y + b.y * turn.x);
            line[even] = a + turned;
            line[even + half] = a - turned;
        }
        workgroupBarrier();
    }
    for (var i = k; i < LONG; i += 64u) {
        field[first + i * BESIDE] = line[i];
    }
}
