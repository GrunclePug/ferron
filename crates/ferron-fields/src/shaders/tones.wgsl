// How strong a few frequencies are in every cell, and their phases. Comes after `maxwell.wgsl`.

struct Tones {
    // The step it began after.
    start: u32,
    // How many steps count.
    steps: f32,
    // The turns of each frequency in a step, in parts of 2^32. Whole turns fall off by themselves
    // when these are multiplied, so that the phase stays exact for as long as anybody watches.
    turns: array<u32>,
}

@group(0) @binding(14) var<storage, read_write> clock: array<u32>;
// The real parts of all cells and then the imaginary ones, for each part of the field, for each
// frequency.
@group(0) @binding(19) var<storage, read_write> heard_tones: array<f32>;
@group(0) @binding(20) var<storage, read> tones: Tones;

@compute @workgroup_size(64)
fn tune_in(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    let share = 1.0 / clamp(f32(clock[1] - tones.start), 1.0, tones.steps);
    for (var k = 0u; k < arrayLength(&tones.turns); k++) {
        let angle = f32(clock[1] * tones.turns[k]) * 1.4629180792671596e-9;
        let turn = 2.0 * vec2(cos(angle), sin(angle));
        for (var c = 0u; c < E_PARTS; c++) {
            let value = waves[(E_FIRST + c) * count() + i];
            let at = 2u * (k * E_PARTS + c) * count() + i;
            heard_tones[at] = mix(heard_tones[at], value * turn.x, share);
            heard_tones[at + count()] = mix(heard_tones[at + count()], value * turn.y, share);
        }
    }
}
