// What makes waves, and what listens to them. After it comes STAGE: whether this happens before
// (0) or after (1) the second half of a step.

struct Spot {
    // Which of the values it adds to.
    index: u32,
    // Its emitters.
    first: u32,
    end: u32,
}

struct Emitter {
    weight: f32,
    delay: f32,
    signal: u32,
}

struct Signal {
    // In turns for each unit of time.
    frequency: f32,
    // How long it takes to rise, or how long a burst is.
    width: f32,
    // 1 for a burst, 0 for a tone.
    burst: u32,
}

@group(0) @binding(1) var<storage, read_write> waves: array<f32>;
@group(0) @binding(10) var<storage, read> spots: array<Spot>;
@group(0) @binding(11) var<storage, read> emitters: array<Emitter>;
@group(0) @binding(12) var<storage, read> signals: array<Signal>;
// For each step, both stages, and each signal: its turns so far without the whole ones, and the
// time since it began.
@group(0) @binding(13) var<storage, read> beats: array<vec2<f32>>;
// Steps since the beats were written, and steps ever.
@group(0) @binding(14) var<storage, read_write> clock: array<u32>;
@group(0) @binding(15) var<storage, read> ears: array<u32>;
@group(0) @binding(16) var<storage, read_write> heard: array<f32>;

const TAU = 6.283185307179586;

fn strength(number: u32, delay: f32) -> f32 {
    let signal = signals[number];
    let beat = beats[(clock[0] * 2u + STAGE) * arrayLength(&signals) + number];
    let since = beat.y - delay;
    var envelope = smoothstep(0.0, signal.width, since);
    if signal.burst == 1u {
        let far = since / signal.width;
        envelope = exp(-far * far);
    }
    return envelope * sin(TAU * (beat.x - fract(signal.frequency * delay)));
}

@compute @workgroup_size(64)
fn emit(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&spots) {
        return;
    }
    let spot = spots[id.x];
    var sum = 0.0;
    for (var i = spot.first; i < spot.end; i++) {
        sum += emitters[i].weight * strength(emitters[i].signal, emitters[i].delay);
    }
    waves[spot.index] += sum;
}

@compute @workgroup_size(1)
fn listen() {
    let many = arrayLength(&ears);
    let samples = arrayLength(&heard) / many;
    let first = clock[1] % samples * many;
    for (var i = 0u; i < many; i++) {
        heard[first + i] = waves[ears[i]];
    }
    clock[0]++;
    clock[1]++;
}
