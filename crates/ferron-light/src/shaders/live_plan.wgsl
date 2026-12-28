// Decide how many photons each bin gets in the next picture. The best number goes with the root of the
// mean square of what its photons are worth.

const SHINER_BINS = 64u;
const SUN_BINS = 16384u;
const FIRE_BINS = 64u;
const GROUP = 256u;

var<workgroup> parts: array<f32, 256>;

// Take in the scores. `known` has a number for each bin, then the sum of all roots, then those of the
// groups.
@compute @workgroup_size(256)
fn learn(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) own: u32,
    @builtin(workgroup_id) group: vec3<u32>) {
    parts[own] = 0.0;
    if id.x < live.bins {
        let score = f32(atomicExchange(&scores[id.x], 0u)) / 64.0;
        let chance = f32(plan[id.x + 1u] - plan[id.x]) / max(f32(plan[live.bins]), 1.0);
        let speed = select(0.1, 0.4, live.cut != 0u);
        let mean = mix(known[id.x], score * chance, speed);
        known[id.x] = mean;
        parts[own] = sqrt(mean);
    }
    for (var round = 1u; round < 32u; round++) {
        let step = GROUP >> round;
        if step == 0u {
            break;
        }
        workgroupBarrier();
        if own < step {
            parts[own] += parts[own + step];
        }
    }
    workgroupBarrier();
    if own == 0u {
        known[live.bins + 1u + group.x] = parts[0];
    }
}

@compute @workgroup_size(1)
fn add_up() {
    var sum = 0.0;
    for (var i = 0u; i < (live.bins + GROUP - 1u) / GROUP; i++) {
        sum += known[live.bins + 1u + i];
    }
    known[live.bins] = sum;
}

// How many photons a bin gets if nothing is known.
fn guess(bin: u32) -> f32 {
    if bin < live.shiners * SHINER_BINS {
        let row = shiners[bin / SHINER_BINS];
        let to = row.middle - live.eye;
        return live.lamps_share * bright(row.light) / (1.0 + dot(to, to) / 20.0) / (live.lamps_sum + fire_guess())
            / f32(SHINER_BINS);
    }
    if bin < live.shiners * SHINER_BINS + SUN_BINS {
        return live.sun_part / f32(SUN_BINS);
    }
    return live.lamps_share * fire_guess() / (live.lamps_sum + fire_guess()) / f32(FIRE_BINS);
}

// The same for the fire, as if it had 1,500 K.
fn fire_guess() -> f32 {
    if live.fire == 0u || !has_fire() {
        return 0.0;
    }
    let to = out_of_smoke(vec3(0.5)) - live.eye;
    return bright(4.0 * PI * fire[0] * world.smoke_volume * shine_of_smoke(vec4(1.0, 1.0, 1.5, 0.0)))
        / (1.0 + dot(to, to) / 20.0);
}

@compute @workgroup_size(256)
fn decide(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x > live.bins {
        return;
    }
    if id.x == live.bins {
        plan[id.x] = 0u;
        return;
    }
    let sum = known[live.bins];
    let learned = select(0.0, live.learned, sum > 0.0);
    let share = (1.0 - learned) * guess(id.x) + learned * sqrt(known[id.x]) / max(sum, 1e-30);
    plan[id.x] = u32(share * 1.0e9) + select(0u, 1u, guess(id.x) > 0.0);
}
