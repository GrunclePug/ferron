// What guides learn from a picture.

var<workgroup> parts: array<f32, WAYS>;
var<workgroup> lamp_parts: array<f32, LAMPS>;
var<workgroup> here: bool;

@compute @workgroup_size(256)
fn teach(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = group.x;
    if own == 0u {
        here = atomicLoad(&guides[g].key) != 0u;
        if here && live.frame - atomicLoad(&guides[g].last) > 60u {
            atomicStore(&guides[g].key, 0u);
            guides[g].trust = 0.0;
            guides[g].knows = 0u;
        }
    }
    if !workgroupUniformLoad(&here) {
        return;
    }
    let found = f32(atomicExchange(&guides[g].found[own], 0u)) / 4096.0;
    // Trust of 0 means that this is the first picture.
    let trust = guides[g].trust;
    let speed = max(1.0 / (1.0 + trust), select(0.04, 0.3, live.cut != 0u));
    let mean = mix(select(guides[g].mean[own], 0.0, trust == 0.0), found, speed);
    guides[g].mean[own] = mean;
    parts[own] = sqrt(mean);
    // Sums of all before, in steps that get twice as long (Hillis and Steele 1986).
    for (var step = 1u; step < WAYS; step *= 2u) {
        workgroupBarrier();
        let more = select(0.0, parts[own - step], own >= step);
        workgroupBarrier();
        parts[own] += more;
    }
    workgroupBarrier();
    let sum = parts[WAYS - 1u];
    if sum > 0.0 {
        guides[g].up_to[own] = select(parts[own] / sum, 1.0, own == WAYS - 1u);
    }
    storageBarrier();
    workgroupBarrier();
    if own == 0u {
        guides[g].trust = select(0.0, min(trust + 1.0, 1000.0), sum > 0.0);
    }
}

// The same for the list of lamps.
@compute @workgroup_size(32)
fn teach_lamps(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = group.x;
    if own == 0u {
        here = atomicLoad(&guides[g].key) != 0u;
    }
    if !workgroupUniformLoad(&here) {
        // Nothing may be left for the next one.
        if atomicLoad(&guides[g].lamps[own]) != 0u {
            atomicStore(&guides[g].lamps[own], 0u);
            atomicStore(&guides[g].hits[own], 0u);
            guides[g].lamp_mean[own] = 0.0;
        }
        return;
    }
    let found = f32(atomicExchange(&guides[g].hits[own], 0u)) * live.unit;
    let knows = guides[g].knows;
    let speed = max(1.0 / (1.0 + f32(knows)), select(0.04, 0.3, live.cut != 0u));
    let mean = mix(guides[g].lamp_mean[own], found, speed);
    lamp_parts[own] = mean;
    for (var step = 1u; step < LAMPS; step *= 2u) {
        workgroupBarrier();
        let more = select(0.0, lamp_parts[own - step], own >= step);
        workgroupBarrier();
        lamp_parts[own] += more;
    }
    workgroupBarrier();
    let sum = lamp_parts[LAMPS - 1u];
    if sum > 0.0 {
        guides[g].lamp_up_to[own] = select(lamp_parts[own] / sum, 1.0, own == LAMPS - 1u);
    }
    // Lamps whose light doesn't come any more make place for others.
    let stays = mean > 1e-4 * sum;
    guides[g].lamp_mean[own] = select(0.0, mean, stays);
    if !stays {
        atomicStore(&guides[g].lamps[own], 0u);
    }
    storageBarrier();
    workgroupBarrier();
    if own == 0u {
        guides[g].knows = select(0u, min(knows + 1u, 1000u), sum > 0.0);
    }
}
