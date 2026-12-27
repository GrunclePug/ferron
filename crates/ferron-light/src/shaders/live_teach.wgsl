// What guides learn from a picture.

var<workgroup> parts: array<f32, WAYS>;
var<workgroup> here: bool;

@compute @workgroup_size(256)
fn teach(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = group.x;
    if own == 0u {
        here = atomicLoad(&keys[guide_key(g)]) != 0u;
        if here && live.frame - guides[g].last > 60u {
            // The next one at this place has to begin with nothing.
            atomicStore(&keys[guide_key(g)], 0u);
            guides[g].trust = 0.0;
            guides[g].knows = 0u;
            here = false;
        }
    }
    if !workgroupUniformLoad(&here) {
        atomicStore(&guides[g].found[own], 0u);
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
    if sum > 0.0 && own % 4u == 0u {
        var four = vec4(parts[own], parts[own + 1u], parts[own + 2u], parts[own + 3u]) / sum;
        if own + 4u == WAYS {
            four.w = 1.0;
        }
        guides[g].up_to[own / 4u] = four;
        if own % 64u == 0u {
            four = vec4(parts[own + 15u], parts[own + 31u], parts[own + 47u], parts[own + 63u]) / sum;
            if own + 64u == WAYS {
                four.w = 1.0;
            }
            guides[g].rows_up_to[own / 64u] = four;
        }
    }
    storageBarrier();
    workgroupBarrier();
    if own == 0u {
        guides[g].trust = select(0.0, min(trust + 1.0, 1000.0), sum > 0.0);
    }
}

// The same for the list of lamps. New ones came to it in any order. They get places by their numbers, so
// that every run is the same.
var<workgroup> names: array<u32, LAMPS>;
var<workgroup> means: array<f32, LAMPS>;
var<workgroup> sorted_names: array<u32, LAMPS>;
var<workgroup> sorted_means: array<f32, LAMPS>;
var<workgroup> lamp_sum: f32;

@compute @workgroup_size(32)
fn teach_lamps(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = group.x;
    if own == 0u {
        here = atomicLoad(&keys[guide_key(g)]) != 0u;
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
    let name = atomicLoad(&guides[g].lamps[own]);
    names[own] = name;
    means[own] = mix(guides[g].lamp_mean[own], found, speed);
    sorted_names[own] = 0u;
    workgroupBarrier();
    if name != 0u {
        var smaller = 0u;
        for (var i = 0u; i < LAMPS; i++) {
            smaller += select(0u, 1u, names[i] != 0u && names[i] < name);
        }
        sorted_names[smaller] = name;
        sorted_means[smaller] = means[own];
    }
    workgroupBarrier();
    if own == 0u {
        var sum = 0.0;
        for (var i = 0u; i < LAMPS; i++) {
            names[i] = 0u;
            means[i] = 0.0;
            sum += select(0.0, sorted_means[i], sorted_names[i] != 0u);
        }
        for (var i = 0u; i < LAMPS && sorted_names[i] != 0u; i++) {
            // Lamps whose light doesn't come any more make place for others.
            if sorted_means[i] <= 1e-4 * sum {
                continue;
            }
            for (var j = 0u; j < LAMP_TRIES; j++) {
                let slot = lamp_slot(sorted_names[i] - 1u, j);
                if names[slot] == 0u {
                    names[slot] = sorted_names[i];
                    means[slot] = sorted_means[i];
                    break;
                }
            }
        }
        // Sums of all before.
        sum = 0.0;
        for (var i = 0u; i < LAMPS; i++) {
            sum += means[i];
            sorted_means[i] = sum;
        }
        lamp_sum = sum;
    }
    let sum = workgroupUniformLoad(&lamp_sum);
    atomicStore(&guides[g].lamps[own], names[own]);
    guides[g].lamp_mean[own] = means[own];
    if sum > 0.0 && own % 4u == 0u {
        let four = own / 4u;
        guides[g].told[four] = vec4(names[own], names[own + 1u], names[own + 2u], names[own + 3u]);
        guides[g].told_chance[four] = vec4(means[own], means[own + 1u], means[own + 2u], means[own + 3u]) / sum;
        var up_to = vec4(sorted_means[own], sorted_means[own + 1u], sorted_means[own + 2u], sorted_means[own + 3u]) / sum;
        if own + 4u == LAMPS {
            up_to.w = 1.0;
        }
        guides[g].told_up_to[four] = up_to;
        if own % 16u == 0u {
            up_to = vec4(sorted_means[own + 3u], sorted_means[own + 7u], sorted_means[own + 11u], sorted_means[own + 15u]) / sum;
            if own + 16u == LAMPS {
                up_to.w = 1.0;
            }
            guides[g].told_rows_up_to[own / 16u] = up_to;
        }
    }
    if own == 0u {
        guides[g].knows = select(0u, min(knows + 1u, 1000u), sum > 0.0);
    }
}
