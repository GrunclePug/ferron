// What guides learn from a picture.

var<workgroup> parts: array<f32, WAYS>;
// Whether this place has a guide, or had one until now.
var<workgroup> here: u32;
const NOBODY = 0u;
const SOMEBODY = 1u;
const LEFT = 2u;

@compute @workgroup_size(256)
fn teach(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = group.x;
    if own == 0u {
        let wish = atomicExchange(&keys[wish_key(g)], 0u);
        here = select(NOBODY, SOMEBODY, atomicLoad(&keys[guide_key(g)]) != 0u);
        if here == NOBODY && wish != 0u {
            // It learns from the next picture on.
            atomicStore(&keys[guide_key(g)], wish);
            guides[g].last = live.frame;
        } else if here == SOMEBODY && live.frame - guides[g].last > atomicLoad(&wanted[guides_used() + 1u]) {
            atomicStore(&keys[guide_key(g)], 0u);
            guides[g].trust = 0.0;
            guides[g].knows = 0u;
            guides[g].lamp_light = 0.0;
            here = LEFT;
        } else if here == SOMEBODY {
            atomicAdd(&wanted[guides_used()], 1u);
        }
    }
    let is_here = workgroupUniformLoad(&here);
    if is_here != SOMEBODY {
        if is_here == LEFT {
            // The next one at this place has to begin with nothing.
            atomicStore(&guides[g].found[own], 0u);
        }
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
    for (var round = 0u; round < 32u; round++) {
        let step = 1u << round;
        if step >= WAYS {
            break;
        }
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

// The same for the list of lamps. From those in it and the new ones, it keeps the brightest, in this order, so that
// every run is the same.
var<workgroup> names: array<u32, 2u * LAMPS>;
var<workgroup> means: array<f32, 2u * LAMPS>;
var<workgroup> sorted_names: array<u32, 2u * LAMPS>;
var<workgroup> sorted_means: array<f32, 2u * LAMPS>;
var<workgroup> lamp_sum: f32;

@compute @workgroup_size(32)
fn teach_lamps(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = group.x;
    if own == 0u {
        here = select(NOBODY, SOMEBODY, atomicLoad(&keys[guide_key(g)]) != 0u);
    }
    let name = guides[g].told[own / 4u][own % 4u];
    if workgroupUniformLoad(&here) == NOBODY {
        // Nothing may be left for the next one.
        if name != 0u || atomicLoad(&guides[g].wishes[own]) != 0u {
            guides[g].told[own / 4u][own % 4u] = 0u;
            guides[g].lamp_mean[own] = 0.0;
            atomicStore(&guides[g].hits[own], 0u);
            atomicStore(&guides[g].wishes[own], 0u);
        }
        return;
    }
    let found = f32(atomicExchange(&guides[g].hits[own], 0u)) * HIT * live.unit;
    let wish = atomicExchange(&guides[g].wishes[own], 0u);
    let knows = guides[g].knows;
    let speed = max(1.0 / (1.0 + f32(knows)), select(0.04, 0.3, live.cut != 0u));
    names[own] = name;
    means[own] = mix(guides[g].lamp_mean[own], found, speed);
    names[LAMPS + own] = wish & 0xffffffu;
    means[LAMPS + own] = speed * from_short_log(wish >> 24u) * live.unit;
    sorted_names[own] = 0u;
    sorted_names[LAMPS + own] = 0u;
    workgroupBarrier();
    for (var i = own; i < 2u * LAMPS; i += LAMPS) {
        if names[i] == 0u {
            continue;
        }
        var before = 0u;
        for (var j = 0u; j < 2u * LAMPS; j++) {
            let is_before = means[j] > means[i] || means[j] == means[i] && names[j] < names[i];
            before += select(0u, 1u, names[j] != 0u && is_before);
        }
        sorted_names[before] = names[i];
        sorted_means[before] = means[i];
    }
    workgroupBarrier();
    if own == 0u {
        var sum = 0.0;
        for (var i = 0u; i < 2u * LAMPS; i++) {
            if sorted_names[i] == 0u {
                break;
            }
            sum += sorted_means[i];
        }
        for (var i = 0u; i < LAMPS; i++) {
            names[i] = 0u;
            means[i] = 0.0;
        }
        // Lamps whose light doesn't come any more make place for others.
        for (var i = 0u; i < 2u * LAMPS; i++) {
            if sorted_names[i] == 0u || !(sorted_means[i] > 1e-4 * sum) {
                break;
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
    guides[g].told[own / 4u][own % 4u] = names[own];
    guides[g].lamp_mean[own] = means[own];
    if sum > 0.0 && own % 4u == 0u {
        let four = own / 4u;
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
        guides[g].knows = min(knows + 1u, 1000u);
        guides[g].lamp_light = sum;
    }
}

// The same for spots.
var<workgroup> spot_names: array<u32, 2u * SPOTS>;
var<workgroup> spot_means: array<f32, 2u * SPOTS>;
var<workgroup> sorted_spots: array<u32, 2u * SPOTS>;
var<workgroup> sorted_lights: array<f32, 2u * SPOTS>;
var<workgroup> spot_sum: f32;

@compute @workgroup_size(16)
fn teach_spots(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = group.x;
    if own == 0u {
        here = select(NOBODY, SOMEBODY, atomicLoad(&keys[guide_key(g)]) != 0u);
    }
    let name = spots[g].told[own / 4u][own % 4u];
    if workgroupUniformLoad(&here) == NOBODY {
        // Nothing may be left for the next one.
        if name != 0u || atomicLoad(&spots[g].wishes[own]) != 0u || spots[g].knows != 0u {
            spots[g].told[own / 4u][own % 4u] = 0u;
            spots[g].mean[own] = 0.0;
            atomicStore(&spots[g].hits[own], 0u);
            atomicStore(&spots[g].wishes[own], 0u);
        }
        storageBarrier();
        workgroupBarrier();
        if own == 0u {
            spots[g].knows = 0u;
            spots[g].share = 0.0;
            spots[g].all_mean = 0.0;
            atomicStore(&spots[g].all, 0u);
        }
        return;
    }
    let found = f32(atomicExchange(&spots[g].hits[own], 0u));
    let wish = atomicExchange(&spots[g].wishes[own], 0u);
    let knows = spots[g].knows;
    let speed = max(1.0 / (1.0 + f32(knows)), select(0.04, 0.3, live.cut != 0u));
    spot_names[own] = name;
    spot_means[own] = mix(spots[g].mean[own], found, speed);
    spot_names[SPOTS + own] = wish & 0xffffffu;
    spot_means[SPOTS + own] = speed * from_short_log(wish >> 24u);
    sorted_spots[own] = 0u;
    sorted_spots[SPOTS + own] = 0u;
    workgroupBarrier();
    for (var i = own; i < 2u * SPOTS; i += SPOTS) {
        if spot_names[i] == 0u {
            continue;
        }
        var before = 0u;
        for (var j = 0u; j < 2u * SPOTS; j++) {
            let is_before = spot_means[j] > spot_means[i] || spot_means[j] == spot_means[i] && spot_names[j] < spot_names[i];
            before += select(0u, 1u, spot_names[j] != 0u && is_before);
        }
        sorted_spots[before] = spot_names[i];
        sorted_lights[before] = spot_means[i];
    }
    workgroupBarrier();
    if own == 0u {
        var sum = 0.0;
        for (var i = 0u; i < SPOTS; i++) {
            if sorted_spots[i] == 0u {
                sorted_lights[i] = 0.0;
            }
            sum += sorted_lights[i];
            spot_means[i] = sum;
        }
        let all = mix(spots[g].all_mean, f32(atomicExchange(&spots[g].all, 0u)), speed);
        spots[g].all_mean = all;
        spots[g].share = select(0.0, min(sum / all, 0.9), all > 0.0);
        spots[g].knows = min(knows + 1u, 1000u);
        spot_sum = sum;
    }
    let sum = workgroupUniformLoad(&spot_sum);
    spots[g].told[own / 4u][own % 4u] = sorted_spots[own];
    spots[g].mean[own] = sorted_lights[own];
    if sum > 0.0 && own % 4u == 0u {
        let four = own / 4u;
        spots[g].chance[four] = vec4(sorted_lights[own], sorted_lights[own + 1u], sorted_lights[own + 2u], sorted_lights[own + 3u]) / sum;
        spots[g].up_to[four] = vec4(spot_means[own], spot_means[own + 1u], spot_means[own + 2u], spot_means[own + 3u]) / sum;
    }
}
