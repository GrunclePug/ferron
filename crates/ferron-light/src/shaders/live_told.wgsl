// The list of lamps of a guide, from names and how bright each is. It keeps the brightest, in this order, so that every run
// is the same. `NAMED` is how many names there can be.

var<workgroup> names: array<u32, NAMED>;            // numbers of things, plus 1, or 0
var<workgroup> means: array<f32, NAMED>;
var<workgroup> sorted_names: array<u32, NAMED>;
var<workgroup> sorted_means: array<f32, NAMED>;
var<workgroup> lamp_sum: f32;

// For a group of `LAMPS`, all of which are done with the first `count` names. Returns how bright those in the list are
// together.
fn tell_lamps(g: u32, own: u32, count: u32) -> f32 {
    let rounds = (count + LAMPS - 1u) / LAMPS;
    for (var i = 0u; i < rounds; i++) {
        sorted_names[own + i * LAMPS] = 0u;
    }
    workgroupBarrier();
    for (var round = 0u; round < rounds; round++) {
        let i = own + round * LAMPS;
        if i >= count || names[i] == 0u {
            continue;
        }
        var before = 0u;
        for (var j = 0u; j < count; j++) {
            let is_before = means[j] > means[i] || means[j] == means[i] && names[j] < names[i];
            before += select(0u, 1u, names[j] != 0u && is_before);
        }
        sorted_names[before] = names[i];
        sorted_means[before] = means[i];
    }
    workgroupBarrier();
    if own == 0u {
        var sum = 0.0;
        for (var i = 0u; i < count; i++) {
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
        for (var i = 0u; i < count; i++) {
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
    return sum;
}
