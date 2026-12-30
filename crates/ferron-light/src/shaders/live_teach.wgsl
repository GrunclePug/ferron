// What guides learn from a picture.

var<workgroup> parts: array<f32, WAYS>;
// Whether this place has a guide, or had one until now.
var<workgroup> here: u32;
const NOBODY = 0u;
const SOMEBODY = 1u;
const LEFT = 2u;

// Where in `wanted` the list of guides at work begins, with its length. Most places for them are free.
fn guide_list() -> u32 {
    return guides_used() + 3u;
}

// Guides that have learned from so many pictures only learn every so often, each at its turn.
const LEARNED = 32.0;
const TURN_EVERY = 4u;

@compute @workgroup_size(256)
fn find_guides(@builtin(global_invocation_id) id: vec3<u32>) {
    let g = id.x;
    if atomicLoad(&keys[guide_key(g)]) == 0u {
        if atomicLoad(&keys[wish_key(g)]) == 0u {
            return;
        }
    } else if guides[g].trust >= LEARNED && live.cut == 0u && (g + live.frame) % TURN_EVERY != 0u {
        atomicAdd(&wanted[guides_used()], 1u);
        return;
    }
    atomicStore(&wanted[guide_list() + 1u + atomicAdd(&wanted[guide_list()], 1u)], g);
}

// Pictures since it learned the last time, all of which it learns from now.
fn new_pictures(g: u32) -> f32 {
    return f32(clamp(live.frame - guides[g].taught, 1u, 1000u));
}

// How much of what it knows comes from those, if it knows `knows` older ones.
fn new_part(knows: f32, pictures: f32) -> f32 {
    let one = max(1.0 / (1.0 + knows), select(0.04, 0.3, live.cut != 0u));
    return 1.0 - pow(1.0 - one, pictures);
}

@group(2) @binding(12) var<storage, read_write> groups: array<u32>;

// A group for each of them.
@compute @workgroup_size(1)
fn count_guides() {
    groups[3] = atomicExchange(&wanted[guide_list()], 0u);
    groups[4] = 1u;
    groups[5] = 1u;
}

fn guide_at_work(group: vec3<u32>) -> u32 {
    return atomicLoad(&wanted[guide_list() + 1u + group.x]);
}

@compute @workgroup_size(256)
fn teach(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = guide_at_work(group);
    if own == 0u {
        let wish = atomicExchange(&keys[wish_key(g)], 0u);
        here = select(NOBODY, SOMEBODY, atomicLoad(&keys[guide_key(g)]) != 0u);
        if here == NOBODY && wish != 0u {
            // It learns from the next picture on.
            atomicStore(&keys[guide_key(g)], wish);
            guides[g].last = live.frame;
            guides[g].code = 0u;
            guides[g].taught = live.frame;
        } else if here == SOMEBODY && live.frame - guides[g].last > atomicLoad(&wanted[guides_used() + 1u]) {
            atomicStore(&keys[guide_key(g)], 0u);
            guides[g].trust = 0.0;
            guides[g].knows = 0u;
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
    let pictures = new_pictures(g);
    let found = f32(atomicExchange(&guides[g].found[own], 0u)) / (4096.0 * pictures);
    // Trust of 0 means that this is the first picture.
    let trust = guides[g].trust;
    let speed = new_part(trust, pictures);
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
        guides[g].trust = select(0.0, min(trust + pictures, 1000.0), sum > 0.0);
    }
}

// Lumens that a lamp would send to the place of a guide if nothing was between.
fn likely_light(g: u32, shiner: u32) -> f32 {
    let row = shiners[shiner];
    let code = guides[g].code;
    let size = size_of(code);
    var at = (vec3<f32>(guides[g].at) + 0.5) * size;
    var flat = vec3(0.0);
    if is_in_air(code) {
        at -= SHIFTED;
    } else {
        let thing = things[guides[g].thing];
        let c = columns(thing);
        let own = (at - GRID * size) / vec3(length(c[0]), length(c[1]), length(c[2]));
        at = c * own + vec3(thing.x.w, thing.y.w, thing.z.w);
        let side = code >> 8u & 7u;
        flat = normalize(c[side % 3u]) * select(1.0, -1.0, side >= 3u);
    }
    let to = row.middle - at;
    let far = max(length(to), 1e-6);
    var light = bright(row.light) * size * size / (4.0 * PI * max(far * far, square(max(row.radius, 0.5 * size))));
    // It may be bent, or stand for a surface that is.
    light *= saturate(1.5 + dot(flat, to / far) + max(row.radius, size) / far);
    let matter = &matters[things[row.thing].matter];
    if row.one_way != 0u && (*matter).thin == 0u {
        let cosine = saturate(max(row.radius, size) / far - dot(lamps[row.first].normal, to / far));
        light *= 2.0 * ((*matter).beam + 2.0) * pow(cosine, (*matter).beam + 1.0);
    }
    return light;
}

// Before any photon has come there, the brightest of those is the best guess. It counts like so many pictures.
const GUESSED = 8u;
const NAMED = 2u * LAMPS;

// The same for the list of lamps. It keeps the brightest of those in it and the new ones.
@compute @workgroup_size(32)
fn teach_lamps(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let g = guide_at_work(group);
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
    let pictures = new_pictures(g);
    let found = f32(atomicExchange(&guides[g].hits[own], 0u)) * HIT * live.unit / pictures;
    let wish = atomicExchange(&guides[g].wishes[own], 0u);
    var knows = guides[g].knows;
    let speed = new_part(f32(knows), pictures);
    names[own] = name;
    means[own] = mix(guides[g].lamp_mean[own], found, speed);
    names[LAMPS + own] = wish & 0xffffffu;
    means[LAMPS + own] = speed / pictures * from_short_log(wish >> 24u) * live.unit;
    if knows == 0u && guides[g].code != 0u {
        let count = world.shiners;
        for (var i = 0u; i < count; i++) {
            // Those that photons wish for have the same places.
            let thing = shiners[i].thing;
            if thing % LAMPS != own || thing >= 0xffffffu {
                continue;
            }
            let light = likely_light(g, i);
            if light > means[own] {
                names[own] = thing + 1u;
                means[own] = light;
            }
        }
        if names[own] != 0u && names[own] == names[LAMPS + own] {
            means[own] += means[LAMPS + own] / f32(GUESSED);
            names[LAMPS + own] = 0u;
        }
        knows = GUESSED;
    }
    workgroupBarrier();
    let sum = tell_lamps(g, own, 2u * LAMPS);
    if own == 0u {
        guides[g].knows = select(0u, min(knows + u32(pictures), 1000u), sum > 0.0);
        guides[g].lit = sum / (square(size_of(guides[g].code)) * PI * live.white);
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
    let g = guide_at_work(group);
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
    let pictures = new_pictures(g);
    let found = f32(atomicExchange(&spots[g].hits[own], 0u)) / pictures;
    let wish = atomicExchange(&spots[g].wishes[own], 0u);
    let knows = spots[g].knows;
    let speed = new_part(f32(knows), pictures);
    spot_names[own] = name;
    spot_means[own] = mix(spots[g].mean[own], found, speed);
    spot_names[SPOTS + own] = wish & 0xffffffu;
    spot_means[SPOTS + own] = speed / pictures * from_short_log(wish >> 24u);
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
        let all = mix(spots[g].all_mean, f32(atomicExchange(&spots[g].all, 0u)) / pictures, speed);
        spots[g].all_mean = all;
        spots[g].share = select(0.0, min(sum / all, 0.9), all > 0.0);
        spots[g].knows = min(knows + u32(pictures), 1000u);
        spot_sum = sum;
    }
    let sum = workgroupUniformLoad(&spot_sum);
    if own == 0u {
        guides[g].taught = live.frame;
    }
    spots[g].told[own / 4u][own % 4u] = sorted_spots[own];
    spots[g].mean[own] = sorted_lights[own];
    if sum > 0.0 && own % 4u == 0u {
        let four = own / 4u;
        spots[g].chance[four] = vec4(sorted_lights[own], sorted_lights[own + 1u], sorted_lights[own + 2u], sorted_lights[own + 3u]) / sum;
        spots[g].up_to[four] = vec4(spot_means[own], spot_means[own + 1u], spot_means[own + 2u], spot_means[own + 3u]) / sum;
    }
}
