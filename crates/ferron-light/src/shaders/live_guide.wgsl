// Where light comes from, and which lamps shine, in a part of the world that is a few cells wide. Rays that look for light go
// there more often, which makes less noise for the same work (Müller and others 2017, "Practical Path
// Guiding"). The best chance of a direction goes with the root of the mean square of its light (Rath
// and others 2020).

const TURNS = 16u;
const WAYS = 256u;              // TURNS * TURNS, of the same size, in the order of `sky_direction`
const GUIDE_SLOTS = 8u;
// How much larger they are than cells, as a power of two.
const GUIDE_LARGER = 2;
// Part of the rays that follow a guide. The others go everywhere, for light that nobody has found yet.
const GUIDED = 0.6;
const LAMPS = 32u;              // that one of them knows
// Part of the lamps that are chosen because their photons came straight there before.
const TOLD = 0.85;

struct Guide {
    key: atomic<u32>,                   // 0 if it is free
    last: atomic<u32>,                  // the picture that used it
    trust: f32,                         // pictures that it learned from, or 0 before it can be used
    knows: u32,                         // whether it knows any lamps
    found: array<atomic<u32>, WAYS>,    // in this picture
    mean: array<f32, WAYS>,
    up_to: array<f32, WAYS>,            // chance of this way and those before
    // The number of a thing, plus 1, whose photons came straight there, and lumens that they brought.
    lamps: array<atomic<u32>, LAMPS>,
    hits: array<atomic<u32>, LAMPS>,
    lamp_mean: array<f32, LAMPS>,
    lamp_up_to: array<f32, LAMPS>,
}

@group(0) @binding(14) var<storage, read_write> guides: array<Guide>;

// The guide for a place, if there is one.
fn guide_of(number: u32, at: vec3<f32>, flat: vec3<f32>, front: bool) -> u32 {
    return seek_guide(hash_of(where_is(number, at, flat, face_of(front), GUIDE_LARGER)));
}

// Where a guide can be: 8 places in each of two buckets.
fn guide_place(h: vec2<u32>, i: u32) -> u32 {
    let buckets = arrayLength(&guides) / GUIDE_SLOTS;
    let bucket = select(h.y >> 7u, h.x / SLOTS, i < GUIDE_SLOTS);
    return bucket % buckets * GUIDE_SLOTS + i % GUIDE_SLOTS;
}

fn seek_guide(h: vec2<u32>) -> u32 {
    for (var i = 0u; i < 2u * GUIDE_SLOTS; i++) {
        let g = guide_place(h, i);
        if atomicLoad(&guides[g].key) == h.y {
            return g;
        }
    }
    return NONE;
}

// The same, but it gets made if there is none.
fn guide_at(number: u32, at: vec3<f32>, flat: vec3<f32>, front: bool) -> u32 {
    return guide_for(hash_of(where_is(number, at, flat, face_of(front), GUIDE_LARGER)));
}

fn guide_for(h: vec2<u32>) -> u32 {
    let old = seek_guide(h);
    if old != NONE {
        atomicStore(&guides[old].last, live.frame);
        return old;
    }
    for (var i = 0u; i < 2u * GUIDE_SLOTS; i++) {
        let g = guide_place(h, i);
        var key = atomicLoad(&guides[g].key);
        for (var again = 0u; key == 0u && again < 8u; again++) {
            let tried = atomicCompareExchangeWeak(&guides[g].key, 0u, h.y);
            key = select(tried.old_value, h.y, tried.exchanged);
        }
        if key == h.y {
            atomicStore(&guides[g].last, live.frame);
            return g;
        }
    }
    return NONE;
}

fn can_guide(g: u32) -> bool {
    return g != NONE && guides[g].trust > 0.0;
}

fn guide_part(g: u32, way: u32) -> f32 {
    let before = select(0.0, guides[g].up_to[max(way, 1u) - 1u], way > 0u);
    return guides[g].up_to[way] - before;
}

fn way_of(along: vec3<f32>) -> u32 {
    let at = min(vec2<u32>(on_sky(along) * f32(TURNS)), vec2(TURNS - 1u));
    return at.y * TURNS + at.x;
}

// The chance of a direction for rays that go off a surface into every direction as they are needed.
fn guided_chance(g: u32, cosine: f32, along: vec3<f32>) -> f32 {
    let plain = max(cosine, 0.0) / PI;
    if !can_guide(g) {
        return plain;
    }
    return mix(plain, guide_part(g, way_of(along)) * f32(WAYS) / (4.0 * PI), GUIDED);
}

// The same for places in the air, where light from everywhere counts.
fn guided_chance_in_air(g: u32, along: vec3<f32>) -> f32 {
    if !can_guide(g) {
        return 0.25 / PI;
    }
    return mix(1.0, guide_part(g, way_of(along)) * f32(WAYS), GUIDED) / (4.0 * PI);
}

fn guided_way(g: u32, normal: vec3<f32>, dice: vec4<f32>) -> vec3<f32> {
    if !can_guide(g) || dice.x >= GUIDED {
        return around(normal, dice.yz);
    }
    return known_way(g, dice);
}

fn guided_way_in_air(g: u32, dice: vec4<f32>) -> vec3<f32> {
    if !can_guide(g) || dice.x >= GUIDED {
        return sky_direction(dice.yz);
    }
    return known_way(g, dice);
}

fn known_way(g: u32, dice: vec4<f32>) -> vec3<f32> {
    let wanted = dice.x / GUIDED;
    var low = 0u;
    var high = WAYS;
    while high - low > 1u {
        let middle = (low + high) / 2u;
        if guides[g].up_to[middle - 1u] <= wanted { low = middle; } else { high = middle; }
    }
    return sky_direction((vec2(f32(low % TURNS), f32(low / TURNS)) + dice.yz) / f32(TURNS));
}

// Tell a guide what came from a direction: the light times the cosine over the root of its chance, in
// cd/m².
fn teach_guide(g: u32, way: u32, much: f32, dice: f32) {
    let light = much / live.white;
    atomicAdd(&guides[g].found[way], u32(min(light * light * 4096.0, 4e6) + dice));
}

// Places in the list of a guide where a lamp can be.
fn lamp_slot(thing: u32, i: u32) -> u32 {
    return (thing * 7u + i) % LAMPS;
}
const LAMP_TRIES = 12u;

// Note that light of a lamp came straight there.
fn meet_lamp(g: u32, thing: u32, much: f32) {
    let steps = u32(min(much / live.unit, 1e8) + 1.0);
    for (var i = 0u; i < LAMP_TRIES; i++) {
        let slot = lamp_slot(thing, i);
        var old = atomicLoad(&guides[g].lamps[slot]);
        for (var again = 0u; old == 0u && again < 4u; again++) {
            let tried = atomicCompareExchangeWeak(&guides[g].lamps[slot], 0u, thing + 1u);
            old = select(tried.old_value, thing + 1u, tried.exchanged);
        }
        if old == thing + 1u {
            atomicAdd(&guides[g].hits[slot], steps);
            return;
        }
    }
}

fn knows_lamps(g: u32) -> bool {
    return g != NONE && guides[g].knows != 0u;
}

// Chance to choose a thing that shines.
fn shiner_chance(g: u32, shiner: u32) -> f32 {
    let chance = shiners[shiner].chance;
    if !knows_lamps(g) {
        return chance;
    }
    let thing = shiners[shiner].thing;
    var known_chance = 0.0;
    for (var i = 0u; i < LAMP_TRIES; i++) {
        let slot = lamp_slot(thing, i);
        if atomicLoad(&guides[g].lamps[slot]) == thing + 1u {
            known_chance += guides[g].lamp_up_to[slot]
                - select(0.0, guides[g].lamp_up_to[max(slot, 1u) - 1u], slot > 0u);
        }
    }
    return mix(chance, known_chance, TOLD);
}

fn choose_shiner(g: u32, dice: vec2<f32>) -> u32 {
    var left = dice.x;
    if knows_lamps(g) {
        if left < TOLD {
            left /= TOLD;
            var low = 0u;
            var high = LAMPS;
            while high - low > 1u {
                let middle = (low + high) / 2u;
                if guides[g].lamp_up_to[middle - 1u] <= left { low = middle; } else { high = middle; }
            }
            let thing = atomicLoad(&guides[g].lamps[low]) - 1u;
            return select(things[min(thing, arrayLength(&things) - 1u)].shiner, NONE, thing == NONE);
        }
        left = (left - TOLD) / (1.0 - TOLD);
    }
    return any_shiner(vec2(left, dice.y));
}

// Light from a place on some lamp. `chance` is over directions.
fn from_known_lamp(guide: u32, at: vec3<f32>, turn: f32, dice: ptr<function, vec4<u32>>) -> Beam {
    let first = roll(dice);
    let second = roll(dice);
    let shiner = choose_shiner(guide, vec2(turn, first.x));
    if shiner == NONE {
        return Beam();
    }
    return from_shiner(shiner, shiner_chance(guide, shiner), at, vec2(first.w, second.x), second.yz);
}
