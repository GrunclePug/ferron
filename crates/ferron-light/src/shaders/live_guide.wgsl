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
    last: u32,                          // the picture that used it
    trust: f32,                         // pictures that it learned from, or 0 before it can be used
    knows: u32,                         // whether it knows any lamps
    pad: u32,
    found: array<atomic<u32>, WAYS>,    // in this picture
    mean: array<f32, WAYS>,
    // Chance of this way and those before, and the last one of each 16. Rays read four at a time, because a graphics
    // card waits much longer for one number after the other.
    up_to: array<vec4<f32>, 64>,
    rows_up_to: array<vec4<f32>, 4>,
    // The number of a thing, plus 1, whose photons came straight there, and lumens that they brought.
    lamps: array<atomic<u32>, LAMPS>,
    hits: array<atomic<u32>, LAMPS>,
    lamp_mean: array<f32, LAMPS>,
    // What rays read of that: the things from the picture before, their chances, and those of all up to there.
    told: array<vec4<u32>, 8>,
    told_chance: array<vec4<f32>, 8>,
    told_up_to: array<vec4<f32>, 8>,
    told_rows_up_to: array<vec4<f32>, 2>,
}

@group(2) @binding(14) var<storage, read_write> guides: array<Guide>;

// Where the key of a guide is in `keys`, after all of cells. It is 0 if the guide is free.
fn guide_key(g: u32) -> u32 {
    return (live.buckets + 1u) * (SLOTS + 1u) + g;
}

// The guide for a place, if there is one.
fn guide_of(number: u32, at: vec3<f32>, flat: vec3<f32>, front: bool) -> u32 {
    return seek_guide(hash_of(where_is(number, at, flat, face_of(front), GUIDE_LARGER)));
}

// Where a guide can be: 8 places in each of two buckets. Those next to each other in the air don't share one, as cells
// do. That would fill some, and which guide finds no room there is another one in each run.
fn guide_place(h: vec2<u32>, i: u32) -> u32 {
    let buckets = arrayLength(&guides) / GUIDE_SLOTS;
    let bucket = select(h.y >> 7u, h.x / SLOTS ^ h.y >> 20u, i < GUIDE_SLOTS);
    return bucket % buckets * GUIDE_SLOTS + i % GUIDE_SLOTS;
}

fn seek_guide(h: vec2<u32>) -> u32 {
    for (var i = 0u; i < 2u * GUIDE_SLOTS; i += 4u) {
        let g = guide_place(h, i);
        let there = firstTrailingBit(same_of(old_keys[guide_key(g) / 4u], h.y));
        if there < 4u {
            return g + there;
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
        if guides[old].last != live.frame {
            guides[old].last = live.frame;
        }
        return old;
    }
    for (var i = 0u; i < 2u * GUIDE_SLOTS; i++) {
        let g = guide_place(h, i);
        var key = atomicLoad(&keys[guide_key(g)]);
        for (var again = 0u; key == 0u && again < 8u; again++) {
            let tried = atomicCompareExchangeWeak(&keys[guide_key(g)], 0u, h.y);
            key = select(tried.old_value, h.y, tried.exchanged);
        }
        if key == h.y {
            guides[g].last = live.frame;
            return g;
        }
    }
    return NONE;
}

fn can_guide(g: u32) -> bool {
    return g != NONE && guides[g].trust > 0.0;
}

fn guide_part(g: u32, way: u32) -> f32 {
    let last = max(way, 1u) - 1u;
    let before = select(0.0, guides[g].up_to[last / 4u][last % 4u], way > 0u);
    return guides[g].up_to[way / 4u][way % 4u] - before;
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

// How many of these are not above it.
fn below(four: vec4<f32>, wanted: f32) -> u32 {
    return u32(dot(select(vec4(0.0), vec4(1.0), four <= vec4(wanted)), vec4(1.0)));
}

fn known_way(g: u32, dice: vec4<f32>) -> vec3<f32> {
    let wanted = dice.x / GUIDED;
    var row = 0u;
    for (var i = 0u; i < 4u; i++) {
        row += below(guides[g].rows_up_to[i], wanted);
    }
    row = min(row, 15u);
    var way = 0u;
    for (var i = 0u; i < 4u; i++) {
        way += below(guides[g].up_to[4u * row + i], wanted);
    }
    way = 16u * row + min(way, 15u);
    return sky_direction((vec2(f32(way % TURNS), f32(way / TURNS)) + dice.yz) / f32(TURNS));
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
    // All places where it can be are in four in a row.
    let thing = shiners[shiner].thing;
    var known_chance = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let four = (lamp_slot(thing, 0u) / 4u + i) % 8u;
        let is_it = guides[g].told[four] == vec4(thing + 1u);
        known_chance += dot(select(vec4(0.0), guides[g].told_chance[four], is_it), vec4(1.0));
    }
    return mix(chance, known_chance, TOLD);
}

struct Chosen {
    shiner: u32,        // or NONE
    chance: f32,        // the same as `shiner_chance`
}

fn choose_shiner(g: u32, dice: vec2<f32>) -> Chosen {
    var left = dice.x;
    if knows_lamps(g) {
        if left < TOLD {
            left /= TOLD;
            let row = min(below(guides[g].told_rows_up_to[0], left) + below(guides[g].told_rows_up_to[1], left), 7u);
            let slot = 4u * row + min(below(guides[g].told_up_to[row], left), 3u);
            let thing = guides[g].told[slot / 4u][slot % 4u] - 1u;
            if thing == NONE || things[thing].shiner == NONE {
                return Chosen(NONE, 0.0);
            }
            let shiner = things[thing].shiner;
            return Chosen(shiner, mix(shiners[shiner].chance, guides[g].told_chance[slot / 4u][slot % 4u], TOLD));
        }
        left = (left - TOLD) / (1.0 - TOLD);
    }
    let shiner = any_shiner(vec2(left, dice.y));
    return Chosen(shiner, shiner_chance(g, shiner));
}

// Light from a place on some lamp. `chance` is over directions.
fn from_known_lamp(guide: u32, at: vec3<f32>, turn: f32, dice: ptr<function, vec4<u32>>) -> Beam {
    let first = roll(dice);
    let second = roll(dice);
    let chosen = choose_shiner(guide, vec2(turn, first.x));
    if chosen.shiner == NONE {
        return Beam();
    }
    return from_shiner(chosen.shiner, chosen.chance, at, vec2(first.w, second.x), second.yz);
}
