// Where light comes from, and which lamps shine, in a part of the world that is a few cells wide. Rays that look for light go
// there more often, which makes less noise for the same work (Müller and others 2017, "Practical Path
// Guiding"). The best chance of a direction goes with the root of the mean square of its light (Rath
// and others 2020).

const TURNS = 16u;
const WAYS = 256u;              // TURNS * TURNS, of the same size, in the order of `sky_direction`
const GUIDES = 32768u;          // as in `live.rs`
const GUIDE_SLOTS = 8u;
// How much larger they are than cells, as a power of two.
const GUIDE_LARGER = 3;
// Part of the rays that follow a guide. The others go everywhere, for light that nobody has found yet.
const GUIDED = 0.6;
const LAMPS = 32u;              // that one of them knows
// Part of the lamps that are chosen because their photons came straight there before.
const TOLD = 0.85;
const HIT = 64.0;               // times `live.unit`

struct Guide {
    last: u32,                          // the picture that used it
    trust: f32,                         // pictures that it learned from, or 0 before it can be used
    knows: u32,                         // pictures that it learned about lamps from, or 0 if it knows none
    // Where it is, as `Where` has it. `code` is 0 until something uses it.
    thing: u32,
    at: vec3<i32>,
    code: u32,
    found: array<atomic<u32>, WAYS>,    // in this picture
    mean: array<f32, WAYS>,
    // Chance of this way and those before, and the last one of each 16. Rays read four at a time, because a graphics
    // card waits much longer for one number after the other.
    up_to: array<vec4<f32>, 64>,
    rows_up_to: array<vec4<f32>, 4>,
    // Lamps that aren't in the list but whose photons came straight there: how bright the brightest was, and then the
    // number of the thing, plus 1.
    wishes: array<atomic<u32>, LAMPS>,
    // Lumens that each in the list brought, in steps of `HIT`.
    hits: array<atomic<u32>, LAMPS>,
    lamp_mean: array<f32, LAMPS>,
    // The list: numbers of things, plus 1, their chances, and those of all up to there.
    told: array<vec4<u32>, 8>,
    told_chance: array<vec4<f32>, 8>,
    told_up_to: array<vec4<f32>, 8>,
    told_rows_up_to: array<vec4<f32>, 2>,
    lit: f32,                           // how bright they make something white there, over what looks white
    taught: u32,                        // the last picture that it learned from
}

@group(2) @binding(14) var<storage, read_write> guides: array<Guide>;

// Where the key of a guide is in `keys`, after all of cells. It is 0 if the guide is free.
fn guide_key(g: u32) -> u32 {
    return (live.buckets + 1u) * (SLOTS + 1u) + g;
}

// And the key of one that wants to have this place.
fn wish_key(g: u32) -> u32 {
    return guide_key(GUIDES + g);
}

// Where in `wanted` there is how many guides are in use, and then for how many pictures they stay if nothing wants them.
fn guides_used() -> u32 {
    return 4u * (live.buckets + 1u) * SLOTS + 8u;
}

// The guide for a place, if there is one.
fn guide_of(number: u32, at: vec3<f32>, flat: vec3<f32>, front: bool) -> u32 {
    return seek_guide(hash_of(where_is(number, at, flat, face_of(front), GUIDE_LARGER)));
}

// Where a guide can be: 8 places in each of two buckets. Those next to each other in the air don't share one, as cells
// do. That would fill some, and which guide finds no room there is another one in each run.
fn guide_place(h: vec2<u32>, i: u32) -> u32 {
    let buckets = GUIDES / GUIDE_SLOTS;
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

// The same, but if there is none, the next picture has it. Large places want more guides than there are. If each thread
// took a place at once, the first ones would get them, and those are others in each run. So all ask for one of the free
// places, and `teach` gives it to the one with the largest key.
fn guide_at(number: u32, at: vec3<f32>, flat: vec3<f32>, front: bool) -> u32 {
    return guide_for(where_is(number, at, flat, face_of(front), GUIDE_LARGER));
}

fn guide_for(w: Where) -> u32 {
    let h = hash_of(w);
    let old = seek_guide(h);
    if old != NONE {
        if guides[old].last != live.frame {
            guides[old].last = live.frame;
            if guides[old].code == 0u {
                guides[old].thing = w.thing;
                guides[old].at = w.at;
                guides[old].code = w.code;
            }
        }
        return old;
    }
    for (var i = 0u; i < 2u * GUIDE_SLOTS; i += GUIDE_SLOTS) {
        let g = guide_place(h, i);
        let four = guide_key(g) / 4u;
        var free = same_of(old_keys[four], 0u) | same_of(old_keys[four + 1u], 0u) << 4u;
        if free == 0u {
            continue;
        }
        // Another one in each picture, for those that don't get it.
        let skip = ((h.y >> 4u) + live.frame) % countOneBits(free);
        for (var j = 0u; j < skip; j++) {
            free &= free - 1u;
        }
        let wish = wish_key(g + firstTrailingBit(free));
        // To look first is much faster where many ask for the same one.
        if atomicLoad(&keys[wish]) < h.y {
            atomicMax(&keys[wish], h.y);
        }
        break;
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
    return known_way(g, dice.x / GUIDED, dice.yz);
}

// The same two for rays that also go to the spots that the guide knows. `at` is where they start.
fn aimed_chance(g: u32, at: vec3<f32>, cosine: f32, along: vec3<f32>) -> f32 {
    let plain = max(cosine, 0.0) / PI;
    if !can_guide(g) {
        return plain;
    }
    let share = spots[g].share;
    var chance = guide_part(g, way_of(along)) * f32(WAYS) / (4.0 * PI);
    if share > 0.0 {
        var there = 0.0;
        for (var i = 0u; i < SPOTS; i++) {
            let part = spots[g].chance[i / 4u][i % 4u];
            if part > 0.0 {
                there += part * chance_in(cone_to(spots[g].told[i / 4u][i % 4u], at), along);
            }
        }
        chance = mix(chance, there, share);
    }
    return mix(plain, chance, GUIDED);
}

fn aimed_way(g: u32, at: vec3<f32>, normal: vec3<f32>, dice: vec4<f32>) -> vec3<f32> {
    if !can_guide(g) || dice.x >= GUIDED {
        return around(normal, dice.yz);
    }
    let left = dice.x / GUIDED;
    let share = spots[g].share;
    if left >= share {
        return known_way(g, (left - share) / (1.0 - share), dice.yz);
    }
    var i = 0u;
    for (var four = 0u; four < SPOTS / 4u; four++) {
        i += below(spots[g].up_to[four], left / share);
    }
    i = min(i, SPOTS - 1u);
    return way_in(cone_to(spots[g].told[i / 4u][i % 4u], at), dice.yz);
}

fn way_in(cone: Cone, dice: vec2<f32>) -> vec3<f32> {
    let cosine = 1.0 - dice.x * cone.wide;
    let turn = 2.0 * PI * dice.y;
    let out = sqrt(max(1.0 - cosine * cosine, 0.0));
    return frame(cone.along) * vec3(cos(turn) * out, sin(turn) * out, cosine);
}

fn guided_way_in_air(g: u32, dice: vec4<f32>) -> vec3<f32> {
    if !can_guide(g) || dice.x >= GUIDED {
        return sky_direction(dice.yz);
    }
    return known_way(g, dice.x / GUIDED, dice.yz);
}

// How many of these are not above it.
fn below(four: vec4<f32>, wanted: f32) -> u32 {
    return u32(dot(select(vec4(0.0), vec4(1.0), four <= vec4(wanted)), vec4(1.0)));
}

fn known_way(g: u32, wanted: f32, dice: vec2<f32>) -> vec3<f32> {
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
    return sky_direction((vec2(f32(way % TURNS), f32(way / TURNS)) + dice) / f32(TURNS));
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

// The logarithm of a number from 1 to 2^29 in steps of an eighth of its power of two, and back.
fn short_log(much: u32) -> u32 {
    let power = firstLeadingBit(much);
    return power << 3u | (much << (31u - power) >> 28u & 7u);
}

fn from_short_log(short: u32) -> f32 {
    return f32(8u | short & 7u) * exp2(f32(short >> 3u) - 3.0);
}

// Note that light of a lamp came straight there. One that isn't in the list asks for a place in it, and the brightest
// ones get those: see `teach_lamps`.
fn meet_lamp(g: u32, thing: u32, much: f32, dice: f32) {
    let steps = min(much / live.unit, 1e8);
    for (var i = 0u; i < LAMP_TRIES; i++) {
        let slot = lamp_slot(thing, i);
        if guides[g].told[slot / 4u][slot % 4u] == thing + 1u {
            atomicAdd(&guides[g].hits[slot], u32(steps / HIT + dice));
            return;
        }
    }
    let wish = short_log(u32(steps + 1.0)) << 24u | (thing + 1u);
    if thing < 0xffffffu && atomicLoad(&guides[g].wishes[thing % LAMPS]) < wish {
        atomicMax(&guides[g].wishes[thing % LAMPS], wish);
    }
}

fn knows_lamps(g: u32) -> bool {
    return g != NONE && guides[g].knows != 0u;
}

// How many lamps to choose one from. Where they bring little, such as by day, more would only take time.
fn tries_for(g: u32, most: u32) -> u32 {
    return select(most, 1u, knows_lamps(g) && guides[g].lit < DIM);
}
const DIM = 0.005;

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

// Spots: small places from where much light comes, such as the shade of a lamp or where the Sun falls on a floor. A guide
// is a few cells wide, and from each of its places, such a thing is in another direction. So it also knows where they
// are, and rays go there from where they start.
const SPOTS = 16u;              // More would take rays from the directions, and that makes more noise.

struct Spots {
    wishes: array<atomic<u32>, SPOTS>,  // like those for lamps
    hits: array<atomic<u32>, SPOTS>,    // light that each in the list brought, in steps of `SPOT_STEP`
    mean: array<f32, SPOTS>,
    told: array<vec4<u32>, SPOTS / 4u>, // the list: names, chances, and those of all up to there
    chance: array<vec4<f32>, SPOTS / 4u>,
    up_to: array<vec4<f32>, SPOTS / 4u>,
    all: atomic<u32>,                   // light from everywhere
    all_mean: f32,
    share: f32,                         // of the rays that go to spots
    knows: u32,                         // pictures that it learned from
}

const SPOT_STEP = 16.0;                 // for what looks white

@group(2) @binding(28) var<storage, read_write> spots: array<Spots>;

// The name of the small block that a place is in, as `from` sees it, or 0 for none. It has the size of the block, which is
// about a twelfth of how far away it is, and the last bits of its place in a grid.
fn spot_name(from_here: vec3<f32>, at: vec3<f32>) -> u32 {
    let far = max(distance(from_here, at), size_at(from_here, 0u, GUIDE_LARGER));
    let level = u32(clamp(i32(ceil(log2(far))) + 28, 0, 62));
    let place = vec3<u32>(vec3<i32>(floor(at / exp2(f32(level) - 32.0) + GRID))) & vec3(63u);
    return (level << 18u | place.x | place.y << 6u | place.z << 12u) + 1u;
}

struct Cone {
    along: vec3<f32>,
    wide: f32,      // 1 less the cosine of its angle, or 2 for all directions
}

// Directions from a place to a ball around the block. Of all with the same name, it is the closest one.
fn cone_to(name: u32, at: vec3<f32>) -> Cone {
    let bits = name - 1u;
    let size = exp2(f32(bits >> 18u) - 32.0);
    let own = at / size + GRID;
    let place = vec3<i32>(vec3(bits, bits >> 6u, bits >> 12u) & vec3(63u));
    let away = ((place - vec3<i32>(floor(own)) + 32) & vec3(63)) - 32;
    let to = (vec3<f32>(away) + 0.5 - fract(own)) * size;
    let square_far = dot(to, to);
    let part = 0.75 * size * size / square_far;
    if part > 0.9 {
        return Cone(vec3(0.0, 1.0, 0.0), 2.0);
    }
    return Cone(to / sqrt(square_far), part / (1.0 + sqrt(1.0 - part)));
}

// The chance of a direction in it. One that was chosen at its edge can seem to be outside, because numbers are rounded. The
// ray would then count a hundred times too much.
fn chance_in(cone: Cone, along: vec3<f32>) -> f32 {
    return select(0.0, 1.0 / (2.0 * PI * cone.wide), 1.0 - dot(cone.along, along) <= cone.wide + 5e-7);
}

// Tell a guide how much light came from a spot: that times the cosine over the chance of its direction, in cd/m².
fn meet_spot(g: u32, name: u32, much: f32, dice: f32) {
    let steps = u32(min(much / live.white, 4096.0) * SPOT_STEP + dice);
    if steps == 0u {
        return;
    }
    atomicAdd(&spots[g].all, steps);
    if name == 0u {
        return;
    }
    for (var i = 0u; i < SPOTS / 4u; i++) {
        let there = firstTrailingBit(same_of(spots[g].told[i], name));
        if there < 4u {
            atomicAdd(&spots[g].hits[4u * i + there], steps);
            return;
        }
    }
    let wish = short_log(steps) << 24u | name;
    let slot = (name * 0x9e3779b1u >> 16u) % SPOTS;
    if atomicLoad(&spots[g].wishes[slot]) < wish {
        atomicMax(&spots[g].wishes[slot], wish);
    }
}

// What a ray is a lesson for: the way, the guide, and the chance of its direction in steps of an eighth of a power of two.
fn lesson_of(g: u32, way: u32, chance: f32) -> u32 {
    return way | g << 8u | u32(clamp(log2(chance) * 8.0 + 128.0, 0.0, 510.0)) << 23u;
}

// Tell a guide what a ray found. `much` is as in `teach_guide`.
fn learn_from(lesson: u32, much: f32, spot: u32, dice: vec4<f32>) {
    let g = lesson >> 8u & (GUIDES - 1u);
    teach_guide(g, lesson & (WAYS - 1u), much, dice.x);
    meet_spot(g, spot, much * exp2(8.0 - f32(lesson >> 23u) / 16.0), dice.y);
}
