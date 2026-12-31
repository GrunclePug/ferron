// Light that haze turns towards the eye: straight from the lamps and the Sun by rays, and all other from
// cells in the air.

// Light on the way to a place in the haze, if nothing is between them.
struct Lit {
    at: vec3<f32>,
    beam: Beam,
    light: Light,       // that goes on to the eye
    slot: u32,          // of its lamp in the list of the tile, or NONE
}

// Lamps by how much each makes the haze glow in a part of the picture.
//
// A lamp right next to the ray of a pixel can bring it nearly all of its light from the haze, but be one of the darkest at
// most places on that ray. Chosen by those, it would come once in thousands of pictures, and then thousands of times too
// bright. So each tile of the picture has a list of its own, in a guide after those of places. The guides around a few
// places on its rays say which lamps shine there. All others count less, because they may be behind something.
//
// That is only a guess. A long tube right behind a car seems hundreds of times as bright as all others when the eye looks
// past it, because some of it may be on the way. Then nearly all rays went there for hardly any light, and the tile was a
// dark square until the eye had gone on. So a tile also counts the light that its rays brought from each lamp, and that is
// what a lamp counts by. All guesses together get no more than a third of the rays.
const TILES = vec2(40u, 23u);           // at most, and pixels on a side at least, as in `live.rs`
const TILE = 16u;
const TURN_BY_DAY = 4u;                 // where lamps are too dark to notice, a list stays for so many pictures
const FADES = 0.8;                      // what is left of a lamp in the next picture if no guide says that it shines there
const HIDDEN = 0.1;                     // how much one counts of which nobody knows that it shines there
const LOOKED_AT = 1024u;                // lamps that a tile looks at in each picture, besides those of guides
const FORGETS = 0.8;                    // what is left in the next picture of what a tile counted
const GUESSED = 8.0;                    // rays to a lamp that a guess counts as much as
const MAYBE = 0.5;                      // how much all guesses can count, against what rays brought
const BELIEVED = 0.02;                  // when a ray chooses from a few lamps, at least so much of the light comes through
const COUNTS = 4u;                      // one pixel in so many counts what its ray brings
const BROUGHT = 4096.0;                 // steps in what looks white
const GLOWS = 128u;                     // places for names in each of two rows, so that most of them find one

const NAMED = 2u * GLOWS;
var<workgroup> glowing: array<atomic<u32>, NAMED>;
var<workgroup> named: atomic<u32>;
var<workgroup> all_named: u32;
// By the place of a name in `glowing`: what its rays brought and what it is as a guess. And where each name was there.
var<workgroup> rated: array<vec2<f32>, NAMED>;
var<workgroup> places: array<u32, NAMED>;
var<workgroup> trusted: f32;

// What a tile counted for a lamp. The numbers get smaller from picture to picture.
struct Tally {
    rays: f32,
    through: f32,       // the part of their light that came through, summed up
    brought: f32,       // in cd/m² for each pixel, summed up over pictures
    pictures: f32,
}

var<workgroup> old_names: array<u32, LAMPS>;
var<workgroup> tallies: array<Tally, LAMPS>;

fn tiles() -> vec2<u32> {
    return min((vec2(live.width, live.height) + TILE - 1u) / TILE, TILES);
}

fn tile_of(id: vec2<u32>) -> u32 {
    let at = min(id * tiles() / vec2(live.width, live.height), tiles() - 1u);
    return GUIDES + at.y * TILES.x + at.x;
}

// What haze on a way does to light of lamps, as two lobes: that of large drops, which turn it by a degree or two, and that of
// all else. With how much each sends on a metre, and how much more of the first gets lost.
struct Lobes {
    ahead: f32,
    soft: f32,
    ahead_much: f32,
    soft_much: f32,
    lost: f32,
}

// `depths` is how much haze is on the whole way. `haze_to_eye` has the light that these stand for.
fn lobes_there(depths: vec2<f32>) -> Lobes {
    const QUARTER = vec4(0.25);
    let more = dot(world.haze - world.haze_soft, QUARTER);
    // It got turned about half as often before.
    let wider = min(1.0 + 0.14 * more * depths.x, 4.0);
    var lobes: Lobes;
    lobes.ahead = 1.0 - wider * (1.0 - world.haze_lobes.x);
    lobes.soft = world.haze_soft_lobes.x;
    let ahead = (1.0 + lobes.ahead) / (1.0 - lobes.ahead);
    lobes.ahead_much = depths.x * more * ahead;
    lobes.lost = depths.x * more;
    var soft = depths.x * dot(world.haze_soft, QUARTER);
    if HAS_SMOKE {
        let smoke_too = depths.y * dot(smoke_as().out, QUARTER);
        lobes.soft = mix(lobes.soft, smoke_as().lobes.x, smoke_too / max(soft + smoke_too, 1e-20));
        soft += smoke_too;
    }
    lobes.soft_much = soft * (1.0 + lobes.soft) / (1.0 - lobes.soft);
    return lobes;
}

// About how bright a lamp makes the haze on a way in cd/m², if nothing is between them. `edge` is half the angle that a tile
// is wide.
fn glow_of(shiner: u32, start: vec3<f32>, along: vec3<f32>, far: f32, depths: vec2<f32>, lobes: Lobes, edge: f32) -> f32 {
    let row = shiners[shiner];
    let to = row.middle - start;
    let middle = dot(to, along);
    // The place on the lamp can be anywhere in there, and the way anywhere in the tile.
    let wide = max(row.radius, length(to) * edge);
    let beside = max(length(to - middle * along), max(wide, 1e-3));
    let low = max(apart_from(beside, middle) - wide / max(length(to), 1e-3), 0.0);
    let high = apart_from(beside, middle - far);
    let before = clamp(middle / far, 0.0, 1.0);
    let ahead = lobes.ahead_much * exp(-lobes.lost * before) * (lobe_up_to(high, lobes.ahead) - lobe_up_to(low, lobes.ahead));
    let soft = lobes.soft_much * (lobe_up_to(high, lobes.soft) - lobe_up_to(low, lobes.soft));
    let lets = exp(-before * dot(depths, vec2(dot(world.haze_soft, vec4(0.25)), dot(smoke_as().out, vec4(0.25)))));
    return bright(row.light) / (16.0 * PI * PI * beside * far) * lets * (ahead + soft);
}

// Guides of tiles have no directions to know. They have these numbers there for each lamp: how much of its light comes
// through as far as they know, how bright it was as a guess, and its tally.
fn note_of(slot: u32, i: u32) -> u32 {
    return LAMPS * i + slot;
}
const THROUGH = 0u;
const GUESS = 1u;
const TALLY = 2u;

// Where a lamp is in the list of a tile, or NONE.
fn slot_of(tile: u32, shiner: u32) -> u32 {
    let thing = shiners[shiner].thing;
    for (var i = 0u; i < LAMP_TRIES; i++) {
        let slot = lamp_slot(thing, i);
        if guides[tile].told[slot / 4u][slot % 4u] == thing + 1u {
            return slot;
        }
    }
    return NONE;
}

fn tally_of(name: u32) -> Tally {
    for (var i = 0u; i < LAMP_TRIES; i++) {
        let slot = lamp_slot(name - 1u, i);
        if old_names[slot] == name {
            return tallies[slot];
        }
    }
    return Tally();
}

// Names, plus 1, with the logarithm of how bright they are as a guess before them.
fn note_glow(name: u32, much: f32) {
    // From a part of 2^-14 of what looks white.
    let steps = u32(clamp(much / live.white * 0x1p14, 0.0, 5e8)) + 1u;
    let note = short_log(steps) << 24u | name;
    let mixed = name * 0x9e3779b1u;
    atomicMax(&glowing[mixed >> 25u], note);
    atomicMax(&glowing[GLOWS + (mixed >> 18u & (GLOWS - 1u))], note);
}

// In cd/m². Only for names that found a place.
fn guess_of(name: u32) -> f32 {
    let mixed = name * 0x9e3779b1u;
    var note = atomicLoad(&glowing[mixed >> 25u]);
    if (note & 0xffffffu) != name {
        note = atomicLoad(&glowing[GLOWS + (mixed >> 18u & (GLOWS - 1u))]);
    }
    return from_short_log(note >> 24u) * live.white * 0x1p-14;
}

@compute @workgroup_size(32)
fn find_glows(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) own: u32) {
    let number = group.y * TILES.x + group.x;
    let g = GUIDES + number;
    // By day, nobody sees what lamps do there.
    if live.cut == 0u && tries_for(g, 2u) == 1u && (number + live.frame) % TURN_BY_DAY != 0u {
        return;
    }
    let name = guides[g].told[own / 4u][own % 4u];
    let pictures = clamp(live.frame - guides[g].taught, 1u, TURN_BY_DAY);
    let new_rays = atomicExchange(&guides[g].wishes[own], 0u);
    let new_through = atomicExchange(&guides[g].hits[own], 0u);
    let new_brought = atomicExchange(&guides[g].found[own], 0u);
    old_names[own] = 0u;
    if name != 0u && live.cut == 0u && things[name - 1u].shiner != NONE {
        let pixels = f32(live.width * live.height) / f32(tiles().x * tiles().y * COUNTS);
        old_names[own] = name;
        tallies[own] = Tally(
            FORGETS * guides[g].mean[note_of(own, TALLY)] + f32(new_rays),
            FORGETS * guides[g].mean[note_of(own, TALLY + 1u)] + f32(new_through) / 255.0,
            FORGETS * guides[g].mean[note_of(own, TALLY + 2u)] + f32(new_brought) / (BROUGHT * pixels) * live.white,
            FORGETS * guides[g].mean[note_of(own, TALLY + 3u)] + f32(pictures));
        note_glow(name, FADES * guides[g].mean[note_of(own, GUESS)]);
    }
    var dice = vec4(number, own, live.frame, (live.seed << 16u) + 1900u);
    let turn = roll(&dice);
    let size = vec2(live.width, live.height);
    let part = (vec2(f32(own % 8u), f32(own / 8u)) + turn.xy) / vec2(8.0, 4.0);
    let at = min(vec2<u32>((vec2<f32>(group.xy) + part) * vec2<f32>(size) / vec2<f32>(tiles())), size - 1u);
    let veil = veils[at.y * live.width + at.x];
    smoke_pace = 1.0;
    let place = haze_place(veil.start, veil.along, veil.far, turn.z);
    if veil.far > 0.0 && place.chance > 0.0 {
        let depths = haze_depth(veil.start, veil.along, veil.far);
        let lobes = lobes_there(depths);
        let guide = guide_in_air(veil.start + place.far * veil.along);
        let left = bright(unpack_light(veil.left));
        let edge = 0.5 * live.spread * f32(size.x) / f32(tiles().x);
        let some = min(world.shiners, LOOKED_AT);
        let rounds = (some + LAMPS - 1u) / LAMPS;
        for (var round = 0u; round < rounds; round++) {
            let i = own + round * LAMPS;
            if i >= some {
                break;
            }
            let shiner = (live.frame % 0x10000u * some + i) % world.shiners;
            note_glow(shiners[shiner].thing + 1u,
                HIDDEN * left * glow_of(shiner, veil.start, veil.along, veil.far, depths, lobes, edge));
        }
        if knows_lamps(guide) {
            for (var i = 0u; i < LAMPS; i++) {
                let told = guides[guide].told[i / 4u][i % 4u];
                if told != 0u && things[told - 1u].shiner != NONE {
                    note_glow(told, left * glow_of(things[told - 1u].shiner, veil.start, veil.along, veil.far, depths, lobes, edge));
                }
            }
        }
    }
    workgroupBarrier();
    for (var round = 0u; round < NAMED / LAMPS; round++) {
        let i = own + round * LAMPS;
        let note = atomicLoad(&glowing[i]);
        let name = note & 0xffffffu;
        rated[i] = vec2(0.0);
        if name == 0u || i >= GLOWS && atomicLoad(&glowing[name * 0x9e3779b1u >> 25u]) == note {
            continue;
        }
        let slot = atomicAdd(&named, 1u);
        names[slot] = name;
        places[slot] = i;
        let tally = tally_of(name);
        let share = tally.rays / (tally.rays + GUESSED);
        rated[i] = vec2(share * tally.brought / max(tally.pictures, 1.0), (1.0 - share) * guess_of(name));
    }
    workgroupBarrier();
    if own == 0u {
        all_named = atomicLoad(&named);
        // Names come in another order in each run, but not their places.
        var sum = vec2(0.0);
        for (var i = 0u; i < NAMED; i++) {
            sum += rated[i];
        }
        trusted = select(1.0, min(MAYBE * sum.x / max(sum.y, 1e-20), 1.0), sum.x > 0.0);
    }
    let count = workgroupUniformLoad(&all_named);
    let trust = workgroupUniformLoad(&trusted);
    for (var round = 0u; round < NAMED / LAMPS; round++) {
        let i = own + round * LAMPS;
        if i < count {
            means[i] = dot(rated[places[i]], vec2(1.0, trust));
        }
    }
    workgroupBarrier();
    let sum = tell_lamps(g, own, count);
    if names[own] != 0u {
        let tally = tally_of(names[own]);
        guides[g].mean[note_of(own, THROUGH)] = (tally.through + GUESSED * trust) / (tally.rays + GUESSED);
        guides[g].mean[note_of(own, GUESS)] = guess_of(names[own]);
        guides[g].mean[note_of(own, TALLY)] = tally.rays;
        guides[g].mean[note_of(own, TALLY + 1u)] = tally.through;
        guides[g].mean[note_of(own, TALLY + 2u)] = tally.brought;
        guides[g].mean[note_of(own, TALLY + 3u)] = tally.pictures;
    }
    if own == 0u {
        guides[g].taught = live.frame;
        guides[g].knows = select(0u, 1u, sum > 0.0);
        guides[g].lit = sum / live.white;
    }
}

// How far the way to a lamp is from the direction of the eye at some place, as the distance between both directions, which
// is twice the sine of half the angle. The lamp is `beside` the way and so far ahead.
fn apart_from(beside: f32, ahead: f32) -> f32 {
    let away = length(vec2(beside, ahead));
    if ahead > 0.0 {
        return beside * sqrt(2.0 / (away * (away + ahead)));
    }
    return sqrt(2.0 * (away - ahead) / away);
}

// The integral of a lobe up to there is this, times a number that `lobe_between` has.
fn lobe_up_to(apart: f32, g: f32) -> f32 {
    return apart / sqrt(square(1.0 - g) + g * apart * apart);
}

// The chance of a place, for a metre, if they follow a lobe between two of those. `around` is how much of the lobe that is.
fn lobe_chance(beside: f32, ahead: f32, g: f32, around: f32) -> f32 {
    let apart = apart_from(beside, ahead);
    let a = square(1.0 - g);
    let b = a + g * apart * apart;
    return a / (b * sqrt(b) * max(around, 1e-9)) * sqrt(max(1.0 - 0.25 * apart * apart, 0.0)) * beside / (beside * beside + ahead * ahead);
}

// How places on the way of the eye are chosen for a place on a lamp.
//
// Drops send most light nearly straight on, and what falls on them gets stronger with the square of how close a lamp is. The
// second turns an integral over the way into one over the angle around the lamp (Kulla and Fajardo 2012), and both lobes
// have one with an inverse there. So places follow the product of the two (Georgiev and others 2013), and some just the haze.
struct Ways {
    middle: f32,        // the place on the way that is closest to the lamp
    beside: f32,        // and how far that is
    ahead_low: f32,     // the integral of each lobe up to where the way begins, and then over all of it
    ahead_part: f32,
    soft_low: f32,
    soft_part: f32,
    ahead_share: f32,   // of the places that follow a lobe
}

fn ways_to(place: vec3<f32>, veil: Veil, lobes: Lobes) -> Ways {
    let to = place - veil.start;
    let middle = dot(to, veil.along);
    let beside = max(length(to - middle * veil.along), 1e-3);
    let low = apart_from(beside, middle);
    let high = apart_from(beside, middle - veil.far);
    let ahead_low = lobe_up_to(low, lobes.ahead);
    let ahead_part = lobe_up_to(high, lobes.ahead) - ahead_low;
    let soft_low = lobe_up_to(low, lobes.soft);
    let soft_part = lobe_up_to(high, lobes.soft) - soft_low;
    let ahead_much = lobes.ahead_much * ahead_part * exp(-lobes.lost * clamp(middle / veil.far, 0.0, 1.0));
    return Ways(middle, beside, ahead_low, ahead_part, soft_low, soft_part,
        ahead_much / max(ahead_much + lobes.soft_much * soft_part, 1e-20));
}

// Places that just follow the haze.
fn by_haze() -> f32 {
    return select(0.2, 0.5, HAS_SMOKE);
}

// `hazy` is the chance of those.
fn way_chance(ways: Ways, lobes: Lobes, far: f32, hazy: f32) -> f32 {
    let ahead = ways.middle - far;
    return mix(mix(lobe_chance(ways.beside, ahead, lobes.soft, ways.soft_part),
        lobe_chance(ways.beside, ahead, lobes.ahead, ways.ahead_part), ways.ahead_share), hazy, by_haze());
}

fn far_on_way(ways: Ways, lobes: Lobes, dice: f32) -> f32 {
    var g = lobes.ahead;
    var up_to = ways.ahead_low + ways.ahead_part * dice / max(ways.ahead_share, 1e-9);
    if dice >= ways.ahead_share {
        g = lobes.soft;
        up_to = ways.soft_low + ways.soft_part * (dice - ways.ahead_share) / max(1.0 - ways.ahead_share, 1e-9);
    }
    let half = 0.5 * up_to * (1.0 - g) / sqrt(max(1.0 - g * up_to * up_to, 1e-12));
    return ways.middle - ways.beside * (1.0 - 2.0 * half * half) / max(2.0 * half * sqrt(max(1.0 - half * half, 0.0)), 1e-9);
}

// Of a few places on lamps and on the way of the eye, one gets a ray, more often a bright one. `ahead` is how many rays
// `from_ahead` sends for each pixel.
fn from_lamps(veil: Veil, tile: u32, ahead: f32, dice: ptr<function, vec4<u32>>) -> Lit {
    let tries = tries_for(tile, 3u);
    let mean = haze_mean();
    let depths = haze_depth(veil.start, veil.along, veil.far);
    let whole = dot(depths, mean);
    var best: Lit;
    best.slot = NONE;
    if whole <= 0.0 {
        return best;
    }
    let is_thin = whole < 1e-3;
    let all = 1.0 - exp(-whole);
    let lobes = lobes_there(depths);
    var worth_best = 0.0;
    var sum = 0.0;
    let turn = roll(dice);
    for (var i = 0u; i < tries; i++) {
        let first = roll(dice);
        let second = roll(dice);
        let chosen = choose_shiner(tile, vec2((f32(i) + turn.x) / f32(tries), first.x));
        if chosen.shiner == NONE {
            continue;
        }
        let row = shiners[chosen.shiner];
        let lamp = lamps[any_lamp(row, first.yz)];
        let across = on_triangle(second.xy);
        let place = lamp.corner + across.x * lamp.side + across.y * lamp.other;
        let ways = ways_to(place, veil, lobes);
        let part = fract(turn.y + (f32(i) + second.z) / f32(tries));
        var far: f32;
        if part < by_haze() {
            far = haze_place(veil.start, veil.along, veil.far, part / by_haze()).far;
        } else {
            far = far_on_way(ways, lobes, (part - by_haze()) / (1.0 - by_haze()));
        }
        far = clamp(far, 0.0, veil.far);
        let at = veil.start + far * veil.along;
        let depth = haze_depth(veil.start, veil.along, far);
        let thick = haze_at(at);
        let hazy = dot(thick, mean) * select(exp(-dot(depth, mean)) / all, 1.0 / whole, is_thin);
        let way = place - at;
        let d2 = max(dot(way, way), 1e-8);
        let along = way / sqrt(d2);
        var cosine = -dot(lamp.normal, along);
        let matter = &matters[things[lamp.thing].matter];
        if (*matter).thin == 1u {
            cosine = abs(cosine);
        }
        if cosine <= 0.0 || d2 < square(beside_lamp(chosen.shiner)) {
            continue;
        }
        let turned = dot(veil.along, along);
        let chance = way_chance(ways, lobes, far, hazy) * chosen.chance / row.area * d2 / cosine
            + ahead * hazy * haze_lobe(turned, lobes.ahead, 0.0);
        if chance <= 0.0 {
            continue;
        }
        let value = lamp_glow((*matter).glow, lamp, across, cosine) / chance
            * haze_to_eye(turned, thick, depth, veil.before, thick.x * sqrt(d2));
        let slot = slot_of(tile, chosen.shiner);
        var through = HIDDEN;
        if slot != NONE {
            through = max(guides[tile].mean[note_of(slot, THROUGH)], BELIEVED);
        }
        let worth = through * max(max(value.x, value.y), max(value.z, value.w));
        sum += worth;
        if worth > 0.0 && roll(dice).x * sum < worth {
            best.beam.along = along;
            best.beam.distance = sqrt(d2);
            best.at = at;
            best.light = value;
            best.slot = slot;
            worth_best = worth;
        }
    }
    best.light *= sum / (f32(tries) * max(worth_best, 1e-30));
    return best;
}

// The other way around: a ray from the haze that follows the narrow lobe of large drops, and what lamp it finds. Close to a
// lamp, that lobe is much narrower than it, and hardly any place on it is in there. The few that are would be flashes. Both
// ways count by their chances together (Veach 1997), so that neither can bring much more than the lamp itself.
fn from_ahead(veil: Veil, tile: u32, ahead: f32, dice: ptr<function, vec4<u32>>) -> Light {
    let first = roll(dice);
    let place = haze_place(veil.start, veil.along, veil.far, first.x);
    if place.chance <= 0.0 {
        return Light(0.0);
    }
    let at = veil.start + place.far * veil.along;
    let lobes = lobes_there(haze_depth(veil.start, veil.along, veil.far));
    let along = turned_a_little(veil.along, lobes.ahead, first.yz);
    let met = first_met_of(SOLID | CLEAR, at, along, 0.0, FAR);
    if met.distance < 0.0 || things[met.placed].shiner == NONE {
        return Light(0.0);
    }
    let shiner = things[met.placed].shiner;
    let spot = look_at(met, along, 0.0);
    if all(spot.glow <= vec4(0.0)) || met.distance < beside_lamp(shiner) {
        return Light(0.0);
    }
    let turned = dot(veil.along, along);
    let ways = ways_to(at + met.distance * along, veil, lobes);
    let chance = way_chance(ways, lobes, place.far, place.chance) * shiner_chance(tile, shiner) / shiners[shiner].area
        * square(met.distance) / max(abs(dot(spot.flat, along)), 1e-6) + ahead * place.chance * haze_lobe(turned, lobes.ahead, 0.0);
    var beam: Beam;
    beam.along = along;
    beam.distance = met.distance;
    return spot.glow / chance * haze_to_eye(turned, place.much, place.depth, veil.before, place.much.x * met.distance)
        * lets_through(at, along, 0.0, IN_AIR, beam, SOFT);
}

// Places on the way that fill it evenly from picture to picture.
fn turn_for(at: vec2<u32>) -> f32 {
    let own = f32(hash(vec4(at, 91u, live.seed)).x >> 8u) * 0x1p-24;
    return fract(own + f32(live.frame % 65536u) * 0.6180339887);
}

const RAYS_AHEAD = 0.5;

// Rays to lamps, the Sun and a fire.
@compute @workgroup_size(8, 8)
fn haze(@builtin(global_invocation_id) id: vec3<u32>) {
    if !has_haze() || id.x >= live.width || id.y >= live.height {
        return;
    }
    let number = id.y * live.width + id.x;
    let veil = veils[number];
    if veil.far <= 0.0 {
        return;
    }
    var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 2000u);
    smoke_pace = 1.0;
    let turn = turn_for(id.xy);
    var light = Light(0.0);
    // A place in the light of the Sun, and one on a lamp. Two in the light of the Sun make no picture less noisy that
    // one can measure.
    const PLACES = 1u;
    for (var i = 0u; i < PLACES + 1u; i++) {
        var from_there: Lit;
        from_there.slot = NONE;
        if i < PLACES {
            if world.sun_radius <= 0.0 {
                continue;
            }
            let place = haze_place(veil.start, veil.along, veil.far, (f32(i) + turn) / f32(PLACES));
            if place.chance <= 0.0 {
                continue;
            }
            from_there.at = veil.start + place.far * veil.along;
            from_there.beam = from_hazy_sun_ahead(from_there.at, veil.along, &dice);
            from_there.light = from_there.beam.light
                * haze_to_eye(dot(veil.along, from_there.beam.along), place.much, place.depth, veil.before, 0.0)
                / (place.chance * f32(PLACES));
        } else if world.shiners > 0u {
            let tile = tile_of(id.xy);
            let ahead = select(0.0, RAYS_AHEAD, tries_for(tile, 2u) > 1u);
            from_there = from_lamps(veil, tile, ahead, &dice);
            if roll(&dice).x < ahead {
                light += from_ahead(veil, tile, ahead, &dice);
            }
        }
        let counts = stands_for(unpack_light(veil.left) * from_there.light, roll(&dice).x);
        if counts > 0.0 {
            smoke_pace = 2.0;
            let through = lets_through(from_there.at, from_there.beam.along, 0.0, IN_AIR, from_there.beam, SOFT);
            let brought = counts * from_there.light * through;
            light += brought;
            smoke_pace = 1.0;
            if from_there.slot != NONE && (id.x + 2u * id.y + live.frame) % COUNTS == 0u {
                let g = tile_of(id.xy);
                let much = min(bright(unpack_light(veil.left) * brought) / live.white, 16.0);
                atomicAdd(&guides[g].wishes[from_there.slot], 1u);
                atomicAdd(&guides[g].hits[from_there.slot], u32(255.0 * min(dot(through, vec4(0.25)), 1.0) + 0.5));
                atomicAdd(&guides[g].found[from_there.slot], u32(BROUGHT * much + roll(&dice).x));
            }
        }
    }
    if has_fire() {
        let place = haze_place(veil.start, veil.along, veil.far, turn);
        let at = veil.start + place.far * veil.along;
        let beam = from_fire(at, roll(&dice));
        if place.chance > 0.0 && beam.chance > 0.0 {
            smoke_pace = 2.0;
            light += haze_to_eye(dot(veil.along, beam.along), place.much, place.depth, veil.before, place.much.x * beam.distance)
                / place.chance * beam.light
                * fire_seen(at, beam.along, 0.0, IN_AIR, beam.along, SOFT);
        }
    }
    if any(light > vec4(0.0)) {
        glows[number].known = pack_light(unpack_light(glows[number].known) + unpack_light(veil.left) * light);
    }
}

// One place on the way for the light that cells know.
@compute @workgroup_size(8, 8)
fn haze_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    if !has_haze() || id.x >= live.width || id.y >= live.height {
        return;
    }
    let number = id.y * live.width + id.x;
    let start = veils[number].start;
    let along = veils[number].along;
    let far = veils[number].far;
    if far <= 0.0 {
        return;
    }
    var dice = vec4(id.xy, live.frame, (live.seed << 16u) + 2500u);
    smoke_pace = 1.0;
    let place = haze_place(start, along, far, turn_for(id.xy));
    if place.chance <= 0.0 {
        // There is no smoke on this way.
        veils[number].far = 0.0;
        return;
    }
    veils[number].left = pack_light(unpack_light(veils[number].left) * turns_at(place.much, SOFT)
        * left_behind(place.depth, SOFT) / place.chance);
    veils[number].smoky = smoky;
    let at = start + place.far * along;
    var found = array(NONE, NONE);
    var wide = NONE;
    var there: Where;
    for (var i = 0u; i < 2u; i++) {
        found[i] = touch_air(at, i * FINE, roll(&dice).xyz, &there);
        if i == 0u && may_be_bent(found[0]) {
            wide = touch(bent_place(there), 16u);
        }
        if !fills_small(wide) {
            break;
        }
    }
    veils[number].cell = found[0];
    veils[number].wide = wide;
    veils[number].fine = found[1];
}
