// Light in haze while a game runs. Photons on their way through it bring light to cells in the air, which
// have a volume instead of an area: lumens times the metres that they went in it. The straight light of the
// lamps and the Sun is not in there, because a ray finds that with sharp shadows.

// Where haze turns light towards the eye, for one pixel.
struct Veil {
    start: vec3<f32>,
    far: f32,               // how far the ray goes through haze there, or 0
    along: vec3<f32>,
    cell: u32,
    left: vec4<f32>,        // of the light from there on its way to the eye
    fine: u32,              // for light that glass and mirrors bring together
    wide: u32,
    pad_a: u32,
    pad_b: u32,
    known: vec4<f32>,       // light of the pixel that doesn't come from its surface
    // Light that large drops turn by a degree or two on its way to the eye, over what comes straight.
    ahead: vec4<f32>,
    turned: vec4<f32>,      // the same for the light of the surface
}

// Shadow rays don't look for light that haze turns by a degree or two.
const HAZE = SOFT;

// How far a ray goes until it leaves the ball around everything. Out there, haze is the same in each direction,
// and `Mist` knows its light.
fn way_out(start: vec3<f32>, along: vec3<f32>) -> f32 {
    let to = start - live.middle;
    let b = dot(to, along);
    // The place on the ray that is closest to the middle.
    let beside = to - b * along;
    let d = live.radius * live.radius - dot(beside, beside);
    return select(0.0, max(sqrt(max(d, 0.0)) - b, 0.0), d > 0.0);
}

// Whether so much haze is between a place and the eye that `Mist` is good enough there, also if there are walls.
fn is_far(at: vec3<f32>) -> bool {
    let way = at - live.eye;
    let far = length(way);
    let thin = min(min(world.haze_soft.x, world.haze_soft.y), min(world.haze_soft.z, world.haze_soft.w));
    return far > 1e-3 && haze_depth(live.eye, way / far, far) * thin > 6.0;
}

// What haze far away sends along a ray that comes from its middle: see `mist.rs`.
fn mist_light(at: vec3<f32>, along: vec3<f32>) -> Light {
    const TALL = 12u;
    const UPS = 32u;
    const AROUNDS = 32u;
    let v = sign(along.y) * sqrt(abs(along.y));
    let tall = clamp((at.y - heavens.mist_low) / heavens.mist_step, 0.0, f32(TALL) - 1.001);
    let up = clamp((v * 0.5 + 0.5) * f32(UPS) - 0.5, 0.0, f32(UPS) - 1.001);
    let around = fract(atan2(along.z, along.x) / (2.0 * PI)) * f32(AROUNDS) + f32(AROUNDS) - 0.5;
    var light = Light(0.0);
    for (var i = 0u; i < 8u; i++) {
        let next = vec3(i & 1u, i >> 1u & 1u, i >> 2u);
        let share = select(1.0 - fract(vec3(tall, up, around)), fract(vec3(tall, up, around)), next == vec3(1u));
        let place = vec3<u32>(vec3(tall, up, around)) + next;
        light += share.x * share.y * share.z
            * heavens.rows[heavens.mist + (place.x * UPS + place.y) * AROUNDS + place.z % AROUNDS];
    }
    return light;
}

// Light of the Sun that drops in the haze far away have turned by a degree or two, any number of times.
fn sun_ahead(at: vec3<f32>, along: vec3<f32>) -> Light {
    let up = world.sun_towards.y;
    if world.sun_radius <= 0.0 || up <= 1e-3 {
        return Light(0.0);
    }
    let depth = haze_depth(at, world.sun_towards, FAR);
    let times = (world.haze - world.haze_soft) * depth;
    let some = 1.0 - exp(-times);
    let g = world.haze_lobes.x;
    // Each time makes the peak wider: its mean cosine is that of one time to the power of how often.
    let same = min((exp(-times * (1.0 - g)) - exp(-times)) / max(some, Light(1e-20)), Light(g));
    let cosine = dot(along, world.sun_towards);
    let a = max((1.0 - same) * (1.0 - same) + 2.0 * same * (1.0 - cosine), Light(1e-12));
    return world.sun * sun_passes(at) * exp(-world.haze_soft * depth) * some
        * (1.0 - same * same) / (4.0 * PI * a * sqrt(a));
}

// Light from the sky through all haze that is far away, and from that haze.
fn far_light(at: vec3<f32>, along: vec3<f32>, wide: f32) -> Light {
    let light = sky_seen(at, along, wide);
    if world.hazy == 0u {
        return light;
    }
    return light * haze_lets(at, along, FAR, FULL) + mist_light(at, along);
}

// The same for an eye, with the light around the Sun. For all else that counts as light of the Sun.
// `ahead` is that of `Veil` for the way from there.
fn far_light_seen(at: vec3<f32>, along: vec3<f32>, wide: f32, ahead: Light) -> Light {
    let light = sky_seen(at, along, wide);
    if world.hazy == 0u {
        return light;
    }
    return (light + ahead * sky_light(along)) * haze_lets(at, along, FAR, FULL)
        + (1.0 + ahead) * (mist_light(at, along) + sun_ahead(at, along));
}

// A cell in the air for a place. `turn` is 0 or 1: a wall can go through a cell, and then each side has
// its own.
fn where_in_air(at: vec3<f32>, kind: u32, turn: u32, larger: i32) -> Where {
    let more = AIR_LARGER + larger - select(0, WIDE_LARGER_IN_AIR, (kind & (FINE | WIDE)) == FINE);
    let size = max(distance(at, live.eye) * live.coarse, 0.01);
    let level = u32(clamp(i32(ceil(log2(size))) + more, -60, 60) + 64);
    let place = at / size_of(level) + GRID;
    let low = floor(place);
    let part = vec3<u32>(clamp((place - low) * 1024.0, vec3(0.0), vec3(1023.0)));
    return Where(vec3<i32>(low), level | turn << 8u | kind | AIR, NONE,
        0x80000000u | part.x | part.y << 10u | part.z << 20u);
}

// The place in a cell from which it was asked for first.
fn anchor_of(c: u32) -> vec3<f32> {
    let bits = notes[c].anchor;
    let part = (vec3<f32>(vec3(bits, bits >> 10u, bits >> 20u) & vec3(1023u)) + 0.5) / 1024.0;
    return (vec3<f32>(notes[c].at) - GRID + part) * size_of(notes[c].code);
}

fn sees(from_there: vec3<f32>, to: vec3<f32>) -> bool {
    let way = to - from_there;
    let far = length(way);
    return far < 1e-5 || !anything_met_of(ALL_KINDS, from_there, way / far, 0.0, far);
}

// Whether something is in a cell, so that not all of it belongs together. In its first picture, nobody
// knows.
fn is_cut(c: u32) -> bool {
    return notes[c].area < 0.99 * extent_of(notes[c].code) * notes[c].frames;
}

// The cell of a place in the air for photons, which don't make any.
fn seek_air(at: vec3<f32>, kind: u32) -> u32 {
    for (var turn = 0u; turn < 2u; turn++) {
        let c = seek(where_in_air(at, kind, turn, 0));
        if c == NONE || !is_cut(c) || sees(at, anchor_of(c)) {
            return c;
        }
    }
    return NONE;
}

// The cell of a place in the air, which gets made if there is none. Then another one up to half a cell away,
// so that no edges show, if nothing is between them. In one loop, because each call with a ray in it is
// as long as all of it for the drivers.
fn touch_air(at: vec3<f32>, kind: u32, dice: vec3<f32>) -> u32 {
    var own = NONE;
    for (var i = 0u; i < 3u; i++) {
        var there = where_in_air(at, kind, min(i, 1u), 0);
        var c: u32;
        if i == 2u {
            there = where_in_air(at + (dice - 0.5) * size_of(notes[own].code), kind, 0u, 0);
            c = seek(there);
            if c == NONE || c == own || notes[c].frames == 0.0 {
                break;
            }
        } else {
            c = touch(there, 16u);
            if c == NONE {
                break;
            }
            own = select(own, c, own == NONE);
        }
        let is_mine = (!is_cut(c) && (i < 2u || !is_cut(own))) || sees(at, anchor_of(c));
        if is_mine {
            own = c;
            if i == 2u {
                _ = touch(there, 16u);
            }
            // The one next to it comes after this.
            i = max(i, 1u);
        }
    }
    return own;
}

// What the haze sends along `-along` of light from around a direction. `sum` is that direction times the
// light, whose bands together are `all`.
fn turned_there(along: vec3<f32>, sum: vec3<f32>, all: f32, how: u32) -> f32 {
    let long = length(sum);
    let same = min(long / max(all, 1e-20), 1.0);
    if same < 1e-3 {
        return 0.25 / PI;
    }
    return haze_sends_all(dot(along, sum) / long, same, how);
}

// The same for all light of a cell on a ray that haze has turned, as the last picture knew it.
fn turned_all(c: u32, along: vec3<f32>) -> f32 {
    if c == NONE || notes[c].frames == 0.0 {
        return 0.25 / PI;
    }
    let photons = all_of(light_at_rest(c) + notes[c].quick);
    let sky = all_of(notes[c].sky) / max(notes[c].rays, 1.0);
    return mix(turned_there(along, notes[c].towards, notes[c].brought, SOFT),
        turned_there(along, notes[c].sky_from, all_of(notes[c].sky), SOFT), sky / max(sky + photons, 1e-20));
}

// Where the light of the sky comes from in 32 bits, for other cells: a direction, and how much it is the
// same.
fn pack_from(sum: vec3<f32>, all: f32) -> u32 {
    let long = length(sum);
    if long <= 0.0 {
        return 0u;
    }
    let p = unpack2x16snorm(pack_direction(sum / long));
    let same = u32(min(long / max(all, 1e-20), 1.0) * 255.0);
    let at = vec2<u32>(round((p * 0.5 + 0.5) * 4095.0));
    return at.x | at.y << 12u | same << 24u;
}

fn turned_packed(along: vec3<f32>, bits: u32, how: u32) -> f32 {
    let same = f32(bits >> 24u) / 255.0;
    if same < 1e-3 {
        return 0.25 / PI;
    }
    let p = vec2<f32>(vec2(bits, bits >> 12u) & vec2(4095u)) / 4095.0 * 2.0 - 1.0;
    return haze_sends_all(dot(along, unpack_direction(pack2x16snorm(p))), same, how);
}

// The light of a cell that haze sends along `-along`, for all haze on a metre together.
fn light_in_air(c: u32, along: vec3<f32>) -> Light {
    if c == NONE {
        return Light(0.0);
    }
    var light = (light_at_rest(c) + notes[c].quick) * turned_there(along, notes[c].towards, notes[c].brought, SOFT);
    if notes[c].rays > 0.0 {
        light += notes[c].sky / notes[c].rays * turned_there(along, notes[c].sky_from, all_of(notes[c].sky), SOFT);
    }
    return light;
}

// The same for light that glass and mirrors bring together.
fn bent_light_in_air(fine: u32, wide: u32, along: vec3<f32>) -> Light {
    let share = small_share(fine, wide);
    var light = Light(0.0);
    if any(share > vec2(0.0)) && fine != NONE {
        light += (share.x * sharp(fine, wide) * light_at_rest(fine) + share.y * notes[fine].quick)
            * turned_there(along, notes[fine].towards, notes[fine].brought, SOFT);
    }
    if any(share < vec2(1.0)) && wide != NONE {
        light += ((1.0 - share.x) * trust(wide) * light_at_rest(wide) + (1.0 - share.y) * notes[wide].quick)
            * turned_there(along, notes[wide].towards, notes[wide].brought, SOFT);
    }
    return light;
}

// How much of the light from one direction the haze at a place sends to an eye, for all haze on a metre, `depth`
// away from it. What isn't turned much on the way from there still counts.
fn haze_to_eye(cosine: f32, depth: f32) -> Light {
    let soft = world.haze_soft * world.haze_soft_keeps;
    return soft * exp(-world.haze_soft * depth) * haze_sends(cosine, SOFT)
        + (world.haze * world.haze_keeps - soft) * exp(-world.haze * depth) * haze_lobe(cosine, world.haze_lobes.x, 0.0);
}

struct Place {
    far: f32,
    depth: f32,
    chance: f32,        // for a metre of the thickest haze
}

// A place on a ray through haze: more often where the light from there is brighter, if all places get the
// same. `part` is from 0 to 1.
fn haze_place(start: vec3<f32>, along: vec3<f32>, far: f32, part: f32) -> Place {
    let whole = haze_depth(start, along, far);
    let mean = dot(world.haze_soft, vec4(0.25));
    let all = 1.0 - exp(-mean * whole);
    // Thin haze is the same everywhere, and has no numbers left for the formula.
    let is_thin = mean * whole < 1e-3;
    let depth = select(-log(1.0 - part * all) / mean, part * whole, is_thin);
    let chance = select(mean * exp(-mean * depth) / all, 1.0 / whole, is_thin);
    return Place(clamp(haze_far(start, along, depth), 0.0, far), depth, chance);
}

// The guide for lamps at a place in the air.
fn guide_in_air(at: vec3<f32>) -> u32 {
    return guide_for(hash_of(where_in_air(at, 0u, 0u, GUIDE_LARGER)));
}

// Light that comes straight from lamps and the Sun to a place in the haze where it turns a ray along `along`.
fn straight_in_air(at: vec3<f32>, along: vec3<f32>, guide: u32, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    for (var from_there = 0u; from_there < 2u; from_there++) {
        var beam: Beam;
        var worth = Light(0.0);
        if from_there == 0u && world.shiners > 0u {
            const TRIES = 4u;
            var bright_best = 0.0;
            var sum = 0.0;
            let turn = roll(dice).x;
            for (var i = 0u; i < TRIES; i++) {
                let tried = from_known_lamp(guide, at, (f32(i) + turn) / f32(TRIES), dice);
                let value = tried.light * haze_sends(dot(along, tried.along), SOFT) * select(0.0, 1.0, tried.chance > 0.0);
                let much = max(max(value.x, value.y), max(value.z, value.w));
                sum += much;
                if much > 0.0 && roll(dice).x * sum < much {
                    beam = tried;
                    worth = value;
                    bright_best = much;
                }
            }
            worth *= sum / (f32(TRIES) * max(bright_best, 1e-30));
        } else if from_there == 1u && world.sun_radius > 0.0 {
            beam = from_sun(at, roll(dice).xy);
            worth = beam.light * haze_sends(dot(along, beam.along), SOFT);
        }
        if any(worth > vec4(0.0)) {
            light += worth * lets_through(at, beam.along, 0.0, IN_AIR, beam);
        }
    }
    return light;
}
