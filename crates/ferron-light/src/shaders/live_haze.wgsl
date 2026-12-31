// Light in haze while a game runs. Photons on their way through it bring light to cells in the air, which
// have a volume instead of an area: lumens times the metres that they went in it. The straight light of the
// lamps and the Sun is not in there, because a ray finds that with sharp shadows.

// Where haze turns light towards the eye, for one pixel.
struct Veil {
    start: vec3<f32>,
    far: f32,               // how far the ray goes through haze there, or 0
    along: vec3<f32>,
    smoky: f32,             // as `smoky` there
    left: vec2<u32>,        // of the light from there on its way to the eye
    cell: u32,
    fine: u32,              // for light that glass and mirrors bring together
    wide: u32,
    before: f32,            // metres of the thickest fog between the eye and `start`, behind glass or in a mirror
    pad: array<u32, 2>,
}

// What haze does to the whole pixel.
struct Glow {
    known: vec2<u32>,       // light that doesn't come from its surface
    // Light that large drops turn by a degree or two on its way to the eye, over what comes straight.
    ahead: vec2<u32>,
    turned: vec2<u32>,      // the same for the light of the surface
}

@group(2) @binding(15) var<storage, read_write> veils: array<Veil>;
@group(2) @binding(25) var<storage, read_write> glows: array<Glow>;

// How far a ray goes until it leaves the ball around everything. Out there, haze is the same in each direction,
// and `Mist` knows its light.
fn way_out(start: vec3<f32>, along: vec3<f32>) -> f32 {
    if !HAS_HAZE {
        return 0.0;
    }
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
    return far > 1e-3 && layer_depth(live.eye, way / far, far) * thin > 12.0;
}

// What haze far away sends along a ray that comes from its middle: see `mist.rs`.
fn mist_light(at: vec3<f32>, along: vec3<f32>) -> Light {
    if world.everywhere == 0u {
        return Light(0.0);
    }
    const TALL = 12u;
    const UPS = 32u;
    const AROUNDS = 32u;
    let v = sign(along.y) * sqrt(abs(along.y));
    let above = world.haze_fade - haze_sum(at.y - world.haze_top);
    let whole = log(1.0 + heavens.mist_thick * (heavens.mist_low - heavens.mist_high));
    let from_high = log(1.0 + heavens.mist_thick.x * max(above - heavens.mist_high, 0.0));
    let from_low = log(1.0 + heavens.mist_thick.y * max(heavens.mist_low - above, 0.0));
    let place = (whole.x - from_high + from_low) / max(whole.x + whole.y, 1e-9);
    let tall = clamp(place * f32(TALL - 1u), 0.0, f32(TALL) - 1.001);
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

// How the light of the Sun arrives at a place: a part of it was turned by drops by a degree or two, any
// number of times, and doesn't make sharp shadows. The rest comes straight.
struct Halo {
    some: Light,        // the part that was turned
    same: Light,        // the mean cosine of that part
}

fn halo_at(at: vec3<f32>) -> Halo {
    let times = (world.haze - world.haze_soft) * layer_depth(at, world.sun_towards, FAR);
    let g = world.haze_lobes.x;
    let some = 1.0 - exp(-times);
    // Each time makes the peak wider: its mean cosine is that of one time to the power of how often.
    return Halo(some, clamp((exp(-times * (1.0 - g)) - exp(-times)) / max(some, Light(1e-20)), Light(0.0), Light(g)));
}

// What fog leaves of light of the Sun that drops have turned to arrive from `along`. It went straight until some
// place on the way that it arrives on, and each drop there can be the one that turned it. The depth of the whole way
// grows evenly from one end of these places to the other. There are more drops on a longer way.
fn fog_leaves(at: vec3<f32>, along: vec3<f32>) -> Light {
    let straight = layer_depth(at, world.sun_towards, FAR);
    let turned = layer_depth(at, along, FAR);
    // From where this way begins, up to the Sun: something if that is on the ground.
    let before = (world.haze_fade - haze_sum(at.y - world.haze_top + FAR * along.y)) / world.sun_towards.y;
    let near = world.haze_soft * straight;
    let far = world.haze_soft * (before + turned);
    let more = max(abs(far - near), Light(1e-4));
    return turned / max(straight, 1e-9) * exp(-min(near, far)) * (1.0 - exp(-more)) / more;
}

// Light of the Sun that drops in the haze far away have turned.
fn sun_ahead(at: vec3<f32>, along: vec3<f32>) -> Light {
    if world.sun_radius <= 0.0 || world.sun_towards.y <= 1e-3 || world.everywhere == 0u {
        return Light(0.0);
    }
    let halo = halo_at(at);
    let cosine = dot(along, world.sun_towards);
    let a = max((1.0 - halo.same) * (1.0 - halo.same) + 2.0 * halo.same * (1.0 - cosine), Light(1e-12));
    return (world.sun + heavens.aureole) * sun_passes(at) * fog_leaves(at, along) * halo.some
        * (1.0 - halo.same * halo.same) / (4.0 * PI * a * sqrt(a));
}

// How light from a direction of the Sun arrives at a place, by chance: from there, or turned by drops.
struct Arrives {
    along: vec3<f32>,
    light: Light,       // times this
    foggy: bool,        // with what fog leaves of it
}

fn through_drops(at: vec3<f32>, along: vec3<f32>, dice: vec2<f32>) -> Arrives {
    if !has_haze() || world.sun_towards.y <= 1e-3 {
        return Arrives(along, Light(1.0), false);
    }
    let halo = halo_at(at);
    let part = dot(halo.some, vec4(0.25));
    if dice.x >= part {
        return Arrives(along, (1.0 - halo.some) / (1.0 - part) * exp(-world.haze_soft * layer_depth(at, along, FAR)), true);
    }
    let turned = turned_a_little(along, dot(halo.same, vec4(0.25)), vec2(dice.x / part, dice.y));
    return Arrives(turned, halo.some / part * fog_leaves(at, turned), true);
}

// A direction around another one, by the lobe of Henyey and Greenstein.
fn turned_a_little(along: vec3<f32>, g: f32, dice: vec2<f32>) -> vec3<f32> {
    var cosine = 2.0 * dice.x - 1.0;
    if g > 1e-3 {
        let t = (1.0 - g * g) / (1.0 - g + 2.0 * g * dice.x);
        cosine = clamp((1.0 + g * g - t * t) / (2.0 * g), -1.0, 1.0);
    }
    let out = sqrt(max(1.0 - cosine * cosine, 0.0));
    let turn = 2.0 * PI * dice.y;
    return normalize(frame(along) * vec3(out * cos(turn), out * sin(turn), cosine));
}

// The same for a place in front of an eye that looks along `along`. Large drops send most light nearly straight on, and a
// direction of the Sun that happens to be the one of the eye would be a thousand times brighter than others. So half of
// those that drops have turned are chosen by where the eye would see most, and both count together (Veach 1997).
fn from_hazy_sun_ahead(at: vec3<f32>, along: vec3<f32>, dice: ptr<function, vec4<u32>>) -> Beam {
    let first = roll(dice);
    var beam = from_bright_sun(at, first.xy);
    if world.everywhere == 0u || world.sun_towards.y <= 1e-3 {
        return beam;
    }
    let halo = halo_at(at);
    let part = dot(halo.some, vec4(0.25));
    beam.foggy = true;
    if first.z >= part {
        beam.light *= (1.0 - halo.some) / (1.0 - part) * exp(-world.haze_soft * layer_depth(at, beam.along, FAR));
        return beam;
    }
    let g = dot(halo.same, vec4(0.25));
    let next = 2.0 * first.z / part;
    var towards: vec3<f32>;
    if next < 1.0 {
        towards = turned_a_little(beam.along, g, vec2(next, first.w));
    } else {
        towards = haze_turn(along, FULL, dice);
    }
    let by_drops = haze_lobe(dot(towards, beam.along), g, 0.0);
    beam.light *= halo.some / part * by_drops / max(0.5 * (by_drops + haze_sends(dot(towards, along), FULL)), 1e-20);
    beam.along = towards;
    beam.light *= fog_leaves(at, towards);
    return beam;
}

fn from_hazy_sun(at: vec3<f32>, dice: vec4<f32>) -> Beam {
    var beam = from_bright_sun(at, dice.xy);
    let arrives = through_drops(at, beam.along, dice.zw);
    beam.along = arrives.along;
    beam.light *= arrives.light;
    beam.foggy = arrives.foggy;
    return beam;
}

// Light from the sky without the aureole through all haze that is far away, and from that haze.
fn far_light(at: vec3<f32>, along: vec3<f32>, wide: f32) -> Light {
    let light = sky_seen(at, along, wide);
    if !has_haze() {
        return light;
    }
    return light * haze_lets(at, along, FAR, FULL) + mist_light(at, along);
}

// The light of the sky alone, for a ray that began in haze or was turned by it. The sky right around the Sun is so bright
// and so small that hardly any of them would hit it, and one that did would light its cell for hundreds of pictures. Haze
// turns light by more than this, so each sees the mean of 16 places on a square of 3°. With a larger one, too much light
// gets through windows in the Sun.
fn far_light_wide(at: vec3<f32>, along: vec3<f32>, dice: vec4<f32>) -> Light {
    return sky_around(along, dice.xy) * haze_lets(at, along, FAR, FULL);
}

// The same for an eye, with the light around the Sun. For all else that counts as light of the Sun.
// `ahead` is that of `Glow` for the way from there.
fn far_light_seen(at: vec3<f32>, along: vec3<f32>, wide: f32, ahead: Light) -> Light {
    let light = sky_seen_whole(at, along, wide);
    if !has_haze() {
        return light;
    }
    return (light + ahead * sky_light(along)) * haze_lets(at, along, FAR, FULL)
        + (1.0 + ahead) * (mist_light(at, along) + sun_ahead(at, along));
}

// In metres, so that walls at round numbers don't lie between two cells of any size.
const SHIFTED = vec3(0.3819660, 0.2763932, 0.4270510);

// How large cells in the air are at a place, as a power of two.
fn level_in_air(at: vec3<f32>, more: i32, smoke_counts: bool) -> i32 {
    let size = max(distance(at, live.eye) * live.coarse, 0.01);
    // Less than a tenth of the way between two drops, or cells would mix up light from above and below. Far away
    // there is more fog in front of them, and they can be larger.
    let mean = haze_mean();
    let dense = max(mean.x, 1e-6);
    let level = i32(ceil(log2(size)));
    var longest = i32(floor(log2(0.1 / dense * exp(min(0.5 * mean.x * distance(at, live.eye), 20.0)))));
    if smoke_counts && has_smoke() {
        let place = into_smoke(at);
        if all(place >= vec3(0.0)) && all(place <= world.smoke_cells) {
            // Thick smoke is like a surface, and its cells don't have to be smaller than those of one.
            longest = max(min(longest, i32(floor(log2(0.1 / (mean.x + mean.y * world.smoke_most + 1e-6))))), level);
        }
    }
    return clamp(min(level + more, longest), -60, 60);
}

// A cell in the air for a place. `turn` is 0 or 1: a wall can go through a cell, and then each side has
// its own. Large cells are made of whole smaller ones, and a place gets the largest one that isn't too large for its own
// middle. So all places in a cell belong to it. If each place chose by its own distance, then where larger ones begin,
// some would have too little light, because others get a part of it.
fn where_in_air(at: vec3<f32>, kind: u32, turn: u32, larger: i32) -> Where {
    let more = AIR_LARGER + larger - select(0, WIDE_LARGER_IN_AIR, (kind & (FINE | WIDE)) == FINE);
    // From one place in a cell to another, that changes by one at most, but for smoke.
    var level = level_in_air(at, more, false) + 66;
    var place: vec3<f32>;
    var low: vec3<f32>;
    for (var i = 0u; i < 16u; i++) {
        place = (at + SHIFTED) / size_of(u32(level));
        low = floor(place);
        if level_in_air((low + 0.5) * size_of(u32(level)) - SHIFTED, more, true) + 64 >= level {
            break;
        }
        level--;
    }
    let part = vec3<u32>(clamp((place - low) * 1024.0, vec3(0.0), vec3(1023.0)));
    return Where(vec3<i32>(low), u32(level) | turn << 8u | kind | AIR, NONE,
        0x80000000u | part.x | part.y << 10u | part.z << 20u);
}

// The place in a cell from which it was asked for first.
fn anchor_of(c: u32) -> vec3<f32> {
    let bits = notes[c].anchor;
    let part = (vec3<f32>(vec3(bits, bits >> 10u, bits >> 20u) & vec3(1023u)) + 0.5) / 1024.0;
    let size = size_of(notes[c].code);
    return (vec3<f32>(notes[c].at) + part) * size - select(GRID * size, SHIFTED, is_in_air(notes[c].code));
}

fn sees(from_there: vec3<f32>, to: vec3<f32>) -> bool {
    let way = to - from_there;
    let far = length(way);
    return far < 1e-5 || !anything_met_of(ALL_KINDS, from_there, way / far, 0.0, far);
}

// Whether something is in a cell, so that not all of it belongs together. In its first picture, nobody
// knows.
const IS_CUT = 0x40000000u;

fn is_cut(c: u32) -> bool {
    return (notes[c].anchor & IS_CUT) != 0u;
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

// Most of the air gets hardly any light that glass and mirrors bring together. So there are only cells for it where some
// asked for them in one of so many pictures: see `ASKS`. In the air, `lines` is the last picture when it did.
const DARK_FOR = 64u;

fn may_be_bent(c: u32) -> bool {
    return live.caustics != 0u && c != NONE && cells[c].lines != 0u && live.frame - cells[c].lines < DARK_FOR;
}

// The place of a cell in the air. While cells get made, another thread may not have written it yet, so only the steps
// after that can ask.
fn air_of(c: u32) -> Where {
    return Where(notes[c].at, notes[c].code, NONE, 0x80000000u);
}

// That of the large cell for that light at the same place.
fn bent_place(plain: Where) -> Where {
    return Where(plain.at, plain.code | FINE | WIDE, NONE, 0x80000000u);
}

// The other way around.
fn plain_place(bent: Where) -> Where {
    return Where(bent.at, bent.code & ~(FINE | WIDE), NONE, 0x80000000u);
}

// The cell of a place in the air, which gets made if there is none. Then another one up to a whole cell away, if nothing is
// between them. So no edges show, and no cell on its own: a single ray that finds a red window full of sunlight makes its
// cell red for a hundred pictures. From even further away, too much light would get to dark places. In one loop, because each
// call with a ray in it is as long as all of it for the drivers. `place` is that of the cell.
fn touch_air(at: vec3<f32>, kind: u32, dice: vec3<f32>, place: ptr<function, Where>) -> u32 {
    var own = NONE;
    var is_found = false;
    for (var i = 0u; i < 3u; i++) {
        if i == 1u && is_found {
            continue;
        }
        var there = where_in_air(at, kind, min(i, 1u), 0);
        var c: u32;
        if i == 2u {
            there = where_in_air(at + (2.0 * dice - 1.0) * size_of((*place).code), kind, 0u, 0);
            c = seek(there);
            if c == NONE || c == own || notes[c].frames == 0.0 {
                break;
            }
        } else {
            c = touch(there, 16u);
            if c == NONE {
                break;
            }
            if own == NONE {
                own = c;
                *place = there;
            }
        }
        let is_mine = (!is_cut(c) && (i < 2u || !is_cut(own))) || sees(at, anchor_of(c));
        if is_mine {
            own = c;
            *place = there;
            if i == 2u {
                _ = touch(there, 16u);
            }
            is_found = true;
        }
    }
    return own;
}

// Where the light of a cell in the air comes from, as means over all of it, which stay right with few rays: the
// direction, its products xx - 1/3, yy - 1/3, xy, yz and zx, and `Cubes`. Under a sky, the third order says how sharply
// it ends at the ground. Without it, fog just above the horizon would be a tenth too dark.
struct From {
    first: vec3<f32>,
    same: vec2<f32>,
    mixed: vec3<f32>,
    cubes: Cubes,
}

// The seven harmonics of the third order in a direction, without their weights.
struct Cubes {
    a: vec4<f32>,
    b: vec3<f32>,
}

fn cubes_of(v: vec3<f32>) -> Cubes {
    let q = v * v;
    let z = 5.0 * q.z - 1.0;
    return Cubes(
        vec4(v.y * (3.0 * q.x - q.y), v.x * v.y * v.z, v.y * z, v.z * (z - 2.0)),
        vec3(v.x * z, v.z * (q.x - q.y), v.x * (q.x - 3.0 * q.y)),
    );
}

// What the haze sends along `-along` of such light, for each band.
fn turned_there(along: vec3<f32>, around: From, shares: u32) -> Light {
    // Haze can take away one colour more than another, and then less of it comes from the side.
    let by_band = unpack4x8snorm(shares);
    let mean = dot(by_band, vec4(0.25));
    let share = select(Light(1.0), clamp(by_band / mean, Light(0.0), Light(2.5)), mean > 0.1);
    let main = axis_of(around);
    // From the fourth order on, it goes on like a lobe after the two before. Then the light of windows is right, that of
    // the Sun after one turn or more, and that of a wide sky, which has hardly any more.
    let second = max(1.5 * squared(main, around), 0.0);
    let third = clamp(cubed(main, around), 0.0, second);
    let falls = min(third / max(second, 1e-4), 0.98);
    var orders = dot(haze_means() * vec3(3.0, 5.0, 7.0),
        vec3(dot(along, around.first), 1.5 * squared(along, around), cubed(along, around)));
    if falls > 0.03 {
        orders += third / (falls * falls * falls) * haze_sends_rest(dot(along, main), falls);
    }
    return max(1.0 + share * orders, Light(0.0)) * (0.25 / PI);
}

// Around which direction the finer orders of such light lie. Its mean direction isn't that: in a layer of fog, more light
// comes from above than from the side, but the brightest part of it is still close to the Sun. This is one step from there
// to where the second order is largest, and one for the third.
fn axis_of(around: From) -> vec3<f32> {
    let v = around.first / max(length(around.first), 1e-6);
    let q = v * v;
    let own = around.same;
    let m = around.mixed;
    let second = vec3(dot(vec3(own.x, m.x, m.z), v), dot(vec3(m.x, own.y, m.y), v), dot(vec3(m.z, m.y, -own.x - own.y), v)) + v / 3.0;
    // How that of `cubed` changes with the direction.
    let a = around.cubes.a * vec4(0.625, 15.0, 0.375, 0.25);
    let b = around.cubes.b * vec3(0.375, 3.75, 0.625);
    let third = a.x * vec3(6.0 * v.x * v.y, 3.0 * (q.x - q.y), 0.0)
        + a.y * v.yxx * v.zzy
        + a.z * vec3(-2.0 * v.x * v.y, 4.0 * q.z - q.x - 3.0 * q.y, 8.0 * v.y * v.z)
        + a.w * vec3(-6.0 * v.x * v.z, -6.0 * v.y * v.z, 6.0 * q.z - 3.0 * (q.x + q.y))
        + b.x * vec3(4.0 * q.z - 3.0 * q.x - q.y, -2.0 * v.x * v.y, 8.0 * v.x * v.z)
        + b.y * vec3(2.0 * v.x * v.z, -2.0 * v.y * v.z, q.x - q.y)
        + b.z * vec3(3.0 * (q.x - q.y), -6.0 * v.x * v.y, 0.0);
    let both = second / max(length(second), 1e-6) + third / max(length(third), 1e-6);
    return both / max(length(both), 1e-6);
}

// The mean of cosine² - 1/3 to a direction.
fn squared(along: vec3<f32>, around: From) -> f32 {
    let own = around.same;
    return dot(along * along, vec3(own, -own.x - own.y)) + 2.0 * dot(along * along.yzx, around.mixed);
}

// That of the third polynomial of Legendre.
fn cubed(along: vec3<f32>, around: From) -> f32 {
    let there = cubes_of(along);
    return dot(there.a * vec4(0.625, 15.0, 0.375, 0.25), around.cubes.a)
        + dot(there.b * vec3(0.375, 3.75, 0.625), around.cubes.b);
}

fn from_of(bits: vec4<u32>, more: vec4<u32>) -> From {
    let a = unpack2x16float(bits.x);
    let b = unpack2x16float(bits.y);
    let c = unpack2x16float(bits.z);
    return From(vec3(a, b.x), vec2(b.y, c.x), vec3(c.y, unpack2x16float(bits.w)),
        Cubes(vec4(unpack2x16float(more.x), unpack2x16float(more.y)), vec3(unpack2x16float(more.z), unpack2x16float(more.w).x)));
}

// For light that photons brought to a cell, which is about the same all around its main direction.
fn turned_photons(c: u32, along: vec3<f32>) -> f32 {
    let sum = notes[c].towards;
    let long = length(sum);
    if long <= 0.0 {
        return 0.25 / PI;
    }
    let brought = max(notes[c].brought, 1e-20);
    let first = min(long / brought, 1.0);
    let second = clamp(notes[c].orders.x / brought, first * first, first);
    let third = clamp(notes[c].orders.y / brought, 0.0, second);
    let falls = min(third / max(second, 1e-4), 0.98);
    let cosine = dot(along, sum) / long;
    let c2 = cosine * cosine;
    var orders = dot(haze_means(), vec3(3.0 * cosine * first, (7.5 * c2 - 2.5) * second, (17.5 * c2 - 10.5) * cosine * third));
    if falls > 0.03 {
        orders += third / (falls * falls * falls) * haze_sends_rest(cosine, falls);
    }
    return max(1.0 + orders, 0.0) * (0.25 / PI);
}

// For light of the sky in a cell.
fn turned_sky(c: u32, along: vec3<f32>) -> Light {
    return turned_there(along, from_of(notes[c].sky_from, notes[c].sky_shown), notes[c].shares);
}

// For all light of a cell on a ray that haze has turned, as the last picture knew it.
fn turned_all(c: u32, along: vec3<f32>) -> Light {
    if c == NONE || notes[c].frames == 0.0 {
        return Light(0.25 / PI);
    }
    let photons = light_at_rest(c) + notes[c].quick;
    let sky = notes[c].sky / max(notes[c].rays, 1.0);
    return (photons * turned_photons(c, along) + sky * turned_sky(c, along) + 1e-20 * 0.25 / PI)
        / (photons + sky + 1e-20);
}

// Add light of the sky from a direction to what a cell knows about where it comes from.
fn add_from(note: ptr<function, Note>, along: vec3<f32>, light: Light, dice: vec4<f32>) {
    (*note).sky += light;
    let all = all_of(light) / max(all_of((*note).sky), 1e-20);
    let old = from_of((*note).sky_from, (*note).sky_shown);
    let first = mix(old.first, along, all);
    let same = mix(old.same, along.xy * along.xy - 1.0 / 3.0, all);
    let mixed = mix(old.mixed, along * along.yzx, all);
    (*note).sky_from = vec4(pack2x16float(first.xy), pack2x16float(vec2(first.z, same.x)),
        pack2x16float(vec2(same.y, mixed.x)), pack2x16float(mixed.yz));
    let there = cubes_of(along);
    let a = mix(old.cubes.a, there.a, all);
    let b = mix(old.cubes.b, there.b, all);
    (*note).sky_shown = vec4(pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(vec2(b.z, 0.0)));
    // Rounded up or down by chance, or small steps would get lost.
    let ahead = dot(along, first) / max(length(first), 1e-6);
    let shares = mix(unpack4x8snorm((*note).shares), Light(ahead), light / max((*note).sky, Light(1e-20)));
    (*note).shares = pack4x8snorm((floor(shares * 127.0 + dice)) / 127.0);
}

// The part of the light of photons that a cell in the air shows. A new one that a single photon has found would have the
// colour of that one, and coloured clouds would come and go in the light of a stained window. So as long as there are
// few, the heaviest counts for no more than nobody would notice.
fn believed_in_air(c: u32, turned: f32) -> f32 {
    let note = &notes[c];
    let all = max(all_of((*note).light + (*note).quick * (*note).area), 1e-20);
    let heaviest = (*note).heaviest;
    let equal = min(all / max(heaviest, 1e-20), (*note).hits);
    if equal >= TRUSTED {
        return 1.0;
    }
    let kept = max(smoothstep(1.0, TRUSTED, equal) * heaviest, NOT_NOTICED * live.white * (*note).area / max(turned, 1e-3));
    return 1.0 - saturate((heaviest - kept) / all);
}

// The same for the light that its rays found. One in thousands of them goes where nobody expects light, and then finds a window
// in the Sun: its cell was a lamp for a hundred pictures. So alone, it makes a metre of haze at most an eighth as bright as
// what looks white. Less would take too much light, because rays like that bring a part of all.
fn believed_rays(c: u32, turned: f32) -> f32 {
    let all = max(all_of(notes[c].sky), 1e-20);
    let heaviest = notes[c].heaviest_ray;
    let least = 4.0 * 0.125 * live.white * notes[c].rays / max(turned, 1e-3);
    let kept = max(smoothstep(1.0, TRUSTED, all / max(heaviest, 1e-20)) * heaviest, least);
    return 1.0 - saturate((heaviest - kept) / all);
}

// The light of a cell that haze sends along `-along`, for all haze on a metre together.
fn light_in_air(c: u32, along: vec3<f32>) -> Light {
    if c == NONE {
        return Light(0.0);
    }
    let turned = turned_photons(c, along);
    var light = (light_at_rest(c) + notes[c].quick) * turned * believed_in_air(c, turned);
    if notes[c].rays > 0.0 {
        let there = turned_sky(c, along);
        light += believed_rays(c, dot(there, vec4(0.25))) * notes[c].sky / notes[c].rays * there;
    }
    return light;
}

// The same for light that glass and mirrors bring together.
fn bent_light_in_air(fine: u32, wide: u32, along: vec3<f32>) -> Light {
    let share = small_share(fine, wide);
    var light = Light(0.0);
    if any(share > vec3(0.0)) && fine != NONE {
        light += (share.x * sharp(fine, wide) * light_at_rest(fine) + share.z * notes[fine].quick)
            * turned_photons(fine, along);
    }
    if any(share < vec3(1.0)) && wide != NONE {
        light += ((1.0 - share.x) * trust(wide) * light_at_rest(wide) + (1.0 - share.y) * notes[wide].quick)
            * turned_photons(wide, along);
    }
    return light;
}

// How much of the light from one direction haze sends to an eye, for each metre of a place with so much of it that is so
// deep in it. What isn't turned much on the way from there still counts. `before` is that of `Veil`. `come` is how much
// haze the light has gone through, in the same metres. Some was turned a little there, too, and so the lobe of what is
// turned a little here gets wider. Without that, the glow of a lamp 40 m away is a fifth too dark a few degrees from it.
// The number is fitted to a sum over all turns for drops of 15 µm: `glow_of_lamps` in `haze.rs`.
fn haze_to_eye(cosine: f32, much: vec2<f32>, depth: vec2<f32>, before: f32, come: f32) -> Light {
    let sends = world.haze * world.haze_keeps;
    let soft = world.haze_soft * world.haze_soft_keeps * both_lobes(cosine, world.haze_soft_lobes);
    // The difference between the lobes of all light and of the soft one. The second ones are the same.
    let wider = min(1.0 + 0.28 * dot(world.haze - world.haze_soft, vec4(0.25)) * come, 4.0);
    let all = 1.0 - world.haze_lobes.w;
    let rest = world.haze_lobes.w / world.haze_soft_lobes.w - world.haze_lobes.w;
    let less = wider * (1.0 - world.haze_lobes.x);
    let ahead = all * haze_lobe(cosine, 1.0 - less, 0.0) - rest * haze_lobe(cosine, 1.0 - less * all / rest, 0.0);
    let behind = exp(-world.haze_soft * depth.x);
    let straight = exp(-world.haze * depth.x - (world.haze - world.haze_soft) * before);
    let fog = much.x * (soft * behind + sends * max(ahead, 0.0) * straight);
    if !HAS_SMOKE {
        return fog;
    }
    let turned = much.y * smoke_as().out * smoke_as().keeps * both_lobes(cosine, smoke_as().lobes);
    return (fog + turned * behind) * exp(-smoke_as().out * depth.y);
}

struct Place {
    far: f32,
    chance: f32,        // for a metre
    depth: vec2<f32>,
    much: vec2<f32>,
}

// A place on a ray through haze: more often where the light from there is brighter, if all places get the
// same. `part` is from 0 to 1.
fn haze_place(start: vec3<f32>, along: vec3<f32>, far: f32, part: f32) -> Place {
    let mean = haze_mean();
    let whole = dot(haze_depth(start, along, far), mean);
    if whole <= 0.0 {
        return Place();
    }
    let all = 1.0 - exp(-whole);
    // Thin haze is the same everywhere, and has no numbers left for the formula.
    let is_thin = whole < 1e-3;
    let depth = select(-log(1.0 - part * all), part * whole, is_thin);
    let there = haze_far(start, along, depth, mean);
    let chance = dot(there.much, mean) * select(exp(-depth) / all, 1.0 / whole, is_thin);
    return Place(clamp(there.far, 0.0, far), chance, there.depth, there.much);
}

// The mean over all bands of what fog and smoke take away on a metre.
fn haze_mean() -> vec2<f32> {
    return vec2(dot(world.haze_soft, vec4(0.25)), dot(smoke_as().out, vec4(0.25)));
}

// The guide for lamps at a place in the air.
fn guide_in_air(at: vec3<f32>) -> u32 {
    return guide_for(where_in_air(at, 0u, 0u, GUIDE_LARGER));
}

// Whether to follow a ray from the haze to a lamp or the Sun that brings the eye so much light if nothing is in its way.
// By day, nobody could see what a lamp sends. So of the rays that bring less than a part `TOO_DARK` of what looks white,
// only some count, and those bring just as much. Returns how many each stands for, or 0.
const TOO_DARK = 0.005;

fn stands_for(light: Light, dice: f32) -> f32 {
    let chance = max(max(light.x, light.y), max(light.z, light.w)) / (TOO_DARK * live.white);
    return select(0.0, 1.0 / min(chance, 1.0), dice < chance);
}

// Right next to a lamp, light is so strong that a ray which fog happens to turn there would be a flash. So where fog turns
// light much closer to its lamp than to the surface where it goes from there, photons bring it, with what glass and mirrors
// bring together. `turned_after` is how far it went before, and `gone` after that.
const NEXT_TO_LAMP = 0.2;

fn is_near_lamp(turned_after: f32, gone: f32) -> bool {
    return turned_after > 0.0 && turned_after < NEXT_TO_LAMP * gone;
}

// A ray from a place in the haze goes to a random place on a lamp, and light gets stronger with the square of how close
// they are. A millimetre from the lamp, a single ray would bring thousands of times what looks white. So within this
// distance of a place that shines, the cells in the air know its straight light: all photons begin there.
fn beside_lamp(shiner: u32) -> f32 {
    return BESIDE * sqrt(shiners[shiner].area);
}
const BESIDE = 1.0;

// Light that comes straight from lamps and the Sun to a place in the haze where it turns a ray along `along`, times `left`:
// the part of it that gets to the eye. The ray came from a surface so far away that gets the rest from photons, or 0.
fn straight_in_air(at: vec3<f32>, along: vec3<f32>, gone: f32, left: Light, dice: ptr<function, vec4<u32>>) -> Light {
    var light = Light(0.0);
    for (var from_there = 0u; from_there < 2u; from_there++) {
        var beam: Beam;
        let turn = roll(dice);
        if from_there == 0u && world.shiners > 0u {
            // One that the guide knows. To choose among four made no picture less noisy.
            let first = roll(dice);
            let second = roll(dice);
            let chosen = choose_shiner(guide_in_air(at), vec2(turn.x, first.x));
            if chosen.shiner == NONE {
                continue;
            }
            beam = from_shiner(chosen.shiner, chosen.chance, at, vec2(first.w, second.x), second.yz);
            if beam.chance <= 0.0 || beam.distance < beside_lamp(chosen.shiner) || is_near_lamp(beam.distance, gone) {
                continue;
            }
        } else if from_there == 1u && world.sun_radius > 0.0 {
            beam = from_hazy_sun(at, roll(dice));
        } else {
            continue;
        }
        let much = left * beam.light * haze_sends(dot(along, beam.along), SOFT);
        let counts = stands_for(much, turn.y);
        if counts > 0.0 {
            light += counts * much * lets_through(at, beam.along, 0.0, IN_AIR, beam, SOFT);
        }
    }
    return light + left * fire_in_air(at, along, dice);
}

// The same for the light of a fire.
fn fire_in_air(at: vec3<f32>, along: vec3<f32>, dice: ptr<function, vec4<u32>>) -> Light {
    if !has_fire() {
        return Light(0.0);
    }
    let beam = from_fire(at, roll(dice));
    if beam.chance <= 0.0 {
        return Light(0.0);
    }
    return haze_sends(dot(along, beam.along), SOFT) * beam.light
        * fire_seen(at, beam.along, 0.0, IN_AIR, beam.along, SOFT);
}
