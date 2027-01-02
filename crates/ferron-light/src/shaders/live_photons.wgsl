// Photons from the lamps and the Sun. Each brings some lumens to every cell on its way that a pixel
// wants. Bins of directions and places that were useful before send more of them, each with less light,
// so that the sum stays right (as in Jensen 1995, but the other way round).

fn high_product(a: u32, b: u32) -> u32 {
    let al = a & 0xffffu;
    let ah = a >> 16u;
    let bl = b & 0xffffu;
    let bh = b >> 16u;
    let middle = ah * bl + (al * bl >> 16u);
    let other = al * bh + (middle & 0xffffu);
    return ah * bh + (middle >> 16u) + (other >> 16u);
}

struct Photon {
    start: vec3<f32>,
    along: vec3<f32>,
    light: Light,           // lumens, before the chance of its bin
    thing: u32,             // that it comes from, NONE for the Sun, or FROM_FIRE
    // Parts of the light that lamps at rest have now, that others have, and that the first ones had.
    now: Light,
    quick: Light,
    was: Light,
    moved: bool,            // whether something that moves has turned it
    alike: f32,             // how many land together because glass has parted the colours of one
}

fn set_parts(photon: ptr<function, Photon>, now: Light, was: Light, quick: u32) {
    let is_quick = (quick & 1u) != 0u;
    (*photon).now = select(now, Light(0.0), is_quick);
    (*photon).quick = select(Light(0.0), now, is_quick);
    (*photon).was = select(was, Light(0.0), (quick & 2u) != 0u);
}

const FROM_FIRE = NONE - 1u;
const SHINER_BINS = 64u;
const SUN_SIDE = 64u;
const SUN_BINS = 16384u;
const FIRE_BINS = 64u;

fn off_lamp(lamp: Lamp, across: vec2<f32>, normal: vec3<f32>) -> vec3<f32> {
    let at = lamp.corner + across.x * lamp.side + across.y * lamp.other;
    return off(at, normal, skin_of(at, normal, lamp.corner, lamp.side, lamp.other, lamp.corner));
}

fn photon_from(bin: u32, dice: ptr<function, vec4<u32>>) -> Photon {
    var photon: Photon;
    let row = shiners[bin / SHINER_BINS];
    photon.thing = row.thing;
    set_parts(&photon, row.now, row.was, row.quick);
    let sub = bin % SHINER_BINS;
    let first = roll(dice);
    let uv = (vec2(f32(sub % 8u), f32(sub / 8u)) + first.xy) / 8.0;
    let matter = matters[things[row.thing].matter];
    let is_thin = matter.thin == 1u;
    let sides = select(1.0, 2.0, is_thin);
    if row.one_way == 1u {
        // Bins of the angle to the front, with the chance of its brightness.
        let second = roll(dice);
        let lamp = lamps[any_lamp(row, first.zw)];
        let across = on_triangle(second.xy);
        let cosine = pow(max(1.0 - uv.x, 1e-7), 1.0 / (matter.beam + 2.0));
        let out = sqrt(max(1.0 - cosine * cosine, 0.0));
        let turn = 2.0 * PI * uv.y;
        let normal = lamp.normal * select(1.0, -1.0, is_thin && second.z < 0.5);
        photon.along = frame(normal) * vec3(out * cos(turn), out * sin(turn), cosine);
        photon.start = off_lamp(lamp, across, normal);
        photon.light = lamp_glow(row.most, lamp, across, 1.0) * (row.area * sides * 2.0 * PI / (matter.beam + 2.0));
        return photon;
    }
    // Bins of directions in the world. Of a few places, one that faces there is more likely.
    photon.along = sky_direction(uv);
    var sum = 0.0;
    const TRIES = 4u;
    for (var i = 0u; i < TRIES; i++) {
        let next = roll(dice);
        let more = roll(dice);
        let lamp = lamps[any_lamp(row, next.xy)];
        var cosine = dot(lamp.normal, photon.along);
        var normal = lamp.normal;
        if is_thin && cosine < 0.0 {
            normal = -normal;
            cosine = -cosine;
        }
        let much = pow(max(cosine, 0.0), matter.beam + 1.0);
        sum += much;
        if much > 0.0 && more.x * sum < much {
            let across = on_triangle(next.zw);
            photon.start = off_lamp(lamp, across, normal);
            photon.light = lamp_glow(row.most, lamp, across, 1.0);
        }
    }
    photon.light *= sum / f32(TRIES) * 4.0 * PI * row.area;
    return photon;
}

// The Sun shines on four grids of bins around the eye with squares of 1/8, 1, 8 and 64 metres. Each
// square keeps its place while the eye moves.
fn from_the_sun(bin: u32, dice: ptr<function, vec4<u32>>) -> Photon {
    var photon: Photon;
    photon.thing = NONE;
    let first = roll(dice);
    let grid = bin / (SUN_SIDE * SUN_SIDE);
    let size = exp2(3.0 * f32(grid) - 3.0);
    let own = vec2<i32>(vec2(bin % SUN_SIDE, bin / SUN_SIDE % SUN_SIDE));
    let side = i32(SUN_SIDE);
    let eye = vec2(dot(live.eye, live.sun_right), dot(live.eye, live.sun_up));
    let low = vec2<i32>(floor(eye / size)) - side / 2;
    // The square with this number that is in reach.
    let square_at = low + (((own - low) % side) + side) % side;
    let at = (vec2<f32>(square_at) + first.xy) * size;
    if grid > 0u {
        // A finer grid has this place already.
        let finer = floor(at / (size / 8.0)) - floor(eye / (size / 8.0)) + f32(side / 2);
        if all(finer >= vec2(0.0)) && all(finer < vec2(f32(side))) {
            return photon;
        }
    }
    let middle = vec2(dot(live.middle, live.sun_right), dot(live.middle, live.sun_up));
    if distance(at, middle) > live.radius {
        return photon;
    }
    // The bins belong to places as far away as the eye. The Sun is not a point, so from the edge of the
    // world its light would spread over metres.
    let depth = dot(live.eye, world.sun_towards);
    let here = at.x * live.sun_right + at.y * live.sun_up + depth * world.sun_towards;
    let up = dot(live.middle, world.sun_towards) + live.radius - depth;
    let beam = from_bright_sun(here, first.zw);
    photon.along = -beam.along;
    photon.start = here + max(up, 0.0) * beam.along;
    // The middle of the disc, its rim and the light around it don't have the same colour.
    photon.light = live.sun_most * (size * size) * beam.light / max(world.sun + heavens.aureole, Light(1e-20));
    if has_haze() {
        // Drops turn some of the light so much that it comes from the side.
        let arrives = through_drops(here, beam.along, roll(dice).xy);
        photon.along = -arrives.along;
        let out = way_out(here, arrives.along);
        photon.start = here + out * arrives.along;
        photon.light *= arrives.light * max(dot(arrives.along, world.sun_towards), 0.0);
        var before = haze_depth(photon.start, arrives.along, FAR);
        if arrives.foggy {
            // Fog takes its part of the photon again on the way from the start to here.
            let again = min(layer_depth(here, arrives.along, out), layer_depth(here, world.sun_towards, FAR));
            photon.light *= exp(world.haze_soft * again);
            before.x = 0.0;
        }
        photon.light *= left_behind(before, SOFT);
    }
    set_parts(&photon, live.sun_now, live.sun_was, live.sun_quick);
    return photon;
}

// Hot smoke shines the same into all directions. What of its own light it takes back is on the way of the photon.
fn from_the_fire(bin: u32, dice: ptr<function, vec4<u32>>) -> Photon {
    var photon: Photon;
    photon.thing = FROM_FIRE;
    if !has_fire() {
        return photon;
    }
    let first = roll(dice);
    photon.start = any_fire(roll(dice));
    photon.along = sky_direction((vec2(f32(bin % 8u), f32(bin / 8u)) + first.xy) / 8.0);
    // All places have the same chance for each lumen, and their own colour.
    let cell = textureSampleLevel(smoke, smooth_table, into_smoke(photon.start) / world.smoke_cells, 1.0);
    if cell.y > 0.0 {
        photon.light = 4.0 * PI * fire[0] * world.smoke_volume / cell.y * shine_of_smoke(cell);
    }
    set_parts(&photon, Light(1.0), Light(live.fire_was), live.fire_quick);
    return photon;
}

// Lumens as whole numbers, rounded up or down by chance.
fn steps_of(light: Light, unit: f32, dice: ptr<function, vec4<u32>>) -> vec4<u32> {
    return vec4<u32>(min(light / unit, vec4(1e9)) + roll(dice));
}

// The last cells that the photon has lit on its way, and how many lumens it brought to each. Between the folds of a curtain it
// meets the same one twice or more, and for that cell it's still only one photon.
var<private> lit: array<u32, 4>;
var<private> lit_by: array<f32, 4>;
var<private> lit_count: u32;

// All that the photon has brought to a cell, with this.
fn with_before(c: u32, light: f32) -> f32 {
    for (var i = 0u; i < min(lit_count, 4u); i++) {
        if lit[i] == c {
            lit_by[i] += light;
            return lit_by[i];
        }
    }
    lit[lit_count % 4u] = c;
    lit_by[lit_count % 4u] = light;
    lit_count += 1u;
    return light;
}

// Add the light of a photon to a cell. Returns how much it was worth there.
fn land(c: u32, light: Light, from_air: bool, photon: Photon, dice: ptr<function, vec4<u32>>) -> f32 {
    let wants = atomicLoad(&cells[c].wants);
    if wants == 0u {
        return 0.0;
    }
    let unit = unit_of(c);
    atomicAdd(&catches[c].hits, 1u);
    if photon.moved {
        atomicOr(&catches[c].hits, FROM_MOVING);
    }
    // Whole numbers that belong to floats above 0 are in the same order.
    var all = photon.alike * all_of(light * (photon.now + photon.quick));
    if !from_air {
        all = with_before(c, all);
    }
    atomicMax(&catches[c].heaviest, bitcast<u32>(all));
    if any(photon.now > vec4(0.0)) {
        let steps = steps_of(light * photon.now, unit, dice);
        for (var i = 0u; i < 4u; i++) {
            if steps[i] > 0u { atomicAdd(&catches[c].light[i], steps[i]); }
        }
    }
    if any(photon.quick > vec4(0.0)) {
        let steps = steps_of(light * photon.quick, unit, dice);
        for (var i = 0u; i < 4u; i++) {
            if steps[i] > 0u { atomicAdd(&catches[c].quick[i], steps[i]); }
        }
    }
    if (live.cut & LAMPS_CHANGED) == 0u {
        if photon.thing == NONE && any(photon.now > vec4(0.0)) {
            let all = steps_of(Light(all_of(light * photon.now)), unit, dice).x;
            if all > 0u { atomicAdd(&catches[c].was[0], all); }
        }
    } else if any(photon.was > vec4(0.0)) {
        let steps = steps_of(light * photon.was, unit, dice);
        for (var i = 0u; i < 4u; i++) {
            if steps[i] > 0u { atomicAdd(&catches[c].was[i], steps[i]); }
        }
    }
    return worth_for(c, wants, light * (photon.now + photon.quick));
}

// How much the light of a photon is worth to a cell, compared with what that gets in a picture.
fn worth_for(c: u32, wants: u32, light: Light) -> f32 {
    let usual = catches[c].usual;
    let much = select(1.0, min(bright(light) / usual, 64.0), usual > 0.0);
    return min(f32(wants), 1000.0) * much * much;
}

// The same for cells that learn where it comes from, too.
fn land_from(c: u32, light: Light, from_there: vec3<f32>, from_air: bool, was_rough: bool, photon: Photon,
    dice: ptr<function, vec4<u32>>) -> f32 {
    if c == NONE {
        return 0.0;
    }
    let useful = land(c, light, from_air, photon, dice);
    if useful > 0.0 {
        let much = min(all_of(light * (photon.now + photon.quick)) / unit_of(c), 1e9);
        let turn = roll(dice);
        if was_rough {
            atomicAdd(&catches[c].orders[0], i32(floor(much + turn.x)));
            return useful;
        }
        let steps = vec3<i32>(floor(from_there * much + turn.xyz));
        for (var i = 0u; i < 3u; i++) {
            if steps[i] != 0 { atomicAdd(&catches[c].towards[i], steps[i]); }
        }
        if from_air {
            let main = unpack4x8snorm(cells[c].mean).xyz;
            let cosine = select(1.0, dot(from_there, normalize(main)), any(main != vec3(0.0)));
            let c2 = cosine * cosine;
            let orders = vec2<i32>(floor(vec2(1.5 * c2 - 0.5, (2.5 * c2 - 1.5) * cosine) * much + roll(dice).xy));
            for (var i = 0u; i < 2u; i++) {
                if orders[i] != 0 { atomicAdd(&catches[c].orders[i], orders[i]); }
            }
        }
    }
    return useful;
}

// The same on a surface, where other cells get a share of light that is far more than this one is used to.
fn land_at(c: u32, light: Light, from_there: vec3<f32>, spot: Spot, kind: u32, photon: Photon, dice: ptr<function, vec4<u32>>)
    -> f32 {
    if c == NONE {
        return 0.0;
    }
    let lumens = all_of(light * (photon.now + photon.quick));
    if !is_heavy(c, lumens, false) {
        return land_from(c, light, from_there, false, false, photon, dice);
    }
    for (var i = 0u; i < SHARES; i++) {
        let other = cell_for_share(c, i, lumens, false, spot, kind, roll(dice));
        land_from(other, light / f32(SHARES), from_there, false, false, photon, dice);
    }
    return worth_for(c, atomicLoad(&cells[c].wants), light * (photon.now + photon.quick));
}

const SOME_BESIDE = 0.25;

// Bring light to the cells in the air on the way of a photon through haze. All sizes of cells are equally
// likely, so places near the eye are closer to each other. This estimates how much light there is by the
// length of its way (Jensen and Christensen 1998 count photons that are turned instead).
fn light_the_air(start: vec3<f32>, along: vec3<f32>, far: f32, gone: f32, left: Light, bent: bool, turned: bool,
    photon: Photon, dice: ptr<function, vec4<u32>>) -> f32 {
    let straight = !bent && !turned;
    if straight && (photon.thing == NONE || photon.thing == FROM_FIRE) {
        // Rays find that.
        return 0.0;
    }
    let part_with = way_of_haze(start, along, far);
    if part_with.y <= part_with.x {
        return 0.0;
    }
    var useful = 0.0;
    if straight {
        // Next to the lamp, no ray looks for its light.
        let low = max(part_with.x, 0.0);
        let long = min(beside_lamp(things[photon.thing].shiner) - gone, part_with.y) - low;
        // There are so many that it is enough if some do.
        let turn = roll(dice);
        if long > 0.0 && turn.y < SOME_BESIDE {
            let at_far = low + long * turn.x;
            useful += land_from(seek_air(start + at_far * along, 0u),
                left * haze_lets(start, along, at_far, SOFT) * long / SOME_BESIDE, -along, true, false, photon, dice);
        }
    }
    let to = live.eye - start;
    let middle = dot(to, along);
    let beside = max(length(to - middle * along), 0.5);
    let low = long_sine((part_with.x - middle) / beside);
    let high = long_sine((part_with.y - middle) / beside);
    // More on a long way, or on one close to the eye.
    let places = clamp(u32(ceil(1.5 * (high - low))), 1u, 4u);
    let turn = roll(dice).x;
    for (var i = 0u; i < places; i++) {
        let part = mix(low, high, (f32(i) + turn) / f32(places));
        let at_far = clamp(middle + beside * sinh(part), part_with.x, part_with.y);
        let at = start + at_far * along;
        // Metres that this place stands for.
        let long = beside * cosh(part) * (high - low) / f32(places);
        let light = left * haze_lets(start, along, at_far, SOFT) * long;
        if straight {
            let g = seek_guide(hash_of(where_in_air(at, 0u, 0u, GUIDE_LARGER)));
            if g != NONE {
                meet_lamp(g, photon.thing, bright(light * (photon.now + photon.quick)) / size_near(at), roll(dice).x);
            }
        } else {
            for (var j = 0u; j < 2u; j++) {
                var c = seek_air(at, j * FINE);
                var is_plain = turned;
                if c != NONE && !turned && j == 0u {
                    let all = light * (photon.now + photon.quick);
                    let share = share_there(c, all);
                    if roll(dice).x < min(ASKS * share, MOST_ASKS) {
                        cells[c].lines = live.frame;
                    }
                    let own = seek(bent_place(air_of(c)));
                    if own != NONE && atomicLoad(&cells[own].wants) != 0u {
                        c = own;
                    } else if share < max(1.0, BUMP * notes[c].frames) {
                        is_plain = true;
                    } else {
                        // It would be a bright spot. More of its kind bring less each.
                        useful += worth_for(c, atomicLoad(&cells[c].wants), all);
                        break;
                    }
                }
                useful += land_from(c, light, -along, true, false, photon, dice);
                if c == NONE || is_plain {
                    break;
                }
            }
        }
    }
    return useful / f32(places);
}

// How often light that glass and mirrors bring together asks for cells of its own in the air. Where it is one part in a
// hundred of all light, that happens three times in `DARK_FOR` pictures. Where it is much less, it goes to the usual
// cells: nobody could see its shape, and twice as many cells would take a tenth of all time.
const ASKS = 5.0;
// Where only a few photons come in so many pictures, they couldn't show any shape either.
const MOST_ASKS = 0.15;
// How much brighter a single photon may make a cell that isn't its own.
const BUMP = 0.05;

// The light of a photon over all that a cell in the air gets in a picture. What is too dark to see counts as more.
fn share_there(c: u32, light: Light) -> f32 {
    let all = max(bright(light_on(c)), 0.05 * live.white);
    return bright(light) / (extent_of(notes[c].code) * all);
}

fn size_near(at: vec3<f32>) -> f32 {
    return max(distance(at, live.eye) * live.coarse, 0.01);
}

// asinh, also exact for large numbers below 0.
fn long_sine(x: f32) -> f32 {
    let a = abs(x);
    return sign(x) * log(a + sqrt(a * a + 1.0));
}

// A photon on its way.
struct Trip {
    start: vec3<f32>,
    along: vec3<f32>,
    left: Light,
    inside: vec2<u32>,
    hue: u32,
    bent: bool,             // by a mirror or glass
    rough_before: bool,     // by shine that is SHARP or rougher
    dull_before: bool,      // by something else
    from_spot: bool,        // whether it comes straight from something next to its lamp: see `lights_up`
    steps: u32,             // so far, up to 15
    // How far it came straight from the lamp to where fog turned it, if that is the only thing that did, and how far it
    // has gone since then, or since the lamp.
    turned_after: f32,
    gone: f32,
    bright_first: f32,
    dice: vec4<u32>,
}

// The same in a list. Some photons go through glass for a long time, and others end soon. If each thread followed one
// from its start to its end, most of a graphics card would wait for the few long ones. So `photons` only follows them
// to the first thing, and the threads of `travel` take another one from the list whenever one has ended (Aila and
// Laine 2009). Those that still go on after a few more steps do so in the next picture.
struct Traveller {
    start: vec3<f32>,
    bin: u32,
    along: vec3<f32>,
    thing: u32,
    left: vec2<u32>,
    parts: vec2<u32>,       // `now` or `quick`
    was: vec2<u32>,
    inside: vec2<u32>,
    bright_first: f32,
    name: u32,
    is: u32,                // some of the following, steps from bit 4 on, hue from bit 8 on, and rolls from bit 16
    far: u32,               // `turned_after` and `gone`
}
const HAS_BENT = 1u;
const WAS_DULL = 2u;
const HAS_MOVED = 4u;
const IS_QUICK = 8u;
const WAS_ROUGH = 0x8000u;
const LEFT_SPOT = 0x80000000u;
const WHITE = 127u;         // no hue yet

// Two lists that take turns. One is for this picture, and the other one for those that go on in the next.
@group(2) @binding(23) var<storage, read_write> travellers: array<Traveller>;
// How many are in each, which one is for this picture, how many of a list have been taken, whether there are too many,
// and the share of the photons whose colours glass may not part, of 64.
@group(2) @binding(24) var<storage, read_write> travels: array<atomic<u32>, 6>;

const STEPS = 4u;           // of a photon from the list in each picture
const SHARED = 2u;          // photons for each thread of `travel`

fn first_dice(name: u32) -> vec4<u32> {
    return vec4(name, 77u, live.frame, live.seed << 16u);
}

// Returns whether a list has room for so many. The one for the next picture is that for this one as long as `photons`
// brings new ones, since `count_travellers` turns them around.
fn room_for(count: u32, first: ptr<function, u32>) -> bool {
    let list = 1u - (atomicLoad(&travels[2]) & 1u);
    let most = arrayLength(&travellers) / 2u;
    let place = atomicAdd(&travels[list], count);
    *first = list * most + place;
    if place + count <= most {
        return true;
    }
    for (var i = place; i < min(place + count, most); i++) {
        travellers[list * most + i] = Traveller();
    }
    return false;
}

fn as_traveller(trip: Trip, photon: Photon, bin: u32) -> Traveller {
    let is_quick = any(photon.quick > Light(0.0));
    let is = select(0u, HAS_BENT, trip.bent) | select(0u, WAS_DULL, trip.dull_before) | select(0u, HAS_MOVED, photon.moved)
        | select(0u, IS_QUICK, is_quick) | select(0u, WAS_ROUGH, trip.rough_before)
        | select(0u, LEFT_SPOT, trip.from_spot) | min(trip.steps, 15u) << 4u | min(trip.hue, WHITE) << 8u
        | (trip.dice.w - first_dice(0u).w & 0x7fffu) << 16u;
    return Traveller(trip.start, bin, trip.along, photon.thing, pack_light(trip.left),
        pack_light(select(photon.now, photon.quick, is_quick)), pack_light(photon.was), trip.inside, trip.bright_first,
        trip.dice.x, is, pack2x16float(min(vec2(trip.turned_after, trip.gone), vec2(65504.0))));
}

fn chance_to_go_on(left: Light, bright_first: f32, steps: u32) -> f32 {
    return min(max(max(left.x, left.y), max(left.z, left.w)) / bright_first * 1.5, select(1.0, 0.9, steps >= 15u));
}

// Follow a photon that leaves the ball around everything through the haze out there. Returns whether that turns it back.
fn comes_back(start: ptr<function, vec3<f32>>, along: ptr<function, vec3<f32>>, left: ptr<function, Light>,
    bright_first: f32, dice: ptr<function, vec4<u32>>) -> bool {
    var at = *start + way_out(*start, *along) * *along;
    for (var turned = 0u; turned < 64u; turned++) {
        // The way to the ball, if it is ahead.
        let to = at - live.middle;
        let b = dot(to, *along);
        let d = b * b - dot(to, to) + live.radius * live.radius;
        let back = select(FAR, max(-b - sqrt(max(d, 0.0)), 0.0), turned > 0u && d > 0.0 && b < 0.0);
        let far = meet_haze(at, *along, back, SOFT, left, roll(dice));
        if far < 0.0 {
            *start = at + (back + 1e-4 * live.radius) * *along;
            return back < FAR;
        }
        at += far * *along;
        *along = haze_turn(*along, SOFT, dice);
        let go_on = chance_to_go_on(*left, bright_first, turned);
        if roll(dice).x >= go_on {
            return false;
        }
        *left /= go_on;
    }
    return false;
}

fn beside_of(spot: Spot, along: vec3<f32>) -> vec3<f32> {
    return off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0), spot.skin);
}

// Light that something that moves has turned is somewhere else in the next picture, like that of a lamp that moves.
fn move_with(photon: ptr<function, Photon>, thing: u32) {
    if !(*photon).moved && moves(things[thing]) {
        (*photon).moved = true;
        (*photon).quick += (*photon).now;
        (*photon).now = Light(0.0);
        (*photon).was = Light(0.0);
    }
}

// Threads come in any order, so a full list would give another picture each time. Long before that, all photons go to
// their end at once, and fewer of them come apart.
fn is_crowded() -> bool {
    return atomicLoad(&travels[4]) != 0u;
}

fn may_part(name: u32) -> bool {
    return hash(vec4(name, 78u, live.frame, live.seed)).x >> 26u >= atomicLoad(&travels[5]);
}

// Whether a lamp makes what is so close to it so bright that a ray which finds that by chance would be a white dot. A guide
// that has just begun doesn't know such places yet, but photons do: most of them start there.
fn lights_up(thing: u32, far: f32) -> bool {
    const BRIGHT = 10.0; // times what looks white, on something grey
    let shiner = things[thing].shiner;
    return bright(shiners[shiner].light) > BRIGHT * live.white * 8.0 * PI * PI * far * far;
}

const TO_THE_FIRST = 0u;
const A_FEW_STEPS = 1u;
const TO_THE_END = 2u;

// Follow a photon to the first thing that it meets, or this one and then others from the list.
fn follow(first_trip: Trip, light: Photon, first_bin: u32, how_far: u32) {
    var trip = first_trip;
    var bin = first_bin;
    var bright_first = trip.bright_first;
    var photon = light;
    var start = trip.start;
    var along = trip.along;
    var left = trip.left;
    var inside = trip.inside;
    var hue = trip.hue;
    var bent = trip.bent;
    var rough_before = trip.rough_before;
    var dull_before = trip.dull_before;
    var from_spot = trip.from_spot;
    var steps = trip.steps;
    var turned_after = trip.turned_after;
    var gone = trip.gone;
    var dice = trip.dice;
    var useful = 0.0;
    var steps_now = 0u;
    var ended = false;
    let most_steps = select(STEPS, NONE, is_crowded());
    for (var round = 0u; round < ROUNDS; round++) {
        if !ended && (how_far == TO_THE_FIRST && steps_now > 0u || how_far == A_FEW_STEPS && steps_now >= most_steps) {
            var place = 0u;
            if room_for(1u, &place) {
                travellers[place] = as_traveller(
                    Trip(start, along, left, inside, hue, bent, rough_before, dull_before, from_spot, steps, turned_after,
                        gone, bright_first, dice),
                    photon, bin);
                ended = true;
            }
        }
        if ended {
            if useful > 0.0 {
                atomicAdd(&scores[bin], u32(min(useful, 1e5) * 64.0 + roll(&dice).x));
            }
            useful = 0.0;
            if how_far == TO_THE_FIRST || !take_next(&trip, &photon, &bin, how_far) {
                break;
            }
            bright_first = trip.bright_first;
            start = trip.start;
            along = trip.along;
            left = trip.left;
            inside = trip.inside;
            hue = trip.hue;
            bent = trip.bent;
            rough_before = trip.rough_before;
            dull_before = trip.dull_before;
            from_spot = trip.from_spot;
            steps = trip.steps;
            turned_after = trip.turned_after;
            gone = trip.gone;
            dice = trip.dice;
            steps_now = 0u;
            lit_count = 0u;
        }
        ended = true;
        steps += 1u;
        steps_now += 1u;
        photon.alike = select(1.0, 4.0, hue != NONE);
        // Pictures in full detail: over the way from the Sun, a ray that gets wider would see leaves as
        // sheets without holes.
        let spot = find(start, along, 0.0, 0.0);
        let hazy_way = way_in_haze(spot, inside, way_out(start, along));
        if hazy_way > 0.0 {
            var own = dice ^ vec4(0u, 0x5bd1u, 0u, 0u);
            useful += light_the_air(start, along, hazy_way, gone, left, bent, dull_before, photon, &own);
            var far = -1.0;
            if photon.thing == NONE && !bent && !dull_before {
                // Cells look for the light that haze turns straight from the Sun.
                left *= haze_lets(start, along, hazy_way, SOFT);
            } else {
                far = meet_haze(start, along, hazy_way, SOFT, &left, roll(&dice));
            }
            if far >= 0.0 {
                start += far * along;
                along = haze_turn(along, SOFT, &dice);
                from_spot = false;
                turned_after = select(gone + far, 0.0, bent || dull_before);
                gone = 0.0;
                dull_before = true;
                let go_on = chance_to_go_on(left, bright_first, steps);
                if roll(&dice).x < go_on {
                    left /= go_on;
                    ended = false;
                }
                continue;
            }
        }
        if spot.distance < 0.0 {
            // The table of the haze out there knows the light of the Sun already.
            if hazy_way > 0.0 && photon.thing != NONE && comes_back(&start, &along, &left, bright_first, &dice) {
                dull_before = true;
                ended = false;
            }
            continue;
        }
        left *= left_of(spot, inside);
        gone += spot.distance;
        let what = roll(&dice);
        if what.x < spot.clear * (1.0 - spot.metal) {
            move_with(&photon, spot.thing);
            let left_there = left;
            let hue_there = hue;
            let chosen = roll(&dice);
            let way = scatter_clear(spot, -along, &hue, PHOTON, 0.0, 0.0, chosen);
            if !(matters[spot.matter].thin == 1u && spot.rough < MIRROR && dot(way.along, along) > 0.9999) {
                bent = true;
                turned_after = 0.0;
                from_spot = false;
            }
            var first = 0u;
            if hue != hue_there && way.smooth_way && how_far != TO_THE_END && may_part(dice.x) && room_for(4u, &first) {
                // Where glass parts the colours, a photon goes on once for each of four hues, with the same dice, so
                // that they land next to each other.
                for (var i = 0u; i < 4u; i++) {
                    var own = (hue + 16u * i) % 64u;
                    let its_way = scatter_clear(spot, -along, &own, PHOTON, 0.0, 0.0, chosen);
                    let has = left_there * world.parts[own] * 0.25 * its_way.light;
                    let go_on = chance_to_go_on(has, bright_first, steps);
                    if what.w < go_on {
                        travellers[first + i] = as_traveller(Trip(beside_of(spot, its_way.along), its_way.along,
                            has / go_on, inside_after(spot, its_way.along, inside), own, bent, rough_before, dull_before, false, steps,
                            turned_after, gone, bright_first, dice), photon, bin);
                    } else {
                        travellers[first + i] = Traveller();
                    }
                }
                continue;
            }
            left *= way.light;
            along = way.along;
            inside = inside_after(spot, along, inside);
        } else {
            // Those that go through a surface with holes or glass in it miss here, so the others bring more.
            let look = look_of(spot, -along);
            let whole = left / (1.0 - spot.clear * (1.0 - spot.metal));
            let own_kind = kind_of(spot.front, inside);
            let c = seek_on(where_is(spot.thing, spot.at, spot.flat, own_kind, 0));
            useful += land_at(c, whole * taken(look), -along, spot, own_kind, photon, &dice);
            if !bent && !dull_before && photon.thing != NONE && photon.thing != FROM_FIRE {
                let g = guide_of(spot.thing, spot.at, spot.flat, spot.front);
                if g != NONE {
                    meet_lamp(g, photon.thing, bright(left * (photon.now + photon.quick)), roll(&dice).x);
                }
            } else if from_spot {
                let g = guide_of(spot.thing, spot.at, spot.flat, spot.front);
                if g != NONE {
                    // As much as if each pixel that sees this place had sent a ray there.
                    let to_eye = live.eye - spot.at;
                    let far = length(to_eye);
                    let pixels = abs(dot(spot.flat, to_eye)) / (far * far * far * live.spread * live.spread);
                    meet_spot(g, spot_name(spot.at, start), bright(left * (photon.now + photon.quick)) * pixels, roll(&dice).x);
                }
            }
            if live.caustics != 0u && (bent && !dull_before || photon.thing < FROM_FIRE && is_near_lamp(turned_after, gone)
                && turned_after >= beside_lamp(things[photon.thing].shiner)) {
                let kind = FINE | kind_of(spot.front, inside);
                let small = where_is(spot.thing, spot.at, spot.flat, kind, 0);
                let large = where_is(spot.thing, spot.at, spot.flat, kind | WIDE, 0);
                useful += land_from(seek(small), whole, -along, false, rough_before, photon, &dice);
                useful += land_from(seek(large), whole, -along, false, rough_before, photon, &dice);
            }
            let lobe = choose_lobe(look, roll(&dice));
            // Normals from pictures and between corners treat light on its way from a lamp otherwise
            // than light on its way to the eye (Veach 1997).
            let turn = abs(dot(along, spot.normal) * dot(lobe.along, spot.flat))
                / max(abs(dot(along, spot.flat) * dot(lobe.along, spot.normal)), 1e-4);
            left *= lobe.light * min(turn, 8.0);
            along = lobe.along;
            let even = is_even(look);
            from_spot = !lobe.shines && !dull_before && photon.thing < FROM_FIRE && lights_up(photon.thing, gone);
            if lobe.shines && !select(even.x, even.y, lobe.coat) {
                bent = true;
                rough_before |= !lobe.sharp;
            } else {
                dull_before = true;
            }
            turned_after = 0.0;
            move_with(&photon, spot.thing);
        }
        let go_on = chance_to_go_on(left, bright_first, steps);
        if what.w < go_on {
            left /= go_on;
            start = beside_of(spot, along);
            ended = false;
        }
    }
}

@compute @workgroup_size(64)
fn photons(@builtin(global_invocation_id) id: vec3<u32>) {
    let total = plan[live.bins];
    if id.x >= live.paths || total == 0u {
        return;
    }
    var dice = first_dice(id.x);
    dice.w += 1u;
    let drawn = high_product(hash(dice).x, total);
    var low = 0u;
    var high = live.bins;
    for (var round = 0u; round < 32u; round++) {
        if high - low <= 1u {
            break;
        }
        let middle = (low + high) / 2u;
        if plan[middle] <= drawn { low = middle; } else { high = middle; }
    }
    let chance = f32(plan[low + 1u] - plan[low]) / f32(total);
    var photon: Photon;
    if low < live.shiners * SHINER_BINS {
        // The bins of a lamp share its light, and those of the Sun have their own.
        photon = photon_from(low, &dice);
        photon.light /= f32(SHINER_BINS);
    } else if low < live.shiners * SHINER_BINS + SUN_BINS {
        photon = from_the_sun(low - live.shiners * SHINER_BINS, &dice);
    } else {
        photon = from_the_fire(low - live.shiners * SHINER_BINS - SUN_BINS, &dice);
        photon.light /= f32(FIRE_BINS);
    }
    var trip: Trip;
    trip.left = photon.light / (chance * f32(live.paths));
    trip.start = photon.start;
    trip.along = photon.along;
    trip.inside = IN_AIR;
    if photon.thing != NONE {
        trip.inside = clear_around(trip.start);
    }
    trip.bright_first = max(max(trip.left.x, trip.left.y), max(trip.left.z, trip.left.w));
    if trip.bright_first <= 0.0 {
        return;
    }
    trip.hue = NONE;
    trip.dice = dice;
    follow(trip, photon, low, TO_THE_FIRST);
}

// Take the next one of the list. Returns whether there was one.
fn take_next(trip: ptr<function, Trip>, photon: ptr<function, Photon>, bin: ptr<function, u32>, how_far: u32) -> bool {
    let list = (atomicLoad(&travels[2]) + select(0u, 1u, how_far == TO_THE_END)) & 1u;
    let most = arrayLength(&travellers) / 2u;
    let count = min(atomicLoad(&travels[list]), most);
    var number = count;
    for (var taken = 0u; taken < count; taken++) {
        number = atomicAdd(&travels[3], 1u);
        if number >= count || travellers[list * most + number].bright_first > 0.0 {
            break;
        }
        number = count;
    }
    if number >= count {
        return false;
    }
    let old = travellers[list * most + number];
    let is_quick = (old.is & IS_QUICK) != 0u;
    let parts = unpack_light(old.parts);
    (*photon).thing = old.thing;
    (*photon).now = select(parts, Light(0.0), is_quick);
    (*photon).quick = select(Light(0.0), parts, is_quick);
    (*photon).was = unpack_light(old.was);
    (*photon).moved = (old.is & HAS_MOVED) != 0u;
    let hue = old.is >> 8u & 127u;
    var dice = first_dice(old.name);
    dice.w += old.is >> 16u & 0x7fffu;
    let far = unpack2x16float(old.far);
    *bin = old.bin;
    *trip = Trip(old.start, old.along, unpack_light(old.left), old.inside, select(hue, NONE, hue == WHITE),
        (old.is & HAS_BENT) != 0u, (old.is & WAS_ROUGH) != 0u, (old.is & WAS_DULL) != 0u, (old.is & LEFT_SPOT) != 0u,
        old.is >> 4u & 15u,
        far.x, far.y, old.bright_first, dice);
    return true;
}

fn follow_those(how_far: u32) {
    var trip: Trip;
    var photon: Photon;
    var bin = 0u;
    if take_next(&trip, &photon, &bin, how_far) {
        follow(trip, photon, bin, how_far);
    }
}

@compute @workgroup_size(64)
fn travel() {
    follow_those(A_FEW_STEPS);
}

// When lamps change, photons of the last picture don't count anymore. So this follows those that would go on in the
// next one. They do so there as well, since each picture has to get all of the light.
@compute @workgroup_size(64)
fn arrive() {
    follow_those(TO_THE_END);
}

@group(2) @binding(12) var<storage, read_write> groups: array<u32>;

fn share_out(list: u32) {
    atomicStore(&travels[3], 0u);
    let count = min(atomicLoad(&travels[list]), arrayLength(&travellers) / 2u);
    groups[12] = (count + SHARED * 64u - 1u) / (SHARED * 64u);
    groups[13] = 1u;
    groups[14] = 1u;
}

// Work for `travel`, from the list that was for the next picture.
@compute @workgroup_size(1)
fn count_travellers() {
    let list = 1u - (atomicLoad(&travels[2]) & 1u);
    atomicStore(&travels[2], list);
    atomicStore(&travels[1u - list], 0u);
    share_out(list);
    let is_crowded = atomicLoad(&travels[list]) > arrayLength(&travellers) / 3u;
    atomicStore(&travels[4], select(0u, 1u, is_crowded));
    let whole = atomicLoad(&travels[5]);
    atomicStore(&travels[5], select(max(whole, 2u) - 2u, 32u + whole / 2u, is_crowded));
}

// Work for `arrive`.
@compute @workgroup_size(1)
fn count_late() {
    share_out(1u - (atomicLoad(&travels[2]) & 1u));
}
