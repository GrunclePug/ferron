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
    let beam = from_sun(here, first.zw);
    photon.along = -beam.along;
    photon.start = here + max(up, 0.0) * beam.along;
    photon.light = live.sun_most * (size * size * sun_passes(here));
    if has_haze() {
        // Drops turn some of the light so much that it comes from the side.
        let arrives = through_drops(here, beam.along, roll(dice).xy);
        photon.along = -arrives.along;
        photon.start = here + way_out(here, arrives.along) * arrives.along;
        photon.light *= arrives.light * max(dot(arrives.along, world.sun_towards), 0.0)
            * haze_lets(photon.start, arrives.along, FAR, SOFT);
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
fn steps_of(light: Light, dice: ptr<function, vec4<u32>>) -> vec4<u32> {
    return vec4<u32>(min(light / live.unit, vec4(1e9)) + roll(dice));
}

// Add the light of a photon to a cell. Returns how much it was worth there.
fn land(c: u32, light: Light, photon: Photon, dice: ptr<function, vec4<u32>>) -> f32 {
    let wants = atomicLoad(&cells[c].wants);
    if wants == 0u {
        return 0.0;
    }
    atomicAdd(&cells[c].hits, 1u);
    if photon.moved {
        atomicOr(&cells[c].hits, FROM_MOVING);
    }
    if any(photon.now > vec4(0.0)) {
        // Whole numbers that belong to floats above 0 are in the same order.
        atomicMax(&cells[c].heaviest, bitcast<u32>(all_of(light * photon.now)));
        let steps = steps_of(light * photon.now, dice);
        for (var i = 0u; i < 4u; i++) {
            if steps[i] > 0u { atomicAdd(&cells[c].light[i], steps[i]); }
        }
    }
    if any(photon.quick > vec4(0.0)) {
        let steps = steps_of(light * photon.quick, dice);
        for (var i = 0u; i < 4u; i++) {
            if steps[i] > 0u { atomicAdd(&cells[c].quick[i], steps[i]); }
        }
    }
    if (live.cut & LAMPS_CHANGED) != 0u && any(photon.was > vec4(0.0)) {
        let steps = steps_of(light * photon.was, dice);
        for (var i = 0u; i < 4u; i++) {
            if steps[i] > 0u { atomicAdd(&cells[c].was[i], steps[i]); }
        }
    }
    // Compared with what the cell gets in a picture.
    let usual = (bright(notes[c].light) + bright(notes[c].quick) * notes[c].area) / max(notes[c].frames, 0.001);
    let much = select(1.0, min(bright(light * (photon.now + photon.quick)) / usual, 64.0), usual > 0.0);
    return min(f32(wants), 1000.0) * much * much;
}

// The same for light that glass and mirrors bring together. The cell learns where it comes from, too.
fn land_from(c: u32, light: Light, from_there: vec3<f32>, photon: Photon, dice: ptr<function, vec4<u32>>) -> f32 {
    if c == NONE {
        return 0.0;
    }
    let useful = land(c, light, photon, dice);
    if useful > 0.0 {
        let much = min(all_of(light * (photon.now + photon.quick)) / live.unit, 1e9);
        let steps = vec3<i32>(floor(from_there * much + roll(dice).xyz));
        for (var i = 0u; i < 3u; i++) {
            if steps[i] != 0 { atomicAdd(&cells[c].towards[i], steps[i]); }
        }
    }
    return useful;
}

// Bring light to the cells in the air on the way of a photon through haze. All sizes of cells are equally
// likely, so places near the eye are closer to each other. This estimates how much light there is by the
// length of its way (Jensen and Christensen 1998 count photons that are turned instead).
fn light_the_air(start: vec3<f32>, along: vec3<f32>, far: f32, left: Light, bent: bool, turned: bool,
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
    let to = live.eye - start;
    let middle = dot(to, along);
    let beside = max(length(to - middle * along), 0.5);
    let low = long_sine((part_with.x - middle) / beside);
    let high = long_sine((part_with.y - middle) / beside);
    const PLACES = 4u;
    let turn = roll(dice).x;
    var useful = 0.0;
    for (var i = 0u; i < PLACES; i++) {
        let part = mix(low, high, (f32(i) + turn) / f32(PLACES));
        let at_far = clamp(middle + beside * sinh(part), part_with.x, part_with.y);
        let at = start + at_far * along;
        // Metres that this place stands for.
        let long = beside * cosh(part) * (high - low) / f32(PLACES);
        let light = left * haze_lets(start, along, at_far, SOFT) * long;
        if straight {
            let g = seek_guide(hash_of(where_in_air(at, 0u, 0u, GUIDE_LARGER)));
            if g != NONE {
                meet_lamp(g, photon.thing, bright(light * (photon.now + photon.quick)) / size_near(at));
            }
        } else {
            for (var j = 0u; j < select(2u, 1u, turned); j++) {
                let kind = select(FINE | j * WIDE, 0u, turned);
                useful += land_from(seek_air(at, kind), light, -along, photon, dice);
            }
        }
    }
    return useful / f32(PLACES);
}

fn size_near(at: vec3<f32>) -> f32 {
    return max(distance(at, live.eye) * live.coarse, 0.01);
}

// asinh, also exact for large numbers below 0.
fn long_sine(x: f32) -> f32 {
    let a = abs(x);
    return sign(x) * log(a + sqrt(a * a + 1.0));
}

// A photon before it meets something.
struct Fork {
    start: vec3<f32>,
    hue: u32,
    along: vec3<f32>,
    left: Light,
    dice: vec4<u32>,
    inside: vec2<u32>,
    bent: bool,
    dull_before: bool,
}

@compute @workgroup_size(64)
fn photons(@builtin(global_invocation_id) id: vec3<u32>) {
    let total = plan[live.bins];
    if id.x >= live.paths || total == 0u {
        return;
    }
    var dice = vec4(id.x, 77u, live.frame, live.seed << 16u);
    dice.w += 1u;
    let drawn = high_product(hash(dice).x, total);
    var low = 0u;
    var high = live.bins;
    while high - low > 1u {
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
    var left = photon.light / (chance * f32(live.paths));
    var start = photon.start;
    var along = photon.along;
    var inside = IN_AIR;
    if photon.thing != NONE {
        inside = clear_around(start);
    }
    let bright_first = max(max(left.x, left.y), max(left.z, left.w));
    if bright_first <= 0.0 {
        return;
    }
    var hue = NONE;
    var bent = false;           // by a mirror or glass
    var dull_before = false;    // by something else
    var useful = 0.0;
    // Where glass parts the colours, a photon goes on once for each of four hues, with the same dice, so
    // that they land next to each other. This is what is needed to do the steps from there again.
    var fork: Fork;
    var more_hues = 0u;
    var ended = false;
    var turns = 0u;             // by haze
    for (var i = 0u; i < 160u; i++) {
        let again = ended;
        if ended {
            if more_hues == 0u {
                break;
            }
            more_hues -= 1u;
            fork.hue = (fork.hue + 16u) % 64u;
            hue = fork.hue;
            left = fork.left * world.parts[hue] * 0.25;
            start = fork.start;
            along = fork.along;
            inside = fork.inside;
            bent = fork.bent;
            dull_before = fork.dull_before;
            dice = fork.dice;
        }
        ended = true;
        // Pictures in full detail: over the way from the Sun, a ray that gets wider would see leaves as
        // sheets without holes.
        let spot = find(start, along, 0.0, 0.0);
        let hazy_way = way_in_haze(spot, inside, way_out(start, along));
        if hazy_way > 0.0 && !again {
            var own = dice ^ vec4(0u, 0x5bd1u, 0u, 0u);
            useful += light_the_air(start, along, hazy_way, left, bent, dull_before, photon, &own);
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
                dull_before = true;
                turns += 1u;
                let go_on = min(max(max(left.x, left.y), max(left.z, left.w)) / bright_first * 1.5,
                    select(1.0, 0.9, turns > 8u));
                if roll(&dice).x < go_on {
                    left /= go_on;
                    ended = false;
                }
                continue;
            }
        }
        if spot.distance < 0.0 {
            continue;
        }
        let here = Fork(start, hue, along, left, dice, inside, bent, dull_before);
        left *= left_of(spot, inside);
        let what = roll(&dice);
        if what.x < spot.clear * (1.0 - spot.metal) {
            let way = scatter_clear(spot, -along, &hue, PHOTON, roll(&dice));
            left *= way.light;
            if hue != here.hue && way.smooth_way {
                fork = here;
                fork.hue = hue;
                more_hues = 3u;
                left *= 0.25;
            }
            if !(matters[spot.matter].thin == 1u && spot.rough < MIRROR && dot(way.along, along) > 0.9999) {
                bent = true;
            }
            along = way.along;
            inside = inside_after(spot, along, inside);
        } else {
            // Those that go through a surface with holes or glass in it miss here, so the others bring more.
            let look = look_of(spot, -along);
            let whole = left / (1.0 - spot.clear * (1.0 - spot.metal));
            let c = seek_on(where_is(spot.thing, spot.at, spot.flat, kind_of(spot.front, inside), 0));
            useful += land_from(c, whole * taken(look), -along, photon, &dice);
            if !bent && !dull_before && photon.thing != NONE && photon.thing != FROM_FIRE {
                let g = guide_of(spot.thing, spot.at, spot.flat, spot.front);
                if g != NONE {
                    meet_lamp(g, photon.thing, bright(left * (photon.now + photon.quick)));
                }
            }
            if bent && !dull_before && live.caustics != 0u {
                let kind = FINE | kind_of(spot.front, inside);
                let small = where_is(spot.thing, spot.at, spot.flat, kind, 0);
                let large = where_is(spot.thing, spot.at, spot.flat, kind | WIDE, 0);
                useful += land_from(seek(small), whole, -along, photon, &dice);
                useful += land_from(seek(large), whole, -along, photon, &dice);
            }
            let lobe = choose_lobe(look, roll(&dice));
            // Normals from pictures and between corners treat light on its way from a lamp otherwise
            // than light on its way to the eye (Veach 1997).
            let turn = abs(dot(along, spot.normal) * dot(lobe.along, spot.flat))
                / max(abs(dot(along, spot.flat) * dot(lobe.along, spot.normal)), 1e-4);
            left *= lobe.light * min(turn, 8.0);
            along = lobe.along;
            if lobe.sharp { bent = true; } else { dull_before = true; }
        }
        if !photon.moved && moves(things[spot.thing]) {
            // Such light is somewhere else in the next picture, like that of a lamp that moves.
            photon.moved = true;
            photon.quick += photon.now;
            photon.now = Light(0.0);
            photon.was = Light(0.0);
        }
        let bright_now = max(max(left.x, left.y), max(left.z, left.w));
        let go_on = min(bright_now / bright_first * 1.5, 1.0);
        if go_on <= 0.0 || what.w >= go_on {
            continue;
        }
        left /= go_on;
        ended = false;
        start = off(spot.at, spot.flat * select(-1.0, 1.0, dot(along, spot.flat) > 0.0), spot.skin);
    }
    if useful > 0.0 {
        atomicAdd(&scores[low], u32(min(useful, 1e5) * 64.0 + roll(&dice).x));
    }
}
