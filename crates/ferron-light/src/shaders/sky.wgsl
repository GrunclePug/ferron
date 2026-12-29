// The sky: a map of it for light, and everything it was made from for the eye. `Fine` in `air/fine.rs` does the
// same on the processor.

// How bright each place of a disc is: see `air/face.rs`.
struct DiscFace {
    rim: vec4<f32>,
    slope: vec4<f32>,
    scale: vec4<f32>,
    source: vec3<f32>,
    earth: f32,
    middle: f32,
    flat: f32,
    cut: f32,
    kind: u32,
    north: vec2<f32>,
    pad: vec2<f32>,
}

struct Disc {
    light: vec4<f32>,
    towards: vec3<f32>,
    radius: f32,
    face: DiscFace,
}

// Light of the air by one lamp, from one height.
struct Dome {
    source: vec3<f32>,
    dip: f32,
    scale: vec4<f32>,
    first: u32,
    // 1 if the light right around the lamp counts as light of the lamp.
    is_lamp: u32,
    pad_a: u32,
    pad_b: u32,
}

struct NightRow {
    even: vec4<f32>,
    share: f32,
    dip: f32,
    bend: f32,
    veil: u32,
}

struct Layer {
    source: vec3<f32>,
    depth: f32,
    drift: vec2<f32>,
    size: f32,
    age: f32,
    edge: f32,
    mean: f32,
    high: f32,
    round: f32,
    below: vec2<f32>,
    beams: u32,
    peak: f32,
    even_above: vec4<f32>,
    even_below: vec4<f32>,
    dimmer: vec4<f32>,
}

struct Heavens {
    // Where tables begin in the rows.
    haze: u32,
    drops: u32,
    slab: u32,
    dust: u32,
    stars: u32,
    cells: u32,
    points: u32,
    veils: u32,
    map: u32,
    domes: u32,
    nights: u32,
    fine: u32,
    // The light of haze far away, and its heights: see `Span` in `mist.rs`.
    mist: u32,
    // How far the light right around the Sun goes, or 0 if there is none, and its part of all light of the Sun.
    reach: f32,
    glare: f32,
    pad: u32,
    mist_low: f32,
    mist_high: f32,
    mist_thick: vec2<f32>,
    domes_at: array<Dome, 4>,
    nights_at: array<NightRow, 2>,
    faint: vec4<f32>,
    own: vec4<f32>,
    ground: vec4<f32>,
    to_stars: array<vec4<f32>, 3>,
    sun_there: vec3<f32>,
    veil: u32,
    lamp: DiscFace,
    other: Disc,
    // See `air/aureole.rs`.
    aureole: vec4<f32>,
    rings: array<vec4<f32>, 4>,
    layer: Layer,
    rows: array<vec4<f32>>,
}

@group(1) @binding(6) var<storage, read> heavens: Heavens;

// Where a direction is on the square of the sky, from 0 to 1: the way back from `Sky::direction`.
fn on_sky(along: vec3<f32>) -> vec2<f32> {
    let radius = sqrt(max(1.0 - abs(along.y), 0.0));
    let a = abs(along.xz);
    let turn = select(atan2(a.y, a.x) * (2.0 / PI), 0.0, all(a == vec2(0.0)));
    var p = vec2(radius - turn * radius, turn * radius);
    if along.y < 0.0 {
        p = 1.0 - p.yx;
    }
    p = select(-p, p, along.xz >= vec2(0.0));
    return p * 0.5 + 0.5;
}

// The same as `Sky::direction`.
fn sky_direction(place: vec2<f32>) -> vec3<f32> {
    let p = 2.0 * place - 1.0;
    let a = abs(p);
    let down = 1.0 - (a.x + a.y);
    let radius = 1.0 - abs(down);
    let turn = select(((a.y - a.x) / radius + 1.0) * PI / 4.0, 0.0, radius == 0.0);
    let up = select(-1.0, 1.0, down >= 0.0) * (1.0 - radius * radius);
    let flat = radius * sqrt(max(2.0 - radius * radius, 0.0));
    let s = select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
    return vec3(s.x * flat * cos(turn), up, s.y * flat * sin(turn));
}

// The number of a pixel on a square of the sky. Over an edge of the square, the sky goes on at the other half of
// the same edge.
fn pixel_on_sky(p: vec2<i32>, side: i32) -> u32 {
    var q = p;
    if q.x < 0 { q = vec2(-1 - q.x, side - 1 - q.y); }
    if q.x >= side { q = vec2(2 * side - 1 - q.x, side - 1 - q.y); }
    if q.y < 0 { q = vec2(side - 1 - q.x, -1 - q.y); }
    if q.y >= side { q = vec2(side - 1 - q.x, 2 * side - 1 - q.y); }
    return u32(q.y * side + q.x);
}

// The map. Each pixel has two rows: its light, and the chance to choose it over its part of the sky with a table
// for that.
fn heaven(p: vec2<i32>) -> Light {
    if scape.on != 0u {
        // Clouds with a depth have a map of their own.
        let first = scape.map + 2u * pixel_on_sky(p, i32(world.sky_side));
        return Light(bitcast<vec2<f32>>(scape.numbers[first]), bitcast<vec2<f32>>(scape.numbers[first + 1u]));
    }
    return heavens.rows[heavens.map + 2u * pixel_on_sky(p, i32(world.sky_side))];
}

// Under haze, the ground at the horizon is darker, because less light gets to it.
fn under_haze(along: vec3<f32>) -> Light {
    return select(world.haze_ground, Light(1.0), along.y >= 0.0);
}

fn sky_light(along: vec3<f32>) -> Light {
    let at = on_sky(along) * f32(world.sky_side) - 0.5;
    let low = floor(at);
    let share = at - low;
    let p = vec2<i32>(low);
    return under_haze(along) * mix(
        mix(heaven(p), heaven(p + vec2(1, 0)), share.x),
        mix(heaven(p + vec2(0, 1)), heaven(p + vec2(1, 1)), share.x),
        share.y,
    );
}

// The mean of 16 places on a square around a direction, a 64th of the map wide.
fn sky_around(along: vec3<f32>, dice: vec2<f32>) -> Light {
    let side = f32(world.sky_side);
    var light = Light(0.0);
    for (var i = 0u; i < 16u; i++) {
        let at = on_sky(along) + ((vec2(f32(i % 4u), f32(i / 4u)) + dice) / 4.0 - 0.5) / 64.0;
        // Over an edge, the way goes back.
        let from_middle = 1.0 - abs(1.0 - abs(2.0 * at - 1.0));
        let below = from_middle.x + from_middle.y > 1.0;
        light += select(Light(1.0), world.haze_ground, below) * heaven(vec2<i32>(floor(at * side)));
    }
    return light / 16.0;
}

fn sky_chance(along: vec3<f32>) -> f32 {
    let side = world.sky_side;
    let p = min(vec2<u32>(on_sky(along) * f32(side)), vec2(side - 1u));
    return heavens.rows[heavens.map + 2u * (p.y * side + p.x) + 1u].x;
}

// A direction that is chosen more often where the sky is bright.
fn any_sky(dice: vec4<f32>) -> vec3<f32> {
    let side = world.sky_side;
    let count = side * side;
    var at = min(u32(dice.x * f32(count)), count - 1u);
    let row = heavens.rows[heavens.map + 2u * at + 1u];
    if dice.y >= row.y {
        at = bitcast<u32>(row.z);
    }
    return sky_direction((vec2(f32(at % side), f32(at / side)) + dice.zw) / f32(side));
}

// The angle between two directions, also if it is small.
fn angle_between(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return atan2(length(cross(a, b)), dot(a, b));
}

// A table with 512 numbers, close together for small angles.
fn glow_at(first: u32, angle: f32) -> f32 {
    let at = min(sqrt(max(angle / PI, 0.0)) * 511.0, 510.999);
    let i = u32(at);
    let j = i + 1u;
    return mix(heavens.rows[first + i / 4u][i % 4u], heavens.rows[first + j / 4u][j % 4u], at - f32(i));
}

// The light of a dome, at an angle over the flat horizon. Right around its lamp, it is as bright as at the angle `reach`.
fn dome_light(dome: Dome, along: vec3<f32>, up: f32, reach: f32) -> Light {
    const AROUND = 24u;
    let half = PI / 2.0;
    let over = up + dome.dip;
    var row = 0.0;
    if over >= 0.0 {
        row = min(sqrt(min(over / (half + dome.dip), 1.0)) * 31.0, 30.999);
    } else {
        row = 32.0 + min(sqrt(min(-over / (half - dome.dip), 1.0)) * 9.0, 8.999);
    }
    let a = along.xz;
    let b = dome.source.xz;
    let turn = abs(atan2(a.x * b.y - a.y * b.x, dot(a, b)));
    let column = min(sqrt(turn / PI) * 23.0, 22.999);
    let share = fract(vec2(column, row));
    let first = dome.first + 2u * (u32(row) * AROUND + u32(column));
    let next = first + 2u * AROUND;
    let rest = mix(
        mix(heavens.rows[first], heavens.rows[first + 2u], share.x),
        mix(heavens.rows[next], heavens.rows[next + 2u], share.x),
        share.y,
    );
    let haze = mix(
        mix(heavens.rows[first + 1u], heavens.rows[first + 3u], share.x),
        mix(heavens.rows[next + 1u], heavens.rows[next + 3u], share.x),
        share.y,
    );
    let angle = max(angle_between(along, dome.source), select(0.0, reach, dome.is_lamp == 1u));
    return (rest + haze * glow_at(heavens.haze, angle)) * dome.scale;
}

// How deep the air is in a direction: molecules with ozone, and haze.
struct Depths {
    air: vec4<f32>,
    haze: vec4<f32>,
}

fn veil_at(veil: u32, over: f32, dip: f32) -> Depths {
    const ROWS = 64u;
    let part = clamp(over / (PI / 2.0 + dip), 0.0, 1.0);
    let at = min(sqrt(part) * f32(ROWS - 1u), f32(ROWS) - 1.001);
    let first = heavens.veils + 2u * (veil * ROWS + u32(at));
    return Depths(
        mix(heavens.rows[first], heavens.rows[first + 2u], fract(at)),
        mix(heavens.rows[first + 1u], heavens.rows[first + 3u], fract(at)),
    );
}

// Light of stars from a table with two numbers for each cell: those too faint to tell apart, and all of them.
fn stars_at(there: vec3<f32>) -> vec2<f32> {
    const SIDE = 64;
    let at = on_sky(there.xzy) * f32(SIDE) - 0.5;
    let low = floor(at);
    let share = at - low;
    let p = vec2<i32>(low);
    var sum = vec2(0.0);
    for (var i = 0; i < 4; i++) {
        let step = vec2(i & 1, i >> 1u);
        let cell = pixel_on_sky(p + step, SIDE);
        let row = heavens.rows[heavens.stars + cell / 2u];
        let part = select(1.0 - share, share, step == vec2(1));
        sum += select(row.xy, row.zw, (cell & 1u) == 1u) * part.x * part.y;
    }
    return sum;
}

// Light of the zodiac in 13 by 7 numbers, every 15°.
fn dust_at(there: vec3<f32>) -> f32 {
    const POLE = vec3(0.0, -0.397777, 0.917482);
    let over = asin(clamp(dot(there, POLE), -1.0, 1.0));
    let flat = normalize(there - POLE * dot(there, POLE) + vec3(1e-9, 0.0, 0.0));
    let x = min(degrees(acos(clamp(dot(flat, heavens.sun_there), -1.0, 1.0))) / 15.0, 11.999);
    let y = min(degrees(abs(over)) / 15.0, 5.999);
    let first = u32(x) * 7u + u32(y);
    let at = vec4(first, first + 1u, first + 7u, first + 8u);
    var four: vec4<f32>;
    for (var i = 0u; i < 4u; i++) {
        four[i] = heavens.rows[heavens.dust + at[i] / 4u][at[i] % 4u];
    }
    let row = mix(four.xz, four.yw, fract(y));
    return mix(row.x, row.y, fract(x));
}

// The light that is there without Sun and Moon.
fn night_light(night: NightRow, along: vec3<f32>, there: vec3<f32>, up: f32, all_stars: bool) -> Light {
    let over = up + night.dip;
    if over <= 0.0 {
        return night.even * heavens.ground * 0.9;
    }
    let depths = veil_at(night.veil, over, night.dip);
    let stars = stars_at(there);
    // The air's own glow is a layer, and brighter near the horizon.
    let own = heavens.own / sqrt(max(1.0 - night.bend * (1.0 - along.y * along.y), 1e-3));
    let light = (dust_at(there) + select(stars.x, stars.y, all_stars)) * heavens.faint + own;
    let clear = exp(-depths.air - 0.5 * depths.haze);
    return light * clear + 0.5 * night.even * (1.0 - clear);
}

// The largest radius over which the light of a star is spread, in radians.
const STAR_REACH = 0.0053;

// Stars that one can tell apart, each spread over a radius.
fn star_points(there: vec3<f32>, radius: f32) -> Light {
    const SIDE = 64u;
    let p = min(vec2<u32>(on_sky(there.xzy) * f32(SIDE)), vec2(SIDE - 1u));
    let cell = p.y * SIDE + p.x;
    let pair = bitcast<vec4<u32>>(heavens.rows[heavens.cells + cell / 2u]);
    let list = select(pair.xy, pair.zw, (cell & 1u) == 1u);
    var sum = Light(0.0);
    for (var i = list.x; i < list.x + list.y; i++) {
        let off = cross(there, heavens.rows[heavens.points + 2u * i].xyz);
        let inside = 1.0 - dot(off, off) / (radius * radius);
        if inside > 0.0 {
            sum += heavens.rows[heavens.points + 2u * i + 1u] * inside;
        }
    }
    return sum * 2.0 / (PI * radius * radius);
}

// Even noise down to a size, and the root of the mean square of what is finer. It ends early where all of it stays
// far below the edge of the clouds.
fn cloud_noise(at: vec2<f32>, grown: f32, fine: f32, edge: f32) -> vec2<f32> {
    const LOWER = 0.6;
    const LUMPS = 0.046531;
    var high = 3.7087;
    var size = 1.0;
    var place = at;
    var age = grown;
    var sum = 0.0;
    var rest = high * high * LUMPS / (1.0 - LOWER * LOWER);
    for (var octave = 0u; octave < 9u; octave++) {
        let share = select(clamp(size / max(fine, 1e-9) - 1.0, 0.0, 1.0), 1.0, octave == 0u);
        if share <= 0.0 {
            break;
        }
        sum += lumps(place, age, octave) * high * share;
        rest = max(rest - high * high * LUMPS * share * share, 1e-6);
        if (edge - sum) * abs(edge - sum) > 20.0 * rest {
            break;
        }
        high *= LOWER;
        size *= 0.5;
        place = vec2(1.6 * place.x + 1.2 * place.y, 1.6 * place.y - 1.2 * place.x);
        age *= 1.6;
    }
    return vec2(sum, sqrt(rest));
}

// The part of numbers around 0 with a mean square of 1 that is over a limit below which `x` is, and by how much.
fn over_edge(x: f32) -> vec2<f32> {
    let bell = exp(-0.5 * x * x) * 0.3989423;
    // Abramowitz and Stegun 26.2.17, within 8e-8.
    let t = 1.0 / (1.0 + 0.2316419 * abs(x));
    let tail = bell * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    let share = select(tail, 1.0 - tail, x > 0.0);
    return vec2(share, bell + x * share);
}

// The part of a place with clouds, and how deep they are there. `fine` is how wide it is in metres.
fn clouds_at(place: vec2<f32>, fine: f32) -> vec2<f32> {
    let layer = heavens.layer;
    let noise = cloud_noise((place - layer.drift) / layer.size, layer.age, fine / layer.size, layer.edge);
    let x = (noise.x - layer.edge) / noise.y;
    if x < -4.0 {
        return vec2(0.0);
    }
    let over = over_edge(x);
    return vec2(over.x, layer.depth * noise.y * over.y / (over.x * layer.mean));
}

// How bright a slab of drops looks from below: see `Seen` in `air/clouds.rs`.
struct SlabLight {
    through: f32,
    returns: f32,
    from_above: f32,
    from_below: f32,
    behind: f32,
}

// The place of a cosine among the directions of the table.
fn slab_column(up: f32) -> f32 {
    var i = 0u;
    for (var round = 0u; round < 4u; round++) {
        let step = 8u >> round;
        let next = i + step;
        if next < 15u && heavens.rows[heavens.slab + next / 4u][next % 4u] < up {
            i = next;
        }
    }
    let low = heavens.rows[heavens.slab + i / 4u][i % 4u];
    let high = heavens.rows[heavens.slab + (i + 1u) / 4u][(i + 1u) % 4u];
    return f32(i) + clamp((up - low) / (high - low), 0.0, 0.9999);
}

fn slab_seen(depth: f32, up: f32, beam: f32) -> SlabLight {
    const N = 16u;
    let row = slab_column(up);
    let column = slab_column(beam);
    var at = 2.0 * log2(max(depth, 1e-6) / 0.0625);
    var shares = vec2(depth / 0.0625, 0.0);
    if at > 0.0 {
        at = min(at, 24.999);
        shares = vec2(1.0 - fract(at), fract(at));
    } else {
        at = 0.0;
    }
    let even = heavens.slab + 4u;
    let beams = even + 26u * N / 2u;
    var seen: SlabLight;
    let j = u32(column);
    for (var i = 0u; i < 4u; i++) {
        let share = select(shares.x, shares.y, (i & 1u) == 1u) * select(1.0 - fract(row), fract(row), (i & 2u) == 2u);
        let line = (u32(at) + (i & 1u)) * N + u32(row) + (i >> 1u);
        let first = heavens.rows[beams + (line * N + j) / 2u];
        let second = heavens.rows[beams + (line * N + j + 1u) / 2u];
        let beam_low = select(first.xy, first.zw, (j & 1u) == 1u);
        let beam_high = select(second.xy, second.zw, (j & 1u) == 0u);
        let pair = mix(beam_low, beam_high, fract(column)) * share;
        let flat = heavens.rows[even + line / 2u];
        let from_all = select(flat.xy, flat.zw, (line & 1u) == 1u) * share;
        seen.through += pair.x;
        seen.returns += pair.y;
        seen.from_above += from_all.x;
        seen.from_below += from_all.y;
    }
    seen.behind = exp(-depth * (1.0 - heavens.layer.peak) / max(up, 0.01));
    return seen;
}

// Light that a slab scatters once, for each steradian that a drop would scatter it into.
fn slab_once(whole: f32, up_there: f32, beam_there: f32) -> f32 {
    let peak = heavens.layer.peak;
    let depth = whole * (1.0 - peak);
    let up = max(up_there, 0.01);
    let beam = max(beam_there, 0.01);
    var once = depth / beam * exp(-depth / beam);
    if abs(up - beam) >= 1e-3 * beam {
        once = beam / (beam - up) * (exp(-depth / beam) - exp(-depth / up));
    }
    return once / (1.0 - peak);
}

// Light of the clear sky with clouds in front of it, and what they leave of a small light behind them.
struct Covered {
    light: Light,
    left: f32,
}

fn cover_sky(start: vec3<f32>, clear: Light, along: vec3<f32>, over: f32, depths: Depths, wide: f32, reach: f32) -> Covered {
    let layer = heavens.layer;
    const SIDES = 0.1;
    if over <= 0.0 {
        return Covered(clear * layer.dimmer, 0.0);
    }
    // Where the ray meets the layer over the round Earth, in km, and straight up there.
    let deep = scape.on != 0u;
    let high = select(layer.high, max(layer.high - 0.001 * start.y, 0.1 * layer.high), deep);
    let from_here = layer.round * along.y;
    let more = high * (2.0 * layer.round + high);
    let far = more / (from_here + sqrt(from_here * from_here + more));
    let at = along * far;
    let zenith = (at + vec3(0.0, layer.round, 0.0)) / (layer.round + high);
    let up = max(dot(zenith, along), 0.02);
    let beam_up = dot(zenith, layer.source);
    let place = min(clamp((beam_up - layer.source.y) / 0.14 + 0.5, 0.0, 1.0) * 31.0, 30.999);
    let first = layer.beams + u32(place);
    let beam = mix(heavens.rows[first], heavens.rows[first + 1u], fract(place));
    // What is left of light behind the clouds, and the light of the clouds.
    var left = 1.0;
    var left_small = 1.0;
    var body = Light(0.0);
    if deep {
        let seen = clouds_seen(start, along, 1000.0 * far);
        left = seen.z;
        left_small = pow(left, scape.small);
        body = beam * seen.x + layer.even_above * seen.y + layer.even_below * max(1.0 - left - seen.y, 0.0);
    } else {
        let cloud = clouds_at(at.xz * 1000.0, wide * 1000.0 * far / sqrt(up));
        if cloud.x > 0.0 {
            let slope = max(abs(beam_up), SIDES);
            let seen = slab_seen(cloud.y, up, slope);
            let once = slab_once(cloud.y, up, slope)
                * glow_at(heavens.drops, max(angle_between(along, layer.source), reach));
            let above = clamp((beam_up + SIDES) / (2.0 * SIDES), 0.0, 1.0);
            let lit = beam * (above * (seen.through + once) + (1.0 - above) * seen.returns);
            left = 1.0 - cloud.x * (1.0 - seen.behind);
            left_small = left;
            body = cloud.x * (lit + layer.even_above * seen.from_above + layer.even_below * seen.from_below);
        }
    }
    let front = exp(-(depths.air * layer.below.x + depths.haze * layer.below.y));
    let all_air = 1.0 - exp(-(depths.air + depths.haze));
    let near = min((1.0 - front) / max(all_air, Light(1e-6)), Light(1.0));
    return Covered(
        clear * near * min(layer.dimmer, Light(1.0)) + clear * (1.0 - near) * left + body * front,
        left_small,
    );
}

// How bright a place on a disc is over the mean of all of it, in radii to the right and up.
fn face_at(face: DiscFace, at: vec2<f32>) -> Light {
    let place = vec2(at.x, (at.y - face.middle) / face.flat);
    let out = dot(place, place);
    if out >= 1.0 || at.y < face.cut {
        return Light(0.0);
    }
    let facing = sqrt(1.0 - out);
    var light = Light(1.0);
    if face.kind == 1u {
        light = pow(Light(facing), face.rim);
    } else {
        let normal = vec3(place, facing);
        let lit = max(dot(normal, face.source), 0.0);
        let there = vec3(
            place.x * face.north.y - place.y * face.north.x,
            dot(place, face.north),
            facing,
        );
        var plain = 0.0;
        for (var i = 0u; i < 16u; i++) {
            plain = max(plain, clamp((dot(there, PLAINS[i].xyz) - PLAINS[i].w) / 0.03 + 0.5, 0.0, 1.0));
        }
        light *= (lit / (lit + facing) + 0.5 * face.earth) * (1.0 - 0.45 * plain);
    }
    return light * face.scale * exp(face.slope * (at.y - face.middle));
}

// Where a direction is on a disc, in radii to the right and up.
fn on_disc(along: vec3<f32>, towards: vec3<f32>, radius: f32) -> vec2<f32> {
    let side = cross(towards, vec3(0.0, 1.0, 0.0));
    let right = select(normalize(side), vec3(1.0, 0.0, 0.0), dot(side, side) < 1e-12);
    return vec2(dot(along, right), dot(along, cross(right, towards))) / sin(radius);
}

// The bands of the same light without anything below nothing, as `settle` in `air/waves.rs`.
fn settle_bands(light: Light) -> Light {
    if all(light >= Light(0.0)) {
        return light;
    }
    let bound = -light / UNSEEN;
    var least = -1e30;
    var most = 1e30;
    for (var i = 0u; i < 4u; i++) {
        if UNSEEN[i] > 0.0 {
            least = max(least, bound[i]);
        } else {
            most = min(most, bound[i]);
        }
    }
    let shift = select(0.0, clamp(0.0, least, max(least, most)), least <= most);
    return max(light + shift * UNSEEN, Light(0.0));
}

// The sky in one direction, but for the disc of its lamp. A ray that is wider than `wide` sees less of clouds, and
// one wider than `wide_stars` a glow instead of stars, both in radians. Closer to the lamp than `reach`, it is as bright as
// there: that is 0, or `heavens.reach` without the aureole. Without `discs`, the other disc is missing, too.
fn sky_fine(start: vec3<f32>, along: vec3<f32>, wide: f32, wide_stars: f32, reach: f32, discs: bool) -> Light {
    var light = Light(0.0);
    let up = asin(clamp(along.y, -1.0, 1.0));
    for (var i = 0u; i < heavens.domes; i++) {
        light += dome_light(heavens.domes_at[i], along, up, reach);
    }
    let there = vec3(
        dot(heavens.to_stars[0].xyz, along),
        dot(heavens.to_stars[1].xyz, along),
        dot(heavens.to_stars[2].xyz, along),
    );
    let radius = max(0.75 * wide_stars, 1e-5);
    for (var i = 0u; i < heavens.nights; i++) {
        let night = heavens.nights_at[i];
        light += night_light(night, along, there, up, radius > STAR_REACH) * night.share;
    }
    let dip = heavens.domes_at[0].dip;
    let over = up + dip;
    var depths: Depths;
    let has_clouds = heavens.layer.depth > 0.0;
    if has_clouds || heavens.nights > 0u {
        depths = veil_at(heavens.veil, over, dip);
    }
    var left = 1.0;
    if has_clouds {
        let covered = cover_sky(start, light, along, over, depths, wide, reach);
        light = covered.light;
        left = covered.left;
    }
    if over > 0.0 && left > 0.0 {
        let other = heavens.other;
        var hidden = false;
        if discs && other.radius > 0.0 && dot(along, other.towards) > cos(other.radius) {
            hidden = true;
            light += other.light * face_at(other.face, on_disc(along, other.towards, other.radius))
                * (left / (2.0 * PI * (1.0 - cos(other.radius))));
        }
        if heavens.nights > 0u && !hidden && radius <= STAR_REACH {
            light += star_points(there, radius) * exp(-depths.air - depths.haze) * left;
        }
    }
    return settle_bands(light);
}

// The same without the aureole, for a ray of some width: every detail for narrow ones, and the map for those that see
// more than a pixel of it.
fn sky_seen(start: vec3<f32>, along: vec3<f32>, wide: f32) -> Light {
    if heavens.fine == 0u || wide * f32(world.sky_side) > 1.8 {
        return sky_light(along);
    }
    return under_haze(along) * sky_fine(start, along, wide, wide, heavens.reach, true);
}

// With the aureole.
fn sky_seen_whole(start: vec3<f32>, along: vec3<f32>, wide: f32) -> Light {
    if heavens.fine == 0u || wide * f32(world.sky_side) > 1.8 {
        return sky_light(along) + aureole_seen(along) * sun_passes(start);
    }
    return under_haze(along) * sky_fine(start, along, wide, wide, 0.0, true);
}

// The same without the map, for light that has to be exactly right. Only stars become a glow for wide rays, because
// so few of them would find one.
fn sky_exact(start: vec3<f32>, along: vec3<f32>, wide: f32) -> Light {
    if heavens.fine == 0u {
        return sky_light(along);
    }
    return under_haze(along) * sky_fine(start, along, min(wide, 0.005), wide, 0.0, true);
}

// How bright the lamp in the sky is in a direction on its disc, over its mean.
fn sun_face(along: vec3<f32>) -> Light {
    if heavens.lamp.kind == 0u {
        return Light(1.0);
    }
    return face_at(heavens.lamp, on_disc(along, world.sun_towards, world.sun_radius));
}

// The luminance of the lamp in the sky, if a ray meets its disc.
fn sun_seen(start: vec3<f32>, along: vec3<f32>) -> Light {
    if world.sun_radius <= 0.0 || dot(along, world.sun_towards) <= cos(world.sun_radius) {
        return Light(0.0);
    }
    return world.sun / sun_share() * sun_face(along) * sun_passes(start);
}

// The aureole is the light right around the Sun that haze and thin clouds turned by a few degrees at most. The sky there is
// up to thousands of times as bright as elsewhere, and rays that find it by chance would be bright dots. So it counts as
// light of the Sun. It has 16 rings with the same amount of light each: see `air/aureole.rs`.

// 1 minus the cosine of the angle between two directions, also if it is small.
fn apart(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let way = a - b;
    return 0.5 * dot(way, way);
}

// Where a ring begins, as 1 minus the cosine of the angle from the middle of the Sun.
fn ring_from(ring: u32) -> f32 {
    if ring == 0u {
        return 0.0;
    }
    return heavens.rings[(ring - 1u) / 4u][(ring - 1u) % 4u];
}

// The part of its light that comes from a direction, for a steradian.
fn aureole_part(along: vec3<f32>) -> f32 {
    let far = apart(along, world.sun_towards);
    if heavens.reach <= 0.0 || far >= heavens.rings[3].w {
        return 0.0;
    }
    var ring = 0u;
    for (var round = 0u; round < 4u; round++) {
        let step = 8u >> round;
        if far >= ring_from(ring + step) {
            ring += step;
        }
    }
    return 1.0 / (32.0 * PI * max(ring_from(ring + 1u) - ring_from(ring), 1e-12));
}

fn aureole_seen(along: vec3<f32>) -> Light {
    return heavens.aureole * aureole_part(along);
}

// The luminance of the Sun with its aureole in a direction, before clouds with a depth take a part, and the chance for a
// steradian that `from_bright_sun` chooses it.
struct BrightSun {
    light: Light,
    chance: f32,
}

fn bright_sun(along: vec3<f32>) -> BrightSun {
    var sun: BrightSun;
    if world.sun_radius > 0.0 && apart(along, world.sun_towards) < 2.0 * square(sin(0.5 * world.sun_radius)) {
        sun.light = world.sun / sun_share() * sun_face(along);
        sun.chance = 1.0 / sun_share();
    }
    if heavens.reach > 0.0 {
        let part = aureole_part(along);
        sun.light += heavens.aureole * part;
        sun.chance = mix(sun.chance, part, heavens.glare);
    }
    return sun;
}
