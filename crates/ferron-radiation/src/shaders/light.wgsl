// Follow photons, one by one, from where they start to where they end.
//
// `Rays::source`, `ferron_gpu::RANDOM` and the constants FLAT, WAVES, FIRST_WAVE and WAVE_STEP come
// before this.

struct Settings {
    seed: u32,
    first: u32,         // number of the first photon of this piece
    count: u32,
    sources: u32,
    sensors: u32,
    bins: u32,          // of time, for each sensor
    begin: f32,         // of the first bin [ns]
    width: f32,         // of a bin [ns]
    band: vec2<f32>,    // wavelengths of Cherenkov light [nm]
    nearest: f32,       // shortest way between two surfaces [m]
    events: u32,        // most that can happen to a photon
    every: u32,         // which photons have their way kept: 0 for none
    ways: u32,          // how many ways fit
    room: u32,          // corners in a way
    round: u32,         // events before the photons that still go on are packed together
    media: u32,         // where the parts of `scene` begin
    finishes: u32,
    tables: u32,
    ends: u32,          // where the ends begin in `kept`
    piece: u32,         // how many of them there are
}

struct Source {
    start: vec3<f32>,
    time: f32,
    reach: vec3<f32>,   // from its start to its end, or a direction
    lasting: f32,       // time between them
    beta: vec2<f32>,    // speed at the start and the end, over that of light
    first: u32,         // number of its first photon
    medium: u32,
    kind: u32,
    wavelength: f32,
    spread: f32,
    _pad: u32,
}

struct Thing {
    x: vec4<f32>,       // rows of the matrix from space to the plain shape
    y: vec4<f32>,
    z: vec4<f32>,
    inside: u32,        // media, or NOWHERE
    outside: u32,
    finish: u32,
    sensor: u32,
    shape: u32,
}

struct Finish {
    kind: u32,
    shine: f32,         // share that is thrown back
    curve: u32,         // where the table of what a sensor sees begins
    blur: f32,          // how exact its clock is [ns]
}

struct Medium {
    // The light it gives off where something loses energy in it: wavelengths, and how long it takes.
    wavelength: vec2<f32>,
    times: vec2<f32>,
    share: f32,
    index: f32,         // the largest, for Cherenkov light
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> sources: array<Source>;
// Things of five rows, media of two, finishes of one, and tables: for each medium WAVES times two rows
// with index, group, absorbed, turned by molecules, turned by dust, how far ahead, share of the second
// formula, and one empty. Then the curves of sensors.
@group(0) @binding(2) var<storage, read> scene: array<vec4<u32>>;
// Fates, how many photons go on into the next round, twice, then for each sensor how many photons it
// saw and when the first came, then the bins.
@group(0) @binding(3) var<storage, read_write> tallies: array<atomic<u32>>;
// For each kept way its head (corners, wavelength, fate, sensor) and its corners with the time, all as
// floats. Then fate, sensor, time and wavelength of each photon of a piece.
@group(0) @binding(4) var<storage, read_write> kept: array<vec4<u32>>;

const NOWHERE = 0xffffffffu;
const TAU = 6.283185307;
const LIGHT = 0.299792458;      // [m/ns]

const CHERENKOV = 0u;
const FLASH = 1u;
const LAMP = 2u;
const BEAM = 3u;
const CASCADE = 4u;

const BALL = 0u;
const BLOCK = 1u;

const CLEAR = 0u;
const MATTE = 1u;
const MIRROR = 2u;
const SENSOR = 3u;

const ABSORBED = 0u;
const STOPPED = 1u;
const SEEN = 2u;
const MISSED = 3u;
const LEFT = 4u;
const TIRED = 5u;
const GOES_ON = 6u;

const GOING = 6u;
const HEAD = 8u;

struct Photon {
    at: vec3<f32>,
    time: f32,
    along: vec3<f32>,
    wavelength: f32,
    // Which way its electric field points.
    field: vec3<f32>,
    medium: u32,
    number: u32,
    events: u32,
    thrown: u32,        // random numbers so far
    sensor: u32,
    blur: f32,          // how wrong the clock of the sensor is
    // Not about this photon: lists of those that go on, two that take turns.
    going: array<u32, 2>,
}

// Two numbers from 0 to 1.
fn dice(photon: ptr<function, Photon>) -> vec2<f32> {
    let random = random_at(vec2((*photon).number, settings.seed), vec2((*photon).thrown, 77u));
    (*photon).thrown++;
    return fraction(random);
}

fn far(dice: f32) -> f32 {
    return -log(1.0 - dice);
}

// How far something goes that happens `rate` times on a metre. The number can be 0, which mustn't count
// if it never happens.
fn far_at(dice: f32, rate: f32) -> f32 {
    if rate <= 0.0 {
        return 1e30;
    }
    return far(dice) / rate;
}

// ---- The scene ----

fn floats(row: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(scene[row]);
}

fn thing_at(part: u32) -> Thing {
    let a = 5u * part;
    let what = scene[a + 3u];
    return Thing(floats(a), floats(a + 1u), floats(a + 2u), what.x, what.y, what.z, what.w,
        scene[a + 4u].x);
}

fn finish_at(finish: u32) -> Finish {
    let row = scene[settings.finishes + finish];
    return Finish(row.x, bitcast<f32>(row.y), row.z, bitcast<f32>(row.w));
}

fn medium_at(medium: u32) -> Medium {
    let a = floats(settings.media + 2u * medium);
    let b = floats(settings.media + 2u * medium + 1u);
    return Medium(a.xy, a.zw, b.x, b.y);
}

// ---- Shapes ----

fn in_shape(thing: Thing, start: vec3<f32>, along: vec3<f32>) -> RayInForm {
    let place = vec4(start, 1.0);
    return RayInForm(
        vec3(dot(thing.x, place), dot(thing.y, place), dot(thing.z, place)),
        vec3(dot(thing.x.xyz, along), dot(thing.y.xyz, along), dot(thing.z.xyz, along)),
    );
}

// Where a line is between -1 and 1, for each axis.
fn between(start: vec3<f32>, along: vec3<f32>) -> mat2x3<f32> {
    let slope = 1.0 / select(along, vec3(1e-30), abs(along) < vec3(1e-30));
    let a = (-1.0 - start) * slope;
    let b = (1.0 - start) * slope;
    return mat2x3(min(a, b), max(a, b));
}

// Where a line is within a distance of 1 from the middle. The first is larger if it never is.
fn round_part(start: vec3<f32>, along: vec3<f32>) -> vec2<f32> {
    let a = dot(along, along);
    if a < 1e-30 {
        return select(vec2(1.0, -1.0), vec2(-1e30, 1e30), dot(start, start) <= 1.0);
    }
    let middle = -dot(start, along) / a;
    let off = start + middle * along;
    let d = (1.0 - dot(off, off)) / a;
    if d < 0.0 {
        return vec2(1.0, -1.0);
    }
    let half = sqrt(d);
    return vec2(middle - half, middle + half);
}

fn meet(placed: u32, part: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> f32 {
    let thing = thing_at(part);
    let ray = in_shape(thing, start, along);
    let shape = thing.shape;
    var span: vec2<f32>;
    if shape == BALL {
        span = round_part(ray.start, ray.along);
    } else {
        let sides = between(ray.start, ray.along);
        if shape == BLOCK {
            span = vec2(max(sides[0].x, sides[0].y), min(sides[1].x, sides[1].y));
        } else {
            span = round_part(vec3(ray.start.xy, 0.0), vec3(ray.along.xy, 0.0));
        }
        span = vec2(max(span.x, sides[0].z), min(span.y, sides[1].z));
    }
    if span.x > span.y {
        return -1.0;
    }
    if span.x >= nearest {
        return select(-1.0, span.x, span.x <= furthest);
    }
    return select(-1.0, span.y, span.y >= nearest && span.y <= furthest);
}

// Outwards.
fn normal_at(thing: Thing, at: vec3<f32>) -> vec3<f32> {
    let place = vec4(at, 1.0);
    let q = vec3(dot(thing.x, place), dot(thing.y, place), dot(thing.z, place));
    var n = q;
    if thing.shape == BLOCK {
        let size = abs(q);
        let largest = max(size.x, max(size.y, size.z));
        n = sign(q) * select(vec3(0.0), vec3(1.0), size == vec3(largest));
        // An edge belongs to one side only.
        if n.x != 0.0 { n = vec3(n.x, 0.0, 0.0); } else if n.y != 0.0 { n = vec3(0.0, n.y, 0.0); }
    } else if thing.shape != BALL {
        n = vec3(q.xy, 0.0);
        if abs(q.z) > length(q.xy) {
            n = vec3(0.0, 0.0, sign(q.z));
        }
    }
    let normal = thing.x.xyz * n.x + thing.y.xyz * n.y + thing.z.xyz * n.z;
    return normalize(select(normal, vec3(normal.xy, 0.0), FLAT));
}

// ---- Matter ----

struct Row {
    index: f32,
    group: f32,
    absorb: f32,
    rayleigh: f32,
    mie: f32,
    forward: f32,
    liu: f32,
}

fn wave_at(wavelength: f32) -> vec2<f32> {
    let at = clamp((wavelength - FIRST_WAVE) / WAVE_STEP, 0.0, f32(WAVES - 1u));
    let low = min(floor(at), f32(WAVES - 2u));
    return vec2(low, at - low);
}

fn row_at(medium: u32, wavelength: f32) -> Row {
    let wave = wave_at(wavelength);
    let a = settings.tables + 2u * (medium * WAVES + u32(wave.x));
    let first = mix(floats(a), floats(a + 2u), wave.y);
    let second = mix(floats(a + 1u), floats(a + 3u), wave.y);
    return Row(first.x, first.y, first.z, first.w, second.x, second.y, second.z);
}

fn curve_at(curve: u32, wavelength: f32) -> f32 {
    let wave = wave_at(wavelength);
    let a = u32(wave.x);
    let b = a + 1u;
    let begin = settings.tables + curve;
    return mix(floats(begin + a / 4u)[a % 4u], floats(begin + b / 4u)[b % 4u], wave.y);
}

// ---- Directions ----

// Two directions square to one and to each other.
fn sides(along: vec3<f32>) -> mat2x3<f32> {
    let other = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(along.x) < 0.6);
    let a = normalize(cross(along, other));
    return mat2x3(a, cross(along, a));
}

// Turn by an angle to any side. In a plane there are two.
fn turned(along: vec3<f32>, cosine: f32, around: f32) -> vec3<f32> {
    let sine = sqrt(max(0.0, 1.0 - cosine * cosine));
    if FLAT {
        let side = select(-sine, sine, around < 0.5);
        return normalize(vec3(along.x * cosine - along.y * side, along.y * cosine + along.x * side, 0.0));
    }
    let across = sides(along);
    let angle = TAU * around;
    return normalize(along * cosine + (across[0] * cos(angle) + across[1] * sin(angle)) * sine);
}

fn anywhere(d: vec2<f32>) -> vec3<f32> {
    let angle = TAU * d.x;
    if FLAT {
        return vec3(cos(angle), sin(angle), 0.0);
    }
    let z = 2.0 * d.y - 1.0;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3(r * cos(angle), r * sin(angle), z);
}

// A field that is square to the direction, any way around.
fn any_field(along: vec3<f32>, around: f32) -> vec3<f32> {
    let across = sides(along);
    let angle = TAU * around;
    return across[0] * cos(angle) + across[1] * sin(angle);
}

// What is left of a field after a turn.
fn field_after(field: vec3<f32>, along: vec3<f32>, around: f32) -> vec3<f32> {
    let left = field - dot(field, along) * along;
    let size = length(left);
    if size < 1e-3 {
        return any_field(along, around);
    }
    return left / size;
}

// ---- The start ----

fn source_of(number: u32) -> u32 {
    var low = 0u;
    var high = settings.sources;
    for (var round = 0u; round < 32u && high - low > 1u; round++) {
        let middle = (low + high) / 2u;
        if sources[middle].first <= number {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

fn begin(number: u32) -> Photon {
    var photon: Photon;
    photon.number = number;
    photon.sensor = NOWHERE;
    let source = sources[source_of(number)];
    photon.medium = source.medium;
    photon.wavelength = source.wavelength;
    var way = 0.0;
    if source.kind == CHERENKOV {
        // Evenly in one over the wavelength, and along the way. Then a part of those, by the sine of
        // the angle. Slow parts of the way and long waves have less.
        let axis = normalize(source.reach);
        let waves = 1.0 / settings.band;
        let fastest = max(source.beta.x, source.beta.y) * medium_at(source.medium).index;
        let most = 1.0 - 1.0 / (fastest * fastest);
        var cosine = 1.0;
        for (var i = 0u; i < 400u; i++) {
            let a = dice(&photon);
            let b = dice(&photon);
            way = a.x;
            photon.wavelength = 1.0 / mix(waves.y, waves.x, a.y);
            let speed = mix(source.beta.x, source.beta.y, way)
                * row_at(source.medium, photon.wavelength).index;
            cosine = 1.0 / speed;
            if b.x * most < 1.0 - cosine * cosine {
                break;
            }
        }
        cosine = min(cosine, 1.0);
        photon.along = turned(axis, cosine, dice(&photon).x);
        // The field lies in the plane of both ways.
        photon.field = field_after(axis, photon.along, 0.0);
    } else {
        let a = dice(&photon);
        way = a.x;
        if source.kind == BEAM {
            photon.along = normalize(source.reach);
            way = 0.0;
        } else if source.kind == CASCADE {
            // Where light of a shower goes that is too large to follow (Aartsen et al. 2013).
            let b = dice(&photon);
            let most = 1.0 - exp(-2.61 * pow(2.0, 0.39));
            let turn = pow(-log(1.0 - b.x * most) / 2.61, 1.0 / 0.39);
            photon.along = turned(normalize(source.reach), 1.0 - turn, b.y);
            way = 0.0;
        } else {
            photon.along = anywhere(dice(&photon));
        }
        photon.field = any_field(photon.along, a.y);
        if source.kind == CASCADE {
            let waves = 1.0 / settings.band;
            photon.wavelength = 1.0 / mix(waves.y, waves.x, dice(&photon).x);
        } else if source.kind == FLASH {
            let flash = medium_at(source.medium);
            let b = dice(&photon);
            let c = dice(&photon);
            let size = sqrt(2.0 * far(b.x)) * cos(TAU * b.y);
            photon.wavelength = clamp(flash.wavelength.x + size * flash.wavelength.y,
                FIRST_WAVE, FIRST_WAVE + WAVE_STEP * f32(WAVES - 1u));
            photon.time = far(c.x) * select(flash.times.y, flash.times.x, c.y < flash.share);
        }
    }
    if source.kind == BEAM || source.kind == CASCADE {
        photon.at = source.start;
        photon.time += source.time + source.lasting * dice(&photon).x;
    } else {
        photon.at = source.start + way * source.reach;
        photon.time += source.time + way * source.lasting;
    }
    if FLAT {
        photon.at.z = 0.0;
    }
    return photon;
}

// ---- What happens on the way ----

// A photon meets the surface of a thing. Gives its fate.
fn at_surface(photon: ptr<function, Photon>, part: u32) -> u32 {
    let thing = thing_at(part);
    let finish = finish_at(thing.finish);
    var normal = normal_at(thing, (*photon).at);
    let outwards = dot(normal, (*photon).along) > 0.0;
    // Against the photon.
    normal = select(normal, -normal, outwards);
    let d = dice(photon);
    if finish.kind == CLEAR {
        let beyond = select(thing.inside, thing.outside, outwards);
        if beyond == NOWHERE {
            return LEFT;
        }
        if beyond == (*photon).medium {
            return GOES_ON;
        }
        // Fresnel, for the field as it is.
        let n1 = row_at((*photon).medium, (*photon).wavelength).index;
        let n2 = row_at(beyond, (*photon).wavelength).index;
        let cos1 = min(1.0, -dot(normal, (*photon).along));
        let ratio = n1 / n2;
        let square = 1.0 - ratio * ratio * (1.0 - cos1 * cos1);
        var side = cross((*photon).along, normal);
        let size = length(side);
        side = select(any_field((*photon).along, 0.0), side / max(size, 1e-9), size > 1e-5);
        let up = cross(side, (*photon).along);
        let part_side = dot((*photon).field, side);
        let part_up = dot((*photon).field, up);
        var back = vec2(1.0, 1.0);
        let cos2 = sqrt(max(0.0, square));
        if square > 0.0 {
            back = vec2(
                (n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2),
                (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2),
            );
        }
        let share = part_side * part_side * back.x * back.x + part_up * part_up * back.y * back.y;
        var amounts: vec2<f32>;
        if square <= 0.0 || d.x < share {
            (*photon).along = normalize(reflect((*photon).along, normal));
            amounts = vec2(part_side * back.x, part_up * back.y);
        } else {
            (*photon).along = normalize(ratio * (*photon).along + (ratio * cos1 - cos2) * normal);
            (*photon).medium = beyond;
            let through = vec2(
                2.0 * n1 * cos1 / (n1 * cos1 + n2 * cos2),
                2.0 * n1 * cos1 / (n2 * cos1 + n1 * cos2),
            );
            amounts = vec2(part_side, part_up) * through;
        }
        let new_up = cross(side, (*photon).along);
        (*photon).field = field_after(side * amounts.x + new_up * amounts.y, (*photon).along, d.y);
        return GOES_ON;
    }
    if finish.kind == SENSOR {
        let sees = curve_at(finish.curve, (*photon).wavelength);
        if d.x < sees {
            (*photon).sensor = thing.sensor;
            let b = dice(photon);
            (*photon).blur = finish.blur * sqrt(2.0 * far(b.x)) * cos(TAU * b.y);
            return SEEN;
        }
        if d.x >= sees + (1.0 - sees) * finish.shine {
            (*photon).sensor = thing.sensor;
            return MISSED;
        }
    } else if d.x >= finish.shine {
        return STOPPED;
    }
    if finish.kind == MATTE {
        // Lambert's law. In a plane, the sine of the angle is even.
        let b = dice(photon);
        if FLAT {
            let sine = 2.0 * b.x - 1.0;
            let across = vec3(-normal.y, normal.x, 0.0);
            (*photon).along = normalize(normal * sqrt(max(0.0, 1.0 - sine * sine)) + across * sine);
        } else {
            (*photon).along = turned(normal, sqrt(1.0 - b.x), b.y);
        }
        (*photon).field = any_field((*photon).along, d.y);
    } else {
        (*photon).along = normalize(reflect((*photon).along, normal));
        (*photon).field = field_after(reflect((*photon).field, normal), (*photon).along, d.y);
    }
    return GOES_ON;
}

// To the next thing that happens.
fn go(photon: ptr<function, Photon>) -> u32 {
    let row = row_at((*photon).medium, (*photon).wavelength);
    let a = dice(photon);
    let b = dice(photon);
    let to_end = far_at(a.x, row.absorb);
    let to_turn = far_at(a.y, row.rayleigh + row.mie);
    let free = min(to_end, to_turn);
    let met = first_met((*photon).at, (*photon).along, settings.nearest, min(free, 1e9));
    let way = select(free, met.distance, met.distance >= 0.0);
    (*photon).events++;
    if met.distance < 0.0 && free > 1e8 {
        return LEFT;
    }
    (*photon).at += way * (*photon).along;
    (*photon).time += way * row.group / LIGHT;
    if FLAT {
        (*photon).at.z = 0.0;
    }
    if met.distance >= 0.0 {
        return at_surface(photon, met.part);
    }
    if to_end <= to_turn {
        return ABSORBED;
    }
    let old = (*photon).along;
    if b.x * (row.rayleigh + row.mie) < row.rayleigh {
        // Molecules send light out square to its field.
        for (var i = 0u; i < 60u; i++) {
            let new_along = anywhere(dice(photon));
            let part = dot(new_along, (*photon).field);
            if dice(photon).x < 1.0 - part * part {
                (*photon).along = new_along;
                break;
            }
        }
    } else {
        let d = dice(photon);
        var cosine: f32;
        let g = row.forward;
        if d.y < row.liu {
            // Liu's formula, made simpler.
            cosine = 2.0 * pow(d.x, (1.0 - g) / (1.0 + g)) - 1.0;
        } else if abs(g) < 1e-3 {
            cosine = 2.0 * d.x - 1.0;
        } else {
            // Henyey and Greenstein.
            let part = (1.0 - g * g) / (1.0 - g + 2.0 * g * d.x);
            cosine = (1.0 + g * g - part * part) / (2.0 * g);
        }
        (*photon).along = turned(old, clamp(cosine, -1.0, 1.0), b.y);
    }
    (*photon).field = field_after((*photon).field, (*photon).along, b.y);
    return GOES_ON;
}

// ---- What is kept ----

// Which way of those that are kept, or NOWHERE.
fn way_of(number: u32) -> u32 {
    if settings.every == 0u || number % settings.every != 0u {
        return NOWHERE;
    }
    let way = number / settings.every;
    return select(NOWHERE, way * (settings.room + 1u), way < settings.ways);
}

fn keep_corner(way: u32, corner: u32, photon: Photon) {
    if way != NOWHERE && corner < settings.room {
        kept[way + 1u + corner] = bitcast<vec4<u32>>(vec4(photon.at, photon.time));
    }
}

fn finish_photon(photon: ptr<function, Photon>, fate: u32) {
    atomicAdd(&tallies[fate], 1u);
    let number = (*photon).number;
    let way = way_of(number);
    if way != NOWHERE {
        // A photon that leaves goes on for a while.
        var corners = (*photon).events + 1u;
        if fate == LEFT && corners <= settings.room {
            let group = row_at((*photon).medium, (*photon).wavelength).group;
            kept[way + corners] = bitcast<vec4<u32>>(vec4((*photon).at + 1e3 * (*photon).along,
                (*photon).time + 1e3 * group / LIGHT));
        }
        kept[way] = bitcast<vec4<u32>>(vec4(f32(min(corners, settings.room)), (*photon).wavelength,
            f32(fate), f32(i32((*photon).sensor))));
    }
    let sensor = (*photon).sensor;
    if fate == SEEN {
        let time = max((*photon).time + (*photon).blur, 0.0);
        (*photon).time = time;
        let at = HEAD + 2u * sensor;
        atomicAdd(&tallies[at], 1u);
        // Floats that aren't negative are in the same order as their bits.
        atomicMin(&tallies[at + 1u], bitcast<u32>(time));
        if settings.bins > 0u {
            let bin = u32(clamp((time - settings.begin) / settings.width, 0.0, f32(settings.bins - 1u)));
            atomicAdd(&tallies[HEAD + 2u * settings.sensors + sensor * settings.bins + bin], 1u);
        }
    }
    let place = number - settings.first;
    if place < settings.piece {
        kept[settings.ends + place] = vec4(fate | ((*photon).events << 8u), sensor, bitcast<u32>((*photon).time),
            bitcast<u32>((*photon).wavelength));
    }
}

// ---- One after the other ----

@compute @workgroup_size(64)
fn at_once(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if index >= settings.count {
        return;
    }
    var photon = begin(settings.first + index);
    let way = way_of(photon.number);
    keep_corner(way, 0u, photon);
    var fate = GOES_ON;
    for (var i = 0u; i < 0xffffffffu && fate == GOES_ON; i++) {
        fate = go(&photon);
        keep_corner(way, photon.events, photon);
        if fate == GOES_ON && photon.events >= settings.events {
            fate = TIRED;
        }
    }
    finish_photon(&photon, fate);
}

// ---- In rounds, where those that still go on are packed together ----

// Photons are written over in place, and their lists say who goes on.
@group(0) @binding(5) var<storage, read_write> photons: array<Photon>;

// Everything but the lists, which others write at the same time.
fn keep_photon(slot: u32, photon: Photon) {
    photons[slot].at = photon.at;
    photons[slot].time = photon.time;
    photons[slot].along = photon.along;
    photons[slot].wavelength = photon.wavelength;
    photons[slot].field = photon.field;
    photons[slot].medium = photon.medium;
    photons[slot].number = photon.number;
    photons[slot].events = photon.events;
    photons[slot].thrown = photon.thrown;
    photons[slot].sensor = photon.sensor;
}

fn some_steps(start: Photon, slot: u32, half: u32) {
    var photon = start;
    let way = way_of(photon.number);
    var fate = GOES_ON;
    for (var i = 0u; i < settings.round && fate == GOES_ON; i++) {
        fate = go(&photon);
        keep_corner(way, photon.events, photon);
        if fate == GOES_ON && photon.events >= settings.events {
            fate = TIRED;
        }
    }
    if fate != GOES_ON {
        finish_photon(&photon, fate);
        return;
    }
    keep_photon(slot, photon);
    let place = atomicAdd(&tallies[GOING + half], 1u);
    photons[place].going[half] = slot;
}

@compute @workgroup_size(64)
fn first_round(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if index >= settings.count {
        return;
    }
    let photon = begin(settings.first + index);
    keep_corner(way_of(photon.number), 0u, photon);
    some_steps(photon, index, 0u);
}

fn next_round(id: vec3<u32>, groups: vec3<u32>, half: u32) {
    let index = id.x + id.y * groups.x * 64u;
    if index >= atomicLoad(&tallies[GOING + half]) {
        return;
    }
    let slot = photons[index].going[half];
    some_steps(photons[slot], slot, 1u - half);
}

@compute @workgroup_size(64)
fn even_round(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    next_round(id, groups, 0u);
}

@compute @workgroup_size(64)
fn odd_round(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    next_round(id, groups, 1u);
}

// How many work groups the next round needs.
@group(0) @binding(6) var<storage, read_write> sizes: array<u32>;

fn measure(half: u32) {
    let groups = (atomicLoad(&tallies[GOING + half]) + 63u) / 64u;
    let rows = (groups + 32767u) / 32768u;
    sizes[0] = select(32768u, groups, rows <= 1u);
    sizes[1] = max(rows, 1u);
    sizes[2] = 1u;
    atomicStore(&tallies[GOING + 1u - half], 0u);
}

@compute @workgroup_size(1)
fn measure_even() {
    measure(0u);
}

@compute @workgroup_size(1)
fn measure_odd() {
    measure(1u);
}
