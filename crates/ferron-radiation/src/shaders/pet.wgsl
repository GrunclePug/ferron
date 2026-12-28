// Decays in a ring of crystals, one for each invocation: where the positron ends, and both photons until
// they are gone or a crystal has seen them.
//
// Before this comes `pet_ring.wgsl`.

struct Settings {
    ring: Ring,
    block: vec2<u32>,       // crystals that are read together
    window: vec2<f32>,      // energies that count [MeV]
    seed: u32,
    first: u32,             // number of the first decay, lower and upper half
    first_high: u32,
    decays: u32,
    bodies: u32,
    sources: u32,           // bodies with a tracer
    room: u32,              // for pairs
    crystal: u32,           // which matter the crystals are
    least: f32,             // a photon with less than this [MeV] is never seen
    energy_blur: f32,       // standard deviation at 1 MeV, which grows like the root
    time_blur: f32,         // of one photon [ns]
    apart: f32,             // standard deviation of the angle between the photons, across one axis
    aim: f32,               // the steepest way of a photon, as the cosine to z. 1 for all.
    now: f32,               // what the crystals write down as the time
    _pad: vec2<f32>,
    // Of the grid in `nearby`: its lower corner, cells for each metre, and how many there are.
    low: vec3<f32>,
    _pad2: f32,
    scale: vec3<f32>,
    _pad3: f32,
    cells: vec3<u32>,
    _pad4: u32,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
// For each matter and keV: how often a photon meets something on a metre, and the share of these where it
// is swallowed. Then for each keV the most of any matter but the crystals. Then how far positrons get, in
// equal shares. Then for each source the share of all up to it, and its body.
@group(0) @binding(2) var<storage, read> tables: array<f32>;
@group(0) @binding(3) var<storage, read_write> pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> tally: array<atomic<u32>>;
// For each crystal how many photons it saw, and when the last came, as the bits of a float.
@group(0) @binding(5) var<storage, read_write> crystals: array<atomic<u32>>;
// For each bin of lines: pairs that came straight, and those that didn't.
@group(0) @binding(6) var<storage, read_write> shares: array<atomic<u32>>;
// See `Nearby`.
@group(0) @binding(7) var<storage, read> nearby: array<u32>;

const ENERGIES = 512u;
const REACHES = 256u;
const ELECTRON = 0.51099895;
const PARTS = 8u;
const SURE = 0x80000000u;

// Places in `tally`.
const PAIRS = 0u;
const TURNED = 1u;
const FIRST_LOST = 2u;
const SECOND_LOST = 3u;

var<private> key: vec2<u32>;
var<private> count: vec2<u32>;

fn roll2() -> vec2<f32> {
    count.x++;
    // Neither 0 nor 1.
    return fraction(random_at(key, count)) + 0x1p-25;
}

fn normal2() -> vec2<f32> {
    let dice = roll2();
    let size = sqrt(-2.0 * log(dice.x));
    return size * vec2(cos(TAU * dice.y), sin(TAU * dice.y));
}

fn contains(body: u32, at: vec4<f32>) -> bool {
    let p = vec3(dot(bodies[body].x, at), dot(bodies[body].y, at), dot(bodies[body].z, at));
    let shape = bodies[body].shape;
    if shape == BALL {
        return dot(p, p) <= 1.0;
    }
    if shape == BLOCK {
        return all(abs(p) <= vec3(1.0));
    }
    return dot(p.xy, p.xy) <= 1.0 && abs(p.z) <= 1.0;
}

// The body that counts at a place, or the number of bodies.
fn body_at(place: vec3<f32>) -> u32 {
    let cell = min(vec3<u32>(max((place - settings.low) * settings.scale, vec3(0.0))), settings.cells - 1u);
    let first = nearby[cell.x + settings.cells.x * (cell.y + settings.cells.y * cell.z)];
    for (var next = first; next < arrayLength(&nearby); next++) {
        let word = nearby[next];
        // Nothing covers this one here.
        if word >= SURE {
            return word - SURE;
        }
        if contains(word, vec4(place, 1.0)) {
            return word;
        }
    }
    return settings.bodies;
}

struct Rates {
    whole: f32,
    swallowed: f32,
}

fn rates_of(matter: u32, energy: f32) -> Rates {
    let at = clamp(energy * 1000.0, 1.0, f32(ENERGIES) - 1.001);
    let low = u32(at);
    let row = 2u * (matter * ENERGIES + low);
    let t = at - f32(low);
    return Rates(mix(tables[row], tables[row + 2u], t), mix(tables[row + 1u], tables[row + 3u], t));
}

fn any_direction() -> vec3<f32> {
    let dice = roll2();
    let round = vec2(cos(TAU * dice.x), sin(TAU * dice.x));
    if settings.ring.is_flat == 1u {
        return vec3(round, 0.0);
    }
    let z = (2.0 * dice.y - 1.0) * settings.aim;
    return vec3(round * sqrt(max(1.0 - z * z, 0.0)), z);
}

fn turned(way: vec3<f32>, cosine: f32) -> vec3<f32> {
    let sine = sqrt(max(1.0 - cosine * cosine, 0.0));
    let around = TAU * roll2().x;
    if settings.ring.is_flat == 1u {
        let side = select(-sine, sine, around < 0.5 * TAU);
        return normalize(vec3(way.x * cosine - way.y * side, way.y * cosine + way.x * side, 0.0));
    }
    let other = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(way.x) < 0.6);
    let a = normalize(cross(way, other));
    let b = cross(way, a);
    return normalize(way * cosine + (a * cos(around) + b * sin(around)) * sine);
}

// Klein and Nishina, sampled like Butcher and Messel did: the share of energy that stays with the photon.
fn compton(energy: f32) -> f32 {
    let k = energy / ELECTRON;
    let least = 1.0 / (1.0 + 2.0 * k);
    let logs = -log(least);
    let squares = 0.5 * (1.0 - least * least);
    var share = 1.0;
    for (var i = 0; i < 40; i++) {
        let dice = roll2();
        if dice.x * (logs + squares) < logs {
            share = exp(-logs * dice.y);
        } else {
            share = sqrt(least * least + (1.0 - least * least) * dice.y);
        }
        let t = (1.0 - share) / (k * share);
        if roll2().x < 1.0 - share * t * (2.0 - t) / (1.0 + share * share) {
            break;
        }
    }
    return share;
}

// Where something decays: any point of a source that no later body covers.
fn source() -> vec3<f32> {
    let begin = settings.crystal * 2u * ENERGIES + 3u * ENERGIES + REACHES;
    var place = vec3(0.0);
    for (var i = 0; i < 200; i++) {
        let choice = roll2().x;
        // The first one with a share that is large enough.
        var own = 0u;
        var last = settings.sources - 1u;
        for (var round = 0u; round < 32u && own < last; round++) {
            let middle = (own + last) / 2u;
            if tables[begin + 2u * middle] < choice {
                own = middle + 1u;
            } else {
                last = middle;
            }
        }
        let number = u32(tables[begin + 2u * own + 1u]);
        let body = bodies[number];
        let dice = roll2();
        let more = roll2();
        var at: vec3<f32>;
        if body.shape == BLOCK {
            at = 2.0 * vec3(dice, more.x) - 1.0;
        } else if body.shape == BALL && settings.ring.is_flat == 0u {
            let z = 2.0 * dice.y - 1.0;
            let round = sqrt(max(1.0 - z * z, 0.0));
            at = pow(more.x, 1.0 / 3.0) * vec3(round * cos(TAU * dice.x), round * sin(TAU * dice.x), z);
        } else {
            at = vec3(sqrt(dice.y) * vec2(cos(TAU * dice.x), sin(TAU * dice.x)), 2.0 * more.x - 1.0);
        }
        // The rows of the matrix are the axes over the sizes, and the axes are square to each other.
        place = body.center;
        for (var axis = 0u; axis < 3u; axis++) {
            var row = body.x.xyz;
            if axis == 1u {
                row = body.y.xyz;
            } else if axis == 2u {
                row = body.z.xyz;
            }
            place += at[axis] * row / dot(row, row);
        }
        if settings.ring.is_flat == 1u {
            place.z = 0.0;
        }
        if body_at(place) == number {
            break;
        }
    }
    return place;
}

struct Arrived {
    crystal: u32,
    time: f32,
    turned: bool,
    seen: bool,
}

const ROOM = 8u;

// Follow a photon. What it leaves in crystals adds up, and a block of them says when, where and how much.
fn follow(start: vec3<f32>, direction: vec3<f32>) -> Arrived {
    let ring = settings.ring;
    var place = start;
    var way = direction;
    var energy = ELECTRON;
    var far = 0.0;
    var was_turned = false;
    var hit: array<u32, ROOM>;
    var left: array<f32, ROOM>;
    var when: array<f32, ROOM>;
    var hits = 0u;
    var sum = 0.0;
    for (var turn = 0; turn < 60; turn++) {
        let within = span_of(bodies[0], place, way);
        let outer = round_part(vec3(place.xy, 0.0) / ring.outside, vec3(way.xy, 0.0) / ring.outside);
        let inner = round_part(vec3(place.xy, 0.0) / ring.radius, vec3(way.xy, 0.0) / ring.radius);
        var ends = vec2(-1e30, 1e30);
        if abs(way.z) > 1e-9 {
            let a = (-ring.half_long - place.z) / way.z;
            let b = (ring.half_long - place.z) / way.z;
            ends = vec2(min(a, b), max(a, b));
        }
        let hollow = inner.x < inner.y;
        var met = 0u;
        var own = NO_CRYSTAL;
        for (var stage = 0u; stage < 3u && met == 0u; stage++) {
            // The ring, then the bodies in it, and the ring on the other side.
            var part = vec2(max(outer.x, ends.x), min(outer.y, ends.y));
            if stage == 1u {
                part = within;
            } else if stage == 0u {
                part.y = select(part.y, min(part.y, inner.x), hollow);
            } else if hollow {
                part.x = max(part.x, inner.y);
            } else {
                break;
            }
            var at = max(part.x, 0.0);
            if at >= part.y {
                continue;
            }
            // Woodcock's way: steps as short as in the densest matter, where nothing happens at first
            // in others.
            var most: f32;
            if stage == 1u {
                let row = min(u32(energy * 1000.0), ENERGIES - 1u);
                most = tables[(settings.crystal + 1u) * 2u * ENERGIES + row];
            } else {
                most = rates_of(settings.crystal, energy).whole;
            }
            for (var i = 0; i < 400; i++) {
                let dice = roll2();
                at -= log(dice.x) / most;
                if at >= part.y {
                    break;
                }
                let point = place + at * way;
                if stage == 1u {
                    let body = body_at(point);
                    if body < settings.bodies
                        && dice.y * most < rates_of(bodies[body].matter, energy).whole {
                        met = 1u + bodies[body].matter;
                    }
                } else {
                    own = crystal_at(ring, point);
                    if own != NO_CRYSTAL {
                        met = 1u + settings.crystal;
                    }
                }
                if met > 0u {
                    place = point;
                    far += at;
                    break;
                }
            }
        }
        if met == 0u {
            break;
        }
        let swallowed = roll2().x < rates_of(met - 1u, energy).swallowed;
        let share = select(compton(energy), 0.0, swallowed);
        if met - 1u == settings.crystal {
            // What is too weak to get to another crystal stays.
            var stays = energy * (1.0 - share);
            if energy - stays < 0.02 {
                stays = energy;
            }
            var k = 0u;
            for (; k < hits && hit[k] != own; k++) {}
            if k < ROOM {
                if k == hits {
                    hit[k] = own;
                    left[k] = 0.0;
                    when[k] = far / LIGHT;
                    hits++;
                }
                left[k] += stays;
            }
            sum += stays;
            if stays == energy {
                break;
            }
        } else if swallowed {
            break;
        } else if hits == 0u {
            was_turned = true;
        }
        let kept = share * energy;
        if kept + sum < settings.least {
            break;
        }
        way = turned(way, 1.0 - ELECTRON * (1.0 / kept - 1.0 / energy));
        energy = kept;
    }
    var arrived = Arrived(0u, 0.0, was_turned, false);
    // The block with the most, and in it the crystal with the most.
    var best = 0.0;
    let around = ring.modules.x * ring.crystals.x;
    for (var i = 0u; i < hits; i++) {
        let own = vec2(hit[i] % around, hit[i] / around) / settings.block;
        var whole = 0.0;
        var first = 1e30;
        var most = i;
        for (var k = 0u; k < hits; k++) {
            if all(vec2(hit[k] % around, hit[k] / around) / settings.block == own) {
                whole += left[k];
                first = min(first, when[k]);
                if left[k] > left[most] {
                    most = k;
                }
            }
        }
        if whole > best {
            best = whole;
            arrived.crystal = hit[most];
            arrived.time = first;
        }
    }
    if best > 0.0 {
        let blur = normal2();
        best += settings.energy_blur * sqrt(best) * blur.x;
        arrived.time += settings.time_blur * blur.y;
        arrived.seen = best >= settings.window.x && best <= settings.window.y;
    }
    return arrived;
}

fn mark(crystal: u32) {
    atomicAdd(&crystals[2u * crystal], 1u);
    // Floats above 0 have the same order as their bits.
    atomicMax(&crystals[2u * crystal + 1u], bitcast<u32>(settings.now));
}

@compute @workgroup_size(64)
fn decay(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let own = id.x + id.y * groups.x * 64u;
    if own >= settings.decays {
        return;
    }
    let number = settings.first + own;
    let high = settings.first_high + select(0u, 1u, number < own);
    key = vec2(number, settings.seed);
    count = vec2(0u, high);

    var place = source();
    let at = roll2().x * f32(REACHES - 1u);
    let reaches = settings.crystal * 2u * ENERGIES + 3u * ENERGIES + u32(at);
    let reach = mix(tables[reaches], tables[reaches + 1u], fract(at));
    let positron = roll2();
    let round = vec2(cos(TAU * positron.x), sin(TAU * positron.x));
    if settings.ring.is_flat == 1u {
        place += reach * vec3(round, 0.0);
    } else {
        let z = 2.0 * positron.y - 1.0;
        place += reach * vec3(round * sqrt(max(1.0 - z * z, 0.0)), z);
    }

    let way = any_direction();
    let first = follow(place, way);
    if !first.seen {
        atomicAdd(&tally[FIRST_LOST], 1u);
        return;
    }
    mark(first.crystal);
    // An electron that wasn't quite at rest: the photons aren't quite opposite.
    let off = settings.apart * normal2();
    var a = vec3(-way.y, way.x, 0.0);
    var b = vec3(0.0);
    if settings.ring.is_flat == 0u {
        let other = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(way.x) < 0.6);
        a = normalize(cross(way, other));
        b = cross(way, a);
    }
    let second = follow(place, normalize(off.x * a + off.y * b - way));
    if !second.seen {
        atomicAdd(&tally[SECOND_LOST], 1u);
        return;
    }
    mark(second.crystal);
    let was_turned = first.turned || second.turned;
    let seen = Seen(first.crystal, second.crystal, first.time - second.time, number % PARTS, was_turned);
    let bin = line_bin(settings.ring, seen);
    if bin.x >= 0 {
        atomicAdd(&shares[2u * bin_number(vec4<u32>(bin)) + u32(was_turned)], 1u);
    }
    if was_turned {
        atomicAdd(&tally[TURNED], 1u);
    }
    let slot = atomicAdd(&tally[PAIRS], 1u);
    if slot < settings.room {
        pairs[slot] = pack(seen);
    }
}
