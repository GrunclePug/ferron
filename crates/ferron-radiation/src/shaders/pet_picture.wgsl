// The picture that explains a list of pairs best: steps of the ordered subsets method with time of flight,
// pair by pair.
//
// Before this comes `pet_ring.wgsl`.

struct Settings {
    ring: Ring,
    cells: vec3<u32>,
    bodies: u32,
    cell: f32,
    spread: f32,        // how far along its line a pair may have been: a standard deviation [m]. 0 for any.
    stop: f32,          // what the crystals stop on a metre
    part: u32,          // of the pairs, or 8 for all
    turn: u32,          // for random numbers
    room: u32,
    pairs: u32,         // that each invocation looks at
    correct: u32,       // whether pairs that were turned are expected
    whole: f32,         // the sum of the weights on a line that ends nowhere
    many: f32,          // cells in the picture
    share: f32,         // what `improve` multiplies with
    radius: f32,        // nothing is further from the axis [m]
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> tally: array<u32>;
@group(0) @binding(3) var<storage, read> picture: array<f32>;
@group(0) @binding(4) var<storage, read_write> sums: array<atomic<u32>>;
// For each bin of lines, how many turned pairs a line expects, in the unit of what it expects from the
// picture.
@group(0) @binding(5) var<storage, read> haze: array<f32>;
@group(0) @binding(6) var<storage, read> bodies: array<Body>;
// What each matter stops on a metre at 511 keV.
@group(0) @binding(7) var<storage, read> stops: array<vec4<f32>>;
// For each bin of lines, how many pairs of a tracer that is everywhere come through.
@group(0) @binding(8) var<storage, read_write> open: array<atomic<u32>>;

const MOST_STEPS = 700u;
// Weights are added up as whole numbers, so that their order doesn't matter.
const UNIT = 65536.0;
const MOST_BODIES = 24u;
const OPEN_UNIT = 4096.0;

struct Line {
    start: vec3<f32>,
    way: vec3<f32>,
    long: f32,
    middle: f32,        // the most likely place on it
    from_far: f32,
    to_far: f32,
}

// A line between random places in both crystals, so that many of them are as wide as what they see.
fn line_of(seen: Seen, words: vec2<u32>) -> Line {
    let key = words ^ vec2(settings.turn * 0x9E3779B9u, 0u);
    let a = fraction(random_at(key, vec2(1u, 0u)));
    let b = fraction(random_at(key, vec2(2u, 0u)));
    let c = fraction(random_at(key, vec2(3u, 0u)));
    // Most photons are stopped at the near end.
    let deep = -log(1.0 - c * (1.0 - exp(-settings.stop * settings.ring.size.z))) / settings.stop;
    let start = in_crystal(settings.ring, seen.a, 2.0 * a - 1.0, deep.x);
    let end = in_crystal(settings.ring, seen.b, 2.0 * b - 1.0, deep.y);
    var line: Line;
    line.start = start;
    line.long = length(end - start);
    line.way = (end - start) / line.long;
    line.middle = 0.5 * (line.long + LIGHT * seen.late);
    // The part of it in the picture.
    let half = 0.5 * settings.cell * vec3<f32>(settings.cells);
    let slope = 1.0 / select(line.way, vec3(1e-9), abs(line.way) < vec3(1e-9));
    let low = (-half - start) * slope;
    let high = (half - start) * slope;
    let first = min(low, high);
    let last = max(low, high);
    line.from_far = max(first.x, max(first.y, first.z));
    line.to_far = min(last.x, min(last.y, last.z));
    if settings.spread > 0.0 {
        line.from_far = max(line.from_far, line.middle - 3.0 * settings.spread);
        line.to_far = min(line.to_far, line.middle + 3.0 * settings.spread);
    }
    return line;
}

fn cell_at(place: vec3<f32>) -> u32 {
    let at = vec3<i32>(floor(place / settings.cell + 0.5 * vec3<f32>(settings.cells)));
    if any(at < vec3(0)) || any(at >= vec3<i32>(settings.cells)) {
        return 0xFFFFFFFFu;
    }
    let cell = vec3<u32>(at);
    return (cell.z * settings.cells.y + cell.y) * settings.cells.x + cell.x;
}

fn weight(far: f32) -> f32 {
    if settings.spread <= 0.0 {
        return 1.0;
    }
    let off = far / settings.spread;
    return exp(-0.5 * off * off);
}

// The share of photon pairs that get along a whole line: each piece counts for the last body around it.
fn gets_through(line: Line) -> f32 {
    var spans: array<vec2<f32>, MOST_BODIES>;
    var stop: array<f32, MOST_BODIES>;
    var hits = 0u;
    for (var i = 0u; i < settings.bodies && hits < MOST_BODIES; i++) {
        let span = span_of(bodies[i], line.start, line.way);
        if span.x < span.y {
            spans[hits] = span;
            let matter = bodies[i].matter;
            stop[hits] = stops[matter / 4u][matter % 4u];
            hits++;
        } else if i == 0u {
            return 1.0;
        }
    }
    var sum = 0.0;
    var at = spans[0].x;
    let end = spans[0].y;
    for (var i = 0u; i < 4u * MOST_BODIES && at < end; i++) {
        var top = 0u;
        for (var hit = hits - 1u; hit > 0u; hit--) {
            if spans[hit].x <= at && at < spans[hit].y {
                top = hit;
                break;
            }
        }
        var next = min(spans[top].y, end);
        for (var hit = top + 1u; hit < hits; hit++) {
            if spans[hit].x > at {
                next = min(next, spans[hit].x);
            }
        }
        sum += (next - at) * stop[top];
        at = next;
    }
    return exp(-sum);
}

fn add(line: Line, shift: f32, value: f32) {
    let count = min(u32(max((line.to_far - line.from_far) / settings.cell - shift + 1.0, 0.0)), MOST_STEPS);
    for (var i = 0u; i < count; i++) {
        let far = line.from_far + (f32(i) + shift) * settings.cell;
        let cell = cell_at(line.start + far * line.way);
        if cell != 0xFFFFFFFFu {
            atomicAdd(&sums[cell], u32(weight(far - line.middle) * value * UNIT + 0.5));
        }
    }
}

// Pairs of a tracer that is everywhere, with nothing in the way, say how well each cell is seen. What is
// in the way now takes its part.
@compute @workgroup_size(64)
fn see(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= min(tally[0], settings.room) {
        return;
    }
    let words = pairs[id.x];
    let seen = unpack(words);
    let line = line_of(seen, words);
    let share = gets_through(line);
    add(line, fraction(random_at(words, vec2(4u, settings.turn))).x, share);
    let bin = line_bin(settings.ring, seen);
    if bin.x >= 0 {
        atomicAdd(&open[bin_number(vec4<u32>(bin))], u32(share * OPEN_UNIT + 0.5));
    }
}

// Compare a part of the pairs with the picture, and add up what is missing along their lines.
@compute @workgroup_size(64)
fn compare(@builtin(global_invocation_id) id: vec3<u32>) {
    let end = min(tally[0], settings.room);
    for (var k = 0u; k < settings.pairs; k++) {
        let i = id.x * settings.pairs + k;
        if i >= end {
            return;
        }
        let words = pairs[i];
        let seen = unpack(words);
        if settings.part < 8u && seen.part != settings.part {
            continue;
        }
        var expected = 0.0;
        if settings.correct == 1u {
            let bin = line_bin(settings.ring, seen);
            if bin.x < 0 {
                continue;
            }
            expected = haze[bin_number(vec4<u32>(bin))];
        }
        let line = line_of(seen, words);
        let shift = fraction(random_at(words, vec2(4u, settings.turn))).x;
        let count = min(u32(max((line.to_far - line.from_far) / settings.cell - shift + 1.0, 0.0)), MOST_STEPS);
        for (var step = 0u; step < count; step++) {
            let far = line.from_far + (f32(step) + shift) * settings.cell;
            let cell = cell_at(line.start + far * line.way);
            if cell != 0xFFFFFFFFu {
                expected += weight(far - line.middle) * picture[cell];
            }
        }
        if expected > 0.0 {
            add(line, shift, min(settings.whole / expected, 1000.0));
        }
    }
}
