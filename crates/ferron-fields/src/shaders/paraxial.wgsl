// Light that goes almost straight ahead: a grid of complex numbers across its way, and the way in
// the place of time. Before this comes SKIP, how many cells along x and y become one in a slice.

struct Beam {
    size: vec2<u32>,
    spacing: f32,
    // The radians for each unit of length in the matter.
    wave: f32,
    // By what part the index grows with a brightness of 1, and the brightness at which it has only
    // grown half as much as it would without an end to it.
    bend: f32,
    full: f32,
    // What part of the field the matter leaves in half a step.
    left: f32,
    dents: u32,
    // How deep the edges are that take in light, in cells, or 0. How much they take in for each unit
    // of length.
    margin: vec2<f32>,
    edge: f32,
    // How bright light stays in the edges, or 0 if they only take it in.
    rest: f32,
}

// A place with another index: soft at the edge, and as long as `along` to both sides.
struct Dent {
    at: vec2<f32>,
    along: vec2<f32>,
    // How much further to the side it gets for each unit of length ahead.
    slope: vec2<f32>,
    width: f32,
    depth: f32,
}

@group(0) @binding(0) var<uniform> beam: Beam;
@group(0) @binding(1) var<storage, read_write> field: array<vec2<f32>>;
// How far ahead a push goes, and 1 if that is half a step, or 0 if it is a whole one.
@group(0) @binding(2) var<uniform> stride: vec4<f32>;
// What each wave turns by in a step: those along x, and then those along y.
@group(0) @binding(3) var<storage, read> turns: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> dents: array<Dent>;
// How far ahead of the dents each push is.
@group(0) @binding(5) var<storage, read> places: array<f32>;
@group(0) @binding(6) var<storage, read_write> clock: array<u32>;
// The brightness, and then the phase from -pi to pi.
@group(0) @binding(7) var<storage, read_write> views: array<f32>;
@group(0) @binding(8) var<storage, read_write> rows: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> totals: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> slices: array<f32>;
// By what part the index is different in each cell, besides the dents.
@group(0) @binding(11) var<storage, read> ground: array<f32>;

const TAU = 6.283185307179586;

fn times(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// A sheet of light is at y = 0.
fn place(at: vec2<u32>) -> vec2<f32> {
    let middle = (vec2<f32>(at) + 0.5) * beam.spacing;
    return vec2(middle.x, select(middle.y, 0.0, beam.size.y == 1u));
}

// By what part the index is different at a place, and how that changes along both axes.
fn dented(at: vec2<f32>, ahead: f32) -> vec3<f32> {
    var sum = vec3(0.0);
    for (var i = 0u; i < beam.dents; i++) {
        let dent = dents[i];
        var away = at - dent.at - ahead * dent.slope;
        let long = dot(dent.along, dent.along);
        if long > 0.0 {
            away -= clamp(dot(away, dent.along) / long, -1.0, 1.0) * dent.along;
        }
        let part = away / dent.width;
        let depth = dent.depth * exp(-dot(part, part));
        sum += vec3(depth, -2.0 * depth * part / dent.width);
    }
    return sum;
}

// By what part light makes the index grow.
fn grown(bright: f32) -> f32 {
    return beam.bend * bright / (1.0 + bright / beam.full);
}

// What the index does to light, and what takes it in.
@compute @workgroup_size(64)
fn push(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.xy;
    if any(at >= beam.size) {
        return;
    }
    let i = at.x + beam.size.x * at.y;
    let value = field[i];
    let bright = dot(value, value);
    let near = min(vec2<f32>(at), vec2<f32>(beam.size - 1u - at)) + 0.5;
    var deep = vec2(0.0);
    for (var axis = 0u; axis < 2u; axis++) {
        if beam.margin[axis] > 0.0 {
            deep[axis] = max(1.0 - near[axis] / beam.margin[axis], 0.0);
        }
    }
    var less = select(beam.left * beam.left, beam.left, stride.y == 1.0);
    let edge = beam.edge * dot(deep * deep, vec2(1.0)) * stride.x;
    if edge > 0.0 && beam.rest <= 0.0 {
        less *= exp(-edge);
    } else if edge > 0.0 {
        // The brightness b goes as b' = 2 e b (1 - b / rest).
        less /= sqrt(mix(bright / beam.rest, 1.0, exp(-2.0 * edge)));
    }
    // Light gets weaker on the way, so the index is a mean over it (Simpson's rule).
    let grows = (grown(bright) + 4.0 * grown(bright * less) + grown(bright * less * less)) / 6.0;
    let index = grows + ground[i] + dented(place(at), places[clock[0]]).x;
    let angle = beam.wave * index * stride.x;
    // Rounding would take a little of the light in each step, so the size of the turn is set right.
    let turn = vec2(cos(angle), sin(angle));
    field[i] = less * (1.5 - 0.5 * dot(turn, turn)) * times(value, turn);
}

@compute @workgroup_size(1)
fn tick() {
    clock[0]++;
}

// How light spreads: each wave in the picture goes at its own angle.
@compute @workgroup_size(64)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.xy;
    if any(at >= beam.size) {
        return;
    }
    let i = at.x + beam.size.x * at.y;
    // The way back multiplies by the number of cells.
    let scale = 1.0 / f32(beam.size.x * beam.size.y);
    let turn = times(turns[at.x], turns[beam.size.x + at.y]);
    field[i] = scale * times(field[i], turn);
}

@compute @workgroup_size(64)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= beam.size) {
        return;
    }
    let i = id.x + beam.size.x * id.y;
    let value = field[i];
    views[i] = dot(value, value);
    views[i + beam.size.x * beam.size.y] = atan2(value.y, value.x);
}

// How far the phase goes from one cell to another, from -pi to pi.
fn step_of(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return atan2(a.x * b.y - a.y * b.x, dot(a, b));
}

struct Sums {
    // The brightness, the highest one, and how the dents are pushed.
    first: vec4<f32>,
    // Vortices that turn left and right, and how much brighter light makes the index, times itself.
    second: vec4<f32>,
}

fn joined(a: Sums, b: Sums) -> Sums {
    return Sums(
        vec4(a.first.x + b.first.x, max(a.first.y, b.first.y), a.first.zw + b.first.zw),
        a.second + b.second,
    );
}

@compute @workgroup_size(64)
fn add_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let y = id.x;
    if y >= beam.size.y {
        return;
    }
    let above = (y + 1u) % beam.size.y;
    var sum: Sums;
    for (var x = 0u; x < beam.size.x; x++) {
        let next = (x + 1u) % beam.size.x;
        let a = field[x + beam.size.x * y];
        let b = field[next + beam.size.x * y];
        let c = field[next + beam.size.x * above];
        let d = field[x + beam.size.x * above];
        let bright = dot(a, a);
        let dent = dented(place(vec2(x, y)), 0.0);
        let turn = (step_of(a, b) + step_of(b, c) + step_of(c, d) + step_of(d, a)) / TAU;
        // The ends have no neighbours, and in the edges there is hardly any light.
        let at = vec2<f32>(vec2(x, y)) + 1.0;
        let inside = next > x && above > y
            && all(at > beam.margin) && all(at < vec2<f32>(beam.size) - beam.margin);
        sum = joined(sum, Sums(
            vec4(bright, bright, -bright * dent.yz),
            vec4(
                select(0.0, 1.0, inside && turn > 0.5),
                select(0.0, 1.0, inside && turn < -0.5),
                bright * bright,
                bright * (dent.x + ground[x + beam.size.x * y]),
            ),
        ));
    }
    rows[2u * y] = sum.first;
    rows[2u * y + 1u] = sum.second;
}

@compute @workgroup_size(1)
fn add_all() {
    var sum: Sums;
    for (var y = 0u; y < beam.size.y; y++) {
        sum = joined(sum, Sums(rows[2u * y], rows[2u * y + 1u]));
    }
    totals[0] = sum.first;
    totals[1] = sum.second;
}

// Keep the brightness as one slice of the whole beam. `clock[1]` is which one is next.
@compute @workgroup_size(64)
fn slice(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = (beam.size + SKIP - 1u) / SKIP;
    if any(id.xy >= size) {
        return;
    }
    let many = arrayLength(&slices) / (size.x * size.y);
    var sum = 0.0;
    var many_cells = 0.0;
    for (var y = 0u; y < SKIP; y++) {
        for (var x = 0u; x < SKIP; x++) {
            let at = SKIP * id.xy + vec2(x, y);
            if all(at < beam.size) {
                let value = field[at.x + beam.size.x * at.y];
                sum += dot(value, value);
                many_cells += 1.0;
            }
        }
    }
    slices[(clock[1] % many * size.y + id.y) * size.x + id.x] = sum / many_cells;
}

@compute @workgroup_size(1)
fn next_slice() {
    clock[1]++;
}
