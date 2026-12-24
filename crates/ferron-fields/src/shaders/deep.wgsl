// Water waves that each go at the speed of their length. A grid of complex numbers holds how
// high the surface is (real) and the potential of the flow there (imaginary).

struct Water {
    size: vec2<u32>,
    // The radians for each length of the longest wave along each axis.
    longest: vec2<f32>,
    // Where the middle of the first cell is.
    first: vec2<f32>,
    // How far the water carries everything along in a step.
    carried: vec2<f32>,
    // How deep the edges are that take in waves, in cells, or 0. How much they take in a step.
    margin: vec2<f32>,
    loss: f32,
    _pad: f32,
}

// Something that pushes on the water at one moment.
struct Kick {
    at: vec2<f32>,
    // The direction of its length.
    along: vec2<f32>,
    length: f32,
    width: f32,
    // What it does to the surface, and to the potential.
    level: f32,
    push: f32,
}

@group(0) @binding(0) var<uniform> water: Water;
@group(0) @binding(1) var<storage, read_write> field: array<vec2<f32>>;
// For the waves of each length and half a step: two shears that together turn the surface and
// the potential into each other. A shear loses nothing to rounding on average.
@group(0) @binding(2) var<storage, read> shears: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> kicks: array<Kick>;
// The first kick of each step, and the one after its last.
@group(0) @binding(4) var<storage, read> spans: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> clock: array<u32>;
@group(0) @binding(6) var<storage, read_write> levels: array<f32>;

fn times(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// exp(-i angle)
fn turned(angle: f32) -> vec2<f32> {
    return vec2(cos(angle), -sin(angle));
}

// What the kicks of this step do to a wave: to the surface, and to the potential.
fn kicked(wave: vec2<f32>) -> vec4<f32> {
    var sum = vec4(0.0);
    let span = spans[clock[0]];
    for (var i = span.x; i < span.y; i++) {
        let kick = kicks[i];
        let half = 0.5 * dot(wave, kick.along) * kick.length;
        var shape = exp(-0.25 * dot(wave, wave) * kick.width * kick.width);
        if abs(half) > 1e-3 {
            shape *= sin(half) / half;
        }
        let there = shape * turned(dot(wave, kick.at - water.first));
        sum += vec4(kick.level * there, kick.push * there);
    }
    return sum;
}

@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.xy;
    if any(at >= water.size) {
        return;
    }
    // The wave that goes the other way. The two together are what is real.
    let mirrored = (water.size - at) % water.size;
    let i = at.x + water.size.x * at.y;
    let j = mirrored.x + water.size.x * mirrored.y;
    if i > j {
        return;
    }
    let own = field[i];
    let other = field[j] * vec2(1.0, -1.0);
    var level = 0.5 * (own + other);
    let apart = 0.5 * (own - other);
    var push = vec2(apart.y, -apart.x);

    let folded = min(at, water.size - at);
    let shear = shears[folded.x + (water.size.x / 2u + 1u) * folded.y];
    let signed = select(vec2<f32>(at), vec2<f32>(at) - vec2<f32>(water.size), at > water.size / 2u);
    let wave = signed * water.longest;
    // The shortest waves on the grid can't tell left from right.
    let shortest = any(2u * at == water.size & (water.size > vec2(1u)));

    level += shear.x * push;
    push -= shear.y * level;
    level += shear.x * push;
    if i != 0u && !shortest {
        let kick = kicked(wave);
        level += kick.xy;
        push += kick.zw;
    }
    level += shear.x * push;
    push -= shear.y * level;
    level += shear.x * push;
    if !shortest && any(water.carried != vec2(0.0)) {
        let carried = turned(dot(wave, water.carried));
        level = times(level, carried);
        push = times(push, carried);
    }

    // The way back multiplies by the number of cells.
    let scale = 1.0 / f32(water.size.x * water.size.y);
    level *= scale;
    push *= scale;
    field[i] = level + vec2(-push.y, push.x);
    field[j] = level * vec2(1.0, -1.0) + vec2(push.y, push.x);
}

@compute @workgroup_size(1)
fn tick() {
    clock[0]++;
}

// Take in waves near the edges.
@compute @workgroup_size(64)
fn fade(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.xy;
    if any(at >= water.size) {
        return;
    }
    let near = min(vec2<f32>(at), vec2<f32>(water.size - 1u - at)) + 0.5;
    var deep = vec2(0.0);
    for (var axis = 0u; axis < 2u; axis++) {
        if water.margin[axis] > 0.0 {
            deep[axis] = max(1.0 - near[axis] / water.margin[axis], 0.0);
        }
    }
    let part = dot(deep * deep, vec2(1.0));
    let i = at.x + water.size.x * at.y;
    field[i] *= exp(-water.loss * part);
}

@compute @workgroup_size(64)
fn split(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= water.size) {
        return;
    }
    let i = id.x + water.size.x * id.y;
    levels[i] = field[i].x;
}
