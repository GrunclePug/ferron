// How dense clouds are at each place, for those that have a depth. Places are in metres: to the east and to the south
// of the middle of the world, and over the flat bottom of the clouds.

struct Cloud {
    // Towards the Sun or the Moon, but never flatter than it can be on the grids.
    sun: vec3<f32>,
    // How much a cloud takes in a metre, one metre over its bottom.
    thick: f32,
    // The noise is at (place + shift) / size.
    shift: vec2<f32>,
    size: f32,
    age: f32,
    edge: f32,
    mean: f32,
    // Of the bottom over the eye, and of the eye over the middle of the Earth.
    high: f32,
    round: f32,
    // How tall a cloud of the mean depth is, and the tallest one.
    tall: f32,
    top: f32,
    // The size of a cell of the fine grid.
    cell: f32,
    // How large the block of small lumps is before it repeats.
    tile: f32,
    // Where the block of small lumps is.
    lumps_at: vec3<f32>,
    // Of light that a drop scatters: what counts as not scattered, and what is left of the first two orders of the rest.
    ahead: f32,
    lean: vec2<f32>,
    // How much small lumps change the shape.
    rough: f32,
    // How far the grid of sunlight goes to each side, and to where it is moved.
    sun_reach: f32,
    sun_middle: vec2<f32>,
    // What to do in this frame: some rows of a picture, or some layers of a grid.
    turn: u32,
    slot: u32,
    first_row: u32,
    pad_a: u32,
    pad_b: u32,
    pad_c: u32,
}

@group(0) @binding(0) var<uniform> cloud: Cloud;
@group(0) @binding(1) var clamped: sampler;
@group(0) @binding(2) var repeated: sampler;
@group(0) @binding(3) var small_lumps: texture_3d<f32>;
@group(0) @binding(4) var plan: texture_2d_array<f32>;

// `CELLS` is how many cells a grid for light has on each side, and those of the coarse grid are this much larger. Beyond
// the coarse grid everything repeats: that is far away, near the horizon.
const COARSER = 4.0;

fn period() -> f32 {
    return cloud.cell * CELLS * COARSER;
}

// How far the noise is over the edge at which clouds begin, where the mean of all clouds is 1. The fine plan is half as
// wide as the coarse one.
fn plan_at(q: vec2<f32>) -> f32 {
    let at = q / period();
    if all(abs(at) < vec2(0.2495)) {
        return textureSampleLevel(plan, clamped, 2.0 * at + 0.5, 0, 0.0).x;
    }
    return textureSampleLevel(plan, repeated, at + 0.5, 1, 0.0).x;
}

// How large the small lumps are at a height: clouds have a flat bottom.
fn roughness(h: f32) -> f32 {
    return cloud.rough * (0.25 + 0.75 * smoothstep(0.0, 0.3 * cloud.tall, h));
}

// The sum of small lumps, at most 1 and at least -1. Those smaller than `fine` metres are left out.
fn small_at(q: vec2<f32>, h: f32, fine: f32) -> f32 {
    let at = vec3(q.x, h, q.y) / cloud.tile + cloud.lumps_at;
    const SIZES = vec4(1.0, 0.5, 0.25, 0.125);
    const HIGHS = vec4(0.8, 0.48, 0.29, 0.17);
    let first = textureSampleLevel(small_lumps, repeated, at, 0.0) - 0.5;
    let shown = clamp(0.25 * cloud.tile * SIZES / max(fine, 1e-3) - 1.0, vec4(0.0), vec4(1.0));
    var sum = dot(first * shown, HIGHS);
    // The same block again, smaller and turned, for clouds close by.
    const AGAIN = 0.0733;
    let near = clamp(0.25 * AGAIN * cloud.tile * SIZES / max(fine, 1e-3) - 1.0, vec4(0.0), vec4(1.0));
    if near.x > 0.0 {
        let turned = vec3(0.8 * at.x + 0.6 * at.z, at.y, 0.8 * at.z - 0.6 * at.x) / AGAIN;
        let second = textureSampleLevel(small_lumps, repeated, turned, 0.0) - 0.5;
        sum += 0.15 * dot(second * near, HIGHS);
    }
    return sum;
}

// How far a place is inside of a cloud, without the small lumps: below 0 it is outside.
fn inside(over: f32, h: f32) -> f32 {
    return over - pow(max(h, 0.0) / cloud.tall, 5.0 / 3.0);
}

// Clouds have softer edges than this only by their thin parts.
const EDGE = 0.06;

// How much of light a cloud takes in a metre. In air that rises, there is more water the higher it gets.
fn thickness(q: vec2<f32>, h: f32, over: f32, fine: f32) -> f32 {
    if h <= 0.0 || h >= cloud.top {
        return 0.0;
    }
    var in = inside(over, h);
    let rough = roughness(h);
    if in + rough <= 0.0 {
        return 0.0;
    }
    in += rough * small_at(q, h, fine);
    return cloud.thick * pow(h, 2.0 / 3.0) * clamp(in / EDGE, 0.0, 1.0);
}

fn thickness_at(q: vec2<f32>, h: f32, fine: f32) -> f32 {
    return thickness(q, h, plan_at(q), fine);
}

// How high a place on a ray from the eye is over the bottom of the clouds, on the round Earth.
fn height_on(up: f32, t: f32) -> f32 {
    let more = t * (2.0 * cloud.round * up + t);
    return more / (sqrt(cloud.round * cloud.round + more) + cloud.round) - cloud.high;
}

// Where a ray from the eye gets to a height over the bottom.
fn reaches(up: f32, h: f32) -> f32 {
    let from_here = cloud.round * up;
    let high = cloud.high + h;
    let more = high * (2.0 * cloud.round + high);
    return more / (from_here + sqrt(from_here * from_here + more));
}

// How much light the drops send in a direction: 512 numbers for light that was scattered once, close together for
// small angles, and then those for light that was scattered often without going far, by how deep it went.
@group(0) @binding(9) var<storage, read> drops: array<f32>;

const ANGLES = 512.0;
const FOLDS = 48.0;
const FOLD_ANGLES = 128.0;
const DEEPEST = 100.0;

fn glow_of(angle: f32) -> f32 {
    let at = min(sqrt(max(angle / PI, 0.0)) * (ANGLES - 1.0), ANGLES - 1.001);
    let i = u32(at);
    return mix(drops[i], drops[i + 1u], fract(at));
}

// Which half of the sky a place on a square shows, each part of it equally large.
fn dome_direction(place: vec2<f32>) -> vec3<f32> {
    let p = 2.0 * place - 1.0;
    let q = 0.5 * vec2(p.x + p.y, p.x - p.y);
    let a = abs(q);
    let radius = a.x + a.y;
    let turn = select((a.y - a.x) / radius + 1.0, 0.0, radius == 0.0) * PI / 4.0;
    let flat = radius * sqrt(max(2.0 - radius * radius, 0.0));
    let s = select(vec2(-1.0), vec2(1.0), q >= vec2(0.0));
    return vec3(s.x * flat * cos(turn), 1.0 - radius * radius, s.y * flat * sin(turn));
}

fn angle_from(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return atan2(length(cross(a, b)), dot(a, b));
}
