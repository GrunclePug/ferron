// The scene: things with exact surfaces, what is between them, and where a ray meets them.
// The same functions as in `volume/shape.rs`, in f32.

const PI: f32 = 3.14159265;
const FAR: f32 = 1e30;
const NOTHING: u32 = 0xffffffffu;
// Most straight pieces of a path, with those that end at a surface that changes nothing. Without
// this, rounding could keep a path at the edge between two surfaces forever.
const MOST_STEPS: u32 = 400u;
// Work that a path can still do. Looking for the next surface takes one, and so does each step
// along a curve or towards waves. No path may keep the graphics card busy for long.
const MOST_WORK: i32 = 3000;
var<private> work_left: i32 = MOST_WORK;
// How far the cells of the gas are moved for this path, in cells. Each path sees cells with sharp
// edges, and all of them together see gas without edges.
var<private> grid_shift: vec3<f32>;

// One number for each of the four wavelengths of this pass.
alias Light = vec4<f32>;

struct Settings {
    eye: vec3<f32>,
    // Bit for each solid that the eye is in.
    solids: u32,
    ahead: vec3<f32>,
    width: u32,
    // To the right edge and to the upper edge of the picture, one unit ahead.
    right: vec3<f32>,
    height: u32,
    up: vec3<f32>,
    pass_number: u32,
    // From light at the four wavelengths to X, Y and Z.
    to_x: Light,
    to_y: Light,
    to_z: Light,
    seed: u32,
    things: u32,
    lamps: u32,
    bounces: u32,
    // Light paths in a pass, slots for the places where they stop, and cells of the grid.
    paths: u32,
    slots: u32,
    cells: u32,
    // How far a ray in endless fog is followed.
    farthest: f32,
    // Radius within which light counts as arriving at the same place.
    radius: f32,
    // How many samples each way to make a path gets, or 0 if it isn't used: aiming at a lamp,
    // aiming at the eye, joining two paths by a line, and joining them where they meet.
    aim_lamp: f32,
    aim_eye: f32,
    connect: f32,
    merge: f32,
    // Whether paths may meet everywhere, not only where light arrives sharply.
    merge_all: u32,
    targets: u32,
    // First path or first tile of this slice of the pass.
    first: u32,
    // Outside of all things.
    fog_absorb: Light,
    fog_scatter: f32,
    fog_lean: f32,
    sky_kind: u32,
    // First rows of the tables of a drop and of rough metal.
    drops: u32,
    sky_low: Light,
    sky_high: Light,
    // Place of the mass, and its Schwarzschild radius.
    mass: vec4<f32>,
    // Middle of the scene.
    middle: vec3<f32>,
    rough: u32,
    // Where the choice of `grid_shift` starts in this pass, from 0 to 1.
    shift: vec3<f32>,
    // Where the choice between the four wavelengths starts in this pass, from 0 to 1.
    split: f32,
    // Where in its pixel each path from the eye goes through the picture, if they all agree.
    jitter: vec2<f32>,
    jittered: u32,
    // One more than the number of the thing with glowing gas that paths aim at, or 0.
    aim_gas: u32,
    // How far from the end of a path from the eye the paths from the lamps may be that it meets.
    stray: f32,
    // Number of things whose surface is given by numbers on a grid.
    levels: u32,
    // What a surface gives back for one unit of red or blue in its colour, see `painted`.
    red: Light,
    blue: Light,
}

struct Thing {
    // From the thing to the world.
    turn: vec4<f32>,
    place: vec3<f32>,
    reach: f32,
    size: vec4<f32>,
    shape: u32,
    first: u32,
    count: u32,
    matter: u32,
    // Reflected part, or the real part of the index of a metal. For gas, see `gas_glow`.
    colour: Light,
    // Colour of every other square, or the imaginary part of the index of a metal.
    other: Light,
    // Index of refraction of what is inside.
    index: Light,
    // Part absorbed for each metre inside.
    absorb: Light,
    // Part scattered for each metre inside.
    scatter: f32,
    lean: f32,
    // For gas, 1 if there is less smoke in hot gas, because it is thin.
    roughness: f32,
    // Size of the squares, or less than 0 if the colours are on a grid. For glass, they are then what
    // white light looks like after this much of it.
    squares: f32,
    lamp: u32,
    // Number of cells if this is gas on a grid, or 0. For numbers on a grid, `cells_y` is the first
    // word of the colours, and `cells_z` that of the velocities.
    cells_x: u32,
    cells_y: u32,
    cells_z: u32,
}

struct Lamp {
    // Radiance.
    glow: Light,
    // Towards a distant lamp, or the side that a flat one shines to.
    facing: vec3<f32>,
    thing: u32,
    area: f32,
    // Cosine of the half angle that light leaves in, or of the radius of a distant lamp.
    cone: f32,
    // Chance that a light path starts here, then that a path aims here.
    start: f32,
    aim: f32,
    // Density of the light paths that start here if they go anywhere: chance / (area pi sin² cone).
    flow: f32,
    // Bit for each solid that the lamp is in.
    solids: u32,
    // Radius of the disc that light from a distant lamp starts on.
    disc: f32,
    // Part of the light paths that go towards a target.
    guided: f32,
}

struct Scene {
    things: array<Thing, 48>,
    lamps: array<Lamp, 16>,
    // Smooth things, which make sharp patterns. Paths from the lamps aim at them.
    targets: array<vec4<u32>, 12>,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<uniform> scene: Scene;
@group(0) @binding(2) var<storage, read> tables: array<vec4<f32>>;
// Smoke and heat of each cell, the cells along x first. The caller owns this.
@group(0) @binding(7) var<storage, read> gas_cells: array<vec4<f32>>;
// How much of the light of the gas comes from where, see `volume_sums.wgsl`.
@group(0) @binding(8) var<storage, read> gas_sums: array<vec2<f32>>;
// Surfaces that numbers on a grid describe, see `volume/level.rs`. The program puts `const LEVELS` in
// front of this, because these take time even in scenes that have none.
@group(0) @binding(12) var<storage, read> levels: array<u32>;

const BALL = 0u;
const CUT = 1u;
const TURNED = 2u;
const WATER = 3u;
const SHEET = 4u;
const DISC = 5u;
const TILED = 6u;
const LEVEL = 7u;

const MATTE = 0u;
const METAL = 1u;
const MIRROR = 2u;
const GLASS = 3u;
const CLOUD = 4u;
const LAMP = 5u;

// Temperature of the air around gas, in kelvin.
const SURROUNDINGS: f32 = 293.0;

struct Crossing {
    at: f32,
    normal: vec3<f32>,
}

const MISS = Crossing(FAR, vec3(0.0));

fn turned(turn: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(turn.xyz, v);
    return v + turn.w * t + cross(turn.xyz, t);
}

fn turned_back(turn: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return turned(vec4(-turn.xyz, turn.w), v);
}

fn cross_ball(radius: f32, start: vec3<f32>, along: vec3<f32>, inside: bool) -> Crossing {
    let middle = -dot(start, along);
    let nearest = start + middle * along;
    let square = radius * radius - dot(nearest, nearest);
    if square < 0.0 && !inside {
        return MISS;
    }
    let half = sqrt(max(square, 0.0));
    let at = select(middle - half, middle + half, inside);
    if at < 0.0 && !inside {
        return MISS;
    }
    return Crossing(max(at, 0.0), normalize(nearest + (at - middle) * along));
}

fn cross_cut(first: u32, count: u32, start: vec3<f32>, along: vec3<f32>, inside: bool) -> Crossing {
    var enter = Crossing(-FAR, vec3(0.0));
    var leave = MISS;
    for (var i = first; i < first + count; i++) {
        let plane = tables[i];
        let speed = dot(plane.xyz, along);
        let room = plane.w - dot(plane.xyz, start);
        let at = room / speed;
        if speed > 0.0 {
            if at < leave.at {
                leave = Crossing(at, plane.xyz);
            }
        } else if speed < 0.0 {
            if at > enter.at {
                enter = Crossing(at, plane.xyz);
            }
        } else if room < 0.0 && !inside {
            return MISS;
        }
    }
    if inside {
        return Crossing(max(leave.at, 0.0), leave.normal);
    }
    if enter.at < leave.at && enter.at >= 0.0 {
        return enter;
    }
    return MISS;
}

fn cross_turned(first: u32, count: u32, start: vec3<f32>, along: vec3<f32>, inside: bool) -> Crossing {
    var best = MISS;
    for (var i = 0u; i < count; i++) {
        let ends = tables[first + 2u * i];
        let square = tables[first + 2u * i + 1u];
        if ends.z == 0.0 {
            // Flat ring.
            let at = (ends.x - start.y) / along.y;
            let place = start.xz + at * along.xz;
            let distance = length(place);
            let leaves = ends.w * along.y > 0.0;
            if leaves == inside && at > -1e-6 && at < best.at && distance >= square.x && distance <= square.y {
                best = Crossing(max(at, 0.0), vec3(0.0, ends.w, 0.0));
            }
            continue;
        }
        let a = dot(along.xz, along.xz) - square.z * along.y * along.y;
        let b = dot(start.xz, along.xz) - along.y * (0.5 * square.y + square.z * start.y);
        let c = dot(start.xz, start.xz) - square.x - start.y * (square.y + square.z * start.y);
        let under = b * b - a * c;
        if under < 0.0 {
            continue;
        }
        let q = -(b + select(-1.0, 1.0, b >= 0.0) * sqrt(under));
        let roots = vec2(q / a, c / q);
        for (var j = 0u; j < 2u; j++) {
            let at = roots[j];
            // This also drops what isn't a number.
            if !(at > -1e-6 && at < best.at) {
                continue;
            }
            let place = start + at * along;
            if place.y < ends.x || place.y > ends.y {
                continue;
            }
            let normal = ends.w * normalize(vec3(place.x, -0.5 * square.y - square.z * place.y, place.z));
            if (dot(normal, along) > 0.0) == inside {
                best = Crossing(max(at, 0.0), normal);
            }
        }
    }
    return best;
}

// Height of the waves, and their slopes along x and z.
fn swell(first: u32, count: u32, at: vec2<f32>) -> vec3<f32> {
    var sum = vec3(0.0);
    for (var i = first; i < first + count; i++) {
        let wave = tables[i];
        let angle = dot(wave.xy, at) + wave.w;
        sum += wave.z * vec3(sin(angle), cos(angle) * wave.xy);
    }
    return sum;
}

fn cross_block(half: vec3<f32>, start: vec3<f32>, along: vec3<f32>, inside: bool) -> Crossing {
    // A ray along a face never crosses it.
    let safe = select(along, vec3(1e-20), abs(along) < vec3(1e-20));
    let near = (-sign(safe) * half - start) / safe;
    let far = (sign(safe) * half - start) / safe;
    if inside {
        let at = min(far.x, min(far.y, far.z));
        let normal = select(vec3(0.0), sign(safe), vec3(at) == far);
        return Crossing(max(at, 0.0), normalize(normal));
    }
    let at = max(near.x, max(near.y, near.z));
    if at < 0.0 || at > min(far.x, min(far.y, far.z)) {
        return MISS;
    }
    return Crossing(at, normalize(select(vec3(0.0), -sign(safe), vec3(at) == near)));
}

// `size` is half the size of the water at rest and the height of all crests together. The row
// before the waves holds the steepest slope.
// A crossing beyond the limit doesn't matter.
fn cross_water(size: vec4<f32>, first: u32, count: u32, start: vec3<f32>, along: vec3<f32>, inside: bool, limit: f32) -> Crossing {
    let half = vec3(size.x, size.y + 0.5 * size.w, size.z);
    let raised = start - vec3(0.0, 0.5 * size.w, 0.0);
    let holds = all(abs(raised) < half * 1.000001);
    var begin = Crossing(0.0, vec3(0.0));
    if !holds {
        begin = cross_block(half, raised, along, false);
        if begin.at >= FAR {
            return MISS;
        }
    }
    let end = cross_block(half, raised + begin.at * along, along, true);
    let end_at = begin.at + end.at;
    var place = start + begin.at * along;
    if !inside && !holds && begin.normal.y != 1.0 && place.y - size.y - swell(first, count, place.xz).x < 0.0 {
        return begin;
    }
    // How far the ray can go without missing a crossing: its gap to the water and how fast that
    // shrinks are known here, and how fast the rate can change is limited.
    let wanted = select(1.0, -1.0, inside);
    let bending = max(tables[first - 1u].x * dot(along.xz, along.xz), 1e-6);
    let close = 1e-5 * size.x;
    var at = begin.at;
    var clear = false;
    for (var i = 0u; i < 64u && work_left > 0; i++) {
        work_left--;
        place = start + at * along;
        let water = swell(first, count, place.xz);
        let gap = wanted * (place.y - size.y - water.x);
        let rate = wanted * (along.y - dot(water.yz, along.xz));
        if gap < close && clear && rate < 0.0 {
            at -= gap / rate;
            let slope = swell(first, count, (start + at * along).xz).yz;
            return Crossing(at, normalize(vec3(-slope.x, 1.0, -slope.y)));
        }
        clear |= gap >= close;
        if gap < close && rate < 0.0 {
            // Rounding put the start of a ray to the wrong side.
            at += 0.01 * size.x;
            continue;
        }
        let most = max(gap, 0.0);
        // The first way is more precise for a ray that gets closer.
        let root = sqrt(rate * rate + 2.0 * bending * most);
        at += close + select((rate + root) / bending, 2.0 * most / (root - rate), rate < 0.0);
        if at >= min(end_at, limit) {
            break;
        }
    }
    if inside {
        return Crossing(end_at, end.normal);
    }
    return MISS;
}

fn tile(direction: vec3<f32>, rows: f32) -> vec3<f32> {
    let polar = acos(clamp(direction.y, -1.0, 1.0));
    let row = min(floor(polar / PI * rows), rows - 1.0);
    let angle = (row + 0.5) / rows * PI;
    let columns = max(round(2.0 * rows * sin(angle)), 3.0);
    let around = atan2(direction.z, direction.x);
    let column = min(floor((around / (2.0 * PI) + 0.5) * columns), columns - 1.0);
    let turn = ((column + 0.5) / columns - 0.5) * 2.0 * PI;
    return vec3(sin(angle) * cos(turn), cos(angle), sin(angle) * sin(turn));
}

// Numbers on a grid: about the distance from a surface, below zero inside. `size` holds half the size
// of the block and the time since the picture before, `first` the first word, and `count` the nodes
// along each side in 10 bits each, or 0 if there are no numbers yet.
struct Grid {
    nodes: vec3<u32>,
    // Words of the blocks of 8 by 8 by 8 cells: one that says whether the surface goes through a
    // block, then a bit for each cell. The distances come after these.
    blocks: vec3<u32>,
    first: u32,
    distances: u32,
    // Nodes for each metre.
    scale: vec3<f32>,
}

fn grid_of(thing: u32) -> Grid {
    let packed = scene.things[thing].count;
    let nodes = vec3(packed, packed >> 10u, packed >> 20u) & vec3(1023u);
    let blocks = (nodes + 6u) / 8u;
    let first = scene.things[thing].first;
    return Grid(
        nodes,
        blocks,
        first,
        first + 17u * blocks.x * blocks.y * blocks.z,
        0.5 * vec3<f32>(nodes - 1u) / scene.things[thing].size.xyz,
    );
}

// The numbers at the corners of a cell: along x, then y, with the lower z in the first four.
struct Corner {
    low: vec4<f32>,
    high: vec4<f32>,
}

fn corners_at(grid: Grid, cell: vec3<u32>) -> Corner {
    let y = grid.nodes.x;
    let z = y * grid.nodes.y;
    let i = grid.distances + cell.x + y * cell.y + z * cell.z;
    return Corner(
        bitcast<vec4<f32>>(vec4(levels[i], levels[i + 1u], levels[i + y], levels[i + y + 1u])),
        bitcast<vec4<f32>>(vec4(levels[i + z], levels[i + z + 1u], levels[i + z + y], levels[i + z + y + 1u])),
    );
}

// The number at a place that is given in nodes.
fn level_at(grid: Grid, place: vec3<f32>) -> f32 {
    let cell = min(vec3<u32>(place), grid.nodes - 2u);
    let part = place - vec3<f32>(cell);
    let corners = corners_at(grid, cell);
    let square = mix(corners.low, corners.high, part.z);
    let line = mix(square.xy, square.zw, part.y);
    return mix(line.x, line.y, part.x);
}

// Where a place in the space of a thing is on its grid, in nodes.
fn node_at(grid: Grid, thing: u32, place: vec3<f32>) -> vec3<f32> {
    let at = (place + scene.things[thing].size.xyz) * grid.scale;
    return clamp(at, vec3(0.0), vec3<f32>(grid.nodes - 1u));
}

// The number between the corners of a cell along a ray: x + y t + z t² + w t³. The ray starts at
// `a`, in parts of the cell, and has gone `b` at t = 1.
fn along_ray(corners: Corner, a: vec3<f32>, b: vec3<f32>) -> vec4<f32> {
    let low = corners.low;
    let high = corners.high;
    // The factors of x, y and z, then of xy, yz and zx, then of xyz.
    let one = vec3(low.y, low.z, high.x) - low.x;
    let two = vec3(low.w - low.y - low.z, high.z - low.z - high.x, high.y - low.y - high.x) + low.x;
    let three = high.w - low.w - high.z - high.y + low.y + low.z + high.x - low.x;
    let aa = a * a.yzx;
    let bb = b * b.yzx;
    return vec4(
        low.x + dot(one, a) + dot(two, aa) + three * aa.x * a.z,
        dot(one, b) + dot(two, a * b.yzx + b * a.yzx) + three * dot(aa, b.zxy),
        dot(two, bb) + three * dot(bb, a.zxy),
        three * bb.x * b.z,
    );
}

fn cubic(k: vec4<f32>, t: f32) -> f32 {
    return k.x + t * (k.y + t * (k.z + t * k.w));
}

// The first t from 0 to 1 where the cubic falls below zero, or 2 if there is none. Until it has been
// above `touch` once, which `clear` says, it has to fall below `-touch`.
fn first_below(k: vec4<f32>, touch: f32, clear: ptr<function, bool>) -> f32 {
    // Between the places where it turns, it only rises or only falls.
    var stops = vec2(1.0);
    let square = k.z * k.z - 3.0 * k.w * k.y;
    if square > 0.0 {
        let q = -(k.z + select(-1.0, 1.0, k.z >= 0.0) * sqrt(square));
        let turns = vec2(q / (3.0 * k.w), k.y / q);
        // This also drops what isn't a number.
        let within = select(vec2(1.0), turns, (turns > vec2(0.0)) & (turns < vec2(1.0)));
        stops = vec2(min(within.x, within.y), max(within.x, within.y));
    }
    let ends = vec4(0.0, stops, 1.0);
    var low = 0.0;
    var above = k.x;
    for (var i = 0u; i < 4u; i++) {
        let end = ends[i];
        let there = cubic(k, end);
        let bound = select(-touch, 0.0, *clear);
        // After a crossing at `-touch`, rounding can put the start below that, but it rises.
        if there < bound && (i > 0u || k.y <= 0.0) {
            // The Illinois method.
            var high = end;
            var over = max(above - bound, 0.0);
            var under = there - bound;
            var side = 0;
            for (var j = 0u; j < 6u && high > low; j++) {
                let t = low + (high - low) * over / (over - under);
                let here = cubic(k, t) - bound;
                if here < 0.0 {
                    high = t;
                    under = here;
                    over *= select(1.0, 0.5, side < 0);
                    side = -1;
                } else {
                    low = t;
                    over = here;
                    under *= select(1.0, 0.5, side > 0);
                    side = 1;
                }
            }
            // Only one end may have come close, so ask the line between the two.
            over = max(cubic(k, low) - bound, 0.0);
            under = min(cubic(k, high) - bound, -1e-30);
            return low + (high - low) * over / (over - under);
        }
        *clear |= there > touch;
        low = end;
        above = there;
    }
    return 2.0;
}

// The normal is 0 where it is that of the surface, not of a side of the block, because
// `level_normal` takes long and few crossings need it.
fn cross_level(thing: u32, start: vec3<f32>, along: vec3<f32>, inside: bool, limit: f32) -> Crossing {
    if !LEVELS || scene.things[thing].count == 0u {
        return MISS;
    }
    let grid = grid_of(thing);
    let half = scene.things[thing].size.xyz;
    // Rounding puts the start of a ray that leaves the surface on either side of it.
    let touch = 0.02 / max(grid.scale.x, max(grid.scale.y, grid.scale.z));
    var begin = Crossing(0.0, vec3(0.0));
    var enters = false;
    if !inside {
        // From a little behind the start, which can be on a side of the block.
        let side = cross_block(half, start - touch * along, along, false);
        enters = side.at < FAR;
        if enters {
            begin = Crossing(max(side.at - touch, 0.0), side.normal);
        }
        if begin.at >= limit || !(enters || all(abs(start) <= half)) {
            return MISS;
        }
    }
    let end = cross_block(half, start + begin.at * along, along, true);
    let end_at = begin.at + end.at;
    if !inside && end.at < touch {
        // It leaves the block, or cuts off an edge.
        return MISS;
    }
    let stop = min(end_at, limit);

    let origin = (start + half) * grid.scale;
    let way = along * grid.scale;
    let safe = select(way, vec3(1e-9), abs(way) < vec3(1e-9));
    let forward = safe > vec3(0.0);
    let last = vec3<i32>(grid.nodes) - 2;
    // Above zero on the side of the surface where the ray is.
    let own = select(1.0, -1.0, inside);
    var at = begin.at;
    let entry = clamp(origin + at * way, vec3(0.0), vec3<f32>(last + 1));
    var clear = false;
    // Whether the cell before this one had a surface.
    var close = false;
    var cell = min(vec3<i32>(entry), last);
    for (var i = 0u; i < 4096u && work_left > 0; i++) {
        let block = cell >> vec3(3u);
        let number = u32(block.x) + grid.blocks.x * (u32(block.y) + grid.blocks.y * u32(block.z));
        // Without a surface in the whole block, go to its end.
        let skips = clear && levels[grid.first + number] == 0u;
        let low = select(cell, block * 8, skips);
        let size = select(1, 8, skips);
        let ends = (vec3<f32>(select(low, low + size, forward)) - origin) / safe;
        let axis = select(select(2u, 1u, ends.y <= ends.z), 0u, ends.x <= ends.y && ends.x <= ends.z);
        let to = clamp(ends[axis], at, end_at);
        let passed = close;
        close = false;
        if !skips {
            let within = vec3<u32>(cell & vec3(7));
            let word = grid.blocks.x * grid.blocks.y * grid.blocks.z + 16u * number + 2u * within.z + within.y / 4u;
            close = ((levels[grid.first + word] >> (8u * (within.y % 4u) + within.x)) & 1u) == 1u;
        }
        if close || passed || !clear {
            let corners = corners_at(grid, vec3<u32>(cell));
            // Where the surface goes through nodes, the numbers only just come to zero at the end of
            // a cell, and rounding hides that. Then this one is on the other side.
            if passed && !close && (any(own * corners.low < vec4(0.0)) || any(own * corners.high < vec4(0.0))) {
                return Crossing(at, vec3(0.0));
            }
            if !skips {
                let k = own * along_ray(corners, origin + at * way - vec3<f32>(cell), (to - at) * way);
                if i == 0u && enters && k.x < -touch {
                    // The side of the block cuts through the matter.
                    return begin;
                }
                let part = first_below(k, touch, &clear);
                if part <= 1.0 {
                    return Crossing(at + part * (to - at), vec3(0.0));
                }
            }
        }
        if skips {
            cell = clamp(vec3<i32>(floor(origin + to * way)), low, min(low + 7, last));
        }
        at = to;
        cell[axis] = select(low[axis] - 1, low[axis] + size, forward[axis]);
        if at >= stop || cell[axis] < 0 || cell[axis] > last[axis] {
            break;
        }
        // A cell is less work than a surface.
        if (i & 7u) == 7u {
            work_left--;
        }
    }
    if inside {
        return Crossing(end_at, end.normal);
    }
    return MISS;
}

// The direction in which the numbers grow fastest, from differences over two cells.
fn level_normal(thing: u32, place: vec3<f32>, along: vec3<f32>, inside: bool) -> vec3<f32> {
    let grid = grid_of(thing);
    let at = node_at(grid, thing, place);
    let last = vec3<f32>(grid.nodes - 1u);
    var slope = vec3(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        var low = at;
        var high = at;
        low[axis] = max(at[axis] - 1.0, 0.0);
        high[axis] = min(at[axis] + 1.0, last[axis]);
        slope[axis] = (level_at(grid, high) - level_at(grid, low)) / (high[axis] - low[axis]);
    }
    slope *= grid.scale;
    let length = length(slope);
    let normal = select(vec3(0.0, 1.0, 0.0), slope / length, length > 0.0);
    // A ray that just touches the surface can be on the wrong side of a blended normal.
    let side = select(-1.0, 1.0, inside);
    let short = 1e-3 - side * dot(normal, along);
    if short > 0.0 {
        return normalize(normal + side * short * along);
    }
    return normal;
}

// The normal with which light turns at something smooth, on the side that the light comes from.
// `ratio` is the index there over the one behind it, or 0 for a mirror.
//
// The normals from `level_normal` are smoother than the surface itself. Where such a normal would
// send light to the wrong side of the surface, it would never get away from there. So then the
// surface itself has to say how it is turned.
fn turning_normal(hit: Hit, place: vec3<f32>, along: vec3<f32>, ratio: f32) -> vec3<f32> {
    let smoothed = select(hit.normal, -hit.normal, dot(hit.normal, along) > 0.0);
    let thing = hit.thing;
    if !LEVELS || scene.things[thing].shape != LEVEL {
        return smoothed;
    }
    let turn = scene.things[thing].turn;
    let local = turned_back(turn, place - scene.things[thing].place);
    if any(abs(local) > 0.99999 * scene.things[thing].size.xyz) {
        // A side of the block.
        return smoothed;
    }
    let grid = grid_of(thing);
    let at = node_at(grid, thing, local);
    let cell = min(vec3<u32>(at), grid.nodes - 2u);
    let part = at - vec3<f32>(cell);
    let corners = corners_at(grid, cell);
    let low = corners.low;
    let high = corners.high;
    let slope = turned(turn, grid.scale * vec3(
        mix(mix(low.y - low.x, low.w - low.z, part.y), mix(high.y - high.x, high.w - high.z, part.y), part.z),
        mix(mix(low.z - low.x, low.w - low.y, part.x), mix(high.z - high.x, high.w - high.y, part.x), part.z),
        mix(mix(high.x - low.x, high.y - low.y, part.x), mix(high.z - low.z, high.w - low.w, part.x), part.y),
    ));
    let steep = dot(slope, along);
    let own = select(slope, -slope, steep > 0.0);
    let cosine = -dot(smoothed, along);
    let mirrored = along + 2.0 * cosine * smoothed;
    let square = 1.0 - ratio * ratio * (1.0 - cosine * cosine);
    let through = ratio * along + (ratio * cosine - sqrt(max(square, 0.0))) * smoothed;
    let right = dot(mirrored, own) > 0.0 && (square <= 0.0 || dot(through, own) < 0.0);
    return select(own / length(own), smoothed, right || steep == 0.0);
}

// The solids that a place is in, with those that aren't given by numbers.
fn solids_at(place: vec3<f32>, others: u32) -> u32 {
    var solids = others;
    if !LEVELS || settings.levels == 0u {
        return solids;
    }
    for (var i = 0u; i < min(settings.things, 32u); i++) {
        let clear = scene.things[i].matter == GLASS || scene.things[i].matter == CLOUD;
        if scene.things[i].shape != LEVEL || scene.things[i].count == 0u || !clear {
            continue;
        }
        let local = turned_back(scene.things[i].turn, place - scene.things[i].place);
        if all(abs(local) < scene.things[i].size.xyz) {
            let grid = grid_of(i);
            if level_at(grid, node_at(grid, i, local)) < 0.0 {
                solids |= 1u << i;
            }
        }
    }
    return solids;
}

// Where a ray in the space of a thing crosses it.
fn cross_shape(index: u32, start: vec3<f32>, along: vec3<f32>, inside: bool, limit: f32) -> Crossing {
    let size = scene.things[index].size;
    let first = scene.things[index].first;
    let count = scene.things[index].count;
    switch scene.things[index].shape {
        case BALL: {
            return cross_ball(size.x, start, along, inside);
        }
        case CUT: {
            return cross_cut(first, count, start, along, inside);
        }
        case TURNED: {
            return cross_turned(first, count, start, along, inside);
        }
        case WATER: {
            return cross_water(size, first, count, start, along, inside, limit);
        }
        case TILED: {
            var hit = cross_ball(size.x, start, along, inside);
            if hit.at < FAR {
                hit.normal = tile(hit.normal, size.y);
            }
            return hit;
        }
        case LEVEL: {
            return cross_level(index, start, along, inside, limit);
        }
        default: {
            let at = -start.z / along.z;
            let place = start.xy + at * along.xy;
            let sheet = scene.things[index].shape == SHEET;
            let distance = length(place);
            let holds = select(distance >= size.y && distance <= size.x, all(abs(place) <= size.xy), sheet);
            if at > 0.0 && at < FAR && holds {
                return Crossing(at, vec3(0.0, 0.0, 1.0));
            }
            return MISS;
        }
    }
}

struct Hit {
    at: f32,
    thing: u32,
    // Out of a solid, or to the front of a flat thing.
    normal: vec3<f32>,
}

// The first thing that a ray meets. Bit i of `solids` says that the ray starts inside thing i.
// `last` is the thing that the ray starts on.
fn nearest(start: vec3<f32>, along: vec3<f32>, limit: f32, solids: u32, last: u32) -> Hit {
    var best = Hit(limit, NOTHING, vec3(0.0));
    work_left--;
    // Clear things come first in the list and take longest, so look at them last.
    for (var left = settings.things; left > 0u; left--) {
        let i = left - 1u;
        let offset = start - scene.things[i].place;
        let reach = scene.things[i].reach;
        let shape = scene.things[i].shape;
        let inside = i < 32u && ((solids >> (i & 31u)) & 1u) == 1u;
        var skipped = 0.0;
        if !inside {
            // A ray that leaves a ball, a gem or a flat thing doesn't meet it again.
            if i == last && shape != TURNED && shape != WATER && shape != LEVEL {
                continue;
            }
            let middle = -dot(offset, along);
            let apart = offset + middle * along;
            let square = reach * reach - dot(apart, apart);
            if square < 0.0 {
                continue;
            }
            let half = sqrt(square);
            if middle + half < 0.0 {
                continue;
            }
            // Start close to the thing, where numbers are more precise.
            skipped = max(middle - half - 0.01 * reach, 0.0);
            if skipped > best.at {
                continue;
            }
        }
        let turn = scene.things[i].turn;
        let hit = cross_shape(
            i,
            turned_back(turn, offset + skipped * along),
            turned_back(turn, along),
            inside,
            best.at - skipped,
        );
        let at = hit.at + skipped;
        // Where two surfaces are at the same place, the first in the list counts.
        if at < best.at || (at == best.at && best.thing != NOTHING) {
            best = Hit(at, i, hit.normal);
        }
    }
    if best.thing != NOTHING {
        let thing = best.thing;
        let turn = scene.things[thing].turn;
        if LEVELS && scene.things[thing].shape == LEVEL && all(best.normal == vec3(0.0)) {
            let place = turned_back(turn, start - scene.things[thing].place + best.at * along);
            let inside = thing < 32u && ((solids >> (thing & 31u)) & 1u) == 1u;
            best.normal = level_normal(thing, place, turned_back(turn, along), inside);
        }
        best.normal = turned(turn, best.normal);
    }
    return best;
}

// What fills a place. For gas, `absorb` and `scatter` are for one unit of smoke.
struct Medium {
    index: Light,
    absorb: Light,
    scatter: f32,
    lean: f32,
    // The thing that has cells of gas, or NOTHING.
    gas: u32,
    // The thing that has colours on a grid and is clear, or NOTHING.
    stained: u32,
}

// Where solids overlap, the first one in the list counts.
fn medium_in(solids: u32) -> Medium {
    if solids == 0u {
        return Medium(Light(1.0), settings.fog_absorb, settings.fog_scatter, settings.fog_lean, NOTHING, NOTHING);
    }
    let i = countTrailingZeros(solids);
    return Medium(
        scene.things[i].index,
        scene.things[i].absorb,
        scene.things[i].scatter,
        scene.things[i].lean,
        select(NOTHING, i, scene.things[i].cells_x > 0u),
        select(NOTHING, i, STAINED && scene.things[i].squares < 0.0),
    );
}

// Gas on a grid.
//
// Each cell counts as even, so sums along a ray are exact, and are the same from both ends. The
// cells would show as blocks, so the grid moves by a part of a cell from pass to pass, and the mean
// over the passes is smooth.

struct Cells {
    // Which cell the ray is in, and the way to the next ones.
    cell: vec3<i32>,
    step: vec3<i32>,
    // Where the ray meets the next side in each direction, and how far apart those are.
    next: vec3<f32>,
    apart: vec3<f32>,
    count: vec3<i32>,
    // 1 if there is less smoke in hot gas, because it is thin, with less smoke in the same room.
    thin: f32,
}

const MOST_CELLS: u32 = 800u;

fn enter_cells(gas: u32, place: vec3<f32>, along: vec3<f32>) -> Cells {
    let thing = scene.things[gas];
    let count = vec3(thing.cells_x, thing.cells_y, thing.cells_z);
    let start = cell_at(gas, place);
    let way = turned_back(thing.turn, along) * (0.5 * vec3<f32>(count) / thing.size.xyz);
    let safe = select(way, vec3(1e-9), abs(way) < vec3(1e-9));
    let cell = floor(start);
    return Cells(
        vec3<i32>(cell),
        vec3<i32>(sign(safe)),
        (cell + step(vec3(0.0), safe) - start) / safe,
        abs(1.0 / safe),
        vec3<i32>(count),
        thing.roughness,
    );
}

fn gas_in(cells: Cells) -> vec2<f32> {
    let c = clamp(cells.cell, vec3(0), cells.count - 1);
    let gas = max(gas_cells[c.x + cells.count.x * (c.y + cells.count.y * c.z)].xy, vec2(0.0));
    return vec2(gas.x / (1.0 + cells.thin * gas.y), gas.y);
}

fn next_cell(cells: ptr<function, Cells>) {
    let next = (*cells).next;
    let axis = select(select(2u, 1u, next.y <= next.z), 0u, next.x <= next.y && next.x <= next.z);
    (*cells).cell[axis] += (*cells).step[axis];
    (*cells).next[axis] += (*cells).apart[axis];
}

// How far a ray gets, how much is in its way up to there, and how dense that is there. Even
// matter has a density of 1 everywhere.
struct March {
    at: f32,
    amount: f32,
    density: f32,
}

// Go along a ray until this much was in its way.
fn march(medium: Medium, place: vec3<f32>, along: vec3<f32>, reach: f32, wanted: f32) -> March {
    if medium.gas == NOTHING {
        let at = min(reach, wanted);
        return March(at, at, 1.0);
    }
    var cells = enter_cells(medium.gas, place, along);
    var sum = 0.0;
    var at = 0.0;
    for (var i = 0u; i < MOST_CELLS && work_left > 0; i++) {
        let smoke = gas_in(cells).x;
        let to = min(min(cells.next.x, cells.next.y), min(cells.next.z, reach));
        let more = smoke * max(to - at, 0.0);
        if sum + more >= wanted {
            return March(min(at + (wanted - sum) / smoke, reach), wanted, smoke);
        }
        sum += more;
        at = max(at, to);
        if to >= reach {
            break;
        }
        next_cell(&cells);
        // A cell is less work than a surface.
        if (i & 7u) == 7u {
            work_left--;
        }
    }
    return March(reach, sum, 0.0);
}

// Where a place is in the cells of the gas.
fn cell_at(gas: u32, place: vec3<f32>) -> vec3<f32> {
    let thing = scene.things[gas];
    let count = vec3<f32>(vec3(thing.cells_x, thing.cells_y, thing.cells_z));
    return (turned_back(thing.turn, place - thing.place) / thing.size.xyz + 1.0) * 0.5 * count + grid_shift;
}

// To aim at glowing gas, it is cut into blocks of cells, at most 64 along each side.
struct Blocks {
    count: vec3<u32>,
    // Cells along each side of a block.
    side: u32,
}

fn blocks_of(gas: u32) -> Blocks {
    let cells = vec3(scene.things[gas].cells_x, scene.things[gas].cells_y, scene.things[gas].cells_z);
    let side = (max(cells.x, max(cells.y, cells.z)) + 63u) / 64u;
    return Blocks((cells + side - 1u) / side, side);
}

// `gas_sums` begins with everything together, then come the slices, their rows, and the blocks.
fn row_of(blocks: Blocks, y: u32, z: u32) -> u32 {
    return 1u + blocks.count.z + z * blocks.count.y + y;
}

fn block_of(blocks: Blocks, block: vec3<u32>) -> u32 {
    let rows = blocks.count.y * blocks.count.z;
    return 1u + blocks.count.z + rows + (block.z * blocks.count.y + block.y) * blocks.count.x + block.x;
}

// The corners of a block, in cells. The blocks at the edge reach as far as the gas.
struct Corners {
    low: vec3<f32>,
    size: vec3<f32>,
}

fn corners_of(gas: u32, blocks: Blocks, block: vec3<u32>) -> Corners {
    let cells = vec3<f32>(vec3(scene.things[gas].cells_x, scene.things[gas].cells_y, scene.things[gas].cells_z));
    let low = select(vec3<f32>(block * blocks.side), grid_shift, block == vec3(0u));
    let high = select(vec3<f32>((block + 1u) * blocks.side), cells + grid_shift, block + 1u == blocks.count);
    return Corners(low, high - low);
}

// Volume of a cell in cubic metres.
fn cell_volume(gas: u32) -> f32 {
    let thing = scene.things[gas];
    let size = 2.0 * thing.size.xyz / vec3<f32>(vec3(thing.cells_x, thing.cells_y, thing.cells_z));
    return size.x * size.y * size.z;
}

// Density with which paths aim at a place in a block of the gas, for each cubic metre.
fn block_density(gas: u32, blocks: Blocks, block: vec3<u32>) -> f32 {
    let size = corners_of(gas, blocks, block).size;
    return gas_sums[block_of(blocks, block)].y / (gas_sums[0].x * size.x * size.y * size.z * cell_volume(gas));
}

fn gas_density(gas: u32, cell: vec3<f32>) -> f32 {
    let blocks = blocks_of(gas);
    let block = min(vec3<u32>(max(cell, vec3(0.0))) / blocks.side, blocks.count - 1u);
    return block_density(gas, blocks, block);
}

fn density_at(medium: Medium, place: vec3<f32>) -> f32 {
    if medium.gas == NOTHING {
        return 1.0;
    }
    return gas_in(enter_cells(medium.gas, place, vec3(0.0, 1.0, 0.0))).x;
}

// Light from a black body as hot as this gas, by Planck's law: colour / (exp(other / kelvin) - 1).
fn black_body(gas: u32, heat: f32) -> Light {
    let kelvin = SURROUNDINGS * (1.0 + heat);
    return scene.things[gas].colour / (exp(min(scene.things[gas].other / kelvin, Light(80.0))) - 1.0);
}

// Which other way could have found the light of the gas along a ray: aiming at it from the place
// where the path turned last.
struct Turned {
    // Density of the direction, or 0 if the path couldn't aim from there.
    ahead: f32,
    // How far the start of the ray is from there.
    travelled: f32,
    // Where in each piece to ask, from 0 to 1.
    chance: f32,
}

// Light that the gas along a ray sends towards its start. A thing glows as well as it absorbs
// (Kirchhoff).
fn gas_glow(medium: Medium, place: vec3<f32>, along: vec3<f32>, reach: f32, turned: Turned) -> Light {
    var total = Light(0.0);
    let thing = medium.gas;
    if thing == NOTHING || scene.things[thing].colour.x <= 0.0 {
        return total;
    }
    let whole = medium.absorb + medium.scatter;
    let share = medium.absorb / max(whole, Light(1e-20));
    var cells = enter_cells(thing, place, along);
    let start = cell_at(thing, place);
    let way = cell_at(thing, place + along) - start;
    var through = Light(1.0);
    var at = 0.0;
    for (var i = 0u; i < MOST_CELLS && work_left > 0; i++) {
        let gas = gas_in(cells);
        let to = min(min(cells.next.x, cells.next.y), min(cells.next.z, reach));
        if gas.x > 0.0 {
            let length = max(to - at, 0.0);
            let depth = whole.x * gas.x * length;
            let after = through * exp(-whole * (gas.x * length));
            var weight = 1.0;
            if turned.ahead > 0.0 {
                // One place in this piece, chosen by how much of its light gets out, stands for all.
                let part = select(-log(1.0 - turned.chance * (1.0 - exp(-depth))) / depth, turned.chance, depth < 1e-3);
                let from_start = at + part * length;
                let far = turned.travelled + from_start;
                let aimed = gas_density(thing, start + from_start * way) * far * far * gas_sums[0].y;
                weight = turned.ahead / (turned.ahead + aimed);
            }
            total += (through - after) * share * black_body(thing, gas.y) * weight;
            through = after;
        }
        at = max(at, to);
        if to >= reach || through.x < 1e-5 {
            break;
        }
        next_cell(&cells);
        if (i & 7u) == 7u {
            work_left--;
        }
    }
    return total;
}

// Curved space around a mass.
//
// In isotropic coordinates light around a mass that doesn't turn moves exactly as in glass with
// the index n = (1 + s)³ / (1 - s), with s = (Schwarzschild radius) / (4 distance). This is what
// Fermat's principle makes of Schwarzschild's solution. The ray follows dx/dt = p, dp/dt = ∇n²/2
// with |p| = n, in steps of the fourth order of Runge and Kutta.

// Pull on the ray: ∇n²/2.
fn bend(place: vec3<f32>) -> vec3<f32> {
    let offset = place - settings.mass.xyz;
    let distance = length(offset);
    let s = min(settings.mass.w / (4.0 * distance), 0.97);
    let n = (1.0 + s) * (1.0 + s) * (1.0 + s) / (1.0 - s);
    // dn/ds times ds/dr along the offset.
    let slope = n * (3.0 / (1.0 + s) + 1.0 / (1.0 - s)) * (-s / distance);
    return n * slope * offset / distance;
}

fn bent_index(place: vec3<f32>) -> f32 {
    let s = min(settings.mass.w / (4.0 * distance(place, settings.mass.xyz)), 0.97);
    return (1.0 + s) * (1.0 + s) * (1.0 + s) / (1.0 - s);
}

struct Bent {
    hit: Hit,
    // Start of the last straight piece, its direction, and the way up to there.
    place: vec3<f32>,
    along: vec3<f32>,
    travelled: f32,
    // The same way as light in a vacuum far from the mass goes in that time.
    slowed: f32,
    swallowed: bool,
}

fn nearest_bent(start: vec3<f32>, direction: vec3<f32>, solids: u32, last_thing: u32) -> Bent {
    var place = start;
    var motion = direction * bent_index(start);
    var last = last_thing;
    var travelled = 0.0;
    var slowed = 0.0;
    for (var i = 0u; i < 600u && work_left > 0; i++) {
        let offset = place - settings.mass.xyz;
        let distance = length(offset);
        // Past the unstable orbit and close to the horizon, light doesn't come back.
        if distance < 0.27 * settings.mass.w {
            return Bent(Hit(FAR, NOTHING, vec3(0.0)), place, normalize(motion), travelled, slowed, true);
        }
        let n = length(motion);
        let step = 0.06 * distance / n;
        let a = bend(place);
        let half = place + 0.5 * step * (motion + 0.25 * step * a);
        let b = bend(half);
        let full = place + step * (motion + 0.5 * step * b);
        let c = bend(full);
        let next = place + step * (motion + step * (a + 2.0 * b) / 6.0);
        let chord = next - place;
        let length = length(chord);
        let along = chord / length;
        let hit = nearest(place, along, length, solids, last);
        if hit.thing != NOTHING {
            return Bent(hit, place, along, travelled, slowed, false);
        }
        motion += step * (a + 4.0 * b + c) / 6.0;
        // Rounding must not change the energy.
        let index = bent_index(next);
        motion = normalize(motion) * index;
        place = next;
        travelled += length;
        slowed += 0.5 * (n + index) * length;
        if i > 1u {
            last = NOTHING;
        }
        if distance > settings.farthest && dot(offset, motion) > 0.0 {
            break;
        }
    }
    return Bent(Hit(FAR, NOTHING, vec3(0.0)), place, normalize(motion), travelled, slowed, false);
}
