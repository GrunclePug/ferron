// Shallow water: how high its surface is, and how much flows along each axis of the grid, for
// each length across. Before this comes SHARP: whether values are taken as sloped within cells,
// BLEND: whether this is the second half of a step, to be averaged with the start, and LAST:
// whether the step ends here.
//
// Both sides of a face see the higher of the two floors there (Audusse et al. 2004). Everything
// is written as differences of the surface, so that still water stays exactly as it is.

struct Water {
    // Along x, then along z, and 1.
    size: vec3<u32>,
    // Two bits for each side: 0 a wall, 1 open, 2 it wraps around. Below and above along x, then
    // along z.
    edges: u32,
    spacing: f32,
    gravity: f32,
    time_step: f32,
    // Manning's number, squared.
    friction: f32,
    // Water that is less deep doesn't count as wet.
    dry: f32,
    // How high still water is outside of open edges.
    level: f32,
    // Water doesn't go faster than this, so that steps that are too long do less harm.
    most: f32,
}

@group(0) @binding(0) var<uniform> lattice: Water;
@group(0) @binding(1) var<storage, read> ground: array<f32>;
// All levels, then all flows along x, then along z.
@group(0) @binding(2) var<storage, read> now: array<f32>;
@group(0) @binding(3) var<storage, read_write> next: array<f32>;
// Two for each cell, for its lower faces across x and across z: the water that goes through, the
// push on the cell below and on the one above, and how fast the water flows along the face.
@group(0) @binding(4) var<storage, read_write> faces: array<vec4<f32>>;
// How much of what wants to leave a cell can.
@group(0) @binding(5) var<storage, read_write> drains: array<f32>;
// For each step, how much higher than still water the waves are that come in through each side.
@group(0) @binding(6) var<storage, read> swells: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> clock: array<u32>;

struct Side {
    level: f32,
    depth: f32,
    // How fast it flows across a face and along it.
    across: f32,
    along: f32,
}

fn count() -> u32 {
    return lattice.size.x * lattice.size.y;
}

fn edge(axis: u32, upper: u32) -> u32 {
    return lattice.edges >> (2u * (2u * axis + upper)) & 3u;
}

// A cell, by its place on the grid.
fn cell(at: vec2<u32>, axis: u32) -> Side {
    let i = at.x + lattice.size.x * at.y;
    let level = now[i];
    let depth = max(level - ground[i], 0.0);
    // Falls to 0 with the depth where it is almost dry.
    let share = depth / max(depth * depth, lattice.dry * lattice.dry);
    let flows = vec2(now[count() + i], now[2u * count() + i]) * share;
    return Side(level, depth, flows[axis], flows[1u - axis]);
}

// The cell that is `far` cells further along an axis, which can lie beyond the edge of the grid.
fn beside(at: vec2<u32>, axis: u32, far: i32) -> Side {
    let size = i32(lattice.size[axis]);
    let place = i32(at[axis]) + far;
    var other = at;
    if place >= 0 && place < size {
        other[axis] = u32(place);
        return cell(other, axis);
    }
    let upper = u32(place >= size);
    let kind = edge(axis, upper);
    if kind == 2u {
        other[axis] = u32((place + size) % size);
        return cell(other, axis);
    }
    // The water behind a wall moves as in a mirror.
    let mirrored = select(-1 - place, 2 * size - 1 - place, upper == 1u);
    other[axis] = u32(clamp(mirrored, 0, size - 1));
    var side = cell(other, axis);
    if kind == 0u {
        side.across = -side.across;
        return side;
    }
    // What goes out does so as if there were more lattice. What comes in is known (its Riemann
    // invariant, for a wave that runs into still water).
    let way = select(1.0, -1.0, upper == 1u);
    let floor_ = ground[other.x + lattice.size.x * other.y];
    let still = sqrt(lattice.gravity * max(lattice.level - floor_, 0.0));
    let swell = swells[clock[0]][2u * axis + upper];
    let outside = sqrt(lattice.gravity * max(lattice.level + swell - floor_, 0.0));
    let own = sqrt(lattice.gravity * side.depth);
    let incoming = 4.0 * outside - 2.0 * still;
    let outgoing = way * side.across - 2.0 * own;
    // How much faster waves are outside of the edge than inside, but not so slow that there would
    // be less than no water. This is exactly 0 for still water.
    let faster = max(0.25 * (incoming - outgoing - 4.0 * own), -own);
    let rise = faster * (2.0 * own + faster) / lattice.gravity;
    side.across = way * 0.5 * (incoming + outgoing);
    side.level += rise;
    side.depth += rise;
    return side;
}

// The smaller of the slopes to both sides, or 0 at a peak (van Leer's limiter between its
// strictest and its loosest form).
fn limited(a: f32, b: f32) -> f32 {
    if a * b <= 0.0 {
        return 0.0;
    }
    let least = 1.3 * min(abs(a), abs(b));
    return sign(a) * min(least, 0.5 * abs(a + b));
}

// Half of how much a cell's values change from its lower to its upper side.
fn half_slope(below: Side, own: Side, above: Side) -> Side {
    let least = min(min(below.depth, above.depth), own.depth);
    // At the shore, water ends within a cell. There the plain way is safer.
    if !SHARP || least <= lattice.dry {
        return Side(0.0, 0.0, 0.0, 0.0);
    }
    return Side(
        0.5 * limited(own.level - below.level, above.level - own.level),
        0.5 * limited(own.depth - below.depth, above.depth - own.depth),
        0.5 * limited(own.across - below.across, above.across - own.across),
        0.5 * limited(own.along - below.along, above.along - own.along),
    );
}

fn moved(own: Side, slope: Side, way: f32) -> Side {
    return Side(
        own.level + way * slope.level,
        own.depth + way * slope.depth,
        own.across + way * slope.across,
        own.along + way * slope.along,
    );
}

// What goes through a face, from the states on both sides (Harten, Lax, van Leer; with Einfeldt's
// speeds, and the flow along the face taken from upstream).
fn exchange(below: Side, above: Side) -> vec4<f32> {
    let g = lattice.gravity;
    let floor_ = max(below.level - below.depth, above.level - above.depth);
    let levels = max(vec2(below.level, above.level), vec2(floor_));
    let depths = levels - floor_;
    if max(depths.x, depths.y) <= 0.0 {
        return vec4(0.0);
    }
    let waves = sqrt(g * depths);
    let speeds = vec2(below.across, above.across);
    // Means after Roe.
    let roots = sqrt(depths);
    let mean = dot(roots, speeds) / (roots.x + roots.y);
    let wave = sqrt(0.5 * g * (depths.x + depths.y));
    var slowest = min(speeds.x - waves.x, mean - wave);
    var fastest = max(speeds.y + waves.y, mean + wave);
    // Next to dry land, the front runs twice as fast.
    if depths.x <= 0.0 {
        slowest = speeds.y - 2.0 * waves.y;
    }
    if depths.y <= 0.0 {
        fastest = speeds.x + 2.0 * waves.x;
    }
    slowest = min(slowest, 0.0);
    fastest = max(fastest, 0.0);
    let span = fastest - slowest;
    if span <= 0.0 {
        return vec4(0.0);
    }
    let flows = depths * speeds;
    let rise = levels.y - levels.x;
    let mass = (fastest * flows.x - slowest * flows.y + slowest * fastest * rise) / span;
    // The push without the weight of the water on each side, which the cells take care of.
    let push = (fastest * flows.x * speeds.x - slowest * flows.y * speeds.y
        + slowest * fastest * (flows.y - flows.x)) / span;
    let weight = 0.5 * g * rise * (depths.x + depths.y) / span;
    let along = select(above.along, below.along, mass > 0.0);
    return vec4(mass, push - slowest * weight, push - fastest * weight, along);
}

@compute @workgroup_size(64)
fn flow(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.xy;
    if any(at > lattice.size.xy) {
        return;
    }
    // The grid of faces is one longer than that of cells along both axes.
    let i = at.x + (lattice.size.x + 1u) * at.y;
    for (var axis = 0u; axis < 2u; axis++) {
        if at[1u - axis] >= lattice.size[1u - axis] || lattice.size[axis] == 1u {
            faces[2u * i + axis] = vec4(0.0);
            continue;
        }
        let a = beside(at, axis, -2);
        let b = beside(at, axis, -1);
        let c = beside(at, axis, 0);
        let d = beside(at, axis, 1);
        let below = moved(b, half_slope(a, b, c), 1.0);
        let above = moved(c, half_slope(b, c, d), -1.0);
        faces[2u * i + axis] = exchange(below, above);
    }
}

fn face(at: vec2<u32>, axis: u32) -> vec4<f32> {
    return faces[2u * (at.x + (lattice.size.x + 1u) * at.y) + axis];
}

@compute @workgroup_size(64)
fn drain(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.xy;
    if any(at >= lattice.size.xy) {
        return;
    }
    let i = at.x + lattice.size.x * at.y;
    var leaves = 0.0;
    for (var axis = 0u; axis < 2u; axis++) {
        let upper = at + vec2(1u - axis, axis);
        leaves += max(face(upper, axis).x, 0.0) - min(face(at, axis).x, 0.0);
    }
    leaves *= lattice.time_step / lattice.spacing;
    let there = max(now[i] - ground[i], 0.0);
    drains[i] = select(1.0, there / leaves, leaves > there);
}

// How much of the flow through a face there can be, by what the cell has that it comes from.
fn open_share(at: vec2<u32>, axis: u32, mass: f32) -> f32 {
    var from_ = at;
    if mass > 0.0 {
        if at[axis] > 0u {
            from_[axis]--;
        } else if edge(axis, 0u) == 2u {
            from_[axis] = lattice.size[axis] - 1u;
        } else {
            return 1.0;
        }
    } else if at[axis] == lattice.size[axis] {
        if edge(axis, 1u) != 2u {
            return 1.0;
        }
        from_[axis] = 0u;
    }
    return drains[from_.x + lattice.size.x * from_.y];
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.xy;
    if any(at >= lattice.size.xy) {
        return;
    }
    let i = at.x + lattice.size.x * at.y;
    let ratio = lattice.time_step / lattice.spacing;
    var level = now[i];
    var flows = vec2(now[count() + i], now[2u * count() + i]);
    for (var axis = 0u; axis < 2u; axis++) {
        if lattice.size[axis] == 1u {
            continue;
        }
        let next_face = at + vec2(1u - axis, axis);
        let below = face(at, axis);
        let above = face(next_face, axis);
        let enters = below.x * open_share(at, axis, below.x);
        let leaves = above.x * open_share(next_face, axis, above.x);
        level -= ratio * (leaves - enters);
        // The surface can be sloped within the cell.
        let own = beside(at, axis, 0);
        let slope = half_slope(beside(at, axis, -1), own, beside(at, axis, 1));
        let push = above.y - below.z + lattice.gravity * own.depth * 2.0 * slope.level;
        flows[axis] -= ratio * push;
        flows[1u - axis] -= ratio * (leaves * above.w - enters * below.w);
    }
    level = max(level, ground[i]);
    if BLEND {
        level = max(0.5 * next[i] + 0.5 * level, ground[i]);
        flows = 0.5 * vec2(next[count() + i], next[2u * count() + i]) + 0.5 * flows;
    }
    if LAST {
        let depth = level - ground[i];
        let speed = length(flows) / max(depth, lattice.dry);
        if depth <= lattice.dry {
            // A film this thin doesn't flow.
            flows = vec2(0.0);
        } else {
            let rough = lattice.gravity * lattice.friction / pow(depth, 4.0 / 3.0);
            flows *= min(1.0, lattice.most / max(speed, 1e-20));
            flows /= 1.0 + lattice.time_step * rough * speed;
        }
    }
    next[i] = level;
    next[count() + i] = flows.x;
    next[2u * count() + i] = flows.y;
}

@compute @workgroup_size(1)
fn tick() {
    clock[0]++;
}

fn index(at: vec3<u32>) -> u32 {
    return at.x + lattice.size.x * at.y;
}

// For `totals.wgsl`: the depth, the energy compared with still water at a level of 0, the speed of
// the fastest wave, and the energy of the motion.
fn measure(id: vec3<u32>, i: u32) -> vec4<f32> {
    let own = cell(id.xy, 0u);
    let floor_ = max(ground[i], 0.0);
    let square = own.across * own.across + own.along * own.along;
    let motion = 0.5 * own.depth * square;
    let height = 0.5 * lattice.gravity * (own.level * own.level - floor_ * floor_);
    let wave = select(0.0, sqrt(square) + sqrt(lattice.gravity * own.depth), own.depth > lattice.dry);
    return vec4(own.depth, height + motion, wave, motion);
}
