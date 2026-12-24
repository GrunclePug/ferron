// One step of matter: sort the particles into cells, add them to the grid, move the grid, and
// move the particles with it. It comes after `laws.wgsl`.
//
// The grid is made of blocks of 64 nodes: 8 x 8 in 2D, 4 x 4 x 4 in 3D. A particle touches the 3
// nodes along each axis that start at its base node. Only blocks that some particle touches are
// ever looked at.

const BITS: u32 = 5u - DIM;
const SIDE: u32 = 1u << BITS;
// The nodes that the particles of a block touch.
const HALO: u32 = SIDE + 2u;
const HALO_NODES: u32 = select(HALO * HALO, HALO * HALO * HALO, DIM == 3u);
// Nodes beyond a wall.
const MARGIN: u32 = 2u;
// How far from an obstacle a node with a liquid already feels it, in cells.
const NEAR: f32 = 0.95;
// How far an obstacle moves a particle out of itself in one step at most, in cells.
const WAY_OUT: f32 = 0.1;
// Workgroups along the first axis of a dispatch, which can't have more than 65535 of them.
const ROW: u32 = 1024u;

struct Space {
    lower: vec3<f32>,
    cell: f32,
    blocks: vec3<u32>,
    time_step: f32,
    cells: vec3<u32>,
    count: u32,
    gravity: vec3<f32>,
    wrap: u32,
    walls: array<vec4<f32>, 2>,
    // Whether any of the materials is a liquid.
    wet: u32,
    pad: u32,
    pad_too: u32,
    pad_as_well: u32,
    materials: array<Material, 16>,
}

struct Obstacle {
    place: vec3<f32>,
    friction: f32,
    velocity: vec3<f32>,
    kind: u32,
    spin: vec3<f32>,
    slope: f32,
    size: vec4<f32>,
    axes: array<vec4<f32>, 3>,
}

struct Around {
    // How many obstacles there are.
    count: u32,
    // Whole numbers in a newton second.
    scale: f32,
    tool: u32,
    reach: f32,
    hand: vec3<f32>,
    strength: f32,
    // Which way the pointer looks, or nothing in 2D.
    along: vec3<f32>,
    // 1 in the first step after the program had a say.
    first: u32,
    velocity: vec3<f32>,
    pad_too: u32,
    obstacles: array<Obstacle, MOST>,
}

// What the hand does.
const GRAB: u32 = 1u;
const CUT: u32 = 2u;

// How many of what follows a particle has: position, velocity, how the velocity changes, strain,
// memory, volume, and label.
const PLACE: u32 = 0u;
const VELOCITY: u32 = DIM;
const RATE: u32 = 2u * DIM;
const STRAIN: u32 = 2u * DIM + DIM * DIM;
const MEMORY: u32 = STRAIN + select(4u, 6u, DIM == 3u);
const VOLUME: u32 = MEMORY + 1u;
const LABEL: u32 = MEMORY + 2u;
const WORDS: u32 = MEMORY + 3u;

@group(0) @binding(0) var<uniform> space: Space;
@group(0) @binding(1) var<storage, read> particles: array<u32>;
@group(0) @binding(2) var<storage, read_write> keys: array<u32>;
@group(0) @binding(3) var<storage, read> starts: array<u32>;
@group(0) @binding(4) var<storage, read> order: array<u32>;
// For every block how many before it are touched, then the same for blocks with particles.
@group(0) @binding(5) var<storage, read_write> marks: array<u32>;
// The numbers of the touched blocks, then of the ones with particles.
@group(0) @binding(6) var<storage, read_write> lists: array<u32>;
@group(0) @binding(7) var<storage, read_write> groups: array<u32, 6>;
@group(0) @binding(8) var<storage, read_write> parts: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> nodes: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> pushes: array<atomic<u32>>;
@group(0) @binding(11) var<uniform> around: Around;
@group(0) @binding(12) var<storage, read_write> moved: array<u32>;
@group(0) @binding(13) var<storage, read_write> positions: array<f32>;
@group(0) @binding(14) var<storage, read_write> velocities: array<f32>;
@group(0) @binding(15) var<storage, read_write> labels: array<u32>;
// The volume at rest of all matter around each node, and of the liquids in it. Then for each node
// how much room matter and solid things take up around it, and which part of the matter is liquid.
// Only there if any of the materials is a liquid.
@group(0) @binding(16) var<storage, read_write> room_parts: array<vec2<f32>>;
@group(0) @binding(17) var<storage, read_write> rooms: array<vec2<f32>>;

// The grid

fn wraps(axis: u32) -> bool {
    return (space.wrap >> axis & 1u) == 1u;
}

fn block_at(coord: UVec) -> u32 {
    var block = 0u;
    for (var axis = DIM; axis > 0u; axis--) {
        block = block * space.blocks[axis - 1u] + coord[axis - 1u];
    }
    return block;
}

fn block_place(block: u32) -> UVec {
    var rest = block;
    var coord: UVec;
    for (var axis = 0u; axis < DIM; axis++) {
        coord[axis] = rest % space.blocks[axis];
        rest /= space.blocks[axis];
    }
    return coord;
}

fn block_count() -> u32 {
    return space.blocks.x * space.blocks.y * space.blocks.z;
}

fn local_at(coord: UVec, side: u32) -> u32 {
    var index = 0u;
    for (var axis = DIM; axis > 0u; axis--) {
        index = index * side + coord[axis - 1u];
    }
    return index;
}

fn local_place(index: u32, side: u32) -> UVec {
    var rest = index;
    var coord: UVec;
    for (var axis = 0u; axis < DIM; axis++) {
        coord[axis] = rest % side;
        rest /= side;
    }
    return coord;
}

fn node_at(coord: UVec) -> u32 {
    return block_at(coord >> UVec(BITS)) * 64u + local_at(coord & UVec(SIDE - 1u), SIDE);
}

// Where a place is on the grid, in nodes from the first one. Along an axis without walls that can
// be below 0.
fn grid_place(place: Vec) -> Vec {
    var x: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        x[axis] = (place[axis] - space.lower[axis]) / space.cell
            + select(f32(MARGIN), 0.0, wraps(axis));
    }
    return x;
}

// The base node, one block or more before the first one along an axis without walls.
fn base_of(x: Vec) -> IVec {
    var base: IVec;
    for (var axis = 0u; axis < DIM; axis++) {
        let last = i32(space.blocks[axis] * SIDE);
        // Between walls a particle and all its nodes are always on the grid.
        base[axis] = clamp(i32(floor(x[axis] - 0.5)), select(0, -1, wraps(axis)),
            select(last - 3, last - 1, wraps(axis)));
    }
    return base;
}

// The number of a node that may be around the corner.
fn wrapped(coord: IVec) -> UVec {
    var at: UVec;
    for (var axis = 0u; axis < DIM; axis++) {
        let size = i32(space.blocks[axis] * SIDE);
        at[axis] = u32(coord[axis] + select(0, size, coord[axis] < 0)
            - select(0, size, coord[axis] >= size));
    }
    return at;
}

fn weights_of(f: Vec) -> array<Vec, 3> {
    return array<Vec, 3>(
        0.5 * (1.5 - f) * (1.5 - f),
        0.75 - (f - 1.0) * (f - 1.0),
        0.5 * (f - 0.5) * (f - 0.5),
    );
}

// Particles

fn word(p: u32, i: u32) -> f32 {
    return bitcast<f32>(particles[p * WORDS + i]);
}

fn vector(p: u32, first: u32) -> Vec {
    var v: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        v[axis] = word(p, first + axis);
    }
    return v;
}

fn load_rate(p: u32) -> mat3x3<f32> {
    var rate: mat3x3<f32>;
    for (var column = 0u; column < DIM; column++) {
        for (var row = 0u; row < DIM; row++) {
            rate[column][row] = word(p, RATE + column * DIM + row);
        }
    }
    return rate;
}

fn load_strain(p: u32) -> mat3x3<f32> {
    let x = word(p, STRAIN);
    let y = word(p, STRAIN + 1u);
    let z = word(p, STRAIN + 2u);
    let xy = word(p, STRAIN + 3u);
    if DIM == 2u {
        return mat3x3<f32>(x, xy, 0.0, xy, y, 0.0, 0.0, 0.0, z);
    }
    let yz = word(p, STRAIN + 4u);
    let xz = word(p, STRAIN + 5u);
    return mat3x3<f32>(x, xy, xz, xy, y, yz, xz, yz, z);
}

fn material_of(p: u32) -> Material {
    return space.materials[particles[p * WORDS + LABEL] & 0xffu];
}

// 1. The cell of every particle.

@compute @workgroup_size(256)
fn locate(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < space.count {
        keys[id.x] = node_at(wrapped(base_of(grid_place(vector(id.x, PLACE)))));
    }
}

// 2. Which blocks have particles, and which are touched by them.

fn is_full(block: u32) -> bool {
    return starts[block * 64u] != starts[block * 64u + 64u];
}

@compute @workgroup_size(256)
fn mark(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let block = group.x * 256u + thread;
    let count = block_count();
    if block == count {
        // Behind the last one, where the sum of all ends up.
        marks[2u * count] = 0u;
    }
    if block >= count {
        return;
    }
    let coord = block_place(block);
    var touched = false;
    for (var k = 0u; k < (1u << DIM); k++) {
        let near = neighbour(coord, k);
        touched |= near < count && is_full(near);
    }
    marks[block] = u32(touched);
    marks[count + block] = u32(is_full(block));
}

// The block that is one back along the axes in `k`, or a number that no block has.
fn neighbour(coord: UVec, k: u32) -> u32 {
    var at = coord;
    for (var axis = 0u; axis < DIM; axis++) {
        if (k >> axis & 1u) == 0u {
            continue;
        }
        if at[axis] == 0u {
            if !wraps(axis) {
                return 0xffffffffu;
            }
            at[axis] = space.blocks[axis];
        }
        at[axis] -= 1u;
    }
    return block_at(at);
}

@compute @workgroup_size(256)
fn list(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let mark = group.x * 256u + thread;
    let count = block_count();
    if mark >= 2u * count {
        return;
    }
    let first = marks[count];
    let before = marks[mark];
    if marks[mark + 1u] != before {
        // The two lists have room for all blocks each.
        lists[select(before, count + before - first, mark >= count)] = mark % count;
    }
    if mark == 0u {
        let last = marks[2u * count] - first;
        groups = array<u32, 6>(
            min(first, ROW), (first + ROW - 1u) / ROW, 1u,
            min(last, ROW), (last + ROW - 1u) / ROW, 1u,
        );
    }
}

// 3. The threads of a block take turns to add their particles to the nodes around: in every round
// each thread adds one particle of its cell, and within a round no two write to the same node.

var<workgroup> halo: array<vec4<f32>, HALO_NODES>;
var<workgroup> halo_room: array<vec2<f32>, HALO_NODES>;
var<workgroup> most: atomic<u32>;

@compute @workgroup_size(64)
fn scatter(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let count = block_count();
    let slot = group.y * ROW + group.x;
    let used = slot < marks[2u * count] - marks[count];
    let block = select(0u, lists[count + min(slot, count - 1u)], used);
    let cell = block * 64u + thread;
    let first = starts[cell];
    let last = select(first, starts[cell + 1u], used);
    let place = local_place(thread, SIDE);
    let base = Vec(block_place(block) * SIDE + place);
    atomicMax(&most, last - first);
    let rounds = workgroupUniformLoad(&most);
    for (var i = 0u; i < rounds; i++) {
        let mine = first + i < last;
        var weights: array<Vec, 3>;
        // Momentum and mass at the base node, and how the momentum changes along each axis.
        var value: vec4<f32>;
        var along: array<vec3<f32>, 3>;
        var room: vec2<f32>;
        if mine {
            let p = order[first + i];
            let law = material_of(p);
            let volume = word(p, VOLUME);
            let mass = law.density * volume;
            let rate = load_rate(p);
            let tau = stress(law, load_strain(p), word(p, MEMORY), rate);
            let push = 4.0 * space.time_step * volume / space.cell;
            // The cell is the one it was sorted into, even if rounding would put it into the
            // next one here.
            var f = grid_place(vector(p, PLACE)) - base;
            for (var axis = 0u; axis < DIM; axis++) {
                // The first nodes along an axis without walls also belong to its end.
                f[axis] += select(0.0, f32(space.blocks[axis] * SIDE), f[axis] < -1.0);
            }
            weights = weights_of(f);
            var motion = mass * wide(vector(p, VELOCITY));
            for (var axis = 0u; axis < DIM; axis++) {
                along[axis] = rate[axis] * (mass * space.cell) - tau[axis] * push;
                motion -= along[axis] * f[axis];
            }
            value = vec4(motion, mass);
            room = vec2(volume, select(0.0, volume, law.kind == LIQUID));
        }
        for (var k = 0u; k < NEIGHBOURS; k++) {
            if mine {
                let offset = local_place(k, 3u);
                var weight = 1.0;
                var motion = value.xyz;
                for (var axis = 0u; axis < DIM; axis++) {
                    weight *= weights[offset[axis]][axis];
                    motion += along[axis] * f32(offset[axis]);
                }
                let node = local_at(place + offset, HALO);
                halo[node] += weight * vec4(motion, value.w);
                if space.wet == 1u {
                    halo_room[node] += weight * room;
                }
            }
            workgroupBarrier();
        }
    }
    if used {
        for (var i = thread; i < HALO_NODES; i += 64u) {
            parts[slot * HALO_NODES + i] = halo[i];
            if space.wet == 1u {
                room_parts[slot * HALO_NODES + i] = halo_room[i];
            }
        }
    }
}

fn wide(v: Vec) -> vec3<f32> {
    var all: vec3<f32>;
    for (var axis = 0u; axis < DIM; axis++) {
        all[axis] = v[axis];
    }
    return all;
}

// 4. Every node adds up what the blocks around have for it, and then moves on.

@compute @workgroup_size(64)
fn collect(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let count = block_count();
    let slot = group.y * ROW + group.x;
    if slot >= marks[count] {
        return;
    }
    let block = lists[slot];
    let coord = block_place(block);
    let local = local_place(thread, SIDE);
    var sum: vec4<f32>;
    var room: vec2<f32>;
    for (var k = 0u; k < (1u << DIM); k++) {
        // Blocks further back only reach the first two nodes of this one.
        var at = local;
        for (var axis = 0u; axis < DIM; axis++) {
            at[axis] += (k >> axis & 1u) * SIDE;
        }
        if any(at >= UVec(HALO)) {
            continue;
        }
        let near = neighbour(coord, k);
        if near < count && marks[count + near + 1u] != marks[count + near] {
            let part = marks[count + near] - marks[count];
            let there = part * HALO_NODES + local_at(at, HALO);
            sum += parts[there];
            if space.wet == 1u {
                room += room_parts[there];
            }
        }
    }
    let node = coord * SIDE + local;
    if space.wet == 1u {
        // What is solid is full.
        let solid = (1.0 - open_at(node)) * pow(space.cell, f32(DIM));
        rooms[block * 64u + thread] = vec2(
            room.x + solid,
            select(0.0, room.y / room.x, room.x > 0.0),
        );
    }
    if sum.w > 0.0 {
        var velocity = drive_node(node, sum.xyz / sum.w);
        if !FREE {
            velocity = meet_node(node, velocity, sum.w);
        }
        sum = vec4(velocity, sum.w);
    }
    nodes[block * 64u + thread] = sum;
}

fn node_place(node: UVec) -> vec3<f32> {
    var place: vec3<f32>;
    for (var axis = 0u; axis < DIM; axis++) {
        place[axis] = space.lower[axis]
            + (f32(node[axis]) - select(f32(MARGIN), 0.0, wraps(axis))) * space.cell;
    }
    return place;
}

// How much of what a node reaches is outside something solid whose surface is this many cells
// away: the integral of its weights from there on.
fn outside(far: f32) -> f32 {
    let x = clamp(far, -1.5, 1.5);
    if abs(x) < 0.5 {
        return 0.5 + x * (0.75 - x * x / 3.0);
    }
    let rest = 1.5 - abs(x);
    let less = rest * rest * rest / 6.0;
    return select(less, 1.0 - less, x > 0.0);
}

// How much of what a node reaches isn't solid.
fn open_at(node: UVec) -> f32 {
    let place = node_place(node);
    var open = 1.0;
    for (var i = 0u; i < around.count; i++) {
        open *= outside(surface_of(solid_at(i), place).w / space.cell);
    }
    for (var axis = 0u; axis < DIM; axis++) {
        if !wraps(axis) {
            let from_lower = f32(node[axis]) - f32(MARGIN);
            open *= outside(from_lower) * outside(f32(space.cells[axis]) - from_lower);
        }
    }
    return open;
}

// Whether a node feels an obstacle whose surface is there. `plain.rs` says why liquids do from
// further away.
fn feels(node: u32, surface: vec4<f32>) -> bool {
    let wet = space.wet == 1u && rooms[node].y > 0.5;
    return surface.w < select(0.0, NEAR * space.cell, wet);
}

// The new velocity of a node, if it touches nothing.
fn drive_node(node: UVec, start: vec3<f32>) -> vec3<f32> {
    var velocity = start + space.gravity * space.time_step;
    let place = node_place(node);
    if around.tool == GRAB {
        // Whatever is close follows the hand, and less so further away.
        let off = place - around.hand;
        let far = length(off - around.along * dot(off, around.along)) / around.reach;
        if far < 1.0 {
            let share = 1.0 - exp(-around.strength * (1.0 - far * far) * space.time_step);
            // Along the view there is nothing to follow.
            let way = around.velocity - velocity;
            velocity += share * (way - around.along * dot(way, around.along));
        }
    }
    return velocity;
}

// What the obstacles and walls around it make of that.
fn meet_node(node: UVec, start: vec3<f32>, mass: f32) -> vec3<f32> {
    var velocity = start;
    let place = node_place(node);
    for (var i = 0u; i < around.count; i++) {
        let solid = solid_at(i);
        let surface = surface_of(solid, place);
        if !feels(node_at(node), surface) {
            continue;
        }
        let arm = place - solid.place;
        let own = solid.velocity + cross(solid.spin, arm);
        let after = own + touch(velocity - own, surface.xyz, solid.friction);
        hit(i, solid, place, (velocity - after) * mass);
        velocity = after;
    }
    for (var axis = 0u; axis < DIM; axis++) {
        if wraps(axis) {
            continue;
        }
        var normal: vec3<f32>;
        var side = 0u;
        if node[axis] <= MARGIN {
            normal[axis] = 1.0;
        } else if node[axis] >= MARGIN + space.cells[axis] {
            normal[axis] = -1.0;
            side = 1u;
        } else {
            continue;
        }
        let after = touch(velocity, normal, space.walls[side][axis]);
        push(MOST + 2u * axis + side, (velocity - after) * mass, vec3(0.0));
        velocity = after;
    }
    return velocity;
}

// What is left of the velocity of matter relative to a surface it touches.
fn touch(v: vec3<f32>, normal: vec3<f32>, friction: f32) -> vec3<f32> {
    if friction < 0.0 {
        return vec3(0.0);
    }
    let into = dot(v, normal);
    if into >= 0.0 {
        return v;
    }
    let along = v - normal * into;
    let speed = length(along);
    if speed <= -friction * into {
        return vec3(0.0);
    }
    return along * (1.0 + friction * into / speed);
}

// Add to what an obstacle feels. Whole numbers with 64 bits give the same sum in any order.
fn push(obstacle: u32, force: vec3<f32>, torque: vec3<f32>) {
    for (var i = 0u; i < 6u; i++) {
        var value: f32;
        if i < 3u {
            value = force[i];
        } else {
            value = torque[i - 3u];
        }
        add_up((obstacle * 6u + i) * 2u, value * around.scale);
    }
}

fn add_up(at: u32, value: f32) {
    let whole = round(value);
    if whole == 0.0 {
        return;
    }
    // Small numbers below 0 would lose digits if the sign was in here.
    let size = abs(whole);
    var high = u32(size / 4294967296.0);
    var low = u32(size - f32(high) * 4294967296.0);
    if whole < 0.0 {
        high = ~high + select(0u, 1u, low == 0u);
        low = ~low + 1u;
    }
    let before = atomicAdd(&pushes[at], low);
    let carry = select(0u, 1u, before + low < before);
    atomicAdd(&pushes[at + 1u], high + carry);
}

// The way out of an obstacle, and below 0 if the place is inside, how far that is. `obstacle.rs`
// has the same.

fn farther(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return select(a, b, b.w > a.w);
}

fn surface_of(solid: Obstacle, place: vec3<f32>) -> vec4<f32> {
    let off = place - solid.place;
    let at = vec3(
        dot(off, solid.axes[0].xyz),
        dot(off, solid.axes[1].xyz),
        dot(off, solid.axes[2].xyz),
    );
    let found = surface_at(solid, at);
    return vec4(
        solid.axes[0].xyz * found.x + solid.axes[1].xyz * found.y + solid.axes[2].xyz * found.z,
        found.w,
    );
}

fn ball_at(at: vec3<f32>, radius: f32) -> vec4<f32> {
    let far = length(at);
    if far == 0.0 {
        return vec4(0.0, 1.0, 0.0, -radius);
    }
    return vec4(at / far, far - radius);
}

fn surface_at(solid: Obstacle, at: vec3<f32>) -> vec4<f32> {
    let a = solid.size.x;
    let b = solid.size.y;
    let c = solid.size.z;
    let d = solid.size.w;
    let across = length(at.xz);
    var out = vec3(1.0, 0.0, 0.0);
    if across > 0.0 {
        out = vec3(at.x, 0.0, at.z) / across;
    }
    let up = vec3(0.0, select(1.0, -1.0, at.y < 0.0), 0.0);
    switch solid.kind {
        case 0u {
            return vec4(0.0, 1.0, 0.0, at.y);
        }
        case 1u {
            return ball_at(at, a);
        }
        case 2u {
            let over = abs(at) - solid.size.xyz;
            let sign = select(vec3(1.0), vec3(-1.0), at < vec3(0.0));
            return farther(
                farther(vec4(sign.x, 0.0, 0.0, over.x), vec4(0.0, sign.y, 0.0, over.y)),
                vec4(0.0, 0.0, sign.z, over.z),
            );
        }
        case 3u {
            return ball_at(at - vec3(0.0, clamp(at.y, -b, b), 0.0), a);
        }
        case 4u {
            let outside = farther(vec4(out, across - a), vec4(up, abs(at.y) - b));
            let room = farther(vec4(out, across - (a - c)), vec4(0.0, -1.0, 0.0, c - b - at.y));
            return farther(outside, -room);
        }
        default {
            let outside = farther(vec4(out, across - a - c), vec4(up, abs(at.y) - b - c));
            let wide = sqrt(d * d + solid.slope * solid.slope * at.y * at.y);
            var side = vec4(out, across - a);
            if wide < a {
                let steep = solid.slope * solid.slope * at.y / wide;
                side = vec4(out - vec3(0.0, steep, 0.0), across - wide) / sqrt(1.0 + steep * steep);
            }
            let room = farther(side, vec4(up, abs(at.y) - b));
            return farther(outside, -room);
        }
    }
}

// 5. Every particle gets its velocity from the nodes around it, moves, and deforms. They are
// written in the order of their cells, so that neighbours stay close in memory.

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= space.count {
        return;
    }
    let p = order[id.x];
    let place = vector(p, PLACE);
    let x = grid_place(place);
    let base = base_of(x);
    let f = x - Vec(base);
    let weights = weights_of(f);
    var velocity: vec3<f32>;
    var rate: mat3x3<f32>;
    var room = 0.0;
    for (var k = 0u; k < NEIGHBOURS; k++) {
        let offset = local_place(k, 3u);
        var weight = 1.0;
        for (var axis = 0u; axis < DIM; axis++) {
            weight *= weights[offset[axis]][axis];
        }
        let node = node_at(wrapped(base + IVec(offset)));
        let value = weight * nodes[node].xyz;
        if space.wet == 1u {
            room += weight * rooms[node].x;
        }
        velocity += value;
        for (var axis = 0u; axis < DIM; axis++) {
            rate[axis] += value * (f32(offset[axis]) - f[axis]);
        }
    }
    rate *= 4.0 / space.cell;

    let law = material_of(p);
    let change = rate * space.time_step;
    var memory = word(p, MEMORY);
    if around.tool == CUT && law.kind == ELASTIC {
        let off = wide(place) - around.hand;
        if length(off - around.along * dot(off, around.along)) < around.reach {
            memory = max(memory, 1.0);
        }
    }
    var state = settle(law, space.time_step, deform(load_strain(p), change), memory, change);
    if law.kind == LIQUID {
        let full = room / pow(space.cell, f32(DIM));
        state.memory = crowded(law, space.time_step, state.memory, full);
    }

    // Nodes outside an obstacle still move into it, and a particle listens to them, too. So it has
    // to meet the surface itself.
    var out: vec3<f32>;
    for (var i = 0u; i < around.count; i++) {
        let solid = solid_at(i);
        let next = wide(place) + velocity * space.time_step + out;
        let surface = surface_of(solid, next);
        if surface.w >= 0.0 {
            continue;
        }
        let arm = next - solid.place;
        let own = solid.velocity + cross(solid.spin, arm);
        let after = own + touch(velocity - own, surface.xyz, solid.friction);
        hit(i, solid, next, (velocity - after) * law.density * word(p, VOLUME));
        velocity = after;
        if solid.friction >= 0.0 {
            out += surface.xyz * min(-surface.w, WAY_OUT * space.cell);
        }
    }

    let to = id.x * WORDS;
    for (var axis = 0u; axis < DIM; axis++) {
        let lower = space.lower[axis];
        let size = f32(space.cells[axis]) * space.cell;
        var next = place[axis] + velocity[axis] * space.time_step + out[axis];
        if wraps(axis) {
            next += select(0.0, size, next < lower) - select(0.0, size, next >= lower + size);
        } else {
            next = clamp(next, lower, lower + size);
        }
        moved[to + PLACE + axis] = bitcast<u32>(next);
        moved[to + VELOCITY + axis] = bitcast<u32>(velocity[axis]);
        for (var row = 0u; row < DIM; row++) {
            moved[to + RATE + axis * DIM + row] = bitcast<u32>(rate[axis][row]);
        }
        moved[to + STRAIN + axis] = bitcast<u32>(state.strain[axis][axis]);
    }
    moved[to + STRAIN + 2u] = bitcast<u32>(state.strain[2][2]);
    moved[to + STRAIN + 3u] = bitcast<u32>(state.strain[0][1]);
    if DIM == 3u {
        moved[to + STRAIN + 4u] = bitcast<u32>(state.strain[1][2]);
        moved[to + STRAIN + DIM + 2u] = bitcast<u32>(state.strain[0][2]);
    }
    moved[to + MEMORY] = bitcast<u32>(state.memory);
    moved[to + VOLUME] = particles[p * WORDS + VOLUME];
    moved[to + LABEL] = particles[p * WORDS + LABEL];
}

// 6. What others want to know about the particles, in buffers of their own.

@compute @workgroup_size(256)
fn show(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= space.count {
        return;
    }
    for (var axis = 0u; axis < DIM; axis++) {
        positions[id.x * DIM + axis] = word(id.x, PLACE + axis);
        velocities[id.x * DIM + axis] = word(id.x, VELOCITY + axis);
    }
    labels[id.x] = particles[id.x * WORDS + LABEL];
}
