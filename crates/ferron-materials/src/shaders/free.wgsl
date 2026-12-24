
// Bodies that matter moves.
//
// A body that is lighter than the matter at its surface would shake if it only got its push after
// each step. So its speed after the step is found first. `weigh` adds up what the nodes inside of
// it do to it at some speed, and how that depends on the speed, and `answer` finds a better speed
// from that (Newton's method). It isn't linear, because matter can leave and slide. After a few
// rounds all contacts use the speed that was found. What they do to the body can still be a bit
// different from what the speed says, and particles that meet the body do something, too. All of
// that waits until the next step, so nothing is lost.

const FREE: bool = true;

struct Free {
    inverse_mass: vec4<f32>,
    inverse_inertia: array<vec4<f32>, 3>,
    middle: vec4<f32>,
    velocity: vec4<f32>,
    spin: vec4<f32>,
    // How much faster everything else makes it move and turn in a step.
    pull: vec4<f32>,
    twist: vec4<f32>,
}

struct Frees {
    count: u32,
    // Whole numbers in a kilogram, or in one that is a metre away from the middle.
    scale: f32,
    pad: vec2<f32>,
    bodies: array<Free, MOST>,
}

struct Mover {
    middle: vec4<f32>,
    // Now, and before the step.
    velocity: vec4<f32>,
    spin: vec4<f32>,
    old_velocity: vec4<f32>,
    old_spin: vec4<f32>,
    // How far it has turned since the program had a say.
    turned: vec4<f32>,
}

struct Movers {
    bodies: array<Mover, MOST>,
    // All obstacles where they are now.
    solids: array<Obstacle, MOST>,
}

@group(0) @binding(18) var<storage, read_write> movers: Movers;
@group(0) @binding(19) var<uniform> frees: Frees;

// Where the sums are in `pushes`, after those for obstacles and walls: what each body got, what
// waits for it, and what the nodes do to it.
const GOT: u32 = 12u * (MOST + 6u);
const WAITS: u32 = GOT + 12u * MOST;
const NODES: u32 = WAITS + 12u * MOST;
// 6 parts of the push, and 36 that say how it depends on the speed.
const PARTS: u32 = 42u;

fn solid_at(i: u32) -> Obstacle {
    return movers.solids[i];
}

// The number of the body that an obstacle belongs to, or below 0.
fn body_of(solid: Obstacle) -> i32 {
    return i32(solid.axes[0].w) - 1;
}

fn hit(i: u32, solid: Obstacle, place: vec3<f32>, impulse: vec3<f32>) {
    let body = body_of(solid);
    if body < 0 {
        push(i, impulse, cross(place - solid.place, impulse));
        return;
    }
    let turn = cross(place - movers.bodies[body].middle.xyz, impulse);
    for (var k = 0u; k < 3u; k++) {
        add_up(WAITS + 12u * u32(body) + 2u * k, impulse[k] * around.scale);
        add_up(WAITS + 12u * u32(body) + 2u * k + 6u, turn[k] * around.scale);
    }
}

fn whole_at(at: u32, low: u32, high: u32) -> f32 {
    let below = (high & 0x80000000u) != 0u;
    let small = select(low, ~low + 1u, below);
    let large = select(high, ~high + select(0u, 1u, small == 0u), below);
    let size = f32(large) * 4294967296.0 + f32(small);
    return select(size, -size, below);
}

fn load_sum(at: u32) -> f32 {
    return whole_at(at, atomicLoad(&pushes[at]), atomicLoad(&pushes[at + 1u]));
}

fn take_sum(at: u32) -> f32 {
    return whole_at(at, atomicExchange(&pushes[at], 0u), atomicExchange(&pushes[at + 1u], 0u));
}

// `v` after a turn by `angle`, whose length is the angle in radians.
fn turned_by(v: vec3<f32>, angle: vec3<f32>) -> vec3<f32> {
    let half = 0.5 * angle;
    let square = dot(half, half);
    // The quaternion with this direction and a tangent of the half angle, which is close enough
    // for the angles of one step.
    let c = 1.0 / sqrt(1.0 + square);
    let q = half * c;
    let side = 2.0 * cross(q, v);
    return v + c * side + cross(q, side);
}

// Obstacles of a body move with it.
fn carry(body: u32) {
    let mover = movers.bodies[body];
    for (var i = 0u; i < around.count; i++) {
        if body_of(movers.solids[i]) == i32(body) {
            let arm = movers.solids[i].place - mover.middle.xyz;
            movers.solids[i].velocity = mover.velocity.xyz + cross(mover.spin.xyz, arm);
            movers.solids[i].spin = mover.spin.xyz;
        }
    }
}

// All obstacles go to where they are at the start of the step.
@compute @workgroup_size(MOST)
fn ride(@builtin(local_invocation_index) number: u32) {
    if number < around.count {
        let body = body_of(around.obstacles[number]);
        if around.first == 1u || body < 0 {
            movers.solids[number] = around.obstacles[number];
        } else {
            let mover = movers.bodies[body];
            let angle = mover.spin.xyz * space.time_step;
            let arm = turned_by(movers.solids[number].place - mover.middle.xyz, angle);
            movers.solids[number].place =
                mover.middle.xyz + mover.velocity.xyz * space.time_step + arm;
            for (var axis = 0u; axis < 3u; axis++) {
                let turned = turned_by(movers.solids[number].axes[axis].xyz, angle);
                movers.solids[number].axes[axis] = vec4(turned, movers.solids[number].axes[axis].w);
            }
        }
    }
    storageBarrier();
    if number >= frees.count {
        return;
    }
    let free = frees.bodies[number];
    if around.first == 1u {
        movers.bodies[number].middle = free.middle;
        movers.bodies[number].velocity = free.velocity;
        movers.bodies[number].spin = free.spin;
        movers.bodies[number].turned = vec4(0.0);
    } else {
        movers.bodies[number].middle += movers.bodies[number].velocity * space.time_step;
        movers.bodies[number].turned += movers.bodies[number].spin * space.time_step;
    }
    movers.bodies[number].old_velocity = movers.bodies[number].velocity;
    movers.bodies[number].old_spin = movers.bodies[number].spin;
    movers.bodies[number].velocity += free.pull;
    movers.bodies[number].spin += free.twist;
    carry(number);
}

var<workgroup> touched: atomic<u32>;
var<workgroup> tallies: array<array<f32, PARTS>, 64>;

// What the node with this number does to a body, if it only touches the obstacles of `body`, and
// which bodies it touches at all.
fn weigh_node(number: u32, place: vec3<f32>, body: i32, thread: u32) -> u32 {
    let node = nodes[number];
    var velocity = node.xyz;
    var mask = 0u;
    for (var i = 0u; i < around.count; i++) {
        let solid = movers.solids[i];
        let surface = surface_of(solid, place);
        if !feels(number, surface) {
            continue;
        }
        let own = solid.velocity + cross(solid.spin, place - solid.place);
        let way = velocity - own;
        let normal = surface.xyz;
        let after = touch(way, normal, solid.friction);
        velocity = own + after;
        let holder = body_of(solid);
        if holder < 0 {
            continue;
        }
        let into = dot(way, normal);
        if solid.friction >= 0.0 && into >= 0.0 {
            continue;
        }
        mask |= 1u << u32(holder);
        if holder != body {
            continue;
        }
        // The slope of `way - after`.
        var slope = mat3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        if any(after != vec3(0.0)) {
            let along = way - normal * into;
            let ahead = normalize(along);
            let left = 1.0 + solid.friction * into / length(along);
            for (var c = 0u; c < 3u; c++) {
                slope[c] *= 1.0 - left;
                slope[c] += normal * (normal[c] * left) - ahead * (ahead[c] * (1.0 - left))
                    - ahead * (solid.friction * normal[c]);
            }
        }
        let arm = place - movers.bodies[holder].middle.xyz;
        let impulse = (way - after) * node.w;
        let turn = cross(arm, impulse);
        for (var a = 0u; a < 3u; a++) {
            tallies[thread][a] += impulse[a];
            tallies[thread][a + 3u] += turn[a];
        }
        // How the velocity of the body at the node depends on each of its speeds.
        let moves = array(
            vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0),
            vec3(0.0, -arm.z, arm.y), vec3(arm.z, 0.0, -arm.x), vec3(-arm.y, arm.x, 0.0),
        );
        for (var b = 0u; b < 6u; b++) {
            let less = slope * moves[b] * node.w;
            let turned = cross(arm, less);
            for (var a = 0u; a < 3u; a++) {
                tallies[thread][6u + 6u * a + b] += less[a];
                tallies[thread][24u + 6u * a + b] += turned[a];
            }
        }
    }
    return mask;
}

@compute @workgroup_size(64)
fn weigh(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let count = block_count();
    let slot = group.y * ROW + group.x;
    let used = slot < marks[count];
    let block = select(0u, lists[min(slot, count - 1u)], used);
    let number = block * 64u + thread;
    let full = used && nodes[number].w > 0.0;
    let place = node_place(block_place(block) * SIDE + local_place(thread, SIDE));
    if full {
        atomicOr(&touched, weigh_node(number, place, -1, thread));
    }
    let all = workgroupUniformLoad(&touched);
    for (var body = 0u; body < MOST; body++) {
        if (all >> body & 1u) == 0u {
            continue;
        }
        tallies[thread] = array<f32, PARTS>();
        if full {
            weigh_node(number, place, i32(body), thread);
        }
        workgroupBarrier();
        if thread < PARTS {
            var sum = 0.0;
            for (var other = 0u; other < 64u; other++) {
                sum += tallies[other][thread];
            }
            if sum != 0.0 {
                let scale = select(frees.scale, around.scale, thread < 6u);
                add_up(NODES + 2u * (body * PARTS + thread), sum * scale);
            }
        }
        workgroupBarrier();
    }
}

// The next guess for the speeds of a body. The last one stays, and the body gets what it says.
fn solve(body: u32, last: bool) {
    let free = frees.bodies[body];
    let mover = movers.bodies[body];
    var push: array<f32, 6>;
    var hold: array<array<f32, 6>, 6>;
    for (var a = 0u; a < 6u; a++) {
        let sums = NODES + 2u * body * PARTS;
        push[a] = (take_sum(sums + 2u * a) + load_sum(WAITS + 12u * body + 2u * a)) / around.scale;
        for (var b = 0u; b < 6u; b++) {
            hold[a][b] = take_sum(sums + 12u + 12u * a + 2u * b) / frees.scale;
        }
    }
    var light: array<array<f32, 6>, 6>;
    var faster: array<f32, 6>;
    for (var a = 0u; a < 3u; a++) {
        light[a][a] = free.inverse_mass[a];
        faster[a] = mover.old_velocity[a] + free.pull[a] - mover.velocity[a];
        faster[a + 3u] = mover.old_spin[a] + free.twist[a] - mover.spin[a];
        for (var b = 0u; b < 3u; b++) {
            light[a + 3u][b + 3u] = free.inverse_inertia[b][a];
        }
    }
    // (1 + light * hold) faster = what is missing + light * push
    var left: array<array<f32, 6>, 6>;
    for (var a = 0u; a < 6u; a++) {
        for (var k = 0u; k < 6u; k++) {
            faster[a] += light[a][k] * push[k];
        }
        for (var b = 0u; b < 6u; b++) {
            left[a][b] = select(0.0, 1.0, a == b);
            for (var k = 0u; k < 6u; k++) {
                left[a][b] += light[a][k] * hold[k][b];
            }
        }
    }
    for (var a = 0u; a < 6u; a++) {
        var best = a;
        for (var b = a + 1u; b < 6u; b++) {
            if abs(left[b][a]) > abs(left[best][a]) {
                best = b;
            }
        }
        let row = left[best];
        left[best] = left[a];
        left[a] = row;
        let value = faster[best];
        faster[best] = faster[a];
        faster[a] = value;
        for (var b = a + 1u; b < 6u; b++) {
            let share = left[b][a] / left[a][a];
            for (var k = a; k < 6u; k++) {
                left[b][k] -= share * left[a][k];
            }
            faster[b] -= share * faster[a];
        }
    }
    for (var i = 0u; i < 6u; i++) {
        let a = 5u - i;
        for (var b = a + 1u; b < 6u; b++) {
            faster[a] -= left[a][b] * faster[b];
        }
        faster[a] /= left[a][a];
    }
    movers.bodies[body].velocity += vec4(faster[0], faster[1], faster[2], 0.0);
    movers.bodies[body].spin += vec4(faster[3], faster[4], faster[5], 0.0);
    carry(body);
    if !last {
        return;
    }
    for (var a = 0u; a < 6u; a++) {
        var given = push[a];
        for (var b = 0u; b < 6u; b++) {
            given -= hold[a][b] * faster[b];
        }
        add_up(GOT + 12u * body + 2u * a, given * around.scale);
        add_up(WAITS + 12u * body + 2u * a, -given * around.scale);
    }
}

@compute @workgroup_size(1)
fn answer(@builtin(global_invocation_id) id: vec3<u32>) {
    solve(id.x, false);
}

@compute @workgroup_size(1)
fn answer_last(@builtin(global_invocation_id) id: vec3<u32>) {
    solve(id.x, true);
}

// The contacts of the nodes, for the speeds that were found.
@compute @workgroup_size(64)
fn slide(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = group.y * ROW + group.x;
    if slot >= marks[block_count()] {
        return;
    }
    let block = lists[slot];
    let node = nodes[block * 64u + thread];
    if node.w > 0.0 {
        let at = block_place(block) * SIDE + local_place(thread, SIDE);
        nodes[block * 64u + thread] = vec4(meet_node(at, node.xyz, node.w), node.w);
    }
}
