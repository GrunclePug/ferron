
// Bodies that the air moves.
//
// In a step, air at a wall pushes it back in proportion to its speed. If a body is lighter than the
// air next to it, a push for the speed it had before is far too strong, and it shakes harder and
// harder. So the speed after the step is found first: `foresee` adds up the push that is known and
// how much less of it there is for each bit of speed, and `settle` solves for the speed. That is
// exact, because all of it is linear in the speed.
//
// Some of what comes back from walls has been worked out in the step before, for the speed then.
// `told` is that speed, and the difference still has to be added.

// First what the program says, 6 vectors for each body: the inverse mass along each axis and 1 if
// the body is free, the columns of the inverse inertia, and how much faster everything else makes
// it move and turn in a step. Then 4 for each: the velocity and spin that were told, and how much
// they have changed since.
@group(0) @binding(11) var<storage, read_write> frees: array<vec4<f32>>;

// The cells with something solid next to them: how many groups of 64 these are, two times 1, their
// number, and then the cells.
@group(0) @binding(12) var<storage, read_write> nears: array<atomic<u32>>;

const SAID = 6u;
const TOLD = 4u;
const HOLD_SCALE = 1048576.0;

// Remember a cell that has something solid next to it.
fn note(n: u32) {
    let number = atomicAdd(&nears[3], 1u);
    if number % 64u == 0u {
        atomicAdd(&nears[0], 1u);
    }
    atomicStore(&nears[4u + number], n);
}

fn body_count() -> u32 {
    return arrayLength(&frees) / (SAID + TOLD);
}

fn is_free(body: u32) -> bool {
    return frees[SAID * body].w != 0.0;
}

// Where `forces` has the sums for a body. Those of a free one wait there for `settle`, which puts
// what the body got where all others have theirs.
fn sums_of(body: u32) -> u32 {
    return 12u * select(body, body + body_count(), is_free(body));
}

fn speed_of(body: u32, place: Vec, first: u32) -> Vec {
    let told = SAID * body_count() + TOLD * body + first;
    let speed = frees[told].xyz
        + cross(frees[told + 1u].xyz, way_between(motions[body].centre, place));
    var out: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        out[axis] = speed[axis];
    }
    return out;
}

// The velocity of a body for which walls have sent things back.
fn told_at(body: u32, place: Vec) -> Vec {
    if !is_free(body) {
        return motion_at(body, place);
    }
    return speed_of(body, place, 0u);
}

// What is missing from it in this step.
fn changed_at(body: u32, place: Vec) -> Vec {
    return speed_of(body, place, 2u);
}

// The push and turn of the body that a cell touches, and how both depend on its speed: the lower
// half of a matrix, row by row.
var<private> held: array<f32, 27>;
var<private> holder: u32;

// Add any number to a sum of 64 bits.
fn add_long(place: u32, value: f32) {
    let size = round(abs(value));
    let above = floor(size / 4294967296.0);
    var high = u32(above);
    var low = u32(size - above * 4294967296.0);
    if value < 0.0 {
        low = ~low + 1u;
        high = ~high + select(0u, 1u, low == 0u);
    }
    let old = atomicAdd(&forces[place], low);
    atomicAdd(&forces[place + 1u], high + select(0u, 1u, old + low < old));
}

// Take a sum of 64 bits, and leave 0.
fn take_long(place: u32) -> f32 {
    var low = atomicExchange(&forces[place], 0u);
    var high = atomicExchange(&forces[place + 1u], 0u);
    let below = (high & 0x80000000u) != 0u;
    if below {
        low = ~low + 1u;
        high = ~high + select(0u, 1u, low == 0u);
    }
    let size = f32(high) * 4294967296.0 + f32(low);
    return select(size, -size, below);
}

fn holds_of(body: u32) -> u32 {
    return 24u * body_count() + 42u * body;
}

fn let_go() {
    let sums = 12u * (holder + body_count());
    for (var i = 0u; i < 6u; i++) {
        if held[i] != 0.0 {
            add_long(sums + 2u * i, held[i] * select(TORQUE_SCALE, FORCE_SCALE, i < 3u));
        }
        held[i] = 0.0;
    }
    let holds = holds_of(holder);
    for (var i = 0u; i < 21u; i++) {
        if held[6u + i] != 0.0 {
            add_long(holds + 2u * i, held[6u + i] * HOLD_SCALE);
        }
        held[6u + i] = 0.0;
    }
}

// The same as `back`, but only for what it does to a free body.
fn touch(
    at: Vec, way: Vec, weight: f32, here: f32, there: u32, tight: bool, sent: f32, along: f32,
) {
    let body = body_of(there);
    if !is_free(body) {
        return;
    }
    if body != holder {
        let_go();
        holder = body;
    }
    let q = select(part_of_way(here, there), 0.5, tight);
    let place = at + q * way;
    let speed = motion_at(body, place);
    var hold = 6.0 * weight;
    var push: f32;
    if q >= 0.5 && !tight {
        hold /= 2.0 * q;
        push = -hold * dot(way, speed - told_at(body, place));
    } else {
        push = (1.0 + 2.0 * q) * sent + (1.0 - 2.0 * q) * along - hold * dot(way, speed);
    }
    var along_way = vec3(0.0);
    for (var axis = 0u; axis < DIM; axis++) {
        along_way[axis] = way[axis];
    }
    let around = cross(way_between(motions[body].centre, place), along_way);
    let ways = array(along_way.x, along_way.y, along_way.z, around.x, around.y, around.z);
    var n = 6u;
    for (var a = 0u; a < 6u; a++) {
        held[a] += push * ways[a];
        for (var b = 0u; b < a + 1u; b++) {
            held[n] += hold * ways[a] * ways[b];
            n++;
        }
    }
}

// What the air does to free bodies in this step, if they don't get faster.
@compute @workgroup_size(64)
fn foresee(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&nears[3]) {
        return;
    }
    let n = atomicLoad(&nears[4u + id.x]);
    let row = n / air.cells.x;
    let at = own_place(vec3(n % air.cells.x, row % air.cells.y, row / air.cells.y));
    var next = ahead(at);
    var f = load(n, &next);
    touch_solids(n, at, &next, &f, solids[n]);
    let_go();
}

// The speed of every body after this step.
@compute @workgroup_size(16)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    let body = id.x;
    if body >= body_count() {
        return;
    }
    let told = SAID * body_count() + TOLD * body;
    if !is_free(body) {
        frees[told] = motions[body].velocity;
        frees[told + 1u] = motions[body].spin;
        frees[told + 2u] = vec4(0.0);
        frees[told + 3u] = vec4(0.0);
        return;
    }
    var push: array<f32, 6>;
    for (var a = 0u; a < 6u; a++) {
        push[a] = take_long(12u * (body + body_count()) + 2u * a)
            / select(TORQUE_SCALE, FORCE_SCALE, a < 3u);
    }
    var hold: array<array<f32, 6>, 6>;
    var n = holds_of(body);
    for (var a = 0u; a < 6u; a++) {
        for (var b = 0u; b < a + 1u; b++) {
            hold[a][b] = take_long(n) / HOLD_SCALE;
            hold[b][a] = hold[a][b];
            n += 2u;
        }
    }
    let said = SAID * body;
    var light: array<array<f32, 6>, 6>;
    var known: array<f32, 6>;
    for (var a = 0u; a < 3u; a++) {
        light[a][a] = frees[said][a];
        known[a] = frees[said + 4u][a];
        known[a + 3u] = frees[said + 5u][a];
        for (var b = 0u; b < 3u; b++) {
            light[a + 3u][b + 3u] = frees[said + 1u + b][a];
        }
    }
    // (1 + light * hold) faster = known + light * push
    var left: array<array<f32, 6>, 6>;
    var faster: array<f32, 6>;
    for (var a = 0u; a < 6u; a++) {
        faster[a] = known[a];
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
    for (var a = 0u; a < 6u; a++) {
        var given = push[a];
        for (var b = 0u; b < 6u; b++) {
            given -= hold[a][b] * faster[b];
        }
        add_long(12u * body + 2u * a, given * select(TORQUE_SCALE, FORCE_SCALE, a < 3u));
    }
    motions[body].velocity += vec4(faster[0], faster[1], faster[2], 0.0);
    motions[body].spin += vec4(faster[3], faster[4], faster[5], 0.0);
    frees[told + 2u] = motions[body].velocity - frees[told];
    frees[told + 3u] = motions[body].spin - frees[told + 1u];
    frees[told] = motions[body].velocity;
    frees[told + 1u] = motions[body].spin;
}
