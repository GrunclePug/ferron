
// Everything here counts in cells and steps. `AirSettings` explains the units outside.

struct Settings {
    // Cells along each axis with the layer that stands for the walls of the box, and how many
    // numbers there are for each direction.
    cells: vec4<u32>,
    // Cells along each axis that hold air, and 1 in every second step.
    inner: vec4<u32>,
    // What speeds up all of the air, and how much of a disturbance goes away in a step.
    push: vec4<f32>,
    // The sides of the box: the velocity there, and what kind it is. Low x, high x, low y ...
    sides: array<vec4<f32>, 6>,
    // Where the memory of the open sides starts, for each axis.
    memory: vec4<u32>,
    // From cells per step to a speed, from density to a pressure, and the number of fans.
    units: vec4<f32>,
    // How fast the memory of open sides changes, and the strength of the small eddies.
    more: vec4<f32>,
    fans: array<Fan, 4>,
}

// Air is pushed here, most in the middle.
struct Fan {
    centre: vec4<f32>,
    push: vec4<f32>,
}

struct Totals {
    extra: f32,
    momentum: Vec,
}

@group(0) @binding(0) var<uniform> air: Settings;
// For each cell the distance to something solid in the low 16 bits and what that is above.
@group(0) @binding(2) var<storage, read_write> solids: array<u32>;
@group(0) @binding(3) var<storage, read_write> motions: array<Motion>;
@group(0) @binding(4) var<storage, read_write> forces: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> memory: array<f32>;
// Velocity and pressure of every cell that holds air, in the units outside.
@group(0) @binding(6) var<storage, read_write> flow: array<f32>;
// What `solids` should become.
@group(0) @binding(7) var<storage, read_write> shape: array<u32>;
// Everything solid that stays where it is, and what moves.
@group(0) @binding(8) var<storage, read_write> still: array<u32>;
@group(0) @binding(9) var<storage, read_write> shapes: array<Shape>;
// Forces from outside, for each volume of air.
@group(0) @binding(10) var<storage, read_write> pushes: array<f32>;

const FORCE_SCALE = 1073741824.0;
const TORQUE_SCALE = 1048576.0;

// Still air, for the three ways along an axis.
const STILL = vec3(1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0);

const WRAP = 0u;
const WALL = 1u;
const SLIP = 2u;
const WIND = 3u;
const DUCT = 4u;
const OPEN = 5u;

fn side_kind(side: u32) -> u32 {
    return u32(air.sides[side].w);
}

// Air comes in or leaves through this side.
fn passes(side: u32) -> bool {
    return side_kind(side) >= WIND;
}

// Where the cells before and after this one are along an axis, and its own place.
fn steps(at: u32, cells: u32, stride: u32) -> vec3<u32> {
    let below = select(at, cells, at == 0u) - 1u;
    let above = select(at + 1u, 0u, at + 1u == cells);
    return vec3(below, at, above) * stride;
}

// Something solid is in one of the cells around.
fn near_solid(solid: u32) -> bool {
    return (solid & 0x80000000u) != 0u;
}

fn goes_around(axis: u32) -> f32 {
    return select(0.0, f32(air.inner[axis]), side_kind(2u * axis) == WRAP);
}

// How far the wall is on the way to a solid cell, as a part of that way.
fn part_of_way(here: f32, there: u32) -> f32 {
    return here / (here - distance_of(there));
}

// What comes back from something solid. `sent` is what went there in the last step, `along`
// what has just arrived from the other side.
fn back(
    at: Vec, way: Vec, weight: f32, here: f32, there: u32, tight: bool, sent: f32, along: f32,
    count: bool,
) -> f32 {
    let q = select(part_of_way(here, there), 0.5, tight);
    // What free bodies get is known already.
    let free = count && is_free(body_of(there));
    if q >= 0.5 && !tight {
        // `turned` has done everything, but a free body has changed its speed since.
        if free {
            return sent - 3.0 * weight / q * dot(way, changed_at(body_of(there), at + q * way));
        }
        return sent;
    }
    let wall = motion_at(body_of(there), at + q * way);
    let out = 2.0 * q * sent + (1.0 - 2.0 * q) * along - 6.0 * weight * dot(way, wall);
    if count && !free {
        add_force(body_of(there), at + q * way, way * (sent + out));
    }
    return out;
}

// If the wall is in the farther half, what comes back also depends on what a cell sends the
// other way, so it is worked out before that is gone.
fn turned(
    at: Vec, way: Vec, weight: f32, here: f32, there: u32, to: f32, away: f32,
) -> f32 {
    let q = part_of_way(here, there);
    if q < 0.5 {
        return to;
    }
    let wall = motion_at(body_of(there), at + q * way);
    let out = (to + (2.0 * q - 1.0) * away - 6.0 * weight * dot(way, wall)) / (2.0 * q);
    add_force(body_of(there), at + q * way, way * (to + out));
    return out;
}

// The velocity that is wanted at an open side.
fn wanted(at: UVec, side: u32) -> Vec {
    var out: Vec;
    var share = 1.0;
    for (var axis = 0u; axis < DIM; axis++) {
        out[axis] = air.sides[side][axis];
        // A duct has walls around it, where the air is slowest.
        if side_kind(side) == DUCT && axis != side / 2u && side_kind(2u * axis) == WALL {
            let across = (f32(at[axis]) + 0.5) / f32(air.inner[axis]);
            share *= 4.0 * across * (1.0 - across);
        }
    }
    return out * share;
}

// Where the memory of a cell at an open side is: `DIM` numbers, the first of which is a mean and
// the others the velocity along the side. There are two copies, one to read and one to write.
fn memory_place(at: UVec, side: u32, copy: u32) -> u32 {
    var place = 0u;
    var stride = 1u;
    for (var axis = 0u; axis < DIM; axis++) {
        if axis != side / 2u {
            place += at[axis] * stride;
            stride *= air.inner[axis];
        }
    }
    return ((air.memory[side / 2u] + (side % 2u) * stride + place) * 2u + copy) * DIM;
}

// How fast sound that goes out moves the air for each part that it is denser.
const SOUND = 0.57735027;

// The outward speed at an open side where the density is the usual one. Sound that goes out makes
// both change together, so what is above it is sound.
fn calm_speed(at: UVec, side: u32, goal: f32) -> f32 {
    let mean = memory[memory_place(at, side, air.inner.w)];
    return select(goal - SOUND * mean, mean, side_kind(side) == OPEN);
}

fn remember(at: UVec, side: u32, extra: f32, u: Vec) {
    let own = memory_place(at, side, air.inner.w);
    let next = memory_place(at, side, 1u - air.inner.w);
    let speed = u[side / 2u] * (2.0 * f32(side % 2u) - 1.0);
    var mean = memory[own];
    if side_kind(side) == OPEN {
        // An eddy that is carried out changes the speed without any sound. Air can't be squeezed,
        // so what spreads along the side is missing outwards, and that gets here with the air.
        var change = air.more.x * (speed - mean);
        var part = 1u;
        for (var axis = 0u; axis < DIM; axis++) {
            if axis == side / 2u {
                continue;
            }
            var ends = array(own, own);
            var apart = 0.0;
            for (var end = 0u; end < 2u; end++) {
                var place = IVec(at);
                place[axis] += 2 * i32(end) - 1;
                if inside(place) {
                    let cells = i32(air.inner[axis]);
                    place[axis] = (place[axis] + cells) % cells;
                    ends[end] = memory_place(UVec(place), side, air.inner.w);
                    apart += 1.0;
                }
            }
            let spread = memory[ends[1] + part] - memory[ends[0] + part];
            change += max(speed, 0.0) * spread / max(apart, 1.0);
            // The air also takes the memory along the side with it.
            change += abs(u[axis]) * (memory[ends[select(0u, 1u, u[axis] < 0.0)]] - mean);
            memory[next + part] = u[axis];
            part += 1u;
        }
        memory[next] = mean + change;
    } else {
        memory[next] = mean + air.more.x * (extra - mean);
    }
}

// Density and outward speed at an open side. What goes out says `known = extra + v + extra * v`.
fn through(at: UVec, side: u32, known: f32, goal: f32) -> vec2<f32> {
    let base = calm_speed(at, side, goal);
    let b = 1.0 + base + SOUND;
    let extra = 2.0 * (known - base) / (b + sqrt(max(b * b + 4.0 * SOUND * (known - base), 0.0)));
    return vec2(extra, base + SOUND * extra);
}

// Where open sides meet, little is known. This takes the density and velocity for which steady
// air has as much of what goes out.
fn corner(at: UVec, start: ptr<function, Populations>, keep: bool) -> Populations {
    var f = *start;
    var sides: array<u32, DIM>;
    var bases: Vec;
    var open: array<bool, DIM>;
    var still = 1.0;
    for (var axis = 0u; axis < DIM; axis++) {
        let side = 2u * axis + u32(at[axis] > 0u);
        sides[axis] = side;
        let end = at[axis] == 0u || at[axis] + 1u == air.inner[axis];
        open[axis] = end && passes(side);
        if open[axis] {
            let goal = wanted(at, side)[axis] * (2.0 * f32(side % 2u) - 1.0);
            bases[axis] = calm_speed(at, side, goal);
            still *= 5.0 / 6.0;
        }
    }
    var known = still;
    var along: Vec;
    for (var i = 0u; i < Q; i++) {
        let way = way_of(i);
        var out = true;
        for (var axis = 0u; axis < DIM; axis++) {
            if open[axis] && way[axis] * (2 * i32(sides[axis] % 2u) - 1) < 0 {
                out = false;
            }
        }
        if out {
            known += f[i];
            along += Vec(way) * f[i];
        }
    }
    var extra = 0.0;
    var speeds: Vec;
    for (var round = 0u; round < 3u; round++) {
        var share = 1.0 + extra;
        var slope = 1.0 / share;
        for (var axis = 0u; axis < DIM; axis++) {
            if open[axis] {
                let v = bases[axis] + SOUND * extra;
                let part = 5.0 / 6.0 + 0.5 * v - 0.5 * v * v;
                share *= part;
                slope += SOUND * (0.5 - v) / part;
            }
        }
        extra -= (share - known) / (share * slope);
    }
    for (var axis = 0u; axis < DIM; axis++) {
        if open[axis] {
            speeds[axis] = (bases[axis] + SOUND * extra) * (2.0 * f32(sides[axis] % 2u) - 1.0);
        } else {
            speeds[axis] = along[axis] / known;
        }
    }
    for (var axis = 0u; axis < DIM; axis++) {
        if keep && open[axis] {
            remember(at, sides[axis], extra, speeds);
        }
    }
    return steady(extra, speeds);
}

// The last cells before an open side are thicker. What is guessed there would grow without that
// where the air is thin.
fn rate_at(at: UVec) -> f32 {
    for (var axis = 0u; axis < DIM; axis++) {
        let low = at[axis] == 0u && side_kind(2u * axis) == OPEN;
        let high = at[axis] + 1u == air.inner[axis] && side_kind(2u * axis + 1u) == OPEN;
        if low || high {
            return 1.0 / (1.0 / air.push.w + 0.3);
        }
    }
    return air.push.w;
}

// The rate with the eddies that are too small for the grid, which act like more viscosity.
fn slowed(rate: f32, rho: f32, stress: f32) -> f32 {
    let time = 1.0 / rate;
    return 2.0 / (time + sqrt(time * time + air.more.y * stress / rho));
}

fn push_at(at: UVec, extra: f32) -> Vec {
    var push = push_outside(at) / (1.0 + extra);
    for (var axis = 0u; axis < DIM; axis++) {
        push[axis] += air.push[axis];
    }
    for (var i = 0u; i < u32(air.units.z); i++) {
        let fan = air.fans[i];
        var square = 0.0;
        for (var axis = 0u; axis < DIM; axis++) {
            let away = f32(at[axis]) - fan.centre[axis];
            square += away * away;
        }
        let share = exp(-square / (fan.centre.w * fan.centre.w));
        for (var axis = 0u; axis < DIM; axis++) {
            push[axis] += share * fan.push[axis];
        }
    }
    return push;
}

// The direction with this number, and its share of still air.
fn way_of(i: u32) -> IVec {
    var way: IVec;
    var rest = i;
    for (var axis = 0u; axis < DIM; axis++) {
        way[axis] = i32(rest % 3u) - 1;
        rest /= 3u;
    }
    return way;
}

fn weight_of(way: IVec) -> f32 {
    var weight = 1.0;
    for (var axis = 0u; axis < DIM; axis++) {
        weight *= STILL[way[axis] + 1];
    }
    return weight;
}

fn place_of(at: IVec) -> u32 {
    var place = 0u;
    var stride = 1u;
    for (var axis = 0u; axis < DIM; axis++) {
        let cells = i32(air.cells[axis]);
        place += u32((at[axis] + cells) % cells) * stride;
        stride *= u32(cells);
    }
    return place;
}

fn flow_place(at: UVec) -> u32 {
    var place = 0u;
    var stride = DIM + 1u;
    for (var axis = 0u; axis < DIM; axis++) {
        place += at[axis] * stride;
        stride *= air.inner[axis];
    }
    return place;
}

// Air is in the cell, whatever is solid.
fn inside(at: IVec) -> bool {
    for (var axis = 0u; axis < DIM; axis++) {
        let out = at[axis] < 0 || at[axis] >= i32(air.inner[axis]);
        if out && side_kind(2u * axis) != WRAP {
            return false;
        }
    }
    return true;
}

fn at_side(at: UVec) -> bool {
    for (var axis = 0u; axis < DIM; axis++) {
        let end = at[axis] == 0u || at[axis] + 1u == air.inner[axis];
        if end && side_kind(2u * axis) != WRAP {
            return true;
        }
    }
    return false;
}

// Everything that has arrived at a cell, also from walls.
fn arrived(n: u32, at: UVec, next: ptr<function, array<u32, Q>>, solid: u32, keep: bool) -> Populations {
    var f = load(n, next);
    if near_solid(solid) {
        from_solids(n, at, next, &f, solid, keep);
    }
    if at_side(at) {
        from_sides(n, at, next, &f, keep);
    }
    return f;
}

// One step for all of the air.
@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_place(id);
    let n = place_of(IVec(at));
    if any(at >= own_place(air.inner.xyz)) || is_solid(solids[n]) {
        return;
    }
    let solid = solids[n];
    var next = ahead(at);
    var f = arrived(n, at, &next, solid, true);
    let total = totals(&f);
    let push = push_at(at, total.extra);
    let u = total.momentum / (1.0 + total.extra) + 0.5 * push;
    f = collide(&f, total.extra, u, push, rate_at(at));
    if near_solid(solid) {
        to_solids(at, &next, &f, solid);
    }
    save(n, &next, &f);
}

// Write velocity and pressure of all cells to `flow`.
@compute @workgroup_size(64)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_place(id);
    if any(at >= own_place(air.inner.xyz)) {
        return;
    }
    let n = place_of(IVec(at));
    let solid = solids[n];
    var velocity: Vec;
    var extra = 0.0;
    if is_solid(solid) {
        velocity = motion_at(body_of(solid), Vec(at));
    } else {
        var next = ahead(at);
        var f = arrived(n, at, &next, solid, false);
        let total = totals(&f);
        extra = total.extra;
        velocity = total.momentum / (1.0 + extra) + 0.5 * push_at(at, extra);
    }
    let place = flow_place(at);
    for (var axis = 0u; axis < DIM; axis++) {
        flow[place + axis] = velocity[axis] * air.units.x;
    }
    flow[place + DIM] = extra * air.units.y;
}

fn flow_at(at: UVec) -> Vec {
    let place = flow_place(at);
    var velocity: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        velocity[axis] = flow[place + axis] / air.units.x;
    }
    return velocity;
}

// Start with the velocity and pressure in `flow`.
@compute @workgroup_size(64)
fn start(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_place(id);
    if any(at >= own_place(air.inner.xyz)) {
        return;
    }
    let n = place_of(IVec(at));
    if is_solid(solids[n]) {
        return;
    }
    let u = flow_at(at);
    let extra = flow[flow_place(at) + DIM] / air.units.y;
    var shear: array<Vec, DIM>;
    for (var axis = 0u; axis < DIM; axis++) {
        var ends = array(at, at);
        var apart = 0.0;
        for (var side = 0u; side < 2u; side++) {
            var place = IVec(at);
            place[axis] += 2 * i32(side) - 1;
            if inside(place) && !is_solid(solids[place_of(place)]) {
                let cells = i32(air.inner[axis]);
                ends[side][axis] = u32((place[axis] + cells) % cells);
                apart += 1.0;
            }
        }
        shear[axis] = (flow_at(ends[1]) - flow_at(ends[0])) / max(apart, 1.0);
    }
    // Open sides begin with the speed and density that are there now.
    for (var axis = 0u; axis < DIM; axis++) {
        for (var end = 0u; end < 2u; end++) {
            let side = 2u * axis + end;
            if at[axis] == end * (air.inner[axis] - 1u) && passes(side) {
                let place = memory_place(at, side, 0u);
                memory[place] =
                    select(extra, u[axis] * (2.0 * f32(end) - 1.0), side_kind(side) == OPEN);
                var part = 1u;
                for (var other = 0u; other < DIM; other++) {
                    if other != axis {
                        memory[place + part] = u[other];
                        part += 1u;
                    }
                }
            }
        }
    }
    // Half of the push comes on top of what the populations hold.
    var f = sheared(extra, u - 0.5 * push_at(at, extra), shear);
    var next = ahead(at);
    arrive(n, &next, &f);
    // What comes back from walls in the first step looks as if it had been sent there before.
    for (var i = 0u; i < Q; i++) {
        let way = way_of(i);
        let place = IVec(at) + way;
        if inside(place) && !is_solid(solids[place_of(place)]) {
            continue;
        }
        var value = f[Q - 1u - i];
        for (var axis = 0u; axis < DIM; axis++) {
            let side = 2u * axis + u32(way[axis] > 0);
            let beyond = place[axis] < 0 || place[axis] >= i32(air.inner[axis]);
            if beyond && side_kind(side) == WALL {
                value = f[Q - 1u - i] + 6.0 * weight_of(way) * dot(Vec(way), side_speed(side));
            }
        }
        // The same slot as in `sent` of the program that writes this shader.
        if 2u * i > Q {
            give(Q - 1u - i, place_of(place), value);
        } else {
            give(Q - 1u - i, n, value);
        }
    }
}

// Put what moves where it is now, on top of what stays.
@compute @workgroup_size(64)
fn place_shapes(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_place(id);
    if any(at >= own_place(air.inner.xyz)) {
        return;
    }
    let n = place_of(IVec(at));
    var distance = distance_of(still[n]);
    var body = body_of(still[n]);
    for (var i = 0u; i < arrayLength(&shapes); i++) {
        let away = away_from(shapes[i], Vec(at));
        if away < distance {
            distance = away;
            body = u32(shapes[i].half.w);
        }
    }
    shape[n] = solid_word(distance, body);
}

// Slot and cell of what is on its way in direction `i` from the cell at a place.
fn flying(i: u32, start: IVec) -> vec2<u32> {
    let slot = select(Q - 1u - i, i, air.inner.w == 1u);
    return vec2(slot, place_of(select(start, start + way_of(i), 2u * i > Q)));
}

// `turned` has already worked out what comes back from `there`. `behind` is on the other side.
fn is_turned(here: u32, there: u32, behind: u32) -> bool {
    return is_solid(there) && !is_solid(behind)
        && part_of_way(distance_of(here), there) >= 0.5;
}

// What comes back from a wall half-way to the next cell. `sent` can also be on its way back
// already, and then this is what was sent.
fn half_back(body: u32, at: Vec, way: Vec, weight: f32, sent: f32, again: bool) -> f32 {
    let wall = told_at(body, at + 0.5 * way);
    let more = 6.0 * weight * dot(way, wall);
    if again {
        add_force(body, at + 0.5 * way, -way * (2.0 * sent + more));
        return sent + more;
    }
    add_force(body, at + 0.5 * way, way * (2.0 * sent - more));
    return sent - more;
}

// Something solid is about to move from `solids` to `shape`. Whatever air it covers gives it its
// momentum. What was on its way to a wall that is gone, or that is now on the other side of the
// middle between two cells, has to look as if it had been like that all the time.
@compute @workgroup_size(64)
fn hand_over(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_place(id);
    if any(at >= own_place(air.inner.xyz)) {
        return;
    }
    let n = place_of(IVec(at));
    let before = solids[n];
    let now = shape[n];
    if is_solid(before) && is_solid(now) {
        return;
    }
    if (before & 0xffffu) == 0x7fffu && (now & 0xffffu) == 0x7fffu && !near_solid(before) {
        return;
    }
    let here = Vec(at);
    if is_solid(before) {
        // New air is about as dense as what is on its way here from around it.
        let wall = motion_at(body_of(before), here);
        var calm = steady(0.0, wall);
        var sum = 0.0;
        var weights = 0.0;
        for (var i = 0u; i < Q; i++) {
            let way = way_of(i);
            let sender = IVec(at) - way;
            let m = place_of(sender);
            if 2u * i == Q - 1u || !inside(sender) || is_solid(solids[m]) {
                continue;
            }
            let behind = solids[place_of(sender - way)];
            let slot = flying(i, sender);
            let same = select(i, Q - 1u - i, is_turned(solids[m], before, behind));
            sum += take(slot.x, slot.y) - calm[same];
            weights += weight_of(way);
        }
        let extra = select(0.0, sum / weights, weights > 0.0);
        shape[n] = (now & 0xffffu) | (pack2x16snorm(vec2(0.0, extra)) & 0xffff0000u);
        return;
    }
    if is_solid(now) {
        var sum: Vec;
        for (var i = 0u; i < Q; i++) {
            let way = way_of(i);
            let there = solids[place_of(IVec(at) + way)];
            let behind = solids[place_of(IVec(at) - way)];
            let slot = flying(i, IVec(at));
            let sent = take(slot.x, slot.y);
            sum += Vec(way) * select(sent, -sent, is_turned(before, there, behind));
        }
        add_force(body_of(now), here, sum);
        return;
    }
    for (var i = 0u; i < Q; i++) {
        let way = way_of(i);
        let next = IVec(at) + way;
        let there = place_of(next);
        if 2u * i == Q - 1u || !(is_solid(solids[there]) || is_solid(shape[there])) {
            continue;
        }
        let behind = place_of(IVec(at) - way);
        let was = is_turned(before, solids[there], solids[behind]);
        let will = is_turned(now, shape[there], shape[behind]);
        let slot = flying(i, IVec(at));
        let sent = take(slot.x, slot.y);
        if !is_solid(shape[there]) {
            // The last thing that comes back from the wall that is gone.
            var last = sent;
            if !was {
                last = half_back(body_of(solids[there]), here, Vec(way), weight_of(way), sent, false);
            }
            let other = flying(Q - 1u - i, next);
            give(other.x, other.y, last);
        } else if was != will {
            let body = body_of(shape[there]);
            give(slot.x, slot.y, half_back(body, here, Vec(way), weight_of(way), sent, was));
        }
    }
}

// Where something solid was, the air starts with its velocity.
@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_place(id);
    if any(at >= own_place(air.inner.xyz)) {
        return;
    }
    let n = place_of(IVec(at));
    if !is_solid(solids[n]) || is_solid(shape[n]) {
        return;
    }
    let body = body_of(solids[n]);
    let u = motion_at(body, Vec(at));
    var f = steady(unpack2x16snorm(shape[n]).y, u);
    var next = ahead(at);
    arrive(n, &next, &f);
    var sum = totals(&f).momentum;
    // It also looks as if the air had been there before and gone to the walls around it.
    for (var i = 0u; i < Q; i++) {
        let way = way_of(i);
        let there = IVec(at) + way;
        let slot = flying(i, IVec(at));
        var sent = f[i];
        if !inside(there) {
            for (var axis = 0u; axis < DIM; axis++) {
                let side = 2u * axis + u32(way[axis] > 0);
                let beyond = there[axis] < 0 || there[axis] >= i32(air.inner[axis]);
                if beyond && side_kind(side) == WALL {
                    sent = f[Q - 1u - i] + 6.0 * weight_of(way) * dot(Vec(way), side_speed(side));
                }
            }
        } else if is_solid(shape[place_of(there)]) {
            // Nothing comes from there but what the wall sends back.
            sum += Vec(way) * (sent + f[Q - 1u - i]);
            let wall = shape[place_of(there)];
            if is_turned(shape[n], wall, shape[place_of(IVec(at) - way)]) {
                sent = half_back(body_of(wall), Vec(at), Vec(way), weight_of(way), sent, false);
            }
        } else {
            continue;
        }
        give(slot.x, slot.y, sent);
    }
    add_force(body, Vec(at), -sum);
}

// `shape` is what is solid now. Find out which cells have something solid next to them.
@compute @workgroup_size(64)
fn keep_shape(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_place(id);
    if any(at >= own_place(air.inner.xyz)) {
        return;
    }
    let n = place_of(IVec(at));
    var solid = shape[n] & 0x7fffffffu;
    if !is_solid(solid) {
        solid &= 0xffffu;
        for (var i = 0u; i < Q && solid != 0x7fffu; i++) {
            let way = way_of(i);
            if inside(IVec(at) + way) && is_solid(shape[place_of(IVec(at) + way)]) {
                solid |= 0x80000000u;
            }
        }
    }
    if near_solid(solid) {
        note(n);
    }
    solids[n] = solid;
}
