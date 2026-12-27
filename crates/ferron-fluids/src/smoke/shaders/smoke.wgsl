
// Lengths count in cells. Speeds are the ones outside, and `time.x` turns them into cells.

struct Settings {
    // Cells along each axis, and how many sources there are.
    cells: vec4<u32>,
    // The same with room for the faces at the high ends.
    stored: vec4<u32>,
    // The sides of the box, low x, high x, low y ...: what kind it is, whether its heat is held
    // and what it is, and how much its wall holds the air back.
    sides: array<vec4<f32>, 6>,
    // Cells for a speed of 1, the time in a step, how much of the time is for each round of
    // moving what is in the air, and the size of a cell.
    time: vec4<f32>,
    // What speeds up all of the air, and its viscosity in cells squared.
    push: vec4<f32>,
    // Which way hot air is pushed and how much, and how much heavier smoke makes it.
    lift: vec4<f32>,
    // How far smoke, heat, fuel and burnt air spread by themselves, in cells squared.
    spread: vec4<f32>,
    // Heat at which fuel burns, how much of it burns in a unit of time, the air it needs, and 1
    // divided by the density.
    fire: vec4<f32>,
    // Heat and smoke from burning, how fast heat and smoke are lost.
    burnt: vec4<f32>,
    // The part of the speed that drag leaves after a step, how much faster heat is lost for each
    // unit of smoke, the heat from which smoke burns, and how much of it does in a unit of time.
    rest: vec4<f32>,
    sources: array<Source, 8>,
}

struct Source {
    // The centre and the radius.
    place: vec4<f32>,
    // Smoke, heat, fuel and burnt air for each unit of time.
    gives: vec4<f32>,
    push: vec4<f32>,
}

// How open a face is, and how fast what closes it moves.
struct Gap {
    // The open part in 16 bits, the number of the body that closes the rest, and at the top whether
    // that is a wall of the box instead.
    open: u32,
    speed: f32,
}

@group(0) @binding(0) var<uniform> smoke: Settings;
// The speed through the low face of every cell along each axis.
@group(0) @binding(1) var<storage, read_write> speeds: array<f32>;
@group(0) @binding(2) var<storage, read_write> carry: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(0) @binding(4) var<storage, read_write> limits: array<f32>;
// Where the air in the middle of each cell was, or will be, from there.
@group(0) @binding(5) var<storage, read_write> trail: array<f32>;
@group(0) @binding(6) var<storage, read_write> gaps: array<Gap>;
// Smoke, heat, fuel and burnt air in every cell.
@group(0) @binding(7) var<storage, read_write> stuff: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> moved: array<vec4<f32>>;
// How much more air there should be after a step, as a part of what is there.
@group(0) @binding(9) var<storage, read_write> growth: array<f32>;
@group(0) @binding(10) var<storage, read_write> faces: array<f32>;
@group(0) @binding(11) var<storage, read_write> task: array<f32>;
@group(0) @binding(12) var<storage, read_write> pressure: array<f32>;
@group(0) @binding(13) var<storage, read_write> held: array<f32>;
@group(0) @binding(14) var<storage, read_write> motions: array<Motion>;
@group(0) @binding(15) var<storage, read_write> forces: array<atomic<u32>>;
// Everything solid that stays where it is, for every face, and what moves.
@group(0) @binding(16) var<storage, read_write> still: array<u32>;
@group(0) @binding(17) var<storage, read_write> shapes: array<Shape>;
// Forces from outside, for each volume of air.
@group(0) @binding(18) var<storage, read_write> pushes: array<f32>;

// How much air is in each cell while smoke has moved along some of the axes, now and next.
@group(0) @binding(19) var<storage, read_write> dense: array<f32>;
@group(0) @binding(20) var<storage, read_write> denser: array<f32>;

const FORCE_SCALE = 16777216.0;
const TORQUE_SCALE = 1048576.0;

const WRAP = 0u;
const WALL = 1u;
const OPEN = 2u;

fn side_kind(side: u32) -> u32 {
    return u32(smoke.sides[side].x);
}

fn wraps(axis: u32) -> bool {
    return side_kind(2u * axis) == WRAP;
}

fn goes_around(axis: u32) -> f32 {
    return select(0.0, f32(smoke.cells[axis]), wraps(axis));
}

fn open_part(gap: Gap) -> f32 {
    return unpack2x16unorm(gap.open).x;
}

fn is_shut(gap: Gap) -> bool {
    return (gap.open & 0xffffu) == 0u;
}

fn place_of(at: UVec) -> u32 {
    var place = 0u;
    var stride = 1u;
    for (var axis = 0u; axis < DIM; axis++) {
        place += at[axis] * stride;
        stride *= smoke.stored[axis];
    }
    return place;
}

fn cell_of(at: UVec) -> u32 {
    var place = 0u;
    var stride = 1u;
    for (var axis = 0u; axis < DIM; axis++) {
        place += at[axis] * stride;
        stride *= smoke.cells[axis];
    }
    return place;
}

fn outside(at: UVec) -> bool {
    return any(at >= own_part(smoke.cells.xyz));
}

// The cell a few cells on, or the closest one if that is not in the box.
fn along(at: UVec, axis: u32, by: i32) -> UVec {
    let cells = i32(smoke.cells[axis]);
    var to = at;
    let place = i32(at[axis]) + by;
    to[axis] = u32(select(clamp(place, 0, cells - 1), (place + cells) % cells, wraps(axis)));
    return to;
}

// The face a few cells on.
fn face_along(at: UVec, axis: u32, by: i32) -> UVec {
    let faces = i32(smoke.stored[axis]);
    var to = at;
    let place = i32(at[axis]) + by;
    to[axis] = u32(select(clamp(place, 0, faces - 1), (place + faces) % faces, wraps(axis)));
    return to;
}

// Is there a face along `axis` at this place?
fn no_face(at: UVec, axis: u32) -> bool {
    for (var other = 0u; other < DIM; other++) {
        let most = select(smoke.cells[other], smoke.stored[other], other == axis);
        if at[other] >= most {
            return true;
        }
    }
    return false;
}

// A place between faces along `axis`: the closest one below, and how far it is above that.
struct Between {
    low: IVec,
    part: Vec,
}

fn between(place: Vec, axis: u32) -> Between {
    var shifted = place - Vec(0.5);
    shifted[axis] += 0.5;
    let low = floor(shifted);
    return Between(IVec(low), shifted - low);
}

fn face_near(low: IVec, corner: u32, axis: u32) -> u32 {
    var at: UVec;
    for (var other = 0u; other < DIM; other++) {
        let cells = i32(smoke.cells[other]);
        let place = low[other] + i32((corner >> other) & 1u);
        let most = select(cells - 1, cells, other == axis);
        at[other] = u32(select(clamp(place, 0, most), ((place % cells) + cells) % cells, wraps(other)));
    }
    return place_of(at) * DIM + axis;
}

fn share(part: Vec, corner: u32) -> f32 {
    var all = 1.0;
    for (var other = 0u; other < DIM; other++) {
        all *= select(1.0 - part[other], part[other], ((corner >> other) & 1u) == 1u);
    }
    return all;
}

fn speeds_at(place: Vec, axis: u32) -> f32 {
    let here = between(place, axis);
    var sum = 0.0;
    for (var corner = 0u; corner < (1u << DIM); corner++) {
        sum += share(here.part, corner) * speeds[face_near(here.low, corner, axis)];
    }
    return sum;
}

fn carry_at(place: Vec) -> Vec {
    var out: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        let here = between(place, axis);
        var sum = 0.0;
        for (var corner = 0u; corner < (1u << DIM); corner++) {
            sum += share(here.part, corner) * carry[face_near(here.low, corner, axis)];
        }
        out[axis] = sum;
    }
    return out;
}

// Follow the air for one step, forwards or backwards (Ralston, third order).
fn follow(at: UVec, time: f32) {
    let here = Vec(at) + 0.5;
    let a = carry_at(here) * time;
    let b = carry_at(here + 0.5 * a) * time;
    let c = carry_at(here + 0.75 * b) * time;
    var there = here + (2.0 * a + 3.0 * b + 4.0 * c) / 9.0;
    for (var axis = 0u; axis < DIM; axis++) {
        if !wraps(axis) {
            there[axis] = clamp(there[axis], 0.0, f32(smoke.cells[axis]));
        }
        trail[cell_of(at) * DIM + axis] = there[axis] - here[axis];
    }
}

@compute @workgroup_size(GX, GY, GZ)
fn follow_back(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if !outside(at) {
        follow(at, -smoke.time.x);
    }
}

@compute @workgroup_size(GX, GY, GZ)
fn follow_on(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if !outside(at) {
        follow(at, smoke.time.x);
    }
}

fn trail_at(at: UVec) -> Vec {
    let place = cell_of(at) * DIM;
    var out: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        out[axis] = trail[place + axis];
    }
    return out;
}

// The cells on both sides of a face. At a side of the box they are the same.
fn cells_beside(at: UVec, axis: u32) -> array<UVec, 2> {
    var low = at;
    var high = at;
    let cells = smoke.cells[axis];
    if wraps(axis) {
        low[axis] = (at[axis] + cells - 1u) % cells;
    } else {
        low[axis] = max(at[axis], 1u) - 1u;
        high[axis] = min(at[axis], cells - 1u);
    }
    return array(low, high);
}

// Where the air at a face came from.
fn origin_of(at: UVec, axis: u32) -> Vec {
    let beside = cells_beside(at, axis);
    var here = Vec(at) + 0.5;
    here[axis] -= 0.5;
    return here + 0.5 * (trail_at(beside[0]) + trail_at(beside[1]));
}

// Take the speed from where the air was.
@compute @workgroup_size(GX, GY, GZ)
fn pull(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if !no_face(at, axis) {
            result[place_of(at) * DIM + axis] = speeds_at(origin_of(at, axis), axis);
        }
    }
}

// The same, but no more or less than the speeds around there in `limits`.
@compute @workgroup_size(GX, GY, GZ)
fn pull_limited(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if no_face(at, axis) {
            continue;
        }
        let origin = origin_of(at, axis);
        let here = between(origin, axis);
        var least = 1e30;
        var most = -1e30;
        for (var corner = 0u; corner < (1u << DIM); corner++) {
            let near = limits[face_near(here.low, corner, axis)];
            least = min(least, near);
            most = max(most, near);
        }
        result[place_of(at) * DIM + axis] = clamp(speeds_at(origin, axis), least, most);
    }
}

// `carry` went there and back. Take away half of what that changed.
@compute @workgroup_size(GX, GY, GZ)
fn mend(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if !no_face(at, axis) {
            let place = place_of(at) * DIM + axis;
            carry[place] = 1.5 * speeds[place] - 0.5 * carry[place];
        }
    }
}

// The heat of the air around a face.
fn heat_at(beside: array<UVec, 2>) -> f32 {
    return 0.5 * (stuff[cell_of(beside[0])].y + stuff[cell_of(beside[1])].y);
}

// Pushes and viscosity.
@compute @workgroup_size(GX, GY, GZ)
fn drive(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if no_face(at, axis) {
            continue;
        }
        let place = place_of(at) * DIM + axis;
        let gap = gaps[place];
        if is_shut(gap) {
            result[place] = gap.speed;
            continue;
        }
        let beside = cells_beside(at, axis);
        let own = speeds[place];
        let inside = stuff[cell_of(beside[0])] + stuff[cell_of(beside[1])];
        var push = push_outside(beside, axis) + smoke.push[axis]
            + smoke.lift[axis] * 0.5 * (inside.y - smoke.lift.w * inside.x);
        var here = Vec(at) + 0.5;
        here[axis] -= 0.5;
        for (var i = 0u; i < smoke.cells.w; i++) {
            let source = smoke.sources[i];
            push += source.push[axis] * near_source(source, here);
        }
        var slower = 0.0;
        if smoke.push.w > 0.0 {
            for (var other = 0u; other < DIM; other++) {
                for (var end = 0u; end < 2u; end++) {
                    let by = 2 * i32(end) - 1;
                    let beyond = select(
                        at[other] == end * (smoke.stored[other] - 1u),
                        at[other] == end * (smoke.cells[other] - 1u),
                        other != axis,
                    );
                    if beyond && !wraps(other) {
                        // Air sticks to a wall, which is half a cell away.
                        if other != axis && side_kind(2u * other + end) == WALL {
                            slower += 2.0 * smoke.sides[2u * other + end].w * own;
                        }
                        continue;
                    }
                    slower += own - speeds[place_of(face_along(at, other, by)) * DIM + axis];
                }
            }
        }
        let next = smoke.rest.x * (own + smoke.time.y * push - smoke.push.w * slower);
        result[place] = coming_in(at, axis, next);
    }
}

// The speed at an open side. The air outside stands still, so when it comes in, its pressure has
// dropped by half the square of its speed (Bernoulli). Without this, wind through the box would be
// free. The pressure solve takes what is left at the side as 0.
fn coming_in(at: UVec, axis: u32, speed: f32) -> f32 {
    let low = at[axis] == 0u && side_kind(2u * axis) == OPEN;
    let high = at[axis] == smoke.cells[axis] && side_kind(2u * axis + 1u) == OPEN;
    if (low && speed > 0.0) || (high && speed < 0.0) {
        // Half the square, over half a cell.
        return speed * max(1.0 - abs(speed) * smoke.time.x, 0.0);
    }
    return speed;
}

// How much a place gets from a source: all in the inner half, and less and less around it.
fn near_source(source: Source, place: Vec) -> f32 {
    var square = 0.0;
    for (var axis = 0u; axis < DIM; axis++) {
        let away = place[axis] - source.place[axis];
        square += away * away;
    }
    return 1.0 - smoothstep(0.5, 1.0, sqrt(square) / source.place.w);
}

// How open the faces are for the pressure. In hot, thin air the same pressure does more.
@compute @workgroup_size(GX, GY, GZ)
fn weigh(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if !no_face(at, axis) {
            let place = place_of(at) * DIM + axis;
            faces[place] = open_part(gaps[place]) * ease(at, axis);
        }
    }
}

// How much a difference in pressure changes the speed at a face.
fn ease(at: UVec, axis: u32) -> f32 {
    var out = 1.0;
    if THIN {
        out += max(heat_at(cells_beside(at, axis)), -0.9);
    }
    // The pressure is 0 at an open side, half a cell away.
    if !wraps(axis) && (at[axis] == 0u || at[axis] == smoke.cells[axis]) {
        out *= 2.0;
    }
    return out;
}

fn flow_through(at: UVec, axis: u32) -> f32 {
    let place = place_of(at) * DIM + axis;
    let gap = gaps[place];
    let open = open_part(gap);
    return open * speeds[place] + (1.0 - open) * gap.speed;
}

// How much more air should leave each cell than does.
@compute @workgroup_size(GX, GY, GZ)
fn set_task(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    var sum = 0.0;
    if THIN {
        let warmer = warming(at) / (1.0 + max(stuff[cell_of(at)].y, -0.9));
        sum = (growth[cell_of(at)] + warmer) / smoke.time.x;
    }
    for (var axis = 0u; axis < DIM; axis++) {
        sum += flow_through(at, axis) - flow_through(face_along(at, axis, 1), axis);
    }
    task[place_of(at)] = sum;
}

// Let the pressure change the speeds.
@compute @workgroup_size(GX, GY, GZ)
fn press(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if no_face(at, axis) {
            continue;
        }
        let place = place_of(at) * DIM + axis;
        if is_shut(gaps[place]) {
            speeds[place] = gaps[place].speed;
            continue;
        }
        speeds[place] -=
            ease(at, axis) * (pressure[place_of(at)] - pressure[place_of(below(at, axis))]);
    }
}

// Half of what the pressure of the last step does.
@compute @workgroup_size(GX, GY, GZ)
fn press_half(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        let place = place_of(at) * DIM + axis;
        if no_face(at, axis) || is_shut(gaps[place]) {
            continue;
        }
        speeds[place] -=
            0.5 * ease(at, axis) * (pressure[place_of(at)] - pressure[place_of(below(at, axis))]);
    }
}

// Keep that half apart. The other one is a good start for what is still needed.
@compute @workgroup_size(GX, GY, GZ)
fn hold_half(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if !outside(at) {
        let half = 0.5 * pressure[place_of(at)];
        pressure[place_of(at)] = half;
        held[place_of(at)] = half;
    }
}

@compute @workgroup_size(GX, GY, GZ)
fn add_held(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if !outside(at) {
        pressure[place_of(at)] += held[place_of(at)];
    }
}

// The low cell beside a face, for the pressure. What is past the high end is always 0, and past the
// low end is the same.
fn below(at: UVec, axis: u32) -> UVec {
    var low = at;
    low[axis] = select(at[axis], smoke.stored[axis], at[axis] == 0u) - 1u;
    return low;
}

// The pressure pushes whatever closes a part of a face.
@compute @workgroup_size(GX, GY, GZ)
fn press_solids(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        let gap = gaps[place_of(at) * DIM + axis];
        if no_face(at, axis) || gap.open >= 0x80000000u || (gap.open & 0xffffu) == 0xffffu {
            continue;
        }
        var here = Vec(at) + 0.5;
        here[axis] -= 0.5;
        var force: Vec;
        force[axis] = (1.0 - open_part(gap)) * smoke.time.x
            * (pressure[place_of(below(at, axis))] - pressure[place_of(at)]);
        add_force(body_of(gap.open), here, force);
    }
}

// Work out from everything solid how open the faces are.
@compute @workgroup_size(GX, GY, GZ)
fn place_shapes(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if no_face(at, axis) {
            continue;
        }
        let place = place_of(at) * DIM + axis;
        let low = at[axis] == 0u && side_kind(2u * axis) == WALL;
        let high = at[axis] == smoke.cells[axis] && side_kind(2u * axis + 1u) == WALL;
        if low || high {
            gaps[place] = Gap(0x80000000u, 0.0);
            continue;
        }
        var here = Vec(at) + 0.5;
        here[axis] -= 0.5;
        var distance = distance_of(still[place]);
        var body = body_of(still[place]);
        for (var i = 0u; i < arrayLength(&shapes); i++) {
            let away = away_from(shapes[i], here);
            if away < distance {
                distance = away;
                body = u32(shapes[i].half.w);
            }
        }
        let open = pack2x16unorm(vec2(distance + 0.5, 0.0));
        gaps[place] = Gap(open | (body << 16u), motion_at(body, here)[axis] / smoke.time.x);
    }
}

// What a side of the box or something solid does not let through.
fn way_through(at: UVec, axis: u32) -> f32 {
    return open_part(gaps[place_of(at) * DIM + axis]);
}

// What moves through a face, as a mean of that air: `own` is in the cell that it leaves, `before` in
// the one behind that, and `after` where it goes. `part` of the cell leaves. The value is right to the
// third order in space and time, if it isn't outside of what the limits allow (Leonard 1991).
fn leaving(before: vec4<f32>, own: vec4<f32>, after: vec4<f32>, part: f32) -> vec4<f32> {
    let a = own - before;
    let b = after - own;
    let slope = ((2.0 - part) * b + (1.0 + part) * a) / 3.0;
    let value = own + 0.5 * (1.0 - part) * slope;
    // No new highs or lows, in this cell or in the next one.
    let most = before + a / max(part, 1e-6);
    let bound = select(max(most, after), min(most, after), b > vec4(0.0));
    let limited = clamp(value, min(own, bound), max(own, bound));
    return select(own, limited, a * b > vec4(0.0));
}

// Smoke, heat, fuel and burnt air, times how much air there is.
struct Swept {
    sum: vec4<f32>,
    mass: f32,
}

// Move what is in the air along one axis (Skamarock 2006). After it has moved along all axes, as
// much air is in each cell as before, but not in between: `masses` says how much is in the cell and
// in the ones on both sides.
fn sweep(at: UVec, axis: u32, masses: array<f32, 3>) -> Swept {
    // Two cells to both sides and their faces, from low to high.
    var stuffs: array<vec4<f32>, 5>;
    for (var i = 0u; i < 5u; i++) {
        stuffs[i] = stuff[cell_of(along(at, axis, i32(i) - 2))];
    }
    var flows: array<f32, 4>;
    var ways: array<f32, 4>;
    for (var i = 0u; i < 4u; i++) {
        let face = face_along(at, axis, i32(i) - 1);
        flows[i] = flow_through(face, axis) * smoke.time.x * smoke.time.z;
        ways[i] = way_through(face, axis);
    }
    // No more can leave a cell than is there.
    var parts: array<f32, 3>;
    for (var i = 0u; i < 3u; i++) {
        let out = max(-flows[i], 0.0) + max(flows[i + 1u], 0.0);
        parts[i] = min(1.0, 0.95 * masses[i] / max(out, 1e-9));
    }
    var mass = masses[1];
    var sum = mass * stuffs[2];
    let spread = smoke.spread * smoke.time.z;
    for (var end = 0u; end < 2u; end++) {
        // To the high side if `end` is 1, and what leaves is more than 0.
        let by = 2 * i32(end) - 1;
        let to = u32(2 + by);
        let beyond = u32(2 + 2 * by);
        let behind = u32(2 - by);
        let flow = flows[1u + end] * f32(by);
        let edge = at[axis] == end * (smoke.cells[axis] - 1u) && !wraps(axis);
        if flow > 0.0 {
            let out = flow * parts[1];
            mass -= out;
            let before = select(stuffs[2], stuffs[behind], ways[2u - end] > 0.0);
            let after = select(stuffs[to], stuffs[2], edge);
            sum -= out * leaving(before, stuffs[2], after, out / masses[1]);
        } else if flow < 0.0 {
            // The air outside is clean and has no extra heat.
            let air = -flow * select(parts[2u * end], 1.0, edge);
            mass += air;
            if !edge {
                let before = select(stuffs[to], stuffs[beyond], ways[3u * end] > 0.0);
                sum += air * leaving(before, stuffs[to], stuffs[2], air / masses[2u * end]);
            }
        }
        let side = 2u * axis + end;
        if edge {
            if side_kind(side) == WALL && smoke.sides[side].y > 0.0 {
                sum.y += 2.0 * spread.y * (smoke.sides[side].z - stuffs[2].y);
            }
        } else {
            sum += ways[1u + end] * spread * (stuffs[to] - stuffs[2]);
        }
    }
    return Swept(sum, mass);
}

fn masses_near(at: UVec, axis: u32) -> array<f32, 3> {
    return array(
        dense[cell_of(along(at, axis, -1))], dense[cell_of(at)], dense[cell_of(along(at, axis, 1))],
    );
}

fn keep_going(at: UVec, swept: Swept) {
    moved[cell_of(at)] = swept.sum / swept.mass;
    denser[cell_of(at)] = swept.mass;
}

fn come_to_rest(at: UVec, swept: Swept) {
    // Without heat that makes the air grow, nothing gets lost, even if the pressure left a little too
    // much air here. Air that grows leaves the cell, but what stays is as hot and smoky as before.
    moved[cell_of(at)] = swept.sum / select(1.0, swept.mass, THIN);
}

// How much hotter a cell gets in a step because heat spreads.
fn warming(at: UVec) -> f32 {
    let own = stuff[cell_of(at)].y;
    var sum = 0.0;
    for (var axis = 0u; axis < DIM; axis++) {
        for (var end = 0u; end < 2u; end++) {
            let side = 2u * axis + end;
            if at[axis] == end * (smoke.cells[axis] - 1u) && !wraps(axis) {
                sum += 2.0 * smoke.sides[side].y * (smoke.sides[side].z - own);
                continue;
            }
            let face = select(at, face_along(at, axis, 1), end == 1u);
            sum += way_through(face, axis) * (stuff[cell_of(along(at, axis, 2 * i32(end) - 1))].y - own);
        }
    }
    return sum * smoke.spread.y;
}

// Whether nothing gets into a cell or out of it, because it is inside something solid.
fn is_closed(at: UVec) -> bool {
    for (var axis = 0u; axis < DIM; axis++) {
        for (var end = 0; end < 2; end++) {
            if way_through(face_along(at, axis, end), axis) > 0.0 {
                return false;
            }
        }
    }
    return true;
}

// Sources, fire, and what is lost.
@compute @workgroup_size(GX, GY, GZ)
fn change_stuff(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    let cell = cell_of(at);
    if is_closed(at) {
        growth[cell] = 0.0;
        return;
    }
    var own = stuff[cell];
    let before = own.y;
    var added = vec4(0.0);
    for (var i = 0u; i < smoke.cells.w; i++) {
        let source = smoke.sources[i];
        added += source.gives * near_source(source, Vec(at) + 0.5);
    }
    own += added * smoke.time.y;
    // Fuel takes the place of air that has not burnt, and of nothing else.
    own.z = min(own.z, max(1.0 - own.w, stuff[cell].z));
    if smoke.fire.y > 0.0 {
        // Fuel burns where it is hot enough, as long as there is air that hasn't burnt.
        let air = max(1.0 - own.z - own.w, 0.0);
        let hot = smoothstep(0.8, 1.2, own.y / smoke.fire.x);
        let part = 1.0 - exp(-smoke.fire.y * smoke.time.y * hot);
        let burns = part * min(max(own.z, 0.0), air / smoke.fire.z);
        own += burns * vec4(smoke.burnt.y, smoke.burnt.x, -1.0, 1.0 + smoke.fire.z);
    }
    // Hot smoke glows, and that takes heat away: as much as the fourth power of the temperature.
    // With nothing coming back this is the exact temperature after any time, and what comes back
    // from the usual air is as much as air loses that is as warm as that.
    let glow = 3.0 * smoke.time.y * (smoke.burnt.z + smoke.rest.y * max(own.x, 0.0));
    if glow > 0.0 && own.y > 0.0 {
        let warm = 1.0 + own.y;
        let left = warm / pow(1.0 + glow * warm * warm * warm, 1.0 / 3.0);
        own.y = max(left - 1.0 / pow(1.0 + glow, 1.0 / 3.0), 0.0);
    }
    let burns = smoke.rest.w * smoothstep(0.9, 1.1, own.y / smoke.rest.z) * max(1.0 - own.z - own.w, 0.0);
    own.x *= exp(-(smoke.burnt.w + burns) * smoke.time.y);
    stuff[cell] = own;
    growth[cell] = (own.y - before) / (1.0 + max(own.y, -0.9));
}

// Speeds in the middle of the cells, and the pressure, for looking at them.
@compute @workgroup_size(GX, GY, GZ)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    let place = cell_of(at) * (DIM + 1u);
    for (var axis = 0u; axis < DIM; axis++) {
        let low = speeds[place_of(at) * DIM + axis];
        let high = speeds[place_of(face_along(at, axis, 1)) * DIM + axis];
        result[place + axis] = 0.5 * (low + high);
    }
    // From the change of speed in a step to a pressure.
    result[place + DIM] =
        pressure[place_of(at)] * smoke.time.w / (smoke.time.y * smoke.fire.w);
}

@compute @workgroup_size(GX, GY, GZ)
fn keep_moved(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if !outside(at) {
        stuff[cell_of(at)] = moved[cell_of(at)];
    }
}

@compute @workgroup_size(GX, GY, GZ)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if !no_face(at, axis) {
            let place = place_of(at) * DIM + axis;
            result[place] = speeds[place];
        }
    }
}

// The speeds in the middle of the next step, if they go on changing as they did in the last one,
// which `carry` has the start of.
@compute @workgroup_size(GX, GY, GZ)
fn look_ahead(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    for (var axis = 0u; axis < DIM; axis++) {
        if !no_face(at, axis) {
            let place = place_of(at) * DIM + axis;
            result[place] = 1.5 * speeds[place] - 0.5 * carry[place];
            carry[place] = speeds[place];
        }
    }
}
