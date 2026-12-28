
// One grid. The first one has the cells of the box, and each cell of the next one stands for up
// to 2 cells of the one before along each axis.
struct Level {
    // Cells along each axis, and where the values of this grid start.
    cells: vec4<u32>,
    // The same with room for the faces at the high ends.
    stored: vec4<u32>,
    // How many cells of the finer grid make one of this, and 1 if there is a way out of the box.
    wide: vec4<u32>,
    // 1 for axes that wrap.
    wraps: vec4<u32>,
}

@group(0) @binding(0) var<uniform> own: Level;
@group(0) @binding(1) var<uniform> next: Level;
// The answer on every grid, and what is left to solve.
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> b: array<f32>;
// How open the low face of a cell is along each axis, times how light the air is.
@group(0) @binding(4) var<storage, read_write> faces: array<f32>;
@group(0) @binding(5) var<storage, read_write> pressure: array<f32>;
@group(0) @binding(6) var<storage, read_write> way: array<f32>;
@group(0) @binding(7) var<storage, read_write> change: array<f32>;
@group(0) @binding(8) var<storage, read_write> sums: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> numbers: Numbers;

struct Numbers {
    // The product of what is left and its answer, now and the last time.
    now: f32,
    before: f32,
    // How far to go, and how much of the last way to keep.
    far: f32,
    keep: f32,
    mean: f32,
    // That product in the first round, or something huge if there is nothing left to do.
    first: f32,
}

fn place_in(level: Level, at: UVec) -> u32 {
    var place = level.cells.w;
    var stride = 1u;
    for (var axis = 0u; axis < DIM; axis++) {
        place += at[axis] * stride;
        stride *= level.stored[axis];
    }
    return place;
}

// Past the low end is the place past the high end, which is always 0.
fn below(at: UVec, axis: u32) -> UVec {
    var to = at;
    to[axis] = select(at[axis], own.stored[axis], at[axis] == 0u) - 1u;
    return to;
}

fn above(at: UVec, axis: u32) -> UVec {
    var to = at;
    to[axis] = select(at[axis] + 1u, 0u, at[axis] + 1u == own.stored[axis]);
    return to;
}

fn outside(at: UVec) -> bool {
    return any(at >= own_part(own.cells.xyz));
}

// How much a cell and its neighbours count: the sum of the faces, and of the faces times `x`.
struct Row {
    own: f32,
    others: f32,
}

fn row_of_x(at: UVec) -> Row {
    let place = place_in(own, at);
    var row: Row;
    for (var axis = 0u; axis < DIM; axis++) {
        let low = place_in(own, below(at, axis));
        let high = place_in(own, above(at, axis));
        let left = faces[place * DIM + axis];
        let right = faces[high * DIM + axis];
        row.own += left + right;
        row.others += left * x[low] + right * x[high];
    }
    return row;
}

fn is_dark(at: UVec) -> bool {
    var sum = 0u;
    for (var axis = 0u; axis < DIM; axis++) {
        sum += at[axis];
    }
    return sum % 2u == 1u;
}

// Start from zero and solve every second cell for itself.
@compute @workgroup_size(GX, GY, GZ)
fn first(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    let place = place_in(own, at);
    var sum = 0.0;
    for (var axis = 0u; axis < DIM; axis++) {
        sum += faces[place * DIM + axis] + faces[place_in(own, above(at, axis)) * DIM + axis];
    }
    x[place] = select(b[place] / sum, 0.0, is_dark(at) || sum <= 0.0);
}

// Solve every second cell for what the others have (Gauss and Seidel).
fn relax(at: UVec) {
    let row = row_of_x(at);
    let place = place_in(own, at);
    x[place] = select(0.0, (b[place] + row.others) / row.own, row.own > 0.0);
}

@compute @workgroup_size(GX, GY, GZ)
fn relax_light(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if !outside(at) && !is_dark(at) {
        relax(at);
    }
}

@compute @workgroup_size(GX, GY, GZ)
fn relax_dark(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if !outside(at) && is_dark(at) {
        relax(at);
    }
}

// Give each cell of the next grid the sum of what is left in its parts.
@compute @workgroup_size(GX, GY, GZ)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let to = own_part(id);
    if any(to >= own_part(next.cells.xyz)) {
        return;
    }
    var sum = 0.0;
    for (var part = 0u; part < (1u << DIM); part++) {
        var at: UVec;
        var there = true;
        for (var axis = 0u; axis < DIM; axis++) {
            let step = (part >> axis) & 1u;
            at[axis] = to[axis] * next.wide[axis] + step;
            there = there && step < next.wide[axis] && at[axis] < own.cells[axis];
        }
        if there {
            let row = row_of_x(at);
            let place = place_in(own, at);
            sum += b[place] + row.others - row.own * x[place];
        }
    }
    b[place_in(next, to)] = sum;
}

// Add what the next grid found.
@compute @workgroup_size(GX, GY, GZ)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    x[place_in(own, at)] += x[place_in(next, at / own_part(next.wide.xyz))];
}

// The faces of the next grid. They are as open as the fine faces in them, and the cells are
// farther apart.
@compute @workgroup_size(GX, GY, GZ)
fn join_faces(@builtin(global_invocation_id) id: vec3<u32>) {
    let to = own_part(id);
    if any(to >= own_part(next.stored.xyz)) {
        return;
    }
    let place = place_in(next, to);
    for (var axis = 0u; axis < DIM; axis++) {
        var sum = 0.0;
        for (var part = 0u; part < (1u << DIM); part++) {
            var at: UVec;
            var there = true;
            for (var other = 0u; other < DIM; other++) {
                let step = (part >> other) & 1u;
                at[other] = to[other] * next.wide[other] + step;
                if other == axis {
                    at[other] = min(at[other], own.stored[other] - 1u);
                    there = there && step == 0u;
                } else {
                    there = there && step < next.wide[other] && at[other] < own.cells[other];
                }
            }
            if there {
                sum += faces[place_in(own, at) * DIM + axis];
            }
        }
        faces[place * DIM + axis] = sum / f32(next.wide[axis]);
    }
}

// Everything below is for the finest grid, and goes through its places in a row.

const PART = 64u;

fn count() -> u32 {
    var all = 1u;
    for (var axis = 0u; axis < DIM; axis++) {
        all *= own.stored[axis];
    }
    return all;
}

fn is_open(place: u32) -> bool {
    var rest = place;
    var at: UVec;
    for (var axis = 0u; axis < DIM; axis++) {
        at[axis] = rest % own.stored[axis];
        rest /= own.stored[axis];
    }
    if outside(at) {
        return false;
    }
    var sum = 0.0;
    for (var axis = 0u; axis < DIM; axis++) {
        sum += faces[place * DIM + axis] + faces[place_in(own, above(at, axis)) * DIM + axis];
    }
    return sum > 0.0;
}

// The sum of what is left, and the number of cells with a way out.
@compute @workgroup_size(64)
fn add_left(@builtin(global_invocation_id) id: vec3<u32>) {
    let from_here = (id.x + id.y * 65535u * 64u) * PART;
    var sum = vec2(0.0);
    let end = min(from_here + PART, count());
    for (var place = from_here; place < end; place++) {
        if is_open(place) {
            sum += vec2(b[place], 1.0);
        }
    }
    if from_here < count() {
        sums[from_here / PART] = sum;
    }
}

@compute @workgroup_size(64)
fn add_answer(@builtin(global_invocation_id) id: vec3<u32>) {
    let from_here = (id.x + id.y * 65535u * 64u) * PART;
    var sum = vec2(0.0);
    let end = min(from_here + PART, count());
    for (var place = from_here; place < end; place++) {
        sum += vec2(b[place] * x[place], b[place] * b[place]);
    }
    if from_here < count() {
        sums[from_here / PART] = sum;
    }
}

@compute @workgroup_size(64)
fn add_change(@builtin(global_invocation_id) id: vec3<u32>) {
    let from_here = (id.x + id.y * 65535u * 64u) * PART;
    var sum = vec2(0.0);
    let end = min(from_here + PART, count());
    for (var place = from_here; place < end; place++) {
        sum.x += way[place] * change[place];
    }
    if from_here < count() {
        sums[from_here / PART] = sum;
    }
}

// Add up sums. Each round starts after the ones it adds up.
fn add_sums(round: u32, id: u32) {
    var start = 0u;
    var len = (count() + PART - 1u) / PART;
    for (var i = 1u; i < round; i++) {
        start += len;
        len = (len + PART - 1u) / PART;
    }
    if id * PART >= len {
        return;
    }
    var sum = vec2(0.0);
    for (var place = id * PART; place < min((id + 1u) * PART, len); place++) {
        sum += sums[start + place];
    }
    sums[start + len + id] = sum;
}

@compute @workgroup_size(64)
fn add_first(@builtin(global_invocation_id) id: vec3<u32>) {
    add_sums(1u, id.x);
}

@compute @workgroup_size(64)
fn add_second(@builtin(global_invocation_id) id: vec3<u32>) {
    add_sums(2u, id.x);
}

@compute @workgroup_size(1)
fn add_third(@builtin(global_invocation_id) id: vec3<u32>) {
    add_sums(3u, id.x);
}

fn whole() -> vec2<f32> {
    var place = 0u;
    var len = count();
    for (var i = 0u; i < 3u; i++) {
        len = (len + PART - 1u) / PART;
        place += len;
    }
    return sums[place];
}

@compute @workgroup_size(1)
fn find_mean() {
    let all = whole();
    numbers.mean = select(all.x / max(all.y, 1.0), 0.0, own.wide.w == 1u);
    numbers.before = 0.0;
    numbers.first = 0.0;
}

// More rounds than needed would only blow up what rounding has left, so nothing changes any more
// after that point.
const DONE = 1e30;

@compute @workgroup_size(1)
fn find_keep() {
    numbers.now = whole().x;
    numbers.first = select(numbers.first, numbers.now, numbers.first == 0.0);
    if !(numbers.now > 1e-13 * numbers.first) {
        numbers.first = DONE;
        numbers.now = 0.0;
    }
    numbers.keep = select(0.0, numbers.now / numbers.before, numbers.before > 0.0);
}

@compute @workgroup_size(1)
fn find_far() {
    let all = whole().x;
    numbers.far = numbers.now / all;
    // The answers are close enough to right that this is about 1.
    if !(all > 0.0 && numbers.far < 8.0) {
        numbers.first = DONE;
        numbers.now = 0.0;
        numbers.far = 0.0;
    }
    numbers.before = numbers.now;
}

fn sum_around(at: UVec, place: u32) -> f32 {
    var sum = 0.0;
    for (var axis = 0u; axis < DIM; axis++) {
        let low = place_in(own, below(at, axis));
        let high = place_in(own, above(at, axis));
        sum += faces[place * DIM + axis] * (way[place] - way[low])
            + faces[high * DIM + axis] * (way[place] - way[high]);
    }
    return sum;
}

// What is left of the task with the pressure from the last time.
@compute @workgroup_size(GX, GY, GZ)
fn begin(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    let place = place_in(own, at);
    if !is_open(place) {
        b[place] = 0.0;
        pressure[place] = 0.0;
        return;
    }
    var sum = 0.0;
    for (var axis = 0u; axis < DIM; axis++) {
        let low = place_in(own, below(at, axis));
        let high = place_in(own, above(at, axis));
        sum += faces[place * DIM + axis] * (pressure[place] - pressure[low])
            + faces[high * DIM + axis] * (pressure[place] - pressure[high]);
    }
    b[place] -= numbers.mean + sum;
}

@compute @workgroup_size(GX, GY, GZ)
fn turn(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    let place = place_in(own, at);
    way[place] = x[place] + numbers.keep * way[place];
}

@compute @workgroup_size(GX, GY, GZ)
fn try_way(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    let place = place_in(own, at);
    change[place] = sum_around(at, place);
}

@compute @workgroup_size(GX, GY, GZ)
fn go(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = own_part(id);
    if outside(at) {
        return;
    }
    let place = place_in(own, at);
    pressure[place] += numbers.far * way[place];
    b[place] -= numbers.far * change[place];
}
