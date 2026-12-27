// How much there is of everything, added up along one axis after the other with Kahan's way, so that
// `f32` loses nothing that matters.

@group(0) @binding(3) var<storage, read> faces: array<i32>;
@group(0) @binding(12) var<storage, read_write> sums: array<vec4f>;

/// Eight numbers and what was lost of them.
struct Sum {
    all: array<vec4f, 2>,
    lost: array<vec4f, 2>,
}

fn add(sum: ptr<function, Sum>, k: u32, value: vec4f) {
    let more = value - (*sum).lost[k];
    let all = (*sum).all[k] + more;
    (*sum).lost[k] = (all - (*sum).all[k]) - more;
    (*sum).all[k] = all;
}

fn face_in(at: vec3i, axis: u32) -> i32 {
    return faces[3u * index_of(at) + axis];
}

/// Along the first axis.
@compute @workgroup_size(16)
fn add_first(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u32(CELLS.y * CELLS.z) {
        return;
    }
    let j = i32(id.x) % CELLS.y;
    let k = i32(id.x) / CELLS.y;
    var sum: Sum;
    var worst = 0.0;
    for (var i = 0; i < CELLS.x; i += 1) {
        let at = vec3i(i, j, k);
        let index = index_of(at);
        let u = stock_in(0u, index);
        let q = gas_in(index);
        let space = space_in(at);
        let volume = space.volume * space.sin * space.radius * space.grow;
        let lever = vec4f(1.0, 1.0, space.radius, space.radius * space.sin);
        let speed = local(space, 0u, q.speed);
        let field = local(space, 0u, q.field);
        let gamma = select(1.0, sqrt(1.0 + dot(speed, speed)), FAST);
        add(&sum, 0u, volume * lever * u.a);
        add(&sum, 1u, volume * vec4f(
            u.b,
            0.5 * dot(field, field),
            q.pressure / (HEAT - 1.0) * gamma,
        ));
        var out = 0;
        for (var axis = 0u; axis < 3u; axis += 1u) {
            if CELLS[axis] > 1 {
                out += face_in(at + unit(axis), axis) - face_in(at, axis);
            }
        }
        worst = max(worst, abs(f32(out)));
    }
    let first = 3u * id.x;
    sums[first] = sum.all[0];
    sums[first + 1u] = sum.all[1];
    sums[first + 2u] = vec4f(worst);
}

/// Add up rows and put the result in another one.
fn add_rows(first: u32, count: u32, to: u32) {
    var sum: Sum;
    var worst = 0.0;
    for (var row = 0u; row < count; row += 1u) {
        for (var k = 0u; k < 2u; k += 1u) {
            add(&sum, k, sums[3u * (first + row) + k]);
        }
        worst = max(worst, sums[3u * (first + row) + 2u].x);
    }
    sums[3u * to] = sum.all[0];
    sums[3u * to + 1u] = sum.all[1];
    sums[3u * to + 2u] = vec4f(worst);
}

/// Along the second.
@compute @workgroup_size(16)
fn add_second(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u32(CELLS.z) {
        return;
    }
    add_rows(id.x * u32(CELLS.y), u32(CELLS.y), u32(CELLS.y * CELLS.z) + id.x);
}

/// And along the last. The result is at the end.
@compute @workgroup_size(1)
fn add_last() {
    add_rows(u32(CELLS.y * CELLS.z), u32(CELLS.z), u32(CELLS.y * CELLS.z + CELLS.z));
}
