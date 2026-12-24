// Sums over all cells, in two steps, so that rounding doesn't add up.

struct Settings {
    cells: vec4<u32>,
    count: u32,
    has_stuff: u32,
    cell_size: f32,
    pad: u32,
}

// How many numbers there are: stuff (4), squares of the speed along each axis (3), speed (3), heat
// that moves (3), where the smoke is (3), then the largest square of a speed and the largest heat.
const NUMBERS = 18u;
const SUMS = 16u;
const EACH = 64u;

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> flow: array<f32>;
@group(0) @binding(2) var<storage, read> stuff: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> parts: array<array<f32, NUMBERS>>;
@group(0) @binding(4) var<storage, read_write> total: array<f32, NUMBERS>;

var<workgroup> shared_sums: array<array<f32, NUMBERS>, EACH>;

fn join(a: array<f32, NUMBERS>, b: array<f32, NUMBERS>) -> array<f32, NUMBERS> {
    var out = a;
    for (var i = 0u; i < SUMS; i++) {
        out[i] += b[i];
    }
    for (var i = SUMS; i < NUMBERS; i++) {
        out[i] = max(out[i], b[i]);
    }
    return out;
}

fn one(cell: u32) -> array<f32, NUMBERS> {
    var out: array<f32, NUMBERS>;
    var at = cell;
    var amounts = vec4(0.0);
    if settings.has_stuff == 1u {
        amounts = stuff[cell];
    }
    for (var i = 0u; i < 4u; i++) {
        out[i] = amounts[i];
    }
    for (var axis = 0u; axis < DIM; axis++) {
        let speed = flow[cell * (DIM + 1u) + axis];
        out[4u + axis] = speed * speed;
        out[SUMS] += speed * speed;
        out[7u + axis] = speed;
        out[10u + axis] = amounts.y * speed;
        out[13u + axis] = amounts.x * (f32(at % settings.cells[axis]) + 0.5);
        at /= settings.cells[axis];
    }
    out[SUMS + 1u] = amounts.y;
    return out;
}

@compute @workgroup_size(EACH)
fn sum_cells(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) own: u32,
) {
    var sum: array<f32, NUMBERS>;
    sum[SUMS + 1u] = -1e30;
    let first = (group.x * EACH + own) * EACH;
    for (var cell = first; cell < min(first + EACH, settings.count); cell++) {
        sum = join(sum, one(cell));
    }
    shared_sums[own] = sum;
    workgroupBarrier();
    if own == 0u {
        for (var i = 1u; i < EACH; i++) {
            sum = join(sum, shared_sums[i]);
        }
        parts[group.x] = sum;
    }
}

@compute @workgroup_size(1)
fn sum_parts() {
    var sum = parts[0];
    for (var i = 1u; i < arrayLength(&parts); i++) {
        sum = join(sum, parts[i]);
    }
    total = sum;
}
