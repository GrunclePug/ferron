// What falls through a ball around the hole in a step, kept for each step in a row.

@group(0) @binding(3) var<storage, read> faces: array<i32>;
@group(0) @binding(4) var<storage, read> flows: array<vec4f>;
@group(0) @binding(7) var<storage, read> clock: Clock;
@group(0) @binding(12) var<storage, read_write> sums: array<vec4f>;
@group(0) @binding(13) var<storage, read_write> history: array<vec4f>;

/// For each row of cells around the axis: mass, energy, angular momentum and field.
@compute @workgroup_size(16)
fn gauge_rows(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u32(CELLS.y) {
        return;
    }
    var sum = vec4f(0.0);
    for (var k = 0; k < CELLS.z; k += 1) {
        let index = index_of(vec3i(GAUGE, i32(id.x), k));
        let a = flows[6u * index];
        let b = flows[6u * index + 1u];
        sum += vec4f(a.x, b.x, a.w, abs(f32(faces[3u * index]) * UNIT));
    }
    sums[id.x] = sum;
}

@compute @workgroup_size(1)
fn gauge_all() {
    var sum = vec4f(0.0);
    for (var j = 0; j < CELLS.y; j += 1) {
        sum += sums[j];
    }
    var circle = SPACING.z;
    var share = 1.0;
    if CELLS.z == 1 {
        circle = 2.0 * PI;
        share = circle / SPACING.z;
    }
    let area = SPACING.y * circle;
    let place = 2u * ((clock.steps / EVERY) % HISTORY);
    history[place] = vec4f(-sum.xyz * area, 0.5 * sum.w * share);
    history[place + 1u] = vec4f(clock.time, clock.step, f32(clock.steps), 0.0);
}

const PI = 3.14159265358979;
