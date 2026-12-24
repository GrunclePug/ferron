// Dust that goes where the air goes.

struct Settings {
    cells: vec4<u32>,
    // The line on which new dust starts.
    start: vec4<f32>,
    end: vec4<f32>,
    cell_size: f32,
    // How much time passes.
    time: f32,
    // How long dust is there.
    life: f32,
    // Places on the line where it starts, or 0 for anywhere.
    places: u32,
    count: u32,
    pad: u32,
    pad2: u32,
    pad3: u32,
}

struct Grain {
    // The last part is its age. Dust that hasn't started yet has one below zero.
    place: vec4<f32>,
    velocity: vec3<f32>,
    // How often it has started.
    starts: u32,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> flow: array<f32>;
@group(0) @binding(2) var<storage, read_write> grains: array<Grain>;

fn wide(at: Vec) -> vec3<f32> {
    var out = vec3(0.0);
    for (var axis = 0u; axis < DIM; axis++) {
        out[axis] = at[axis];
    }
    return out;
}

fn narrow(at: vec3<f32>) -> Vec {
    var out: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        out[axis] = at[axis];
    }
    return out;
}

// The velocity between the middles of the cells around a place.
fn velocity(place: Vec) -> Vec {
    var cells: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        cells[axis] = f32(settings.cells[axis]);
    }
    let at = clamp(place / settings.cell_size - 0.5, Vec(), cells - 1.0001);
    let base = floor(at);
    let part = at - base;
    var sum: Vec;
    for (var corner = 0u; corner < (1u << DIM); corner++) {
        var weight = 1.0;
        var cell = 0u;
        var stride = 1u;
        for (var axis = 0u; axis < DIM; axis++) {
            let high = (corner >> axis) & 1u;
            weight *= select(1.0 - part[axis], part[axis], high == 1u);
            cell += min(u32(base[axis]) + high, settings.cells[axis] - 1u) * stride;
            stride *= settings.cells[axis];
        }
        for (var axis = 0u; axis < DIM; axis++) {
            sum[axis] += weight * flow[cell * (DIM + 1u) + axis];
        }
    }
    return sum;
}

// Three random numbers (Jarzynski and Olano 2020).
fn random(from_numbers: vec3<u32>) -> vec3<f32> {
    var v = from_numbers * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return vec3<f32>(v >> vec3(8u)) / 16777216.0;
}

fn start_over(i: u32, starts: u32, age: f32) -> Grain {
    let chance = random(vec3(i, starts, 7u));
    var along = chance.x;
    if settings.places > 0u {
        along = (f32(i % settings.places) + 0.5) / f32(settings.places);
    }
    var out: Grain;
    out.place = vec4(mix(settings.start.xyz, settings.end.xyz, along), age);
    out.starts = starts;
    return out;
}

@compute @workgroup_size(64)
fn begin(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < settings.count {
        // One after the other, so that there is always as much of it.
        let turn = f32(id.x / max(settings.places, 1u)) / ceil(f32(settings.count) / f32(max(settings.places, 1u)));
        grains[id.x] = start_over(id.x, 0u, -turn * settings.life);
    }
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.count {
        return;
    }
    var grain = grains[id.x];
    var time = settings.time;
    var age = grain.place.w + time;
    if age <= 0.0 {
        grains[id.x].place.w = age;
        return;
    }
    var out = age > settings.life;
    for (var axis = 0u; axis < DIM; axis++) {
        out |= grain.place[axis] < 0.0 || grain.place[axis] > f32(settings.cells[axis]) * settings.cell_size;
    }
    if out {
        // It starts again when its time comes, and not before.
        age -= settings.life;
        grain = start_over(id.x, grain.starts + 1u, age);
        if age <= 0.0 {
            grains[id.x] = grain;
            return;
        }
    }
    // It starts somewhere in the middle of the step.
    time = min(time, age);
    // As far as it gets with the speed that it has half way (Runge and Kutta's second order).
    var place = narrow(grain.place.xyz);
    let half = place + 0.5 * time * velocity(place);
    let speed = velocity(half);
    place += time * speed;
    grain.place = vec4(wide(place), age);
    grain.velocity = wide(speed);
    grains[id.x] = grain;
}
