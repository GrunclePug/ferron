// One particle on a grid: motion along one axis, the potential, and what is known all together.
//
// Before this come `lines.wgsl` for the lines along this axis, and:
//   SIZE: how many cells there are along x, y and z
//   AXIS: the number of the axis
//   APART: how far a cell is from the next one in its line
//   BESIDE, BEYOND: how far the lines of a work group are from each other, and how far those of a
//     group are from those of the next one along y
//   SLOPES, LOSSES: where these begin in `world`, or 0 if there are none
//   SUMS: where the sums for this axis begin
//   KICK, MAGNET, DRIVEN: whether the potential comes first, whether there is a magnetic field,
//     and whether something pulls that changes with time

struct Settings {
    // A soft bump that the pointer holds: where it is, how wide, and how high.
    touch: vec3<f32>,
    touch_width: f32,
    // Which way a force that changes with time points.
    along: vec3<f32>,
    touch_energy: f32,
    spacing: f32,
    // One divided by twice the mass.
    motion: f32,
    // A factor for all magnetic fields.
    magnet: f32,
    _pad: f32,
}

struct Op {
    // How long the potential works.
    time: f32,
    // How much of its squared slope is taken away from it.
    slope: f32,
}

// How many pulls have been used, and then the pulls.
struct Clock {
    now: u32,
    pulls: array<f32>,
}

@group(0) @binding(1) var<uniform> settings: Settings;
@group(0) @binding(2) var<storage, read_write> field: array<vec2<f32>>;
// What the motion does to each wave in the order of `there`, divided by LONG.
@group(0) @binding(3) var<storage, read> phases: array<vec2<f32>>;
// The potential of each cell, then its squared slopes, then how fast cells take the particle in.
@group(0) @binding(4) var<storage, read> world: array<f32>;
@group(0) @binding(5) var<storage, read_write> caught: array<f32>;
// By how much the magnetic field turns the phase from the middle of a line to each cell.
@group(0) @binding(6) var<storage, read> angles: array<f32>;
@group(0) @binding(7) var<storage, read> clock: Clock;
@group(0) @binding(8) var<uniform> op: Op;
@group(0) @binding(9) var<storage, read_write> sums: array<f32>;
@group(0) @binding(10) var<storage, read_write> ticking: Clock;

fn power(value: vec2<f32>) -> f32 {
    return dot(value, value);
}

// A turn whose size is 1 as exactly as it gets.
fn turned(angle: f32) -> vec2<f32> {
    let turn = vec2(cos(angle), sin(angle));
    // In this order. As one factor close to 1, half of the corrections would be rounded away.
    return turn + turn * (0.5 - 0.5 * dot(turn, turn));
}

fn place(cell: u32) -> vec3<f32> {
    let at = vec3(cell % SIZE.x, cell / SIZE.x % SIZE.y, cell / (SIZE.x * SIZE.y));
    return (vec3<f32>(at) + 0.5 - 0.5 * vec3<f32>(SIZE)) * settings.spacing;
}

fn potential(cell: u32) -> f32 {
    var energy = world[cell];
    if settings.touch_energy != 0.0 {
        let away = (place(cell) - settings.touch) / settings.touch_width;
        energy += settings.touch_energy * exp(-0.5 * dot(away, away));
    }
    return energy;
}

fn kicked(cell: u32, value: vec2<f32>) -> vec2<f32> {
    var energy = potential(cell);
    if SLOPES != 0u {
        energy -= op.slope * world[SLOPES + cell];
    }
    if DRIVEN {
        energy -= clock.pulls[clock.now] * dot(settings.along, place(cell));
    }
    var after = times(value, turned(-energy * op.time));
    if LOSSES != 0u {
        let loss = world[LOSSES + cell] * op.time;
        if loss > 0.0 {
            let keep = exp(-loss);
            caught[cell] += power(value) * (1.0 - keep);
            after *= sqrt(keep);
        }
    }
    return after;
}

// The potential for all cells.
@compute @workgroup_size(CREW)
fn kick(@builtin(global_invocation_id) at: vec3<u32>) {
    if at.x < SIZE.x {
        let cell = at.x + SIZE.x * (at.y + SIZE.y * at.z);
        field[cell] = kicked(cell, field[cell]);
    }
}

// The number of a cell in the lines of a work group.
fn cell_of(group: vec3<u32>, i: u32) -> u32 {
    let line = group.x * LINES + i / LONG;
    return line * BESIDE + group.y * BEYOND + i % LONG * APART;
}

fn magnetic(cell: u32) -> vec2<f32> {
    return turned(angles[cell] * settings.magnet);
}

// Motion along the lines, exact for a particle without forces.
@compute @workgroup_size(CREW)
fn move_along(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) k: u32,
) {
    for (var i = k; i < LONG * LINES; i += CREW) {
        let cell = cell_of(group, i);
        var value = field[cell];
        if KICK {
            value = kicked(cell, value);
        }
        if MAGNET {
            value = times(value, magnetic(cell) * vec2(1.0, -1.0));
        }
        lines[i] = value;
    }
    workgroupBarrier();
    there(k);
    for (var i = k; i < LONG * LINES; i += CREW) {
        lines[i] = times(lines[i], phases[i % LONG]);
    }
    workgroupBarrier();
    back(k);
    for (var i = k; i < LONG * LINES; i += CREW) {
        let cell = cell_of(group, i);
        var value = lines[i];
        if MAGNET {
            value = times(value, magnetic(cell));
        }
        field[cell] = value;
    }
}

@compute @workgroup_size(1)
fn tick() {
    ticking.now += 1u;
}

// What the lines of each work group add: the chance, that times the place and its square, the
// momentum and the energy of motion along this axis, the energy in the potential, and what was
// caught. All of it is per volume of a cell.
@compute @workgroup_size(CREW)
fn total(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) k: u32,
) {
    var here = vec4(0.0);
    var more = vec4(0.0);
    for (var i = k; i < LONG * LINES; i += CREW) {
        let cell = cell_of(group, i);
        var value = field[cell];
        let chance = power(value);
        let at = place(cell)[AXIS];
        here += chance * vec4(1.0, at, at * at, potential(cell));
        if LOSSES != 0u {
            more.z += caught[cell];
        }
        if MAGNET {
            value = times(value, magnetic(cell) * vec2(1.0, -1.0));
        }
        lines[i] = value;
    }
    workgroupBarrier();
    there(k);
    for (var i = k; i < LONG * LINES; i += CREW) {
        let turns = wave_in(i % LONG);
        let wave = f32(turns) * 6.2831853 / (f32(LONG) * settings.spacing);
        let chance = power(lines[i]) / f32(LONG);
        // The shortest wave goes both ways.
        more.x += select(chance * wave, 0.0, 2 * turns == -i32(LONG));
        more.y += chance * wave * wave * settings.motion;
    }
    workgroupBarrier();
    // Nobody needs the lines any more, so they can hold the sums of all threads.
    if LONG * LINES >= 4u * CREW {
        lines[4u * k] = here.xy;
        lines[4u * k + 1u] = here.zw;
        lines[4u * k + 2u] = more.xy;
        lines[4u * k + 3u] = more.zw;
        workgroupBarrier();
        if k == 0u {
            here = vec4(0.0);
            more = vec4(0.0);
            for (var i = 0u; i < CREW; i++) {
                here += vec4(lines[4u * i], lines[4u * i + 1u]);
                more += vec4(lines[4u * i + 2u], lines[4u * i + 3u]);
            }
            write_sums(8u * (group.x + groups.x * group.y), here, more);
        }
    } else {
        write_sums(8u * (k + CREW * (group.x + groups.x * group.y)), here, more);
    }
}

fn write_sums(at: u32, here: vec4<f32>, more: vec4<f32>) {
    for (var i = 0u; i < 4u; i++) {
        sums[SUMS + at + i] = here[i];
        sums[SUMS + at + 4u + i] = more[i];
    }
}
