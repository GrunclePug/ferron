// The wave of a photon around a plate. Every cell of the first grid is a flat wave. It goes on with
// its own frequency, and the way back of Fourier's transform along all axes adds them up.
//
// Before this come `lines.wgsl` for the lines along this axis, and:
//   SIZE, AXIS, APART, BESIDE, BEYOND as for `wave.wgsl`
//   STEADY: whether the light has one colour. Then the first grid has flat waves along y and z, but
//     places along x
//   FIRST, LAST: whether this axis is the first and the last one
//   LAYER: which light this is: 0 for what comes, 1 and 2 for both parts behind the plate

struct Settings {
    spacing: f32,
    // From the end of the grid to the plate.
    before: f32,
    // Time since the middle of the photon was at the plate.
    time: f32,
    // How long the photon is.
    length: f32,
    // How far waves can go to the side.
    reach: f32,
    soft: f32,
    _pad: vec2<f32>,
}

const TAU: f32 = 6.2831853;

@group(0) @binding(1) var<uniform> settings: Settings;
// How strong each flat wave is on the plate, for all layers one after the other.
@group(0) @binding(2) var<storage, read> plate: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> work: array<vec2<f32>>;
// The light of the first part with what comes, and then that of the second part.
@group(0) @binding(4) var<storage, read_write> light: array<vec2<f32>>;

// Which wave along an axis with `long` cells is in a place, as in `wave_in`.
fn wave_at(place: u32, long: u32) -> f32 {
    if long == 1u {
        return 0.0;
    }
    let turns = reverseBits(place) >> (countLeadingZeros(long) + 1u);
    return f32(i32(turns) - select(0, i32(long), 2u * turns >= long));
}

fn turned(angle: f32) -> vec2<f32> {
    return vec2(cos(angle), sin(angle));
}

// How much of a wave counts that is this far to the side.
fn kept(aside: f32) -> f32 {
    return smoothstep(-settings.soft, settings.soft, 1.0 - aside / settings.reach);
}

// One flat wave: for a photon with a length, `at.x` is a wave along x, and else a place.
fn flat_wave(at: vec3<u32>, along: i32) -> vec2<f32> {
    let cells = vec3<f32>(SIZE);
    let aside = TAU / settings.spacing
        * vec2(wave_at(at.y, SIZE.y) / cells.y, wave_at(at.z, SIZE.z) / cells.z);
    let square = dot(aside, aside);
    let strength = plate[(LAYER * SIZE.z + at.z) * SIZE.y + at.y];
    if STEADY {
        let x = (f32(at.x) + 0.5) * settings.spacing - settings.before;
        let left = TAU * TAU - square;
        if left > 0.0 {
            let forward = sqrt(left);
            // The turn of the whole wave is taken away first, so that small angles stay exact.
            let slower = -square / (forward + TAU);
            let whole = x - floor(x);
            let turn = turned(slower * x + TAU * whole);
            return times(strength, turn) * kept(sqrt(square) / forward * abs(x));
        }
        return strength * exp(-sqrt(-left) * abs(x));
    }
    let forward = TAU * f32(along) / (cells.x * settings.spacing);
    if forward <= 0.0 {
        return vec2(0.0);
    }
    let whole = sqrt(forward * forward + square);
    // How far this wave's part of the photon has gone.
    let gone = settings.time * vec2(forward, sqrt(square)) / whole;
    // Whatever isn't on the grid would show up at the other end.
    let room = cells.x * settings.spacing;
    let blur = 5.0 * settings.length;
    let first = select(-blur, -settings.before - blur, LAYER == 0u);
    let last = select(room - settings.before, 0.0, LAYER == 0u) + blur;
    if gone.x < first || gone.x > last {
        return vec2(0.0);
    }
    let off = (whole - TAU) * settings.length;
    // Its spectrum, and how many waves along x there are for each frequency.
    let share = 2.0 * sqrt(0.5 * TAU) * settings.length * exp(-off * off) * forward / whole / room;
    let turns = forward * (0.5 * settings.spacing - settings.before) - whole * settings.time;
    return times(strength, turned(turns)) * share * kept(gone.y);
}

// Whether light can be at `x` behind the plate already, and what is there can't be the front that left
// the grid and came back in at its other end.
fn on_time(x: f32) -> bool {
    let blur = 5.0 * settings.length;
    let room = f32(SIZE.x) * settings.spacing;
    return STEADY || x < settings.time + blur && x > settings.time + blur - room;
}

fn cell_of(group: vec3<u32>, i: u32) -> u32 {
    let line = group.x * LINES + i / LONG;
    return line * BESIDE + group.y * BEYOND + i % LONG * APART;
}

fn place_of(cell: u32) -> vec3<u32> {
    return vec3(cell % SIZE.x, cell / SIZE.x % SIZE.y, cell / (SIZE.x * SIZE.y));
}

@compute @workgroup_size(CREW)
fn add_up(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) k: u32,
) {
    for (var i = k; i < LONG * LINES; i += CREW) {
        let cell = cell_of(group, i);
        if FIRST {
            lines[i] = flat_wave(place_of(cell), wave_in(i % LONG));
        } else {
            lines[i] = work[cell];
        }
    }
    workgroupBarrier();
    back(k);
    let scale = select(1.0 / f32(LONG), 1.0, AXIS == 0u);
    for (var i = k; i < LONG * LINES; i += CREW) {
        let cell = cell_of(group, i);
        var value = lines[i] * scale;
        if !LAST {
            work[cell] = value;
            continue;
        }
        // What comes is on one side of the plate, and the rest on the other.
        let x = (f32(place_of(cell).x) + 0.5) * settings.spacing - settings.before;
        let behind = x >= 0.0;
        if behind && LAYER > 0u && !on_time(x) {
            value = vec2(0.0);
        }
        if LAYER == 2u {
            light[SIZE.x * SIZE.y * SIZE.z + cell] = select(vec2(0.0), value, behind);
        } else if behind == (LAYER == 1u) {
            light[cell] = value;
        }
    }
}
