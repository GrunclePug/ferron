// What all passes of a liquid share. `simulation.rs` lists the order of the passes, and which of
// these buffers each of them uses.
//
// A particle stands for the same volume whatever liquid it is, so its density is just how much of
// the space around it is full: 1 for a liquid at rest. Every particle i has a pressure p[i] that
// keeps that from growing, and pushes on its neighbours j with
//
//     force on i = -volume * sum over j of (p[i] + p[j]) * slope(i, j)
//
// which is the opposite of the force on j. Solids push in the same way, but have no pressure of
// their own.

struct Kind {
    density: f32,
    viscosity: f32,
    tension: f32,
    pad: f32,
}

struct DrainBox {
    lower: vec4<f32>,
    upper: vec4<f32>,
}

struct Settings {
    time_step: f32,
    reach: f32,              // particles further apart don't notice each other
    volume: f32,             // of a particle
    norm: f32,               // of the weights
    count: u32,              // particles, with the parked ones
    room: u32,               // most neighbours of a particle
    walls: u32,              // samples of solids
    drains: u32,
    gravity: vec4<f32>,
    skin: f32,               // factor of the stress at a surface
    friction: f32,           // factor of the viscous force
    softening: f32,          // keeps that force finite for particles in the same place
    simple: u32,             // 1 if viscosity is weak enough to just add it
    tolerance: f32,          // growth of the density in a step at which the solver stops
    relaxation: f32,         // how far to go towards the pressure that would be right by itself
    spacing: f32,
    grip: f32,               // how much of the hand's speed the liquid takes on in a step
    hand_at: vec4<f32>,      // w: radius
    hand_along: vec4<f32>,   // w: acceleration towards the hand
    hand_velocity: vec4<f32>,
    parking: vec4<f32>,      // corner of the parking lot with the highest y
    parking_rows: vec4<u32>, // places along x and z
    settling: f32,           // kinematic viscosity for motion that is too small to be real
    contact: f32,            // density that a solid adds at its surface
    whole: f32,              // sum of `hold` inside a liquid
    clasp: f32,              // how strongly particles at a surface hold on, for a tension of 1
    stick: f32,              // the same for a solid
    pad0: f32,
    pad1: f32,
    pad2: f32,
    kinds: array<Kind, 8>,
    drain_boxes: array<DrainBox, 8>,
}

// Where an iterative solver is.
struct Control {
    is_done: u32,
    rounds: u32,
    error: f32,
    ahead: f32,    // how far to go on in the direction of the last change
    momentum: f32, // the number that `ahead` follows from
    size: f32,     // conjugate gradients: size of the residual
    goal: f32,     // conjugate gradients: size at which to stop
    way: f32,      // conjugate gradients: how far to go
}

const PARKED: u32 = 255u;

// How far a particle can move in a step, in distances between particles.
const FURTHEST: f32 = 1.2;

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<uniform> liquid: Settings;

// The state, `DIM` packed numbers for each particle. It is in the order of the last step.
@group(0) @binding(2) var<storage, read_write> positions: array<f32>;
@group(0) @binding(3) var<storage, read_write> velocities: array<f32>;
@group(0) @binding(4) var<storage, read_write> labels: array<u32>;
// The pressures of the last step, for the velocities and for the shifts.
@group(0) @binding(5) var<storage, read_write> memory: array<vec2<f32>>;

// The same in the order of this step.
@group(0) @binding(6) var<storage, read> order: array<u32>;
@group(0) @binding(7) var<storage, read> starts: array<u32>;
@group(0) @binding(8) var<storage, read_write> near: array<vec4<u32>>; // position and label
@group(0) @binding(9) var<storage, read_write> speed: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> warm: array<vec2<f32>>;

// The neighbours of each particle: first the liquid ones, then samples of solids. The first ones of
// 32 particles are next to each other, then their second ones, because that is how a GPU reads
// them.
@group(0) @binding(11) var<storage, read_write> list: array<u32>;
// The sum of all slopes around a particle, and by how much its own density rate falls for each
// unit of pressure and squared time.
@group(0) @binding(12) var<storage, read_write> slopes: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> facts: array<Facts>;

struct Facts {
    density: f32,
    target_error: f32, // density error that the pressure has to remove
    counts: u32,       // 8 bits for the liquid neighbours, 8 for solid ones, and 16 for `ease`
    wall_flux: f32,    // density rate because solids move
    yielding: f32,     // the same as the last number of the slopes, for solids that give way
}

// The pressure from which the solver goes on, and the one it last found.
@group(0) @binding(14) var<storage, read_write> pressure: array<vec2<f32>>;
@group(0) @binding(15) var<storage, read_write> push: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read_write> parts: array<vec4<f32>>;
@group(0) @binding(17) var<storage, read_write> control: Control;

struct Around {
    // How the velocity changes from place to place, as three rows. The last numbers are the
    // diagonal of the stress that surfaces cause.
    strain: array<vec4<f32>, 3>,
    // The rest of the stress: xy, xz, yz. In w how strongly the particle holds on to others.
    surface: vec4<f32>,
}

@group(0) @binding(35) var<storage, read_write> around: array<Around>;

// Samples of solids in the order of their own grid: position and volume, then velocity and how
// much the liquid wets and sticks to them.
@group(0) @binding(18) var<storage, read_write> wall_near: array<vec4<f32>>;
@group(0) @binding(19) var<storage, read_write> wall_speed: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read> wall_starts: array<u32>;

const LANES: u32 = 32u;

// More than there can be of anything. Loops that skip some say with it that they end: see `Doubts` in ferron-gpu.
// Those over neighbours don't, on purpose: without the counter of `wgpu` in the search for the pressure, a step with
// 300,000 particles or more takes 14 to 18% longer.
const MOST: u32 = 1u << 30u;

fn wet_of(counts: u32) -> u32 {
    return counts & 0xffu;
}

fn dry_of(counts: u32) -> u32 {
    return (counts >> 8u) & 0xffu;
}

// Where the neighbours of a particle begin in the list. Each next one is `LANES` further.
fn list_start(i: u32) -> u32 {
    return i / LANES * LANES * liquid.room + i % LANES;
}

// Where they end, for this many.
fn list_end(start: u32, neighbours: u32) -> u32 {
    return start + neighbours * LANES;
}

fn position_of(particle: vec4<u32>) -> Vec {
    return vec_of(bitcast<vec4<f32>>(particle));
}

fn kind_of(particle: vec4<u32>) -> u32 {
    return particle.w & 0xffu;
}

fn is_parked(particle: vec4<u32>) -> bool {
    return kind_of(particle) == PARKED;
}

// The cubic spline, for a distance as a fraction of the reach.
fn weight(q: f32) -> f32 {
    if q < 0.5 {
        return liquid.norm * (6.0 * q * q * (q - 1.0) + 1.0);
    }
    let rest = max(1.0 - q, 0.0);
    return liquid.norm * 2.0 * rest * rest * rest;
}

// How fast the weight grows when x, the way from a neighbour, does.
fn slope(x: Vec, q: f32) -> Vec {
    let scale = liquid.norm / (liquid.reach * liquid.reach);
    if q < 0.5 {
        return x * (scale * 6.0 * (3.0 * q - 2.0));
    }
    let rest = max(1.0 - q, 0.0);
    return x * (scale * -6.0 * rest * rest / q);
}

fn slope_of(x: Vec) -> Vec {
    return slope(x, length(x) / liquid.reach);
}

// How much a neighbour counts for surface tension. Its slope is mostly between particles that are far
// from each other, so that they don't clump.
fn hold(q: f32) -> f32 {
    let squared = q * q;
    // Rounding could make this negative at the very end.
    return max(2.0 / 35.0 - squared * squared * q * (0.2 - squared / 7.0), 0.0);
}

fn hold_slope(x: Vec, q: f32) -> Vec {
    let squared = q * q;
    return x * (-squared * q * (1.0 - squared) / (liquid.reach * liquid.reach));
}

// Sums over all particles are made in a fixed order, so that they are the same every time: each
// workgroup adds up its own particles, and `parts` holds one of these sums for each workgroup.
var<workgroup> shares: array<vec4<f32>, 256>;

fn add_up(thread: u32, group: u32) {
    workgroupBarrier();
    if thread == 0u {
        var sum = shares[0];
        for (var i = 1u; i < 256u; i++) {
            sum += shares[i];
        }
        parts[group] = sum;
    }
}

// Add up `parts`. Only thread 0 gets the sum.
fn total(thread: u32) -> vec4<f32> {
    let groups = (liquid.count + 255u) / 256u;
    var sum = vec4(0.0);
    for (var group = thread; group < min(groups, 1u << 24u); group += 256u) {
        sum += parts[group];
    }
    shares[thread] = sum;
    workgroupBarrier();
    var all = vec4(0.0);
    if thread == 0u {
        for (var i = 0u; i < 256u; i++) {
            all += shares[i];
        }
    }
    return all;
}
