// The free spin of bodies that aren't round, which Nexus leaves out. The same method as in
// `dim3/spin.rs`: before a step a body gets the steady spin that turns it to the right place, and
// after it the spin that belongs there, together with what pushed it during the step.
//
// The functions for angles are written out, because WGSL allows the built-in ones to be off by
// one part in two thousand.

struct Body {
    // From the axes of its inertia to those of the body, as a quaternion.
    axes: vec4<f32>,
    // Zero if it doesn't spin freely.
    inertia: vec4<f32>,
}

struct Pose {
    rotation: vec4<f32>,
    place: vec4<f32>,
}

struct Velocity {
    linear: vec4<f32>,
    angular: vec4<f32>,
}

struct Spin {
    momentum: vec4<f32>,
    // The last number is 1 for a body that `after_step` has to look at.
    steady: vec4<f32>,
}

struct Settings {
    // Seconds in a step, and how many small ones it has.
    time: f32,
    parts: f32,
    count: u32,
}

@group(0) @binding(0) var<storage, read> bodies: array<Body>;
@group(0) @binding(1) var<storage, read> poses: array<Pose>;
@group(0) @binding(2) var<storage, read_write> velocities: array<Velocity>;
@group(0) @binding(3) var<storage, read_write> spins: array<Spin>;
@group(0) @binding(4) var<uniform> settings: Settings;

// The largest turn in radians that one step of `turned` takes.
const TURN: f32 = 0.05;

fn times(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn inverse(q: vec4<f32>) -> vec4<f32> {
    return vec4(-q.xyz, q.w);
}

// How the turn `r` since the start changes, by the spin that the momentum means there.
fn change(r: vec4<f32>, axes: vec4<f32>, inertia: vec3<f32>, momentum: vec3<f32>) -> vec4<f32> {
    let q = normalize(times(r, axes));
    let spin = turn(q, turn(inverse(q), momentum) / inertia);
    return times(vec4(spin * 0.5, 0.0), r);
}

// How far a free body turns in one step, by Runge and Kutta's method of the fourth order.
fn turned(axes: vec4<f32>, inertia: vec3<f32>, momentum: vec3<f32>) -> vec4<f32> {
    let fastest = length(momentum) / min(inertia.x, min(inertia.y, inertia.z));
    let steps = clamp(ceil(fastest * settings.time / TURN), 1.0, 1000.0);
    let h = settings.time / steps;
    var r = vec4(0.0, 0.0, 0.0, 1.0);
    for (var i = 0u; i < u32(steps); i++) {
        let a = change(r, axes, inertia, momentum);
        let b = change(r + a * (h / 2.0), axes, inertia, momentum);
        let c = change(r + b * (h / 2.0), axes, inertia, momentum);
        let d = change(r + c * h, axes, inertia, momentum);
        r = normalize(r + (a + 2.0 * b + 2.0 * c + d) * (h / 6.0));
    }
    return r;
}

// The spin that makes a turn in equal parts. Nexus turns things by twice the arc tangent of half
// the spin in each part.
fn steady_spin(r: vec4<f32>) -> vec3<f32> {
    let far = length(r.xyz);
    if far == 0.0 {
        return vec3(0.0);
    }
    // The tangent of a quarter of the angle, then of parts of it that are small enough for the
    // series of the arc tangent.
    var t = far / (1.0 + r.w);
    t = t / (1.0 + sqrt(1.0 + t * t));
    t = t / (1.0 + sqrt(1.0 + t * t));
    t = t / (1.0 + sqrt(1.0 + t * t));
    let u = t * t;
    let angle = 32.0 * t * (1.0 - u * (1.0 / 3.0 - u * (1.0 / 5.0 - u * (1.0 / 7.0 - u / 9.0))));
    // The tangent of half of one part: the series for a quarter of it, then doubled twice.
    let x = angle / (8.0 * settings.parts);
    let y = x * x;
    var s = x * (1.0 + y * (1.0 / 3.0 + y * (2.0 / 15.0 + y * (17.0 / 315.0 + y * 62.0 / 2835.0))));
    s = 2.0 * s / (1.0 - s * s);
    s = 2.0 * s / (1.0 - s * s);
    return r.xyz / far * (2.0 * settings.parts / settings.time * s);
}

@compute @workgroup_size(64)
fn before_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= settings.count {
        return;
    }
    spins[i].steady.w = 0.0;
    let inertia = bodies[i].inertia.xyz;
    if inertia.x == 0.0 {
        return;
    }
    let axes = normalize(times(poses[i].rotation, bodies[i].axes));
    let spin = turn(inverse(axes), velocities[i].angular.xyz);
    let own = inertia * spin;
    // Round bodies, and those that turn around one of their axes, keep their spin.
    if length(cross(spin, own)) * settings.time <= 1e-6 * length(own) {
        return;
    }
    let momentum = turn(axes, own);
    let steady = steady_spin(turned(axes, inertia, momentum));
    spins[i] = Spin(vec4(momentum, 0.0), vec4(steady, 1.0));
    velocities[i].angular = vec4(steady, 0.0);
}

@compute @workgroup_size(64)
fn after_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= settings.count || spins[i].steady.w == 0.0 {
        return;
    }
    let axes = normalize(times(poses[i].rotation, bodies[i].axes));
    let pushed = velocities[i].angular.xyz - spins[i].steady.xyz;
    let own = turn(inverse(axes), spins[i].momentum.xyz) / bodies[i].inertia.xyz;
    velocities[i].angular = vec4(turn(axes, own) + pushed, 0.0);
}
