// Magnetised gas that is much slower than light, as in `physics.rs`. Vectors have their part across
// the face first.

const LESS = HEAT - 1.0;

fn entropy_of(q: State) -> f32 {
    return q.pressure / pow(q.density, HEAT);
}

fn amounts(q: State) -> Eight {
    let m = q.density;
    let energy = q.pressure / LESS + 0.5 * (m * dot(q.speed, q.speed) + dot(q.field, q.field));
    return Eight(vec4f(m, m * q.speed), vec4f(energy, m * entropy_of(q), q.field.yz));
}

fn flow_of(q: State) -> Eight {
    let u = q.speed;
    let b = q.field;
    let mass = q.density * u.x;
    let strong = dot(b, b);
    let all = q.pressure + 0.5 * strong;
    let energy = u.x * (HEAT / LESS * q.pressure + 0.5 * q.density * dot(u, u))
        + (u.x * strong - b.x * dot(u, b));
    let push = mass * u - b.x * b + vec3f(all, 0.0, 0.0);
    let electric = u.x * b.yz - u.yz * b.x;
    return Eight(vec4f(mass, push), vec4f(energy, mass * entropy_of(q), electric));
}

/// The slowest and the fastest wave.
fn waves(q: State) -> vec2f {
    let sound = HEAT * q.pressure / q.density;
    let b = q.field * q.field / q.density;
    let across = b.y + b.z;
    let less = sound - b.x - across;
    let root = sqrt(less * less + 4.0 * sound * across);
    let speed = sqrt(0.5 * (sound + b.x + across + root));
    return vec2f(q.speed.x - speed, q.speed.x + speed);
}

/// The waves of slow gas can always be told apart.
fn is_empty(q: State) -> bool {
    return false;
}

fn bounded(q: State, least: vec2f) -> State {
    return State(max(q.density, least.x), max(q.pressure, least.y), q.speed, q.field);
}

/// Gas that got heavier without getting more momentum.
fn loaded(q: State, density: f32, m: vec3f) -> State {
    return State(density, q.pressure, m / density, q.field);
}

fn recover(mass: f32, m: vec3f, energy: f32, entropy: f32, field: vec3f, least: vec2f) -> Recovered {
    let density = max(mass, least.x);
    let speed = m / density;
    let heat = energy - 0.5 * (density * dot(speed, speed) + dot(field, field));
    var pressure = LESS * heat;
    let cold = heat < rules.trust * energy;
    if cold {
        pressure = max(entropy, 0.0) / density * pow(density, HEAT);
    }
    return Recovered(State(density, max(pressure, least.y), speed, field), cold);
}
