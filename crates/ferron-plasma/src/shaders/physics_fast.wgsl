// Magnetised gas that can be about as fast as light, as in `physics.rs`. `speed` is `γv`.

const LESS = HEAT - 1.0;

fn entropy_of(q: State) -> f32 {
    return q.pressure / pow(q.density, HEAT);
}

fn amounts(q: State) -> Eight {
    let slide = dot(q.speed, q.speed);
    let gamma = sqrt(1.0 + slide);
    let time = dot(q.speed, q.field);
    let heat = HEAT / LESS * q.pressure;
    let strong = dot(q.field, q.field);
    let mass = q.density * gamma;
    let momentum = (mass + heat * gamma + strong / gamma) * q.speed - time / gamma * q.field;
    let energy = mass * slide / (1.0 + gamma) + heat * gamma * gamma - q.pressure + 0.5 * strong
        + 0.5 * (strong * slide - time * time) / (gamma * gamma);
    return Eight(vec4f(mass, momentum), vec4f(energy, mass * entropy_of(q), q.field.yz));
}

fn flow_of(q: State) -> Eight {
    let u = q.speed;
    let b = q.field;
    let slide = dot(u, u);
    let gamma = sqrt(1.0 + slide);
    let time = dot(u, b);
    let seen = (b + time * u) / gamma;
    let strong = dot(b, b);
    let square = (strong + time * time) / (gamma * gamma);
    let heat = HEAT / LESS * q.pressure;
    let v = u / gamma;
    let mass = q.density * u.x;
    let all = q.pressure + 0.5 * square;
    let carried = mass + heat * u.x + strong * v.x / gamma;
    let turn = time / gamma;
    let push = carried * u - turn * v.x * b - b.x / gamma * seen + vec3f(all, 0.0, 0.0);
    let energy = mass * slide / (1.0 + gamma) + heat * gamma * u.x + (strong * v.x - turn * b.x);
    let electric = v.x * b.yz - v.yz * b.x;
    return Eight(vec4f(mass, push), vec4f(energy, mass * entropy_of(q), electric));
}

/// The slowest and the fastest wave, as if both went as fast in all directions as across the field.
fn waves(q: State) -> vec2f {
    let gamma2 = 1.0 + dot(q.speed, q.speed);
    let time = dot(q.speed, q.field);
    let strong = (dot(q.field, q.field) + time * time) / gamma2;
    let heavy = q.density + HEAT / LESS * q.pressure;
    let sound = HEAT * q.pressure / heavy;
    let field = strong / (heavy + strong);
    let square = min(sound + field - sound * field, 1.0);
    let v = q.speed.x / sqrt(gamma2);
    let slow = 1.0 / gamma2;
    let below = slow + (1.0 - slow) * (1.0 - square);
    let root = sqrt(max(square * slow * (below - v * v * (1.0 - square)), 0.0));
    return vec2f(v * (1.0 - square) - root, v * (1.0 - square) + root) / below;
}

/// If most of what the gas weighs is field.
fn is_empty(q: State) -> bool {
    let time = dot(q.speed, q.field);
    let square = (dot(q.field, q.field) + time * time) / (1.0 + dot(q.speed, q.speed));
    return square > q.density + HEAT / (HEAT - 1.0) * q.pressure;
}

fn bounded(q: State, least: vec2f) -> State {
    let speed = length(q.speed);
    let share = select(1.0, rules.fastest / speed, speed > rules.fastest);
    return State(max(q.density, least.x), max(q.pressure, least.y), q.speed * share, q.field);
}

/// Gas that got heavier without getting more momentum, so that it is slower. If it kept its speed,
/// almost empty places would push their surroundings harder and harder.
fn loaded(q: State, density: f32, m: vec3f) -> State {
    let heavy = density + HEAT / LESS * q.pressure;
    let strong = dot(q.field, q.field);
    var along = vec3f(0.0);
    if strong > 0.0 {
        along = dot(m, q.field) / strong * q.field;
    }
    let across = m - along;
    let a = dot(along, along);
    let b = dot(across, across);
    // `γ²` times what it weighs.
    var low = heavy;
    var high = heavy + sqrt(dot(m, m));
    for (var n = 0; n < 26; n += 1) {
        let all = 0.5 * (low + high);
        let more = all + strong;
        if all - heavy - a / all - b * all / (more * more) > 0.0 {
            high = all;
        } else {
            low = all;
        }
    }
    let speed = along / high + across / (high + strong);
    return State(density, q.pressure, sqrt(high / heavy) * speed, q.field);
}

/// Everything about a volume but the guess, for each unit of its mass (Kastaun et al. 2021).
struct Kept {
    mass: f32,
    energy: f32,
    entropy: f32,
    by_entropy: bool,
    r: vec3f,
    b: vec3f,
    /// The squares of both, how much of one goes along the other, and the square of what goes
    /// across.
    r2: f32,
    b2: f32,
    along: f32,
    across: f32,
}

struct Guess {
    gamma: f32,
    density: f32,
    heat: f32,
    off: f32,
}

fn guess_at(kept: Kept, mu: f32) -> Guess {
    let x = 1.0 / (1.0 + mu * kept.b2);
    let momentum = kept.r2 * x * x + mu * x * (1.0 + x) * kept.along * kept.along;
    let energy = kept.energy - 0.5 * (kept.b2 + mu * mu * x * x * kept.across);
    // Never so fast that there is no number for it.
    let most = 4.0 * rules.fastest * rules.fastest;
    let speed = min(mu * mu * momentum, min(kept.r2, most) / (1.0 + min(kept.r2, most)));
    let gamma = 1.0 / sqrt(1.0 - speed);
    let density = kept.mass / gamma;
    let left = energy - mu * momentum;
    var heat = 0.0;
    if kept.by_entropy {
        heat = kept.entropy * pow(density, LESS) / LESS;
    } else {
        heat = max(gamma * left + speed * gamma * gamma / (1.0 + gamma), 0.0);
    }
    let push = LESS * heat / (1.0 + heat);
    var whole = (1.0 + push) * (1.0 + heat) / gamma;
    if !kept.by_entropy {
        whole = max(whole, (1.0 + push) * (1.0 + left));
    }
    return Guess(gamma, density, heat, mu - 1.0 / (whole + momentum * mu));
}

/// `1 / (γ h)`.
fn root_of(kept: Kept) -> f32 {
    var stays = kept.r2;
    if kept.b2 > 0.0 {
        stays = min(kept.along * kept.along / kept.b2, kept.r2);
    }
    var high = 1.0 / sqrt(1.0 + stays);
    var above = guess_at(kept, high).off;
    if !(above > 0.0) {
        // No gas has so little energy. What comes of this is left to the entropy.
        return high;
    }
    var low = 0.0;
    var below = guess_at(kept, low).off;
    var side = 0;
    for (var n = 0; n < 40; n += 1) {
        let mu = (low * above - high * below) / (above - below);
        let off = guess_at(kept, mu).off;
        if abs(off) <= 2e-7 * mu || high - low <= 2e-7 * high {
            return mu;
        }
        if off > 0.0 {
            high = mu;
            above = off;
            if side == 1 {
                below *= 0.5;
            }
            side = 1;
        } else {
            low = mu;
            below = off;
            if side == -1 {
                above *= 0.5;
            }
            side = -1;
        }
    }
    return 0.5 * (low + high);
}

fn gas_from(kept: Kept) -> State {
    let mu = root_of(kept);
    let guess = guess_at(kept, mu);
    let x = 1.0 / (1.0 + mu * kept.b2);
    return State(
        guess.density,
        LESS * guess.density * guess.heat,
        guess.gamma * mu * x * (kept.r + mu * kept.along * kept.b),
        kept.b,
    );
}

fn recover(all: f32, m: vec3f, energy: f32, entropy: f32, field: vec3f, least: vec2f) -> Recovered {
    let mass = max(all, least.x);
    let r = m / mass;
    let b = field / sqrt(mass);
    let out = cross(r, b);
    var kept = Kept(
        mass,
        energy / mass,
        max(entropy / mass, 0.0),
        false,
        r,
        b,
        dot(r, r),
        dot(b, b),
        dot(r, b),
        dot(out, out),
    );
    var found = gas_from(kept);
    if found.pressure / LESS < rules.trust * max(energy, 0.5 * dot(field, field)) {
        kept.by_entropy = true;
        found = gas_from(kept);
    }
    found.field = field;
    if found.density < least.x {
        found.pressure = max(found.pressure, least.y);
        found = loaded(found, least.x, m);
    }
    return Recovered(bounded(found, least), kept.by_entropy);
}
