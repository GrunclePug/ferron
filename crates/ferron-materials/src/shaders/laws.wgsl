// How matter answers to being deformed. `laws.rs` has the same in f64, with the reasons.

struct Material {
    kind: u32,
    density: f32,
    mu: f32,
    lambda: f32,
    extra: vec4<f32>,
}

const ELASTIC: u32 = 0u;
const SAND: u32 = 1u;
const SNOW: u32 = 2u;
const MUD: u32 = 3u;
const LIQUID: u32 = 4u;

const LOOSEST: f32 = 3.0;
const CROWD_SLACK: f32 = 0.1;
const FLOW_ROUNDS: u32 = 6u;
const UNIT = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);

struct State {
    strain: mat3x3<f32>,
    memory: f32,
}

struct Eigen {
    values: vec3<f32>,
    vectors: mat3x3<f32>,
}

fn trace(m: mat3x3<f32>) -> f32 {
    return m[0].x + m[1].y + m[2].z;
}

fn diagonal(v: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(v.x, 0.0, 0.0, 0.0, v.y, 0.0, 0.0, 0.0, v.z);
}

// ln(1 + x) that keeps all digits of a small x.
fn log_more(x: vec3<f32>) -> vec3<f32> {
    let s = x / (2.0 + x);
    let q = s * s;
    let near = 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (0.2 + q * (1.0 / 7.0
        + q * (1.0 / 9.0 + q / 11.0)))));
    return select(log(1.0 + x), near, abs(x) < vec3(0.4));
}

// exp(x) - 1, the same way.
fn exp_less(x: vec3<f32>) -> vec3<f32> {
    let near = x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0
        * (1.0 + x / 6.0 * (1.0 + x / 7.0 * (1.0 + x / 8.0)))))));
    return select(exp(x) - 1.0, near, abs(x) < vec3(0.5));
}

fn deform(strain: mat3x3<f32>, change: mat3x3<f32>) -> mat3x3<f32> {
    let turned = change * strain;
    let back = transpose(change);
    return strain + change + back + change * back + turned + transpose(turned) + turned * back;
}

// The determinant of a matrix plus the unit matrix, less 1.
fn grown(e: mat3x3<f32>) -> f32 {
    let pairs = e[0].x * e[1].y + e[1].y * e[2].z + e[2].z * e[0].x
        - e[0].y * e[1].x - e[1].z * e[2].y - e[0].z * e[2].x;
    return trace(e) + pairs + determinant(e);
}

// The turn that makes an entry of a symmetric matrix 0, from that entry and the two on the diagonal
// beside it: its cosine, sine and tangent.
fn turn(first: f32, second: f32, off: f32) -> vec3<f32> {
    if abs(off) < 1.0e-30 {
        return vec3(1.0, 0.0, 0.0);
    }
    let theta = (second - first) / (2.0 * off);
    var t = 0.5 / theta;
    if abs(theta) < 1.0e8 {
        t = select(-1.0, 1.0, theta >= 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
    }
    let c = 1.0 / sqrt(t * t + 1.0);
    return vec3(c, t * c, t);
}

// Jacobi's method. Every turn is written out, because graphics cards are slow at finding an entry
// by its number. In 2D nothing ever turns out of the plane, so one turn is enough.
fn eigen(m: mat3x3<f32>) -> Eigen {
    var on = vec3(m[0].x, m[1].y, m[2].z);
    var xy = m[0].y;
    var xz = m[0].z;
    var yz = m[1].z;
    var a = UNIT[0];
    var b = UNIT[1];
    var c = UNIT[2];
    for (var i = 0u; i < select(1u, 4u, DIM == 3u); i++) {
        var t = turn(on.x, on.y, xy);
        on += vec3(-t.z * xy, t.z * xy, 0.0);
        xy = 0.0;
        let a1 = t.x * a - t.y * b;
        b = t.y * a + t.x * b;
        a = a1;
        if DIM == 2u {
            break;
        }
        let xz1 = t.x * xz - t.y * yz;
        yz = t.y * xz + t.x * yz;
        xz = xz1;

        t = turn(on.x, on.z, xz);
        on += vec3(-t.z * xz, 0.0, t.z * xz);
        let xy2 = t.x * xy - t.y * yz;
        yz = t.y * xy + t.x * yz;
        xy = xy2;
        xz = 0.0;
        let a2 = t.x * a - t.y * c;
        c = t.y * a + t.x * c;
        a = a2;

        t = turn(on.y, on.z, yz);
        on += vec3(0.0, -t.z * yz, t.z * yz);
        let xy3 = t.x * xy - t.y * xz;
        xz = t.y * xy + t.x * xz;
        xy = xy3;
        yz = 0.0;
        let b3 = t.x * b - t.y * c;
        c = t.y * b + t.x * c;
        b = b3;
    }
    return Eigen(on, mat3x3<f32>(a, b, c));
}

fn compose(values: vec3<f32>, v: mat3x3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(v[0] * values.x, v[1] * values.y, v[2] * values.z) * transpose(v);
}

fn log_strain(values: vec3<f32>) -> vec3<f32> {
    return 0.5 * log_more(max(values, vec3(-0.999)));
}

fn sum(v: vec3<f32>) -> f32 {
    return v.x + v.y + v.z;
}

// The sine of the angle of friction of elastic matter that broke, as in `laws.rs`.
const CRUMBS = 0.5;

fn settle_sand(law: Material, sine: f32, cohesion: f32, parts: Eigen, memory: f32) -> State {
    let logs = log_strain(parts.values) + memory / 3.0;
    let all = sum(logs);
    let bulk = law.lambda + 2.0 / 3.0 * law.mu;
    let loosest = cohesion / (sine * bulk);
    if all >= loosest {
        let kept = vec3(loosest / 3.0);
        return State(compose(exp_less(2.0 * kept), parts.vectors), min(all - loosest, LOOSEST));
    }
    let shear = logs - all / 3.0;
    let least = min(shear.x, min(shear.y, shear.z));
    let most = max(shear.x, max(shear.y, shear.z));
    let needed = 2.0 * law.mu * ((most - least) + (least + most) * sine);
    let bears = 2.0 * (cohesion - bulk * all * sine);
    let part = select(1.0, bears / needed, needed > bears);
    let kept = shear * part + all / 3.0;
    return State(compose(exp_less(2.0 * kept), parts.vectors), 0.0);
}

fn flow(over: f32, solid: f32, thickness: f32, exponent: f32) -> f32 {
    if thickness == 0.0 {
        return over / solid;
    }
    let share = select(1.0, 0.5, exponent < 1.0) * over;
    var rate = min(share / solid, pow(share / thickness, 1.0 / exponent));
    for (var i = 0u; i < FLOW_ROUNDS; i++) {
        let thick = thickness * pow(rate, exponent);
        let off = over - solid * rate - thick;
        rate += off * rate / (solid * rate + exponent * thick);
    }
    return rate;
}

fn settle_mud(law: Material, time_step: f32, strain: mat3x3<f32>, memory: f32) -> State {
    let parts = eigen(strain);
    let logs = log_strain(parts.values);
    let mean = sum(logs) / 3.0;
    let shear = logs - mean;
    let tried = 1.4142135623730951 * law.mu * length(shear);
    let over = tried - law.extra.x;
    // A tiny excess is only rounding, and would divide by nothing below.
    if over <= 1.0e-6 * tried {
        return State(strain, memory);
    }
    let rate = flow(over, law.mu * time_step, law.extra.y, law.extra.z);
    let kept = shear * (1.0 - law.mu * time_step * rate / tried) + mean;
    return State(compose(exp_less(2.0 * kept), parts.vectors), memory + rate * time_step);
}

fn settle(
    law: Material,
    time_step: f32,
    strain: mat3x3<f32>,
    memory: f32,
    change: mat3x3<f32>,
) -> State {
    switch law.kind {
        case ELASTIC {
            if law.extra.x > 1.0e29 && memory == 0.0 {
                return State(strain, memory);
            }
            let parts = eigen(strain);
            let most = max(parts.values.x, max(parts.values.y, parts.values.z));
            if memory == 0.0 && most <= law.extra.x {
                return State(strain, 0.0);
            }
            let crumbs = settle_sand(law, CRUMBS, 0.0, parts, max(memory - 1.0, 0.0));
            return State(crumbs.strain, 1.0 + crumbs.memory);
        }
        case SAND {
            return settle_sand(law, law.extra.x, law.extra.y, eigen(strain), memory);
        }
        case SNOW {
            let parts = eigen(strain);
            // The stretch less 1, which keeps the digits of a small one.
            let e = max(parts.values, vec3(-0.999999));
            let over = e / (1.0 + sqrt(1.0 + e));
            let kept = clamp(over, vec3(-law.extra.x), vec3(law.extra.y));
            // By how much more it was stretched than it could bear.
            let lost = (over - kept) / (1.0 + kept);
            let more = sum(lost) + lost.x * lost.y + lost.y * lost.z + lost.z * lost.x
                + lost.x * lost.y * lost.z;
            let packed = memory + more + memory * more;
            return State(compose(kept * (kept + 2.0), parts.vectors), clamp(packed, -0.9, 1.0));
        }
        case MUD {
            return settle_mud(law, time_step, strain, memory);
        }
        default {
            let volume = memory + log_more(vec3(max(grown(change), -0.9))).x;
            return State(mat3x3<f32>(), clamp(volume, -2.0, LOOSEST));
        }
    }
}

// The memory of a grain of a liquid at a place that is full to this part.
fn crowded(law: Material, time_step: f32, memory: f32, full: f32) -> f32 {
    let most = CROWD_SLACK - log(full);
    return memory - min(law.extra.z * time_step, 1.0) * max(memory - most, 0.0);
}

fn stress(law: Material, strain: mat3x3<f32>, memory: f32, rate: mat3x3<f32>) -> mat3x3<f32> {
    // Elastic matter that broke is like sand.
    switch select(law.kind, SAND, law.kind == ELASTIC && memory > 0.0) {
        case ELASTIC {
            let volume = 0.5 * log_more(vec3(max(grown(strain), -0.999))).x;
            return strain * law.mu + diagonal(vec3(law.lambda * volume));
        }
        case SAND, MUD {
            let parts = eigen(strain);
            let logs = log_strain(parts.values);
            return compose(2.0 * law.mu * logs + law.lambda * sum(logs), parts.vectors);
        }
        case SNOW {
            let parts = eigen(strain);
            let over = parts.values / (1.0 + sqrt(max(1.0 + parts.values, vec3(0.0))));
            let more = sum(over) + over.x * over.y + over.y * over.z + over.z * over.x
                + over.x * over.y * over.z;
            let harder = min(exp(-law.extra.z * memory), law.extra.w);
            let all = 2.0 * law.mu * over * (over + 1.0) + law.lambda * more * (1.0 + more);
            return compose(all * harder, parts.vectors);
        }
        default {
            let pressure = -law.lambda * min(memory, 0.0)
                - select(0.0, law.extra.y * trace(rate), memory < 0.0);
            let viscosity = law.extra.x * exp(memory);
            return (rate + transpose(rate)) * viscosity
                - diagonal(vec3(pressure + 2.0 / 3.0 * viscosity * trace(rate)));
        }
    }
}
