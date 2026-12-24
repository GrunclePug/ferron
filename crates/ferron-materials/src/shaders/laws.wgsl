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

const LOOSEST: f32 = 0.05;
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

fn squared_volume(e: mat3x3<f32>) -> f32 {
    let pairs = e[0].x * e[1].y + e[1].y * e[2].z + e[2].z * e[0].x
        - e[0].y * e[0].y - e[1].z * e[1].z - e[0].z * e[0].z;
    return trace(e) + pairs + determinant(e);
}

// Jacobi's method. In 2D nothing ever turns out of the plane, so one turn is enough.
fn eigen(matrix: mat3x3<f32>) -> Eigen {
    var a = matrix;
    var vectors = UNIT;
    for (var i = 0u; i < select(1u, 12u, DIM == 3u); i++) {
        let p = select(0u, 1u, i % 3u == 2u);
        let q = select(2u, 1u, i % 3u == 0u);
        let off = a[p][q];
        if abs(off) < 1.0e-30 {
            continue;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * off);
        var t = 0.5 / theta;
        if abs(theta) < 1.0e8 {
            t = select(-1.0, 1.0, theta >= 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
        }
        let c = 1.0 / sqrt(t * t + 1.0);
        let s = t * c;
        // Columns, then rows.
        let ap = a[p];
        let aq = a[q];
        a[p] = c * ap - s * aq;
        a[q] = s * ap + c * aq;
        for (var k = 0u; k < 3u; k++) {
            let x = a[k][p];
            let y = a[k][q];
            a[k][p] = c * x - s * y;
            a[k][q] = s * x + c * y;
        }
        let vp = vectors[p];
        let vq = vectors[q];
        vectors[p] = c * vp - s * vq;
        vectors[q] = s * vp + c * vq;
    }
    return Eigen(vec3(a[0].x, a[1].y, a[2].z), vectors);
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

fn settle_sand(law: Material, parts: Eigen, memory: f32) -> State {
    let sine = law.extra.x;
    let cohesion = law.extra.y;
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
            return State(compose(min(parts.values, vec3(0.0)), parts.vectors), 1.0);
        }
        case SAND {
            return settle_sand(law, eigen(strain), memory);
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
            let grown = trace(change);
            let volume = memory + grown + memory * grown;
            return State(mat3x3<f32>(), clamp(volume, -0.9, LOOSEST));
        }
    }
}

fn stress(law: Material, strain: mat3x3<f32>, memory: f32, rate: mat3x3<f32>) -> mat3x3<f32> {
    switch law.kind {
        case ELASTIC {
            let volume = 0.5 * log_more(vec3(max(squared_volume(strain), -0.999))).x;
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
            let grown = sum(over) + over.x * over.y + over.y * over.z + over.z * over.x
                + over.x * over.y * over.z;
            let harder = min(exp(-law.extra.z * memory), law.extra.w);
            let all = 2.0 * law.mu * over * (over + 1.0) + law.lambda * grown * (1.0 + grown);
            return compose(all * harder, parts.vectors);
        }
        default {
            let volume = 1.0 + memory;
            let viscosity = law.extra.x;
            let power = law.extra.y;
            let pressure = law.lambda / power
                * exp_less(-power * log_more(vec3(memory))).x;
            return (rate + transpose(rate)) * (viscosity * volume)
                - diagonal(vec3(max(pressure, 0.0) * volume
                    + 2.0 / 3.0 * viscosity * volume * trace(rate)));
        }
    }
}
