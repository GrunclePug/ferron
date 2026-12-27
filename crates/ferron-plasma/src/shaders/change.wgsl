// What there is in each cell after a part of a step, and the gas that follows from it.

@group(0) @binding(3) var<storage, read> faces: array<i32>;
@group(0) @binding(4) var<storage, read> flows: array<vec4f>;
@group(0) @binding(7) var<storage, read> clock: Clock;
@group(0) @binding(8) var<storage, read> fall: array<f32>;

/// What grows by itself: by motion on curved lines, by falling, and by turning.
fn grown(at: vec3i, index: u32, q: State, space: Space) -> Stock {
    var m = vec3f(0.0);
    var energy = 0.0;
    if FALLS {
        for (var axis = 0u; axis < 3u; axis += 1u) {
            if CELLS[axis] == 1 {
                continue;
            }
            let above = index_of(at + unit(axis));
            let below = index_of(at - unit(axis));
            let rise = vec2f(fall[index] - fall[below], fall[above] - fall[index]);
            m[axis] -= 0.5 * q.density * (rise.x + rise.y) / SPACING[axis];
            // As much work as the mass that really goes through the faces needs.
            let next = index_of(round_again(at + unit(axis)));
            let through = vec2f(flows[6u * index + 2u * axis].x, flows[6u * next + 2u * axis].x);
            energy -= 0.5 * dot(through, rise) / SPACING[axis];
        }
    }
    if TURNS {
        // Along the radius, along the axis, and against the way that the disk turns.
        let spin = rules.turning.x;
        let shear = rules.turning.y;
        m.x -= 2.0 * spin * q.density * q.speed.z;
        m.z += (2.0 - shear) * spin * q.density * q.speed.x;
        energy += shear * spin
            * (q.field.x * q.field.z - q.density * q.speed.x * q.speed.z);
    }
    if CURVED {
        let stood = State(
            q.density,
            q.pressure,
            local(space, 0u, q.speed),
            local(space, 0u, q.field),
        );
        let gamma = sqrt(1.0 + dot(stood.speed, stood.speed));
        let time = dot(stood.speed, stood.field);
        let square = (dot(stood.field, stood.field) + time * time) / (gamma * gamma);
        let heavy = q.density + HEAT / LESS * q.pressure + square;
        let all = q.pressure + 0.5 * square;
        let u = q.speed;
        let b = (q.field + time * u) / gamma;
        let own = amounts(stood);
        let whole = own.b.x + own.a.x + all;
        let radial = lower(space, 0u, own.a.yzw).x;
        let r = space.radius;
        let s = space.sin;
        let c = space.cos;
        let push = vec4f(
            heavy * u.x * u.x - b.x * b.x,
            2.0 * (heavy * u.x * u.z - b.x * b.z),
            heavy * u.y * u.y - b.y * b.y,
            heavy * u.z * u.z - b.z * b.z,
        );
        // How the metric changes, as `slopes` in `hole.rs`.
        let a2 = SPIN * SPIN;
        let r2 = r * r;
        let sigma = space.spacetime;
        let pull = 2.0 * r / sigma;
        let more = 1.0 + pull;
        let along_r = 2.0 * (a2 * c * c - r2) / (sigma * sigma);
        let along_t = 4.0 * a2 * r * c * s / (sigma * sigma);
        let cube = space.lapse * space.lapse * space.lapse;
        let slope_r = vec4f(
            along_r,
            -SPIN * s * along_r / r,
            2.0 / r,
            (2.0 * r + a2 * s * s * along_r) / r2,
        );
        let slope_t = vec4f(
            along_t,
            -SPIN * (2.0 * c * more + s * along_t) / r,
            -2.0 * a2 * c * s / r2,
            (2.0 * c / s * (r2 + a2 + pull * a2 * s * s) + 2.0 * pull * a2 * s * c
                + a2 * s * s * along_t) / r2,
        );
        let half = 0.5 * space.lapse;
        let part = whole * 0.5 * cube + radial * cube * space.lapse;
        let volume = space.volume * s * r * space.grow;
        let out = space_on(at + vec3i(1, 0, 0), 0u);
        let into = space_on(at, 0u);
        let wider = (out.spacetime * out.sin - into.spacetime * into.sin) * space.grow / SPACING.x;
        let below = space_on(at + vec3i(0, 1, 0), 1u);
        let above = space_on(at, 1u);
        let lower_area = below.spacetime * below.sin * r;
        let deeper = (lower_area - above.spacetime * above.sin * r) / SPACING.y;
        m.x += part * along_r + half * dot(push, slope_r) + all * wider / volume;
        m.y += (part * along_t + half * dot(push, slope_t) + all * deeper / volume) / r;
    }
    return Stock(vec4f(0.0, m), vec2f(energy, 0.0));
}

@compute @workgroup_size(64)
fn change(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if !is_inside(at) {
        return;
    }
    let index = index_of(at);
    let space = space_in(at);
    let q = gas_in(index);
    let own = grown(at, index, q, space);
    var out = Stock(vec4f(0.0), vec2f(0.0));
    for (var axis = 0u; axis < 3u; axis += 1u) {
        if CELLS[axis] == 1 {
            continue;
        }
        let here = 6u * index + 2u * axis;
        let next = 6u * index_of(round_again(at + unit(axis))) + 2u * axis;
        out.a += (flows[next] - flows[here]) / SPACING[axis];
        out.b += (flows[next + 1u].xy - flows[here + 1u].xy) / SPACING[axis];
    }
    if CURVED {
        let volume = space.volume * space.sin * space.radius * space.grow;
        out.a /= volume * vec4f(1.0, 1.0, space.radius, space.radius * space.sin);
        out.b /= volume;
    }
    let step = GO * clock.step;
    var u = stock_in(0u, index);
    if MIX > 0.0 {
        // This way, what doesn't change stays the same to the last digit.
        let before = stock_in(1u, index);
        u.a += MIX * (before.a - u.a);
        u.b += MIX * (before.b - u.b);
    }
    u.a += step * (own.a - out.a);
    u.b += step * (own.b - out.b);
    let found = gas_of(space, u, field_in(TO, at, space));
    write_gas(index, found.gas);
    write_stock(TO, index, found.stock);
}
