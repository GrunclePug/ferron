// What there is in a cell, and the gas that follows from it.

@group(0) @binding(2) var<storage, read_write> stock: array<vec2f>;

fn stock_in(slot: u32, index: u32) -> Stock {
    let first = 3u * (slot * COUNT + index);
    return Stock(vec4f(stock[first], stock[first + 1u]), stock[first + 2u]);
}

fn write_stock(slot: u32, index: u32, u: Stock) {
    let first = 3u * (slot * COUNT + index);
    stock[first] = u.a.xy;
    stock[first + 1u] = u.a.zw;
    stock[first + 2u] = u.b;
}

fn stock_of(space: Space, q: State) -> Stock {
    let stood = State(
        q.density,
        q.pressure,
        local(space, 0u, q.speed),
        local(space, 0u, q.field),
    );
    let u = amounts(stood);
    let m = lower(space, 0u, u.a.yzw);
    let energy = space.lapse * u.b.x + space.lag * u.a.x - space.shift * m.x;
    return Stock(vec4f(u.a.x, m), vec2f(energy, u.b.y));
}

/// As much gas with the same pressure that is only as fast as its energy allows.
fn slowed(q: State, mass: f32, energy: f32) -> State {
    var low = 0.0;
    var high = 1.0;
    for (var n = 0; n < 24; n += 1) {
        let share = 0.5 * (low + high);
        if amounts(slower(q, mass, share)).b.x > energy {
            high = share;
        } else {
            low = share;
        }
    }
    return slower(q, mass, low);
}

fn slower(q: State, mass: f32, share: f32) -> State {
    let speed = share * q.speed;
    return State(mass / sqrt(1.0 + dot(speed, speed)), q.pressure, speed, q.field);
}

struct Found {
    gas: State,
    stock: Stock,
}

/// The gas in a cell, and what there is now, where the gas had to be changed.
fn gas_of(space: Space, u: Stock, field: vec3f) -> Found {
    var least = rules.least;
    if CURVED {
        let root = sqrt(space.radius);
        let r = space.radius;
        least /= vec2f(r * root, r * r * root);
    }
    let m = raise(space, u.a.yzw);
    let energy = (u.b.x - space.lag * u.a.x + space.shift * u.a.y) / space.lapse;
    let own = local(space, 0u, field);
    let found = recover(u.a.x, m, energy, u.b.y, own, least);
    var stood = found.gas;
    let slid = dot(stood.speed, stood.speed);
    var limited = u.a.x < least.x || (FAST && (stood.density <= least.x
        || slid >= 0.9999 * rules.fastest * rules.fastest));
    if CURVED {
        let time = dot(stood.speed, own);
        let enough = (dot(own, own) + time * time) / ((1.0 + slid) * rules.magnetic);
        if stood.density < enough {
            stood = bounded(loaded(stood, enough, m), least);
            limited = true;
        }
    }
    // Near an axis the momentum can come out larger than the energy allows. If there were more
    // energy instead, it would grow without an end.
    let sum = amounts(stood).b.x;
    let slow = FAST && sum - energy > 2e-6 * sum;
    if slow {
        stood = slowed(stood, amounts(stood).a.x, energy);
    }
    let q = State(stood.density, stood.pressure, even(space, stood.speed), field);
    let mended = stock_of(space, q);
    var now = u;
    if !found.by_entropy || stood.pressure <= least.y {
        now.b.y = mended.b.y;
    }
    if limited {
        now = mended;
    } else if slow {
        now.a = vec4f(u.a.x, mended.a.yzw);
    } else if abs(sum - energy) > 1e-4 * abs(sum) {
        // Heat that didn't come from the energy.
        now.b.x = mended.b.x;
    }
    return Found(q, now);
}
