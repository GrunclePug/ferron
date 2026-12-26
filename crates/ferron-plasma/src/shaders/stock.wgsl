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
    var stood = recover(u.a.x, m, energy, u.b.y, own, least);
    let slid = dot(stood.speed, stood.speed);
    var limited = u.a.x < least.x || (FAST && slid >= 0.9999 * rules.fastest * rules.fastest);
    if CURVED {
        let time = dot(stood.speed, own);
        let square = (dot(own, own) + time * time) / (1.0 + slid);
        let enough = square / rules.magnetic;
        if stood.density < enough || stood.density <= least.x {
            stood.density = max(stood.density, enough);
            limited = true;
        }
    }
    let q = State(stood.density, stood.pressure, even(space, stood.speed), field);
    let mended = stock_of(space, q);
    var now = u;
    now.b.y = mended.b.y;
    if limited {
        now = mended;
    } else {
        // Heat that didn't come from the energy.
        let sum = amounts(stood).b.x;
        if abs(sum - energy) > 1e-4 * abs(sum) {
            now.b.x = mended.b.x;
        }
    }
    return Found(q, now);
}
