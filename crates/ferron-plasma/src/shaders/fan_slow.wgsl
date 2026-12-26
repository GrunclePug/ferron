// All five kinds of waves between two states (HLLD, Miyoshi and Kusano 2005), as in `fan.rs`.

struct Side {
    density: f32,
    root: f32,
    speed: vec2f,
    field: vec2f,
    energy: f32,
    work: f32,
}

fn side_of(q: State, u: Eight, end: f32, rush: f32, all: f32, middle: f32, pressure: f32) -> Side {
    let across = q.field.x;
    let density = rush / (end - middle);
    let below = rush * (end - middle) - across * across;
    var speed = q.speed.yz;
    var field = q.field.yz;
    if abs(below) > 1e-4 * pressure {
        speed -= field * (across * (middle - q.speed.x) / below);
        field *= (rush * (end - q.speed.x) - across * across) / below;
    }
    let work = middle * across + dot(speed, field);
    let energy = ((end - q.speed.x) * u.b.x - all * q.speed.x + pressure * middle
        + across * (dot(q.speed, q.field) - work)) / (end - middle);
    return Side(density, sqrt(density), speed, field, energy, work);
}

fn beside(q: Side, middle: f32, entropy: f32, speed: vec2f, field: vec2f, energy: f32) -> Eight {
    return Eight(
        vec4f(q.density, q.density * vec3f(middle, speed)),
        vec4f(energy, entropy, field),
    );
}

fn fan(left: State, right: State, ends: vec2f, way: f32) -> Eight {
    if ends.x >= 0.0 {
        return flow_of(left);
    }
    if ends.y <= 0.0 {
        return flow_of(right);
    }
    let across = left.field.x;
    let all = vec2f(
        left.pressure + 0.5 * dot(left.field, left.field),
        right.pressure + 0.5 * dot(right.field, right.field),
    );
    let v = vec2f(left.speed.x, right.speed.x);
    let rush = (ends - v) * vec2f(left.density, right.density);
    let apart = rush.y - rush.x;
    let middle = (rush.y * v.y - rush.x * v.x - all.y + all.x) / apart;
    let pressure = (rush.y * all.x - rush.x * all.y + rush.x * rush.y * (v.y - v.x)) / apart;
    let ul = amounts(left);
    let ur = amounts(right);
    let l = side_of(left, ul, ends.x, rush.x, all.x, middle, pressure);
    let r = side_of(right, ur, ends.y, rush.y, all.y, middle, pressure);
    let first = middle >= 0.0;
    var q = r;
    var u = ur;
    var state = right;
    var end = ends.y;
    var turn = middle + abs(across) / r.root;
    if first {
        q = l;
        u = ul;
        state = left;
        end = ends.x;
        turn = middle - abs(across) / l.root;
    }
    let entropy = u.b.y * (q.density / state.density);
    let near = beside(q, middle, entropy, q.speed, q.field, q.energy);
    var f = flow_of(state);
    f.a += end * (near.a - u.a);
    f.b += end * (near.b - u.b);
    let inside = select(turn > 0.0, turn < 0.0, first);
    if inside && 0.5 * across * across > 1e-4 * pressure {
        let sign = select(-1.0, 1.0, across > 0.0);
        let sum = l.root + r.root;
        let speed = (l.root * l.speed + r.root * r.speed + (r.field - l.field) * sign) / sum;
        let field = (l.root * r.field + r.root * l.field
            + l.root * r.root * (r.speed - l.speed) * sign) / sum;
        let work = middle * across + dot(speed, field);
        let change = select(sign, -sign, first) * q.root * (q.work - work);
        let far = beside(q, middle, entropy, speed, field, q.energy + change);
        f.a += turn * (far.a - near.a);
        f.b += turn * (far.b - near.b);
    }
    return f;
}
