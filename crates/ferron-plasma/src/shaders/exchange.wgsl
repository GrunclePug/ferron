/// What goes through a face that moves with `way`, from the fastest wave to each side (HLL).
fn simple(left: State, right: State, ends: vec2f, way: f32) -> Eight {
    let low = min(ends.x - way, 0.0);
    let high = max(ends.y - way, 0.0);
    let ul = amounts(left);
    let ur = amounts(right);
    let fl = flow_of(left);
    let fr = flow_of(right);
    let part = 1.0 / (high - low);
    let a = high * (fl.a - way * ul.a) - low * (fr.a - way * ur.a) + high * low * (ur.a - ul.a);
    let b = high * (fl.b - way * ul.b) - low * (fr.b - way * ur.b) + high * low * (ur.b - ul.b);
    return Eight(a * part, b * part);
}

/// If most of what the gas weighs is field.
fn is_empty(q: State) -> bool {
    let time = dot(q.speed, q.field);
    let square = (dot(q.field, q.field) + time * time) / (1.0 + dot(q.speed, q.speed));
    return square > q.density + HEAT / (HEAT - 1.0) * q.pressure;
}

/// By their bits, because a compiler may take it for granted that all is a number.
fn is_number(v: vec4f) -> bool {
    return all((bitcast<vec4u>(v) & vec4u(0x7f800000u)) != vec4u(0x7f800000u));
}

fn exchange(left: State, right: State, way: f32) -> Eight {
    let a = waves(left);
    let b = waves(right);
    let ends = vec2f(min(a.x, b.x), max(a.y, b.y));
    if FULL && !(FAST && (is_empty(left) || is_empty(right))) {
        let flow = fan(left, right, ends, way);
        // Where something was divided by nothing, only the simple way has an answer.
        if is_number(flow.a) && is_number(flow.b) {
            return flow;
        }
    }
    return simple(left, right, ends, way);
}
