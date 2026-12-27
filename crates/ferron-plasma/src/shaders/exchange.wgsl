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

/// By their bits, because a compiler may take it for granted that all is a number.
fn is_number(v: vec4f) -> bool {
    return all((bitcast<vec4u>(v) & vec4u(0x7f800000u)) != vec4u(0x7f800000u));
}

/// If no more goes through than what is on both sides could bring.
fn fits(flow: Eight, l: Eight, r: Eight) -> bool {
    if !FAST {
        return true;
    }
    let most = 10.0 * (l.a.x + l.b.x + r.a.x + r.b.x);
    return is_number(flow.a) && is_number(flow.b)
        && all(abs(flow.a) <= vec4f(most)) && abs(flow.b.x) <= most;
}

fn exchange(left: State, right: State, way: f32) -> Eight {
    let a = waves(left);
    let b = waves(right);
    let ends = vec2f(min(a.x, b.x), max(a.y, b.y));
    if FULL && !is_empty(left) && !is_empty(right) {
        let flow = fan(left, right, ends, way);
        // Where something was divided by almost nothing, only the simple way has an answer.
        if fits(flow, amounts(left), amounts(right)) {
            return flow;
        }
    }
    return simple(left, right, ends, way);
}
