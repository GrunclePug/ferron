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

fn exchange(left: State, right: State, way: f32) -> Eight {
    let a = waves(left);
    let b = waves(right);
    let ends = vec2f(min(a.x, b.x), max(a.y, b.y));
    if FULL {
        return fan(left, right, ends, way);
    }
    return simple(left, right, ends, way);
}
