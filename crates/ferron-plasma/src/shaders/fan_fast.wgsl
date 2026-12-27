// All five kinds of waves between two states that are about as fast as light (HLLD, Mignone,
// Ugliano and Bodo 2009), as in `fan.rs`. In few places no pressure fits, and the simple way stays.

/// Mass, momentum, all energy, entropy and the field along all axes, as they jump.
struct Nine {
    mass: f32,
    m: vec3f,
    energy: f32,
    entropy: f32,
    field: vec3f,
}

/// Between a fastest wave and the one where the field turns, for a guess of the pressure.
struct Behind {
    speed: vec3f,
    field: vec3f,
    enthalpy: f32,
    eta: f32,
    turn: vec3f,
}

struct Middle {
    field: vec3f,
    apart: f32,
    off: f32,
}

fn long(e: Eight, b: f32) -> Nine {
    return Nine(e.a.x, e.a.yzw, e.b.x + e.a.x, e.b.y, vec3f(b, e.b.zw));
}

/// `x a + y b`.
fn mixed(x: f32, a: Nine, y: f32, b: Nine) -> Nine {
    return Nine(
        x * a.mass + y * b.mass,
        x * a.m + y * b.m,
        x * a.energy + y * b.energy,
        x * a.entropy + y * b.entropy,
        x * a.field + y * b.field,
    );
}

fn behind(r: Nine, end: f32, bx: f32, right: bool, p: f32) -> Behind {
    let slow = 1.0 - end * end;
    let a = r.m.x - end * r.energy + p * slow;
    let g = dot(r.field.yz, r.field.yz);
    let c = dot(r.m.yz, r.field.yz);
    let q = bx * bx * slow - a - g;
    let x = bx * (a * end * bx + c) - (a + g) * (end * p + r.energy);
    let turn = c + bx * (end * r.m.x - r.energy);
    let speed = vec3f(
        bx * (a * bx + end * c) - (a + g) * (p + r.m.x),
        q * r.m.yz + r.field.yz * turn,
    ) / x;
    let away = end - speed.x;
    let field = vec3f(bx, (r.field.yz - bx * speed.yz) / away);
    let enthalpy = p + (r.energy - dot(speed, r.m)) / away;
    let sign = select(-1.0, 1.0, (bx > 0.0) == right);
    let eta = sign * sqrt(max(enthalpy, 0.0));
    let below = end * p + r.energy + bx * eta;
    let turns = vec3f(r.m.x + p + end * bx * eta, r.m.yz + r.field.yz * eta) / below;
    return Behind(speed, field, enthalpy, eta, turns);
}

fn middle_of(l: Behind, r: Behind, bx: f32) -> Middle {
    let apart = r.turn.x - l.turn.x;
    let field = vec3f(
        apart * bx,
        r.field.yz * (r.turn.x - r.speed.x) + bx * r.speed.yz
            - l.field.yz * (l.turn.x - l.speed.x) - bx * l.speed.yz,
    );
    let yl = (1.0 - dot(l.turn, l.turn)) / (l.eta * apart - dot(l.turn, field));
    let yr = (1.0 - dot(r.turn, r.turn)) / (r.eta * apart - dot(r.turn, field));
    return Middle(field, apart, apart * (1.0 - bx * (yr - yl)));
}

fn make(b: vec3f, v: vec3f, p: f32, mass: f32, energy: f32, entropy: f32) -> Nine {
    return Nine(mass, (energy + p) * v - dot(v, b) * b, energy, entropy, b);
}

fn sound(q: Behind, p: f32) -> bool {
    return q.enthalpy > p && dot(q.speed, q.speed) < 1.0;
}

fn short(n: Nine) -> Eight {
    return Eight(vec4f(n.mass, n.m), vec4f(n.energy - n.mass, n.entropy, n.field.yz));
}

fn fan(left: State, right: State, ends: vec2f, way: f32) -> Eight {
    if ends.x >= way || ends.y <= way {
        var q = left;
        if ends.y <= way {
            q = right;
        }
        let u = amounts(q);
        let f = flow_of(q);
        return Eight(f.a - way * u.a, f.b - way * u.b);
    }
    let bx = left.field.x;
    let ul = long(amounts(left), bx);
    let ur = long(amounts(right), bx);
    let fl = long(flow_of(left), 0.0);
    let fr = long(flow_of(right), 0.0);
    let rl = mixed(ends.x, ul, -1.0, fl);
    let rr = mixed(ends.y, ur, -1.0, fr);
    let part = 1.0 / (ends.y - ends.x);
    let mean = mixed(part, rr, -part, rl);
    // What flows without the waves in between: momentum along x, and energy.
    let both = ends.x * ends.y;
    let push = (ends.y * fl.m.x - ends.x * fr.m.x + both * (ur.m.x - ul.m.x)) * part;
    let carried = (ends.y * fl.energy - ends.x * fr.energy + both * (ur.energy - ul.energy)) * part;
    let half = 0.5 * (mean.energy - push);
    let plain = sqrt(max(half * half - (mean.m.x * carried - push * mean.energy), 0.0)) - half;
    let flat = bx * bx <= 1e-6 * plain;
    var p = plain;
    var l = behind(rl, ends.x, bx, false, p);
    var r = behind(rr, ends.y, bx, true, p);
    if !flat {
        if bx * bx > 0.1 * plain {
            let least = rules.least;
            let q = recover(mean.mass, mean.m, mean.energy - mean.mass, mean.entropy, mean.field, least).gas;
            let gamma2 = 1.0 + dot(q.speed, q.speed);
            let time = dot(q.speed, q.field);
            p = q.pressure + 0.5 * (dot(q.field, q.field) + time * time) / gamma2;
            l = behind(rl, ends.x, bx, false, p);
            r = behind(rr, ends.y, bx, true, p);
        }
        var off = middle_of(l, r, bx).off;
        var next = p * 1.025;
        for (var n = 0; n < 12; n += 1) {
            l = behind(rl, ends.x, bx, false, next);
            r = behind(rr, ends.y, bx, true, next);
            let newer = middle_of(l, r, bx).off;
            let slope = newer - off;
            let change = select(0.0, newer * (next - p) / slope, abs(slope) > 0.0);
            p = next;
            off = newer;
            if abs(change) <= 1e-6 * abs(p) {
                break;
            }
            next = p - change;
        }
    }
    let middle = middle_of(l, r, bx);
    if !(p > 0.0 && sound(l, p) && sound(r, p)) {
        return simple(left, right, ends, way);
    }
    var second = false;
    var contact = 0.0;
    var inner = vec3f(0.0);
    let field = middle.field / middle.apart;
    if flat {
        contact = 0.5 * (l.speed.x + r.speed.x);
        if !(ends.x < contact && contact < ends.y) {
            return simple(left, right, ends, way);
        }
        second = contact < way;
    } else {
        let ordered = ends.x < l.turn.x && l.turn.x <= r.turn.x && r.turn.x < ends.y;
        if !ordered {
            return simple(left, right, ends, way);
        }
        let vl = l.turn - field * ((1.0 - dot(l.turn, l.turn)) / (l.eta - dot(l.turn, field)));
        let vr = r.turn - field * ((1.0 - dot(r.turn, r.turn)) / (r.eta - dot(r.turn, field)));
        contact = 0.5 * (vl.x + vr.x);
        second = contact < way;
        if l.turn.x >= way {
            second = false;
        } else if r.turn.x <= way {
            second = true;
        }
        inner = select(vl, vr, second);
    }
    var a = l;
    var jump = rl;
    var end = ends.x;
    var u = ul;
    var f = fl;
    if second {
        a = r;
        jump = rr;
        end = ends.y;
        u = ur;
        f = fr;
    }
    let away = end - a.speed.x;
    let energy = (jump.energy + p * a.speed.x - dot(a.speed, a.field) * bx) / away;
    let near = make(a.field, a.speed, p, jump.mass / away, energy, jump.entropy / away);
    // `f + end (near - u) - way near`.
    let jumped = mixed(end - way, near, -end, u);
    var flow = short(mixed(1.0, f, 1.0, jumped));
    if !flat && l.turn.x < way && r.turn.x > way {
        let far = a.turn.x - inner.x;
        let share = (a.turn.x - a.speed.x) / far;
        let left_over = a.turn.x * near.energy - near.m.x + p * inner.x - dot(inner, field) * bx;
        if !(share > 0.0 && dot(inner, inner) < 1.0) {
            return simple(left, right, ends, way);
        }
        let deep = make(field, inner, p, near.mass * share, left_over / far, near.entropy * share);
        let more = short(mixed(a.turn.x - way, deep, way - a.turn.x, near));
        flow.a += more.a;
        flow.b += more.b;
    }
    return flow;
}
