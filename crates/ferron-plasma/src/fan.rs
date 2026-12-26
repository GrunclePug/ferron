//! What goes through a face when all five kinds of waves between two states are followed, and not
//! only the fastest ones (HLLD). `slow` is by Miyoshi and Kusano (2005), and `fast` by Mignone,
//! Ugliano and Bodo (2009). The reference for the same in the shaders.

use crate::physics::{Amounts, Law, State, dot};
use crate::real::Real;

/// One side of the fan between its fastest wave and the one where the field turns.
#[derive(Clone, Copy)]
struct Side<R> {
    density: R,
    root: R,
    speed: [R; 2],
    field: [R; 2],
    energy: R,
    work: R,
}

/// For gas that is much slower than light. `ends` are the fastest waves to both sides.
pub fn slow<R: Real>(law: &Law<R>, left: &State<R>, right: &State<R>, ends: [R; 2]) -> Amounts<R> {
    let (zero, one, half) = (R::of(0.0), R::of(1.0), R::of(0.5));
    let small = R::of(1e-4);
    if ends[0] >= zero {
        return law.flow(left);
    }
    if ends[1] <= zero {
        return law.flow(right);
    }
    let states = [left, right];
    let across = left.field[0];
    let all = states.map(|q| q.pressure + half * dot(q.field, q.field));
    let rush: [R; 2] = std::array::from_fn(|s| (ends[s] - states[s].speed[0]) * states[s].density);
    let apart = rush[1] - rush[0];
    let middle = (rush[1] * right.speed[0] - rush[0] * left.speed[0] - all[1] + all[0]) / apart;
    let pressure = (rush[1] * all[0] - rush[0] * all[1]
        + rush[0] * rush[1] * (right.speed[0] - left.speed[0]))
        / apart;
    let amounts = states.map(|q| law.amounts(q));
    let near: [Side<R>; 2] = std::array::from_fn(|s| {
        let (q, end) = (states[s], ends[s]);
        let density = rush[s] / (end - middle);
        let below = rush[s] * (end - middle) - across * across;
        let mut speed = [q.speed[1], q.speed[2]];
        let mut field = [q.field[1], q.field[2]];
        if below.abs() > small * pressure {
            let turn = across * (middle - q.speed[0]) / below;
            let grow = (rush[s] * (end - q.speed[0]) - across * across) / below;
            for k in 0..2 {
                speed[k] = speed[k] - field[k] * turn;
                field[k] *= grow;
            }
        }
        let work = middle * across + speed[0] * field[0] + speed[1] * field[1];
        let energy = ((end - q.speed[0]) * amounts[s][4] - all[s] * q.speed[0]
            + pressure * middle
            + across * (dot(q.speed, q.field) - work))
            / (end - middle);
        Side {
            density,
            root: density.sqrt(),
            speed,
            field,
            energy,
            work,
        }
    });
    let alfven = [
        middle - across.abs() / near[0].root,
        middle + across.abs() / near[1].root,
    ];
    let s = usize::from(middle < zero);
    let q = &near[s];
    let share = q.density / states[s].density;
    let state = |speed: [R; 2], field: [R; 2], energy: R| {
        [
            q.density,
            q.density * middle,
            q.density * speed[0],
            q.density * speed[1],
            energy,
            amounts[s][5] * share,
            field[0],
            field[1],
        ]
    };
    let first = state(q.speed, q.field, q.energy);
    let mut flow = law.flow(states[s]);
    for k in 0..8 {
        flow[k] += ends[s] * (first[k] - amounts[s][k]);
    }
    let inside = alfven[0] < zero && zero < alfven[1];
    if inside && half * across * across > small * pressure {
        let sign = if across > zero { one } else { -one };
        let [l, r] = near;
        let sum = l.root + r.root;
        let speed: [R; 2] = std::array::from_fn(|k| {
            (l.root * l.speed[k] + r.root * r.speed[k] + (r.field[k] - l.field[k]) * sign) / sum
        });
        let field: [R; 2] = std::array::from_fn(|k| {
            (l.root * r.field[k]
                + r.root * l.field[k]
                + l.root * r.root * (r.speed[k] - l.speed[k]) * sign)
                / sum
        });
        let work = middle * across + speed[0] * field[0] + speed[1] * field[1];
        let way = if s == 0 { -sign } else { sign };
        let second = state(speed, field, q.energy + way * q.root * (q.work - work));
        for k in 0..8 {
            flow[k] += alfven[s] * (second[k] - first[k]);
        }
    }
    flow
}

/// Between a fastest wave and the one where the field turns, for a guess of the pressure.
#[derive(Clone, Copy)]
struct Behind<R> {
    speed: [R; 3],
    field: [R; 3],
    enthalpy: R,
    eta: R,
    /// How fast the wave where the field turns goes, and two more numbers that it leaves as they are.
    turn: [R; 3],
}

struct Jumps<R> {
    /// Mass, momentum, energy with that of the mass, entropy, and the field, as they jump.
    r: [[R; 9]; 2],
    ends: [R; 2],
    across: R,
}

impl<R: Real> Jumps<R> {
    fn behind(&self, s: usize, p: R) -> Behind<R> {
        let one = R::of(1.0);
        let (r, end, bx) = (&self.r[s], self.ends[s], self.across);
        let (m, energy) = ([r[1], r[2], r[3]], r[4]);
        let (by, bz) = (r[7], r[8]);
        let slow = one - end * end;
        let a = m[0] - end * energy + p * slow;
        let g = by * by + bz * bz;
        let c = m[1] * by + m[2] * bz;
        let q = bx * bx * slow - a - g;
        let x = bx * (a * end * bx + c) - (a + g) * (end * p + energy);
        let turn = c + bx * (end * m[0] - energy);
        let speed = [
            (bx * (a * bx + end * c) - (a + g) * (p + m[0])) / x,
            (q * m[1] + by * turn) / x,
            (q * m[2] + bz * turn) / x,
        ];
        let away = end - speed[0];
        let field = [bx, (by - bx * speed[1]) / away, (bz - bx * speed[2]) / away];
        let enthalpy = p + (energy - dot(speed, m)) / away;
        let sign = if (bx > R::of(0.0)) == (s == 1) {
            one
        } else {
            -one
        };
        let eta = sign * enthalpy.max(R::of(0.0)).sqrt();
        let below = end * p + energy + bx * eta;
        Behind {
            speed,
            field,
            enthalpy,
            eta,
            turn: [
                (m[0] + p + end * bx * eta) / below,
                (m[1] + by * eta) / below,
                (m[2] + bz * eta) / below,
            ],
        }
    }

    /// The field at the middle times how far the two turning waves are apart, and how much faster
    /// the gas is to its right than to its left.
    fn middle(&self, a: &[Behind<R>; 2]) -> ([R; 3], R, R) {
        let one = R::of(1.0);
        let bx = self.across;
        let apart = a[1].turn[0] - a[0].turn[0];
        let part = |s: usize, k: usize| {
            let q = &a[s];
            q.field[k] * (q.turn[0] - q.speed[0]) + bx * q.speed[k]
        };
        let field = [apart * bx, part(1, 1) - part(0, 1), part(1, 2) - part(0, 2)];
        let y = a.map(|q| (one - dot(q.turn, q.turn)) / (q.eta * apart - dot(q.turn, field)));
        (field, apart, apart * (one - bx * (y[1] - y[0])))
    }
}

/// For gas that is about as fast as light, through a face that moves with `way`. There is nothing
/// if no pressure fits, which happens in few places.
pub fn fast<R: Real>(
    law: &Law<R>,
    left: &State<R>,
    right: &State<R>,
    ends: [R; 2],
    way: R,
) -> Option<Amounts<R>> {
    let (zero, one, half) = (R::of(0.0), R::of(1.0), R::of(0.5));
    let states = [left, right];
    if ends[0] >= way || ends[1] <= way {
        let q = states[usize::from(ends[1] <= way)];
        let (u, f) = (law.amounts(q), law.flow(q));
        return Some(std::array::from_fn(|k| f[k] - way * u[k]));
    }
    let bx = left.field[0];
    // Mass, momentum, all energy, entropy, and the field along all axes.
    let long = |a: &Amounts<R>, b: R| [a[0], a[1], a[2], a[3], a[4] + a[0], a[5], b, a[6], a[7]];
    let u = states.map(|q| long(&law.amounts(q), bx));
    let f = states.map(|q| long(&law.flow(q), zero));
    let jumps = Jumps {
        r: std::array::from_fn(|s| std::array::from_fn(|k| ends[s] * u[s][k] - f[s][k])),
        ends,
        across: bx,
    };
    let apart = ends[1] - ends[0];
    let mean: [R; 9] = std::array::from_fn(|k| (jumps.r[1][k] - jumps.r[0][k]) / apart);
    let flux: [R; 9] = std::array::from_fn(|k| {
        (ends[1] * f[0][k] - ends[0] * f[1][k] + ends[0] * ends[1] * (u[1][k] - u[0][k])) / apart
    });
    // Without a field across the face: a quadratic equation.
    let plain = {
        let b = mean[4] - flux[1];
        let c = mean[1] * flux[4] - flux[1] * mean[4];
        half * (-b + (b * b - R::of(4.0) * c).max(zero).sqrt())
    };
    let flat = bx * bx <= R::of(1e-6) * plain;
    let mut p = plain;
    let mut a = [jumps.behind(0, p), jumps.behind(1, p)];
    if !flat {
        if bx * bx > R::of(0.1) * plain {
            let whole = [
                mean[0],
                mean[1],
                mean[2],
                mean[3],
                mean[4] - mean[0],
                mean[5],
            ];
            let q = law.recover(&whole, [mean[6], mean[7], mean[8]]);
            let gamma2 = one + dot(q.speed, q.speed);
            let time = dot(q.speed, q.field);
            p = q.pressure + half * (dot(q.field, q.field) + time * time) / gamma2;
            a = [jumps.behind(0, p), jumps.behind(1, p)];
        }
        let mut off = jumps.middle(&a).2;
        let mut next = p * R::of(1.025);
        for _ in 0..12 {
            let b = [jumps.behind(0, next), jumps.behind(1, next)];
            let newer = jumps.middle(&b).2;
            let slope = newer - off;
            let change = if slope.abs() > zero {
                newer * (next - p) / slope
            } else {
                zero
            };
            (p, off, a) = (next, newer, b);
            if change.abs() <= R::of(1e-6) * p.abs() {
                break;
            }
            next = p - change;
        }
    }
    let (field, spread, _) = jumps.middle(&a);
    let sound = |q: &Behind<R>| q.enthalpy > p && dot(q.speed, q.speed) < one;
    if !(p > zero && sound(&a[0]) && sound(&a[1])) {
        return None;
    }
    let make = |b: [R; 3], v: [R; 3], mass: R, energy: R, entropy: R| {
        let work = dot(v, b);
        let m: [R; 3] = std::array::from_fn(|k| (energy + p) * v[k] - work * b[k]);
        [mass, m[0], m[1], m[2], energy, entropy, b[0], b[1], b[2]]
    };
    let near: [[R; 9]; 2] = std::array::from_fn(|s| {
        let (q, r) = (&a[s], &jumps.r[s]);
        let away = ends[s] - q.speed[0];
        let energy = (r[4] + p * q.speed[0] - dot(q.speed, q.field) * bx) / away;
        make(q.field, q.speed, r[0] / away, energy, r[5] / away)
    });
    let turns = [a[0].turn[0], a[1].turn[0]];
    let pick = |s: usize, inner: Option<[R; 9]>| {
        let flow: [R; 9] = std::array::from_fn(|k| {
            let mut flow = f[s][k] + ends[s] * (near[s][k] - u[s][k]) - way * near[s][k];
            if let Some(inner) = &inner {
                flow += (turns[s] - way) * (inner[k] - near[s][k]);
            }
            flow
        });
        [
            flow[0],
            flow[1],
            flow[2],
            flow[3],
            flow[4] - flow[0],
            flow[5],
            flow[7],
            flow[8],
        ]
    };
    if flat {
        let contact = half * (a[0].speed[0] + a[1].speed[0]);
        let ok = ends[0] < contact && contact < ends[1];
        return ok.then(|| pick(usize::from(contact < way), None));
    }
    let ordered = ends[0] < turns[0] && turns[0] <= turns[1] && turns[1] < ends[1];
    if !ordered {
        return None;
    }
    if turns[0] >= way {
        return Some(pick(0, None));
    }
    if turns[1] <= way {
        return Some(pick(1, None));
    }
    let field = field.map(|part| part / spread);
    let speeds: [[R; 3]; 2] = std::array::from_fn(|s| {
        let k = a[s].turn;
        let less = (one - dot(k, k)) / (a[s].eta - dot(k, field));
        std::array::from_fn(|i| k[i] - field[i] * less)
    });
    let contact = half * (speeds[0][0] + speeds[1][0]);
    let s = usize::from(contact < way);
    let v = speeds[s];
    let away = turns[s] - v[0];
    let share = (turns[s] - a[s].speed[0]) / away;
    let energy = (turns[s] * near[s][4] - near[s][1] + p * v[0] - dot(v, field) * bx) / away;
    if !(share > zero && dot(v, v) < one) {
        return None;
    }
    let inner = make(field, v, near[s][0] * share, energy, near[s][5] * share);
    Some(pick(s, Some(inner)))
}
