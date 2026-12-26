//! Gas and field at the start, for all cells.

use crate::physics::State;
use crate::plain::Begin;
use crate::plan::{Plan, World};

/// What is in each cell, and what goes through the lower faces of each.
pub(crate) struct Start {
    pub prims: Vec<State<f64>>,
    pub faces: Vec<[f64; 3]>,
}

impl Plan {
    /// Work out the start on the processor. The field comes from the electric field along edges that
    /// would have made it, so none of it begins or ends anywhere.
    pub(crate) fn begin(&self, begin: &Begin<'_>) -> Start {
        let d = self.spacing();
        let count = self.len();
        let flat = !self.curved();
        let rows = self.rows();
        let merged = |j: i32| {
            let inside = j >= 0 && j < self.cells[1] as i32;
            if inside {
                rows[(j + self.pad(1) as i32) as usize].merged as i32
            } else {
                1
            }
        };
        let around = self.cells[2] as i32;
        // The potential along the lower edges of a cell, times their length.
        let edge = |at: [i32; 3], axis: usize| -> f64 {
            let mut middle = at.map(f64::from);
            middle[axis] += 0.5;
            let place = self.coordinates(middle);
            let part = (begin.potential)(place)[axis];
            let stretch = match (self.world, axis) {
                (World::Hole { .. }, 0) => place[0],
                (World::Hole { .. }, 1) => rows[(at[1] + self.pad(1) as i32) as usize].middle[2],
                _ => 1.0,
            };
            part * stretch * d[axis]
        };
        // Those next to the axis are as even as the cells there.
        let smooth = |at: [i32; 3], axis: usize| -> f64 {
            if flat || around == 1 {
                return edge(at, axis);
            }
            let (own, face) = (merged(at[1]), merged(at[1]).max(merged(at[1] - 1)));
            let mean = |first: i32, count: i32| {
                let sum: f64 = (first..first + count)
                    .map(|k| edge([at[0], at[1], k], axis))
                    .sum();
                sum / f64::from(count)
            };
            let between = |count: i32| {
                let first = at[2].div_euclid(count) * count;
                let share = f64::from(at[2] - first) / f64::from(count);
                edge([at[0], at[1], first], axis) * (1.0 - share)
                    + edge([at[0], at[1], first + count], axis) * share
            };
            let pole = at[1] == 0 || at[1] == self.cells[1] as i32;
            match axis {
                0 if pole => mean(0, around),
                0 => between(face),
                1 => between(own),
                _ if pole => 0.0,
                _ => mean(at[2].div_euclid(face) * face, face),
            }
        };
        let faces = (0..count)
            .map(|index| {
                let at = self.place(index);
                std::array::from_fn(|k| {
                    let [a, b] = [(k + 1) % 3, (k + 2) % 3];
                    let ahead = |axis: usize| {
                        let mut next = at;
                        next[axis] += 1;
                        next
                    };
                    let area = d[a] * d[b];
                    let mut sum = if self.cells[k] > 1 {
                        if flat { begin.field[k] * area } else { 0.0 }
                    } else if flat {
                        let middle = at.map(|at| f64::from(at) + 0.5);
                        (begin.gas)(self.coordinates(middle)).field[k] * area
                    } else {
                        0.0
                    };
                    let beyond = !flat && (at[1] < 0 || at[1] >= self.cells[1] as i32 + 1);
                    if beyond || (!flat && k != 1 && at[1] >= self.cells[1] as i32) {
                        return 0.0;
                    }
                    if flat && self.cells[k] == 1 {
                        return sum;
                    }
                    if self.cells[a] > 1 {
                        sum += smooth(ahead(a), b) - smooth(at, b);
                    }
                    if self.cells[b] > 1 {
                        sum -= smooth(ahead(b), a) - smooth(at, a);
                    }
                    sum
                })
            })
            .collect();
        let gas = |at: [i32; 3]| {
            let place = self.coordinates(at.map(|at| f64::from(at) + 0.5));
            let mut q = (begin.gas)(place);
            if flat && !self.fast {
                return q;
            }
            // Never less than what the limits allow.
            let r = if flat { 1.0 } else { place[0] };
            let root = libm::sqrt(r);
            q.density = q.density.max(self.least[0] / (r * root).max(1.0));
            q.pressure = q.pressure.max(self.least[1] / (r * r * root).max(1.0));
            q
        };
        let prims = (0..count)
            .map(|index| {
                let at = self.place(index);
                let own = merged(at[1]);
                if own == 1 || !self.inside(at) {
                    return gas(at);
                }
                let first = at[2].div_euclid(own) * own;
                let mut sum = State::<f64>::default();
                for k in first..first + own {
                    let q = gas([at[0], at[1], k]);
                    let share = 1.0 / f64::from(own);
                    sum.density += q.density * share;
                    sum.pressure += q.pressure * share;
                    for axis in 0..3 {
                        sum.speed[axis] += q.speed[axis] * share;
                    }
                }
                sum
            })
            .collect();
        Start { prims, faces }
    }
}
