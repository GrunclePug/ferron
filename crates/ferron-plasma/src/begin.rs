//! Gas and field at the start, for all cells.

use std::thread;

use crate::PlasmaError;
use crate::physics::State;
use crate::plan::{Border, Plan};
use crate::settings::{Edge, World};

/// A number at a place.
type Height<'a> = &'a (dyn Fn([f64; 3]) -> f64 + Sync);
/// Three numbers at a place.
type Arrow<'a> = &'a (dyn Fn([f64; 3]) -> [f64; 3] + Sync);

/// What gas looks like at the start, and what pulls at it.
///
/// Everything is asked for at places, which are x, y and z from the lower corner of the grid, or the
/// radius, `θ` and `φ` around a hole. There, the parts of speeds are `u^r`, `r u^θ` and
/// `r sin θ u^φ` as seen by somebody who falls in along the time slices, as [`known`](crate::known)
/// gives them.
#[derive(Clone, Copy)]
pub struct Start<'a> {
    gas: &'a (dyn Fn([f64; 3]) -> State + Sync),
    potential: Option<Arrow<'a>>,
    field: [f64; 3],
    fall: Option<Height<'a>>,
    drive: Option<Arrow<'a>>,
}

impl<'a> Start<'a> {
    /// Gas without a field. Along axes with one cell, the field of each state counts, because
    /// nothing else says what it is there.
    #[must_use]
    pub fn new(gas: &'a (dyn Fn([f64; 3]) -> State + Sync)) -> Self {
        Self {
            gas,
            potential: None,
            field: [0.0; 3],
            fall: None,
            drive: None,
        }
    }

    /// Add the field that is the curl of this. So it doesn't begin or end anywhere, whatever the
    /// function is. Around a hole, the parts are the lower ones along `r`, `θ` and `φ`.
    #[must_use]
    pub fn potential(mut self, potential: Arrow<'a>) -> Self {
        self.potential = Some(potential);
        self
    }

    /// Add a field that is the same everywhere. Not around a hole.
    #[must_use]
    pub fn field(mut self, field: [f64; 3]) -> Self {
        self.field = field;
        self
    }

    /// Let gas fall to where this potential is low. Only slow gas can.
    #[must_use]
    pub fn fall(mut self, potential: Height<'a>) -> Self {
        self.fall = Some(potential);
        self
    }

    /// How the ground moves that the field is rooted in, at [`Edge::Rooted`].
    #[must_use]
    pub fn drive(mut self, speed: Arrow<'a>) -> Self {
        self.drive = Some(speed);
        self
    }
}

/// What the start means for the cells.
pub(crate) struct Fill {
    pub prims: Vec<State>,
    /// The potential along the lower edges of a cell, times their length.
    edges: Vec<[f64; 3]>,
    /// Field that isn't the curl of it, through a face.
    even: [f64; 3],
}

/// Work out a value for each place, on several threads.
pub(crate) fn each<T: Send>(
    threads: usize,
    out: &mut [T],
    work: impl Fn(usize) -> Option<T> + Sync,
) {
    let part = out.len().div_ceil(threads.max(1)).max(1);
    let one = |first: usize, out: &mut [T]| {
        for (i, out) in out.iter_mut().enumerate() {
            if let Some(value) = work(first + i) {
                *out = value;
            }
        }
    };
    if threads <= 1 {
        return one(0, out);
    }
    thread::scope(|scope| {
        for (n, out) in out.chunks_mut(part).enumerate() {
            let one = &one;
            scope.spawn(move || one(n * part, out));
        }
    });
}

impl Plan {
    /// The coordinates of the middle of a cell.
    pub(crate) fn middle(&self, at: [i32; 3]) -> [f64; 3] {
        self.coordinates(at.map(|at| f64::from(at) + 0.5))
    }

    /// Work out the start on the processor.
    pub(crate) fn fill(&self, start: &Start<'_>, threads: usize) -> Result<Fill, PlasmaError> {
        let d = self.spacing();
        let flat = !self.curved();
        if !flat && start.field != [0.0; 3] {
            return Err(PlasmaError::Apart(
                "around a hole no field is the same everywhere",
            ));
        }
        if self.settings.fast && start.fall.is_some() {
            return Err(PlasmaError::Apart("only slow gas can fall in a potential"));
        }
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
        let edge = |at: [i32; 3], axis: usize| -> f64 {
            let Some(potential) = start.potential else {
                return 0.0;
            };
            // Where the ends of an axis follow each other, the last edge is the first one again.
            let mut middle = std::array::from_fn(|k| {
                let wraps = self.borders[k][0] == Border::Edge(Edge::Wrap);
                f64::from(if wraps {
                    at[k].rem_euclid(self.cells[k] as i32)
                } else {
                    at[k]
                })
            });
            middle[axis] += 0.5;
            let place = self.coordinates(middle);
            let part = potential(place)[axis];
            let stretch = match (self.settings.world, axis) {
                (World::Hole(_), 0) => place[0],
                (World::Hole(_), 1) => rows[(at[1] + self.pad(1) as i32) as usize].middle[2],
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
        let mut edges = vec![[0.0; 3]; self.len()];
        if start.potential.is_some() {
            each(threads, &mut edges, |index| {
                let at = self.place(index);
                let beyond = !flat && (at[1] < 0 || at[1] > self.cells[1] as i32);
                (!beyond).then(|| std::array::from_fn(|axis| smooth(at, axis)))
            });
        }
        let gas = |at: [i32; 3]| {
            let place = self.middle(at);
            let mut q = (start.gas)(place);
            if !flat {
                // Never less than what the limits allow.
                let r = place[0];
                let root = libm::sqrt(r);
                q.density = q.density.max(self.settings.least[0] / (r * root));
                q.pressure = q.pressure.max(self.settings.least[1] / (r * r * root));
            }
            q
        };
        let mut prims = vec![State::default(); self.len()];
        each(threads, &mut prims, |index| {
            let at = self.place(index);
            let own = merged(at[1]);
            if own == 1 || !self.inside(at) {
                return Some(gas(at));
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
            Some(sum)
        });
        for (index, q) in prims.iter().enumerate() {
            let at = self.place(index);
            let parts = q.speed.iter().chain(&q.field);
            let ok = q.density > 0.0 && q.pressure > 0.0 && q.density + q.pressure < f64::MAX;
            if self.inside(at) && !(ok && parts.copied().all(f64::is_finite)) {
                return Err(PlasmaError::Start {
                    at: self.middle(at),
                    density: q.density,
                    pressure: q.pressure,
                });
            }
        }
        Ok(Fill {
            prims,
            edges,
            even: std::array::from_fn(|k| start.field[k] * d[(k + 1) % 3] * d[(k + 2) % 3]),
        })
    }

    /// The field through the lower faces of each cell. `snap` rounds each part that others share, so
    /// that the sum over a cell stays 0.
    pub(crate) fn faces<T>(&self, fill: &Fill, snap: impl Fn(f64) -> T) -> Vec<[T; 3]>
    where
        T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
    {
        let d = self.spacing();
        let flat = !self.curved();
        let padded = self.padded().map(|cells| cells as i32);
        (0..self.len())
            .map(|index| {
                let at = self.place(index);
                std::array::from_fn(|k| {
                    let [a, b] = [(k + 1) % 3, (k + 2) % 3];
                    if flat && self.cells[k] == 1 {
                        let field = fill.prims[index].field[k] * d[a] * d[b];
                        return snap(field + fill.even[k]);
                    }
                    let mut sum = snap(fill.even[k]);
                    let beyond = !flat && (at[1] < 0 || at[1] >= self.cells[1] as i32 + 1);
                    if beyond || (!flat && k != 1 && at[1] >= self.cells[1] as i32) {
                        return T::default();
                    }
                    let edge = |axis: usize, way: usize| {
                        let mut next = at;
                        next[way] += 1;
                        // The outermost faces are never used.
                        let last = next[way] + self.pad(way) as i32 >= padded[way];
                        let next = if last { index } else { self.index(next) };
                        snap(fill.edges[next][axis]) - snap(fill.edges[index][axis])
                    };
                    if self.cells[a] > 1 {
                        sum = sum + edge(b, a);
                    }
                    if self.cells[b] > 1 {
                        sum = sum - edge(a, b);
                    }
                    sum
                })
            })
            .collect()
    }

    /// The potential that things fall in, for each cell.
    pub(crate) fn fall(&self, start: &Start<'_>) -> Option<Vec<f64>> {
        let fall = start.fall?;
        let cells = 0..self.len();
        Some(
            cells
                .map(|index| fall(self.middle(self.place(index))))
                .collect(),
        )
    }

    /// How the ground moves, for the first layer of cells along the axis with rooted ends.
    pub(crate) fn drive(&self, start: &Start<'_>) -> Option<Vec<[f64; 3]>> {
        let drive = start.drive?;
        let rooted = Border::Edge(Edge::Rooted);
        let axis = (0..3).find(|axis| self.borders[*axis].contains(&rooted))?;
        let [a, b] = [(axis + 1) % 3, (axis + 2) % 3];
        let [wide, deep] = [a, b].map(|k| self.cells[k] as i32);
        let places = (0..deep).flat_map(|j| (0..wide).map(move |i| (i, j)));
        let speeds = places.map(|(i, j)| {
            let mut at = [0.0; 3];
            at[a] = f64::from(i) + 0.5;
            at[b] = f64::from(j) + 0.5;
            drive(self.coordinates(at))
        });
        Some(speeds.collect())
    }
}
