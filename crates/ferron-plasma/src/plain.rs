//! The plain version: the same steps as on the graphics card, one cell after the other on the
//! processor, in `f64` or in `f32`.

use std::thread;

use crate::hole::Space;
use crate::physics::{Law, State, dot};
use crate::plan::{Border, Plan, Radius, Row, World};
use crate::real::Real;
use crate::settings::{Corners, Edge, Slopes};

/// What there is in a cell: mass, momentum, energy and entropy.
type Stock<R> = [R; 6];
/// What goes through a face, and the electric field on it along the two axes after the one across.
type Flow<R> = [R; 8];

/// What gas looks like at the start.
pub(crate) struct Begin<'a> {
    /// In the middle of a cell. The field counts along axes with one cell.
    pub gas: &'a dyn Fn([f64; 3]) -> State<f64>,
    /// Whose curl is the field, at a place, as lower parts in the coordinates.
    pub potential: &'a dyn Fn([f64; 3]) -> [f64; 3],
    /// A field that is the same everywhere, in flat space.
    pub field: [f64; 3],
}

/// A run on the processor.
pub(crate) struct Plain<R> {
    pub plan: Plan,
    law: Law<R>,
    radii: Vec<Radius>,
    rows: Vec<Row>,
    pub prims: Vec<State<R>>,
    /// At the start of a step, and within it.
    pub stock: [Vec<Stock<R>>; 2],
    /// Field through the lower faces of each cell, times their area.
    pub faces: [Vec<[R; 3]>; 2],
    pub flows: Vec<[Flow<R>; 3]>,
    /// Electric field along the lower edges of each cell, times their length and the time.
    pub edges: Vec<[R; 3]>,
    /// The potential that things fall in, for each cell.
    pub fall: Option<Vec<R>>,
    /// How the ground moves that the field is rooted in, for the cells of the grid below an edge.
    pub drive: Option<Vec<[R; 3]>>,
    pub time: f64,
    pub step: f64,
    threads: usize,
}

/// `θ` of a cell or its face, times one along the others.
fn unit(axis: usize) -> [i32; 3] {
    std::array::from_fn(|k| i32::from(k == axis))
}

fn plus(at: [i32; 3], by: [i32; 3], times: i32) -> [i32; 3] {
    std::array::from_fn(|k| at[k] + times * by[k])
}

/// Work out a value for each place, on several threads.
fn each<T: Send>(threads: usize, out: &mut [T], work: impl Fn(usize) -> Option<T> + Sync) {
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

impl<R: Real> Plain<R> {
    pub fn new(plan: Plan, begin: &Begin<'_>, threads: usize) -> Self {
        let count = plan.len();
        let law = Law {
            heat_ratio: R::of(plan.heat_ratio),
            fast: plan.fast,
            least: plan.least.map(R::of),
            trust: R::of(plan.trust),
            fastest: R::of(plan.fastest),
        };
        let mut own = Self {
            law,
            radii: plan.radii(),
            rows: plan.rows(),
            prims: vec![State::default(); count],
            stock: [vec![[R::of(0.0); 6]; count], vec![[R::of(0.0); 6]; count]],
            faces: [vec![[R::of(0.0); 3]; count], vec![[R::of(0.0); 3]; count]],
            flows: vec![[[R::of(0.0); 8]; 3]; count],
            edges: vec![[R::of(0.0); 3]; count],
            fall: None,
            drive: None,
            time: 0.0,
            step: 0.0,
            threads,
            plan,
        };
        let start = own.plan.begin(begin);
        own.faces[0] = start.faces.iter().map(|face| face.map(R::of)).collect();
        own.prims = start
            .prims
            .iter()
            .map(|q| State {
                density: R::of(q.density),
                pressure: R::of(q.pressure),
                speed: q.speed.map(R::of),
                field: q.field.map(R::of),
            })
            .collect();
        own.settle();
        own
    }

    /// Let things fall in a potential, which is given for a place.
    pub fn fall_in(&mut self, potential: &dyn Fn([f64; 3]) -> f64) {
        let plan = &self.plan;
        let fall = (0..plan.len()).map(|index| {
            let at = plan.place(index).map(|at| f64::from(at) + 0.5);
            R::of(potential(plan.coordinates(at)))
        });
        self.fall = Some(fall.collect());
    }

    /// Take the gas and the faces as they are, and find the rest.
    fn settle(&mut self) {
        let count = self.plan.len();
        let mut prims = std::mem::take(&mut self.prims);
        for (index, q) in prims.iter_mut().enumerate() {
            let at = self.plan.place(index);
            if self.plan.inside(at) {
                q.field = self.field_in(0, at);
            }
        }
        self.prims = prims;
        self.stock[0] = (0..count)
            .map(|index| {
                let at = self.plan.place(index);
                if !self.plan.inside(at) {
                    return [R::of(0.0); 6];
                }
                self.stock_of(&self.space(at), &self.prims[index])
            })
            .collect();
        self.borders(0);
    }

    /// Space in the middle of a cell.
    fn space(&self, at: [i32; 3]) -> Space<R> {
        self.space_at(at, None)
    }

    /// The same, or on the lower face across an axis.
    fn space_at(&self, at: [i32; 3], face: Option<usize>) -> Space<R> {
        if !self.plan.curved() {
            return Space::flat();
        }
        let radius = &self.radii[(at[0] + self.plan.pad(0) as i32) as usize];
        let row = &self.rows[(at[1] + self.plan.pad(1) as i32) as usize];
        let r = if face == Some(0) {
            radius.face
        } else {
            radius.middle
        };
        let [sin, cos, _] = if face == Some(1) {
            row.face
        } else {
            row.middle
        };
        Space::new(R::of(self.plan.spin()), R::of(r), R::of(sin), R::of(cos))
    }

    /// How fast `θ` grows with the cells, in the middle or at the lower face.
    fn grow(&self, at: [i32; 3], face: bool) -> R {
        let row = &self.rows[(at[1] + self.plan.pad(1) as i32) as usize];
        R::of(if face { row.face[2] } else { row.middle[2] })
    }

    fn merged(&self, j: i32) -> i32 {
        self.rows[(j + self.plan.pad(1) as i32) as usize].merged as i32
    }

    fn spacing(&self) -> [R; 3] {
        self.plan.spacing().map(R::of)
    }

    /// What there is in each unit of volume. Momentum is in lower even parts.
    fn stock_of(&self, space: &Space<R>, q: &State<R>) -> Stock<R> {
        let u = self.law.amounts(&space.stand(0, q));
        let [x, y, z] = space.lower(0, [u[1], u[2], u[3]]);
        let energy = space.lapse * u[4] + space.lag * u[0] - space.shift * x;
        [u[0], x, y, z, energy, u[5]]
    }

    /// The other way. Also says what there is now, where the gas had to be changed.
    fn gas_of(&self, space: &Space<R>, u: &Stock<R>, field: [R; 3]) -> (State<R>, Stock<R>) {
        let mut law = self.law;
        let mut heaviest = None;
        if self.plan.curved() {
            let r = space.radius;
            let root = r.sqrt();
            law.least = [law.least[0] / (r * root), law.least[1] / (r * r * root)];
            heaviest = Some(R::of(self.plan.magnetic));
        }
        let m = space.raise([u[1], u[2], u[3]]);
        let energy = (u[4] - space.lag * u[0] + space.shift * u[1]) / space.lapse;
        let local = space.local(0, field);
        let mut stood = law.recover(&[u[0], m[0], m[1], m[2], energy, u[5]], local);
        let before = stood;
        stood = law.bounded(stood);
        if let Some(most) = heaviest {
            let time = dot(stood.speed, local);
            let square =
                (dot(local, local) + time * time) / (R::of(1.0) + dot(stood.speed, stood.speed));
            stood.density = stood.density.max(square / most);
        }
        let q = State {
            density: stood.density,
            pressure: stood.pressure,
            speed: space.even(stood.speed),
            field,
        };
        let mut now = *u;
        let mended = self.stock_of(space, &q);
        now[5] = mended[5];
        let limited = stood.density > before.density.max(u[0] * R::of(1e-30))
            && stood.density != before.density
            || u[0] < law.least[0]
            || stood.speed != before.speed;
        if limited {
            now = mended;
        } else {
            // Heat that didn't come from the energy.
            let sum = law.amounts(&stood)[4];
            if (sum - energy).abs() > R::of(1e-4) * sum.abs() {
                now[4] = mended[4];
            }
        }
        (q, now)
    }

    /// The field in the middle of a cell, from its faces.
    fn field_in(&self, slot: usize, at: [i32; 3]) -> [R; 3] {
        let plan = &self.plan;
        let half = R::of(0.5);
        let d = self.spacing();
        let faces = &self.faces[slot];
        let through = |at: [i32; 3], axis: usize| faces[plan.index(at)][axis];
        let ends = |axis: usize| {
            if plan.cells[axis] == 1 {
                let one = through(at, axis);
                return [one, one];
            }
            if axis == 2 {
                let merged = self.merged(at[1]);
                let first = at[2].div_euclid(merged) * merged;
                let end = |k| through([at[0], at[1], k], 2);
                return [end(first), end(first + merged)];
            }
            [through(at, axis), through(plus(at, unit(axis), 1), axis)]
        };
        let mean = |axis: usize| {
            let [a, b] = ends(axis);
            half * (a + b) / (d[(axis + 1) % 3] * d[(axis + 2) % 3])
        };
        if !plan.curved() {
            return [mean(0), mean(1), mean(2)];
        }
        let space = self.space(at);
        let grow = self.grow(at, false);
        let south = |j: i32| self.south_face(slot, [at[0], j, at[2]]);
        [
            mean(0) / (space.volume * space.sin * grow),
            half * (south(at[1]) + south(at[1] + 1)),
            mean(2) / (space.volume * grow),
        ]
    }

    /// The field across the lower face along `θ`, around a hole. On the axis, where the face has no
    /// area, it is what both sides agree on.
    fn south_face(&self, slot: usize, at: [i32; 3]) -> R {
        let d = self.spacing();
        let plain = |at: [i32; 3]| {
            let space = self.space_at(at, Some(1));
            self.faces[slot][self.plan.index(at)][1] / (space.volume * space.sin * d[0] * d[2])
        };
        let [_, rows, around] = self.plan.cells.map(|cells| cells as i32);
        let near = match at[1] {
            0 => 1,
            j if j == rows => rows - 1,
            _ => return plain(at),
        };
        let across = (at[2] + around / 2).rem_euclid(around);
        R::of(0.5) * (plain([at[0], near, at[2]]) - plain([at[0], near, across]))
    }

    /// Fill the cells around the grid, one axis after the other.
    fn borders(&mut self, slot: usize) {
        for axis in 0..3 {
            if self.plan.cells[axis] == 1 {
                continue;
            }
            let count = self.plan.cells[axis] as i32;
            for index in 0..self.plan.len() {
                let at = self.plan.place(index);
                // Those along later axes come later, but for the last faces, which have been moved.
                let later = (axis + 1..3).any(|k| {
                    let one = i32::from(self.plan.cells[k] > 1);
                    at[k] < 0 || at[k] > self.plan.cells[k] as i32 - 1 + one
                });
                if later {
                    continue;
                }
                if at[axis] < 0 || at[axis] >= count {
                    self.border(slot, axis, at);
                }
            }
        }
    }

    fn border(&mut self, slot: usize, axis: usize, at: [i32; 3]) {
        let plan = &self.plan;
        let count = plan.cells[axis] as i32;
        let upper = usize::from(at[axis] >= count);
        let kind = plan.borders[axis][upper];
        let own = plan.index(at);
        // Which cell of the grid it is like, and which face.
        let mirrored = if upper == 0 {
            -1 - at[axis]
        } else {
            2 * count - 1 - at[axis]
        };
        let end = if upper == 0 { 0 } else { count - 1 };
        let mut from = at;
        let (one, zero) = (R::of(1.0), R::of(0.0));
        let mut signs = [one; 3];
        from[axis] = match kind {
            Border::Edge(Edge::Wrap) => at[axis].rem_euclid(count),
            Border::Edge(Edge::Wall | Edge::Rooted) => {
                signs[axis] = -one;
                mirrored
            }
            Border::Axis => {
                signs = [one, -one, -one];
                mirrored
            }
            _ => end,
        };
        if kind == Border::Axis {
            let around = plan.cells[2] as i32;
            from[2] = (at[2] + around / 2).rem_euclid(around);
        }
        let held = kind == Border::Edge(Edge::Held);
        let source = plan.index(from);
        // Faces along the edge are those of the same cell. Those across it are one further.
        let mut across = from;
        if mirrored == from[axis] && !matches!(kind, Border::Edge(Edge::Wrap)) {
            across[axis] += 1;
        }
        let mut faces = self.faces[slot][own];
        if !held {
            let copied = self.faces[slot][source];
            for (k, face) in faces.iter_mut().enumerate() {
                if k != axis {
                    let rooted = kind == Border::Edge(Edge::Rooted);
                    *face = if rooted {
                        // The field goes on as it is.
                        copied[k]
                    } else {
                        signs[k] * copied[k]
                    };
                }
            }
        }
        // The face at the upper edge belongs to the grid.
        if at[axis] != count {
            faces[axis] = match kind {
                Border::Edge(Edge::Wrap) => self.faces[slot][source][axis],
                Border::Edge(Edge::Held) => faces[axis],
                Border::Edge(Edge::Wall) => -self.faces[slot][plan.index(across)][axis],
                Border::Axis => zero,
                _ => {
                    let mut edge = at;
                    edge[axis] = if upper == 0 { 0 } else { count };
                    self.faces[slot][plan.index(edge)][axis]
                }
            };
        }
        self.faces[slot][own] = faces;
        if held {
            return;
        }
        let near = self.prims[source];
        let mut q = near;
        for k in 0..3 {
            q.speed[k] = near.speed[k] * signs[k];
            q.field[k] = near.field[k] * signs[k];
        }
        match kind {
            Border::Edge(Edge::Rooted) => {
                // The field goes on, and at the edge the gas moves with the ground.
                q.field = near.field;
                let drive = self.drive_at(axis, at);
                for k in 0..3 {
                    q.speed[k] = if k == axis {
                        -near.speed[k]
                    } else {
                        drive[k] + drive[k] - near.speed[k]
                    };
                }
                if let Some(fall) = &self.fall {
                    let warm = near.pressure / near.density;
                    let less = (fall[own] - fall[source]) / warm;
                    let share = R::of(libm::exp(-less.wide()));
                    q.density = near.density * share;
                    q.pressure = near.pressure * share;
                }
            }
            Border::Outlet => {
                let space = self.space(from);
                // As fast as the coordinates, at least, so that nothing comes in.
                let u = space.local(0, near.speed);
                let gamma = (one + dot(u, u)).sqrt();
                let least = gamma * space.shift / space.lapse;
                q.speed[0] = q.speed[0].max(least);
            }
            _ => {}
        }
        self.prims[own] = q;
    }

    /// How the ground moves next to a cell.
    fn drive_at(&self, axis: usize, at: [i32; 3]) -> [R; 3] {
        let Some(drive) = &self.drive else {
            return [R::of(0.0); 3];
        };
        let [a, b] = [(axis + 1) % 3, (axis + 2) % 3];
        let [wide, deep] = [a, b].map(|k| self.plan.cells[k] as i32);
        let i = at[a].rem_euclid(wide);
        let j = at[b].rem_euclid(deep);
        drive[(j * wide + i) as usize]
    }

    /// Gas to the lower and to the upper side of a face.
    fn sides(&self, slopes: Slopes, axis: usize, at: [i32; 3]) -> [State<R>; 2] {
        let plan = &self.plan;
        let stride = if axis == 2 { self.merged(at[1]) } else { 1 };
        let index = |far: i32| {
            let mut from = at;
            // -3 to 2, counted from the face up.
            from[axis] += if far < 0 {
                far * stride + stride - 1
            } else {
                far * stride
            };
            if stride > 1 {
                from[axis] = from[axis].rem_euclid(plan.cells[axis] as i32);
            }
            plan.index(from)
        };
        let half = R::of(0.5);
        let side = |upper: bool| {
            // The cells from the far one behind to the one beyond the face.
            let cells: [usize; 5] = std::array::from_fn(|n| {
                let n = n as i32;
                index(if upper { 2 - n } else { n - 3 })
            });
            let gas = cells.map(|cell| flat(&self.prims[cell]));
            let mut parts = [R::of(0.0); 8];
            // Pressure without what holds the gas up.
            let mut lifted = R::of(0.0);
            let mut pressures = gas.map(|gas| gas[1]);
            if let Some(fall) = &self.fall {
                let push = |a: usize, b: usize| {
                    half * (gas[a][0] + gas[b][0]) * (fall[cells[b]] - fall[cells[a]])
                };
                pressures[3] += push(2, 3);
                pressures[4] = pressures[4] + push(2, 3) + push(3, 4);
                pressures[1] -= push(1, 2);
                pressures[0] = pressures[0] - push(1, 2) - push(0, 1);
                lifted = half * gas[2][0] * (fall[cells[3]] - fall[cells[2]]);
            }
            let mut use_slopes = slopes;
            loop {
                for (k, part) in parts.iter_mut().enumerate() {
                    let line = if k == 1 {
                        pressures
                    } else {
                        gas.map(|gas| gas[k])
                    };
                    *part = at_face(use_slopes, line);
                }
                parts[1] -= lifted;
                let ok = parts[0] > R::of(0.0) && parts[1] > R::of(0.0);
                use_slopes = match use_slopes {
                    _ if ok => break,
                    Slopes::Curved => Slopes::Linear,
                    Slopes::Linear => Slopes::Flat,
                    Slopes::Flat => {
                        parts = gas[2];
                        break;
                    }
                };
            }
            round(parts)
        };
        [side(false), side(true)]
    }

    /// What goes through the lower face of a cell in each unit of time, for each length of the other
    /// two coordinates.
    fn flow(&self, slot: usize, slopes: Slopes, axis: usize, at: [i32; 3]) -> Flow<R> {
        let d = self.spacing();
        let mut sides = self.sides(slopes, axis, at);
        let through = self.faces[slot][self.plan.index(at)][axis];
        let space = self.space_at(at, Some(axis));
        let (r, s) = (space.radius, space.sin);
        let grow = self.grow(at, axis == 1);
        let own = through / (d[(axis + 1) % 3] * d[(axis + 2) % 3]);
        let zero = R::of(0.0);
        // The field across the face is the same to both sides.
        let field = if !self.plan.curved() {
            own
        } else {
            match axis {
                0 => own / (space.volume * s * grow),
                1 => self.south_face(slot, at),
                _ => own / (space.volume * grow),
            }
        };
        for side in &mut sides {
            side.field[axis] = field;
        }
        let normal = match axis {
            0 => space.normal,
            1 => space.south,
            _ => space.normal2,
        };
        let way = if axis == 0 {
            space.shift * normal / space.lapse
        } else {
            zero
        };
        let mut local = sides.map(|q| space.stand(axis, &q));
        // The same to the last digit on both sides.
        let across = if axis == 0 || !self.plan.curved() {
            field * normal
        } else {
            local[0].field[0]
        };
        local[0].field[0] = across;
        local[1].field[0] = across;
        let mut f = self
            .law
            .exchange(self.plan.method.solver, &local[0], &local[1], way);
        if self.plan.resistance > 0.0 {
            self.rub(axis, at, &sides, &mut f);
        }
        let [x, y, z] = space.lower(axis, [f[1], f[2], f[3]]);
        let energy = space.lapse * f[4] + space.lag * f[0] - space.shift * x;
        if !self.plan.curved() {
            return [f[0], x, y, z, energy, f[5], -f[6], f[7]];
        }
        let sp = space.spacetime;
        let area = match axis {
            0 => sp * s * grow,
            1 => sp * s,
            _ => sp * grow,
        } / normal;
        let (vol, a) = (space.volume, space.lapse);
        let electric = match axis {
            0 => {
                let b = field;
                [
                    -(vol * s / r) * a / (space.normal * space.south) * f[6],
                    (vol * grow / r)
                        * (a / (space.normal * space.around) * f[7]
                            + space.shift * space.lean / space.around * b),
                ]
            }
            1 => [
                -(vol / r) * a / (space.south * space.around)
                    * (f[6] - space.lean / space.normal * f[7]),
                (vol * s / r) * (a / (space.south * space.normal) * f[7] + space.shift * field),
            ],
            _ => [
                -(vol * grow / r)
                    * (a / (space.normal2 * space.outward) * f[6] + space.shift * field),
                (vol / r) * a / (space.normal2 * space.south) * f[7],
            ],
        };
        [
            area * f[0],
            area * x,
            area * r * y,
            area * r * s * z,
            area * energy,
            area * f[5],
            electric[0],
            electric[1],
        ]
    }

    /// The energy that a field carries where it slips through the gas.
    fn rub(&self, axis: usize, at: [i32; 3], sides: &[State<R>; 2], f: &mut Flow<R>) {
        let [a, b] = [(axis + 1) % 3, (axis + 2) % 3];
        let d = self.spacing();
        let field = |from: [i32; 3], k: usize| self.prims[self.plan.index(from)].field[k];
        let half = R::of(0.5);
        let down = plus(at, unit(axis), -1);
        // How a part of the field grows across the face, and along it.
        let over = |k: usize| (field(at, k) - field(down, k)) / d[axis];
        let along = |way: usize| {
            if self.plan.cells[way] == 1 {
                return R::of(0.0);
            }
            let slope = |from: [i32; 3]| {
                field(plus(from, unit(way), 1), axis) - field(plus(from, unit(way), -1), axis)
            };
            R::of(0.25) * (slope(at) + slope(down)) / d[way]
        };
        let current = [along(b) - over(b), over(a) - along(a)];
        let mean = |k: usize| half * (sides[0].field[k] + sides[1].field[k]);
        f[4] += R::of(self.plan.resistance) * (current[0] * mean(b) - current[1] * mean(a));
    }

    /// The electric field in the middle of a cell.
    fn electric(&self, at: [i32; 3]) -> [R; 3] {
        let q = &self.prims[self.plan.index(at)];
        let b = q.field;
        let mut v = q.speed;
        let mut scale = [R::of(1.0); 3];
        if self.plan.fast {
            let space = self.space(at);
            let u = space.local(0, v);
            let gamma = (R::of(1.0) + dot(u, u)).sqrt();
            v = v.map(|part| space.lapse * part / gamma);
            v[0] -= space.shift;
            if self.plan.curved() {
                let by = space.volume / space.radius;
                scale = [by, by * self.grow(at, false), by * space.sin];
            }
        }
        std::array::from_fn(|k| {
            let [a, c] = [(k + 1) % 3, (k + 2) % 3];
            scale[k] * (v[c] * b[a] - v[a] * b[c])
        })
    }

    /// The electric field along the lower edge of a cell, along `axis`.
    fn corner(&self, slot: usize, axis: usize, at: [i32; 3]) -> R {
        let zero = R::of(0.0);
        let [a, b] = [(axis + 1) % 3, (axis + 2) % 3];
        let active = |k: usize| self.plan.cells[k] > 1;
        let flow = |at: [i32; 3], across: usize| &self.flows[self.plan.index(at)][across];
        // A face has the part along the second axis after its own first.
        let on = |at: [i32; 3], across: usize| flow(at, across)[if across == a { 6 } else { 7 }];
        let mut sum = match (active(a), active(b)) {
            (false, false) => return zero,
            (true, false) => on(at, a),
            (false, true) => on(at, b),
            (true, true) => {
                let (da, db) = (unit(a), unit(b));
                let mut sum = zero;
                let upwind = self.plan.method.corners == Corners::Upwind;
                for low in [1, 0] {
                    // A face across a, to one side of the edge along b.
                    let beside = plus(at, db, -low);
                    sum += on(beside, a);
                    let other = plus(at, da, -low);
                    sum += on(other, b);
                    if upwind {
                        let from = |mass: R, up: [i32; 3], down: [i32; 3]| {
                            if mass > zero {
                                [down, down]
                            } else if mass < zero {
                                [up, up]
                            } else {
                                [up, down]
                            }
                        };
                        let half = R::of(0.5);
                        for cell in from(flow(beside, a)[0], beside, plus(beside, da, -1)) {
                            let mut face = cell;
                            face[b] = at[b];
                            sum += half * (on(face, b) - self.electric(cell)[axis]);
                        }
                        for cell in from(flow(other, b)[0], other, plus(other, db, -1)) {
                            let mut face = cell;
                            face[a] = at[a];
                            sum += half * (on(face, a) - self.electric(cell)[axis]);
                        }
                    }
                }
                sum * R::of(0.25)
            }
        };
        if self.plan.resistance > 0.0 {
            let d = self.spacing();
            let field = |at: [i32; 3], k: usize| {
                self.faces[slot][self.plan.index(at)][k] / (d[(k + 1) % 3] * d[(k + 2) % 3])
            };
            let mut current = zero;
            if active(a) {
                current += (field(at, b) - field(plus(at, unit(a), -1), b)) / d[a];
            }
            if active(b) {
                current -= (field(at, a) - field(plus(at, unit(b), -1), a)) / d[b];
            }
            sum += R::of(self.plan.resistance) * current;
        }
        // On walls and rooted ground the field moves as they do.
        for across in [a, b] {
            let end = at[across];
            let borders = self.plan.borders[across];
            let kind = if active(across) && end == 0 {
                borders[0]
            } else if active(across) && end == self.plan.cells[across] as i32 {
                borders[1]
            } else {
                continue;
            };
            match kind {
                Border::Edge(Edge::Wall) => sum = zero,
                Border::Edge(Edge::Rooted) => {
                    let other = if across == a { b } else { a };
                    let d = self.spacing();
                    let through = |at: [i32; 3]| {
                        self.faces[slot][self.plan.index(at)][across]
                            / (d[(across + 1) % 3] * d[(across + 2) % 3])
                    };
                    let mut field = through(at);
                    let mut drive = self.drive_at(across, at)[other];
                    if active(other) {
                        let beside = plus(at, unit(other), -1);
                        let half = R::of(0.5);
                        field = half * (field + through(beside));
                        drive = half * (drive + self.drive_at(across, beside)[other]);
                    }
                    let sign = if across == a { R::of(1.0) } else { -R::of(1.0) };
                    sum = sign * drive * field;
                }
                _ => {}
            }
        }
        sum
    }

    /// Let several cells around the axis act as one.
    fn merge(&mut self) {
        let plan = self.plan.clone();
        let [radii, rows, around] = plan.cells.map(|cells| cells as i32);
        if !plan.curved() {
            return;
        }
        let zero = R::of(0.0);
        for j in 0..=rows {
            let at_row = |j: i32| {
                if (0..rows).contains(&j) {
                    self.merged(j)
                } else {
                    1
                }
            };
            let (own, face) = (at_row(j), at_row(j).max(at_row(j - 1)));
            for i in 0..=radii {
                let index = |k: i32| plan.index([i, j, k.rem_euclid(around)]);
                let mean = |first: i32, merged: i32, value: &dyn Fn(usize) -> R| {
                    let mut sum = zero;
                    for k in first..first + merged {
                        sum += value(index(k));
                    }
                    sum / R::of(f64::from(merged))
                };
                let between = |first: i32, merged: i32, k: i32, value: &dyn Fn(usize) -> R| {
                    let share = R::of(f64::from(k) / f64::from(merged));
                    value(index(first)) * (R::of(1.0) - share)
                        + value(index(first + merged)) * share
                };
                if own > 1 {
                    for first in (0..around).step_by(own as usize) {
                        for part in 0..6 {
                            let value = mean(first, own, &|at| self.flows[at][0][part]);
                            for k in first..first + own {
                                self.flows[plan.index([i, j, k])][0][part] = value;
                            }
                            for k in 1..own {
                                let value = between(first, own, k, &|at| self.flows[at][2][part]);
                                self.flows[plan.index([i, j, first + k])][2][part] = value;
                            }
                        }
                        for k in 1..own {
                            let value = between(first, own, k, &|at| self.edges[at][1]);
                            self.edges[plan.index([i, j, first + k])][1] = value;
                        }
                    }
                }
                if face > 1 {
                    for first in (0..around).step_by(face as usize) {
                        for part in 0..6 {
                            let value = mean(first, face, &|at| self.flows[at][1][part]);
                            for k in first..first + face {
                                self.flows[plan.index([i, j, k])][1][part] = value;
                            }
                        }
                        let value = mean(first, face, &|at| self.edges[at][2]);
                        for k in first..first + face {
                            self.edges[plan.index([i, j, k])][2] = value;
                        }
                        for k in 1..face {
                            let value = between(first, face, k, &|at| self.edges[at][0]);
                            self.edges[plan.index([i, j, first + k])][0] = value;
                        }
                    }
                }
                if j == 0 || j == rows {
                    // One point of the axis has one electric field along it, and none around it.
                    let value = if around == 1 {
                        zero
                    } else {
                        mean(0, around, &|at| self.edges[at][0])
                    };
                    for k in 0..around {
                        let edge = &mut self.edges[plan.index([i, j, k])];
                        edge[0] = value;
                        edge[2] = zero;
                    }
                }
            }
        }
        // The face after the last one is the first one again.
        if around > 1 {
            for j in 0..=rows {
                for i in 0..=radii {
                    let first = plan.index([i, j, 0]);
                    let last = plan.index([i, j, around]);
                    self.flows[last] = self.flows[first];
                    self.edges[last] = self.edges[first];
                }
            }
        }
    }

    /// What grows by itself in a cell: by its motion on curved lines, by falling, and by turning.
    fn grown(&self, at: [i32; 3]) -> Stock<R> {
        let zero = R::of(0.0);
        let index = self.plan.index(at);
        let q = &self.prims[index];
        let mut sum = [zero; 6];
        let d = self.spacing();
        if let Some(fall) = &self.fall {
            for axis in 0..3 {
                if self.plan.cells[axis] == 1 {
                    continue;
                }
                let up = plus(at, unit(axis), 1);
                let above = self.plan.index(up);
                let below = self.plan.index(plus(at, unit(axis), -1));
                let half = R::of(0.5);
                let rise = [fall[index] - fall[below], fall[above] - fall[index]];
                sum[1 + axis] -= half * q.density * (rise[0] + rise[1]) / d[axis];
                // As much work as the mass that really goes through the faces needs.
                let flows = [self.flows[index][axis][0], self.flows[above][axis][0]];
                sum[4] -= half * (flows[0] * rise[0] + flows[1] * rise[1]) / d[axis];
            }
        }
        if let Some(turning) = self.plan.turning {
            // Along the radius, along the axis, and against the way that the disk turns.
            let (spin, shear) = (R::of(turning.spin), R::of(turning.shear));
            let two = R::of(2.0);
            let m = q.density;
            let [vx, _, vz] = q.speed;
            sum[1] -= two * spin * m * vz;
            sum[3] += (two - shear) * spin * m * vx;
            sum[4] += shear * spin * (q.field[0] * q.field[2] - m * vx * vz);
        }
        if self.plan.curved() {
            let space = self.space(at);
            let (one, half) = (R::of(1.0), R::of(0.5));
            let (r, s) = (space.radius, space.sin);
            let grow = self.grow(at, false);
            let stood = space.stand(0, q);
            let gamma = (one + dot(stood.speed, stood.speed)).sqrt();
            let time = dot(stood.speed, stood.field);
            let square = (dot(stood.field, stood.field) + time * time) / (gamma * gamma);
            let heavy =
                q.density + self.law.heat_ratio / (self.law.heat_ratio - one) * q.pressure + square;
            let all = q.pressure + half * square;
            let u = q.speed;
            let b: [R; 3] = std::array::from_fn(|k| (q.field[k] + time * q.speed[k]) / gamma);
            let push = |i: usize, j: usize| heavy * u[i] * u[j] - b[i] * b[j];
            let amounts = self.law.amounts(&stood);
            let energy = amounts[4] + amounts[0];
            let radial = space.lower(0, [amounts[1], amounts[2], amounts[3]])[0];
            let slopes = space.slopes(R::of(self.plan.spin()));
            let volume = space.volume * s * r * grow;
            for (axis, g) in slopes.iter().enumerate() {
                let bend = push(0, 0) * g[2]
                    + R::of(2.0) * push(0, 2) * g[3]
                    + push(1, 1) * g[4]
                    + push(2, 2) * g[5];
                let own = -(energy + all) * g[0] + radial * g[1] + half * space.lapse * bend;
                let area = |at: [i32; 3]| {
                    let space = self.space_at(at, Some(axis));
                    if axis == 0 {
                        space.spacetime * space.sin * grow
                    } else {
                        space.spacetime * space.sin * space.radius
                    }
                };
                let wider = (area(plus(at, unit(axis), 1)) - area(at)) / d[axis];
                sum[1 + axis] = own + all * wider / volume;
            }
            sum[2] = sum[2] / r;
        }
        sum
    }

    /// How many cells the fastest waves cross in a unit of time, along all axes together.
    fn rate(&self) -> f64 {
        if let Some(rate) = self.plan.rate() {
            return rate;
        }
        let World::Flat { spacing } = self.plan.world else {
            unreachable!("waves around a hole are as fast as light");
        };
        let axes = (0..3).filter(|axis| self.plan.cells[*axis] > 1);
        let slip = self.plan.courant * 2.4 * self.plan.resistance * axes.clone().count() as f64
            / (spacing * spacing);
        let mut most = 0.0;
        for index in 0..self.plan.len() {
            if !self.plan.inside(self.plan.place(index)) {
                continue;
            }
            let sum: f64 = axes
                .clone()
                .map(|axis| {
                    let q = Space::flat().stand(axis, &self.prims[index]);
                    let [low, high] = self.law.waves(&q);
                    high.wide().max(-low.wide()) / spacing
                })
                .sum();
            most = f64::max(most, sum);
        }
        most + slip
    }

    /// Take a step, no longer than `most`.
    pub fn advance(&mut self, most: f64) {
        self.step = (self.plan.courant / self.rate()).min(most);
        let step = R::of(self.step);
        let parts = self.plan.method.parts();
        for (n, part) in parts.iter().enumerate() {
            let slot = usize::from(n > 0);
            let last = n + 1 == parts.len();
            let threads = self.threads;
            let count = self.plan.cells.map(|cells| cells as i32);
            // Faces that touch the grid, and one more to each side of them.
            let mut flows = std::mem::take(&mut self.flows);
            each(threads, &mut flows, |index| {
                let at = self.plan.place(index);
                let near =
                    (0..3).all(|k| self.plan.cells[k] == 1 || (at[k] >= -1 && at[k] <= count[k]));
                near.then(|| {
                    std::array::from_fn(|axis| {
                        if self.plan.cells[axis] > 1 && at[axis] >= 0 {
                            self.flow(slot, part.slopes, axis, at)
                        } else {
                            [R::of(0.0); 8]
                        }
                    })
                })
            });
            self.flows = flows;
            let mut edges = std::mem::take(&mut self.edges);
            let before = edges.clone();
            let d = self.spacing();
            each(threads, &mut edges, |index| {
                let at = self.plan.place(index);
                let near = (0..3).all(|k| at[k] >= 0 && at[k] <= count[k]);
                near.then(|| {
                    std::array::from_fn(|axis| {
                        R::of(part.carry) * before[index][axis]
                            + R::of(part.go) * step * self.corner(slot, axis, at) * d[axis]
                    })
                })
            });
            self.edges = edges;
            self.merge();
            // The faces, from where they were at the start.
            let to = usize::from(!last);
            let mut faces = std::mem::take(&mut self.faces[to]);
            let start = if to == 0 {
                faces.clone()
            } else {
                self.faces[0].clone()
            };
            each(threads, &mut faces, |index| {
                let at = self.plan.place(index);
                let near = (0..3).all(|k| at[k] >= 0 && at[k] <= count[k]);
                if !near {
                    // Held ones stay as they were.
                    return Some(start[index]);
                }
                let edge = |at: [i32; 3], axis: usize| self.edges[self.plan.index(at)][axis];
                Some(std::array::from_fn(|k| {
                    // Only those that belong to the grid.
                    let [a, b] = [(k + 1) % 3, (k + 2) % 3];
                    if at[a] >= count[a] || at[b] >= count[b] || (count[k] == 1 && at[k] > 0) {
                        return start[index][k];
                    }
                    let mut sum = start[index][k];
                    if count[a] > 1 {
                        sum -= edge(plus(at, unit(a), 1), b) - edge(at, b);
                    }
                    if count[b] > 1 {
                        sum += edge(plus(at, unit(b), 1), a) - edge(at, a);
                    }
                    if let (2, Some(turning)) = (k, self.plan.turning) {
                        let by = R::of(turning.shear * turning.spin * part.go) * step;
                        sum += by * self.prims[index].field[0] * d[0] * d[1];
                    }
                    sum
                }))
            });
            self.faces[to] = faces;
            // And the gas.
            let mut stock = std::mem::take(&mut self.stock[to]);
            let old = if to == 1 {
                Vec::new()
            } else {
                self.stock[1].clone()
            };
            let begun = if to == 0 {
                stock.clone()
            } else {
                self.stock[0].clone()
            };
            let mut both: Vec<(State<R>, Stock<R>)> = self
                .prims
                .iter()
                .copied()
                .zip(stock.iter().copied())
                .collect();
            let earlier = |index: usize| {
                if to == 1 && n > 0 {
                    // Read before it is written, because each cell only sees itself.
                    stock[index]
                } else if n > 0 {
                    old[index]
                } else {
                    [R::of(0.0); 6]
                }
            };
            each(threads, &mut both, |index| {
                let at = self.plan.place(index);
                if !self.plan.inside(at) {
                    return None;
                }
                let space = self.space(at);
                let grown = self.grown(at);
                let mut u = begun[index];
                let was = earlier(index);
                let volume = if self.plan.curved() {
                    space.volume * space.sin * space.radius * self.grow(at, false)
                } else {
                    R::of(1.0)
                };
                let lever = [
                    R::of(1.0),
                    R::of(1.0),
                    space.radius,
                    space.radius * space.sin,
                    R::of(1.0),
                    R::of(1.0),
                ];
                for part_of in 0..6 {
                    let mut out = R::of(0.0);
                    for axis in 0..3 {
                        if count[axis] > 1 {
                            let above = self.plan.index(plus(at, unit(axis), 1));
                            out += (self.flows[above][axis][part_of]
                                - self.flows[index][axis][part_of])
                                / d[axis];
                        }
                    }
                    let change = grown[part_of] - out / (volume * lever[part_of]);
                    u[part_of] = R::of(part.keep) * u[part_of]
                        + R::of(part.mix) * was[part_of]
                        + R::of(part.go) * step * change;
                }
                let field = self.field_in(to, at);
                Some(self.gas_of(&space, &u, field))
            });
            for (index, (q, u)) in both.into_iter().enumerate() {
                self.prims[index] = q;
                stock[index] = u;
            }
            self.stock[to] = stock;
            self.borders(to);
        }
        self.time += self.step;
    }

    /// Take steps until this time.
    pub fn advance_to(&mut self, time: f64) {
        while self.time < time * (1.0 - 1e-12) {
            self.advance(time - self.time);
        }
    }

    /// The gas in the cells of the grid, in their order.
    pub fn gas(&self) -> impl Iterator<Item = ([i32; 3], &State<R>)> {
        self.prims.iter().enumerate().filter_map(|(index, q)| {
            let at = self.plan.place(index);
            self.plan.inside(at).then_some((at, q))
        })
    }

    /// How much there is in the whole grid: mass, momentum (around the axis and by lever for a
    /// hole), energy, and entropy.
    pub fn totals(&self) -> [f64; 6] {
        let mut sum = [0.0; 6];
        let d: f64 = self.plan.spacing().iter().product();
        for (index, u) in self.stock[0].iter().enumerate() {
            let at = self.plan.place(index);
            if !self.plan.inside(at) {
                continue;
            }
            let mut by = [d; 6];
            if self.plan.curved() {
                let space = self.space(at);
                let volume = space.volume * space.sin * space.radius * self.grow(at, false);
                by = [volume.wide() * d; 6];
                by[2] *= space.radius.wide();
                by[3] *= (space.radius * space.sin).wide();
            }
            for k in 0..6 {
                sum[k] += u[k].wide() * by[k];
            }
        }
        sum
    }

    /// The largest sum of the field through the faces of a cell, compared with the largest of them.
    pub fn divergence(&self) -> f64 {
        let (mut most, mut largest) = (0.0, 0.0);
        for index in 0..self.plan.len() {
            let at = self.plan.place(index);
            if !self.plan.inside(at) {
                continue;
            }
            let mut sum = 0.0;
            for axis in 0..3 {
                let own = self.faces[0][index][axis].wide();
                largest = f64::max(largest, libm::fabs(own));
                if self.plan.cells[axis] > 1 {
                    let above = self.plan.index(plus(at, unit(axis), 1));
                    sum += self.faces[0][above][axis].wide() - own;
                }
            }
            most = f64::max(most, libm::fabs(sum));
        }
        most / f64::max(largest, 1e-300)
    }
}

fn flat<R: Real>(q: &State<R>) -> [R; 8] {
    let ([x, y, z], [a, b, c]) = (q.speed, q.field);
    [q.density, q.pressure, x, y, z, a, b, c]
}

fn round<R: Real>([density, pressure, x, y, z, a, b, c]: [R; 8]) -> State<R> {
    State {
        density,
        pressure,
        speed: [x, y, z],
        field: [a, b, c],
    }
}

/// The value at the upper face of the third of five cells.
fn at_face<R: Real>(slopes: Slopes, [a, b, c, d, e]: [R; 5]) -> R {
    let zero = R::of(0.0);
    match slopes {
        Slopes::Flat => c,
        Slopes::Linear => {
            let (low, high) = (c - b, d - c);
            let both = low * high;
            if both > zero {
                c + both / (low + high)
            } else {
                c
            }
        }
        Slopes::Curved => {
            // Borges et al. (2008).
            let square = |x: R| x * x;
            let two = R::of(2.0);
            let bend = R::of(13.0 / 12.0);
            let quarter = R::of(0.25);
            let rough = [
                bend * square(a - two * b + c)
                    + quarter * square(a - R::of(4.0) * b + R::of(3.0) * c),
                bend * square(b - two * c + d) + quarter * square(b - d),
                bend * square(c - two * d + e)
                    + quarter * square(R::of(3.0) * c - R::of(4.0) * d + e),
            ];
            let whole = (rough[0] - rough[2]).abs();
            let tiny = R::of(1e-6) * (square(b) + square(c) + square(d)) + R::of(1e-30);
            let weight = |k: usize, best: f64| {
                R::of(best) * (R::of(1.0) + square(whole / (rough[k] + tiny)))
            };
            let w = [weight(0, 0.1), weight(1, 0.6), weight(2, 0.3)];
            let sixth = R::of(1.0 / 6.0);
            let p = [
                (two * a - R::of(7.0) * b + R::of(11.0) * c) * sixth,
                (R::of(5.0) * c - b + two * d) * sixth,
                (two * c + R::of(5.0) * d - e) * sixth,
            ];
            (w[0] * p[0] + w[1] * p[1] + w[2] * p[2]) / (w[0] + w[1] + w[2])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{Method, Solver, Steps};
    use std::f64::consts::TAU;

    fn wrap() -> [[Border; 2]; 3] {
        [[Border::Edge(Edge::Wrap); 2]; 3]
    }

    pub fn plan(cells: [usize; 3], spacing: f64, fast: bool) -> Plan {
        Plan {
            cells,
            world: World::Flat { spacing },
            borders: wrap(),
            method: Method::default(),
            fast,
            heat_ratio: 5.0 / 3.0,
            least: [1e-10, 1e-12],
            trust: 1e-4,
            fastest: 100.0,
            magnetic: 1e6,
            courant: 0.4,
            resistance: 0.0,
            turning: None,
        }
    }

    /// Mean error of a wave that turns around the field, after one period, in a box that it goes
    /// through at an angle.
    fn turning_wave(cells: usize, deep: usize, fast: bool, method: Method) -> f64 {
        let mut plan = plan([2 * cells, cells, deep], 1.0 / cells as f64, fast);
        plan.method = method;
        // The way it goes: one wave along x and one along y.
        let long = 2.0 / libm::sqrt(5.0);
        let (c, s) = (1.0 / libm::sqrt(5.0), 2.0 / libm::sqrt(5.0));
        let (density, pressure, high) = (1.0, 0.1, 0.1);
        let enthalpy = density + 2.5 * pressure;
        // Its speed, for a field of 1 along the way (Del Zanna et al. 2007).
        let speed = if fast {
            let all = enthalpy + 1.0 + high * high;
            let part = 2.0 * high / all;
            libm::sqrt(2.0 / (all * (1.0 + libm::sqrt(1.0 - part * part))))
        } else {
            1.0
        };
        let gas = |[x, y, _]: [f64; 3]| {
            let phase = TAU * (c * x + s * y) / long;
            let (b2, b3) = (high * libm::sin(phase), high * libm::cos(phase));
            let gamma = if fast {
                1.0 / libm::sqrt(1.0 - high * high * speed * speed)
            } else {
                1.0
            };
            let (v2, v3) = (-speed * b2 * gamma, -speed * b3 * gamma);
            State {
                density,
                pressure,
                speed: [-s * v2, c * v2, v3],
                field: [c - s * b2, s + c * b2, b3],
            }
        };
        let potential = |[x, y, _]: [f64; 3]| {
            let way = c * x + s * y;
            let phase = TAU * way / long;
            // B2 = -dA3/dway, and B3 = dA2/dway.
            let a3 = high * libm::cos(phase) * long / TAU;
            let a2 = high * libm::sin(phase) * long / TAU;
            [-s * a2, c * a2, a3]
        };
        let begin = Begin {
            gas: &gas,
            potential: &potential,
            field: [c, s, 0.0],
        };
        let mut run = Plain::<f64>::new(plan, &begin, 4);
        let start: Vec<_> = run.gas().map(|(_, q)| *q).collect();
        run.advance_to(long / speed);
        let count = start.len() as f64;
        let off: f64 = run
            .gas()
            .zip(&start)
            .map(|((_, a), b)| {
                (0..3)
                    .map(|k| libm::fabs(a.field[k] - b.field[k]))
                    .sum::<f64>()
            })
            .sum();
        assert!(run.divergence() < 1e-13, "{}", run.divergence());
        off / count / high
    }

    #[test]
    fn a_turning_wave_comes_back() {
        for fast in [false, true] {
            for solver in [Solver::Simple, Solver::Full] {
                for slopes in [Slopes::Linear, Slopes::Curved] {
                    for (steps, deep) in [(Steps::Middle, 1), (Steps::Three, 1)] {
                        let method = Method {
                            solver,
                            slopes,
                            steps,
                            corners: Corners::Upwind,
                        };
                        let off = [8, 16].map(|n| turning_wave(n, deep, fast, method));
                        let order = libm::log2(off[0] / off[1]);
                        println!("fast {fast} {method:?} {off:.5?} order {order:.2}");
                    }
                }
            }
        }
    }

    pub fn hole(cells: [usize; 3], spin: f64, inner: f64, outer: f64) -> Plan {
        let mut plan = plan(cells, 1.0, true);
        plan.world = World::Hole {
            spin,
            inner,
            outer,
            squeeze: 0.0,
        };
        plan.borders = [
            [Border::Outlet, Border::Edge(Edge::Open)],
            [Border::Axis; 2],
            [Border::Edge(Edge::Wrap); 2],
        ];
        plan.heat_ratio = 4.0 / 3.0;
        plan.least = [1e-7, 1e-10];
        plan
    }

    fn off(run: &Plain<f64>, start: &[State]) -> f64 {
        let (mut sum, mut all) = (0.0, 0.0);
        for ((_, a), b) in run.gas().zip(start) {
            sum += libm::fabs(a.density - b.density);
            all += b.density;
        }
        sum / all
    }

    #[test]
    fn a_ring_without_a_field_stays() {
        for spin in [0.0, 0.9375] {
            let torus = crate::known::Torus {
                spin,
                ..crate::known::Torus::COMPARED
            };
            let gas = |[r, theta, _]: [f64; 3]| torus.at(r, theta).unwrap_or_default();
            let none = |_: [f64; 3]| [0.0; 3];
            let begin = Begin {
                gas: &gas,
                potential: &none,
                field: [0.0; 3],
            };
            let found = [32, 64].map(|n| {
                let mut plan = hole(
                    [n, n, 1],
                    spin,
                    1.2 + libm::sqrt(1.0 - spin * spin) * 0.5,
                    50.0,
                );
                plan.method.solver = Solver::Simple;
                let mut run = Plain::<f64>::new(plan, &begin, 4);
                let start: Vec<_> = run.gas().map(|(_, q)| *q).collect();
                let total = run.totals();
                run.advance_to(50.0);
                let end = run.totals();
                (
                    off(&run, &start),
                    end[0] / total[0] - 1.0,
                    end[3] / total[3] - 1.0,
                )
            });
            println!("spin {spin}: {found:.7?}");
        }
    }

    #[test]
    fn even_inflow_stays() {
        let inflow = crate::known::Inflow {
            sonic: 8.0,
            heat_ratio: 4.0 / 3.0,
        };
        for strong in [0.0, 1.0, 10.0] {
            for method in [
                Method {
                    solver: Solver::Simple,
                    ..Method::default()
                },
                Method::default(),
                Method {
                    slopes: Slopes::Curved,
                    steps: Steps::Three,
                    ..Method::default()
                },
            ] {
                let gas = |[r, _, _]: [f64; 3]| inflow.at(r);
                let potential = |[_, theta, _]: [f64; 3]| [0.0, 0.0, -strong * libm::cos(theta)];
                let begin = Begin {
                    gas: &gas,
                    potential: &potential,
                    field: [0.0; 3],
                };
                let found = [32, 64].map(|n| {
                    let mut plan = hole([n, 16, 1], 0.0, 1.5, 20.0);
                    plan.borders[0][1] = Border::Edge(Edge::Held);
                    plan.method = method;
                    let mut run = Plain::<f64>::new(plan, &begin, 4);
                    let start: Vec<_> = run.gas().map(|(_, q)| *q).collect();
                    run.advance_to(40.0);
                    off(&run, &start)
                });
                println!(
                    "{strong} {method:?}: {found:.7?} order {:.2}",
                    libm::log2(found[0] / found[1])
                );
            }
        }
    }
}
