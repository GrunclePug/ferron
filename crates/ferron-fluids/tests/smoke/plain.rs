//! The same method as on the GPU, written as plainly as possible with `f64`, in a box that wraps.

use ferron_fluids::smoke::{Border, Smoke, SmokeSettings, Transport};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{gpu, run};

type Place = [f64; 3];

struct Plain {
    axes: usize,
    n: i64,
    step: f64,
    viscosity: f64,
    lift: Place,
    halves: bool,
    /// Through the low face of every cell along each axis.
    speeds: Vec<Place>,
    before: Vec<Place>,
    /// Smoke and heat.
    stuff: Vec<[f64; 2]>,
    pressure: Vec<f64>,
    steps: u32,
}

impl Plain {
    fn cells(&self) -> impl Iterator<Item = [i64; 3]> + use<> {
        let (n, deep) = (self.n, if self.axes == 3 { self.n } else { 1 });
        (0..deep).flat_map(move |z| (0..n).flat_map(move |y| (0..n).map(move |x| [x, y, z])))
    }

    fn cell(&self, at: [i64; 3]) -> usize {
        let [x, y, z] = at.map(|x| x.rem_euclid(self.n));
        (((if self.axes == 3 { z } else { 0 }) * self.n + y) * self.n + x) as usize
    }

    fn next(at: [i64; 3], axis: usize, by: i64) -> [i64; 3] {
        let mut to = at;
        to[axis] += by;
        to
    }

    /// The mean of the values around a place, by how close they are. The value with the number
    /// `[0, 0, 0]` is at `first`.
    fn between(&self, place: Place, first: Place, value: impl Fn([i64; 3]) -> f64) -> f64 {
        let at = [0, 1, 2].map(|a| {
            if a < self.axes {
                place[a] - first[a]
            } else {
                0.0
            }
        });
        let low = at.map(libm::floor);
        (0..1 << self.axes)
            .map(|corner| {
                let step = [0, 1, 2].map(|a| (corner >> a) & 1);
                let share: f64 = (0..self.axes)
                    .map(|a| {
                        let part = at[a] - low[a];
                        if step[a] == 1 { part } else { 1.0 - part }
                    })
                    .product();
                share * value([0, 1, 2].map(|a| low[a] as i64 + step[a] as i64))
            })
            .sum()
    }

    fn face(axis: usize) -> Place {
        let mut at = [0.5; 3];
        at[axis] = 0.0;
        at
    }

    fn speed(&self, speeds: &[Place], place: Place, axis: usize) -> f64 {
        self.between(place, Self::face(axis), |at| speeds[self.cell(at)][axis])
    }

    /// Where the air in the middle of every cell was before `time`, from there.
    fn follow(&self, speeds: &[Place], time: f64) -> Vec<Place> {
        let on = |place: Place, way: Place, part: f64| [0, 1, 2].map(|a| place[a] + part * way[a]);
        let speed = |place: Place| {
            [0, 1, 2].map(|a| {
                if a < self.axes {
                    self.speed(speeds, place, a) * time
                } else {
                    0.0
                }
            })
        };
        self.cells()
            .map(|at| {
                let here = at.map(|x| x as f64 + 0.5);
                let a = speed(here);
                let b = speed(on(here, a, 0.5));
                let c = speed(on(here, b, 0.75));
                [0, 1, 2].map(|i| (2.0 * a[i] + 3.0 * b[i] + 4.0 * c[i]) / 9.0)
            })
            .collect()
    }

    /// Take every speed from where the air was. With `limits`, it stays between the values that
    /// those have around there.
    fn pull(&self, speeds: &[Place], trail: &[Place], limits: Option<&[Place]>) -> Vec<Place> {
        self.cells()
            .map(|at| {
                [0, 1, 2].map(|axis| {
                    if axis >= self.axes {
                        return 0.0;
                    }
                    let low = trail[self.cell(Self::next(at, axis, -1))];
                    let high = trail[self.cell(at)];
                    let first = Self::face(axis);
                    let from =
                        [0, 1, 2].map(|a| at[a] as f64 + first[a] + 0.5 * (low[a] + high[a]));
                    let value = self.speed(speeds, from, axis);
                    let Some(limits) = limits else {
                        return value;
                    };
                    let around: Vec<f64> = (0..1 << self.axes)
                        .map(|corner: i64| {
                            let near = [0, 1, 2].map(|a| {
                                libm::floor(from[a] - first[a]) as i64 + ((corner >> a) & 1)
                            });
                            limits[self.cell(near)][axis]
                        })
                        .collect();
                    let least = around.iter().copied().fold(f64::MAX, f64::min);
                    let most = around.iter().copied().fold(f64::MIN, f64::max);
                    value.clamp(least, most)
                })
            })
            .collect()
    }

    /// Pushes and viscosity for a part of a step.
    fn drive(&self, speeds: &[Place], part: f64) -> Vec<Place> {
        self.cells()
            .map(|at| {
                [0, 1, 2].map(|axis| {
                    if axis >= self.axes {
                        return 0.0;
                    }
                    let own = speeds[self.cell(at)][axis];
                    let low = self.stuff[self.cell(Self::next(at, axis, -1))][1];
                    let heat = 0.5 * (low + self.stuff[self.cell(at)][1]);
                    let spread: f64 = (0..self.axes)
                        .flat_map(|a| [(a, -1), (a, 1)])
                        .map(|(a, by)| speeds[self.cell(Self::next(at, a, by))][axis] - own)
                        .sum();
                    own + part * self.step * (self.lift[axis] * heat + self.viscosity * spread)
                })
            })
            .collect()
    }

    fn press(&self, speeds: &mut [Place], pressure: &[f64], part: f64) {
        for at in self.cells() {
            for axis in 0..self.axes {
                let low = pressure[self.cell(Self::next(at, axis, -1))];
                speeds[self.cell(at)][axis] -= part * (pressure[self.cell(at)] - low);
            }
        }
    }

    /// The pressure after which as much air leaves every cell as comes in (conjugate gradients).
    fn solve(&self, speeds: &[Place]) -> Vec<f64> {
        let leaves = |at: [i64; 3]| -> f64 {
            (0..self.axes)
                .map(|a| speeds[self.cell(Self::next(at, a, 1))][a] - speeds[self.cell(at)][a])
                .sum()
        };
        let mut left: Vec<f64> = self.cells().map(|at| -leaves(at)).collect();
        let mut way = left.clone();
        let mut out = vec![0.0; left.len()];
        let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
        let mut square = dot(&left, &left);
        for _ in 0..1000 {
            if square < 1e-26 {
                break;
            }
            let change: Vec<f64> = self
                .cells()
                .map(|at| {
                    (0..self.axes)
                        .flat_map(|a| [(a, -1), (a, 1)])
                        .map(|(a, by)| way[self.cell(at)] - way[self.cell(Self::next(at, a, by))])
                        .sum()
                })
                .collect();
            let far = square / dot(&way, &change);
            for i in 0..out.len() {
                out[i] += far * way[i];
                left[i] -= far * change[i];
            }
            let now = dot(&left, &left);
            for i in 0..out.len() {
                way[i] = left[i] + now / square * way[i];
            }
            square = now;
        }
        out
    }

    /// Smoke and heat after they have moved along one axis, and how much air is in each cell then.
    fn sweep(
        &self,
        speeds: &[Place],
        axis: usize,
        stuff: &[[f64; 2]],
        masses: &[f64],
    ) -> (Vec<[f64; 2]>, Vec<f64>) {
        // What leaves is right to the third order, within Leonard's limits.
        let leaving = |before: f64, own: f64, after: f64, part: f64| {
            let (a, b) = (own - before, after - own);
            if a * b <= 0.0 {
                return own;
            }
            let value = own + (1.0 - part) * ((2.0 - part) * b + (1.0 + part) * a) / 6.0;
            let most = before + a / part;
            if b > 0.0 {
                value.clamp(own, most.min(after))
            } else {
                value.clamp(most.max(after), own)
            }
        };
        let flow = |at: [i64; 3]| speeds[self.cell(at)][axis] * self.step;
        // The part of what wants to leave a cell that can.
        let scale = |at: [i64; 3]| {
            let out = (-flow(at)).max(0.0) + flow(Self::next(at, axis, 1)).max(0.0);
            (0.95 * masses[self.cell(at)] / out.max(1e-9)).min(1.0)
        };
        // Air through the low face of a cell, and what is in it.
        let through = |at: [i64; 3]| {
            let to = |by: i64| Self::next(at, axis, by);
            let (from, [before, own, after]) = if flow(at) > 0.0 {
                (to(-1), [-2, -1, 0])
            } else {
                (at, [1, 0, -1])
            };
            let air = flow(at) * scale(from);
            let part = air.abs() / masses[self.cell(from)];
            let value = |by: i64, i: usize| stuff[self.cell(to(by))][i];
            let carries =
                [0, 1].map(|i| leaving(value(before, i), value(own, i), value(after, i), part));
            (air, carries)
        };
        self.cells()
            .map(|at| {
                let cell = self.cell(at);
                let (low, comes) = through(at);
                let (high, goes) = through(Self::next(at, axis, 1));
                let mass = masses[cell] + low - high;
                let sums =
                    [0, 1].map(|i| masses[cell] * stuff[cell][i] + low * comes[i] - high * goes[i]);
                (sums.map(|sum| sum / mass), mass)
            })
            .unzip()
    }

    fn step(&mut self) {
        let part = if self.halves { 0.5 } else { 1.0 };
        let mut from = self.speeds.clone();
        if self.halves {
            from = self.drive(&from, 0.5);
            self.press(&mut from, &self.pressure, 0.5);
        }
        let carry: Vec<Place> = self
            .speeds
            .iter()
            .zip(&self.before)
            .map(|(now, before)| [0, 1, 2].map(|a| 1.5 * now[a] - 0.5 * before[a]))
            .collect();
        self.before.clone_from(&self.speeds);
        let mut masses = vec![1.0; self.stuff.len()];
        for place in 0..self.axes {
            let axis = if self.steps.is_multiple_of(2) {
                place
            } else {
                self.axes - 1 - place
            };
            (self.stuff, masses) = self.sweep(&carry, axis, &self.stuff, &masses);
        }
        for (own, mass) in self.stuff.iter_mut().zip(&masses) {
            *own = own.map(|value| value * mass);
        }
        self.steps += 1;
        let back = self.follow(&carry, -self.step);
        let moved = if self.halves {
            let on = self.follow(&carry, self.step);
            let there = self.pull(&from, &back, None);
            let again = self.pull(&there, &on, None);
            let mended: Vec<Place> = from
                .iter()
                .zip(&again)
                .map(|(from, again)| [0, 1, 2].map(|a| 1.5 * from[a] - 0.5 * again[a]))
                .collect();
            self.pull(&mended, &back, Some(&from))
        } else {
            self.pull(&from, &back, None)
        };
        let mut speeds = self.drive(&moved, part);
        let more = self.solve(&speeds);
        self.press(&mut speeds, &more, 1.0);
        for (pressure, more) in self.pressure.iter_mut().zip(&more) {
            *pressure = if self.halves { 0.5 * *pressure } else { 0.0 } + more;
        }
        self.speeds = speeds;
    }
}

#[test]
fn the_gpu_does_the_same_as_the_cpu() {
    fn check<D: Dim>(n: u32, transport: Transport) {
        let gpu = gpu();
        let axes = D::AXES;
        let mut settings = SmokeSettings::<D>::new(D::per_axis(|_| n), 1.0, 0.4);
        settings.sides = D::per_axis(|_| [Border::Wrap; 2]);
        settings.transport = transport;
        settings.viscosity = 0.02;
        settings.gravity = D::vec(|axis| if axis == 1 { -0.3 } else { 0.0 });
        settings.pressure_rounds = 12;
        settings.stuff_rounds = 1;
        let k = std::f32::consts::TAU / n as f32;
        let start = |at: D::Vec| {
            let wave = |a: usize, more: f32| libm::sinf(k * at[a] + more);
            let last = axes - 1;
            let speed = [
                0.4 * wave(1, 0.3) + 0.2 * wave(last, 1.0),
                0.3 * wave(0, 0.7) * wave(1, 0.0),
                0.3 * wave(0, 2.0) + 0.1 * wave(1, 0.2),
            ];
            let bell = libm::expf(2.0 * wave(0, 0.0) + 2.0 * wave(1, 0.5) - 4.0);
            (D::vec(|axis| speed[axis]), [bell, 0.5 * bell, 0.0])
        };
        let mut plain = Plain {
            axes,
            n: i64::from(n),
            step: 0.4_f32.into(),
            viscosity: 0.02_f32.into(),
            lift: [0.0, 0.3_f32.into(), 0.0],
            halves: transport == Transport::Halves,
            speeds: Vec::new(),
            before: Vec::new(),
            stuff: Vec::new(),
            pressure: vec![0.0; (n as usize).pow(axes as u32)],
            steps: 0,
        };
        for at in plain.cells() {
            let place = |axis: usize| {
                let first = Plain::face(axis);
                D::vec(|a| at[a] as f32 + first[a] as f32)
            };
            plain.speeds.push([0, 1, 2].map(|axis| {
                if axis < axes {
                    start(place(axis)).0[axis].into()
                } else {
                    0.0
                }
            }));
            let [smoke, heat, _] = start(D::vec(|a| at[a] as f32 + 0.5)).1;
            plain.stuff.push([smoke.into(), heat.into()]);
        }
        let first = plain.solve(&plain.speeds);
        let mut speeds = std::mem::take(&mut plain.speeds);
        plain.press(&mut speeds, &first, 1.0);
        plain.before.clone_from(&speeds);
        plain.speeds = speeds;

        let mut smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
        run(&gpu, &mut smoke, 10);
        for _ in 0..10 {
            plain.step();
        }
        let flow = smoke.read_flow(&gpu).expect("the device works");
        let stuff = smoke.read_stuff(&gpu).expect("the device works");
        let mean = plain.pressure.iter().sum::<f64>() / plain.pressure.len() as f64;
        let gpu_mean = flow.iter().map(|(_, p)| f64::from(*p)).sum::<f64>() / flow.len() as f64;
        let mut off = [0.0_f64; 3];
        for (i, at) in plain.cells().enumerate() {
            for axis in 0..axes {
                let high = plain.cell(Plain::next(at, axis, 1));
                let own = 0.5 * (plain.speeds[i][axis] + plain.speeds[high][axis]);
                off[0] = off[0].max((own - f64::from(flow[i].0[axis])).abs());
            }
            for j in 0..2 {
                off[1] = off[1].max((plain.stuff[i][j] - f64::from(stuff[i][j])).abs());
            }
            let pressure = (plain.pressure[i] - mean) / plain.step;
            off[2] = off[2].max((pressure - f64::from(flow[i].1) + gpu_mean).abs());
        }
        println!(
            "{axes}D, {transport:?}: speed {:.1e}, smoke and heat {:.1e}, pressure {:.1e}",
            off[0], off[1], off[2]
        );
        assert!(off[0] < 5e-6 && off[1] < 5e-6 && off[2] < 5e-5);
    }
    check::<D2>(24, Transport::Simple);
    check::<D2>(24, Transport::Halves);
    check::<D3>(16, Transport::Simple);
    check::<D3>(16, Transport::Halves);
}
