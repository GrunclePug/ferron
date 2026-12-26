//! The plain version of light in rich matter: the same method on the CPU with `f64`.

use std::f64::consts::TAU;

use ferron_core::random_at;
use ferron_fields::{Atoms, Dim, Grain, Matter, Rich, Slant};

use crate::maxwell::{Plain, numbers, parts};

type Three = [f64; 3];

fn dot(a: Three, b: Three) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

fn cross(a: Three, b: Three) -> Three {
    std::array::from_fn(|i| {
        let [j, k] = [(i + 1) % 3, (i + 2) % 3];
        a[j] * b[k] - a[k] * b[j]
    })
}

fn unit(a: Three) -> Three {
    let long = libm::sqrt(dot(a, a));
    a.map(|x| x / long)
}

/// A state and how fast it changes, for each edge along each axis or for each face across it.
struct Moving([Vec<[f64; 2]>; 3]);

impl Moving {
    fn new(count: usize) -> Self {
        Self(std::array::from_fn(|_| vec![[0.0; 2]; count]))
    }

    /// Push it on, and give how far it goes in this step. All are for one step.
    fn push(&mut self, c: usize, i: usize, force: f64, friction: f64, stiffness: f64) -> f64 {
        let [moved, fast] = &mut self.0[c][i];
        let half = friction / 2.0;
        *fast = ((1.0 - half) * *fast + force - stiffness * *moved) / (1.0 + half);
        *moved += *fast;
        *fast
    }
}

/// Everything that rich matter remembers.
struct State {
    poles: Vec<Moving>,
    magnetic: Vec<Moving>,
    atoms: Moving,
    /// How many are in levels 1, 2 and 3.
    levels: [Vec<Three>; 3],
    late: Moving,
    /// What the field polarises by more than its first power.
    bent: [Vec<f64>; 3],
    electric: Vec<Moving>,
    permeable: Vec<Moving>,
}

pub struct Strong<'a, D: Dim>(pub Plain<'a, D>);

impl<D: Dim> Strong<'_, D> {
    fn rich(&self, cell: usize) -> Option<&Rich> {
        match self.0.matter(cell) {
            Matter::Rich(rich) => Some(rich),
            _ => None,
        }
    }

    /// The rich matter around an edge, and how much of it there is.
    fn on_edge(&self, cell: usize, c: usize) -> Option<(&Rich, f64)> {
        let found = self.0.settings.matter.iter().enumerate();
        found
            .filter_map(|(number, matter)| match matter {
                Matter::Rich(rich) => Some((&**rich, self.0.share(cell, c, number))),
                _ => None,
            })
            .find(|(_, share)| *share > 0.0)
    }

    /// The matter with magnetic poles on a face, how much of it there is, and which part of the field
    /// that isn't in it belongs to a surface along the face.
    fn on_face(&self, cell: usize, c: usize) -> Option<(&Rich, f64, f64)> {
        let next =
            |cell: Option<usize>, axis, up| cell.and_then(|cell| self.0.next(cell, axis, up));
        let below = (c < D::AXES).then(|| next(Some(cell), c, false)).flatten();
        let Some(below) = below else {
            return self.rich(cell).map(|rich| (rich, 1.0, 0.0));
        };
        let rich = self.rich(cell).or(self.rich(below))?;
        let share = |cell: Option<usize>| {
            let there = cell.and_then(|cell| self.rich(cell));
            f64::from(u8::from(there.is_some_and(|other| other == rich)))
        };
        let [own, other] = [Some(cell), Some(below)].map(share);
        let mut squares = [0.0; 3];
        for (a, square) in squares.iter_mut().enumerate().take(D::AXES) {
            let slope = if a == c {
                own - other
            } else {
                let [low, high] = [false, true]
                    .map(|up| share(next(Some(cell), a, up)) + share(next(Some(below), a, up)));
                (high - low) / 4.0
            };
            *square = slope * slope;
        }
        let all: f64 = squares.iter().sum();
        let mean = (own + other) / 2.0;
        let across = if all > 0.0 { squares[c] / all } else { 0.0 };
        Some((rich, mean, (1.0 - mean) * across))
    }

    /// What the magnetic field in a cell has more than the mean of its faces, because the same flux
    /// goes through both sides of a surface.
    fn own_field(&self, moved: &[Vec<f64>; 3], cell: usize) -> Three {
        std::array::from_fn(|c| {
            if c >= D::AXES {
                return 0.0;
            }
            let at = |cell: Option<usize>| cell.map_or(0.0, |cell| moved[c][cell]);
            let on_face = |cell| (at(Some(cell)) + at(self.0.next(cell, c, false))) / 2.0;
            let above = self.0.next(cell, c, true).map_or(0.0, on_face);
            (on_face(cell) + above) / 2.0 - moved[c][cell]
        })
    }

    fn place(&self, cell: usize) -> Three {
        let [x, y, _] = self.0.size;
        [cell % x, cell / x % y, cell / (x * y)].map(|x| x as f64)
    }

    /// The permittivity on an edge at some time.
    fn permittivity(&self, cell: usize, c: usize, time: f64) -> f64 {
        let Some((rich, share)) = self.on_edge(cell, c) else {
            return self.0.permittivity(cell, c);
        };
        let mean = self.0.mean(cell, c, None, |x| x);
        let mut place = self.place(cell);
        if c < D::AXES {
            place[c] += 0.5;
        }
        let spacing = f64::from(self.0.map.spacing());
        let more = rich.changes.iter().map(|change| {
            let delay = dot(change.delay.to_array().map(f64::from), place) * spacing;
            f64::from(change.by) * change.signal.at(time - delay)
        });
        mean + share * more.sum::<f64>()
    }

    /// The mean of the squares of the other parts of a field around an edge.
    fn beside(&self, field: &[Option<Vec<f64>>; 3], cell: usize, c: usize) -> f64 {
        let mut sum = 0.0;
        for a in (0..3).filter(|&a| a != c) {
            let Some(values) = &field[a] else { continue };
            for (back, on) in [(false, false), (false, true), (true, false), (true, true)] {
                let mut at = Some(cell);
                if back && a < D::AXES {
                    at = at.and_then(|at| self.0.next(at, a, false));
                }
                if on && c < D::AXES {
                    at = at.and_then(|at| self.0.next(at, c, true));
                }
                sum += at.map_or(0.0, |at| values[at] * values[at]) / 4.0;
            }
        }
        sum
    }

    /// The field in the middle of a cell.
    fn middle(&self, field: &[Option<Vec<f64>>; 3], cell: usize, magnetic: bool) -> Three {
        std::array::from_fn(|c| {
            let Some(values) = &field[c] else { return 0.0 };
            let axes = (0..D::AXES).filter(|&axis| (axis == c) == magnetic);
            let mut places = vec![Some(cell)];
            for axis in axes {
                let more: Vec<_> = places
                    .iter()
                    .map(|place| place.and_then(|place| self.0.next(place, axis, true)))
                    .collect();
                places.extend(more);
            }
            let sum: f64 = places.iter().flatten().map(|&place| values[place]).sum();
            sum / places.len() as f64
        })
    }

    /// The axes of the matter in a cell.
    fn axes(&self, grain: Grain, cell: usize) -> [Three; 3] {
        let place = self.place(cell).map(|x| x + 0.5);
        let spacing = f64::from(self.0.map.spacing());
        let away = |centre: ferron_core::glam::Vec3| -> Three {
            let centre = centre.to_array().map(|x| f64::from(x) / spacing);
            std::array::from_fn(|i| {
                if i < D::AXES {
                    place[i] - centre[i]
                } else {
                    0.0
                }
            })
        };
        let [first, third] = match grain {
            Grain::Along { first, third } => {
                [first, third].map(|x| unit(x.to_array().map(f64::from)))
            }
            Grain::Around { centre, axis } => {
                let axis = unit(axis.to_array().map(f64::from));
                let away = away(centre);
                let along = dot(away, axis);
                [
                    unit(std::array::from_fn(|i| away[i] - along * axis[i])),
                    axis,
                ]
            }
            Grain::From { centre } => {
                let away = unit(away(centre));
                let other = if away[2].abs() < 0.9 {
                    [0.0, 0.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                [away, unit(cross(away, other))]
            }
        };
        [first, cross(third, first), third]
    }

    /// Let the poles with a direction in all cells follow a field, and give the current on the edges
    /// or the faces.
    fn turn(
        &self,
        field: &[Option<Vec<f64>>; 3],
        magnetic: bool,
        state: &mut [Moving],
        step: f64,
    ) -> [Vec<f64>; 3] {
        let count = self.0.count();
        let mut out: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; count]);
        let moved: [Vec<f64>; 3] = std::array::from_fn(|c| {
            let all = |cell: usize| state.iter().map(|pole| pole.0[c][cell][0]).sum();
            (0..count).map(all).collect()
        });
        for cell in 0..count {
            let Some(rich) = self.rich(cell) else {
                continue;
            };
            let slants: &[Slant] = if magnetic {
                &rich.permeable
            } else {
                &rich.electric
            };
            let axes = self.axes(rich.grain, cell);
            let mut field = self.middle(field, cell, magnetic);
            if magnetic {
                let more = self.own_field(&moved, cell);
                field = std::array::from_fn(|c| field[c] + more[c]);
            }
            for (slant, state) in slants.iter().zip(&mut *state) {
                let turn = TAU * f64::from(slant.frequency) * step;
                let along: Three = std::array::from_fn(|k| {
                    let strength = f64::from(slant.strengths[k]);
                    let scale = if slant.frequency == 0.0 {
                        step * step
                    } else {
                        turn * turn
                    };
                    strength * scale * dot(axes[k], field)
                });
                for c in 0..3 {
                    let force = (0..3).map(|k| axes[k][c] * along[k]).sum();
                    let friction = f64::from(slant.friction) * step;
                    let current = state.push(c, cell, force, friction, turn * turn);
                    // It goes back to where the field came from.
                    let own = (0..D::AXES).filter(|&axis| (axis == c) == magnetic);
                    let mut places = vec![Some(cell)];
                    for axis in own {
                        let more: Vec<_> = places
                            .iter()
                            .map(|place| place.and_then(|place| self.0.next(place, axis, true)))
                            .collect();
                        places.extend(more);
                    }
                    let share = 1.0 / places.len() as f64;
                    for place in places.into_iter().flatten() {
                        out[c][place] += share * current;
                    }
                }
            }
        }
        out
    }

    /// The curl of a field, with the slopes of the method.
    fn curl(&self, field: &[Option<Vec<f64>>; 3], c: usize, electric: bool) -> Vec<f64> {
        let mut out = vec![0.0; self.0.count()];
        let [a, b] = [(c + 1) % 3, (c + 2) % 3];
        for (axis, other, sign) in [(a, b, 1.0), (b, a, -1.0)] {
            let (true, Some(values)) = (axis < D::AXES, &field[other]) else {
                continue;
            };
            let walls = if electric { other } else { c };
            let slopes = self.0.slopes(values, axis, walls, electric);
            for (out, slope) in out.iter_mut().zip(slopes) {
                *out += sign * slope;
            }
        }
        out
    }

    /// The fields after some steps, and how many atoms are in levels 1, 2 and 3 on each edge.
    pub fn run(&self, start: &[f32], steps: u32) -> (Vec<f64>, [Vec<Three>; 3]) {
        let count = self.0.count();
        let settings = self.0.settings;
        let step = f64::from(settings.time_step);
        let spacing = f64::from(self.0.map.spacing());
        let courant = step * f64::from(settings.light) / spacing;
        let places = parts(settings);
        let mut fields = places.map(|parts| {
            parts.map(|part| {
                part.map(|part| -> Vec<f64> {
                    let values = start[part * count..][..count].iter();
                    values.copied().map(f64::from).collect()
                })
            })
        });
        // There is no field along metal.
        for (c, field) in fields[0].iter_mut().enumerate() {
            for (i, value) in field.iter_mut().flatten().enumerate() {
                if self.0.dead(i, c) {
                    *value = 0.0;
                }
            }
        }
        let several = |many: usize| (0..many).map(|_| Moving::new(count)).collect::<Vec<_>>();
        let mut state = State {
            poles: several(4),
            magnetic: several(4),
            atoms: Moving::new(count),
            levels: std::array::from_fn(|c| {
                let two = |i| self.on_edge(i, c).and_then(|(rich, _)| rich.atoms);
                (0..count)
                    .map(|i| match two(i) {
                        Some(Atoms { two: true, .. }) => [1.0, 0.0, 0.0],
                        _ => [0.0; 3],
                    })
                    .collect()
            }),
            late: Moving::new(count),
            bent: std::array::from_fn(|_| vec![0.0; count]),
            electric: several(4),
            permeable: several(4),
        };
        let crossed = places[0].iter().flatten().count() > 1
            && settings.matter.iter().any(|matter| {
                matches!(matter, Matter::Rich(rich) if rich.kerr != 0.0 || rich.late.is_some())
            });
        for number in 0..steps {
            let turned = self.turn(&fields[1], true, &mut state.permeable, step);
            for c in 0..3 {
                if fields[1][c].is_none() {
                    continue;
                }
                let curl = self.curl(&fields[0], c, true);
                let values = fields[1][c].as_mut().expect("just checked");
                for i in 0..count {
                    let mut change = -courant * curl[i] - turned[c][i];
                    if let Some((rich, share, beside)) = self.on_face(i, c) {
                        let all: f64 = state.magnetic.iter().map(|pole| pole.0[c][i][0]).sum();
                        let field = share * values[i] - beside * all;
                        for (pole, state) in rich.magnetic.iter().zip(&mut state.magnetic) {
                            let [strength, friction, stiffness] = numbers(pole);
                            let force = strength * step * step * field;
                            change -=
                                state.push(c, i, force, friction * step, stiffness * step * step);
                        }
                    }
                    values[i] += change;
                }
            }
            self.pull(&mut fields, &mut state, u64::from(number), crossed, courant);
        }
        let mut values = vec![0.0; start.len()];
        for (field, places) in fields.iter().zip(places) {
            for (field, place) in field.iter().zip(places) {
                if let (Some(field), Some(place)) = (field, place) {
                    values[place * count..][..count].copy_from_slice(field);
                }
            }
        }
        (values, state.levels)
    }

    fn pull(
        &self,
        fields: &mut [[Option<Vec<f64>>; 3]; 2],
        state: &mut State,
        number: u64,
        crossed: bool,
        courant: f64,
    ) {
        let count = self.0.count();
        let step = f64::from(self.0.settings.time_step);
        let volume = libm::pow(f64::from(self.0.map.spacing()), D::AXES as f64);
        let several = fields[0].iter().flatten().count() as f64;
        let turned = self.turn(&fields[0], false, &mut state.electric, step);
        let old = fields[0].clone();
        // All that there will be, by axis and cell, and then what the others make of it.
        let mut sums: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; count]);
        let mut guess = old.clone();
        let mut next = old.clone();
        let rounds = if crossed { 2 } else { 1 };
        for round in 0..rounds {
            for c in 0..3 {
                let Some(electric) = &old[c] else { continue };
                let curl = self.curl(&fields[1], c, false);
                for i in 0..count {
                    if self.0.dead(i, c) {
                        continue;
                    }
                    let rich = self.on_edge(i, c);
                    let loss = self.0.loss(i, c) * step;
                    let field = electric[i];
                    if round == 0 {
                        let mut change = courant * curl[i] - turned[c][i];
                        if let Some((rich, share)) = rich {
                            for (pole, state) in rich.poles.iter().zip(&mut state.poles) {
                                let [strength, friction, stiffness] = numbers(pole);
                                let force = strength * step * step * share * field;
                                change -= state.push(
                                    c,
                                    i,
                                    force,
                                    friction * step,
                                    stiffness * step * step,
                                );
                            }
                            if let Some(atoms) = rich.atoms {
                                let [strength, friction, stiffness] = numbers(&atoms.pole());
                                let [one, two, _] = state.levels[c][i];
                                let mut force =
                                    strength * step * step * share * (one - two) * field;
                                if atoms.density.is_finite() {
                                    let key = [atoms.seed, number as u32];
                                    let random = random_at(key, [i as u32, c as u32])[0] >> 8;
                                    let random = f64::from(random) / 16_777_216.0 - 0.5;
                                    let photon = f64::from(atoms.energy)
                                        / (f64::from(atoms.density) * volume);
                                    let spread = 2.0 * friction * step * strength * step * step;
                                    let many = share * two.max(0.0);
                                    force += libm::sqrt(12.0 * spread * photon * many) * random;
                                }
                                change -= state.atoms.push(
                                    c,
                                    i,
                                    force,
                                    friction * step,
                                    stiffness * step * step,
                                );
                            }
                        }
                        let time = number as f64 * step;
                        let own = if crossed {
                            state.bent[c][i]
                        } else {
                            self.bent(rich, c, field, 0.0, state.late.0[c][i][0])
                        };
                        sums[c][i] =
                            (self.permittivity(i, c, time) - loss / 2.0) * field + own + change;
                        if let Some((rich, _)) = rich
                            && let Some(late) = rich.late
                        {
                            let turn = TAU * f64::from(late.frequency) * step;
                            let bright = field * field + self.beside(&old, i, c);
                            let friction = f64::from(late.friction) * step;
                            state
                                .late
                                .push(c, i, turn * turn * bright, friction, turn * turn);
                        }
                    }
                    let beside = if crossed {
                        self.beside(if round == 0 { &old } else { &guess }, i, c)
                    } else {
                        0.0
                    };
                    let time = (number + 1) as f64 * step;
                    let permittivity = self.permittivity(i, c, time) + loss / 2.0;
                    // Bisection finds the field that makes this sum. It grows with the field in this range.
                    let far = state.late.0[c][i][0];
                    let off =
                        |x: f64| permittivity * x + self.bent(rich, c, x, beside, far) - sums[c][i];
                    let (mut low, mut high) = (-6.0, 6.0);
                    for _ in 0..60 {
                        let middle = (low + high) / 2.0;
                        if off(middle) < 0.0 {
                            low = middle;
                        } else {
                            high = middle;
                        }
                    }
                    let found = (low + high) / 2.0;
                    if round + 1 == rounds {
                        if crossed {
                            state.bent[c][i] = sums[c][i] - permittivity * found;
                        }
                        if let Some((rich, share)) = rich
                            && let Some(atoms) = rich.atoms
                        {
                            let current = state.atoms.0[c][i][1];
                            let work = (field + found) / 2.0 * current;
                            let energy = f64::from(atoms.energy) / several;
                            state.levels[c][i] =
                                jump(&atoms, state.levels[c][i], work / energy / share, step);
                        }
                    }
                    next[c].as_mut().expect("the same parts")[i] = found;
                }
            }
            guess = next.clone();
        }
        fields[0] = next;
    }

    /// What a field polarises by more than its first power.
    fn bent(&self, rich: Option<(&Rich, f64)>, c: usize, x: f64, beside: f64, late: f64) -> f64 {
        let Some((rich, share)) = rich else {
            return 0.0;
        };
        let late = rich.late.map_or(0.0, |l| f64::from(l.strength) * late);
        let cube = f64::from(rich.kerr) * (x * x + beside);
        share * x * (f64::from(rich.square[c]) * x + cube + late)
    }
}

/// How many atoms are in each level after a step.
fn jump(atoms: &Atoms, [one, two, three]: Three, up: f64, step: f64) -> Three {
    let [a, b, c] = atoms.stays.map(|time| step / f64::from(time) / 2.0);
    let c = if atoms.two { 0.0 } else { c };
    let ground = 1.0 - one - two - three;
    let pumped = f64::from(atoms.pump) * step * ground;
    let new_three = ((1.0 - a) * three + pumped) / (1.0 + a);
    let new_two = ((1.0 - b) * two + a * (three + new_three) + up) / (1.0 + b);
    let new_one = ((1.0 - c) * one + b * (two + new_two) - up) / (1.0 + c);
    [new_one, new_two, new_three]
}
