//! Light against a plain version and against formulas.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Atoms, Beam, Change, D2, D3, Dim, Edge, Envelope, FieldError, Gate, Grain, Late, Map, Matter,
    Maxwell, MaxwellSettings, MaxwellSource, Polarisation, Pole, Rich, Shape, Signal, Slant,
    Stencil, Weights, known,
};
use ferron_gpu::GpuContext;

use crate::common::{
    Complex, Line, both_ways, close, lavapipe, lines, noise, read, sizes, submit, tone, worst,
};

const WIDE: Stencil = Stencil::Wide { shortest: 4.0 };

/// A closed metal box with steps of some part of the longest.
pub fn cavity<D: Dim>(matter: Vec<Matter>, stencil: Stencil, part: f32) -> MaxwellSettings<D> {
    let mut settings = MaxwellSettings::new(matter, 1.0);
    settings.edges = D::per_axis(|_| [Edge::Wall; 2]);
    settings.stencil = stencil;
    settings.time_step = part * settings.longest_time_step(1.0);
    settings
}

pub fn run<D: Dim>(gpu: &GpuContext, maxwell: &mut Maxwell<D>, steps: u32) {
    submit(gpu, |encoder| maxwell.encode(gpu, encoder, steps));
}

/// Where the parts of both fields are among the values.
pub fn parts<D: Dim>(settings: &MaxwellSettings<D>) -> [[Option<usize>; 3]; 2] {
    let [out, flat] = [[None, None, Some(0)], [Some(1), Some(2), None]];
    match (D::AXES, settings.polarisation) {
        (3, _) => [[Some(0), Some(1), Some(2)], [Some(3), Some(4), Some(5)]],
        (_, Polarisation::Across) => [out, flat],
        (_, Polarisation::Within) => [flat, out],
    }
}

/// Strength, friction and stiffness.
pub fn numbers(pole: &Pole) -> [f64; 3] {
    let square = |frequency: f32| {
        let w = TAU * f64::from(frequency);
        w * w
    };
    match *pole {
        Pole::Drude { plasma, friction } => [square(plasma), f64::from(friction), 0.0],
        Pole::Lorentz {
            strength,
            frequency,
            friction,
        } => {
            let stiffness = square(frequency);
            [
                f64::from(strength) * stiffness,
                f64::from(friction),
                stiffness,
            ]
        }
    }
}

/// The same method on the CPU with `f64`. Cells hold one material each, and those with poles don't
/// touch others with poles.
pub struct Plain<'a, D: Dim> {
    pub settings: &'a MaxwellSettings<D>,
    pub map: &'a Map<D>,
    pub size: [usize; 3],
    pub weights: Weights,
}

impl<D: Dim> Plain<'_, D> {
    pub fn count(&self) -> usize {
        self.size.iter().product()
    }

    /// The cell next to another one, or nothing at the walls around the grid.
    pub fn next(&self, cell: usize, axis: usize, up: bool) -> Option<usize> {
        let strides = [1, self.size[0], self.size[0] * self.size[1]];
        let at = cell / strides[axis] % self.size[axis];
        let last = self.size[axis] - 1;
        let wraps = self.settings.edges[axis][0] == Edge::Wrap;
        match (up, at) {
            (true, at) if at < last => Some(cell + strides[axis]),
            (false, at) if at > 0 => Some(cell - strides[axis]),
            (true, _) => wraps.then(|| cell - last * strides[axis]),
            (false, _) => wraps.then(|| cell + last * strides[axis]),
        }
    }

    /// The cells around an edge along axis `c`, and on which side of it they are along the others.
    fn around(&self, cell: usize, c: usize) -> Vec<(Option<usize>, [bool; 3])> {
        let mut around = vec![(Some(cell), [true; 3])];
        for axis in (0..D::AXES).filter(|&axis| axis != c) {
            let below: Vec<_> = around
                .iter()
                .map(|&(cell, mut side)| {
                    side[axis] = false;
                    (cell.and_then(|cell| self.next(cell, axis, false)), side)
                })
                .collect();
            around.extend(below);
        }
        around
    }

    pub fn matter(&self, cell: usize) -> &Matter {
        &self.settings.matter[usize::from(self.map.material(cell))]
    }

    pub fn dead(&self, cell: usize, c: usize) -> bool {
        self.around(cell, c)
            .iter()
            .any(|(cell, _)| cell.is_none_or(|cell| *self.matter(cell) == Matter::Metal))
    }

    /// The mean of a function of the permittivity in cells around an edge that aren't metal.
    pub fn mean(
        &self,
        cell: usize,
        c: usize,
        side: Option<(usize, bool)>,
        of: fn(f64) -> f64,
    ) -> f64 {
        let (mut sum, mut many) = (0.0, 0.0);
        for (cell, sides) in self.around(cell, c) {
            if side.is_some_and(|(axis, up)| sides[axis] != up) {
                continue;
            }
            let permittivity = match cell.map(|cell| self.matter(cell)) {
                Some(Matter::Clear { permittivity, .. }) => *permittivity,
                Some(Matter::Rich(rich)) => rich.permittivity,
                Some(Matter::Metal) | None => continue,
            };
            sum += of(f64::from(permittivity));
            many += 1.0;
        }
        if many == 0.0 { 0.0 } else { sum / many }
    }

    /// How much of the cells around an edge is one material.
    pub fn share(&self, cell: usize, c: usize, material: usize) -> f64 {
        let around = self.around(cell, c);
        let same = around.iter().filter(|(cell, _)| {
            cell.is_some_and(|cell| usize::from(self.map.material(cell)) == material)
        });
        same.count() as f64 / around.len() as f64
    }

    /// The conductivity on an edge.
    pub fn loss(&self, cell: usize, c: usize) -> f64 {
        let each = self.settings.matter.iter().enumerate();
        each.map(|(number, matter)| {
            let conductivity = match matter {
                Matter::Clear { conductivity, .. } => *conductivity,
                Matter::Rich(rich) => rich.conductivity,
                Matter::Metal => 0.0,
            };
            self.share(cell, c, number) * f64::from(conductivity)
        })
        .sum()
    }

    /// The permittivity on an edge.
    pub fn permittivity(&self, cell: usize, c: usize) -> f64 {
        let mean = self.mean(cell, c, None, |x| x);
        let has_poles = |(number, matter): (usize, &Matter)| {
            matches!(matter, Matter::Clear { poles, .. } if !poles.is_empty())
                && self.share(cell, c, number) > 0.0
        };
        if self.settings.matter.iter().enumerate().any(has_poles) {
            return mean;
        }
        let across: Vec<f64> = (0..D::AXES)
            .map(|axis| {
                if axis == c {
                    let [above, below] = [true, false].map(|up| self.next(cell, axis, up));
                    let mean = |cell: Option<usize>, other: usize| {
                        self.mean(cell.unwrap_or(other), c, None, |x| x)
                    };
                    (mean(above, cell) - mean(below, cell)) / 2.0
                } else {
                    let side = |up| self.mean(cell, c, Some((axis, up)), |x| x);
                    side(true) - side(false)
                }
            })
            .collect();
        let square: f64 = across.iter().map(|x| x * x).sum();
        if square == 0.0 {
            return mean;
        }
        let through = if c < D::AXES {
            across[c] * across[c] / square
        } else {
            0.0
        };
        1.0 / (through * self.mean(cell, c, None, |x| 1.0 / x) + (1.0 - through) / mean)
    }

    /// Slopes of a part along an axis. `up` for those in the middle of values on faces.
    pub fn slopes(&self, values: &[f64], axis: usize, electric: usize, up: bool) -> Vec<f64> {
        let weights = self.weights;
        let mut out = vec![0.0; values.len()];
        lines(self.size, axis, |cells| {
            let line = Line {
                walls: cells
                    .iter()
                    .map(|&cell| self.dead(cell, electric))
                    .collect(),
                wraps: self.settings.edges[axis][0] == Edge::Wrap,
            };
            let values: Vec<f64> = cells.iter().map(|&cell| values[cell]).collect();
            let slopes = if up {
                line.of_faces(&values, weights.values())
            } else {
                line.of_middles(&values, weights.values())
            };
            cells
                .iter()
                .zip(slopes)
                .for_each(|(&cell, slope)| out[cell] = slope);
        });
        out
    }

    fn run(&self, start: &[f32], steps: u32) -> Vec<f64> {
        let count = self.count();
        let mut values: Vec<f64> = start.iter().copied().map(f64::from).collect();
        let step = f64::from(self.settings.time_step);
        let courant = step * f64::from(self.settings.light) / f64::from(self.map.spacing());
        let [electric, magnetic] = parts(self.settings);
        // Current and polarisation of each part, pole and cell.
        let mut poles = vec![[0.0; 2]; count * 3 * 4];
        let part = |values: &[f64], part: usize| values[part * count..][..count].to_vec();
        for _ in 0..steps {
            for (c, own) in magnetic.iter().enumerate() {
                let Some(own) = own else { continue };
                let [a, b] = [(c + 1) % 3, (c + 2) % 3];
                for (axis, other, sign) in [(a, b, 1.0), (b, a, -1.0)] {
                    let (true, Some(from)) = (axis < D::AXES, electric[other]) else {
                        continue;
                    };
                    let slopes = self.slopes(&part(&values, from), axis, other, true);
                    for (i, slope) in slopes.iter().enumerate() {
                        values[own * count + i] -= sign * courant * slope;
                    }
                }
            }
            for (c, own) in electric.iter().enumerate() {
                let Some(own) = own else { continue };
                let [a, b] = [(c + 1) % 3, (c + 2) % 3];
                let mut change = vec![0.0; count];
                for (axis, other, sign) in [(a, b, 1.0), (b, a, -1.0)] {
                    let (true, Some(from)) = (axis < D::AXES, magnetic[other]) else {
                        continue;
                    };
                    let slopes = self.slopes(&part(&values, from), axis, c, false);
                    for (change, slope) in change.iter_mut().zip(slopes) {
                        *change += sign * courant * slope;
                    }
                }
                for i in 0..count {
                    let value = &mut values[own * count + i];
                    if self.dead(i, c) {
                        *value = 0.0;
                        continue;
                    }
                    let mut loss = 0.0;
                    for (number, matter) in self.settings.matter.iter().enumerate() {
                        let share = self.share(i, c, number);
                        let Matter::Clear {
                            conductivity,
                            poles: all,
                            ..
                        } = matter
                        else {
                            continue;
                        };
                        if share == 0.0 {
                            continue;
                        }
                        loss += share * f64::from(*conductivity) * step;
                        for (k, pole) in all.iter().enumerate() {
                            let [strength, friction, stiffness] = numbers(pole);
                            let [current, moved] = &mut poles[(c * 4 + k) * count + i];
                            let force = share * strength * *value - stiffness * *moved;
                            let friction = friction * step / 2.0;
                            *current = ((1.0 - friction) * *current + force * step * step)
                                / (1.0 + friction);
                            *moved += *current;
                            change[i] -= *current;
                        }
                    }
                    let permittivity = self.permittivity(i, c);
                    let loss = loss / permittivity / 2.0;
                    *value = ((1.0 - loss) * *value + change[i] / permittivity) / (1.0 + loss);
                }
            }
        }
        values
    }
}

/// Something with all that a material can have.
fn odd() -> Matter {
    Matter::Clear {
        permittivity: 1.7,
        conductivity: 0.03,
        poles: vec![
            Pole::Lorentz {
                strength: 0.8,
                frequency: 0.11,
                friction: 0.05,
            },
            Pole::Drude {
                plasma: 0.07,
                friction: 0.02,
            },
        ],
    }
}

fn matches_the_plain_version<D: Dim>(
    size: D::PerAxis<u32>,
    stencil: Stencil,
    polarisation: Polarisation,
    edges: [Edge; 3],
) {
    let gpu = lavapipe();
    let matter = vec![Matter::empty(), Matter::Metal, Matter::glass(1.6), odd()];
    let mut settings = cavity::<D>(matter, stencil, 0.9);
    settings.polarisation = polarisation;
    settings.edges = D::per_axis(|axis| [edges[axis]; 2]);
    let mut map = Map::<D>::new(size, 1.0);
    let upper = map.upper();
    let block = |from: f32, to: f32| Shape::Block {
        lower: D::vec(|axis| (from * upper[axis]).round()),
        upper: D::vec(|axis| (to * upper[axis]).round()),
    };
    map.fill(2, &block(0.5, 1.0));
    map.fill(1, &block(0.35, 0.6));
    map.fill(3, &block(0.0, 0.3));
    let sizes = sizes(&map);
    let count: usize = sizes.iter().product();
    let start = noise(3, count * (D::AXES * 3 - 3));
    let steps = 25;
    let plain = Plain {
        settings: &settings,
        map: &map,
        size: sizes,
        weights: settings.weights(map.spacing()),
    };
    let mut expected = plain.run(&start, steps);
    let mut maxwell = Maxwell::new(&gpu, settings.clone(), map.clone()).expect("valid settings");
    submit(&gpu, |encoder| {
        maxwell
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        maxwell.encode(&gpu, encoder, steps);
    });
    let mut got = read(&gpu, maxwell.values(), 0, start.len());
    // What is in metal doesn't matter.
    for (c, part) in parts(&settings)[0].iter().enumerate() {
        for i in (0..count).filter(|&i| plain.dead(i, c)) {
            if let Some(part) = part {
                expected[part * count + i] = 0.0;
                got[part * count + i] = 0.0;
            }
        }
    }
    let (off, most) = worst(&expected, &got);
    println!(
        "{}D {polarisation:?} {stencil:?}: {off:.1e} of {most:.2}",
        D::AXES
    );
    assert!(off < 6e-6 * most, "{off:e} of {most}");
}

#[test]
fn gpu_and_cpu_agree() {
    use Edge::{Wall, Wrap};
    use Polarisation::{Across, Within};
    for stencil in [Stencil::Simple, WIDE] {
        matches_the_plain_version::<D2>([50, 33], stencil, Across, [Wall; 3]);
        matches_the_plain_version::<D2>([33, 40], stencil, Within, [Wrap, Wall, Wall]);
        matches_the_plain_version::<D3>([17, 14, 16], stencil, Across, [Wall, Wrap, Wrap]);
    }
}

/// A plane wave at time 0, as exactly as the grid can hold it. `wave` has its radians for each
/// length, `index` is that of the material, and `envelope` says how strong it is where.
pub fn plane<D: Dim>(
    settings: &MaxwellSettings<D>,
    map: &Map<D>,
    wave: [f64; 3],
    index: f64,
    towards: [f64; 3],
    envelope: impl Fn([f64; 3]) -> f64,
) -> (Vec<f32>, f64) {
    let weights = settings.weights(1.0);
    let steep = wave.map(|k| {
        let slope = |(j, w): (usize, &f64)| 2.0 * w * libm::sin((j as f64 + 0.5) * k);
        weights.values().iter().enumerate().map(slope).sum::<f64>()
    });
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [0, 1, 2].map(|c| {
            let [i, j] = [(c + 1) % 3, (c + 2) % 3];
            a[i] * b[j] - a[j] * b[i]
        })
    };
    // The electric field has to be across the wave as the grid sees it.
    let along = dot(towards, steep) / dot(steep, steep);
    let electric = [0, 1, 2].map(|c| towards[c] - along * steep[c]);
    let electric = electric.map(|x| x / libm::sqrt(dot(electric, electric)));
    let step = f64::from(settings.time_step);
    let turn = 2.0 * libm::asin(step / index / 2.0 * libm::sqrt(dot(steep, steep)));
    let magnetic = cross(steep, electric).map(|x| x * step / (2.0 * libm::sin(turn / 2.0)));
    let size = sizes(map);
    let count: usize = size.iter().product();
    let mut start = vec![0.0; count * (D::AXES * 3 - 3)];
    let way = wave.map(|k| k / libm::sqrt(dot(wave, wave)));
    for (field, strength) in [electric, magnetic].iter().enumerate() {
        for (c, strength) in strength.iter().enumerate() {
            let Some(part) = parts(settings)[field][c] else {
                continue;
            };
            for i in 0..count {
                let cell = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
                let place = std::array::from_fn(|axis| {
                    let on_face = (axis == c) == (field == 1);
                    let seat = if on_face || axis >= D::AXES { 0.0 } else { 0.5 };
                    cell[axis] as f64 + seat
                });
                // The magnetic field is half a step behind.
                let behind = field as f64 * turn / 2.0;
                let ahead = field as f64 * step / index / 2.0;
                let then = std::array::from_fn(|axis| place[axis] + way[axis] * ahead);
                let value = libm::cos(dot(wave, place) + behind) * envelope(then);
                start[part * count + i] = (strength * value) as f32;
            }
        }
    }
    (start, turn)
}

fn check_speed<D: Dim>(stencil: Stencil, polarisation: Polarisation, turns: [u32; 3], side: u32) {
    let gpu = lavapipe();
    let index = 1.3;
    let mut settings = cavity::<D>(vec![Matter::glass(index as f32)], stencil, 0.7);
    settings.edges = D::per_axis(|_| [Edge::Wrap; 2]);
    settings.polarisation = polarisation;
    let map = Map::<D>::new(D::per_axis(|_| side), 1.0);
    let wave = turns.map(|turns| TAU * f64::from(turns) / f64::from(side));
    let steep = libm::sqrt(wave.iter().map(|k| k * k).sum::<f64>());
    let towards = if D::AXES == 3 {
        [0.3, -0.2, 0.9]
    } else {
        match polarisation {
            Polarisation::Across => [0.0, 0.0, 1.0],
            Polarisation::Within => [0.3, 0.7, 0.0],
        }
    };
    let (start, turn) = plane(&settings, &map, wave, index, towards, |_| 1.0);
    let expected = settings.weights(1.0).speed(
        f64::from(settings.time_step) / index,
        wave.map(|k| k / steep),
        TAU / steep,
    );
    let goes = turn / steep / (f64::from(settings.time_step) / index);
    assert!((goes / expected - 1.0).abs() < 1e-6, "{goes} {expected}");
    let steps = 200;
    // The strongest part of the electric field.
    let count = map.cells().len();
    let strength = |part: usize| {
        start[part * count..][..count]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
    };
    let (c, first) = parts(&settings)[0]
        .iter()
        .enumerate()
        .filter_map(|(c, part)| part.map(|part| (c, part)))
        .max_by(|a, b| strength(a.1).total_cmp(&strength(b.1)))
        .expect("there is an electric field");
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    submit(&gpu, |encoder| {
        maxwell
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        maxwell.encode(&gpu, encoder, steps);
    });
    let side = side as usize;
    let got = read(&gpu, maxwell.values(), first * count, count);
    let mut sums = [Complex(0.0, 0.0); 2];
    for i in 0..count {
        let cell = [i % side, i / side % side, i / side / side];
        let phase: f64 = (0..3)
            .map(|a| wave[a] * (cell[a] as f64 + if a == c { 0.5 } else { 0.0 }))
            .sum();
        sums[0] = sums[0] + Complex::turned(-phase).times(f64::from(start[first * count + i]));
        sums[1] = sums[1] + Complex::turned(-phase).times(got[i]);
    }
    let ratio = sums[1] / sums[0];
    let turned = f64::from(steps) * turn;
    let off = libm::remainder(-libm::atan2(ratio.1, ratio.0) - turned, TAU) / turned;
    println!(
        "{}D {polarisation:?} {stencil:?}, {:.1} cells: speed {expected:.6}, off by {off:.1e}, \
         amplitude {:.6}",
        D::AXES,
        TAU / steep,
        ratio.size()
    );
    assert!(off.abs() < 2e-7 && (ratio.size() - 1.0).abs() < 1e-5);
}

#[test]
fn waves_go_as_fast_as_the_method_says() {
    for stencil in [Stencil::Simple, WIDE] {
        for polarisation in [Polarisation::Across, Polarisation::Within] {
            for turns in [[2, 0, 0], [5, 5, 0], [3, 7, 0]] {
                check_speed::<D2>(stencil, polarisation, turns, 32);
            }
        }
        for turns in [[4, 0, 0], [2, 2, 2], [1, 3, 2]] {
            check_speed::<D3>(stencil, Polarisation::Across, turns, 16);
        }
    }
}

/// The frequency of a wave that stands in a closed metal box, compared with the formula.
fn resonance<D: Dim>(
    stencil: Stencil,
    polarisation: Polarisation,
    size: D::PerAxis<u32>,
    halves: [u32; 3],
) -> f64 {
    let gpu = lavapipe();
    let mut settings = cavity::<D>(vec![Matter::empty()], stencil, 0.5);
    settings.polarisation = polarisation;
    let step = f64::from(settings.time_step);
    let map = Map::<D>::new(size, 1.0);
    let size = sizes(&map);
    let count: usize = size.iter().product();
    let steep: [f64; 3] = std::array::from_fn(|a| PI * f64::from(halves[a]) / size[a] as f64);
    let mut start = vec![0.0; count * (D::AXES * 3 - 3)];
    // The field across the last axis: zero on the walls it is along.
    let mut places = vec![];
    for i in 0..count {
        let cell = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
        let [x, y] = [0, 1].map(|a| steep[a] * cell[a] as f64);
        let [half_x, half_y] = [0, 1].map(|a| steep[a] * (cell[a] as f64 + 0.5));
        match (D::AXES, polarisation) {
            (2, Polarisation::Within) => {
                start[count + i] = (libm::cos(half_x) * libm::sin(y) * steep[1]) as f32;
                start[2 * count + i] = (-libm::sin(x) * libm::cos(half_y) * steep[0]) as f32;
                places.push(start[count + i].abs());
            }
            (axes, _) => {
                let part = if axes == 3 { 2 } else { 0 };
                start[part * count + i] = (libm::sin(x) * libm::sin(y)) as f32;
                places.push(start[part * count + i].abs());
            }
        }
    }
    // Listen where it is strong.
    let loudest = (0..count)
        .max_by(|&a, &b| places[a].total_cmp(&places[b]))
        .expect("there are cells");
    let at = [
        loudest % size[0],
        loudest / size[0] % size[1],
        loudest / size[0] / size[1],
    ];
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    let axis = if polarisation == Polarisation::Within {
        0
    } else {
        2
    };
    maxwell.set_antennas(&gpu, &[D::vec(|a| at[a] as f32 + 0.5)], axis, 1500);
    submit(&gpu, |encoder| {
        maxwell
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        maxwell.encode(&gpu, encoder, 1500);
    });
    let heard = read(&gpu, maxwell.heard(), 0, 1500);
    let times: Vec<f64> = heard
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[0] < 0.0 && pair[1] >= 0.0)
        .map(|(i, pair)| (i as f64 + pair[0] / (pair[0] - pair[1])) * step)
        .collect();
    let (first, last) = (times[0], times[times.len() - 1]);
    let frequency = (times.len() - 1) as f64 / (last - first);
    frequency / known::resonance(1.0, &halves, &size.map(|x| x as f64)) - 1.0
}

#[test]
fn metal_boxes_ring_at_the_right_pitch() {
    use Polarisation::{Across, Within};
    for (stencil, limit) in [(Stencil::Simple, 0.02), (WIDE, 1.2e-3)] {
        for (name, off) in [
            ("2D", resonance::<D2>(stencil, Across, [40, 30], [4, 3, 0])),
            ("2D", resonance::<D2>(stencil, Within, [40, 30], [4, 3, 0])),
            ("2D", resonance::<D2>(stencil, Within, [40, 30], [2, 5, 0])),
            (
                "3D",
                resonance::<D3>(stencil, Across, [20, 16, 6], [2, 2, 0]),
            ),
        ] {
            println!("{name} {stencil:?}: off by {off:.1e}");
            assert!(off.abs() < limit, "{off:e}");
        }
    }
    let [coarse, fine] =
        [1, 2].map(|n| resonance::<D2>(Stencil::Simple, Across, [20 * n, 16 * n], [2, 1, 0]));
    println!("order: {:.3}", libm::log2(coarse / fine));
    assert!((libm::log2(coarse / fine) - 2.0).abs() < 0.03);
}

/// The share of the energy that a glass surface sends back, the share that goes on, and the sine
/// of the angle at which it does. A long packet of waves falls on it in a space that repeats
/// across. `long` says how many cells a wave has, and `sine` how slanted it is.
fn bounce(polarisation: Polarisation, long: f64, sine: f64) -> (f64, f64, f64) {
    let gpu = lavapipe();
    let glass = 1.5;
    let mut settings = cavity::<D2>(
        vec![Matter::empty(), Matter::glass(glass as f32)],
        WIDE,
        0.8,
    );
    settings.edges = [[Edge::Open; 2], [Edge::Wrap; 2]];
    settings.polarisation = polarisation;
    // Three waves, and half of that for the packet, twice to each side of the surface.
    let packet = 3.0 * long;
    let half = (9.0 * packet) as usize;
    let [wide, high] = [2 * half, 60];
    let mut map = Map::<D2>::new([wide as u32, high as u32], 1.0);
    map.fill(
        1,
        &Shape::Half {
            at: Vec2::new(half as f32, 0.0),
            normal: -Vec2::X,
        },
    );
    let steep = TAU / long;
    let up = steep * sine;
    let cosine = libm::sqrt(1.0 - sine * sine);
    let wave = [steep * cosine, up, 0.0];
    let towards = match polarisation {
        Polarisation::Across => [0.0, 0.0, 1.0],
        Polarisation::Within => [-sine, cosine, 0.0],
    };
    let begin = 4.6 * packet;
    let (start, _) = plane(&settings, &map, wave, 1.0, towards, |place| {
        let far = (place[0] - begin) / packet;
        libm::exp(-far * far)
    });
    let steps = (9.2 * packet / cosine / f64::from(settings.time_step)) as u32;
    let mut maxwell = Maxwell::new(&gpu, settings.clone(), map).expect("valid settings");
    submit(&gpu, |encoder| {
        maxwell
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        maxwell.encode(&gpu, encoder, steps);
    });
    let got = read(&gpu, maxwell.values(), 0, start.len());
    let count = wide * high;
    let energy = |values: &dyn Fn(usize) -> f64, left: bool| -> f64 {
        let cells = (0..count).filter(|i| (i % wide < half) == left);
        cells
            .map(|i| {
                let part = |part: usize| values(part * count + i) * values(part * count + i);
                let [electric, magnetic] = match polarisation {
                    Polarisation::Across => [part(0), part(1) + part(2)],
                    Polarisation::Within => [part(1) + part(2), part(0)],
                };
                let glass = if left { 1.0 } else { glass * glass };
                glass * electric + magnetic
            })
            .sum()
    };
    let before = energy(&|i| f64::from(start[i]), true);
    let [back, on] = [true, false].map(|left| energy(&|i| got[i], left) / before);
    // How the phase goes on in the glass from one column to the next. Up, it is as before.
    let column = |x: usize| {
        (0..high).fold(Complex(0.0, 0.0), |sum, y| {
            sum + Complex::turned(-up * y as f64).times(got[y * wide + x])
        })
    };
    let mut sum = Complex(0.0, 0.0);
    for x in half + 10..wide - 20 {
        let [here, next] = [column(x), column(x + 1)];
        sum = sum + next * Complex(here.0, -here.1);
    }
    let along = libm::atan2(sum.1, sum.0);
    (back, on, up / libm::hypot(up, along))
}

/// Compare with the formulas for some angles. `which` is the place of this polarisation in what
/// [`known::fresnel`] returns.
fn check_glass(polarisation: Polarisation, which: usize) {
    for sine in [0.0, 0.4, 0.8] {
        let expected = known::fresnel(1.0, 1.5, sine)[which];
        let off = [12.0, 24.0].map(|long| {
            let (back, on, beyond) = bounce(polarisation, long, sine);
            println!(
                "{polarisation:?}, sine {sine}, {long} cells: {back:.4} comes back, {expected:.4}; \
                 {on:.4} goes on"
            );
            assert!((back + on - 1.0).abs() < 3e-3, "{}", back + on);
            if sine > 0.0 {
                let expected = known::snell(1.0, 1.5, sine);
                close("sine in the glass", beyond, expected, 5e-3);
            }
            back - expected
        });
        assert!(off[0].abs() < 0.02 && off[1].abs() < 0.005, "{off:?}");
    }
}

#[test]
fn glass_bends_light_as_fresnel_and_snell_say() {
    check_glass(Polarisation::Across, 0);
}

#[test]
fn glass_bends_the_other_polarisation_too() {
    check_glass(Polarisation::Within, 1);
}

/// What comes back from open edges, compared with the strongest that got there.
fn echo<D: Dim>(polarisation: Polarisation, small: u32, large: u32, steps: u32, wave: f32) -> f64 {
    let gpu = lavapipe();
    let near = small as f32 / 2.0 - 11.5;
    let [small, large] = [small, large].map(|size| {
        let mut settings = MaxwellSettings::<D>::new(vec![Matter::empty()], 1.0);
        settings.polarisation = polarisation;
        let middle = size as f32 / 2.0 + 0.5;
        let map = Map::<D>::new(D::per_axis(|_| size), 1.0);
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        let dipole = MaxwellSource::Dipole {
            at: D::vec(|_| middle),
            towards: Vec3::Y,
            moment: 1.0,
            signal: Signal::burst(1.0 / wave, 0.6),
        };
        maxwell.set_sources(&gpu, &[dipole]);
        let beside = D::vec(|axis| middle + if axis == 0 { near } else { 0.0 });
        maxwell.set_antennas(&gpu, &[beside, D::vec(|_| middle + near)], 1, steps);
        run(&gpu, &mut maxwell, steps);
        read(&gpu, maxwell.heard(), 0, steps as usize * 2)
    });
    let (off, most) = worst(&large, &small);
    off / most
}

#[test]
fn open_edges_send_little_back() {
    use Polarisation::{Across, Within};
    // In the first flat one, the current across the plane has no part along y.
    for (name, off, limit) in [
        ("2D, 6 cells", echo::<D2>(Within, 64, 320, 500, 6.0), 2e-3),
        ("2D, 20 cells", echo::<D2>(Within, 64, 320, 500, 20.0), 2e-3),
        ("3D, 6 cells", echo::<D3>(Across, 40, 100, 200, 6.0), 2e-3),
    ] {
        println!("{name}: {off:.1e}, or {:.0} dB", 20.0 * libm::log10(off));
        assert!(off < limit, "{off:e}");
    }
}

/// The field everywhere as a wave in time, from what it is now and a quarter of a period later.
fn as_waves<D: Dim>(
    gpu: &GpuContext,
    maxwell: &mut Maxwell<D>,
    part: usize,
    period: u32,
) -> Vec<Complex> {
    let count = maxwell.map().cells().len();
    let now = read(gpu, maxwell.values(), part * count, count);
    run(gpu, maxwell, period / 4);
    let then = read(gpu, maxwell.values(), part * count, count);
    now.into_iter()
        .zip(then)
        .map(|(a, b)| Complex(a, b))
        .collect()
}

#[test]
fn a_dipole_shines_as_hertz_said() {
    let gpu = lavapipe();
    let mut settings = MaxwellSettings::<D3>::new(vec![Matter::empty()], 1.0);
    // Waves of 10 cells, and 40 steps for each.
    settings.time_step = 0.25;
    let map = Map::<D3>::new([72; 3], 1.0);
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    // The middle of an edge along z.
    let at = Vec3::new(36.0, 36.0, 36.5);
    let dipole = MaxwellSource::Dipole {
        at,
        towards: Vec3::Z,
        moment: 1.0,
        signal: Signal::tone(0.1),
    };
    maxwell.set_sources(&gpu, &[dipole]);
    // A box around it.
    let gates: Vec<Gate<D3>> = (0..6)
        .map(|i| {
            let mut middle = Vec3::splat(36.0);
            middle[i / 2] += if i % 2 == 0 { -12.0 } else { 12.0 };
            Gate {
                at: middle,
                axis: i / 2,
                width: 24.0,
            }
        })
        .collect();
    let places = [
        Vec3::new(8.0, 0.0, 0.0),
        Vec3::new(16.0, 0.0, 0.0),
        Vec3::new(12.0, 12.0, 0.0),
        Vec3::new(14.0, 0.0, 14.0),
        Vec3::new(9.0, 9.0, 9.0),
    ];
    maxwell.set_antennas(
        &gpu,
        &places.map(|place| at + place + Vec3::splat(0.1)),
        2,
        40,
    );
    maxwell.set_meters(&gpu, &gates, 40);
    run(&gpu, &mut maxwell, 440);
    let k = TAU * 0.1;
    // How far the charge goes back and forth.
    let moved = 1.0 / k;
    let heard = read(&gpu, maxwell.heard(), 0, 200);
    for (i, place) in places.iter().enumerate() {
        let one: Vec<f64> = heard.iter().skip(i).step_by(5).copied().collect();
        let r = f64::from(place.length());
        let along = f64::from(place.z) / r;
        let square = along * along;
        // Jackson, equation 9.18.
        let real = k * k / r * (1.0 - square) + (3.0 * square - 1.0) / (r * r * r);
        let imaginary = -(3.0 * square - 1.0) * k / (r * r);
        let expected = moved / (4.0 * PI) * libm::hypot(real, imaginary);
        close(
            &format!("at {place}"),
            tone(&one, 1.0 / 40.0).0,
            expected,
            0.012,
        );
    }
    let flows = read(&gpu, maxwell.flows(), 0, 240);
    let power: f64 = flows
        .iter()
        .enumerate()
        .map(|(i, flow)| if i % 2 == 0 { -flow } else { *flow })
        .sum::<f64>()
        / 40.0;
    close(
        "power",
        power,
        k * k * k * k * moved * moved / (12.0 * PI),
        0.012,
    );
}

#[test]
fn two_slits_make_the_known_pattern() {
    let gpu = lavapipe();
    let mut settings = MaxwellSettings::<D2>::new(vec![Matter::empty(), Matter::Metal], 1.0);
    // Waves of 8 cells, and 32 steps for each.
    let long = 8.0;
    settings.time_step = 0.25;
    let mut map = Map::<D2>::new([300, 420], 1.0);
    // Two slits that are one wave wide and four waves apart, in a screen of two cells.
    for [from, to] in [[0.0, 190.0], [198.0, 222.0], [230.0, 420.0]] {
        map.fill(
            1,
            &Shape::Block {
                lower: Vec2::new(40.0, from),
                upper: Vec2::new(42.0, to),
            },
        );
    }
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    maxwell.set_sources(
        &gpu,
        &[MaxwellSource::Beam {
            beam: Beam {
                at: Vec2::new(25.0, 210.0),
                towards: Vec2::X,
                width: 60.0,
                focus: None,
                amplitude: 1.0,
                signal: Signal::tone(1.0 / long as f32),
            },
            electric: Vec3::Z,
        }],
    );
    run(&gpu, &mut maxwell, 1440);
    maxwell.set_average(&gpu, Some(1e6));
    run(&gpu, &mut maxwell, 320);
    let got = read(&gpu, maxwell.average(), 0, 300 * 420);
    // On a circle around the middle between the slits. The electric field sits on the corners of
    // cells.
    let radius = 235.0;
    let (mut bright, mut formula) = (vec![], vec![]);
    for i in -80..=80 {
        let (sine, cosine) = libm::sincos(f64::from(i) * 0.0075);
        let [x, y] = [42.0 + radius * cosine, 210.0 + radius * sine].map(f64::round);
        bright.push(got[y as usize * 300 + x as usize]);
        formula.push(known::double_slit(sine, 4.0, 1.0));
    }
    let bright: Vec<f64> = bright.iter().map(|x| x / bright[80]).collect();
    // The formula holds for a screen that is black and far away. Metal lets more light go far to
    // the sides, so compare the middle, and further out where it is dark and where it is bright.
    let (off, _) = worst(&formula[45..=115], &bright[45..=115]);
    println!("off by {off:.3} of the brightest within 15 degrees");
    assert!(off < 0.07);
    let ends = |values: &[f64]| -> Vec<usize> {
        let ends = (1..values.len() - 1)
            .filter(|&i| (values[i] - values[i - 1]) * (values[i + 1] - values[i]) < 0.0);
        ends.collect()
    };
    let [found, expected] = [ends(&bright), ends(&formula)];
    println!("bright and dark at {found:?}, {expected:?}");
    assert!(expected.len() >= 9 && found.len() == expected.len());
    for (a, b) in found.iter().zip(expected) {
        assert!(a.abs_diff(b) <= 2);
    }
}

/// How strong the waves are that come back from and go through a layer of something, by what the
/// field says: once with it, once without. Its atoms, if it has any, start in these levels.
pub fn film(matter: Matter, levels: [f32; 3], thick: f32, long: f32) -> [f64; 2] {
    let gpu = lavapipe();
    let period = 100;
    let heard = [true, false].map(|there| {
        let mut settings = MaxwellSettings::<D2>::new(vec![Matter::empty(), matter.clone()], 1.0);
        settings.edges[1] = [Edge::Wrap; 2];
        settings.time_step = long / period as f32;
        let mut map = Map::<D2>::new([220, 8], 1.0);
        if there {
            map.fill(
                1,
                &Shape::Block {
                    lower: Vec2::new(120.0, 0.0),
                    upper: Vec2::new(120.0 + thick, 8.0),
                },
            );
        }
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        maxwell.set_sources(
            &gpu,
            &[MaxwellSource::Beam {
                beam: Beam {
                    at: Vec2::new(30.0, 4.0),
                    towards: Vec2::X,
                    width: f32::INFINITY,
                    focus: None,
                    amplitude: 1.0,
                    signal: Signal {
                        envelope: Envelope::Steady { rise: 4.0 * long },
                        ..Signal::tone(1.0 / long)
                    },
                },
                electric: Vec3::Z,
            }],
        );
        submit(&gpu, |encoder| maxwell.encode_levels(&gpu, encoder, levels));
        let places = [60.5, 60.5 + long / 4.0, 190.5].map(|x| Vec2::new(x, 4.5));
        maxwell.set_antennas(&gpu, &places, 2, period);
        run(&gpu, &mut maxwell, period * 24);
        let heard = read(&gpu, maxwell.heard(), 0, 3 * period as usize);
        [0, 1, 2].map(|i| {
            let one: Vec<f64> = heard.iter().skip(i).step_by(3).copied().collect();
            tone(&one, 1.0 / f64::from(period))
        })
    });
    let [with, without] = heard;
    let (up, down) = both_ways(&with[..2], 0.25);
    [up.min(down) / up.max(down), with[2].0 / without[2].0]
}

/// The same from the formula for a layer.
pub fn film_formula([real, imaginary]: [f64; 2], thick: f64, long: f64) -> [f64; 2] {
    let one = Complex(1.0, 0.0);
    let index = Complex(real, imaginary).root();
    let back = (one - index) / (one + index);
    // Once through.
    let turn = Complex(0.0, TAU * thick / long) * index;
    let once = turn.exp();
    let twice = once * once;
    let below = one - back * back * twice;
    [
        (back * (one - twice) / below).size(),
        ((one - back * back) * once / below).size(),
    ]
}

#[test]
fn metals_and_coloured_glass_do_what_their_formulas_say() {
    // Waves of 40 cells.
    let long = 40.0;
    let frequency = 1.0 / long;
    let clear = |poles, conductivity| Matter::Clear {
        permittivity: 1.0,
        conductivity,
        poles,
    };
    let drude = |times: f32| {
        clear(
            vec![Pole::Drude {
                plasma: times * frequency,
                friction: 0.1 * frequency,
            }],
            0.0,
        )
    };
    let lorentz = |times: f32| {
        clear(
            vec![Pole::Lorentz {
                strength: 1.5,
                frequency: times * frequency,
                friction: 0.5 * frequency,
            }],
            0.0,
        )
    };
    for (name, matter, thick) in [
        ("a thin metal", drude(3.0), 4.0_f32),
        ("a metal above its plasma frequency", drude(0.7), 30.0),
        ("glass below its resonance", lorentz(2.0), 11.0),
        ("glass at its resonance", lorentz(1.0), 6.0),
        ("glass above its resonance", lorentz(0.6), 20.0),
        ("something that conducts", clear(vec![], 0.2), 10.0),
        ("glass", Matter::glass(1.5), 17.0),
    ] {
        let got = film(matter.clone(), [0.0; 3], thick, long);
        let permittivity = matter.permittivity(1.0 / f64::from(long));
        let expected = film_formula(permittivity, f64::from(thick), f64::from(long));
        println!(
            "{name}: {:.4} comes back, {:.4}; {:.4} goes through, {:.4}",
            got[0], expected[0], got[1], expected[1]
        );
        for (got, expected) in got.iter().zip(expected) {
            assert!((got - expected).abs() < 0.017, "{got} {expected}");
        }
    }
}

/// Bessel's functions of the first and the second kind: `J + iY`.
fn hankel(order: i32, x: f64) -> Complex {
    Complex(libm::jn(order, x), libm::yn(order, x))
}

/// The field around a glass cylinder of radius 1 in the light of a line at `source`: what times
/// `i/4` solves Helmholtz's equation with a point source. `step` is 1 for an electric field along
/// the cylinder, and the inverse of the permittivity for a magnetic one.
fn cylinder(k: f64, index: f64, step: f64, source: [f64; 2], at: [f64; 2]) -> Complex {
    let polar = |p: [f64; 2]| (libm::hypot(p[0], p[1]), libm::atan2(p[1], p[0]));
    let ((from, turn), (to, other)) = (polar(source), polar(at));
    let mut sum = hankel(0, k * libm::hypot(at[0] - source[0], at[1] - source[1]));
    for m in 0..24 {
        let slope = |f: fn(i32, f64) -> f64, x: f64| {
            if m == 0 {
                -f(1, x)
            } else {
                (f(m - 1, x) - f(m + 1, x)) / 2.0
            }
        };
        let inside = libm::jn(m, index * k);
        let steep = step * index * slope(libm::jn, index * k);
        let part = |own: f64, slope: f64| steep * own - inside * slope;
        let above = part(libm::jn(m, k), slope(libm::jn, k));
        let below = Complex(above, part(libm::yn(m, k), slope(libm::yn, k)));
        let many = if m == 0 { 1.0 } else { 2.0 };
        let turned = libm::cos(f64::from(m) * (other - turn));
        let wave = hankel(m, k * to) * hankel(m, k * from);
        sum = sum - (Complex(above, 0.0) / below * wave).times(many * turned);
    }
    sum
}

/// How far off the light around a glass cylinder is, on average. `radius` is that of the cylinder
/// in cells, and as long as a wave.
fn scatter(polarisation: Polarisation, radius: f64) -> f64 {
    let gpu = lavapipe();
    let index = 1.3_f64;
    let mut settings =
        MaxwellSettings::<D2>::new(vec![Matter::empty(), Matter::glass(index as f32)], 1.0);
    settings.polarisation = polarisation;
    let period = 4 * (radius as u32 / 2 * 2);
    settings.time_step = (radius / f64::from(period)) as f32;
    let size = (5.0 * radius) as u32 + 24;
    let middle = f64::from(size / 2);
    let mut map = Map::<D2>::new([size; 2], 1.0);
    map.fill(
        1,
        &Shape::Ball {
            centre: Vec2::splat(middle as f32),
            radius: radius as f32,
        },
    );
    // The electric field lies on corners, and that along y between two of them.
    let within = polarisation == Polarisation::Within;
    let source = [
        middle - (1.8 * radius).round(),
        middle + if within { 0.5 } else { 0.0 },
    ];
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    maxwell.set_sources(
        &gpu,
        &[MaxwellSource::Dipole {
            at: Vec2::new(source[0] as f32 + 0.01, source[1] as f32 + 0.01),
            towards: if within { Vec3::Y } else { Vec3::Z },
            moment: 1.0,
            signal: Signal::tone(1.0 / radius as f32),
        }],
    );
    // Until the light that goes round in the cylinder has got out.
    run(&gpu, &mut maxwell, period * 30);
    // The field that points out of the plane comes first.
    let got = as_waves(&gpu, &mut maxwell, 0, period);
    let k = TAU;
    let expected = |place: [f64; 2]| {
        let [from, at] = [source, place].map(|p| p.map(|x| (x - middle) / radius));
        if !within {
            // J is along z, so E'' = E - J'.
            return cylinder(k, index, 1.0, from, at).times(k / radius / 4.0);
        }
        // The curl of the current, by moving the source.
        let nudge = 1e-4;
        let [a, b] = [-nudge, nudge]
            .map(|d| cylinder(k, index, 1.0 / index / index, [from[0] + d, from[1]], at));
        (b - a).times(1.0 / (2.0 * nudge) / radius / 4.0)
    };
    let seat = if within { 0.5 } else { 0.0 };
    let (mut off, mut all) = (0.0, 0.0);
    for (i, got) in got.iter().enumerate() {
        let place = [i as u32 % size, i as u32 / size].map(|x| f64::from(x) + seat);
        let far = |from: [f64; 2]| libm::hypot(place[0] - from[0], place[1] - from[1]) / radius;
        let near = far([middle; 2]);
        if !(1.2..2.3).contains(&near) || far(source) < 0.6 {
            continue;
        }
        let expected = expected(place).size();
        off += (got.size() - expected) * (got.size() - expected);
        all += expected * expected;
    }
    libm::sqrt(off / all)
}

#[test]
fn light_goes_around_a_glass_cylinder_as_mie_said() {
    // Where the electric field crosses a slanted surface, the method is only of first order.
    for (polarisation, least) in [(Polarisation::Across, 1.4), (Polarisation::Within, 0.8)] {
        let [coarse, fine] = [16.0, 32.0].map(|radius| scatter(polarisation, radius));
        let order = libm::log2(coarse / fine);
        println!(
            "{polarisation:?}: off by {coarse:.4} with 16 cells for a wave, by {fine:.4} with 32, \
             order {order:.2}"
        );
        assert!(coarse < 0.012 && order > least);
    }
}

#[test]
fn closed_boxes_keep_the_energy() {
    let gpu = lavapipe();
    let coloured = |friction| Matter::Clear {
        permittivity: 1.4,
        conductivity: friction,
        poles: vec![
            Pole::Lorentz {
                strength: 0.7,
                frequency: 0.12,
                friction,
            },
            Pole::Drude {
                plasma: 0.05,
                friction,
            },
        ],
    };
    for friction in [0.0, 0.02] {
        let matter = vec![
            Matter::empty(),
            Matter::Metal,
            Matter::glass(1.8),
            coloured(friction),
        ];
        let settings = cavity::<D3>(matter, WIDE, 1.0);
        let mut map = Map::<D3>::new([24; 3], 1.0);
        for (material, x, radius) in [(2, 7.0, 6.3), (1, 13.0, 3.4), (3, 18.0, 5.0)] {
            map.fill(
                material,
                &Shape::Ball {
                    centre: Vec3::splat(x),
                    radius,
                },
            );
        }
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        let start = noise(5, 24 * 24 * 24 * 6);
        submit(&gpu, |encoder| {
            maxwell
                .encode_values(&gpu, encoder, &start)
                .expect("the size is right");
        });
        run(&gpu, &mut maxwell, 1);
        let all = |maxwell: &Maxwell<D3>| {
            let [fields, poles] = maxwell.energy(&gpu).expect("read the energy");
            assert!(fields > 0.0 && poles > 0.0);
            fields + poles
        };
        let before = all(&maxwell);
        let mut last = before;
        for steps in [10, 100, 1000] {
            run(&gpu, &mut maxwell, steps);
            let now = all(&maxwell);
            println!(
                "friction {friction}, {steps} steps more: {:.1e}",
                now / before - 1.0
            );
            if friction == 0.0 {
                assert!((now / before - 1.0).abs() < 1e-5);
            } else {
                assert!(now < last);
            }
            last = now;
        }
    }
}

#[test]
fn runs_repeat_and_can_be_split() {
    let gpu = lavapipe();
    let end = |parts: &[u32]| {
        let settings = MaxwellSettings::<D2>::new(vec![Matter::empty(), odd()], 1.0);
        let mut map = Map::<D2>::new([80, 60], 1.0);
        map.fill(
            1,
            &Shape::Ball {
                centre: Vec2::new(40.0, 30.0),
                radius: 9.0,
            },
        );
        let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
        let dipole = MaxwellSource::Dipole {
            at: Vec2::new(20.0, 30.0),
            towards: Vec3::Z,
            moment: 1.0,
            signal: Signal::tone(0.1),
        };
        maxwell.set_sources(&gpu, &[dipole]);
        for steps in parts {
            run(&gpu, &mut maxwell, *steps);
        }
        read(&gpu, maxwell.values(), 0, 80 * 60 * 3)
    };
    let one = end(&[150]);
    assert!(one.iter().any(|value| *value != 0.0));
    assert!(one == end(&[150]) && one == end(&[1, 80, 69]));
}

#[test]
fn bad_settings_are_refused() {
    let gpu = lavapipe();
    let refuse = |matter: Vec<Matter>, slower: f32| {
        let mut settings = MaxwellSettings::<D2>::new(matter, 1.0);
        settings.time_step *= slower;
        Maxwell::new(&gpu, settings, Map::new([64, 64], 1.0)).err()
    };
    let wild = Matter::Clear {
        permittivity: 1.0,
        conductivity: 0.0,
        poles: vec![Pole::Drude {
            plasma: 5.0,
            friction: 0.0,
        }],
    };
    assert!(refuse(vec![Matter::empty()], 1.0).is_none());
    assert!(refuse(vec![wild.clone()], 1.0).is_none());
    // Its own time step is shorter than that for empty space.
    let step = MaxwellSettings::<D2>::new(vec![wild], 1.0).time_step;
    assert!(step < 0.2 * MaxwellSettings::<D2>::new(vec![Matter::empty()], 1.0).time_step);
    for (matter, slower) in [
        (vec![Matter::empty()], 1.3),
        (vec![Matter::Metal], 1.0),
        (vec![Matter::glass(-0.0)], 1.0),
        (vec![], 1.0),
    ] {
        assert!(refuse(matter, slower).is_some());
    }
}

#[test]
fn matter_that_makes_no_sense_is_refused() {
    let gpu = lavapipe();
    let glass = || Rich::glass(1.5);
    let atoms = Atoms {
        frequency: 0.05,
        width: 0.02,
        strength: 0.01,
        energy: 1.0,
        density: f32::INFINITY,
        pump: 0.0,
        stays: [1.0, 100.0, 1.0],
        two: false,
        seed: 1,
    };
    let late = Late {
        strength: 0.1,
        frequency: 0.01,
        friction: 0.01,
    };
    let slant = Slant {
        strengths: [0.1; 3],
        frequency: 0.2,
        friction: 0.0,
    };
    let along = |first, third| Grain::Along { first, third };
    let refused = |matter: Vec<Matter>| {
        // A step that is short enough for all of them.
        let settings = MaxwellSettings {
            time_step: 0.1,
            ..MaxwellSettings::<D2>::new(matter, 1.0)
        };
        Maxwell::new(&gpu, settings, Map::new([64, 64], 1.0)).err()
    };
    let good = Rich {
        atoms: Some(atoms),
        late: Some(late),
        electric: vec![slant],
        permeable: vec![slant],
        changes: vec![Change::jump(-1.0, 0.0, 1.0)],
        ..glass()
    };
    assert!(refused(vec![good.into()]).is_none());
    let with = |change: fn(&mut Atoms)| {
        let mut other = atoms;
        change(&mut other);
        Rich {
            atoms: Some(other),
            ..glass()
        }
    };
    let bad = [
        Rich {
            permittivity: -1.0,
            ..glass()
        },
        Rich {
            permittivity: f32::NAN,
            ..glass()
        },
        Rich {
            conductivity: -0.1,
            ..glass()
        },
        Rich {
            kerr: f32::INFINITY,
            ..glass()
        },
        Rich {
            square: [0.0, f32::NAN, 0.0],
            ..glass()
        },
        with(|atoms| atoms.frequency = 0.0),
        with(|atoms| atoms.width = 0.0),
        with(|atoms| atoms.strength = -0.1),
        with(|atoms| atoms.energy = 0.0),
        with(|atoms| atoms.density = 0.0),
        with(|atoms| atoms.pump = -1.0),
        with(|atoms| atoms.stays[1] = 0.0),
        Rich {
            late: Some(Late {
                frequency: 0.0,
                ..late
            }),
            ..glass()
        },
        // It would go below nothing.
        Rich {
            changes: vec![Change::jump(-2.5, 0.0, 1.0)],
            ..glass()
        },
        Rich {
            changes: vec![Change::jump(0.1, 0.0, 1.0); 5],
            ..glass()
        },
        Rich {
            electric: vec![slant; 5],
            ..glass()
        },
        Rich {
            permeable: vec![Slant {
                strengths: [0.1, -0.1, 0.1],
                ..slant
            }],
            ..glass()
        },
        Rich {
            grain: along(Vec3::X, Vec3::ZERO),
            ..glass()
        },
        Rich {
            grain: along(Vec3::X, 2.0 * Vec3::X),
            ..glass()
        },
        Rich {
            grain: Grain::From {
                centre: Vec3::splat(f32::NAN),
            },
            ..glass()
        },
    ];
    for matter in bad {
        let error = refused(vec![matter.clone().into()]);
        assert!(
            matches!(error, Some(FieldError::Setting { .. })),
            "{error:?} for {matter:?}"
        );
    }
    // Poles that swing too fast for the step.
    let fast = Rich {
        electric: vec![Slant {
            frequency: 20.0,
            ..slant
        }],
        ..glass()
    };
    assert!(matches!(
        refused(vec![fast.into()]),
        Some(FieldError::TimeStep { .. })
    ));
    // Too many changes together.
    let many = Rich {
        changes: vec![Change::jump(0.1, 0.0, 1.0); 4],
        ..glass()
    };
    assert!(refused(vec![many.clone().into(); 15]).is_none());
    assert!(refused(vec![many.into(); 16]).is_some());
}

/// Two colours that go opposite ways can be told apart, with their phases, also after a long time.
#[test]
fn colours_are_told_apart() {
    let gpu = lavapipe();
    let map = Map::<D2>::new([128, 32], 1.0 / 16.0);
    let settings = MaxwellSettings {
        edges: [[Edge::Open; 2], [Edge::Wrap; 2]],
        ..MaxwellSettings::new(vec![Matter::empty()], map.spacing())
    };
    let mut light = Maxwell::new(&gpu, settings, map.clone()).expect("good settings");
    let beam = |at: f32, towards: f32, amplitude: f32, frequency: f32| MaxwellSource::Beam {
        beam: Beam {
            at: Vec2::new(at, 1.0),
            towards: Vec2::new(towards, 0.0),
            width: f32::INFINITY,
            focus: None,
            amplitude,
            signal: Signal::tone(frequency),
        },
        electric: Vec3::Z,
    };
    light.set_sources(&gpu, &[beam(1.0, 1.0, 1.0, 1.0), beam(7.0, -1.0, 0.5, 1.7)]);
    submit(&gpu, |encoder| light.encode(&gpu, encoder, 500));
    // Ten turns of the difference, and as many whole ones of both.
    light.set_tones(&gpu, &[1.0, 1.7], 20.0).expect("fits");
    let steps = (20.0 / light.settings().time_step).round() as u32;
    submit(&gpu, |encoder| light.encode(&gpu, encoder, steps));
    let count = map.cells().len();
    let tones = read(&gpu, light.tones(), 0, 4 * count);
    let at = |tone: usize, x: u32| {
        let i = map.index([x, 16]);
        Complex(
            tones[2 * tone * count + i],
            tones[(2 * tone + 1) * count + i],
        )
    };
    for (tone, strong, turns) in [(0, 1.0, 1.0), (1, 0.5, -1.7)] {
        let (a, b) = (at(tone, 40), at(tone, 44));
        close("strength", a.size(), strong, 0.02);
        // The phase grows along the way of the wave: here a quarter of a unit of length.
        let ahead = Complex(b.0 * a.0 + b.1 * a.1, b.1 * a.0 - b.0 * a.1);
        let expected = turns * 0.25 * TAU;
        let got = libm::atan2(ahead.1, ahead.0);
        let off = (got - expected) / TAU;
        println!("phase {got:.3}, {expected:.3} expected");
        assert!((off - off.round()).abs() < 0.01);
    }
}
