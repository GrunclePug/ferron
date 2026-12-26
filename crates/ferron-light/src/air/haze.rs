//! What small balls do with light: haze and drops of clouds, by the formulas of Mie (1908).
//!
//! The formulas are in Bohren and Huffman, "Absorption and scattering of light by small particles"
//! (1983), chapter 4. What haze is made of is in Hess, Koepke and Schult, "Optical properties of
//! aerosols and clouds: the software package OPAC" (1998). The test compares with their table.

use std::f64::consts::PI;

use super::waves::{Nodes, WAVES, Waves};

/// What the haze near the ground is made of, from the mixtures of OPAC. Particles have the size that
/// they get in air with a relative humidity of 80%.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HazeKind {
    /// Far from cities, with a little dust, and drops of sulfates and nitrates.
    Country,
    /// The same with soot, as in most places where people live.
    Usual,
    /// Much soot, as in large cities with bad air.
    City,
    /// Salt from the sea.
    Sea,
    /// Dust from a desert.
    Desert,
}

impl HazeKind {
    /// Every kind.
    pub const ALL: [Self; 5] = [
        Self::Country,
        Self::Usual,
        Self::City,
        Self::Sea,
        Self::Desert,
    ];

    /// Its parts, with how many particles there are in a cubic centimetre.
    fn parts(self) -> &'static [(Part, f64)] {
        match self {
            Self::Country => &[(SOLUBLE, 2600.0), (INSOLUBLE, 0.15)],
            Self::Usual => &[(SOLUBLE, 7000.0), (INSOLUBLE, 0.4), (SOOT, 8300.0)],
            Self::City => &[(SOLUBLE, 28_000.0), (INSOLUBLE, 1.5), (SOOT, 130_000.0)],
            Self::Sea => &[(SOLUBLE, 1500.0), (SALT, 20.0), (COARSE_SALT, 3.2e-3)],
            Self::Desert => &[
                (SOLUBLE, 2000.0),
                (FINE_DUST, 269.5),
                (DUST, 30.5),
                (COARSE_DUST, 0.142),
            ],
        }
    }

    /// The height in km over which it gets thinner by a factor of e. OPAC has layers of 2 km for most
    /// kinds, in which it gets thinner by 8 km, 1 km for the sea, and 6 km with 2 km for deserts. These
    /// have as much haze above each square metre.
    pub(crate) fn height(self) -> f64 {
        match self {
            Self::Country | Self::Usual | Self::City => 1.770,
            Self::Sea => 0.865,
            Self::Desert => 1.900,
        }
    }
}

/// Balls whose sizes are spread evenly on a logarithmic scale.
#[derive(Clone, Copy, Debug)]
struct Part {
    /// The middle radius in micrometres when dry, and how much larger it is in moist air.
    radius: f64,
    swollen: f64,
    /// The factor that spreads the sizes.
    spread: f64,
    /// The largest radius in micrometres when dry.
    most: f64,
    /// How much it bends light, and how much it takes from 400 to 700 nm in steps of 50.
    bend: f64,
    takes: [f64; 7],
}

const SOLUBLE: Part = Part {
    radius: 0.0212,
    swollen: 1.443,
    spread: 2.24,
    most: 20.0,
    bend: 1.53,
    takes: [5e-3, 5e-3, 5e-3, 6e-3, 6e-3, 7e-3, 7e-3],
};
const INSOLUBLE: Part = Part {
    radius: 0.471,
    swollen: 1.0,
    spread: 2.51,
    most: 20.0,
    bend: 1.53,
    takes: [8e-3; 7],
};
const SOOT: Part = Part {
    radius: 0.0118,
    swollen: 1.0,
    spread: 2.0,
    most: 20.0,
    bend: 1.75,
    takes: [0.46, 0.455, 0.45, 0.44, 0.435, 0.435, 0.43],
};
const SALT: Part = Part {
    radius: 0.209,
    swollen: 1.99,
    spread: 2.03,
    most: 20.0,
    bend: 1.5,
    takes: [1e-8; 7],
};
const COARSE_SALT: Part = Part {
    radius: 1.75,
    most: 60.0,
    ..SALT
};
const DUST: Part = Part {
    radius: 0.39,
    swollen: 1.0,
    spread: 2.0,
    most: 20.0,
    bend: 1.53,
    takes: [1.3e-2, 8.5e-3, 7.8e-3, 5.5e-3, 4.5e-3, 4.5e-3, 4e-3],
};
const FINE_DUST: Part = Part {
    radius: 0.07,
    spread: 1.95,
    ..DUST
};
const COARSE_DUST: Part = Part {
    radius: 1.9,
    spread: 2.15,
    most: 60.0,
    ..DUST
};
/// Drops of sulfuric acid high up in the air.
const ACID: Part = Part {
    radius: 0.0695,
    swollen: 1.4,
    spread: 2.03,
    most: 20.0,
    bend: 1.43,
    takes: [1e-8; 7],
};

/// How much water bends light, from 400 to 700 nm in steps of 50 (Hale and Querry 1973).
const WATER: [f64; 7] = [1.339, 1.337, 1.335, 1.333, 1.332, 1.331, 1.331];

fn at_wave(numbers: &[f64; 7], nanometres: f64) -> f64 {
    let at = ((nanometres - 400.0) / 50.0).clamp(0.0, 5.999);
    let i = at as usize;
    numbers[i] + (numbers[i + 1] - numbers[i]) * (at - i as f64)
}

/// A complex number.
#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn plus(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    fn times(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    fn by(self, factor: f64) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }

    fn squared(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    fn over(self, o: Self) -> Self {
        self.times(Self::new(o.re, -o.im)).by(1.0 / o.squared())
    }
}

/// Angles in the table of [`Glow`] that are less than 90° from straight on, and the others.
const FORWARD: usize = 192;
const BACKWARD: usize = 64;
/// All of them.
const ANGLES: usize = FORWARD + BACKWARD;

/// The cosine of an angle in the table. They are very close to each other around straight on, and
/// rather close around straight back.
fn cosine_of(i: usize) -> f64 {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    if i < FORWARD {
        let u = libm::sqrt(half) * i as f64 / (FORWARD - 1) as f64;
        1.0 - 2.0 * u * u * u * u
    } else {
        let v = half * (ANGLES - 1 - i) as f64 / BACKWARD as f64;
        2.0 * v * v - 1.0
    }
}

/// How much light goes on in each direction for each steradian, from its cosine with straight on. All of
/// it together is 1.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Glow {
    table: Box<[f32; ANGLES]>,
}

impl Glow {
    /// From values at the cosines of the table, which don't need to add up to 1.
    fn new(values: impl Fn(usize) -> f64) -> Self {
        let mut glow = Self {
            table: Box::new(std::array::from_fn(|i| values(i) as f32)),
        };
        let sum = glow.moment(0) as f32;
        for value in glow.table.iter_mut() {
            *value /= sum;
        }
        glow
    }

    #[inline]
    pub fn at(&self, cosine: f32) -> f32 {
        const HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
        let place = if cosine >= 0.0 {
            let u = ((1.0 - cosine).max(0.0) * 0.5).sqrt().sqrt();
            // The root of `HALF`.
            u * ((FORWARD - 1) as f32 / 0.840_896_4)
        } else {
            let v = ((1.0 + cosine).max(0.0) * 0.5).sqrt();
            (ANGLES - 1) as f32 - v * (BACKWARD as f32 / HALF)
        };
        let place = place.clamp(0.0, (ANGLES - 1) as f32 - 1e-3);
        let i = place as usize;
        self.table[i] + (self.table[i + 1] - self.table[i]) * (place - i as f32)
    }

    /// The mean of a Legendre polynomial over all directions.
    pub fn moment(&self, order: usize) -> f64 {
        self.sum(|cosine| legendre(order, cosine))
    }

    /// The means of the first Legendre polynomials, all at once.
    pub fn moments(&self, count: usize) -> Vec<f64> {
        let mut moments = vec![0.0; count];
        for i in 0..ANGLES - 1 {
            let (from, to) = (cosine_of(i), cosine_of(i + 1));
            for part in 0..4 {
                let x = from + (to - from) * (f64::from(part) + 0.5) / 4.0;
                let light = 2.0 * PI * f64::from(self.at(x as f32)) * (from - to) / 4.0;
                let (mut before, mut now) = (0.0, 1.0);
                for (l, moment) in moments.iter_mut().enumerate() {
                    *moment += light * now;
                    let l = l as f64;
                    (before, now) = (now, ((2.0 * l + 1.0) * x * now - l * before) / (l + 1.0));
                }
            }
        }
        moments
    }

    /// The integral over all directions of this, times a function of the cosine.
    fn sum(&self, of: impl Fn(f64) -> f64) -> f64 {
        let mut sum = 0.0;
        for i in 0..ANGLES - 1 {
            // Small steps between two places of the table, with the middle of each.
            let (from, to) = (cosine_of(i), cosine_of(i + 1));
            for part in 0..4 {
                let cosine = from + (to - from) * (f64::from(part) + 0.5) / 4.0;
                sum += f64::from(self.at(cosine as f32)) * of(cosine) * (from - to) / 4.0;
            }
        }
        2.0 * PI * sum
    }
}

/// A Legendre polynomial.
pub(crate) fn legendre(order: usize, x: f64) -> f64 {
    let (mut before, mut now) = (1.0, x);
    if order == 0 {
        return 1.0;
    }
    for l in 1..order {
        let l = l as f64;
        (before, now) = (now, ((2.0 * l + 1.0) * x * now - l * before) / (l + 1.0));
    }
    now
}

/// What many balls do with light of one wavelength.
#[derive(Clone, Debug)]
struct Many {
    /// Cross-sections of a mean ball in µm².
    out: f64,
    goes_on: f64,
    /// Of what goes on, for each steradian at the cosines of the table.
    into: Vec<f64>,
}

impl Many {
    fn none() -> Self {
        Self {
            out: 0.0,
            goes_on: 0.0,
            into: vec![0.0; ANGLES],
        }
    }

    /// Add balls of one radius in micrometres.
    fn add(&mut self, radius: f64, bend: Complex, micrometres: f64, count: f64) {
        let around = 2.0 * PI / micrometres;
        let x = around * radius;
        let inner = bend.by(x);
        let terms = (x + 4.05 * libm::cbrt(x) + 2.0) as usize;
        // The logarithmic derivative inside of the ball, from above.
        let far = terms.max(libm::sqrt(inner.squared()) as usize) + 16;
        let mut inside = vec![Complex::default(); far + 1];
        for n in (1..=far).rev() {
            let share = Complex::new(n as f64, 0.0).over(inner);
            let sum = inside[n].plus(share);
            inside[n - 1] = share.plus(Complex::new(-1.0, 0.0).over(sum));
        }
        // Waves outside.
        let (mut psi_before, mut psi) = (libm::cos(x), libm::sin(x));
        let (mut chi_before, mut chi) = (-libm::sin(x), libm::cos(x));
        let mut waves = vec![];
        let (mut out, mut goes_on) = (0.0, 0.0);
        for (n, inside) in inside.iter().enumerate().skip(1).take(terms) {
            let n_f = n as f64;
            let psi_next = (2.0 * n_f - 1.0) / x * psi - psi_before;
            let chi_next = (2.0 * n_f - 1.0) / x * chi - chi_before;
            let xi = Complex::new(psi_next, -chi_next);
            let xi_before = Complex::new(psi, -chi);
            let part = |inner: Complex| {
                let inner = inner.plus(Complex::new(n_f / x, 0.0));
                let above = inner.by(psi_next).plus(Complex::new(-psi, 0.0));
                let below = inner.times(xi).plus(xi_before.by(-1.0));
                above.over(below)
            };
            let a = part(inside.over(bend));
            let b = part(inside.times(bend));
            out += (2.0 * n_f + 1.0) * (a.re + b.re);
            goes_on += (2.0 * n_f + 1.0) * (a.squared() + b.squared());
            waves.push((a, b));
            (psi_before, psi, chi_before, chi) = (psi, psi_next, chi, chi_next);
        }
        let area = 2.0 * PI / (around * around);
        self.out += count * area * out;
        self.goes_on += count * area * goes_on;
        for (i, into) in self.into.iter_mut().enumerate() {
            let cosine = cosine_of(i);
            let (mut one, mut two) = (Complex::default(), Complex::default());
            let (mut before, mut now) = (0.0, 1.0);
            for (n, (a, b)) in (1..).zip(&waves) {
                let n = f64::from(n);
                let turn = n * cosine * now - (n + 1.0) * before;
                let share = (2.0 * n + 1.0) / (n * (n + 1.0));
                one = one.plus(a.by(now * share)).plus(b.by(turn * share));
                two = two.plus(a.by(turn * share)).plus(b.by(now * share));
                (before, now) = (
                    now,
                    ((2.0 * n + 1.0) * cosine * now - (n + 1.0) * before) / n,
                );
            }
            *into += count * (one.squared() + two.squared()) / (2.0 * around * around);
        }
    }

    /// Add balls whose radii are spread evenly on a logarithmic scale.
    fn add_spread(&mut self, part: &Part, count: f64, nanometres: f64) {
        let dry = 1.0 / (part.swollen * part.swollen * part.swollen);
        let water = at_wave(&WATER, nanometres);
        let bend = Complex::new(
            water + (part.bend - water) * dry,
            at_wave(&part.takes, nanometres) * dry,
        );
        let (middle, wide) = (part.radius * part.swollen, libm::log(part.spread));
        // Large balls count by their area, so they matter although there are few.
        let low = libm::log((0.005 * part.swollen).max(middle * libm::exp(-2.5 * wide)));
        let high = libm::log((part.most * part.swollen).min(middle * libm::exp(5.5 * wide)));
        const STEPS: usize = 90;
        let step = (high - low) / STEPS as f64;
        for i in 0..STEPS {
            let at = low + step * (i as f64 + 0.5);
            let off = (at - libm::log(middle)) / wide;
            let share = libm::exp(-0.5 * off * off) * step / (wide * libm::sqrt(2.0 * PI));
            self.add(libm::exp(at), bend, nanometres * 1e-3, count * share);
        }
    }

    fn glow(&self) -> Glow {
        Glow::new(|i| self.into[i])
    }
}

/// What haze or a cloud does with light of every wavelength.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Drops {
    /// How much light of each wavelength it takes out of a beam, over that of 550 nm.
    pub out: Waves,
    /// The part of that which goes on somewhere else, and isn't lost.
    pub goes_on: Waves,
    /// Where to.
    pub glow: Vec<Glow>,
    /// The same at 550 nm.
    pub glow_550: Glow,
    /// How much it takes out of a beam at 550 nm, per km, with as many particles as OPAC has.
    pub usual: f64,
}

impl Drops {
    /// How light goes on at each wavelength, for each steradian.
    pub fn at(&self, cosine: f32) -> Waves {
        std::array::from_fn(|wave| self.glow[wave].at(cosine))
    }

    pub fn haze(kind: HazeKind, nodes: &Nodes) -> Self {
        Self::mixed(kind.parts(), nodes)
    }

    /// The thin haze between 12 and 35 km.
    pub fn high(nodes: &Nodes) -> Self {
        Self::mixed(&[(ACID, 3.0)], nodes)
    }

    fn mixed(parts: &[(Part, f64)], nodes: &Nodes) -> Self {
        let many = |nanometres: f64| {
            let mut many = Many::none();
            for (part, count) in parts {
                many.add_spread(part, *count, nanometres);
            }
            many
        };
        let middle = many(550.0);
        // Each wavelength has a thread of its own.
        let all: Vec<Many> = std::thread::scope(|scope| {
            let threads: Vec<_> = nodes
                .at
                .iter()
                .map(|at| scope.spawn(|| many(*at)))
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().expect("sums of numbers don't fail"))
                .collect()
        });
        Self {
            out: std::array::from_fn(|i| (all[i].out / middle.out) as f32),
            goes_on: std::array::from_fn(|i| (all[i].goes_on / all[i].out) as f32),
            glow: all.iter().map(Many::glow).collect(),
            glow_550: middle.glow(),
            // Square micrometres in a cubic centimetre, for each kilometre.
            usual: middle.out * 1e-3,
        }
    }

    /// The drops of a cloud, with an effective radius of 10 µm. All colours do nearly the same.
    pub fn cloud() -> Self {
        let mut many = Many::none();
        let water = Part {
            radius: 7.88,
            swollen: 1.0,
            spread: 1.362,
            most: 25.0,
            bend: 1.333,
            takes: [1e-9; 7],
        };
        many.add_spread(&water, 1.0, 550.0);
        Self {
            out: [1.0; WAVES],
            goes_on: [1.0; WAVES],
            glow: vec![],
            glow_550: many.glow(),
            usual: many.out * 1e-3,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Bands;
    use crate::haze::{known, lobes, sends};

    /// How much a ball takes, from Bohren and Huffman's own example (appendix A): a radius of 0.525 µm
    /// with 1.55 at 0.6328 µm.
    #[test]
    fn a_ball_does_what_the_book_says() {
        let mut one = Many::none();
        one.add(0.525, Complex::new(1.55, 0.0), 0.6328, 1.0);
        let area = PI * 0.525 * 0.525;
        println!("{} {}", one.out / area, one.goes_on / area);
        assert!((one.out / area - 3.10543).abs() < 1e-4);
        assert!((one.goes_on / area - 3.10543).abs() < 1e-4);
        // Straight on, by the optical theorem, and straight back.
        let g = one.glow();
        assert!((g.moment(0) - 1.0).abs() < 1e-3);
        // What goes on in all directions together is the cross-section.
        let sum: f64 = (0..ANGLES - 1)
            .map(|i| {
                (one.into[i] + one.into[i + 1]) / 2.0 * (cosine_of(i) - cosine_of(i + 1)) * 2.0 * PI
            })
            .sum();
        println!("{} {}", sum, one.goes_on);
        assert!((sum / one.goes_on - 1.0).abs() < 0.003);
    }

    /// Table 3 of Hess and others (1998), at 550 nm.
    #[test]
    fn haze_is_like_that_of_opac() {
        // Light taken per km, the part of it that goes on, its mean cosine, and the power of the
        // wavelength between 500 and 800 nm.
        let table = [
            (HazeKind::Country, [0.026, 0.972, 0.709, 1.42]),
            (HazeKind::Usual, [0.075, 0.925, 0.703, 1.42]),
            (HazeKind::City, [0.353, 0.817, 0.689, 1.43]),
            (HazeKind::Sea, [0.090, 0.997, 0.772, 0.08]),
            (HazeKind::Desert, [0.145, 0.888, 0.729, 0.17]),
        ];
        let nodes = Nodes::new(std::array::from_fn(|i| 400.0 + 25.0 * i as f64));
        for (kind, want) in table {
            let drops = Drops::haze(kind, &nodes);
            let power =
                -libm::log(f64::from(drops.out[12] / drops.out[4])) / libm::log(700.0 / 500.0);
            let found = [
                drops.usual,
                f64::from(drops.goes_on[6]),
                drops.glow_550.moment(1),
                power,
            ];
            for (i, within) in [0.002, 0.002, 0.004, 0.07].into_iter().enumerate() {
                assert!(
                    (found[i] - want[i]).abs() < within,
                    "{kind:?}: {found:?}, {want:?}"
                );
            }
        }
    }

    /// The table in `../haze.rs`, for haze that one walks through.
    #[test]
    fn haze_nearby_does_the_same() {
        let nodes = Nodes::default();
        let bands = |values: &Waves| {
            Bands::of_surface(|nanometres| {
                let at = ((nanometres - 390.0) / 22.0).clamp(0.0, WAVES as f64 - 1.001);
                let i = at as usize;
                f64::from(values[i]) + f64::from(values[i + 1] - values[i]) * (at - i as f64)
            })
        };
        for kind in HazeKind::ALL {
            let drops = Drops::haze(kind, &nodes);
            // The measure of Jendersie and d'Eon (2023), for some sizes of balls.
            let off = |lobes: [f64; 4]| -> f64 {
                (1..180)
                    .map(|degrees| {
                        let (sin, cos) = libm::sincos(f64::from(degrees).to_radians());
                        let want = f64::from(drops.glow_550.at(cos as f32));
                        let miss = libm::log(sends(lobes, cos) / want);
                        cos.abs() * sin * miss * miss
                    })
                    .sum()
            };
            let sizes = (0..120).map(|i| 0.05 * libm::pow(1000.0, f64::from(i) / 119.0));
            let best = sizes
                .min_by(|a, b| off(lobes(*a)).total_cmp(&off(lobes(*b))))
                .expect("there are some");
            let mean = |lobes: [f64; 4]| -> f64 {
                (0..20_000)
                    .map(|i| {
                        let cosine = (f64::from(i) + 0.5) / 10_000.0 - 1.0;
                        sends(lobes, cosine) * cosine * 2.0 * PI / 10_000.0
                    })
                    .sum()
            };
            let (out, goes_on) = (bands(&drops.out), bands(&drops.goes_on));
            println!(
                "{kind:?}: {out:?}, {goes_on:?}, {best:.3}; off by {:.2}, mean cosine {:.3} for {:.3}",
                off(lobes(best)),
                mean(lobes(best)),
                drops.glow_550.moment(1)
            );
            let ([known_out, known_goes_on], known_size) = known(kind);
            for band in 0..4 {
                assert!((known_out[band] / out.0[band] - 1.0).abs() < 0.01);
                assert!((known_goes_on[band] - goes_on.0[band]).abs() < 0.002);
            }
            assert!((f64::from(known_size) / best - 1.0).abs() < 0.03);
        }
    }
}
