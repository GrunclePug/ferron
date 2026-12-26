//! One mode of light, such as a beam or the light between two mirrors, with everything that quantum
//! theory says about it.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::Complex;
use crate::fourier::Fourier;

/// How light can be made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightState {
    /// So many photons, exactly.
    Number(usize),
    /// Light of a laser. The square of its size is the mean number of photons.
    Laser(Complex),
    /// Light of something hot, with this mean number of photons.
    Heat(f64),
    /// Light of a laser that is quieter than a laser can be in one direction.
    Squeezed {
        /// Its middle, as for a laser.
        middle: Complex,
        /// How much. The quiet direction has `exp(-squeeze)` of the noise, and the other one is
        /// louder by as much.
        squeeze: f64,
        /// The quiet direction, as an angle from that of real amplitudes.
        angle: f64,
    },
    /// Light of a laser that is in two states at once, like Schrödinger's cat.
    Cat {
        /// One of its middles. The other one is just opposite.
        middle: Complex,
        /// The phase between both. With 0 only even numbers of photons are there, and with pi only odd
        /// ones.
        phase: f64,
    },
}

impl LightState {
    /// The state as pure states with the chance of each. There is more than one only for heat.
    /// `levels` is how many numbers of photons there is room for, from none on.
    pub fn parts(self, levels: usize) -> Vec<(f64, Vec<Complex>)> {
        let number = |photons: usize| {
            let mut values = vec![Complex::ZERO; levels];
            if let Some(value) = values.get_mut(photons) {
                *value = Complex::ONE;
            }
            values
        };
        let pure = |values: Vec<Complex>| vec![(1.0, values)];
        match self {
            Self::Number(photons) => pure(number(photons)),
            Self::Laser(middle) => pure(squeezed(levels, middle, 0.0, 0.0)),
            Self::Heat(mean) => {
                let less = mean / (1.0 + mean);
                let chance = |photons: usize| libm::pow(less, photons as f64) / (1.0 + mean);
                (0..levels).map(|n| (chance(n), number(n))).collect()
            }
            Self::Squeezed {
                middle,
                squeeze,
                angle,
            } => pure(squeezed(levels, middle, squeeze, angle)),
            Self::Cat { middle, phase } => {
                let here = squeezed(levels, middle, 0.0, 0.0);
                let there = squeezed(levels, -middle, 0.0, 0.0);
                let turn = Complex::turned(1.0, phase);
                let both = here.iter().zip(&there).map(|(a, b)| *a + *b * turn);
                let mut both: Vec<Complex> = both.collect();
                // They overlap, so the length has a formula of its own.
                let overlap = libm::exp(-2.0 * middle.power()) * libm::cos(phase);
                let by = FRAC_1_SQRT_2 / libm::sqrt(1.0 + overlap);
                both.iter_mut().for_each(|value| *value = *value * by);
                pure(both)
            }
        }
    }
}

/// The amplitudes for each number of photons, for light with a middle that may be squeezed. It is the
/// state that `a + t a†` only multiplies by a number, where `t` is the tangent of the squeezing.
fn squeezed(levels: usize, middle: Complex, squeeze: f64, angle: f64) -> Vec<Complex> {
    let t = Complex::turned(libm::tanh(squeeze), 2.0 * angle);
    let by = middle + middle.conj() * t;
    let mut values = vec![Complex::ZERO; levels];
    // The chance for no photon at all has a formula too.
    let start = -0.5 * (middle.power() + (middle.conj() * middle.conj() * t).re);
    let turn = -0.5 * (middle.conj() * middle.conj() * t).im;
    values[0] = Complex::turned(libm::exp(start) / libm::sqrt(libm::cosh(squeeze)), turn);
    for n in 1..levels {
        let two = if n > 1 {
            values[n - 2] * t * libm::sqrt((n - 1) as f64)
        } else {
            Complex::ZERO
        };
        values[n] = (values[n - 1] * by - two) * (1.0 / libm::sqrt(n as f64));
    }
    values
}

/// What happens to the numbers of photons if each photon gets lost with the same chance, or if
/// light is amplified: `factors[k][n]` is the amplitude that goes from `n + k` to `n` photons, or the
/// other way for an amplifier.
#[derive(Clone, Debug)]
pub(crate) struct Photons {
    pub factors: Vec<Vec<f64>>,
}

impl Photons {
    /// `share` of the light is lost.
    pub fn lose(levels: usize, share: f64) -> Self {
        Self::new(levels, share, |n| {
            libm::sqrt(libm::pow(1.0 - share, n as f64))
        })
    }

    /// The light is amplified by `gain`, at least 1, with the least noise that nature allows.
    pub fn amplify(levels: usize, gain: f64) -> Self {
        Self::new(levels, 1.0 - 1.0 / gain, |n| {
            libm::sqrt(libm::pow(gain, -(n as f64 + 1.0)))
        })
    }

    fn new(levels: usize, share: f64, none: impl Fn(usize) -> f64) -> Self {
        let mut row: Vec<f64> = (0..levels).map(none).collect();
        let mut factors = vec![];
        for k in 1..=levels {
            // Whatever has less than a rounding error in it doesn't count. Chances are squares.
            let most = row.iter().fold(0.0, |most: f64, value| most.max(*value));
            if most < 1e-9 {
                break;
            }
            factors.push(row.clone());
            row.truncate(levels - k);
            for (n, value) in row.iter_mut().enumerate() {
                *value *= libm::sqrt((n + k) as f64 / k as f64 * share);
            }
        }
        Self { factors }
    }
}

/// One mode of light: the chances for its numbers of photons, and how much they can still interfere.
#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    levels: usize,
    /// The density matrix, row by row.
    pub(crate) values: Vec<Complex>,
}

impl Light {
    /// Light in a state, with room for less than `levels` photons.
    ///
    /// # Panics
    ///
    /// Without any room.
    pub fn new(levels: usize, state: LightState) -> Self {
        assert!(levels > 0, "room for no photon at least");
        let mut values = vec![Complex::ZERO; levels * levels];
        for (chance, state) in state.parts(levels) {
            for (row, a) in values.chunks_exact_mut(levels).zip(&state) {
                for (value, b) in row.iter_mut().zip(&state) {
                    *value += *a * b.conj() * chance;
                }
            }
        }
        Self { levels, values }
    }

    pub(crate) fn from_values(levels: usize, values: Vec<Complex>) -> Self {
        Self { levels, values }
    }

    /// How many numbers of photons there is room for.
    pub fn levels(&self) -> usize {
        self.levels
    }

    /// A number of the density matrix.
    pub fn at(&self, n: usize, m: usize) -> Complex {
        self.values[n * self.levels + m]
    }

    /// Lose a share of the light, such as in dark glass or through a mirror. This is exact for
    /// any share.
    pub fn lose(&mut self, share: f64) {
        let factors = Photons::lose(self.levels, share.clamp(0.0, 1.0)).factors;
        let mut after = vec![Complex::ZERO; self.values.len()];
        for (k, factors) in factors.iter().enumerate() {
            for (n, a) in factors.iter().enumerate() {
                for (m, b) in factors.iter().enumerate() {
                    after[n * self.levels + m] += self.at(n + k, m + k) * (a * b);
                }
            }
        }
        self.values = after;
    }

    /// The chance for each number of photons.
    pub fn chances(&self) -> Vec<f64> {
        (0..self.levels).map(|n| self.at(n, n).re).collect()
    }

    /// All chances together. What is missing to 1 had no room.
    pub fn total(&self) -> f64 {
        self.chances().iter().sum()
    }

    /// The mean number of photons.
    pub fn mean(&self) -> f64 {
        let chances = self.chances();
        let parts = chances.iter().enumerate();
        parts.map(|(n, chance)| n as f64 * chance).sum()
    }

    /// How often two photons come together, by how often they would in the light of a laser.
    pub fn pairs(&self) -> f64 {
        let chances = self.chances();
        let parts = chances.iter().enumerate();
        let pairs: f64 = parts
            .map(|(n, chance)| (n * n.saturating_sub(1)) as f64 * chance)
            .sum();
        pairs / (self.mean() * self.mean())
    }

    /// 1 for a pure state, and less if there are things about the light that something else knows.
    pub fn purity(&self) -> f64 {
        self.values.iter().map(|value| value.power()).sum()
    }

    /// The mean of the amplitude, and the variance of its part along an angle. Without any light the
    /// variance is a quarter.
    pub fn along(&self, angle: f64) -> (Complex, f64) {
        let mut mean = Complex::ZERO;
        let mut twice = Complex::ZERO;
        for n in 1..self.levels {
            mean += self.at(n, n - 1) * libm::sqrt(n as f64);
            if n > 1 {
                twice += self.at(n, n - 2) * libm::sqrt((n * (n - 1)) as f64);
            }
        }
        let part = (mean * Complex::turned(1.0, -angle)).re;
        let square = 0.5 * (twice * Complex::turned(1.0, -2.0 * angle)).re
            + 0.5 * self.mean()
            + 0.25 * self.total();
        (mean, square - part * part)
    }

    /// Wigner's function on a square with `cells` places along each side, a power of two. Its rows
    /// are for places with the same imaginary part.
    pub fn wigner(&self, cells: usize) -> Wigner {
        Wigner::new(self, cells)
    }
}

/// A picture of light in the plane of its amplitude (Wigner, 1932).
///
/// It is like a chance for each amplitude, but it can be negative where the light does something that
/// no chance could explain. The values here are from -1 to 1. At each place it is by how much more
/// often there would be an even number of photons than an odd one, if the amplitude there was taken
/// away first (Royer, 1977).
#[derive(Clone, Debug, PartialEq)]
pub struct Wigner {
    /// Places along each side.
    pub cells: usize,
    /// How far apart they are as amplitudes. The middle of the light without photons is at the place
    /// `cells / 2` of both sides.
    pub spacing: f64,
    /// The values, row by row.
    pub values: Vec<f32>,
}

impl Wigner {
    /// The function is the transform of Fourier of the light's correlations between two places the same
    /// distance to both sides of a third. That needs far less work than a sum over all pairs of
    /// photon numbers for each place.
    fn new(light: &Light, cells: usize) -> Self {
        let levels = light.levels;
        // With this distance, both axes of the picture have the same scale.
        let step = libm::sqrt(PI / cells as f64);
        let place = |cell: usize| (cell as f64 - 0.5 * cells as f64) * step;
        // How the light with each number of photons is spread over the places.
        let mut waves = vec![0.0; levels * cells];
        for cell in 0..cells {
            let x = place(cell);
            let mut last = 0.0;
            let mut now = libm::exp(-0.5 * x * x) / libm::sqrt(libm::sqrt(PI));
            for n in 0..levels {
                waves[n * cells + cell] = now;
                let k = n as f64;
                let next = (libm::sqrt(2.0) * x * now - libm::sqrt(k) * last) / libm::sqrt(k + 1.0);
                (last, now) = (now, next);
            }
        }
        // From photon numbers to places, first along the columns and then along the rows.
        let mut half = vec![Complex::ZERO; levels * cells];
        for (row, half) in half.chunks_exact_mut(cells).enumerate() {
            for (m, wave) in waves.chunks_exact(cells).enumerate() {
                let value = light.at(row, m);
                if value == Complex::ZERO {
                    continue;
                }
                for (sum, wave) in half.iter_mut().zip(wave) {
                    *sum += value * *wave;
                }
            }
        }
        // Only pairs of places that are an even number of steps apart are needed.
        let fourier = Fourier::new(cells);
        let mut values = vec![0.0; cells * cells];
        let mut line = vec![Complex::ZERO; cells];
        for x in 0..cells {
            line.fill(Complex::ZERO);
            // The other half of the pairs has the same values with the other sign of the imaginary
            // part.
            let room = x.min(cells - 1 - x);
            for off in 0..=room {
                let mut sum = Complex::ZERO;
                for n in 0..levels {
                    sum += half[n * cells + x - off] * waves[n * cells + x + off];
                }
                line[off] = sum;
                if off > 0 {
                    line[cells - off] = sum.conj();
                }
            }
            fourier.there(&mut line);
            for y in 0..cells {
                let wave = (y + cells / 2) % cells;
                values[y * cells + x] = (line[wave].re * step) as f32;
            }
        }
        Self {
            cells,
            spacing: step * FRAC_1_SQRT_2,
            values,
        }
    }

    /// The amplitude at a place.
    pub fn place(&self, x: usize, y: usize) -> Complex {
        let along = |cell: usize| (cell as f64 - (self.cells / 2) as f64) * self.spacing;
        Complex::new(along(x), along(y))
    }

    /// How much of it is negative: half of what all sizes have too much to be a chance. It is 0 for
    /// lasers, heat and squeezed light (Kenfack and Życzkowski, 2004).
    pub fn negative(&self) -> f64 {
        let sum: f64 = self
            .values
            .iter()
            .map(|value| f64::from(value.min(0.0)))
            .sum();
        // A square of amplitudes is twice that of places and momenta.
        -sum * 2.0 * self.spacing * self.spacing / PI
    }

    /// The sum over all places, which is 1.
    pub fn total(&self) -> f64 {
        let sum: f64 = self.values.iter().map(|value| f64::from(*value)).sum();
        sum * 2.0 * self.spacing * self.spacing / PI
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wigner's function at one amplitude by its sum over all numbers of photons, with the
    /// polynomials of Laguerre.
    fn slow(light: &Light, at: Complex) -> f64 {
        let square = 4.0 * at.power();
        let mut sum = 0.0;
        for m in 0..light.levels() {
            for n in m..light.levels() {
                let more = (n - m) as f64;
                let [mut last, mut now] = [0.0, 1.0];
                for k in 0..m {
                    let k = k as f64;
                    let next =
                        ((2.0 * k + 1.0 + more - square) * now - (k + more) * last) / (k + 1.0);
                    (last, now) = (now, next);
                }
                let sign = if m.is_multiple_of(2) { 1.0 } else { -1.0 };
                let size: f64 = (m + 1..=n).map(|k| 1.0 / libm::sqrt(k as f64)).product();
                let power = (m..n).fold(Complex::ONE, |all, _| all * (2.0 * at.conj()));
                let value = light.at(n, m) * power * (sign * size * now);
                sum += if n == m { value.re } else { 2.0 * value.re };
            }
        }
        sum * libm::exp(-0.5 * square)
    }

    fn many() -> Vec<LightState> {
        vec![
            LightState::Number(0),
            LightState::Number(5),
            LightState::Laser(Complex::new(1.5, -0.7)),
            LightState::Heat(0.6),
            LightState::Squeezed {
                middle: Complex::new(0.4, 0.9),
                squeeze: 0.6,
                angle: 0.5,
            },
            LightState::Cat {
                middle: Complex::new(1.6, 0.8),
                phase: 1.0,
            },
        ]
    }

    #[test]
    fn the_picture_agrees_with_the_slow_sum() {
        for state in many() {
            let light = Light::new(40, state);
            let picture = light.wigner(128);
            let mut worst: f64 = 0.0;
            for y in (0..128).step_by(7) {
                for x in (0..128).step_by(5) {
                    let value = f64::from(picture.values[y * 128 + x]);
                    worst = worst.max((value - slow(&light, picture.place(x, y))).abs());
                }
            }
            println!(
                "{state:?}: off by {worst:.1e}, {:.9} in all",
                picture.total()
            );
            assert!(worst < 2e-7 && (picture.total() - 1.0).abs() < 2e-7);
        }
    }

    #[test]
    fn light_is_as_it_was_made() {
        let laser = Light::new(60, LightState::Laser(Complex::turned(3.0, 0.4)));
        assert!((laser.mean() - 9.0).abs() < 1e-12 && (laser.pairs() - 1.0).abs() < 1e-12);
        let (middle, noise) = laser.along(1.0);
        assert!((middle - Complex::turned(3.0, 0.4)).size() < 1e-12);
        assert!((noise - 0.25).abs() < 1e-12);
        let hot = Light::new(200, LightState::Heat(3.0));
        assert!((hot.mean() - 3.0).abs() < 1e-12 && (hot.pairs() - 2.0).abs() < 1e-12);
        let one = Light::new(4, LightState::Number(1));
        assert!(one.pairs() == 0.0 && one.mean() == 1.0);
        for angle in [0.0, 0.7] {
            let middle = Complex::new(1.0, 2.0);
            let light = Light::new(
                150,
                LightState::Squeezed {
                    middle,
                    squeeze: 1.0,
                    angle,
                },
            );
            let (found, quiet) = light.along(angle);
            let (_, loud) = light.along(angle + 0.5 * PI);
            assert!((light.total() - 1.0).abs() < 1e-9 && (found - middle).size() < 1e-9);
            assert!((quiet - 0.25 * libm::exp(-2.0)).abs() < 1e-9);
            assert!((loud - 0.25 * libm::exp(2.0)).abs() < 1e-7);
        }
        for (phase, odd) in [(0.0, 0), (PI, 1)] {
            let middle = Complex::new(2.0, 0.0);
            let cat = Light::new(50, LightState::Cat { middle, phase });
            let chances = cat.chances();
            let wrong: f64 = chances.iter().skip(1 - odd).step_by(2).sum();
            assert!(wrong < 1e-28 && (cat.total() - 1.0).abs() < 1e-12);
        }
    }

    /// Loss can be done in one step or in many. A laser stays a laser, squeezed light gets the
    /// noise of nothing for all that is lost, and a cat becomes one of two things that nobody knows.
    #[test]
    fn loss_is_exact() {
        for state in many() {
            let mut once = Light::new(40, state);
            let mut often = once.clone();
            once.lose(0.75);
            often.lose(0.5);
            often.lose(0.5);
            let pairs = once.values.iter().zip(&often.values);
            let worst = pairs.fold(0.0, |worst: f64, (a, b)| worst.max((*a - *b).size()));
            assert!(worst < 1e-14, "{state:?} {worst:.1e}");
            assert!((once.mean() - 0.25 * Light::new(40, state).mean()).abs() < 1e-12);
        }
        let middle = Complex::new(2.0, 0.0);
        let mut squeezed = Light::new(
            150,
            LightState::Squeezed {
                middle,
                squeeze: 1.0,
                angle: 0.0,
            },
        );
        squeezed.lose(0.3);
        let expected = 0.7 * 0.25 * libm::exp(-2.0) + 0.3 * 0.25;
        assert!((squeezed.along(0.0).1 - expected).abs() < 1e-9);

        // The stripes between both halves of the cat fade with all photons that something else saw.
        let share = 0.1;
        let mut cat = Light::new(50, LightState::Cat { middle, phase: 0.0 });
        cat.lose(share);
        let square = middle.power();
        let left = (1.0 - share) * square;
        let one = Light::new(50, LightState::Laser(middle * libm::sqrt(1.0 - share)));
        let two = Light::new(50, LightState::Laser(-middle * libm::sqrt(1.0 - share)));
        let same = libm::exp(-2.0 * square * share);
        let norm = 0.5 / (1.0 + libm::exp(-2.0 * square));
        for (n, m) in [(0, 0), (3, 3), (2, 4), (5, 0), (7, 6)] {
            let sign = |n: usize| if n.is_multiple_of(2) { 1.0 } else { -1.0 };
            let between = one.at(n, m) * (sign(n) + sign(m)) * same;
            let expected = (one.at(n, m) + two.at(n, m) + between) * norm;
            assert!((cat.at(n, m) - expected).size() < 1e-14);
        }
        // In the middle of its picture there are only the stripes.
        let picture = cat.wigner(64);
        let found = f64::from(picture.values[32 * 64 + 32]);
        let expected = 2.0 * norm * (same + libm::exp(-2.0 * left));
        println!("stripes after losing {share}: {found:.6}, by formula {expected:.6}");
        assert!((found - expected).abs() < 1e-6);
    }

    #[test]
    fn only_strange_light_is_negative() {
        for state in many() {
            let picture = Light::new(40, state).wigner(128);
            let strange = matches!(state, LightState::Number(5) | LightState::Cat { .. });
            println!("{state:?}: {:.4}", picture.negative());
            assert_eq!(picture.negative() > 1e-3, strange);
        }
        // One photon has a formula.
        let one = Light::new(4, LightState::Number(1)).wigner(256);
        let expected = 2.0 * libm::exp(-0.5) - 1.0;
        assert!((one.negative() - expected).abs() < 1e-3);
        assert!((one.values[128 * 256 + 128] + 1.0).abs() < 1e-6);
    }
}
