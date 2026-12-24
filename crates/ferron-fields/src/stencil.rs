//! How a wave's slope is taken from its values, and how fast waves go because of it.
//!
//! On a grid, waves go a little too slow or too fast, depending on their length and direction.
//! The simple way, one value on each side, needs about ten cells for each wave to get their speed
//! right within 1%. With four values on each side, whose weights are chosen so that errors in
//! space and time cancel for all directions at once, three cells are enough.

use std::f64::consts::{PI, TAU};

use crate::FieldError;
use crate::error::check;

/// Most values on each side.
pub(crate) const MOST: usize = 4;

/// How slopes are taken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stencil {
    /// From one value on each side, as in Yee's scheme of 1966.
    Simple,
    /// From four values on each side. The weights are fitted to the time step and the materials,
    /// after an idea by Liu (2014).
    Wide {
        /// The shortest waves that have to go at the right speed, in cells. Below 3, all others
        /// lose accuracy for them.
        shortest: f32,
    },
}

impl Default for Stencil {
    fn default() -> Self {
        Self::Wide { shortest: 4.0 }
    }
}

impl Stencil {
    pub(crate) fn check(self) -> Result<(), FieldError> {
        let Self::Wide { shortest } = self else {
            return Ok(());
        };
        let ok = (2.0..=1e3).contains(&shortest);
        check("the shortest wave", shortest, ok, "at least 2 cells")
    }

    /// How many values it takes on each side.
    pub(crate) fn reach(self) -> usize {
        match self {
            Self::Simple => 1,
            Self::Wide { .. } => MOST,
        }
    }
}

/// The weights for the values on each side, from the nearest to the furthest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weights {
    values: [f64; MOST],
    reach: usize,
}

impl Weights {
    /// The weights that are best for long waves.
    fn long(reach: usize) -> Self {
        let values = match reach {
            1 => [1.0, 0.0, 0.0, 0.0],
            _ => [
                1225.0 / 1024.0,
                -245.0 / 3072.0,
                49.0 / 5120.0,
                -5.0 / 7168.0,
            ],
        };
        Self { values, reach }
    }

    /// The longest time step for waves that go one cell in a unit of time, along `axes` axes.
    /// A fit may need one that is a little shorter.
    pub(crate) fn longest_step(stencil: Stencil, axes: usize) -> f64 {
        match stencil {
            Stencil::Simple => Self::long(1).limit(axes),
            Stencil::Wide { .. } => 0.8 * Self::long(MOST).limit(axes),
        }
    }

    /// The longest stable step with these weights.
    fn limit(&self, axes: usize) -> f64 {
        // The slope is largest for the shortest waves, or near them.
        let steepest = (0..=256)
            .map(|i| self.slope(PI * f64::from(i) / 256.0).abs())
            .fold(0.0, f64::max);
        1.0 / (libm::sqrt(axes as f64) * steepest)
    }

    /// The weights for some materials, each with the number of cells that waves go in a step.
    pub(crate) fn fitted(stencil: Stencil, courants: &[f64], axes: usize) -> Self {
        let Stencil::Wide { shortest } = stencil else {
            return Self::long(1);
        };
        let start = Self::long(MOST);
        let (Some(fastest), Some(slowest)) = (
            courants.iter().copied().reduce(f64::max),
            courants.iter().copied().reduce(f64::min),
        ) else {
            return start;
        };
        // All directions, up to symmetry.
        const PARTS: u32 = 5;
        let mut directions = Vec::new();
        for up in 0..=PARTS {
            for side in 0..=(if axes == 3 { up } else { 0 }) {
                let part = |i: u32| f64::from(i) / f64::from(PARTS);
                let length = libm::sqrt(1.0 + part(up) * part(up) + part(side) * part(side));
                directions.push([1.0, part(up), part(side)].map(|part| part / length));
            }
        }
        // Waves in the slowest material are the shortest.
        let steepest = TAU / f64::from(shortest);
        let mut waves = Vec::new();
        for &courant in courants {
            for direction in &directions {
                for i in 1..=24 {
                    let wave = steepest * slowest / courant * f64::from(i) / 24.0;
                    waves.push((courant, direction.map(|part| part * wave), wave));
                }
            }
        }

        // Least squares by the method of Gauss and Newton. The worst waves get more weight each
        // time, which leads to the smallest worst error (Lawson 1961).
        let error = |weights: &Self, (courant, wave, length): &(f64, [f64; 3], f64)| {
            weights.turns(*courant, wave) / (courant * length) - 1.0
        };
        let mut weights = start;
        let mut best = (f64::INFINITY, start);
        let mut care = vec![1.0; waves.len()];
        for _ in 0..40 {
            let errors: Vec<f64> = waves.iter().map(|wave| error(&weights, wave)).collect();
            let worst = errors.iter().fold(0.0, |worst: f64, e| worst.max(e.abs()));
            // Not a number if the waves are too fast for the step.
            let stable = weights.limit(axes) >= fastest && errors.iter().all(|e| e.is_finite());
            if !stable {
                break;
            }
            if worst < best.0 {
                best = (worst, weights);
            }
            let nudge = 1e-6;
            let changes: Vec<[f64; MOST]> = waves
                .iter()
                .zip(&errors)
                .map(|(wave, e)| {
                    std::array::from_fn(|i| {
                        let mut other = weights;
                        other.values[i] += nudge;
                        (error(&other, wave) - e) / nudge
                    })
                })
                .collect();
            let mut matrix = [[0.0; MOST + 1]; MOST];
            for ((change, e), care) in changes.iter().zip(&errors).zip(&care) {
                for (row, a) in matrix.iter_mut().zip(change) {
                    for (cell, b) in row.iter_mut().zip(change.iter().chain([&-e])) {
                        *cell += care * a * b;
                    }
                }
            }
            for (value, change) in weights.values.iter_mut().zip(solve(matrix)) {
                *value += 0.7 * change;
            }
            for (care, e) in care.iter_mut().zip(&errors) {
                *care *= e.abs() / worst.max(1e-15) + 1e-3;
            }
            let most = care.iter().copied().fold(0.0, f64::max);
            care.iter_mut().for_each(|care| *care /= most);
        }
        best.1
    }

    /// The slope of a sine wave where it is steepest, by its amplitude and half the inverse of
    /// the spacing. `wave` is its number of radians for each cell.
    fn slope(&self, wave: f64) -> f64 {
        (0..self.reach)
            .map(|i| self.values[i] * libm::sin((i as f64 + 0.5) * wave))
            .sum()
    }

    /// The radians that a wave goes on in a step.
    fn turns(&self, courant: f64, wave: &[f64; 3]) -> f64 {
        let square: f64 = wave.iter().map(|&k| self.slope(k) * self.slope(k)).sum();
        2.0 * libm::asin(courant * libm::sqrt(square))
    }

    /// How fast a wave goes on the grid, compared with how fast it should.
    ///
    /// `courant` is the number of cells it should go in a step, `direction` a unit vector, and
    /// `length` the length of the wave in cells.
    pub fn speed(&self, courant: f64, direction: [f64; 3], length: f64) -> f64 {
        let wave = TAU / length;
        self.turns(courant, &direction.map(|part| part * wave)) / (courant * wave)
    }

    /// The weights, from the nearest value to the furthest.
    pub fn values(&self) -> &[f64] {
        &self.values[..self.reach]
    }

    /// How many values there are on each side.
    pub(crate) fn reach(&self) -> usize {
        self.reach
    }
}

/// Solve linear equations, whose right side is the last column.
fn solve(mut m: [[f64; MOST + 1]; MOST]) -> [f64; MOST] {
    // The matrix is symmetric and positive, so no row has to move.
    for i in 0..MOST {
        let row = m[i].map(|cell| cell / m[i][i]);
        for (j, other) in m.iter_mut().enumerate() {
            if j != i {
                let factor = other[i];
                for (cell, own) in other.iter_mut().zip(row) {
                    *cell -= factor * own;
                }
            }
        }
        m[i] = row;
    }
    m.map(|row| row[MOST])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worst error of the speed for waves of at least `shortest` cells.
    fn worst(weights: &Weights, courant: f64, axes: usize, shortest: f64) -> f64 {
        let mut worst: f64 = 0.0;
        for i in 0..=20 {
            let turn = PI / 4.0 * f64::from(i) / 20.0;
            for j in 0..=20 {
                let up = if axes == 3 {
                    PI / 2.0 * f64::from(j) / 20.0
                } else {
                    0.0
                };
                let flat = libm::cos(up);
                let direction = [
                    flat * libm::cos(turn),
                    flat * libm::sin(turn),
                    libm::sin(up),
                ];
                for length in [1.0, 1.1, 1.3, 1.7, 2.5, 5.0, 10.0] {
                    let speed = weights.speed(courant, direction, shortest * length);
                    worst = worst.max((speed - 1.0).abs());
                }
            }
        }
        worst
    }

    #[test]
    fn fitted_weights_are_far_better_than_simple_ones() {
        for (axes, limit) in [(2, 1.5e-3), (3, 2.5e-3)] {
            let simple = Weights::fitted(Stencil::Simple, &[0.5], axes);
            let step = Weights::longest_step(Stencil::Simple, axes);
            let off = worst(&simple, 0.99 * step, axes, 4.0);
            println!("{axes}D, simple: {off:.1e}");
            assert!(off > 0.05);
            let stencil = Stencil::Wide { shortest: 4.0 };
            let courant = 0.5 * Weights::longest_step(stencil, axes);
            let weights = Weights::fitted(stencil, &[courant], axes);
            let off = worst(&weights, courant, axes, 4.0);
            println!("{axes}D, wide: {off:.1e} with {:?}", weights.values());
            assert!(off < limit, "{off:e}");
        }
    }

    #[test]
    fn fits_are_stable_up_to_the_published_step() {
        for axes in [2, 3] {
            for shortest in [2.5, 3.0, 4.0, 8.0, 20.0] {
                for slow in [1.0, 0.7, 0.2] {
                    for part in [0.1, 0.5, 1.0] {
                        let stencil = Stencil::Wide { shortest };
                        let courant = part * Weights::longest_step(stencil, axes);
                        let courants = [courant, courant * slow];
                        let weights = Weights::fitted(stencil, &courants, axes);
                        assert!(weights.limit(axes) >= courant);
                        let sum: f64 = weights
                            .values()
                            .iter()
                            .enumerate()
                            .map(|(i, w)| w * (2 * i + 1) as f64)
                            .sum();
                        assert!((sum - 1.0).abs() < 0.02, "long waves: {sum}");
                    }
                }
            }
        }
    }
}
