//! What a scanning tunnelling microscope sees of the electrons on a copper surface with atoms on
//! it (Crommie, Lutz and Eigler, 1993).
//!
//! The current of the microscope follows how many electrons with a certain energy there are below
//! its tip. Each atom scatters them into round waves, which other atoms scatter again. Heller and
//! others (1994) add up all of that with one system of equations for all atoms together, and found
//! that atoms that swallow half of what comes, and scatter the rest, explain the measurement.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, TAU};
use std::sync::LazyLock;
use std::thread;

use crate::Complex;

/// Electrons that can only move along a surface, and atoms that are in their way.
#[derive(Clone, Debug, PartialEq)]
pub struct Corral {
    /// Where the atoms are, in Ångström.
    pub atoms: Vec<[f64; 2]>,
    /// The energy of the electrons, in electron volts above that of the slowest ones.
    pub energy: f64,
    /// Their mass on this surface, by that of a free electron.
    pub mass: f64,
    /// What is left of a round wave that runs into an atom, as amplitude and phase: 1 for no atom,
    /// and 0 for one that is black.
    pub left: Complex,
}

impl Corral {
    /// Radius of the round corral with 48 atoms of iron, in Ångström.
    pub const RADIUS: f64 = 71.3;

    /// Copper cut along its (111) planes, at the energy up to which electrons fill it.
    pub fn copper(atoms: Vec<[f64; 2]>) -> Self {
        Self {
            atoms,
            energy: 0.44,
            mass: 0.38,
            left: Complex::ZERO,
        }
    }

    /// The round corral of 1993.
    pub fn round() -> Self {
        let at = |i: i32| {
            let (sin, cos) = libm::sincos(TAU * f64::from(i) / 48.0);
            [Self::RADIUS * cos, Self::RADIUS * sin]
        };
        Self::copper((0..48).map(at).collect())
    }

    /// Radians for each Ångström of the electrons' waves.
    pub fn wave(&self) -> f64 {
        // Planck's constant over 2 pi, squared, by twice the mass of an electron.
        const MOTION: f64 = 3.809_982_1;
        libm::sqrt(self.energy.max(0.0) * self.mass / MOTION)
    }

    /// How many electrons there are at each place, by how many there would be without atoms.
    pub fn density(&self, places: &[[f64; 2]]) -> Vec<f64> {
        let wave = self.wave();
        let count = self.atoms.len();
        let scatter = (self.left - Complex::ONE) * 0.5;
        let far = |a: [f64; 2], b: [f64; 2]| libm::hypot(a[0] - b[0], a[1] - b[1]) * wave;
        // How waves from one atom arrive at the others, after all detours.
        let mut detours = vec![Complex::ZERO; count * count];
        for (i, a) in self.atoms.iter().enumerate() {
            for (j, b) in self.atoms.iter().enumerate() {
                detours[i * count + j] = if i == j {
                    Complex::ONE
                } else {
                    -scatter * wave_at(far(*a, *b).max(1e-3))
                };
            }
        }
        let detours = inverse(detours, count);
        let share = places.len().div_ceil(8).max(1);
        let one = |place: &[f64; 2]| {
            let there: Vec<Complex> = self
                .atoms
                .iter()
                .map(|atom| wave_at(far(*atom, *place).max(1e-2)))
                .collect();
            let mut sum = Complex::ZERO;
            for (i, row) in detours.chunks_exact(count.max(1)).enumerate() {
                // A detour is as good the other way around, so half of them are enough.
                let before = row.iter().zip(&there).take(i);
                let arrives: Complex = before.map(|(d, b)| *d * *b).sum();
                sum += there[i] * (arrives * 2.0 + row[i] * there[i]);
            }
            1.0 + (scatter * sum).re
        };
        thread::scope(|scope| {
            let parts: Vec<_> = places
                .chunks(share)
                .map(|part| scope.spawn(|| part.iter().map(one).collect::<Vec<f64>>()))
                .collect();
            parts
                .into_iter()
                .flat_map(|part| part.join().expect("adding up can't fail"))
                .collect()
        })
    }
}

/// Where [`ROUND`] starts and ends, and how many places it has for each radian.
const FIRST: f64 = 2.0;
const LAST: f64 = 90.0;
const EACH: f64 = 64.0;

/// The round wave at places that are close to each other, because a picture needs it millions of
/// times.
static ROUND: LazyLock<Vec<Complex>> = LazyLock::new(|| {
    let count = ((LAST - FIRST) * EACH) as i32 + 4;
    let place = |i: i32| FIRST + f64::from(i - 1) / EACH;
    (0..count).map(|i| hankel(place(i))).collect()
});

/// [`hankel`] from its table, by the curve of third order through the four places around. It is
/// off by less than `4e-9`, as much as the first terms far away.
fn wave_at(x: f64) -> Complex {
    if !(FIRST..LAST).contains(&x) {
        return hankel(x);
    }
    let place = (x - FIRST) * EACH;
    let low = place as usize;
    let t = place - low as f64;
    let [a, b, c] = [t + 1.0, t - 1.0, t - 2.0];
    let weights = [
        t * b * c / -6.0,
        a * b * c / 2.0,
        a * t * c / -2.0,
        a * t * b / 6.0,
    ];
    let near = ROUND[low..low + 4].iter().zip(weights);
    near.map(|(value, weight)| *value * weight).sum()
}

/// The round wave that goes out in a plane, by Hankel.
fn hankel(x: f64) -> Complex {
    if x > 25.0 {
        // Its first terms far away are exact to eight digits, and much faster.
        let size = libm::sqrt(1.0 / (FRAC_PI_2 * x));
        let y = 1.0 / (8.0 * x);
        let re = 1.0 - 4.5 * y * y + 459.375 * y * y * y * y;
        let im = -y + 37.5 * y * y * y;
        return Complex::new(re, im) * Complex::turned(size, x - FRAC_PI_4);
    }
    Complex::new(libm::j0(x), libm::y0(x))
}

/// The inverse of a matrix, by Gauss and Jordan with the largest number of each column.
fn inverse(mut matrix: Vec<Complex>, n: usize) -> Vec<Complex> {
    let mut result: Vec<Complex> = (0..n * n)
        .map(|i| f64::from(u8::from(i / n == i % n)).into())
        .collect();
    for column in 0..n {
        let largest = (column..n)
            .max_by(|a, b| {
                let power = |row: &usize| matrix[row * n + column].power();
                power(a).total_cmp(&power(b))
            })
            .unwrap_or(column);
        for i in 0..n {
            matrix.swap(column * n + i, largest * n + i);
            result.swap(column * n + i, largest * n + i);
        }
        let by = matrix[column * n + column].inverse();
        for i in 0..n {
            matrix[column * n + i] = matrix[column * n + i] * by;
            result[column * n + i] = result[column * n + i] * by;
        }
        for row in (0..n).filter(|row| *row != column) {
            let by = matrix[row * n + column];
            for i in 0..n {
                let [a, b] = [matrix[column * n + i], result[column * n + i]];
                matrix[row * n + i] -= by * a;
                result[row * n + i] -= by * b;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_as_good_as_the_functions() {
        let worst = (0..200_000)
            .map(|i| 0.01 + 0.0005 * f64::from(i))
            .map(|x| (wave_at(x) - hankel(x)).size())
            .fold(0.0, f64::max);
        println!("off by {worst:.1e} at most");
        assert!(worst < 4e-9);
    }

    #[test]
    fn an_inverse_undoes() {
        let mut rng = ferron_core::Rng::new(5, 0);
        let n = 12;
        let matrix: Vec<Complex> = (0..n * n)
            .map(|_| Complex::new(crate::fraction(&mut rng), crate::fraction(&mut rng)))
            .collect();
        let other = inverse(matrix.clone(), n);
        for i in 0..n {
            for j in 0..n {
                let sum: Complex = (0..n).map(|k| matrix[i * n + k] * other[k * n + j]).sum();
                let one = f64::from(u8::from(i == j));
                assert!((sum - one.into()).size() < 1e-11);
            }
        }
    }

    #[test]
    fn far_waves_fit_to_near_ones() {
        let off = [25.001, 40.0, 100.0]
            .map(|x| (hankel(x) - Complex::new(libm::j0(x), libm::y0(x))).size());
        let worst = off.into_iter().fold(0.0, f64::max);
        println!("far waves are off by {worst:.1e}");
        assert!(worst < 1e-8);
    }

    /// One atom alone has a formula: its waves meet those that come in.
    #[test]
    fn one_atom_makes_rings() {
        let mut corral = Corral::copper(vec![[3.0, -2.0]]);
        corral.left = Complex::turned(0.4, 1.0);
        let k = corral.wave();
        let length = TAU / k;
        println!("a wave is {length:.2} Å long");
        assert!((length - 30.0).abs() < 0.2);
        for far in [5.0, 21.0, 60.0] {
            let found = corral.density(&[[3.0 + far, -2.0]])[0];
            let wave = Complex::new(libm::j0(k * far), libm::y0(k * far));
            let expected = 1.0 + ((corral.left - Complex::ONE) * 0.5 * wave * wave).re;
            assert!((found - expected).abs() < 1e-9);
        }
        // No atoms, no rings.
        corral.left = Complex::ONE;
        assert!((corral.density(&[[8.0, 9.0]])[0] - 1.0).abs() < 1e-14);
    }

    /// The states of a round box with hard walls are where Bessel's function is 0. The corral has
    /// a peak in the middle near each of those without turns.
    #[test]
    fn the_middle_has_the_levels_of_a_round_box() {
        let mut corral = Corral::round();
        let middle: Vec<[f64; 2]> = (100..700)
            .map(|step| {
                corral.energy = f64::from(step) * 0.001;
                [corral.energy, corral.density(&[[0.0, 0.0]])[0]]
            })
            .collect();
        let peaks: Vec<f64> = middle
            .windows(3)
            .filter(|w| w[1][1] > w[0][1] && w[1][1] > w[2][1])
            .map(|w| w[1][0])
            .collect();
        let zeros = [8.653_728, 11.791_534, 14.930_918, 18.071_064];
        let levels = zeros.map(|zero: f64| {
            let wave = zero / Corral::RADIUS;
            wave * wave * 3.809_982_1 / corral.mass
        });
        println!("peaks at {peaks:.3?} eV, a box with hard walls has {levels:.3?}");
        assert_eq!(peaks.len(), 4);
        for (peak, level) in peaks.iter().zip(levels) {
            assert!((peak / level - 1.0).abs() < 0.05);
        }
    }
}
