//! Formulas for what the simulations should find. As everywhere in this crate, Planck's constant
//! divided by `2 pi` is 1.

use std::f64::consts::PI;

use crate::{Complex, schmidt_number};

/// The chance to get through a wall with sharp edges.
pub fn through_wall(energy: f64, height: f64, width: f64, mass: f64) -> f64 {
    if energy <= 0.0 {
        return 0.0;
    }
    let left = height - energy;
    let turn = libm::sqrt(2.0 * mass * left.abs()) * width;
    // Close to the top both forms go to the same limit.
    let square = if turn < 1e-6 {
        2.0 * mass * width * width * left
    } else if left > 0.0 {
        let sinh = libm::sinh(turn);
        sinh * sinh
    } else {
        let sin = libm::sin(turn);
        -sin * sin
    };
    if turn < 1e-6 {
        return 1.0 / (1.0 + height * height * 0.5 * mass * width * width / energy);
    }
    1.0 / (1.0 + height * height * square / (4.0 * energy * left))
}

/// The chance to get over or through a soft hill with the height `height / cosh²(x / width)`
/// (Eckart, 1930).
pub fn through_hill(energy: f64, height: f64, width: f64, mass: f64) -> f64 {
    if energy <= 0.0 {
        return 0.0;
    }
    let wave = libm::sinh(PI * libm::sqrt(2.0 * mass * energy) * width);
    let inside = 8.0 * mass * height * width * width - 1.0;
    let hill = if inside > 0.0 {
        libm::cosh(0.5 * PI * libm::sqrt(inside))
    } else {
        libm::cos(0.5 * PI * libm::sqrt(-inside))
    };
    wave * wave / (wave * wave + hill * hill)
}

/// Two particles with a mass of 1 that fly at each other with the same speed, in packets that are
/// `wide` (one standard deviation), and push each other when they meet. `passes` is the chance to pass
/// each other if both have a speed.
///
/// Returns the chance that they have changed sides after some meetings, and how many states each one
/// is in then, as [`crate::schmidt_number`] counts them. After the first time, they have to come back as
/// from a bowl. A meeting turns "as before" into "changed sides" by an angle, so the two ways add up again
/// each time. Harshman and Singh (2008) have this for the first one.
pub fn after_meetings(
    passes: impl Fn(f64) -> f64,
    speed: f64,
    wide: f64,
    meetings: u32,
) -> [f64; 2] {
    const SPEEDS: usize = 64;
    // How much faster than the mean one of them is.
    let more = |i: usize| (i as f64 - 31.5) * 0.15 / (2.0 * wide);
    let part = |i: usize| libm::exp(-more(i) * more(i) * wide * wide);
    let mut stay = Vec::with_capacity(SPEEDS * SPEEDS);
    let mut change = Vec::with_capacity(SPEEDS * SPEEDS);
    for i in 0..SPEEDS {
        for j in 0..SPEEDS {
            // Only the speed at which they meet counts.
            let chance = passes(speed + 0.5 * (more(i) + more(j)));
            let angle = f64::from(meetings) * libm::asin(libm::sqrt(chance.clamp(0.0, 1.0)));
            let (sin, cos) = libm::sincos(angle);
            let both = part(i) * part(j);
            stay.push(Complex::from(both * cos));
            change.push(Complex::from(both * sin));
        }
    }
    // Both ways are apart in space, so their states have nothing to do with each other.
    let ways = [&stay, &change].map(|way| {
        let chance: f64 = way.iter().map(|value| value.power()).sum();
        (chance, chance * chance / schmidt_number(way, SPEEDS))
    });
    let all = ways[0].0 + ways[1].0;
    [ways[1].0 / all, all * all / (ways[0].1 + ways[1].1)]
}

/// How wide a free packet is after a time: one standard deviation.
pub fn spread(start: f64, mass: f64, time: f64) -> f64 {
    let grown = time / (2.0 * mass * start * start);
    start * libm::sqrt(1.0 + grown * grown)
}

/// A state of a particle on a spring along one axis, which has the energy
/// `(number + 1/2) * frequency`.
pub fn oscillator(number: u32, frequency: f64, mass: f64, place: f64) -> f64 {
    let x = libm::sqrt(mass * frequency) * place;
    let mut last = 0.0;
    let mut now = libm::sqrt(libm::sqrt(mass * frequency / PI)) * libm::exp(-0.5 * x * x);
    for n in 0..number {
        let n = f64::from(n);
        let next = libm::sqrt(2.0 / (n + 1.0)) * x * now - libm::sqrt(n / (n + 1.0)) * last;
        (last, now) = (now, next);
    }
    now
}

/// The energy of the states of hydrogen, in hartrees.
pub fn hydrogen_energy(shell: u32) -> f64 {
    -0.5 / f64::from(shell * shell)
}

/// A state of the electron of hydrogen in units of atoms. `shell` is from 1, `round` from 0 to
/// `shell - 1`, and `turns`, from `-round` to `round`, is how often the phase turns around z.
pub fn hydrogen(shell: u32, round: u32, turns: i32, [x, y, z]: [f64; 3]) -> Complex {
    let far = libm::sqrt(x * x + y * y + z * z).max(1e-12);
    let n = f64::from(shell);
    let l = f64::from(round);
    let scaled = 2.0 * far / n;
    // Laguerre's polynomials by their recursion.
    let alpha = 2.0 * l + 1.0;
    let [mut last, mut now] = [0.0, 1.0];
    let nodes = shell.saturating_sub(round + 1);
    for k in 0..nodes {
        let k = f64::from(k);
        let next = ((2.0 * k + 1.0 + alpha - scaled) * now - (k + alpha) * last) / (k + 1.0);
        (last, now) = (now, next);
    }
    let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
    let size =
        libm::sqrt(8.0 / (n * n * n) * factorial(nodes) / (2.0 * n * factorial(shell + round)));
    let radial = size * libm::exp(-0.5 * scaled) * libm::pow(scaled, l) * now;
    radial * sphere(round, turns, [x / far, y / far, z / far])
}

/// A wave on a sphere in a direction with a length of 1 (with the sign of Condon and Shortley).
pub fn sphere(round: u32, turns: i32, [x, y, z]: [f64; 3]) -> Complex {
    let m = turns.unsigned_abs();
    if m > round {
        return Complex::ZERO;
    }
    // Legendre's functions, without the part that makes them turn.
    let mut now = (1..=m).map(|k| -f64::from(2 * k - 1)).product::<f64>();
    let mut last = 0.0;
    for l in m..round {
        let [l, m] = [l, m].map(f64::from);
        let next = ((2.0 * l + 1.0) * z * now - (l + m) * last) / (l + 1.0 - m);
        (last, now) = (now, next);
    }
    let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
    let size = f64::from(2 * round + 1) / (4.0 * PI) * factorial(round - m) / factorial(round + m);
    let turn = (0..m).fold(Complex::ONE, |all, _| all * Complex::new(x, y));
    let value = turn * (now * libm::sqrt(size));
    if turns < 0 {
        let sign = if m.is_multiple_of(2) { 1.0 } else { -1.0 };
        value.conj() * sign
    } else {
        value
    }
}

/// The chance that an atom is still excited after a time, if it began so with this many photons, for
/// a coupling and a detuning as in [`crate::AtomSettings`] (Jaynes and Cummings, 1963).
pub fn still_excited(photons: usize, coupling: f64, detuning: f64, time: f64) -> f64 {
    let square = 4.0 * coupling * coupling * (photons as f64 + 1.0);
    let all = square + detuning * detuning;
    if all == 0.0 {
        return 1.0;
    }
    let sin = libm::sin(0.5 * libm::sqrt(all) * time);
    1.0 - square / all * sin * sin
}

/// The same for light with chances for its numbers of photons.
pub fn still_excited_in(chances: &[f64], coupling: f64, detuning: f64, time: f64) -> f64 {
    let parts = chances.iter().enumerate();
    parts
        .map(|(n, chance)| chance * still_excited(n, coupling, detuning, time))
        .sum()
}

/// When an atom in the light of a laser stops to swing, and when it starts again (Eberly, Narozhny and
/// Sanchez-Mondragon, 1980). The first is when the swings are down to `exp(-1)`. For many photons, and
/// an atom that begins excited: it adds one photon.
pub fn collapse_and_revival(photons: f64, coupling: f64) -> [f64; 2] {
    [
        libm::sqrt(2.0) / coupling,
        2.0 * PI * libm::sqrt(photons + 1.0) / coupling,
    ]
}

/// How often an atom in a laser sends out a photon a time after another one, by how often it does so
/// on average (Carmichael and Walls, 1976). `drive` is how fast the laser turns the atom over and
/// back, and `decay` is as in [`crate::AtomSettings`].
pub fn after_a_photon(drive: f64, decay: f64, time: f64) -> f64 {
    let slower = 0.75 * decay;
    let square = drive * drive - 0.0625 * decay * decay;
    let turn = libm::sqrt(square.abs()) * time;
    // Both forms have the same limit in between.
    let [cos, sin] = if turn < 1e-9 {
        [1.0, time]
    } else if square > 0.0 {
        [libm::cos(turn), libm::sin(turn) / turn * time]
    } else {
        [libm::cosh(turn), libm::sinh(turn) / turn * time]
    };
    1.0 - libm::exp(-slower * time) * (cos + slower * sin)
}

/// How much of the time an atom in a laser is excited in the end.
pub fn mostly_excited(drive: f64, decay: f64, detuning: f64) -> f64 {
    let strong = 0.5 * drive * drive;
    0.5 * strong / (detuning * detuning + 0.25 * decay * decay + strong)
}

impl std::ops::Mul<Complex> for f64 {
    type Output = Complex;
    fn mul(self, value: Complex) -> Complex {
        value * self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walls_and_hills() {
        // The two forms meet at the top.
        let [below, top, above] =
            [0.999_999, 1.0, 1.000_001].map(|e| through_wall(e, 1.0, 1.5, 1.0));
        assert!((below - top).abs() < 1e-5 && (above - top).abs() < 1e-5);
        assert!((top - 1.0 / (1.0 + 0.5 * 1.5 * 1.5)).abs() < 1e-14);
        // A wall whose waves fit inside lets everything through.
        let energy = 1.0 + 0.5 * PI * PI / (1.5 * 1.5);
        assert!((through_wall(energy, 1.0, 1.5, 1.0) - 1.0).abs() < 1e-14);
        assert!(through_hill(0.2, 1.0, 1.0, 1.0) < through_hill(0.5, 1.0, 1.0, 1.0));
    }

    /// States are as long as they should be, and have nothing to do with each other.
    #[test]
    fn states_of_hydrogen_are_normal() {
        // Places on a sphere by Gauss's rule are more work than a simple sum that is fine enough.
        let states = [
            (1, 0, 0),
            (2, 0, 0),
            (2, 1, 0),
            (2, 1, 1),
            (3, 2, -1),
            (3, 1, 1),
            (3, 2, 2),
        ];
        let [far, around, along] = [400, 16, 200];
        let mut sums = vec![Complex::ZERO; states.len() * states.len()];
        for i in 0..far {
            let r = (f64::from(i) + 0.5) * 40.0 / f64::from(far);
            for j in 0..along {
                let z = (f64::from(j) + 0.5) * 2.0 / f64::from(along) - 1.0;
                let flat = libm::sqrt(1.0 - z * z);
                for k in 0..around {
                    let (sin, cos) = libm::sincos(f64::from(k) * 2.0 * PI / f64::from(around));
                    let at = [r * flat * cos, r * flat * sin, r * z];
                    let part = r * r * 40.0 / f64::from(far) * 2.0 / f64::from(along) * 2.0 * PI
                        / f64::from(around);
                    let values = states.map(|(n, l, m)| hydrogen(n, l, m, at));
                    for (a, x) in values.iter().enumerate() {
                        for (b, y) in values.iter().enumerate() {
                            sums[a * states.len() + b] += x.conj() * *y * part;
                        }
                    }
                }
            }
        }
        for a in 0..states.len() {
            for b in 0..states.len() {
                let expected = if a == b { 1.0 } else { 0.0 };
                let sum = sums[a * states.len() + b];
                assert!((sum - expected.into()).size() < 2e-3, "{a} {b} {sum:?}");
            }
        }
    }

    #[test]
    fn states_on_a_spring_are_normal() {
        for a in 0..6 {
            for b in 0..6 {
                let sum: f64 = (-400..400)
                    .map(|i| {
                        let x = f64::from(i) * 0.02;
                        0.02 * oscillator(a, 1.7, 0.8, x) * oscillator(b, 1.7, 0.8, x)
                    })
                    .sum();
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!((sum - expected).abs() < 1e-7);
            }
        }
    }
}
