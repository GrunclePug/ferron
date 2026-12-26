//! Radio light of hot electrons in a magnetic field.
//!
//! Electrons that are almost as fast as light circle around the field and shine forwards
//! (synchrotron light). For electrons with a temperature the light they make, the light they take
//! and how they turn polarisation follow from fits [223, 224]. Units here are those of radio
//! astronomers: centimetres, grams, seconds and gauss.

use crate::stokes::Medium;

/// Charge of an electron, in units of cm^3/2 g^1/2 / s.
pub const CHARGE: f64 = 4.803_204_712_570_263e-10;
/// Speed of light in cm/s.
pub const LIGHT: f64 = 2.997_924_58e10;
/// Mass of an electron in g.
pub const ELECTRON: f64 = 9.109_383_701_5e-28;
/// Mass of a proton in g.
pub const PROTON: f64 = 1.672_621_923_69e-24;
/// Planck's constant in erg s.
pub const PLANCK: f64 = 6.626_070_15e-27;
/// Boltzmann's constant in erg/K.
pub const BOLTZMANN: f64 = 1.380_649e-16;
/// `G M / c³` of the Sun in seconds, so times [`LIGHT`] it is the length `G M / c²`.
pub const SUN_SECONDS: f64 = 4.925_490_947e-6;
/// A parsec in cm.
pub const PARSEC: f64 = 3.085_677_581_491_367e18;
/// The radio astronomers' unit of flux, in erg/s/cm²/Hz.
pub const JANSKY: f64 = 1e-23;

/// Hot electrons in a magnetic field, as they are for something that moves with them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Electrons {
    /// How many there are in a cm³.
    pub density: f64,
    /// Temperature, as `k T / (m c²)`. One is 5.9 billion kelvin.
    pub heat: f64,
    /// Strength of the magnetic field in gauss.
    pub field: f64,
}

/// `K0`, `K1` and `K2` of Bessel at `x`, all times `e^x`.
pub fn bessel(x: f64) -> [f64; 3] {
    // ∫ exp(x - x cosh t) cosh(nt) dt by the trapezoidal rule, which is almost exact here.
    let step = 0.05;
    let mut sums = [0.5, 0.5, 0.5];
    for index in 1..2000 {
        let t = step * f64::from(index);
        let part = libm::exp(-2.0 * x * libm::pow(libm::sinh(0.5 * t), 2.0));
        let most = part * libm::cosh(2.0 * t);
        sums[0] += part;
        sums[1] += part * libm::cosh(t);
        sums[2] += most;
        if most < 1e-17 * sums[2] {
            break;
        }
    }
    sums.map(|sum| sum * step)
}

/// `B(ν, T)` of Planck in erg/s/cm²/Hz/sr, for a temperature as `k T / (m c²)`.
pub fn planck(frequency: f64, heat: f64) -> f64 {
    let x = PLANCK * frequency / (heat * ELECTRON * LIGHT * LIGHT);
    2.0 * PLANCK * frequency * (frequency / LIGHT) * (frequency / LIGHT) / libm::expm1(x)
}

impl Electrons {
    /// How much to use of the fit for hot electrons, from 0 to 1.
    pub(crate) fn hot(heat: f64) -> f64 {
        (0.5 * (heat - 1.0)).clamp(0.0, 1.0)
    }

    /// What they do to light of this frequency in Hz, for each cm. `cos` is that of the angle
    /// between the light and the magnetic field. The axis for polarisation is at right angles to
    /// the field, which is how the light swings.
    pub fn medium(&self, frequency: f64, cos: f64) -> Medium {
        let sin = libm::sqrt((1.0 - cos * cos).max(0.0));
        let Self {
            density,
            heat,
            field,
        } = *self;
        let turns = CHARGE * field / (2.0 * std::f64::consts::PI * ELECTRON * LIGHT);
        let critical = 1.5 * turns * sin * heat * heat;
        if density <= 0.0 || heat <= 0.0 || critical <= 0.0 {
            return Medium::default();
        }
        let x = frequency / critical;
        let scale = density * CHARGE * CHARGE / LIGHT * frequency;
        let [all, line, circle] = glow(x);
        let lines = scale / (2.0 * libm::sqrt(3.0) * heat * heat);
        let emission = [
            lines * all,
            lines * line,
            0.0,
            2.0 * scale * cos / sin / (3.0 * libm::sqrt(3.0) * heat * heat * heat) * circle,
        ];
        // What shines at a temperature also takes light, by Kirchhoff's law.
        let black = planck(frequency, heat);
        let absorption = emission.map(|part| part / black);

        let [k0, k1, k2] = bessel(1.0 / heat);
        let [turn, shift, cool] = faraday(x);
        let slow = density * CHARGE * CHARGE * turns / (ELECTRON * LIGHT * frequency * frequency);
        // Dexter's change is for hot electrons only [221]. Its K0(1/Θ) has no e^(1/Θ) in it.
        let hot = Self::hot(heat);
        let less = if hot > 0.0 {
            shift * libm::exp(1.0 / heat)
        } else {
            0.0
        };
        let ratio = (hot * (k0 - less) + (1.0 - hot) * k0 * cool) / k2;
        Medium {
            emission,
            absorption,
            rotation: [
                slow * turns / frequency * sin * sin * turn * (k1 / k2 + 6.0 * heat),
                0.0,
                2.0 * slow * cos * ratio,
            ],
        }
    }
}

/// `I_I`, `I_Q` and `I_V` at `x`, the frequency over the critical one: the fits A18 to A20 of
/// Dexter (2016).
fn glow(x: f64) -> [f64; 3] {
    let third = libm::cbrt(x);
    let fade = libm::exp(-1.8899 * third);
    let (one, two) = (1.0 / third, 1.0 / (third * third));
    [
        2.5651 * (1.0 + 1.92 * one + 0.9977 * two) * fade,
        2.5651 * (1.0 + 0.932 * one + 0.4998 * two) * fade,
        (1.8138 / x + 3.423 * two + 0.02955 / libm::sqrt(x) + 2.0377 * one) * fade,
    ]
}

/// `f_m` for conversion and `ΔJ5` for rotation, by Dexter (2016), and `g` for rotation by cooler
/// electrons, by Shcherbakov (2008).
///
/// The paper prints the power 1.2 in `f_m` as 1/2. The later one [224] has it right.
pub(crate) fn faraday(x: f64) -> [f64; 3] {
    let x = 1.0 / libm::sqrt(1.5 / libm::sqrt(2.0) * 1e-3 * x);
    let slow = 0.011 * libm::exp(-x / 47.2);
    let plain = 2.011 * libm::exp(-libm::pow(x, 1.035) / 4.7)
        - libm::cos(0.5 * x) * libm::exp(-libm::pow(x, 1.2) / 2.73)
        - slow;
    let far = libm::pow(2.0, -1.0 / 3.0) / libm::pow(3.0, 23.0 / 6.0)
        * 1e4
        * std::f64::consts::PI
        * libm::pow(x, -8.0 / 3.0);
    let share = 0.5 * (1.0 + libm::tanh(10.0 * libm::log(x / 120.0)));
    [
        plain + (slow - far) * share,
        0.4379 * libm::log1p(0.001_858 * libm::pow(x, 1.503)),
        1.0 - 0.11 * libm::log1p(0.035 * x),
    ]
}

#[cfg(test)]
mod tests {
    use std::f64::consts::EULER_GAMMA;

    use super::*;

    /// `∫ f(x) dx` over all numbers above zero, for functions that fade at both ends of `ln x`.
    fn integral(f: impl Fn(f64) -> f64) -> f64 {
        let step = 0.02;
        (-1500..700)
            .map(|index| {
                let x = libm::exp(step * f64::from(index));
                f(x) * x * step
            })
            .sum()
    }

    /// `K` of any order.
    fn order(n: f64, x: f64) -> f64 {
        (0..400)
            .map(|index| {
                let t = 0.03 * f64::from(index);
                let part = 0.03 * libm::exp(-x * libm::cosh(t)) * libm::cosh(n * t);
                if index == 0 { 0.5 * part } else { part }
            })
            .sum()
    }

    /// The fits for light against the integrals that they stand for.
    #[test]
    fn fits_agree_with_their_integrals() {
        let mut worst = [0.0_f64; 3];
        for x in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0] {
            // Integrals of K over everything above y, from its formula: ∫ e^(-y cosh t) / cosh t.
            let above = |n: f64, y: f64| -> f64 {
                (0..400)
                    .map(|index| {
                        let t = 0.03 * f64::from(index);
                        let part = 0.03 * libm::exp(-y * libm::cosh(t)) * libm::cosh(n * t)
                            / libm::cosh(t);
                        if index == 0 { 0.5 * part } else { part }
                    })
                    .sum()
            };
            let sum = |power: f64, f: &dyn Fn(f64) -> f64| {
                integral(|z| {
                    let y = x / (z * z);
                    if y > 700.0 || z > 700.0 {
                        0.0
                    } else {
                        libm::pow(z, power) * libm::exp(-z) * f(y) / x
                    }
                })
            };
            let known = [
                sum(2.0, &|y| y * above(5.0 / 3.0, y)),
                sum(2.0, &|y| y * order(2.0 / 3.0, y)),
                sum(1.0, &|y| above(1.0 / 3.0, y) + y * order(1.0 / 3.0, y)),
            ];
            for (part, fit) in glow(x).into_iter().enumerate() {
                worst[part] = worst[part].max((fit / known[part] - 1.0).abs());
            }
        }
        println!("fits for I, Q and V are off by at most {worst:.4?}");
        assert!(worst.iter().all(|error| *error < 0.025));
    }

    #[test]
    fn bessel_functions_have_their_values() {
        // From the tables of Abramowitz and Stegun, times e.
        let [k0, k1, k2] = bessel(1.0);
        let e = std::f64::consts::E;
        assert!((k0 - 0.421_024_438_240_708_3 * e).abs() < 1e-14);
        assert!((k1 - 0.601_907_230_197_234_6 * e).abs() < 1e-14);
        // They belong together: K2 = K0 + 2 K1 / x.
        for x in [1e-3, 0.1, 5.0, 200.0] {
            let [k0, k1, k2] = bessel(x);
            assert!((k2 / (k0 + 2.0 * k1 / x) - 1.0).abs() < 1e-12, "{x}");
        }
        assert!((k2 - k0 - 2.0 * k1).abs() < 1e-14);
    }

    /// Very hot electrons and high frequencies: rotation goes with `ln Θ / Θ²`, and conversion with
    /// `Θ`, as in a plasma where electrons are almost as fast as light.
    #[test]
    fn faraday_has_its_limits() {
        let gas = |heat| Electrons {
            density: 1e5,
            heat,
            field: 10.0,
        };
        let turns = CHARGE * 10.0 / (2.0 * std::f64::consts::PI * ELECTRON * LIGHT);
        let frequency = 1e17;
        let slow = 1e5 * CHARGE * CHARGE * turns / (ELECTRON * LIGHT * frequency * frequency);
        let heat = 200.0;
        let [conversion, _, rotation] = gas(heat).medium(frequency, 0.6).rotation;
        let wanted = 2.0 * slow * 0.6 * (libm::log(2.0 * heat) - EULER_GAMMA) / (2.0 * heat * heat);
        assert!(
            (rotation / wanted - 1.0).abs() < 0.01,
            "{rotation:e} {wanted:e}"
        );
        let wanted = slow * turns / frequency * 0.64 * 6.0 * heat;
        assert!(
            (conversion / wanted - 1.0).abs() < 0.03,
            "{conversion:e} {wanted:e}"
        );
        // Cold gas turns light as in a radio telescope: 2 n e² ν_B cos / (m c ν²).
        let [_, _, cold] = gas(1e-3).medium(frequency, 0.6).rotation;
        assert!((cold / (2.0 * slow * 0.6) - 1.0).abs() < 0.01);
    }
}
