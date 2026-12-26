//! Light at sixteen wavelengths, which are enough to add up to the right colour at the end.

use std::sync::LazyLock;

use ferron_view::spectrum::cie_1931_xyz;

use crate::Bands;

/// How many wavelengths light in the air has.
pub(crate) const WAVES: usize = 16;

/// A number for each of them.
pub(crate) type Waves = [f32; WAVES];

/// Lumens for each watt of light at 555 nm.
const LUMENS: f64 = 683.0;

/// Sunlight above the air in W/(m² nm) and the cross-section of ozone in 1e-25 m², every 5 nm from 380.
struct Measured {
    sun: Vec<f64>,
    ozone: Vec<f64>,
}

static MEASURED: LazyLock<Measured> = LazyLock::new(|| {
    let mut measured = Measured {
        sun: vec![],
        ozone: vec![],
    };
    for line in include_str!("../../data/air.txt").lines() {
        let mut numbers = line.split(' ').map(str::parse::<f64>);
        if let (Some(Ok(_)), Some(Ok(sun)), Some(Ok(ozone))) =
            (numbers.next(), numbers.next(), numbers.next())
        {
            measured.sun.push(sun);
            measured.ozone.push(ozone);
        }
    }
    measured
});

fn between(numbers: &[f64], nanometres: f64) -> f64 {
    let last = numbers.len() - 1;
    let at = ((nanometres - 380.0) / 5.0).clamp(0.0, last as f64 - 1e-9);
    let i = at as usize;
    numbers[i] + (numbers[i + 1] - numbers[i]) * (at - i as f64)
}

/// Sunlight above the air at the mean distance of the Sun, in W/(m² nm) (Coddington and others 2021).
pub(crate) fn sunlight(nanometres: f64) -> f64 {
    between(&MEASURED.sun, nanometres)
}

/// The cross-section of a molecule of ozone at 223 K in m² (Serdyuchenko and others 2014).
pub(crate) fn ozone(nanometres: f64) -> f64 {
    between(&MEASURED.ozone, nanometres) * 1e-25
}

/// Wavelengths that are followed, and how their light adds up to bands.
#[derive(Clone, Debug)]
pub(crate) struct Nodes {
    /// In nanometres, growing.
    pub at: [f64; WAVES],
    /// For light that is some part of sunlight at each wavelength: how much of each band it is, in lux
    /// or cd/m².
    to_bands: [Waves; 4],
}

impl Default for Nodes {
    fn default() -> Self {
        Self::new(std::array::from_fn(|i| 390.0 + 22.0 * i as f64))
    }
}

impl Nodes {
    pub fn new(at: [f64; WAVES]) -> Self {
        // Between the nodes, the part of sunlight changes evenly. Beyond them it stays the same.
        let mut raw = [[0.0; WAVES]; 4];
        let mut seen = [[0.0; WAVES]; 3];
        for i in 0..=350 {
            let nanometres = 380.0 + f64::from(i);
            let step = if i == 0 || i == 350 { 0.5 } else { 1.0 };
            let power = sunlight(nanometres) * step * LUMENS;
            let right = at.partition_point(|a| *a < nanometres).clamp(1, WAVES - 1);
            let share =
                ((nanometres - at[right - 1]) / (at[right] - at[right - 1])).clamp(0.0, 1.0);
            let bands = crate::bands::shares(nanometres);
            let eye = cie_1931_xyz(nanometres);
            for (node, share) in [(right - 1, 1.0 - share), (right, share)] {
                for band in 0..4 {
                    raw[band][node] += bands[band] * power * share;
                }
                for axis in 0..3 {
                    seen[axis][node] += eye[axis] * power * share;
                }
            }
        }
        let mut to_bands = [[0.0; WAVES]; 4];
        for node in 0..WAVES {
            let exact = crate::bands::looks_like(
                std::array::from_fn(|band| raw[band][node]),
                std::array::from_fn(|axis| seen[axis][node]),
            );
            for band in 0..4 {
                to_bands[band][node] = exact[band] as f32;
            }
        }
        Self { at, to_bands }
    }

    /// Light whose parts of sunlight are known, in lux or cd/m². Its colour is exact, but a very pure
    /// one may have bands below nothing: see [`settle`].
    pub fn bands(&self, light: &Waves) -> [f32; 4] {
        self.to_bands
            .map(|row| row.iter().zip(light).map(|(a, b)| a * b).sum())
    }

    /// A number for each wavelength.
    pub fn map(&self, of: impl Fn(f64) -> f64) -> Waves {
        self.at.map(|at| of(at) as f32)
    }
}

/// The same light without anything below nothing.
pub(crate) fn settle(bands: [f32; 4]) -> Bands {
    if bands.iter().all(|band| *band >= 0.0) {
        return Bands(bands);
    }
    Bands(crate::bands::above_nothing(bands.map(f64::from)).map(|band| band as f32))
}

/// e to the power of numbers from -80 to 80, within 6 parts in a million. It is made of nothing but
/// sums and products, so all of them are computed at once.
#[inline]
pub(crate) fn exp(powers: &Waves) -> Waves {
    /// Adding this to a number leaves its nearest whole number in the lowest bits.
    const ROUND: f32 = 12_582_912.0;
    let mut out = [0.0; WAVES];
    for (out, power) in out.iter_mut().zip(powers) {
        let twos = power.clamp(-80.0, 80.0) * std::f32::consts::LOG2_E;
        let shifted = twos + ROUND;
        let rest = (twos - (shifted - ROUND)) * std::f32::consts::LN_2;
        let part = 1.0
            + rest
                * (1.0
                    + rest
                        * (0.5
                            + rest
                                * (1.666_666_6e-1
                                    + rest * (4.166_66e-2 + rest * (8.36e-3 + rest * 1.39e-3)))));
        *out = f32::from_bits(part.to_bits().wrapping_add(shifted.to_bits() << 23));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_of_e_are_right() {
        for i in 0..200 {
            let power = -70.0 + 0.37 * i as f32;
            let found = exp(&[power; WAVES])[3];
            let want = libm::expf(power);
            assert!((found / want - 1.0).abs() < 6e-6, "{power}: {found} {want}");
        }
    }

    /// The solar constant for the eye is 133,100 lux with the curve of 1924 for brightness. Ours is a
    /// formula near that of 1931.
    #[test]
    fn sunlight_above_the_air_is_as_bright_as_it_is() {
        let sun = settle(Nodes::default().bands(&[1.0; WAVES]));
        println!("{} lux, {:?}", sun.luminance(), sun.to_xyz());
        assert!((sun.luminance() / 133_100.0 - 1.0).abs() < 0.02);
    }
}
