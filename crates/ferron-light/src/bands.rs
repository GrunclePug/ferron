//! Light as numbers: four bands of wavelengths instead of red, green and blue.
//!
//! A surface reflects each wavelength on its own, so three colours are only right for a single
//! reflection under daylight. Four numbers cost a graphics card the same as three. `data/bands.py`
//! chooses the bands, and compares them with whole spectra: after one to three reflections under ten
//! kinds of lamps, colours are off by 2.1 on average (CIEDE2000), against 8.6 for the red, green and
//! blue of Rec. 709.

use std::ops::{Add, AddAssign, Mul};

use bytemuck::{Pod, Zeroable};
use ferron_view::spectrum::{cie_1931_xyz, planck_lambda};
use glam::{DMat3, DVec3};

/// Wavelengths in nanometres around which the bands are.
const KNOTS: [f64; 4] = [473.1, 497.1, 604.5, 622.4];
/// How much of the way from one knot to the next is shared by both bands.
const SOFT: f64 = 0.37;
/// What the eye makes of the bands: X, Y and Z of CIE 1931.
pub(crate) const TO_XYZ: [[f64; 4]; 3] = [
    [0.13941108, 0.09322474, 0.5479657, 0.68248311],
    [0.00244118, 0.81342425, 0.42655121, 0.28429776],
    [0.80842506, 0.16533786, 0.00159152, -0.03328575],
];
/// How much a surface reflects in each band, from its colour in linear Rec. 709 under daylight. Each
/// row adds up to 1.
pub(crate) const OF_COLOUR: [[f64; 3]; 4] = [
    [0.03525804, 0.02133595, 0.94340601],
    [-0.05625517, 0.91713284, 0.13912233],
    [0.38261639, 0.65235671, -0.0349731],
    [1.01903408, -0.15485887, 0.13582479],
];
/// CIE standard illuminant D65 from 380 to 730 nm, every 10 nm.
const DAYLIGHT: [f64; 36] = [
    49.9755, 54.6482, 82.7549, 91.486, 93.4318, 86.6823, 104.865, 117.008, 117.812, 114.861,
    115.923, 108.811, 109.354, 107.802, 104.79, 107.689, 104.405, 104.046, 100.0, 96.3342, 95.788,
    88.6856, 90.0062, 89.5991, 87.6987, 83.2886, 83.6992, 80.0268, 80.2146, 82.2778, 78.2842,
    69.7213, 71.6091, 74.349, 61.604, 69.8856,
];

/// The wavelengths that count, in nanometres.
fn wavelengths() -> impl Iterator<Item = f64> {
    (0..71).map(|i| 380.0 + 5.0 * f64::from(i))
}

/// Daylight at a wavelength in nanometres (CIE standard illuminant D65).
pub fn daylight(nanometres: f64) -> f64 {
    let at = ((nanometres - 380.0) / 10.0).clamp(0.0, 34.999);
    let i = at as usize;
    DAYLIGHT[i] + (DAYLIGHT[i + 1] - DAYLIGHT[i]) * (at - i as f64)
}

/// How much a wavelength counts in each band.
pub(crate) fn shares(nanometres: f64) -> [f64; 4] {
    let eye: f64 = cie_1931_xyz(nanometres).iter().sum::<f64>() + 0.02;
    // From 0 to 1 on the way from one knot to the next.
    let rise = |i: usize| {
        let half = (KNOTS[i + 1] - KNOTS[i]) / 2.0;
        let along = (nanometres - KNOTS[i] - half) / (2.0 * half * SOFT);
        (0.5 + along).clamp(0.0, 1.0)
    };
    std::array::from_fn(|i| {
        let from = if i > 0 { rise(i - 1) } else { 1.0 };
        let to = if i < 3 { 1.0 - rise(i) } else { 1.0 };
        from * to * eye
    })
}

/// Light, or a part of it, in four bands of wavelengths from blue to red.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Bands(pub [f32; 4]);

impl Bands {
    /// No light.
    pub const NONE: Self = Self([0.0; 4]);
    /// All of it.
    pub const ALL: Self = Self([1.0; 4]);

    /// How much a surface reflects, or a pane lets through, whose colour is `colour` in daylight. In
    /// linear Rec. 709 from 0 to 1.
    pub fn of_colour(colour: [f32; 3]) -> Self {
        Self(OF_COLOUR.map(|row| {
            let sum: f64 = row
                .iter()
                .zip(colour)
                .map(|(part, c)| part * f64::from(c))
                .sum();
            sum.clamp(0.0, 1.0) as f32
        }))
    }

    /// The same for a colour as one finds it in pictures, from 0 to 255 in sRGB.
    pub fn of_srgb(colour: [u8; 3]) -> Self {
        Self::of_colour(colour.map(from_srgb))
    }

    /// The same for a surface that reflects `part` of each wavelength in nanometres.
    pub fn of_surface(part: impl Fn(f64) -> f64) -> Self {
        let (mut sum, mut all) = ([0.0; 4], [0.0; 4]);
        for at in wavelengths() {
            let shares = shares(at);
            for i in 0..4 {
                let light = shares[i] * daylight(at);
                all[i] += light;
                sum[i] += light * part(at);
            }
        }
        Self(std::array::from_fn(|i| (sum[i] / all[i]) as f32))
    }

    /// Light whose spectrum has `power` at each wavelength in nanometres, made as bright as one unit:
    /// a luminance of 1 cd/m², if that is what the numbers mean. Its colour is exact.
    pub fn of_light(power: impl Fn(f64) -> f64) -> Self {
        let (mut bands, mut seen) = ([0.0; 4], DVec3::ZERO);
        for at in wavelengths() {
            let (shares, power) = (shares(at), power(at));
            for i in 0..4 {
                bands[i] += shares[i] * power;
            }
            seen += DVec3::from(cie_1931_xyz(at)) * power;
        }
        Self::exactly(bands, seen)
    }

    /// Light of a colour in linear Rec. 709, for lamps that say no more than that. The colour can also
    /// say how bright it is: `[1.0; 3]` is one unit.
    pub fn of_lit_colour(colour: [f32; 3]) -> Self {
        let bright = colour.iter().fold(0.0_f32, |a, b| a.max(*b));
        if bright <= 0.0 {
            return Self::NONE;
        }
        let part = Self::of_colour(colour.map(|c| c / bright));
        let day = Self::of_light(daylight);
        Self(std::array::from_fn(|i| part.0[i] * day.0[i] * bright))
    }

    /// The light of something that glows because it is hot, at a temperature in kelvins. As bright as
    /// one unit. A candle has 1900 K, a light bulb 2700 K, the Sun 5800 K.
    pub fn of_heat(kelvins: f64) -> Self {
        Self::of_light(|at| planck_lambda(at * 1e-9, kelvins))
    }

    /// Bands that look exactly like X, Y and Z, and are as close to `bands` as they can be.
    fn exactly(bands: [f64; 4], seen: DVec3) -> Self {
        let rows = TO_XYZ;
        let exact = above_nothing(looks_like(bands, seen.to_array()));
        let bright: f64 = (0..4).map(|i| rows[1][i] * exact[i]).sum();
        Self(exact.map(|band| (band / bright) as f32))
    }

    /// X, Y and Z of CIE 1931. Y is the luminance.
    pub fn to_xyz(self) -> [f32; 3] {
        TO_XYZ.map(|row| (0..4).map(|i| row[i] * f64::from(self.0[i])).sum::<f64>() as f32)
    }

    /// How bright it looks: Y.
    pub fn luminance(self) -> f32 {
        self.to_xyz()[1]
    }
}

/// The bands nearest to some others that look exactly like X, Y and Z. Those of a pure colour can be below
/// nothing.
pub(crate) fn looks_like(bands: [f64; 4], seen: [f64; 3]) -> [f64; 4] {
    let rows = TO_XYZ;
    let squares = DMat3::from_cols_array_2d(&std::array::from_fn(|a| {
        std::array::from_fn(|b| (0..4).map(|i| rows[a][i] * rows[b][i]).sum())
    }));
    let now = DVec3::from_array(rows.map(|row| (0..4).map(|i| row[i] * bands[i]).sum()));
    let turn = squares.inverse() * (DVec3::from_array(seen) - now);
    std::array::from_fn(|i| bands[i] + (0..3).map(|a| rows[a][i] * turn[a]).sum::<f64>())
}

/// The one direction in which the bands of light can change without the eye seeing it.
pub(crate) fn unseen() -> [f64; 4] {
    std::array::from_fn(|i| {
        let rest: Vec<usize> = (0..4).filter(|j| *j != i).collect();
        let minor = DMat3::from_cols_array_2d(&std::array::from_fn(|a| {
            std::array::from_fn(|b| TO_XYZ[b][rest[a]])
        }));
        minor.determinant() * if i % 2 == 0 { 1.0 } else { -1.0 }
    })
}

/// The same light with bands that aren't below nothing. It looks the same if there is such light.
pub(crate) fn above_nothing(mut exact: [f64; 4]) -> [f64; 4] {
    // A pure colour can end up below nothing.
    let unseen = unseen();
    let (mut least, mut most) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..4 {
        let bound = -exact[i] / unseen[i];
        if unseen[i] > 0.0 {
            least = least.max(bound);
        } else {
            most = most.min(bound);
        }
    }
    let shift = if least <= most {
        0.0_f64.clamp(least, most)
    } else {
        0.0
    };
    for i in 0..4 {
        exact[i] = (exact[i] + shift * unseen[i]).max(0.0);
    }
    exact
}

impl Mul<f32> for Bands {
    type Output = Self;
    fn mul(self, by: f32) -> Self {
        Self(self.0.map(|band| band * by))
    }
}

impl Mul for Bands {
    type Output = Self;
    fn mul(self, by: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] * by.0[i]))
    }
}

impl Add for Bands {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + other.0[i]))
    }
}

impl AddAssign for Bands {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

/// From a number in a picture to light from 0 to 1.
pub(crate) fn from_srgb(value: u8) -> f32 {
    let v = f32::from(value) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        libm::powf((v + 0.055) / 1.055, 2.4)
    }
}

/// And back.
pub(crate) fn to_srgb(light: f32) -> u8 {
    let v = if light <= 0.0031308 {
        light * 12.92
    } else {
        1.055 * libm::powf(light, 1.0 / 2.4) - 0.055
    };
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Wavelengths for light that is taken apart, such as in a prism.
pub(crate) const HUES: usize = 64;

/// [`HUES`] wavelengths that a photon can get with the same chance: what is left of each of its bands,
/// and the wavelengths in micrometres. The parts of each band add up to [`HUES`].
pub(crate) fn hues() -> ([[f32; 4]; HUES], [f32; HUES]) {
    const FINE: usize = 1400;
    let at = |i: usize| 380.0 + (i as f64 + 0.5) * 350.0 / FINE as f64;
    let mut sums = [0.0; 4];
    for i in 0..FINE {
        for (sum, share) in sums.iter_mut().zip(shares(at(i))) {
            *sum += share;
        }
    }
    let mut parts = [[0.0_f64; 4]; HUES];
    let mut middle = [[0.0_f64; 2]; HUES];
    let mut all = 0.0;
    for i in 0..FINE {
        let part: [f64; 4] = std::array::from_fn(|band| shares(at(i))[band] / sums[band]);
        let chance = part.iter().sum::<f64>() / 4.0;
        // A thin slice belongs to one or two hues.
        let (mut left, mut from) = (chance, all);
        while left > 1e-15 {
            let hue = ((from * HUES as f64 + 1e-9) as usize).min(HUES - 1);
            let room = (hue + 1) as f64 / HUES as f64 - from;
            let take = if hue == HUES - 1 {
                left
            } else {
                left.min(room)
            };
            for band in 0..4 {
                parts[hue][band] += part[band] * take / chance;
            }
            middle[hue][0] += at(i) * take;
            middle[hue][1] += take;
            left -= take;
            from += take;
        }
        all += chance;
    }
    (
        parts.map(|part| part.map(|share| (share * HUES as f64) as f32)),
        middle.map(|[sum, all]| (sum / all * 1e-3) as f32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// X, Y and Z to linear Rec. 709.
    fn colour([x, y, z]: [f32; 3]) -> [f32; 3] {
        [
            3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
            -0.969266 * x + 1.8760108 * y + 0.041556 * z,
            0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
        ]
    }

    #[test]
    fn colours_in_daylight_stay_as_they_are() {
        let day = Bands::of_light(daylight);
        assert_eq!(
            Bands::of_colour([1.0; 3]).0.map(|b| (b * 1e6).round()),
            [1e6; 4]
        );
        for c in [
            [0.8, 0.8, 0.8],
            [0.6, 0.2, 0.1],
            [0.1, 0.5, 0.2],
            [0.1, 0.2, 0.7],
        ] {
            let seen = colour((day * Bands::of_colour(c)).to_xyz());
            for i in 0..3 {
                assert!((seen[i] - c[i]).abs() < 0.012, "{c:?} looks like {seen:?}");
            }
        }
    }

    #[test]
    fn lamps_have_their_exact_colour() {
        for kelvins in [1900.0, 2700.0, 4000.0, 5800.0, 12000.0] {
            let mut want = [0.0; 3];
            for at in wavelengths() {
                let power = planck_lambda(at * 1e-9, kelvins);
                for (sum, part) in want.iter_mut().zip(cie_1931_xyz(at)) {
                    *sum += part * power;
                }
            }
            let bands = Bands::of_heat(kelvins);
            assert!(bands.0.iter().all(|b| *b >= 0.0));
            let seen = bands.to_xyz();
            for i in 0..3 {
                let want = (want[i] / want[1]) as f32;
                assert!((seen[i] - want).abs() < 1e-5, "{kelvins} K: {seen:?}");
            }
        }
        // Light of a single colour, such as that of a sodium lamp, isn't below nothing in any band.
        let sodium = Bands::of_light(|at| f64::from((585.0..592.0).contains(&at)));
        println!("sodium {sodium:?} {:?}", sodium.to_xyz());
        assert!(sodium.0.iter().all(|b| *b >= 0.0));
        assert!((sodium.luminance() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn hues_share_the_light() {
        let (parts, at) = hues();
        for band in 0..4 {
            let sum: f32 = parts.iter().map(|part| part[band]).sum();
            assert!((sum - HUES as f32).abs() < 0.01, "band {band}: {sum}");
        }
        for (part, at) in parts.iter().zip(at) {
            let sum: f32 = part.iter().sum();
            assert!((sum - 4.0).abs() < 0.01, "{at}: {part:?}");
        }
        assert!(at.is_sorted() && at[0] > 0.38 && at[HUES - 1] < 0.73);
    }
}
