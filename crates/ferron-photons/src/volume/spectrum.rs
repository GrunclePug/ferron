//! How glass, water and metal treat each wavelength, and spectra for colours.

use std::sync::LazyLock;

use ferron_view::spectrum::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, cie_1931_xyz, planck_lambda};

use glam::{DMat3, DVec3};

/// Number of samples in a [`Spectrum`], evenly spaced over the visible wavelengths.
pub const SAMPLES: usize = 32;

/// A value for each visible wavelength, from 380 to 780 nm. The shader blends between the
/// samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spectrum(pub [f32; SAMPLES]);

/// Planck's law at a wavelength as `light / (exp(kelvin / temperature) - 1)`, for a black body with
/// a brightness (`Y`) of one at 1800 K. Returns `light` and `kelvin`.
pub(super) fn planck_parts(nanometres: f64) -> [f64; 2] {
    /// `h c / k` in nanometres and kelvin.
    const KELVIN: f64 = 1.438_776_877_503_933e7;
    /// Of a black body at 1800 K, from `planck_lambda`.
    static BRIGHTNESS: std::sync::LazyLock<f64> =
        std::sync::LazyLock::new(|| xyz(|nanometres| planck_lambda(nanometres * 1e-9, 1800.0)).y);
    let kelvin = KELVIN / nanometres;
    let light = planck_lambda(nanometres * 1e-9, 1800.0) * libm::expm1(kelvin / 1800.0);
    [light / *BRIGHTNESS, kelvin]
}

impl Spectrum {
    /// Sample a function of the wavelength in nanometres.
    pub fn new(value: impl Fn(f64) -> f64) -> Self {
        Self(std::array::from_fn(|index| {
            value(Self::wavelength(index)) as f32
        }))
    }

    /// The wavelength of a sample in nanometres.
    pub fn wavelength(index: usize) -> f64 {
        LAMBDA_MIN_NM + (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * index as f64 / (SAMPLES - 1) as f64
    }

    /// The value at a wavelength in nanometres.
    pub fn at(&self, nanometres: f64) -> f64 {
        let place =
            (nanometres - LAMBDA_MIN_NM) / (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * (SAMPLES - 1) as f64;
        let place = place.clamp(0.0, (SAMPLES - 1) as f64);
        let index = (place as usize).min(SAMPLES - 2);
        let part = place - index as f64;
        f64::from(self.0[index]) * (1.0 - part) + f64::from(self.0[index + 1]) * part
    }

    /// CIE XYZ of light with this spectrum. Light that is equally strong everywhere gives
    /// about `(1, 1, 1)`.
    pub fn xyz(&self) -> DVec3 {
        xyz(|nanometres| self.at(nanometres))
    }

    /// The same for any function of the wavelength in nanometres.
    pub(super) fn seen(light: impl Fn(f64) -> f64) -> DVec3 {
        xyz(light)
    }

    /// Light of a glowing body at a temperature in kelvin, with a brightness (`Y`) of one.
    pub fn glow(kelvin: f64) -> Self {
        let brightness = xyz(|nanometres| planck_lambda(nanometres * 1e-9, kelvin)).y;
        Self::new(|nanometres| planck_lambda(nanometres * 1e-9, kelvin) / brightness)
    }

    /// Light around one wavelength, `width` nanometres wide at half its height, with a
    /// brightness (`Y`) of one.
    pub fn line(centre: f64, width: f64) -> Self {
        let shape = |nanometres: f64| {
            let off = (nanometres - centre) / width;
            libm::exp(-4.0 * std::f64::consts::LN_2 * off * off)
        };
        let brightness = Self::new(shape).xyz().y;
        Self::new(|nanometres| shape(nanometres) / brightness)
    }

    /// A smooth reflectance between 0 and 1 that looks like a linear Rec. 709 colour under white
    /// light: the method of Jakob and Hanika (2019), solved here for each colour with Newton's
    /// method instead of a table.
    pub fn colour(rgb: [f32; 3]) -> Self {
        let wanted = DVec3::from_array(rgb.map(|part| f64::from(part.clamp(0.0, 1.0))));
        if wanted.max_element() - wanted.min_element() < 1e-4 {
            return Self([wanted.x as f32; SAMPLES]);
        }
        // The curve can only come close to 0 and 1.
        let wanted = wanted.clamp(DVec3::splat(0.004), DVec3::splat(0.985));
        let value = |c: DVec3, nanometres: f64| {
            let t = (nanometres - LAMBDA_MIN_NM) / (LAMBDA_MAX_NM - LAMBDA_MIN_NM);
            let x = c.x * t * t + c.y * t + c.z;
            0.5 + 0.5 * x / (1.0 + x * x).sqrt()
        };
        let to_rgb = *WHITE_TO_RGB;
        let miss = |c: DVec3| to_rgb * xyz(|nanometres| value(c, nanometres)) - wanted;
        let mut c = DVec3::ZERO;
        let mut error = miss(c);
        // Damped Newton steps (Levenberg and Marquardt), because strong colours are steep.
        let mut damping = 1e-3;
        for _ in 0..200 {
            if error.length() < 1e-6 {
                break;
            }
            let step = 1e-4;
            let slopes = DMat3::from_cols(
                (miss(c + DVec3::X * step) - error) / step,
                (miss(c + DVec3::Y * step) - error) / step,
                (miss(c + DVec3::Z * step) - error) / step,
            );
            let normal = slopes.transpose() * slopes + DMat3::from_diagonal(DVec3::splat(damping));
            let next = c - normal.inverse() * (slopes.transpose() * error);
            let next_error = miss(next);
            if next_error.length() < error.length() {
                (c, error) = (next, next_error);
                damping *= 0.3;
            } else {
                damping *= 4.0;
            }
        }
        Self::new(|nanometres| value(c, nanometres))
    }
}

/// CIE XYZ of a spectrum, scaled so that light equally strong everywhere has a `Y` of one.
fn xyz(value: impl Fn(f64) -> f64) -> DVec3 {
    let mut sum = DVec3::ZERO;
    let mut brightness = 0.0;
    let mut nanometres = LAMBDA_MIN_NM + 1.0;
    while nanometres < LAMBDA_MAX_NM {
        let matching = DVec3::from_array(cie_1931_xyz(nanometres));
        sum += matching * value(nanometres);
        brightness += matching.y;
        nanometres += 2.0;
    }
    sum / brightness
}

/// XYZ to linear Rec. 709, whose white is D65.
const RGB: DMat3 = DMat3::from_cols(
    DVec3::new(3.2404542, -0.9692660, 0.0556434),
    DVec3::new(-1.5371385, 1.8760108, -0.2040259),
    DVec3::new(-0.4985314, 0.0415560, 1.0572252),
);

/// From the XYZ of a surface under light that is equally strong everywhere to its colour.
static WHITE_TO_RGB: LazyLock<DMat3> = LazyLock::new(|| develop(xyz(|_| 1.0)));

/// Matrix from XYZ to linear Rec. 709 that turns light with the colour `white` into a neutral
/// grey, like the white balance of a camera (the Bradford method).
pub fn develop(white: DVec3) -> DMat3 {
    let cones = DMat3::from_cols(
        DVec3::new(0.8951, -0.7502, 0.0389),
        DVec3::new(0.2664, 1.7135, -0.0685),
        DVec3::new(-0.1614, 0.0367, 1.0296),
    );
    let daylight = cones * (RGB.inverse() * DVec3::ONE);
    let here = cones * (white / white.y);
    RGB * cones.inverse() * DMat3::from_diagonal(daylight / here) * cones
}

/// Something clear, with its index of refraction for each wavelength.
///
/// The index follows Sellmeier's formula `n² = 1 + Σ B λ² / (λ² - C)`, with coefficients from
/// measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Glass {
    /// Pure water at 20 °C (Daimon and Masumura 2007), seen from air like the glasses.
    Water,
    /// Fused silica (Malitson 1965).
    Silica,
    /// Schott N-BK7, the common crown glass.
    #[default]
    Crown,
    /// Schott SF11, a dense flint glass that spreads colours widely.
    Flint,
    /// Sapphire, without its double refraction (Malitson and Dodge 1972).
    Sapphire,
    /// Diamond (Peter 1923).
    Diamond,
    /// Bends all colours alike, as no real glass does. Its index is 1.5.
    Ideal,
}

impl Glass {
    /// Every kind.
    pub const ALL: [Self; 7] = [
        Self::Water,
        Self::Silica,
        Self::Crown,
        Self::Flint,
        Self::Sapphire,
        Self::Diamond,
        Self::Ideal,
    ];

    /// Name to show.
    pub fn label(self) -> &'static str {
        match self {
            Self::Water => "Water",
            Self::Silica => "Fused silica",
            Self::Crown => "Crown glass (BK7)",
            Self::Flint => "Flint glass (SF11)",
            Self::Sapphire => "Sapphire",
            Self::Diamond => "Diamond",
            Self::Ideal => "No dispersion (1.5)",
        }
    }

    /// `B` and `C` of each term, with `C` in µm².
    pub fn terms(self) -> [[f64; 2]; 4] {
        let none = [0.0; 2];
        // Some sources give the square root of C.
        let root = |b: f64, c: f64| [b, c * c];
        match self {
            Self::Water => [
                [0.568_402_756_5, 0.005_101_829_712],
                [0.172_617_739_1, 0.018_211_539_36],
                [0.020_861_895_78, 0.026_207_222_93],
                [0.113_074_868_8, 10.697_927_21],
            ],
            Self::Silica => [
                root(0.696_166_3, 0.068_404_3),
                root(0.407_942_6, 0.116_241_4),
                root(0.897_479_4, 9.896_161),
                none,
            ],
            Self::Crown => [
                [1.039_612_12, 0.006_000_698_67],
                [0.231_792_344, 0.020_017_914_4],
                [1.010_469_45, 103.560_653],
                none,
            ],
            Self::Flint => [
                [1.738_484_03, 0.013_606_860_4],
                [0.311_168_974, 0.061_596_046_3],
                [1.174_908_71, 121.922_711],
                none,
            ],
            Self::Sapphire => [
                root(1.431_349_3, 0.072_663_1),
                root(0.650_547_13, 0.119_324_2),
                root(5.341_402_1, 18.028_251),
                none,
            ],
            Self::Diamond => [root(0.330_6, 0.175_0), root(4.335_6, 0.106_0), none, none],
            Self::Ideal => [[1.25, 0.0], none, none, none],
        }
    }

    /// What to multiply the squared index with, so that it is relative to air. The glass
    /// catalogues give that already. Water was measured against a vacuum.
    pub fn scale(self) -> f64 {
        const AIR: f64 = 1.000_277;
        match self {
            Self::Water => 1.0 / (AIR * AIR),
            _ => 1.0,
        }
    }

    /// Index of refraction at a wavelength in nanometres.
    pub fn index(self, nanometres: f64) -> f64 {
        let square = nanometres * nanometres * 1e-6;
        let sum: f64 = self
            .terms()
            .iter()
            .map(|[b, c]| b * square / (square - c))
            .sum();
        (self.scale() * (1.0 + sum)).sqrt()
    }

    /// How much longer a short pulse takes than in a vacuum, `n - λ dn/dλ`. It is larger than the
    /// index, and more so for blue light.
    pub fn group_index(self, nanometres: f64) -> f64 {
        let square = nanometres * nanometres * 1e-6;
        // Half the slope of n² over the logarithm of the wavelength.
        let slope: f64 = self
            .terms()
            .iter()
            .map(|[b, c]| -b * c * square / ((square - c) * (square - c)))
            .sum();
        let index = self.index(nanometres);
        index - self.scale() * slope / index
    }
}

/// A metal, with its measured complex index of refraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Metal {
    /// Silver (Johnson and Christy 1972).
    #[default]
    Silver,
    /// Aluminium (Rakić 1995).
    Aluminium,
    /// Gold (Johnson and Christy 1972).
    Gold,
    /// Copper (Johnson and Christy 1972).
    Copper,
}

/// Wavelength in micrometres, and the real and imaginary parts of the index.
type Row = (f64, f64, f64);

impl Metal {
    /// Every kind.
    pub const ALL: [Self; 4] = [Self::Silver, Self::Aluminium, Self::Gold, Self::Copper];

    /// Name to show.
    pub fn label(self) -> &'static str {
        match self {
            Self::Silver => "Silver",
            Self::Aluminium => "Aluminium",
            Self::Gold => "Gold",
            Self::Copper => "Copper",
        }
    }

    /// The real and imaginary parts of the index.
    pub fn index(self) -> [Spectrum; 2] {
        let rows: &[Row] = match self {
            Self::Silver => &[
                (0.3679, 0.07, 1.657),
                (0.3815, 0.05, 1.864),
                (0.3974, 0.05, 2.070),
                (0.4133, 0.05, 2.275),
                (0.4305, 0.04, 2.462),
                (0.4509, 0.04, 2.657),
                (0.4714, 0.05, 2.869),
                (0.4959, 0.05, 3.093),
                (0.5209, 0.05, 3.324),
                (0.5486, 0.06, 3.586),
                (0.5821, 0.05, 3.858),
                (0.6168, 0.06, 4.152),
                (0.6595, 0.05, 4.483),
                (0.7045, 0.04, 4.838),
                (0.7560, 0.03, 5.242),
                (0.8211, 0.04, 5.727),
            ],
            Self::Aluminium => &[
                (0.36466, 0.39877, 4.3957),
                (0.41328, 0.52135, 5.0008),
                (0.44280, 0.60790, 5.3676),
                (0.47687, 0.72780, 5.7781),
                (0.51660, 0.87340, 6.2418),
                (0.56357, 1.0728, 6.7839),
                (0.61993, 1.3660, 7.4052),
                (0.65225, 1.5724, 7.7354),
                (0.68881, 1.8301, 8.0601),
                (0.72932, 2.1606, 8.3565),
                (0.77491, 2.6154, 8.4914),
                (0.79478, 2.7675, 8.3866),
            ],
            Self::Gold => &[
                (0.3679, 1.48, 1.895),
                (0.3815, 1.46, 1.933),
                (0.3974, 1.47, 1.952),
                (0.4133, 1.46, 1.958),
                (0.4305, 1.45, 1.948),
                (0.4509, 1.38, 1.914),
                (0.4714, 1.31, 1.849),
                (0.4959, 1.04, 1.833),
                (0.5209, 0.62, 2.081),
                (0.5486, 0.43, 2.455),
                (0.5821, 0.29, 2.863),
                (0.6168, 0.21, 3.272),
                (0.6595, 0.14, 3.697),
                (0.7045, 0.13, 4.103),
                (0.7560, 0.14, 4.542),
                (0.8211, 0.16, 5.083),
            ],
            Self::Copper => &[
                (0.3679, 1.36, 1.975),
                (0.3815, 1.33, 2.045),
                (0.3974, 1.32, 2.116),
                (0.4133, 1.28, 2.207),
                (0.4305, 1.25, 2.305),
                (0.4509, 1.24, 2.397),
                (0.4714, 1.25, 2.483),
                (0.4959, 1.22, 2.564),
                (0.5209, 1.18, 2.608),
                (0.5486, 1.02, 2.577),
                (0.5821, 0.70, 2.704),
                (0.6168, 0.30, 3.205),
                (0.6595, 0.22, 3.747),
                (0.7045, 0.21, 4.205),
                (0.7560, 0.24, 4.665),
                (0.8211, 0.26, 5.180),
            ],
        };
        let blend = |nanometres: f64, part: fn(&Row) -> f64| {
            let place = nanometres * 1e-3;
            let next = rows
                .partition_point(|row| row.0 < place)
                .clamp(1, rows.len() - 1);
            let (a, b) = (&rows[next - 1], &rows[next]);
            part(a) + (part(b) - part(a)) * (place - a.0) / (b.0 - a.0)
        };
        [
            Spectrum::new(|nanometres| blend(nanometres, |row| row.1)),
            Spectrum::new(|nanometres| blend(nanometres, |row| row.2)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Published indices at the lines of hydrogen (F, C) and helium (d).
    #[test]
    fn glass_has_the_index_of_the_catalogue() {
        // F 486.13 nm, d 587.56 nm, C 656.27 nm.
        let cases = [
            (Glass::Crown, [1.52238, 1.51680, 1.51432]),
            (Glass::Flint, [1.80645, 1.78472, 1.77599]),
            (Glass::Silica, [1.46313, 1.45846, 1.45637]),
            (Glass::Water, [1.33712, 1.33300, 1.33115]),
        ];
        for (glass, wanted) in cases {
            for (line, wanted) in [486.13, 587.56, 656.27].into_iter().zip(wanted) {
                let index = glass.index(line);
                assert!(
                    (index - wanted).abs() < 1.2e-4,
                    "{glass:?} at {line} nm: {index:.5}, not {wanted}"
                );
            }
        }
        assert!((Glass::Diamond.index(589.3) - 2.4173).abs() < 5e-4);
    }

    #[test]
    fn colours_come_back() {
        let mut worst: f64 = 0.0;
        for rgb in [
            [0.8, 0.8, 0.8],
            [0.7, 0.1, 0.08],
            [0.1, 0.5, 0.15],
            [0.05, 0.1, 0.6],
            [0.9, 0.7, 0.1],
            [0.02, 0.02, 0.03],
        ] {
            let spectrum = Spectrum::colour(rgb);
            assert!(spectrum.0.iter().all(|value| (0.0..=1.0).contains(value)));
            let back = *WHITE_TO_RGB * spectrum.xyz();
            for (part, wanted) in back.to_array().into_iter().zip(rgb) {
                worst = worst.max((part - f64::from(wanted)).abs());
            }
        }
        println!("largest error of a colour: {worst:.4}");
        assert!(worst < 0.004, "{worst}");
    }

    #[test]
    fn white_light_is_developed_white() {
        for kelvin in [2700.0, 5772.0, 9000.0] {
            let white = Spectrum::glow(kelvin).xyz();
            assert!((white.y - 1.0).abs() < 2e-3, "{white}");
            let rgb = develop(white) * white;
            assert!((rgb - DVec3::splat(white.y)).length() < 1e-3, "{rgb}");
        }
    }
}
