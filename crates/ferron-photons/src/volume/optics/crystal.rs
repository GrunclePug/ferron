//! Crystals with one axis, which split light in two.

/// A crystal with one axis, with its two measured indices of refraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Crystal {
    /// Calcite, the clear kind of which is Iceland spar (Ghosh 1999).
    #[default]
    Calcite,
    /// Quartz (Ghosh 1999). It also turns polarised light a little along its axis, which is left out
    /// here.
    Quartz,
    /// Magnesium fluoride (Dodge 1984).
    MagnesiumFluoride,
    /// Sapphire and ruby (Malitson and Dodge 1972).
    Sapphire,
}

impl Crystal {
    /// Every kind.
    pub const ALL: [Self; 4] = [
        Self::Calcite,
        Self::Quartz,
        Self::MagnesiumFluoride,
        Self::Sapphire,
    ];

    /// Name to show.
    pub fn label(self) -> &'static str {
        match self {
            Self::Calcite => "Calcite",
            Self::Quartz => "Quartz",
            Self::MagnesiumFluoride => "Magnesium fluoride",
            Self::Sapphire => "Sapphire",
        }
    }

    /// Index of refraction at a wavelength in nanometres: for the ordinary wave, whose field is at
    /// right angles to the axis, and for a field along the axis.
    pub fn index(self, nanometres: f64) -> [f64; 2] {
        let square = nanometres * nanometres * 1e-6;
        // n² = a + sum of b λ² / (λ² - c), with λ in micrometres.
        let sum = |first: f64, terms: &[[f64; 2]]| {
            let terms = terms.iter().map(|[b, c]| b * square / (square - c));
            libm::sqrt(first + terms.sum::<f64>())
        };
        let squared = |[b, c]: [f64; 2]| [b, c * c];
        match self {
            Self::Calcite => [
                sum(
                    1.733_587_49,
                    &[[0.964_643_45, 1.943_252_03e-2], [1.828_314_54, 120.0]],
                ),
                sum(
                    1.358_596_95,
                    &[[0.824_278_30, 1.066_895_43e-2], [0.144_291_28, 120.0]],
                ),
            ],
            Self::Quartz => [
                sum(
                    1.286_041_41,
                    &[[1.070_440_83, 1.005_859_97e-2], [1.102_022_42, 100.0]],
                ),
                sum(
                    1.288_518_04,
                    &[[1.095_099_24, 1.021_018_64e-2], [1.156_624_75, 100.0]],
                ),
            ],
            Self::MagnesiumFluoride => [
                sum(
                    1.0,
                    &[
                        [0.487_551_08, 0.043_384_08],
                        [0.398_750_31, 0.094_614_42],
                        [2.312_035_3, 23.793_604],
                    ]
                    .map(squared),
                ),
                sum(
                    1.0,
                    &[
                        [0.413_440_23, 0.036_842_62],
                        [0.504_974_99, 0.090_761_62],
                        [2.490_486_2, 23.771_995],
                    ]
                    .map(squared),
                ),
            ],
            Self::Sapphire => [
                sum(
                    1.0,
                    &[
                        [1.431_349_3, 0.072_663_1],
                        [0.650_547_13, 0.119_324_2],
                        [5.341_402_1, 18.028_251],
                    ]
                    .map(squared),
                ),
                sum(
                    1.0,
                    &[
                        [1.503_975_9, 0.074_028_8],
                        [0.550_691_41, 0.121_652_9],
                        [6.592_737_9, 20.072_248],
                    ]
                    .map(squared),
                ),
            ],
        }
    }

    /// How much larger the second index is than the first.
    pub fn spread(self, nanometres: f64) -> f64 {
        let [ordinary, other] = self.index(nanometres);
        other - ordinary
    }
}

/// How far the extraordinary wave falls behind the ordinary one in a plate of a crystal, in radians,
/// for light from air.
///
/// `cosine` is that of the angle between the light and the normal of the plate. `down` is the part of
/// the axis of the crystal along the normal, into the plate, and `beside` the part along the light's
/// way across the plate.
pub fn delay(
    [ordinary, other]: [f64; 2],
    thickness: f64,
    metres: f64,
    cosine: f64,
    [down, beside]: [f64; 2],
) -> f64 {
    let square = 1.0 - cosine * cosine;
    let first = libm::sqrt(ordinary * ordinary - square);
    // The wave k = (flat, z) with (k c)² (1 / no² - 1 / ne²) + k² / ne² = 1.
    let more = other * other / (ordinary * ordinary) - 1.0;
    let across = beside * libm::sqrt(square);
    let a = 1.0 + more * down * down;
    let b = more * down * across;
    let c = square + more * across * across - other * other;
    let second = (libm::sqrt(b * b - a * c) - b) / a;
    std::f64::consts::TAU * thickness / metres * (second - first)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The usual numbers for the yellow light of sodium, to the digits on which tables agree.
    #[test]
    fn indices_match_the_tables() {
        for (crystal, ordinary, other) in [
            (Crystal::Calcite, 1.658, 1.486),
            (Crystal::Quartz, 1.544, 1.553),
            (Crystal::MagnesiumFluoride, 1.378, 1.390),
            (Crystal::Sapphire, 1.768, 1.760),
        ] {
            let found = crystal.index(589.3);
            println!("{}: {found:?}", crystal.label());
            assert!((found[0] - ordinary).abs() < 6e-4, "{crystal:?} {found:?}");
            assert!((found[1] - other).abs() < 6e-4, "{crystal:?} {found:?}");
        }
    }
}
