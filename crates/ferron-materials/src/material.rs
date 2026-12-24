//! What matter is made of.

use bytemuck::{Pod, Zeroable};
use thiserror::Error;

/// Most materials in one simulation.
pub const MAX_MATERIALS: usize = 16;

/// How matter answers to being deformed, in metres, kilograms and seconds.
///
/// In 2D everything is a slice of something that is just as deep everywhere and can't move in that
/// direction. So a material needs the same numbers in 2D and 3D, and masses are for one metre of
/// depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Mass of a cubic metre at rest.
    pub density: f32,
    /// What holds it together.
    pub law: Law,
}

/// The kinds of matter.
///
/// Stiffness is Young's modulus in pascals, and `squeeze` is Poisson's ratio: how much a pulled
/// bar gets thinner, from 0 up to but not including 0.5. Real sand or rubber is so stiff that it
/// would need very short time steps. What makes sand flow or jelly wobble is not how stiff it is,
/// though, so softer values look and measure the same as long as it isn't squashed by its own
/// weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Law {
    /// Rubber or jelly: always goes back to its shape. A neo-Hookean solid.
    Elastic {
        /// Young's modulus, in pascals.
        stiffness: f32,
        /// Poisson's ratio.
        squeeze: f32,
        /// How far it can be stretched before it breaks, such as 1.5 for half more than its
        /// length, or infinity. Broken matter is like dry crumbs: it pushes and rubs, but no
        /// longer pulls.
        breaks_at: f32,
    },
    /// Dry or damp grains that slide on each other: Mohr and Coulomb's law of friction.
    Sand {
        /// Young's modulus, in pascals.
        stiffness: f32,
        /// Poisson's ratio.
        squeeze: f32,
        /// The angle of internal friction in radians, below a quarter turn. A heap that is
        /// steeper slides.
        friction: f32,
        /// How much shear stress it takes to part grains that nothing presses together, in
        /// pascals. 0 for dry sand.
        cohesion: f32,
    },
    /// Packs together when it is pressed, and crumbles when it is pulled.
    Snow {
        /// Young's modulus of fresh snow, in pascals.
        stiffness: f32,
        /// Poisson's ratio.
        squeeze: f32,
        /// How far it can be pressed before it packs, as a part of its length.
        packs_at: f32,
        /// How far it can be stretched before it crumbles, as a part of its length.
        crumbles_at: f32,
        /// How quickly it gets harder as it packs.
        hardening: f32,
        /// At most this many times as stiff as fresh snow.
        hardest: f32,
    },
    /// Clay, mud or soft metal: elastic up to some stress, and flows above it. Herschel and
    /// Bulkley's law.
    Mud {
        /// Young's modulus, in pascals.
        stiffness: f32,
        /// Poisson's ratio.
        squeeze: f32,
        /// The shear stress at which it starts to flow, in pascals.
        yields_at: f32,
        /// The stress above that at one unit of shear per second, in pascals. 0 for matter that
        /// flows as fast as it is pushed, like metal.
        thickness: f32,
        /// How that stress grows with the speed: 1 in proportion, below 1 for mud that gets
        /// thinner when it is stirred.
        exponent: f32,
    },
    /// Water or honey, and easier to compress than the real ones.
    Liquid {
        /// The bulk modulus, in pascals: the pressure by the change of volume, as a logarithm.
        stiffness: f32,
        /// The viscosity, in pascal seconds.
        viscosity: f32,
    },
}

/// How much of its speed the sound in a liquid loses while it crosses a cell. Without it, the
/// pressure waves that the grid itself makes go on for ever and stir a pool that should rest.
const SOUND_LOSS: f32 = 0.2;

/// How much of what a grain of a liquid claims too much it gives back while sound crosses a cell.
/// `laws::crowded` says what that is about.
const CROWD_SHARE: f32 = 0.15;

/// Why a material makes no sense.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
#[error("{name} is {value}, but has to be {range}")]
pub struct MaterialError {
    /// Which number.
    pub name: &'static str,
    /// What it is.
    pub value: f32,
    /// What it can be.
    pub range: &'static str,
}

/// `Material` in `matter.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Record {
    pub kind: u32,
    pub density: f32,
    /// Lamé's constants. For a liquid `lambda` is the bulk modulus.
    pub mu: f32,
    pub lambda: f32,
    pub extra: [f32; 4],
}

const _: () = assert!(size_of::<Record>() == 32);

impl Record {
    pub const ELASTIC: u32 = 0;
    pub const SAND: u32 = 1;
    pub const SNOW: u32 = 2;
    pub const MUD: u32 = 3;
    pub const LIQUID: u32 = 4;
}

impl Material {
    /// Jelly that wobbles and doesn't break.
    pub const JELLY: Self = Self {
        density: 1000.0,
        law: Law::Elastic {
            stiffness: 5.0e4,
            squeeze: 0.3,
            breaks_at: f32::INFINITY,
        },
    };

    /// Dry sand with an angle of friction of 33 degrees.
    pub const SAND: Self = Self {
        density: 1600.0,
        law: Law::Sand {
            stiffness: 4.0e5,
            squeeze: 0.3,
            friction: 0.576,
            cohesion: 0.0,
        },
    };

    /// Snow as Stomakhin and others describe it (2013), but limited in how hard it gets.
    pub const SNOW: Self = Self {
        density: 400.0,
        law: Law::Snow {
            stiffness: 1.4e5,
            squeeze: 0.2,
            packs_at: 0.025,
            crumbles_at: 0.0075,
            hardening: 10.0,
            hardest: 8.0,
        },
    };

    /// Thick mud that keeps some of its shape.
    pub const MUD: Self = Self {
        density: 1500.0,
        law: Law::Mud {
            stiffness: 2.0e5,
            squeeze: 0.4,
            yields_at: 80.0,
            thickness: 15.0,
            exponent: 0.6,
        },
    };

    /// Water, as stiff as it needs to be for waves about as high as a hand.
    pub const WATER: Self = Self {
        density: 1000.0,
        law: Law::Liquid {
            stiffness: 1.0e5,
            viscosity: 0.001,
        },
    };

    /// The speed of a pressure wave, at its fastest.
    pub fn wave_speed(&self) -> f32 {
        self.speed(1.0)
    }

    /// The speed that goes with a stiffness of `2 mu + axes * lambda`: that of matter which is
    /// pressed along so many axes at once.
    pub(crate) fn speed(&self, axes: f32) -> f32 {
        // Neither constant depends on the cell.
        let record = self.record(1.0);
        let hardest = match self.law {
            Law::Snow { hardest, .. } => hardest,
            _ => 1.0,
        };
        libm::sqrtf((axes * record.lambda + 2.0 * record.mu) * hardest / self.density)
    }

    /// Whether the numbers make sense.
    pub fn check(&self) -> Result<(), MaterialError> {
        let positive = |name, value: f32| {
            let ok = value.is_finite() && value > 0.0;
            error_unless(ok, name, value, "a number above 0")
        };
        let not_negative = |name, value: f32| {
            let ok = value.is_finite() && value >= 0.0;
            error_unless(ok, name, value, "a number, and not below 0")
        };
        let ratio = |value: f32| {
            let ok = (0.0..=0.49).contains(&value);
            error_unless(ok, "Poisson's ratio", value, "between 0 and 0.49")
        };
        positive("the density", self.density)?;
        match self.law {
            Law::Elastic {
                stiffness,
                squeeze,
                breaks_at,
            } => {
                positive("the stiffness", stiffness)?;
                ratio(squeeze)?;
                let ok = breaks_at > 1.0;
                error_unless(ok, "the longest stretch", breaks_at, "above 1")
            }
            Law::Sand {
                stiffness,
                squeeze,
                friction,
                cohesion,
            } => {
                positive("the stiffness", stiffness)?;
                ratio(squeeze)?;
                let ok = (0.01..=1.5).contains(&friction);
                error_unless(
                    ok,
                    "the angle of friction",
                    friction,
                    "between 0.01 and 1.5",
                )?;
                not_negative("the cohesion", cohesion)
            }
            Law::Snow {
                stiffness,
                squeeze,
                packs_at,
                crumbles_at,
                hardening,
                hardest,
            } => {
                positive("the stiffness", stiffness)?;
                ratio(squeeze)?;
                for (name, value) in [
                    ("the strain that packs snow", packs_at),
                    ("the strain that breaks snow", crumbles_at),
                ] {
                    let ok = value > 0.0 && value <= 0.5;
                    error_unless(ok, name, value, "above 0 and at most 0.5")?;
                }
                not_negative("the hardening", hardening)?;
                let ok = (1.0..=1000.0).contains(&hardest);
                error_unless(ok, "the hardest snow", hardest, "between 1 and 1000")
            }
            Law::Mud {
                stiffness,
                squeeze,
                yields_at,
                thickness,
                exponent,
            } => {
                positive("the stiffness", stiffness)?;
                ratio(squeeze)?;
                not_negative("the yield stress", yields_at)?;
                not_negative("the thickness", thickness)?;
                let ok = (0.2..=2.0).contains(&exponent);
                error_unless(ok, "the exponent", exponent, "between 0.2 and 2")
            }
            Law::Liquid {
                stiffness,
                viscosity,
            } => {
                positive("the stiffness", stiffness)?;
                not_negative("the viscosity", viscosity)
            }
        }
    }

    /// `cell` is the width of a cell of the grid, which the corrections of liquids depend on.
    pub(crate) fn record(&self, cell: f32) -> Record {
        let lame = |young: f32, ratio: f32| {
            (
                young / (2.0 * (1.0 + ratio)),
                young * ratio / ((1.0 + ratio) * (1.0 - 2.0 * ratio)),
            )
        };
        let ((mu, lambda), kind, extra) = match self.law {
            Law::Elastic {
                stiffness,
                squeeze,
                breaks_at,
            } => {
                // As the change of the squared length, like the strain in the shader.
                let most = (breaks_at * breaks_at - 1.0).min(1.0e30);
                (
                    lame(stiffness, squeeze),
                    Record::ELASTIC,
                    [most, 0.0, 0.0, 0.0],
                )
            }
            Law::Sand {
                stiffness,
                squeeze,
                friction,
                cohesion,
            } => {
                let sine = libm::sinf(friction);
                let cosine = libm::cosf(friction);
                (
                    lame(stiffness, squeeze),
                    Record::SAND,
                    [sine, cohesion * cosine, 0.0, 0.0],
                )
            }
            Law::Snow {
                stiffness,
                squeeze,
                packs_at,
                crumbles_at,
                hardening,
                hardest,
            } => (
                lame(stiffness, squeeze),
                Record::SNOW,
                [packs_at, crumbles_at, hardening, hardest],
            ),
            Law::Mud {
                stiffness,
                squeeze,
                yields_at,
                thickness,
                exponent,
            } => (
                lame(stiffness, squeeze),
                Record::MUD,
                [yields_at, thickness, exponent, 0.0],
            ),
            Law::Liquid {
                stiffness,
                viscosity,
            } => {
                let sound = libm::sqrtf(stiffness / self.density);
                (
                    (0.0, stiffness),
                    Record::LIQUID,
                    [
                        viscosity,
                        SOUND_LOSS * self.density * sound * cell,
                        CROWD_SHARE * sound / cell,
                        0.0,
                    ],
                )
            }
        };
        Record {
            kind,
            density: self.density,
            mu,
            lambda,
            extra,
        }
    }
}

fn error_unless(
    ok: bool,
    name: &'static str,
    value: f32,
    range: &'static str,
) -> Result<(), MaterialError> {
    if ok {
        Ok(())
    } else {
        Err(MaterialError { name, value, range })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_made_materials_make_sense() {
        for material in [
            Material::JELLY,
            Material::SAND,
            Material::SNOW,
            Material::MUD,
            Material::WATER,
        ] {
            assert_eq!(material.check(), Ok(()));
            assert!((5.0..60.0).contains(&material.wave_speed()));
        }
    }

    #[test]
    fn bad_numbers_are_named() {
        let mut jelly = Material::JELLY;
        jelly.density = 0.0;
        assert_eq!(jelly.check().unwrap_err().name, "the density");
        let law = Law::Elastic {
            stiffness: 1.0,
            squeeze: 0.5,
            breaks_at: 2.0,
        };
        let error = Material { density: 1.0, law }.check().unwrap_err();
        assert_eq!(
            error.to_string(),
            "Poisson's ratio is 0.5, but has to be between 0 and 0.49"
        );
        let law = Law::Liquid {
            stiffness: f32::NAN,
            viscosity: 0.0,
        };
        assert!(Material { density: 1.0, law }.check().is_err());
    }
}
