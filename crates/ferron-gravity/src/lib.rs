//! Orbits and gravity between many bodies, in 2D and 3D.
//!
//! [`Orbits`] follows a few bodies as exactly as `f64` allows, in any units:
//!
//! ```
//! use ferron_gravity::{Body, D2, Elements, Orbits};
//!
//! // Distances in astronomical units, masses in suns, and times in years.
//! let gravity = 4.0 * std::f64::consts::PI * std::f64::consts::PI;
//! let sun = Body::<D2> { mass: 1.0, ..Default::default() };
//! let comet = Elements { semi_major: 17.8, eccentricity: 0.967, ..Default::default() };
//! let comet = Body { mass: 0.0, ..comet.body(gravity * sun.mass) };
//!
//! let mut orbits = Orbits::new(gravity, &[sun, comet]);
//! orbits.advance_to(75.0)?;
//! println!("{:?}", orbits.bodies()[1].place);
//! # Ok::<(), ferron_gravity::OrbitsError>(())
//! ```
//!
//! With the feature `gpu`, `ManyBodies` moves up to millions of them on a `wgpu` device, fast
//! rather than to the last digit. [`starts`] has star clusters, galaxies and a universe for it.
//!
//! In 2D bodies attract each other as they do in space, with the square of the distance. They just
//! stay in one plane.

mod elements;
mod forces;
mod known;
#[cfg(feature = "gpu")]
mod many;
mod orbits;
mod radau;
pub mod starts;

pub use ferron_core::{D2, D3, Dim};

pub use elements::{Elements, solve_kepler};
pub use known::{THREE_BODIES, ThreeBodies, solar_system};
#[cfg(feature = "gpu")]
pub use many::{MAX_BODIES, ManyBodies, ManyError, ManySettings, Method, Totals, required_limits};
pub use orbits::{Body, Orbits, OrbitsError};
