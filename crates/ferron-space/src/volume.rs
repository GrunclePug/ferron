//! The solar system in 3D at its true scale: where everything is on a date, how it is turned, the
//! shadows it throws, and a picture of it from anywhere.
//!
//! Lengths are in km and times in seconds. Places are seen from the middle of all masses, with the
//! plane of the Earth's orbit in 2000 as xy and the spring equinox along x, as in JPL Horizons.
//!
//! Dates, places and eclipses need no graphics card. [`Picture`] draws on one.
//!
//! ```
//! use ferron_space::volume::eclipses::{Kind, Of, next_eclipse, sight};
//! use ferron_space::volume::{Almanac, Date, Moment};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut almanac = Almanac::new();
//! let start: Date = "2026-08-01".parse()?;
//! let eclipse = next_eclipse(&mut almanac, Of::Sun, Moment::from(start), false)?;
//! println!("{} at {}, for {:.0} s", eclipse.kind.label(), eclipse.greatest.date(), eclipse.lasts);
//! # assert_eq!(eclipse.kind, Kind::Total);
//!
//! // How much of the Sun is covered in Palma that evening?
//! let evening: Date = "2026-08-12T18:31".parse()?;
//! almanac.go_to(Moment::from(evening))?;
//! let sun = sight(&almanac.places(), almanac.moment(), [39.57, 2.65], 0.0);
//! println!("{:.1} %, {:.1}° above the horizon", 100.0 * sun.covered(), sun.altitude);
//! # assert!(sun.covered() > 0.99 && (1.0..5.0).contains(&sun.altitude));
//! # Ok(())
//! # }
//! ```

pub mod air;
pub mod almanac;
pub mod bodies;
pub mod camera;
pub mod catalogue;
pub mod dates;
pub mod eclipses;
mod moons;
pub mod orbits;
pub mod picture;
pub mod presets;
pub mod view;

pub use almanac::Almanac;
pub use camera::Camera;
pub use dates::{Date, Moment};
pub use picture::Picture;
pub use view::View;
