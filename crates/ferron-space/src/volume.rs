//! The solar system in 3D at its true scale: where everything is on a date, how it is turned, the
//! shadows it throws, and a picture of it from anywhere.
//!
//! Lengths are in km and times in seconds. Places are seen from the middle of all masses, with the
//! plane of the Earth's orbit in 2000 as xy and the spring equinox along x, as in JPL Horizons.

pub mod air;
pub mod almanac;
pub mod bodies;
pub mod camera;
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
