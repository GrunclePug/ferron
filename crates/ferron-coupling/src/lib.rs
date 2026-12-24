//! Joins kinds of physics that affect each other, in 2D and 3D.
//!
//! A simulation in ferron doesn't know about the others. This crate carries what one does to
//! another back and forth: [`dim2`] and [`dim3`] have the same things, once for each.

#[cfg(all(
    feature = "dim2",
    any(feature = "air", feature = "liquids", feature = "materials")
))]
pub mod dim2;
#[cfg(all(
    feature = "dim3",
    any(feature = "air", feature = "liquids", feature = "materials")
))]
pub mod dim3;

#[cfg(feature = "cloth")]
mod sails;
#[cfg(feature = "light")]
mod soot;
#[cfg(any(
    all(
        any(feature = "dim2", feature = "dim3"),
        any(feature = "air", feature = "liquids", feature = "materials")
    ),
    feature = "cloth"
))]
mod steps;

#[cfg(feature = "cloth")]
pub use sails::{SailError, Sails, sail_limits};
#[cfg(feature = "light")]
pub use soot::Soot;
