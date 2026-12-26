//! Things to build worlds from, made in code: surfaces, shapes, and whole places. Behind the feature
//! `craft`.
//!
//! * **Surfaces**, such as [`planks`], [`marble`] or [`asphalt`], are pictures of colour, roughness and
//!   bumps that belong together. They are made from a seed, go on without a seam, know their real size,
//!   and reflect as much light as the real thing.
//! * **Shapes**, such as [`rounded`] boxes, [`lathe`], [`sweep`] and [`pierced`] walls, are closed and
//!   have places in metres, so that any surface fits.

mod fittings;
mod kit;
mod letters;
mod noise;
mod paint;
mod shapes;
mod surfaces;

pub use fittings::*;
pub use kit::{Assembly, Kit, Model, at, turned};
pub use paint::{Skin, Surface};
pub use shapes::*;
pub use surfaces::*;
