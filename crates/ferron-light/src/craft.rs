//! Things to build worlds from, made in code: surfaces, shapes, and whole places. Behind the feature
//! `craft`.
//!
//! * **Surfaces**, such as [`planks`], [`marble`] or [`asphalt`], are pictures of colour, roughness and
//!   bumps that belong together. They are made from a seed, go on without a seam, know their real size,
//!   and reflect as much light as the real thing.
//! * **Shapes**, such as [`rounded`] boxes, [`lathe`], [`sweep`] and [`pierced`] walls, are closed and
//!   have places in metres, so that any surface fits.

mod car;
#[cfg(test)]
mod check;
mod figures;
mod fittings;
mod furniture;
mod gothic;
mod kit;
mod lamps;
mod letters;
mod noise;
mod paint;
pub mod places;
mod plants;
mod samples;
mod sculpt;
mod shapes;
mod surfaces;

pub use car::{Car, CarSkins, car};
pub use figures::*;
pub use fittings::*;
pub use furniture::*;
pub use gothic::*;
pub use kit::{Assembly, Kit, Model, at, turned};
pub use lamps::*;
pub use paint::{Skin, Surface};
pub use plants::*;
pub use samples::{Sample, one_of_each};
pub use sculpt::*;
pub use shapes::*;
pub use surfaces::*;
