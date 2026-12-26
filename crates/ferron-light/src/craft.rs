//! Things to build worlds from, made in code: surfaces, shapes, and whole places. Behind the feature
//! `craft`.
//!
//! * **Surfaces**, such as [`planks`], [`marble`] or [`asphalt`], are pictures of colour, roughness and
//!   bumps that belong together. They are made from a seed, go on without a seam, know their real size,
//!   and reflect as much light as the real thing.

mod letters;
mod noise;
mod paint;
mod surfaces;

pub use paint::{Skin, Surface};
pub use surfaces::*;
