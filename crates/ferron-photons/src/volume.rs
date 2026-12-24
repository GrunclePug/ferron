//! Light in 3D: lamps, glass, mirrors, rough and matte surfaces, haze, and curved space, seen by
//! a camera.
//!
//! A [`Tracer`] gathers light on a film, pass by pass. A [`Pacer`] cuts the passes into pieces that
//! don't keep the graphics card busy for long.

pub mod drops;
mod pacer;
pub mod presets;
pub mod ray;
mod rough;
pub mod scene;
pub mod shape;
pub mod spectrum;
pub mod tracer;

pub use pacer::Pacer;
pub use tracer::Tracer;
