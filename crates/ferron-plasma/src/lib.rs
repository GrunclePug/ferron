//! Magnetised gas in 2D and 3D: slow, as fast as light, and around a rotating black hole.

mod begin;
mod fan;
mod hole;
pub mod known;
mod physics;
mod plain;
mod plan;
mod real;
mod settings;

pub use physics::State;
pub use settings::{Corners, Edge, Method, Slopes, Solver, Steps};
