//! Magnetised gas in 2D and 3D: slow, as fast as light, and around a rotating black hole.

mod begin;
mod error;
mod fan;
mod gas;
mod hole;
pub mod known;
mod physics;
mod plain;
mod plan;
mod real;
mod settings;
mod stage;
mod tools;

pub use begin::Start;
pub use error::PlasmaError;
pub use gas::{Plasma, Progress};
pub use physics::State;
pub use plain::Plain;
pub use real::Real;
pub use settings::{Corners, Edge, Hole, Method, Settings, Shear, Slopes, Solver, Steps, World};
pub use tools::{Arrows, CellWriter, Fall, Look, Poke, Quantity, Totals};
