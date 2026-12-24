//! Sand, snow, mud, and elastic and plastic solids, in 2D and 3D on the GPU.

mod body;
mod laws;
mod material;
mod matter;
mod obstacle;
pub mod plain;
mod settings;

pub use ferron_core::{D2, D3, Dim, glam};

pub use body::{Body, Moved};
pub use material::{Law, MAX_MATERIALS, Material, MaterialError};
pub use matter::{Hand, MAX_PARTICLES, Matter, Pushes, Tool, required_limits};
pub use obstacle::{Contact, MAX_OBSTACLES, Obstacle, Push, Shape};
pub use plain::Grain;
pub use settings::{MAX_CELLS, MatterError, MatterSettings, Piece, Start};
