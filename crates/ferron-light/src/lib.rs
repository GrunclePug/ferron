//! Lighting for games and pictures by simulated photons.
//!
//! A [`World`] has shapes made of triangles, materials with pictures on them, things that move, lamps,
//! the sky and the Sun. Everything is in units of the real world: metres, lumens, cd/m² and kelvins.
//! [`Stage`] brings it to the graphics card, and [`Reference`] follows light through it until the
//! picture is exactly right.

mod air;
mod bands;
mod cloudscape;
#[cfg(feature = "craft")]
pub mod craft;
mod crowd;
mod eye;
mod file;
mod haze;
mod layout;
mod live;
mod matter;
mod mesh;
mod mist;
mod picture;
mod reference;
mod sight;
mod smoke;
mod stage;
mod world;

pub use air::{Air, AirKind, Clouds, HazeKind, Moment, Moon, Place, Star};
pub use bands::{Bands, daylight};
pub use eye::Eye;
pub use ferron_gpu::Way;
pub use file::{FileError, Model, Motion, NodeId, Placed, Pose, Reading};
pub use glam;
pub use haze::Haze;
pub use live::{Effort, Live, News};
pub use matter::{Film, Matter, Metal, Pictures, Soft};
pub use mesh::Mesh;
pub use picture::Picture;
pub use reference::Reference;
pub use sight::{Look, Sight, SightKind};
pub use smoke::{Cells, Smoke};
pub use stage::Stage;
pub use world::{MatterId, MeshId, PictureId, Sky, Sun, Thing, ThingId, World};

use ferron_gpu::GpuError;
use thiserror::Error;

/// What can go wrong with light.
#[derive(Debug, Error)]
pub enum LightError {
    /// A shape can't be used.
    #[error("a shape can't be used: {0}")]
    Mesh(String),
    /// A picture can't be used.
    #[error("a picture can't be used: {0}")]
    Picture(String),
    /// Smoke can't be used.
    #[error("smoke can't be used: {0}")]
    Smoke(String),
    /// The graphics card can't do it.
    #[error(transparent)]
    Gpu(GpuError),
}
