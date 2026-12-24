//! Heat, sound, water waves and electromagnetism on grids, in 2D and 3D on the GPU.

mod error;
mod lattice;
mod map;
mod shape;
mod signal;
mod sound;
mod source;
mod stencil;

pub use ferron_core::{D2, D3, Dim};

pub use error::FieldError;
pub use lattice::{Edge, Layer};
pub use map::Map;
pub use shape::Shape;
pub use signal::{Envelope, Signal};
pub use sound::{Medium, Sound, SoundSettings, SoundSource};
pub use source::Beam;
pub use stencil::{Stencil, Weights};
