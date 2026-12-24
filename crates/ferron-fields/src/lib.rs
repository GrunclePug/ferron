//! Heat, sound, water waves and electromagnetism on grids, in 2D and 3D on the GPU.

mod deep;
mod error;
mod fft;
mod gauge;
mod heat;
pub mod known;
mod lattice;
mod map;
mod maxwell;
mod shallow;
mod shape;
mod signal;
mod sound;
mod source;
mod stencil;
mod stepping;

pub use ferron_core::{D2, D3, Dim};

pub use deep::{Deep, DeepSettings, Hull};
pub use error::FieldError;
pub use gauge::Gate;
pub use heat::{Heat, HeatEdge, HeatSettings, HeatTotals, Substance};
pub use lattice::{Edge, Layer};
pub use map::Map;
pub use maxwell::{Matter, Maxwell, MaxwellSettings, MaxwellSource, Polarisation, Pole};
pub use shallow::{Floor, Flow, Shallow, ShallowSettings, ShallowTotals, Shore};
pub use shape::Shape;
pub use signal::{Envelope, Signal};
pub use sound::{Medium, Sound, SoundSettings, SoundSource};
pub use source::Beam;
pub use stencil::{Stencil, Weights};
pub use stepping::Stepping;
