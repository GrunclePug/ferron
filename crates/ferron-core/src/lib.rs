//! What every ferron simulation shares: two or three dimensions, and random numbers from a seed.
//!
//! Nothing here touches the GPU.

mod dim;
mod noise;
mod rng;

pub use glam;

pub use dim::{D2, D3, Dim};
pub use noise::random_at;
pub use rng::Rng;
