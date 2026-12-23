//! Particles that attract, repel and follow each other, in 2D and 3D on the GPU.
//!
//! [`ParticleLife`]: a few species of particles, where each species is drawn to some and pushed
//! away by others. Simple rules like these make clusters that move, split and chase each other.
//!
//! This isn't a model of anything in nature. What one particle does to another is not what the
//! other does back, so energy and momentum aren't conserved. Speed, friction and time do follow
//! the usual laws of motion.

mod life;

pub use ferron_core::{D2, D3, Dim};
pub use ferron_grid::{GridError, GridSettings};

pub use life::{Attraction, MAX_SPECIES, ParticleError, ParticleLife, ParticleLifeSettings, Start};
