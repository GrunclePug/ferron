//! Particles that attract, repel and follow each other, in 2D and 3D on the GPU.
//!
//! [`ParticleLife`]: a few species of particles, where each species is drawn to some and pushed
//! away by others. Simple rules like these make clusters that move, split and chase each other.
//!
//! This isn't a model of anything in nature. What one particle does to another is not what the
//! other does back, so energy and momentum aren't conserved. Speed, friction and time do follow
//! the usual laws of motion.
//!
//! ```
//! use ferron_core::Rng;
//! use ferron_core::glam::Vec2;
//! use ferron_gpu::GpuContext;
//! use ferron_particles::{
//!     Attraction, D2, GridSettings, ParticleLife, ParticleLifeSettings, Start,
//! };
//!
//! // Or `GpuContext::from_wgpu`, with a device that has at least
//! // `ParticleLife::<D2>::required_limits(1000)`.
//! let gpu = GpuContext::new_headless(true)?;
//!
//! let mut rng = Rng::new(42, 0);
//! let settings = ParticleLifeSettings::<D2> {
//!     grid: GridSettings {
//!         lower: Vec2::ZERO,
//!         size: Vec2::ONE,
//!         wrap: [true, true],
//!         radius: 0.1,
//!     },
//!     core: 0.3,
//!     attraction: Attraction::random(6, &mut rng),
//!     strength: 10.0,
//!     half_life: 0.04,
//!     time_step: 0.01,
//! };
//! let start = Start::scattered(&settings, 1000, &mut rng);
//! let life = ParticleLife::new(&gpu, settings, &start)?;
//!
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! life.encode(&gpu, &mut encoder, 10);
//! // Draw from `life.positions()` and `life.labels()` here, in the same encoder.
//! gpu.queue.submit(Some(encoder.finish()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod life;

pub use ferron_core::{D2, D3, Dim};
pub use ferron_grid::{GridError, GridSettings};

pub use life::{Attraction, MAX_SPECIES, ParticleError, ParticleLife, ParticleLifeSettings, Start};
