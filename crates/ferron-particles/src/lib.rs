//! Particles that attract, repel and follow each other, in 2D and 3D on the GPU.
//!
//! [`Particles`] moves any number of them by one of these [`Rules`]:
//!
//! * [`ParticleLife`]: a few species of particles, where each species is drawn to some and pushed
//!   away by others. Simple rules like these make clusters that move, split and chase each other.
//! * [`Flock`]: birds or fish that stay together, keep their distance and go the same way.
//! * [`Vicsek`]: the simplest model of such a flock, which physicists study because it has a phase
//!   transition.
//! * [`Lenia`]: particles that gather into something like living cells.
//! * [`Springs`]: particles tied to each other, for jelly, cloth, ropes and nets.
//!
//! Each of them says how much it has to do with the real world.
//!
//! ```
//! use ferron_core::Rng;
//! use ferron_core::glam::Vec2;
//! use ferron_gpu::GpuContext;
//! use ferron_particles::{
//!     Attraction, D2, GridSettings, ParticleLife, Particles, Start,
//! };
//!
//! // Or `GpuContext::from_wgpu`, with a device that has at least
//! // `required_limits::<D2>(1000, 0)`.
//! let gpu = GpuContext::new_headless(true)?;
//!
//! let mut rng = Rng::new(42, 0);
//! let rules = ParticleLife::<D2> {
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
//! let start = Start::scattered(&rules.grid, 1000, 6, &mut rng);
//! let mut particles = Particles::new(&gpu, rules, &start)?;
//!
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! particles.encode(&gpu, &mut encoder, 10);
//! // Draw from `particles.positions()` and `particles.labels()` here, in the same encoder.
//! gpu.queue.submit(Some(encoder.finish()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod flock;
mod lenia;
mod life;
mod particles;
mod springs;
mod start;
mod vicsek;

pub use ferron_core::{D2, D3, Dim};
pub use ferron_grid::{GridError, GridSettings};

pub use flock::Flock;
pub use lenia::Lenia;
pub use life::{Attraction, MAX_SPECIES, ParticleLife};
pub use particles::{ParticleError, Particles, Rules, required_limits};
pub use springs::{Pull, Springs};
pub use start::{Bond, Hinge, Start};
pub use vicsek::{Noise, Vicsek};
