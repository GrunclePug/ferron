//! Liquids made of particles, in 2D and 3D on the GPU.
//!
//! [`Liquid`] moves particles so that they never crowd together, which is what makes a liquid keep
//! its volume. Up to [`MAX_LIQUIDS`] kinds with their own density, viscosity and surface tension
//! can be in the same tank, next to [`Solid`]s that stand still or move, and that feel the liquid
//! push back. [`Tap`]s and [`Drain`]s let it flow in and out.
//!
//! All numbers are in SI units: metres, seconds, kilograms, pascals. In 2D everything is one metre
//! deep.
//!
//! ```
//! use ferron_core::glam::Vec2;
//! use ferron_fluids::D2;
//! use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, Solid, Substance};
//! use ferron_gpu::GpuContext;
//!
//! // Or `GpuContext::from_wgpu`, with a device that has at least `required_limits`.
//! let gpu = GpuContext::new_headless(true)?;
//!
//! let (corner, size) = (Vec2::ZERO, Vec2::new(1.0, 0.5));
//! let settings = LiquidSettings::<D2>::new(corner, size, 0.02, vec![Substance::WATER]);
//! let mut fill = Fill::default();
//! fill.block(settings.spacing, corner, Vec2::new(0.3, 0.4), 0);
//! let tank = Solid::tank(corner, size, settings.spacing);
//!
//! let mut liquid = Liquid::new(&gpu, settings, &fill, &[tank])?;
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! liquid.encode(&gpu, &mut encoder, 10);
//! // Draw from `liquid.positions()` and `liquid.labels()` here, in the same encoder.
//! gpu.queue.submit(Some(encoder.finish()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod fill;
mod kernel;
#[cfg(test)]
mod reference;
mod settings;
mod simulation;
mod solid;

pub use ferron_grid::GridError;

pub use fill::Fill;
pub use settings::{
    Drain, Hand, LiquidError, LiquidSettings, MAX_LIQUIDS, PARKED, Pressure, Substance, Tap,
};
pub use simulation::{Effort, Liquid, required_limits};
pub use solid::{Free, Load, MAX_SOLIDS, Motion, Solid};
