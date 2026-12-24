//! Joins kinds of physics that affect each other, in 2D and 3D.
//!
//! A simulation in ferron doesn't know about the others. This crate carries what one does to
//! another back and forth: [`dim2`] and [`dim3`] have the same things, once for each.
//!
//! A block that is half as dense as water, and floats:
//!
//! ```no_run
//! use ferron_core::D3;
//! use ferron_core::glam::Vec3;
//! use ferron_coupling::dim3::Floats;
//! use ferron_coupling::dim3::bodies::rapier::prelude::*;
//! use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, Solid, Substance};
//!
//! let gpu = ferron_gpu::GpuContext::new_headless(false)?;
//! let (corner, size, spacing) = (Vec3::ZERO, Vec3::splat(1.0), 0.02);
//! let solids = [
//!     Solid::open_tank(corner, size, spacing),
//!     Solid::block(Vec3::new(0.3, 0.1, 0.2), spacing).at(Vec3::new(0.5, 0.6, 0.5)),
//! ];
//! let mut fill = Fill::<D3>::default();
//! fill.shape(spacing, corner, Vec3::new(1.0, 0.4, 1.0), |_| Some(0));
//! let mut settings = LiquidSettings::new(corner, size, spacing, vec![Substance::WATER]);
//! settings.time_step = 1.0 / 480.0;
//! let mut water = Liquid::new(&gpu, settings, &fill, &solids)?;
//!
//! let mut world = PhysicsWorld::new();
//! world.integration_parameters.dt = 1.0 / 240.0;
//! let body = RigidBodyBuilder::dynamic().translation(Vector::new(0.5, 0.6, 0.5));
//! let shape = ColliderBuilder::cuboid(0.15, 0.05, 0.1).density(500.0);
//! let (raft, _) = world.insert(body, shape);
//! let mut floats = Floats::new();
//! floats.add(raft, 1); // The second of the solids.
//! for _ in 0..960 {
//!     floats.step(&gpu, &mut world, &mut water)?;
//! }
//! let (height, push) = (world.bodies[raft].translation().y, floats.loads()[0].force.y);
//! println!("floats at {height} m, and the water carries {push} N");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[cfg(all(
    feature = "dim2",
    any(feature = "air", feature = "liquids", feature = "materials")
))]
pub mod dim2;
#[cfg(all(
    feature = "dim3",
    any(feature = "air", feature = "liquids", feature = "materials")
))]
pub mod dim3;

#[cfg(feature = "cloth")]
mod sails;
#[cfg(feature = "light")]
mod soot;
#[cfg(any(
    all(
        any(feature = "dim2", feature = "dim3"),
        any(feature = "air", feature = "liquids", feature = "materials")
    ),
    feature = "cloth"
))]
mod steps;

#[cfg(feature = "cloth")]
pub use sails::{SailError, Sails, sail_limits};
#[cfg(feature = "light")]
pub use soot::Soot;
