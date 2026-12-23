//! Rigid and soft bodies, joints and contacts, in 2D and 3D.
//!
//! [Rapier](https://rapier.rs) does the work, and its types are used directly: [`dim2::rapier`]
//! and [`dim3::rapier`] are the two versions of it. Everything else in the two modules is the
//! same, once for each. This crate turns on Rapier's `enhanced-determinism`, so the same scene
//! gives the same bytes on every machine and with any number of threads.
//!
//! ```
//! # #[cfg(feature = "dim3")] {
//! use ferron_bodies::dim3::rapier::prelude::*;
//! use ferron_bodies::dim3::{Totals, step};
//!
//! let mut world = PhysicsWorld::new();
//! world.insert_collider(ColliderBuilder::cuboid(10.0, 0.1, 10.0), None);
//! let body = RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 5.0, 0.0));
//! let (ball, _) = world.insert(body, ColliderBuilder::ball(0.5));
//! for _ in 0..60 {
//!     step(&mut world);
//! }
//! println!("at {}, energy {}", world.bodies[ball].translation(), Totals::of(&world).energy());
//! # assert!(world.bodies[ball].translation().y < 0.7);
//! # }
//! ```
//!
//! What is worth knowing about Rapier:
//!
//! * With the `parallel` feature it uses every logical core, which is often slower than eight
//!   threads. `PhysicsWorld::configure_thread_pool` sets how many there are.
//! * Ordinary joints lose energy, less so with shorter steps. Multibody joints keep it once their
//!   `damping_mut` is filled with zeros. All that hang from one body are one multibody, whose cost
//!   grows with the cube of its size.
//! * Things bounce at the end of a whole step, so a shorter `dt` makes fast ones sink in less, and
//!   more small steps don't.
//!
//! `docs/design.md` in the repository has the measurements.

#[cfg(feature = "dim2")]
pub mod dim2;
#[cfg(feature = "dim3")]
pub mod dim3;
