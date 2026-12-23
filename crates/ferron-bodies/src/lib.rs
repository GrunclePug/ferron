//! Rigid and soft bodies, joints and contacts, in 2D and 3D.
//!
//! [Rapier](https://rapier.rs) does the work, and its types are used directly: [`dim2::rapier`]
//! and [`dim3::rapier`] are the two versions of it. Everything else in the two modules is the
//! same, once for each. The same scene gives the same bytes with any number of threads. This crate
//! turns on Rapier's `enhanced-determinism`, so most scenes also give them on every machine.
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
//! With the features `dim2-gpu` and `dim3-gpu`, `dim2::gpu` and `dim3::gpu` run the rigid bodies
//! of a world on the GPU, with [Nexus](https://github.com/dimforge/nexus). That is faster from
//! about 10,000 bodies in 3D. Building it needs `make tools` from the repository.
//!
//! What is worth knowing about Rapier:
//!
//! * With the `parallel` feature it uses every logical core, which is often slower than eight
//!   threads. `PhysicsWorld::configure_thread_pool` sets how many there are.
//! * Ordinary joints lose energy, less so with shorter steps. Multibody joints keep it once their
//!   `damping_mut` is filled with zeros. All that hang from one body are one multibody, whose cost
//!   grows with the cube of its size.
//! * Some things depend on the last bit of the platform's maths functions, and so on the machine: in
//!   3D the inertia of polyhedra and of bodies made of several shapes, joints with a motor or uneven
//!   limits on an angle, soft bodies in 2D, and soft bodies in 3D that resist bending.
//! * Things bounce at the end of a whole step, so a shorter `dt` makes fast ones sink in less, and
//!   more small steps don't.
//!
//! `docs/design.md` in the repository has the measurements.

#[cfg(any(feature = "dim2-gpu", feature = "dim3-gpu"))]
mod free_spin;

#[cfg(feature = "dim2")]
pub mod dim2;
#[cfg(feature = "dim3")]
pub mod dim3;
