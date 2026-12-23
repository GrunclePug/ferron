//! Rigid and soft bodies, joints and contacts, in 2D and 3D.
//!
//! [Rapier](https://rapier.rs) does the work, and its types are used directly: [`dim2::rapier`]
//! and [`dim3::rapier`] are the two versions of it. Everything else in the two modules is the
//! same, once for each. This crate turns on Rapier's `enhanced-determinism`, so the same scene
//! gives the same bytes on every machine and with any number of threads.

#[cfg(feature = "dim2")]
pub mod dim2;
#[cfg(feature = "dim3")]
pub mod dim3;
