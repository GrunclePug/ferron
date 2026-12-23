//! Bodies on the GPU in 2D. The scenes in `shared` run in 3D as well.

#![cfg(feature = "dim2-gpu")]

use ferron_bodies::dim2::Totals;
use ferron_bodies::dim2::gpu::{GpuBodies, GpuBodiesError, Programs, Room, required_limits};
use ferron_bodies::dim2::rapier::prelude::*;

#[path = "shared/gpu.rs"]
mod shared;

/// The moment of inertia of a disc, divided by its mass and the square of its radius.
const ROUND: f64 = 1.0 / 2.0;

fn at(x: f32, y: f32) -> Vector {
    Vector::new(x, y)
}

fn cuboid(half: f32) -> ColliderBuilder {
    ColliderBuilder::cuboid(half, half)
}

/// A plate that is 1 high.
fn plate(half: f32) -> ColliderBuilder {
    ColliderBuilder::cuboid(half, 0.5)
}

/// A slab with its top at a height of 0.
fn slab() -> ColliderBuilder {
    ColliderBuilder::cuboid(100.0, 5.0).translation(at(0.0, -5.0))
}

/// A hinge.
fn hinge() -> RevoluteJointBuilder {
    RevoluteJointBuilder::new()
}

/// The corners of something that isn't flat.
fn corners() -> [Vector; 3] {
    [Vector::ZERO, Vector::X, Vector::Y]
}
