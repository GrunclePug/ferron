//! What differs in 3D.

use ferron_bodies::dim3::gpu::{GpuBodies, Programs, Room};
use ferron_bodies::dim3::rapier::prelude::*;
use ferron_bodies::dim3::step;

pub const AXES: usize = 3;

fn at(point: [f32; 3]) -> Vector {
    point.into()
}

fn cuboid([x, y, z]: [f32; 3]) -> ColliderBuilder {
    ColliderBuilder::cuboid(x, y, z)
}

fn hinge() -> RevoluteJointBuilder {
    RevoluteJointBuilder::new(Vector::Z)
}

/// 125 particles.
fn jelly(middle: Vector) -> SoftBodyBuilder {
    SoftBodyBuilder::cuboid(middle, Vector::splat(0.5), 5, 5, 5)
}

#[expect(
    clippy::duplicate_mod,
    reason = "the same code for the vectors of 2D and of 3D"
)]
#[path = "scenes.rs"]
mod scenes;
pub use scenes::{compare, measure_all};
