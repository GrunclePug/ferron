//! What differs in 2D.

use ferron_bodies::dim2::gpu::{GpuBodies, Programs, Room};
use ferron_bodies::dim2::rapier::prelude::*;
use ferron_bodies::dim2::step;

pub const AXES: usize = 2;

fn at([x, y, _]: [f32; 3]) -> Vector {
    Vector::new(x, y)
}

fn cuboid([x, y, _]: [f32; 3]) -> ColliderBuilder {
    ColliderBuilder::cuboid(x, y)
}

fn hinge() -> RevoluteJointBuilder {
    RevoluteJointBuilder::new()
}

/// 100 particles.
fn jelly(middle: Vector) -> SoftBodyBuilder {
    SoftBodyBuilder::grid(middle, Vector::splat(0.5), 10, 10)
}

#[path = "scenes.rs"]
mod scenes;
pub use scenes::{compare, measure_all};
