//! How well bodies follow the laws of motion in 2D. The scenes in `shared` run in 3D as well.

#![cfg(feature = "dim2")]

use ferron_bodies::dim2::rapier::prelude::*;
use ferron_bodies::dim2::{Totals, step};

#[path = "shared/scenes.rs"]
mod shared;

/// The moment of inertia of a ball, divided by its mass and the square of its radius.
const ROUND: f64 = 1.0 / 2.0;

/// A point in the plane of the scene.
fn at(x: f32, y: f32) -> Vector {
    Vector::new(x, y)
}

/// Turning in the plane of the scene.
fn spinning(speed: f32) -> AngVector {
    speed
}

fn speed_of_spin(body: &RigidBody) -> f32 {
    body.angvel()
}

fn cuboid(half: f32) -> ColliderBuilder {
    ColliderBuilder::cuboid(half, half)
}

/// A flat floor at a height of 0.
fn floor() -> ColliderBuilder {
    ColliderBuilder::cuboid(1000.0, 10.0).translation(at(0.0, -10.0))
}

fn jelly(middle: Vector) -> SoftBodyBuilder {
    SoftBodyBuilder::grid(middle, Vector::new(0.5, 0.5), 5, 5)
}

/// A hinge in the plane of the scene.
fn hinge() -> RevoluteJointBuilder {
    RevoluteJointBuilder::new()
}

/// The state of the scene in `shared::pile` after five seconds, on every machine.
const PILE: u64 = 0x5b23_52a1_d37d_16ad;

fn size(spin: AngVector) -> f32 {
    spin.abs()
}

/// Where a body is and how it moves.
fn numbers(body: &RigidBody) -> [f32; 7] {
    let (at, turn, speed) = (body.translation(), body.rotation(), body.linvel());
    [
        at.x,
        at.y,
        turn.re,
        turn.im,
        speed.x,
        speed.y,
        body.angvel(),
    ]
}
