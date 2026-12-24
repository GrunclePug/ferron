//! On a plane.

pub use ferron_bodies::dim2 as bodies;

use bodies::rapier::prelude::*;
use ferron_core::D2 as D;
use ferron_core::glam::{Mat3, Quat, Vec3};

#[cfg_attr(
    all(feature = "dim2", feature = "dim3"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the bodies of 2D and of 3D"
    )
)]
#[path = "pushed.rs"]
mod pushed;

pub use pushed::Load;

#[cfg(any(feature = "air", feature = "materials"))]
#[cfg_attr(
    all(feature = "dim2", feature = "dim3"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the bodies of 2D and of 3D"
    )
)]
#[path = "parts.rs"]
mod parts;

#[cfg(feature = "liquids")]
#[cfg_attr(
    all(feature = "dim2", feature = "dim3"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the bodies of 2D and of 3D"
    )
)]
#[path = "floats.rs"]
mod floats;

#[cfg(feature = "liquids")]
pub use floats::{FloatError, Floats};

#[cfg(feature = "air")]
#[cfg_attr(
    all(feature = "dim2", feature = "dim3"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the bodies of 2D and of 3D"
    )
)]
#[path = "flights.rs"]
mod flights;

#[cfg(feature = "air")]
pub use flights::{FlightError, Flights};

#[cfg(feature = "materials")]
#[cfg_attr(
    all(feature = "dim2", feature = "dim3"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the bodies of 2D and of 3D"
    )
)]
#[path = "treads.rs"]
mod treads;

#[cfg(feature = "materials")]
pub use treads::{TreadError, Treads};

/// The turn from one rotation to another, the short way round.
fn turned(from: &Rotation, to: &Rotation) -> f32 {
    (from.inverse() * *to).angle()
}

/// The torque of a force at `arm`.
fn torque(arm: Vector, force: Vector) -> f32 {
    arm.perp_dot(force)
}

/// The smaller one if both go the same way, and nothing if not.
fn lasting_spin(a: f32, b: f32) -> f32 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

/// The same spin in space.
fn bent(spin: f32) -> Vec3 {
    Vec3::new(0.0, 0.0, spin)
}

/// The mass of a body, up to date with the way it is turned now, and without the ways in which it
/// can't move.
fn masses(body: &RigidBody) -> RigidBodyMassProps {
    let mut mass = body.mass_properties().clone();
    mass.update_world_mass_properties(body.body_type(), body.position());
    mass
}

/// The inverse inertia of a body.
fn lean_now(body: &RigidBody) -> Mat3 {
    let inverse = masses(body).effective_world_inv_inertia;
    Mat3::from_diagonal(Vec3::new(0.0, 0.0, inverse))
}

/// The same rotation in space.
fn in_space(turn: &Rotation) -> Quat {
    let (sin, cos) = libm::sincosf(turn.angle() / 2.0);
    Quat::from_xyzw(0.0, 0.0, sin, cos)
}

/// The inverse inertia of a body, as seen from itself.
#[cfg(feature = "liquids")]
fn lean(body: &RigidBody) -> Mat3 {
    let turn = Mat3::from_quat(in_space(body.rotation()));
    turn.transpose() * lean_now(body) * turn
}

/// The motion of a solid in a liquid.
#[cfg(feature = "liquids")]
fn to_liquid(place: &Pose, velocity: Vector, spin: AngVector) -> ferron_fluids::liquid::Motion<D> {
    ferron_fluids::liquid::Motion {
        place: place.translation.to_array().into(),
        turn: in_space(&place.rotation),
        velocity: velocity.to_array().into(),
        spin: bent(spin),
    }
}

/// The part of a torque that turns things on a plane.
#[cfg(feature = "liquids")]
fn torque_of(torque: Vec3) -> f32 {
    torque.z
}

/// The turn that takes the second axis to this direction.
#[cfg(any(feature = "air", feature = "materials"))]
fn from_y(way: Vector) -> Rotation {
    if way == Vector::ZERO {
        return Rotation::IDENTITY;
    }
    Rotation::new(libm::atan2f(-way.x, way.y))
}

/// The part of a torque from the air that turns things on a plane.
#[cfg(feature = "air")]
fn torque_in_air(torque: [f64; 3]) -> f32 {
    torque[2] as f32
}

/// The part of a torque or a spin that turns things on a plane.
#[cfg(feature = "materials")]
fn flat(torque: Vec3) -> f32 {
    torque.z
}

/// The turn by this angle.
#[cfg(feature = "materials")]
fn turn_by(angle: f32) -> Rotation {
    Rotation::new(angle)
}
