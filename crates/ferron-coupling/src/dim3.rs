//! In space.

pub use ferron_bodies::dim3 as bodies;

use bodies::rapier::prelude::*;
use ferron_core::D3 as D;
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
fn turned(from: &Rotation, to: &Rotation) -> Vector {
    let turn = *to * from.inverse();
    let turn = if turn.w < 0.0 { -turn } else { turn };
    turn.normalize().to_scaled_axis()
}

/// The torque of a force at `arm`.
fn torque(arm: Vector, force: Vector) -> Vector {
    arm.cross(force)
}

/// The shorter one if both go about the same way, and nothing if not.
fn lasting_spin(a: Vector, b: Vector) -> Vector {
    pushed::lasting(a, b)
}

/// The same spin for the other solver.
fn bent(spin: Vector) -> Vec3 {
    spin.to_array().into()
}

/// The mass of a body, up to date with the way it is turned now, and without the ways in which it
/// can't move.
fn masses(body: &RigidBody) -> RigidBodyMassProps {
    let mut mass = body.mass_properties().clone();
    mass.update_world_mass_properties(body.body_type(), body.position());
    mass
}

/// The inverse inertia of a body, the way it is turned now.
fn lean_now(body: &RigidBody) -> Mat3 {
    let world = masses(body).effective_world_inv_inertia;
    Mat3::from_cols(
        Vec3::new(world.m11, world.m12, world.m13),
        Vec3::new(world.m12, world.m22, world.m23),
        Vec3::new(world.m13, world.m23, world.m33),
    )
}

/// The same rotation for the other solver.
fn in_space(turn: &Rotation) -> Quat {
    Quat::from_array(turn.to_array())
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

/// The same torque for Rapier.
#[cfg(feature = "liquids")]
fn torque_of(torque: Vec3) -> Vector {
    torque.to_array().into()
}

/// The turn that takes the second axis to this direction.
#[cfg(any(feature = "air", feature = "materials"))]
fn from_y(way: Vector) -> Rotation {
    let way = way.normalize_or(Vector::Y);
    Rotation::from_rotation_arc(Vector::Y, way)
}

/// The same torque for Rapier.
#[cfg(feature = "air")]
fn torque_in_air(torque: [f64; 3]) -> Vector {
    Vector::from_array(torque.map(|part| part as f32))
}

/// The same torque or spin for Rapier.
#[cfg(feature = "materials")]
fn flat(torque: Vec3) -> Vector {
    torque.to_array().into()
}

/// The turn around this axis by its length.
#[cfg(feature = "materials")]
fn turn_by(angle: Vector) -> Rotation {
    Rotation::from_scaled_axis(angle)
}
