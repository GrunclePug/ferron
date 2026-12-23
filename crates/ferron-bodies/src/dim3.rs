//! Bodies in space.

pub use rapier3d as rapier;

mod spin;
#[cfg_attr(
    all(feature = "dim2", feature = "dim3"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the vectors of 2D and of 3D"
    )
)]
#[path = "totals.rs"]
mod totals;

pub use spin::{step, step_with_events};
pub use totals::Totals;

/// The angular momentum of a body around its own centre of mass.
fn spin(body: &rapier::prelude::RigidBody) -> rapier::math::Vector {
    let own = &body.mass_properties().local_mprops;
    let axes = *body.rotation() * own.principal_inertia_local_frame;
    axes * (own.principal_inertia() * (axes.inverse() * body.angvel()))
}

/// The angular momentum of something with this momentum at `arm` from the origin.
fn turn(arm: rapier::math::Vector, momentum: rapier::math::Vector) -> rapier::math::Vector {
    arm.cross(momentum)
}
