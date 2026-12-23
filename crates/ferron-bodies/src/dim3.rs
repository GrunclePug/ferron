//! Bodies in space.

pub use rapier3d as rapier;

#[cfg(feature = "dim3-gpu")]
use nexus_rbd3d as nexus;

#[cfg(feature = "dim3-gpu")]
#[cfg_attr(
    all(feature = "dim2-gpu", feature = "dim3-gpu"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the bodies of 2D and of 3D"
    )
)]
#[path = "gpu.rs"]
pub mod gpu;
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

/// Whether Nexus knows a shape that there isn't in 2D, or not in the same way.
#[cfg(feature = "dim3-gpu")]
fn also_has_shape(shape: &rapier::parry::shape::TypedShape<'_>) -> bool {
    use rapier::parry::shape::TypedShape;
    matches!(
        shape,
        TypedShape::Cylinder(_) | TypedShape::Cone(_) | TypedShape::ConvexPolyhedron(_)
    )
}

/// Add the settings for Nexus that there aren't in 2D.
#[cfg(feature = "dim3-gpu")]
fn own_parameters(
    settings: &rapier::prelude::IntegrationParameters,
    parameters: nexus::shaders::dynamics::RbdSimParams,
) -> nexus::shaders::dynamics::RbdSimParams {
    use nexus::shaders::dynamics::{FrictionModel, RbdSimParams};
    RbdSimParams {
        friction_model: match settings.friction_model {
            rapier::prelude::FrictionModel::Simplified => FrictionModel::Simplified,
            rapier::prelude::FrictionModel::Coulomb => FrictionModel::Coulomb,
        },
        ..parameters
    }
}

/// The axes of a body's inertia and the inertia around them, for `FreeSpin`. Zero inertia for a
/// body that doesn't spin freely.
#[cfg(feature = "dim3-gpu")]
fn free_inertia(body: &rapier::prelude::RigidBody) -> Option<[f32; 8]> {
    let own = &body.mass_properties().local_mprops;
    let [x, y, z, w] = own.principal_inertia_local_frame.to_array();
    let inertia = own.principal_inertia().to_array();
    let spins = body.is_dynamic()
        && body.gyroscopic_forces_enabled()
        && inertia.iter().all(|i| *i > 0.0 && i.is_finite());
    let [a, b, c] = if spins { inertia } else { [0.0; 3] };
    Some([x, y, z, w, a, b, c, 0.0])
}
