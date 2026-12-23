//! Bodies on a plane.

pub use rapier2d as rapier;

#[cfg(feature = "dim2-gpu")]
use nexus_rbd2d as nexus;

#[cfg(feature = "dim2-gpu")]
#[cfg_attr(
    all(feature = "dim2-gpu", feature = "dim3-gpu"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the bodies of 2D and of 3D"
    )
)]
#[path = "gpu.rs"]
pub mod gpu;

#[cfg_attr(
    all(feature = "dim2", feature = "dim3"),
    expect(
        clippy::duplicate_mod,
        reason = "the same code for the vectors of 2D and of 3D"
    )
)]
#[path = "totals.rs"]
mod totals;

pub use totals::Totals;

use rapier::prelude::*;

/// Take one step. The same as [`PhysicsWorld::step`], and here so that code for 2D and 3D can
/// look the same.
pub fn step(world: &mut PhysicsWorld) {
    world.step();
}

/// The same as [`PhysicsWorld::step_with_events`].
pub fn step_with_events(
    world: &mut PhysicsWorld,
    hooks: &dyn PhysicsHooks,
    events: &dyn EventHandler,
) {
    world.step_with_events(hooks, events);
}

/// The angular momentum of a body around its own centre of mass.
fn spin(body: &rapier::prelude::RigidBody) -> f32 {
    body.mass_properties().local_mprops.principal_inertia() * body.angvel()
}

/// The angular momentum of something with this momentum at `arm` from the origin.
fn turn(arm: rapier::math::Vector, momentum: rapier::math::Vector) -> f32 {
    arm.perp_dot(momentum)
}

/// Whether Nexus knows a shape that there isn't in 3D, or not in the same way.
#[cfg(feature = "dim2-gpu")]
fn also_has_shape(shape: &rapier::parry::shape::TypedShape<'_>) -> bool {
    use rapier::parry::shape::TypedShape;
    matches!(shape, TypedShape::ConvexPolygon(_))
}

/// Add the settings for Nexus that there aren't in 3D: none.
#[cfg(feature = "dim2-gpu")]
fn own_parameters(
    _: &rapier::prelude::IntegrationParameters,
    parameters: nexus::shaders::dynamics::RbdSimParams,
) -> nexus::shaders::dynamics::RbdSimParams {
    parameters
}

/// Nothing for `FreeSpin` to do: on a plane a free body keeps its spin.
#[cfg(feature = "dim2-gpu")]
fn free_inertia(_: &RigidBody) -> Option<[f32; 8]> {
    None
}
