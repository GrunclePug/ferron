//! Bodies that spin freely, without the energy that Rapier's own way loses or gains.

use super::rapier::glamx::{DQuat, DVec3};
use super::rapier::prelude::*;

/// The largest turn in radians that one step of [`turned`] takes.
const TURN: f64 = 0.05;

/// A body that Rapier doesn't have to work out the free spin of in this step.
struct Spinning {
    body: RigidBodyHandle,
    /// The angular momentum, which stays the same if nothing touches the body.
    momentum: DVec3,
    /// The spin that Rapier is given.
    steady: DVec3,
}

/// Take one step, like [`PhysicsWorld::step`], but with a free spin that is right.
///
/// A body that isn't round changes its axis while it spins, even if nothing touches it. Rapier
/// takes one simple step for that, which can cost a tumbling rod a third of its energy in ten
/// seconds. Here the way a body turns by itself is worked out almost exactly, and Rapier only
/// adds what contacts, joints and forces do. Bodies in a multibody joint, and those with
/// [`RigidBody::gyroscopic_forces_enabled`] turned off, are left to Rapier.
pub fn step(world: &mut PhysicsWorld) {
    step_with_events(world, &(), &());
}

/// The same as [`step`], with hooks and events as in [`PhysicsWorld::step_with_events`].
pub fn step_with_events(
    world: &mut PhysicsWorld,
    hooks: &dyn PhysicsHooks,
    events: &dyn EventHandler,
) {
    let spinning = begin(world);
    world.step_with_events(hooks, events);
    for Spinning {
        body,
        momentum,
        steady,
    } in spinning
    {
        let body = &mut world.bodies[body];
        body.enable_gyroscopic_forces(true);
        if !body.is_sleeping() {
            let pushed = wide(body.angvel()) - steady;
            let (axes, inertia) = inertia(body);
            let free = axes * ((axes.inverse() * momentum) / inertia);
            body.set_angvel(narrow(free + pushed), false);
        }
    }
}

/// Give every body that doesn't spin steadily the steady spin that gets it to the right place.
fn begin(world: &mut PhysicsWorld) -> Vec<Spinning> {
    let time = f64::from(world.integration_parameters.dt);
    let parts = world.integration_parameters.num_solver_iterations.max(1) as f64;
    let spinning: Vec<_> = world
        .rigid_bodies()
        .filter(|(handle, body)| {
            // Not the hidden bodies that stand for soft ones.
            body.body_type() == RigidBodyType::Dynamic
                && !body.is_sleeping()
                && body.gyroscopic_forces_enabled()
                && world.multibody_joints.rigid_body_link(*handle).is_none()
        })
        .filter_map(|(handle, body)| {
            let (axes, inertia) = inertia(body);
            let spin = axes.inverse() * wide(body.angvel());
            let momentum = inertia * spin;
            // Round bodies, and those that turn around one of their axes, keep their spin. So
            // do those that aren't free to turn, which have an infinite inertia.
            let change = spin.cross(momentum).length() * time;
            if !change.is_finite() || change <= 1e-6 * momentum.length() {
                return None;
            }
            let momentum = axes * momentum;
            let turn = turned(axes, inertia, momentum, time) * axes.inverse();
            let (axis, angle) = turn.to_axis_angle();
            // Rapier turns it in equal parts, each by twice the arc tangent of half the spin.
            let speed = 2.0 * parts / time * libm::tan(angle / (2.0 * parts));
            Some(Spinning {
                body: handle,
                momentum,
                steady: axis * speed,
            })
        })
        .collect();
    for Spinning { body, steady, .. } in &spinning {
        let body = &mut world.bodies[*body];
        body.enable_gyroscopic_forces(false);
        body.set_angvel(narrow(*steady), false);
    }
    spinning
}

/// The axes and the inertia of a body around them.
fn inertia(body: &RigidBody) -> (DQuat, DVec3) {
    let own = &body.mass_properties().local_mprops;
    let turned = |q: &Rotation| DQuat::from_array(q.to_array().map(f64::from)).normalize();
    (
        turned(body.rotation()) * turned(&own.principal_inertia_local_frame),
        wide(own.principal_inertia()),
    )
}

/// Where the axes of a free body are after some time.
fn turned(mut axes: DQuat, inertia: DVec3, momentum: DVec3, time: f64) -> DQuat {
    // The change of a quaternion, by the spin that the momentum means for it.
    let change = |q: DQuat| {
        let q = q.normalize();
        let spin = q * ((q.inverse() * momentum) / inertia) * 0.5;
        DQuat::from_xyzw(spin.x, spin.y, spin.z, 0.0) * q
    };
    let fastest = momentum.length() / inertia.min_element();
    let steps = (fastest * time / TURN).ceil().clamp(1.0, 1000.0);
    let h = time / steps;
    for _ in 0..steps as u32 {
        // Runge and Kutta's method of the fourth order.
        let a = change(axes);
        let b = change(axes + a * (h / 2.0));
        let c = change(axes + b * (h / 2.0));
        let d = change(axes + c * h);
        axes = (axes + (a + b * 2.0 + c * 2.0 + d) * (h / 6.0)).normalize();
    }
    axes
}

fn wide(v: Vector) -> DVec3 {
    DVec3::from_array(v.to_array().map(f64::from))
}

fn narrow(v: DVec3) -> Vector {
    Vector::from_array(v.to_array().map(|x| x as f32))
}
