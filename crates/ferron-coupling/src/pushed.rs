//! Bodies that something else pushes, apart from other bodies.

use super::bodies::rapier::prelude::*;
#[cfg(any(feature = "air", feature = "materials"))]
use super::turned;
use super::{lasting_spin, masses, torque};

/// What something does to a body.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Load {
    /// The force, on average over a step.
    pub force: Vector,
    /// The torque around the origin of the body.
    pub torque: AngVector,
}

/// What other bodies do to a body, which only its engine knows. It is how much faster they make it
/// per second, so a torque is a spin here.
///
/// The solver on the other side goes first and has to know all that acts on the body. What lasts,
/// like a load on a raft, it can take from the last step.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Others {
    last: Load,
    /// The part of `last` that was there in the step before, too.
    steady: Load,
}

/// A body that is about to take its step.
pub(super) struct Started {
    /// The force and torque that the program has set.
    set: Load,
    /// The velocity and spin that it will have if there are no other bodies.
    alone: Load,
}

impl Others {
    /// How much faster a body gets per second without the solver that asks. `also` is a load that
    /// neither knows about.
    pub(super) fn pull(&self, body: &RigidBody, gravity: Vector, also: Load) -> Load {
        let known = known(body, gravity);
        let also = sped(body, also);
        Load {
            force: known.force + also.force + self.steady.force,
            torque: known.torque + also.torque + self.steady.torque,
        }
    }
}

/// Give a body its load for the next step, on top of all that the program has set.
pub(super) fn push(body: &mut RigidBody, gravity: Vector, load: Load, time: f32) -> Started {
    let set = Load {
        force: body.user_force(),
        torque: body.user_torque(),
    };
    let (known, faster) = (known(body, gravity), sped(body, load));
    let alone = Load {
        force: body.linvel() + (known.force + faster.force) * time,
        torque: body.angvel() + (known.torque + faster.torque) * time,
    };
    let arm = body.center_of_mass() - body.translation();
    body.add_force(load.force, true);
    body.add_torque(load.torque - torque(arm, load.force), true);
    // Rapier stops what hardly moves for a while, but water and air never let go. The step adds
    // `time` to this, and with units of a grid that alone can be long enough.
    body.wake_up(true);
    body.activation_mut().time_since_can_sleep = -time;
    Started { set, alone }
}

impl Others {
    /// Find out what the other bodies did in the step that is over.
    pub(super) fn look(&mut self, body: &mut RigidBody, started: Started, time: f32) {
        body.reset_forces(false);
        body.reset_torques(false);
        body.add_force(started.set.force, false);
        body.add_torque(started.set.torque, false);
        let now = Load {
            force: (body.linvel() - started.alone.force) / time,
            torque: (body.angvel() - started.alone.torque) / time,
        };
        // Something that only lasts for a moment, like a bump, is over in the next step.
        self.steady = Load {
            force: lasting(now.force, self.last.force),
            torque: lasting_spin(now.torque, self.last.torque),
        };
        self.last = now;
    }
}

/// How fast the centre of mass of a body is going to move and turn during the next step, if nothing
/// changes that.
#[cfg(any(feature = "air", feature = "materials"))]
pub(super) fn coming(body: &RigidBody, time: f32) -> Load {
    if body.body_type() != RigidBodyType::KinematicPositionBased {
        return Load {
            force: body.linvel(),
            torque: body.angvel(),
        };
    }
    let (from, to) = (body.position(), body.next_position());
    let middle = body.local_center_of_mass();
    let way = *to * middle - *from * middle;
    Load {
        force: way / time,
        torque: turned(&from.rotation, &to.rotation) / time,
    }
}

/// How much faster a load makes a body, per second.
fn sped(body: &RigidBody, load: Load) -> Load {
    let mass = masses(body);
    let arm = body.center_of_mass() - body.translation();
    Load {
        force: load.force * mass.effective_inv_mass,
        torque: mass.effective_world_inv_inertia * (load.torque - torque(arm, load.force)),
    }
}

/// How much faster gravity and the forces that the program set make a body, per second.
fn known(body: &RigidBody, gravity: Vector) -> Load {
    let mass = masses(body);
    // Without the axes along which it can't move.
    let falling = gravity * body.gravity_scale() * mass.effective_inv_mass * body.mass();
    Load {
        force: body.user_force() * mass.effective_inv_mass + falling,
        torque: mass.effective_world_inv_inertia * body.user_torque(),
    }
}

/// The shorter one if both go about the same way, and nothing if not.
pub(super) fn lasting(a: Vector, b: Vector) -> Vector {
    if a.dot(b) <= 0.0 {
        Vector::ZERO
    } else if a.length_squared() < b.length_squared() {
        a
    } else {
        b
    }
}
