//! Bodies in a liquid.

use ferron_fluids::liquid::{Free, Liquid, LiquidError, Motion};
use ferron_gpu::{GpuContext, GpuError};
use thiserror::Error;

use super::bodies::rapier::prelude::*;
use super::bodies::step;
use super::pushed::{Load, Others, push};
use super::{D, bent, lean, masses, to_liquid, torque_of, turned};
use crate::steps::whole_steps;

/// Why bodies and a liquid can't go on.
#[derive(Debug, Error)]
pub enum FloatError {
    /// The steps don't fit together.
    #[error(
        "a step of the bodies takes {bodies} s, which isn't a few steps of the liquid of {liquid} s"
    )]
    TimeStep {
        /// `dt` of the world.
        bodies: f32,
        /// The time step of the liquid.
        liquid: f32,
    },
    /// A body that isn't in the world any more.
    #[error("body number {0} is not in this world")]
    Body(usize),
    /// Something is wrong with the solids or their motion.
    #[error(transparent)]
    Liquid(#[from] LiquidError),
    /// The device failed.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// A body that is one of the solids in a liquid.
#[derive(Clone, Debug)]
struct Float {
    body: RigidBodyHandle,
    solid: usize,
    others: Others,
}

/// Bodies in a liquid that push each other around.
///
/// The liquid goes first. It finds its pressure together with the speeds of the bodies, as if they
/// were free, so bodies can be as light as they like. Then the bodies take the same step with
/// exactly the push that the liquid felt, and with everything that the liquid knows nothing about:
/// contacts, joints, and other bodies. What those do steadily, like a load on a raft, the liquid
/// takes from the last step.
#[derive(Clone, Debug, Default)]
pub struct Floats {
    floats: Vec<Float>,
    loads: Vec<Load>,
}

impl Floats {
    /// Nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Let a body be one of the solids in the liquid, and return its number here. The samples of
    /// the solid are seen from the origin of the body, and cover its surface.
    ///
    /// Bodies that the program moves are fine too: they push the liquid, and nothing pushes them.
    pub fn add(&mut self, body: RigidBodyHandle, solid: usize) -> usize {
        self.floats.push(Float {
            body,
            solid,
            others: Others::default(),
        });
        self.loads.push(Load::default());
        self.floats.len() - 1
    }

    /// The bodies, in the order of their numbers.
    pub fn bodies(&self) -> impl Iterator<Item = RigidBodyHandle> {
        self.floats.iter().map(|float| float.body)
    }

    /// What the liquid did to each body during the last step, in the order of their numbers.
    pub fn loads(&self) -> &[Load] {
        &self.loads
    }

    /// One step of the bodies, and as many of the liquid as fit in it. Waits for the GPU.
    ///
    /// One step of the liquid for each is best when bodies touch each other.
    pub fn step(
        &mut self,
        gpu: &GpuContext,
        world: &mut PhysicsWorld,
        liquid: &mut Liquid<D>,
    ) -> Result<(), FloatError> {
        let (time, part) = (world.integration_parameters.dt, liquid.settings().time_step);
        let steps = whole_steps(time, part).ok_or(FloatError::TimeStep {
            bodies: time,
            liquid: part,
        })?;
        for (number, float) in self.floats.iter().enumerate() {
            let body = world
                .bodies
                .get(float.body)
                .ok_or(FloatError::Body(number))?;
            liquid.set_motion(float.solid, coming(body, time))?;
            liquid.set_free(float.solid, float.free(body, world.gravity))?;
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        liquid.encode(gpu, &mut encoder, steps);
        gpu.queue.submit(Some(encoder.finish()));
        let loads = liquid.read_loads(gpu)?;

        let mut start = vec![];
        for (float, load) in self.floats.iter().zip(&mut self.loads) {
            let given = loads[float.solid];
            *load = Load {
                force: Vector::from_slice(&given.impulse.to_array()) / time,
                torque: torque_of(given.turning) / time,
            };
            let body = &mut world.bodies[float.body];
            start.push(push(body, world.gravity, *load, time));
        }
        step(world);
        for (float, started) in self.floats.iter_mut().zip(start) {
            let body = &mut world.bodies[float.body];
            float.others.look(body, started, time);
        }
        Ok(())
    }
}

impl Float {
    fn free(&self, body: &RigidBody, gravity: Vector) -> Option<Free<D>> {
        if !body.is_dynamic() {
            return None;
        }
        let pull = self.others.pull(body, gravity, Load::default());
        let middle = body.mass_properties().local_mprops.local_com;
        Some(Free {
            inverse_mass: masses(body).effective_inv_mass.to_array().into(),
            inverse_inertia: lean(body),
            middle: middle.to_array().into(),
            pull: pull.force.to_array().into(),
            twist: bent(pull.torque),
        })
    }
}

/// How a body is going to move during the next step, if the liquid doesn't change that.
fn coming(body: &RigidBody, time: f32) -> Motion<D> {
    let (from, to) = (body.position(), body.next_position());
    let (velocity, spin) = if body.body_type() == RigidBodyType::KinematicPositionBased {
        let way = to.translation - from.translation;
        (way / time, turned(&from.rotation, &to.rotation) / time)
    } else {
        (body.velocity_at_point(from.translation), body.angvel())
    };
    to_liquid(from, velocity, spin)
}
