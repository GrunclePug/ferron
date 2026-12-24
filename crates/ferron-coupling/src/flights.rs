//! Bodies in the air.

use ferron_fluids::air::{Air, AirError, Form, Free, Motion, Shape};
use ferron_gpu::GpuContext;
use thiserror::Error;

use super::bodies::rapier::prelude::*;
use super::bodies::step;
use super::parts::{Kind, Part, take_apart};
use super::pushed::{Load, Others, coming, push};
use super::{D, bent, in_space, lean_now, masses, torque, torque_in_air};
use crate::steps::whole_steps;

/// Why bodies and air can't go on.
#[derive(Debug, Error)]
pub enum FlightError {
    /// The steps don't fit together.
    #[error("a step of the bodies takes {bodies} s, which isn't a few steps of the air of {air} s")]
    TimeStep {
        /// `dt` of the world.
        bodies: f32,
        /// The time step of the air.
        air: f32,
    },
    /// A body that isn't in the world.
    #[error("body number {0} is not in this world")]
    Body(usize),
    /// A body without colliders.
    #[error("the body has no colliders, so the air doesn't notice it")]
    NoShape,
    /// The air only knows balls, boxes, capsules, and what is made of them.
    #[error("the air doesn't know colliders like this one: {0}")]
    Shape(String),
    /// Something is wrong with the air.
    #[error(transparent)]
    Air(#[from] AirError),
}

/// A body in the air.
#[derive(Clone, Debug)]
struct Flight {
    body: RigidBodyHandle,
    /// Its volume, and where the middle of that is as seen from the body.
    volume: f32,
    middle: Vector,
    others: Others,
}

/// Bodies in the air that push each other around.
///
/// The air goes first. It finds its own motion together with the speeds of the bodies, as if they
/// were free, so bodies can be as light as they like. Then the bodies take the same step with
/// exactly the push that the air felt, and with everything that the air knows nothing about:
/// contacts, joints, and other bodies. What those do steadily, like a string that holds a balloon,
/// the air takes from the last step.
///
/// The air is kept in place by its own weight, and presses more from below than from above. [`Air`]
/// leaves both out, so this adds the lift that a body gets from it: the weight of the air in its
/// place. [`AirSettings::push`](ferron_fluids::air::AirSettings::push) should be left at zero, or it
/// would count twice.
#[derive(Clone, Debug, Default)]
pub struct Flights {
    flights: Vec<Flight>,
    parts: Vec<Part>,
    loads: Vec<Load>,
}

impl Flights {
    /// Nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Let a body fly, and return its number, which is also that in the air. The air has to be made
    /// for that many bodies.
    ///
    /// Its colliders have to be balls, boxes, capsules or compounds of these. Ones that are thinner
    /// than about two cells let air through. Bodies that the program moves are fine too.
    pub fn add(
        &mut self,
        world: &PhysicsWorld,
        body: RigidBodyHandle,
    ) -> Result<usize, FlightError> {
        let number = self.flights.len();
        let rigid = world.bodies.get(body).ok_or(FlightError::Body(number))?;
        let mut parts = vec![];
        let (mut volume, mut middle) = (0.0, Vector::ZERO);
        for collider in rigid.colliders().iter().map(|c| &world.colliders[*c]) {
            let place = collider.position_wrt_parent().copied().unwrap_or_default();
            take_apart(collider.shape(), place, number, &mut parts).map_err(FlightError::Shape)?;
            let air = collider.shape().mass_properties(1.0);
            volume += air.mass();
            middle += (place * air.local_com) * air.mass();
        }
        if parts.is_empty() {
            return Err(FlightError::NoShape);
        }
        self.parts.extend(parts);
        self.flights.push(Flight {
            body,
            volume,
            middle: middle / volume.max(f32::MIN_POSITIVE),
            others: Others::default(),
        });
        self.loads.push(Load::default());
        Ok(number)
    }

    /// The bodies, in the order of their numbers.
    pub fn bodies(&self) -> impl Iterator<Item = RigidBodyHandle> {
        self.flights.iter().map(|flight| flight.body)
    }

    /// What the air did to each body during the last step, without the lift from its weight.
    pub fn loads(&self) -> &[Load] {
        &self.loads
    }

    /// Where the parts are now.
    fn shapes(&self, world: &PhysicsWorld) -> Vec<Shape<D>> {
        self.parts
            .iter()
            .map(|part| {
                let body = &world.bodies[self.flights[part.body].body];
                let place = *body.position() * part.place;
                let form = match part.kind {
                    Kind::Ball { radius } => Form::Ball { radius },
                    Kind::Block { half, round } => Form::Block {
                        half: half.to_array().into(),
                        round,
                    },
                    Kind::Rod { half, radius } => Form::Capsule { half, radius },
                };
                Shape {
                    form,
                    place: place.translation.to_array().into(),
                    turn: in_space(&place.rotation).to_array(),
                    body: part.body as u32,
                }
            })
            .collect()
    }

    /// One step of the bodies, and as many of the air as fit in it. Waits for the GPU.
    ///
    /// Bodies should move by less than about a cell in it.
    pub fn step(
        &mut self,
        gpu: &GpuContext,
        world: &mut PhysicsWorld,
        air: &mut Air<D>,
    ) -> Result<(), FlightError> {
        let (time, part) = (world.integration_parameters.dt, air.settings().time_step);
        let steps = whole_steps(time, part).ok_or(FlightError::TimeStep {
            bodies: time,
            air: part,
        })?;
        let lift = -world.gravity * air.settings().density;
        let (mut motions, mut frees, mut lifts) = (vec![], vec![], vec![]);
        for (number, flight) in self.flights.iter().enumerate() {
            let body = world.bodies.get(flight.body);
            let body = body.ok_or(FlightError::Body(number))?;
            let middle = *body.position() * flight.middle - body.translation();
            let lift = Load {
                force: lift * flight.volume,
                torque: torque(middle, lift * flight.volume),
            };
            let going = coming(body, time);
            motions.push(Motion {
                velocity: going.force.to_array().into(),
                centre: body.center_of_mass().to_array().into(),
                spin: bent(going.torque).to_array(),
            });
            frees.push(flight.free(body, world.gravity, lift));
            lifts.push(lift);
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        air.set_free(gpu, &mut encoder, &frees);
        air.set_motions(gpu, &mut encoder, &motions);
        air.set_shapes(gpu, &mut encoder, &self.shapes(world));
        air.encode(&mut encoder, steps);
        gpu.queue.submit(Some(encoder.finish()));
        let forces = air.read_forces(gpu)?;

        let mut start = vec![];
        for (number, flight) in self.flights.iter().enumerate() {
            let body = &mut world.bodies[flight.body];
            let given = &forces[number];
            let force = Vector::from_slice(&given.force.to_array().map(|part| part as f32));
            let arm = body.center_of_mass() - body.translation();
            let load = Load {
                force,
                torque: torque_in_air(given.torque) + torque(arm, force),
            };
            self.loads[number] = load;
            let all = Load {
                force: load.force + lifts[number].force,
                torque: load.torque + lifts[number].torque,
            };
            start.push(push(body, world.gravity, all, time));
        }
        step(world);
        for (flight, started) in self.flights.iter_mut().zip(start) {
            let body = &mut world.bodies[flight.body];
            flight.others.look(body, started, time);
        }
        Ok(())
    }
}

impl Flight {
    fn free(&self, body: &RigidBody, gravity: Vector, lift: Load) -> Option<Free<D>> {
        if !body.is_dynamic() {
            return None;
        }
        let pull = self.others.pull(body, gravity, lift);
        Some(Free {
            inverse_mass: masses(body).effective_inv_mass.to_array().into(),
            inverse_inertia: lean_now(body),
            pull: pull.force.to_array().into(),
            twist: bent(pull.torque),
        })
    }
}
