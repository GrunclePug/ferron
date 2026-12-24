//! Bodies in sand, snow, mud and other matter.

use ferron_gpu::GpuContext;
use ferron_materials::{Body, Contact, Matter, MatterError, Moved, Obstacle, Shape};
use thiserror::Error;

use super::bodies::rapier::prelude::*;
use super::bodies::rapier::utils::CrossProduct as _;
use super::bodies::step;
use super::parts::{Kind, Part, take_apart};
use super::pushed::{Load, Others, coming, push};
use super::{D, bent, flat, in_space, lean_now, masses, torque, turn_by};
use crate::steps::whole_steps;

/// Why bodies and matter can't go on.
#[derive(Debug, Error)]
pub enum TreadError {
    /// The steps don't fit together.
    #[error(
        "a step of the bodies takes {bodies} s, which isn't a few steps of matter of {matter} s"
    )]
    TimeStep {
        /// `dt` of the world.
        bodies: f32,
        /// The time step of the matter.
        matter: f32,
    },
    /// A body that isn't in the world.
    #[error("body number {0} is not in this world")]
    Body(usize),
    /// A body without colliders.
    #[error("the body has no colliders, so matter doesn't notice it")]
    NoShape,
    /// Matter only knows balls, boxes, capsules, and what is made of them.
    #[error("matter doesn't know colliders like this one: {0}")]
    Shape(String),
    /// Something is wrong with the matter.
    #[error(transparent)]
    Matter(#[from] MatterError),
}

/// A body that touches matter.
#[derive(Clone, Debug)]
struct Tread {
    body: RigidBodyHandle,
    /// How many parts of others are before its own.
    first: usize,
    others: Others,
}

/// Bodies and matter that push each other around.
///
/// Matter goes first. It finds its own motion together with the speeds of the bodies, as if they
/// were free, so bodies can be as light as they like. Then the bodies take the same step with
/// exactly the push that the matter got back, and with everything that it knows nothing about:
/// contacts, joints, and other bodies. What those do steadily, like a load on a sledge, it takes
/// from the last step.
///
/// The box around the matter only holds the matter. Bodies need their own ground.
#[derive(Clone, Debug, Default)]
pub struct Treads {
    treads: Vec<Tread>,
    parts: Vec<Part>,
    /// The friction of each part.
    frictions: Vec<f32>,
    loads: Vec<Load>,
}

impl Treads {
    /// Nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Let matter notice a body, and return its number.
    ///
    /// Its colliders have to be balls, boxes, capsules or compounds of these, and all bodies
    /// together can have [`MAX_OBSTACLES`](ferron_materials::MAX_OBSTACLES) of them. Matter only
    /// notices parts that are at least about two cells thick. It slides on them with the friction
    /// of the collider. Bodies that the program moves are fine too.
    pub fn add(
        &mut self,
        world: &PhysicsWorld,
        body: RigidBodyHandle,
    ) -> Result<usize, TreadError> {
        let number = self.treads.len();
        let rigid = world.bodies.get(body).ok_or(TreadError::Body(number))?;
        let (mut parts, mut frictions) = (vec![], vec![]);
        for collider in rigid.colliders().iter().map(|c| &world.colliders[*c]) {
            let place = collider.position_wrt_parent().copied().unwrap_or_default();
            take_apart(collider.shape(), place, number, &mut parts).map_err(TreadError::Shape)?;
            frictions.resize(parts.len(), collider.friction());
        }
        if parts.is_empty() {
            return Err(TreadError::NoShape);
        }
        self.treads.push(Tread {
            body,
            first: self.parts.len(),
            others: Others::default(),
        });
        self.parts.extend(parts);
        self.frictions.extend(frictions);
        self.loads.push(Load::default());
        Ok(number)
    }

    /// The bodies, in the order of their numbers.
    pub fn bodies(&self) -> impl Iterator<Item = RigidBodyHandle> {
        self.treads.iter().map(|tread| tread.body)
    }

    /// What matter did to each body during the last step.
    pub fn loads(&self) -> &[Load] {
        &self.loads
    }

    /// Where the parts are now and how they are going to move.
    fn obstacles(&self, world: &PhysicsWorld, time: f32) -> Vec<Obstacle<D>> {
        let parts = self.parts.iter().zip(&self.frictions);
        parts
            .map(|(part, friction)| {
                let body = &world.bodies[self.treads[part.body].body];
                let place = *body.position() * part.place;
                let going = coming(body, time);
                let arm = place.translation - body.center_of_mass();
                let shape = match part.kind {
                    Kind::Ball { radius } => Shape::Ball { radius },
                    Kind::Block { half, .. } => Shape::Block {
                        half: half.to_array().into(),
                    },
                    Kind::Rod { half, radius } => Shape::Capsule {
                        radius,
                        half_length: half.max(f32::MIN_POSITIVE),
                    },
                };
                Obstacle {
                    shape,
                    place: place.translation.to_array().into(),
                    turn: in_space(&place.rotation),
                    velocity: (going.force + going.torque.gcross(arm)).to_array().into(),
                    spin: bent(going.torque),
                    contact: Contact::Slide {
                        friction: *friction,
                    },
                }
            })
            .collect()
    }

    /// The bodies that matter moves, and the numbers they have here.
    fn free(&self, world: &PhysicsWorld) -> (Vec<Body<D>>, Vec<usize>) {
        let ends = self.treads.iter().skip(1).map(|tread| tread.first);
        let ends = ends.chain([self.parts.len()]);
        let (mut bodies, mut numbers) = (vec![], vec![]);
        for (number, (tread, end)) in self.treads.iter().zip(ends).enumerate() {
            let body = &world.bodies[tread.body];
            if !body.is_dynamic() {
                continue;
            }
            let pull = tread.others.pull(body, world.gravity, Load::default());
            numbers.push(number);
            bodies.push(Body {
                parts: tread.first..end,
                centre: body.center_of_mass().to_array().into(),
                velocity: body.linvel().to_array().into(),
                spin: bent(body.angvel()),
                inverse_mass: masses(body).effective_inv_mass.to_array().into(),
                inverse_inertia: lean_now(body),
                pull: pull.force.to_array().into(),
                twist: bent(pull.torque),
            });
        }
        (bodies, numbers)
    }

    /// One step of the bodies, and as many of the matter as fit in it. Waits for the GPU.
    ///
    /// Bodies should move by less than about a cell in it.
    pub fn step(
        &mut self,
        gpu: &GpuContext,
        world: &mut PhysicsWorld,
        matter: &mut Matter<D>,
    ) -> Result<(), TreadError> {
        let (time, part) = (world.integration_parameters.dt, matter.settings().time_step);
        let steps = whole_steps(time, part).ok_or(TreadError::TimeStep {
            bodies: time,
            matter: part,
        })?;
        for (number, tread) in self.treads.iter().enumerate() {
            if !world.bodies.contains(tread.body) {
                return Err(TreadError::Body(number));
            }
        }
        let obstacles = self.obstacles(world, time);
        let (bodies, numbers) = self.free(world);
        matter.set_bodies(gpu, &obstacles, &bodies)?;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        matter.encode(gpu, &mut encoder, steps);
        gpu.queue.submit(Some(encoder.finish()));
        let moved = matter.read_bodies(gpu)?;

        self.loads.fill(Load::default());
        if numbers.len() < self.treads.len() {
            let pushes = matter.read_pushes(gpu)?.obstacles;
            for ((part, obstacle), given) in self.parts.iter().zip(&obstacles).zip(&pushes) {
                let body = &world.bodies[self.treads[part.body].body];
                let place = Vector::from_slice(&obstacle.place.to_array());
                let load = load(given, place - body.translation());
                self.loads[part.body].force += load.force;
                self.loads[part.body].torque += load.torque;
            }
        }
        let mut start = vec![];
        for (number, moved) in numbers.iter().zip(&moved) {
            let body = &mut world.bodies[self.treads[*number].body];
            let load = load(&moved.push, body.center_of_mass() - body.translation());
            self.loads[*number] = load;
            let small = world.integration_parameters.num_solver_iterations;
            follow(
                body,
                moved,
                time,
                small + body.additional_solver_iterations(),
            );
            start.push(push(body, world.gravity, load, time));
        }
        step(world);
        for (number, started) in numbers.iter().zip(start) {
            let tread = &mut self.treads[*number];
            let body = &mut world.bodies[tread.body];
            tread.others.look(body, started, time);
        }
        Ok(())
    }
}

/// The same for Rapier, with the torque around what is at `-arm`.
fn load(push: &ferron_materials::Push, arm: Vector) -> Load {
    let force = Vector::from_slice(&push.force.to_array()[..Vector::ZERO.to_array().len()]);
    Load {
        force,
        torque: flat(push.torque) + torque(arm, force),
    }
}

/// Matter pushes harder at some times than at others, which matters for where a body is after a
/// long step. Rapier gets the same push all the time. So the body starts it as far from where it is
/// as takes it to the right place in the end.
fn follow(body: &mut RigidBody, moved: &Moved<D>, time: f32, small_steps: usize) {
    // Rapier takes a few small steps, and makes the body faster in each before it moves it.
    let small_steps = small_steps.max(1) as f32;
    let late = time * (small_steps + 1.0) / (2.0 * small_steps);
    let early = time - late;
    let middle = body.center_of_mass();
    let speed = Vector::from_slice(&moved.velocity.to_array());
    let there = Vector::from_slice(&moved.centre.to_array());
    let way = there - middle - body.linvel() * early - speed * late;
    let angle = flat(moved.turned) - body.angvel() * early - flat(moved.spin) * late;
    let turn = turn_by(angle);
    let arm = body.translation() - middle;
    let place = Pose::from_parts(middle + way + turn * arm, turn * *body.rotation());
    body.set_position(place, true);
}
