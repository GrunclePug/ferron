//! What the scenes in 2D and in 3D have in common. Each of the two modules has its own copy, with
//! the vectors of its own Rapier.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use ferron_core::glam::Vec3;
use ferron_view::solids::{Mesh, Solid};

use super::rapier::prelude::*;
use super::{AXES, form, look, mesh, meshes, narrow, pick, quaternion, skin, step, wide};
use crate::studio::bodies::{Drawing, GREY, HIDDEN, Preset, Space};
use crate::studio::simulation::Scene;
use crate::studio::view::Hand;

/// Most balls that were thrown and are still there.
const THROWN: usize = 60;

/// How hard a hand pulls: a spring that would swing this often in a second.
const GRIP: f32 = 4.0;

/// More threads than this make a step slower, see `docs/benchmarks.md`. Things move the same way
/// with any number of them.
const THREADS: usize = 8;

/// A scene while it runs.
pub struct Stage {
    world: PhysicsWorld,
    /// The meshes that fit things of every size, then those of shapes that need their own.
    meshes: Vec<Mesh>,
    /// Which mesh belongs to a shape. The shapes are kept, so that the address of one that is
    /// gone can't come back as another.
    own: BTreeMap<*const (), (usize, SharedShape)>,
    /// Where bodies and the particles of soft bodies were before the last step.
    before: Vec<Pose>,
    soft_before: Vec<Vec<Vector>>,
    held: Option<Held>,
    thrown: VecDeque<RigidBodyHandle>,
}

/// Something that a hand holds.
struct Held {
    /// What follows the pointer.
    hand: RigidBodyHandle,
    what: Holds,
}

enum Holds {
    Rigid(RigidBodyHandle),
    /// Some of its particles.
    Soft(SoftBodyHandle, Vec<usize>),
}

/// A linear sRGB colour to keep in the `user_data` of a body.
pub fn paint([r, g, b]: [f32; 3]) -> u128 {
    [r, g, b]
        .iter()
        .fold(1, |all, x| all << 32 | u128::from(x.to_bits()))
}

fn painted(data: u128) -> [f32; 3] {
    if data == 0 {
        return GREY;
    }
    [64, 32, 0].map(|shift| f32::from_bits((data >> shift) as u32))
}

impl Stage {
    fn remember(&mut self) {
        self.before.clear();
        for (handle, body) in self.world.bodies.iter() {
            let (index, _) = handle.into_raw_parts();
            let index = index as usize;
            if self.before.len() <= index {
                self.before.resize(index + 1, *body.position());
            }
            self.before[index] = *body.position();
        }
        self.soft_before.clear();
        self.soft_before.extend(
            self.world
                .soft_bodies()
                .map(|(_, soft)| soft.particle_positions().collect()),
        );
    }

    /// Where a body is `part` of the way through the last step.
    fn between(&self, handle: RigidBodyHandle, body: &RigidBody, part: f32) -> Pose {
        let (index, _) = handle.into_raw_parts();
        match self.before.get(index as usize) {
            Some(before) if body.is_moving() => before.lerp(body.position(), part),
            _ => *body.position(),
        }
    }
}

impl Space for Stage {
    type World = PhysicsWorld;

    const SCENES: &'static [Scene] = super::SCENES;
    const PRESETS: &'static [Preset<Self>] = super::PRESETS;

    fn build(build: impl FnOnce(&mut PhysicsWorld)) -> Self {
        let mut world = PhysicsWorld::new();
        let threads = std::thread::available_parallelism().map_or(1, |all| all.get().min(THREADS));
        if let Err(error) = world.configure_thread_pool(threads) {
            log::warn!("Bodies share the threads of the whole program: {error}");
        }
        build(&mut world);
        let mut stage = Self {
            world,
            meshes: meshes(),
            own: BTreeMap::new(),
            before: vec![],
            soft_before: vec![],
            held: None,
            thrown: VecDeque::new(),
        };
        stage.remember();
        stage
    }

    fn meshes(&self) -> &[Mesh] {
        &self.meshes
    }

    fn step(&mut self, dt: f32) {
        self.remember();
        self.world.integration_parameters.dt = dt;
        step(&mut self.world);
    }

    fn set_gravity(&mut self, gravity: f32) {
        self.world.gravity = Vector::Y * -gravity;
        self.world.wake_up_all(true);
    }

    fn set_surface(&mut self, friction: f32, bounciness: f32) {
        for (_, collider) in self.world.all_colliders_mut() {
            collider.set_friction(friction);
            collider.set_restitution(bounciness);
        }
    }

    fn energy(&self) -> [f32; 2] {
        let totals = super::Totals::of(&self.world);
        [totals.kinetic_energy, totals.potential_energy]
    }

    fn count(&self) -> [usize; 2] {
        let movable = |body: &&RigidBody| body.is_dynamic();
        let all = self.world.bodies.iter().map(|(_, body)| body);
        let awake = self.world.active_bodies().map(|(_, body)| body);
        [all.filter(movable).count(), awake.filter(movable).count()]
    }

    fn grab(&mut self, hand: Hand) -> Option<Vec3> {
        self.release();
        let (collider, at) = pick(&self.world, hand)?;
        let anchor = RigidBodyBuilder::kinematic_position_based().translation(at);
        let hand = self.world.insert_body(anchor);
        let collider = &self.world.colliders[collider];
        let what = if let Some(mesh) = collider.deformable_mesh_ref() {
            Holds::Soft(mesh.body, self.hold_soft(mesh.body, hand, at)?)
        } else {
            let body = collider.parent()?;
            self.hold_rigid(body, hand, at);
            Holds::Rigid(body)
        };
        self.held = Some(Held { hand, what });
        Some(wide(at))
    }

    fn pull(&mut self, to: Vec3) {
        if let Some(Held { hand, what }) = &self.held {
            self.world.bodies[*hand].set_next_kinematic_translation(narrow(to));
            match what {
                Holds::Rigid(body) => self.world.wake_up(*body, true),
                Holds::Soft(body, _) => {
                    if let Some(body) = self.world.soft_bodies.get_mut(*body) {
                        body.wake_up();
                    }
                }
            }
        }
    }

    fn release(&mut self) {
        if let Some(Held { hand, what }) = self.held.take() {
            if let Holds::Soft(body, particles) = what
                && let Some(body) = self.world.soft_bodies.get_mut(body)
            {
                for particle in particles {
                    body.detach_particle(particle);
                }
            }
            self.world.remove_body(hand);
        }
    }

    fn throw(&mut self, from: Vec3, velocity: Vec3, radius: f32, surface: [f32; 2]) {
        if self.thrown.len() == THROWN
            && let Some(oldest) = self.thrown.pop_front()
        {
            if let Some(held) = &self.held
                && matches!(held.what, Holds::Rigid(body) if body == oldest)
            {
                self.release();
            }
            self.world.remove_body(oldest);
        }
        let [friction, bounciness] = surface;
        let ball = RigidBodyBuilder::dynamic()
            .translation(narrow(from))
            .linvel(narrow(velocity))
            .ccd_enabled(true)
            .user_data(paint([0.7, 0.71, 0.75]));
        let shape = ColliderBuilder::ball(radius)
            .density(4.0)
            .friction(friction)
            .restitution(bounciness);
        let (ball, _) = self.world.insert(ball, shape);
        self.thrown.push_back(ball);
        self.remember();
    }

    fn draw(&mut self, part: f32, dim_sleeping: bool) -> Drawing {
        let mut solids: Vec<Vec<Solid>> = vec![];
        let mut looks = vec![];
        for (_, collider) in self.world.colliders.iter() {
            if collider.user_data == HIDDEN || collider.deformable_mesh_ref().is_some() {
                continue;
            }
            let (mut pose, mut colour) = (*collider.position(), GREY);
            if let Some(parent) = collider.parent() {
                let body = &self.world.bodies[parent];
                pose = self.between(parent, body, part);
                if let Some(own) = collider.position_wrt_parent() {
                    pose *= *own;
                }
                colour = painted(body.user_data);
                if dim_sleeping && body.is_sleeping() {
                    colour = colour.map(|x| x * 0.3);
                }
            }
            if collider.user_data != 0 {
                colour = painted(collider.user_data);
            }
            look(collider.shared_shape(), Pose::IDENTITY, &mut looks);
            for (shape, look) in looks.drain(..) {
                let form = form(&shape).unwrap_or_else(|| {
                    let address = Arc::as_ptr(&shape.0).cast();
                    let (form, _) = self.own.entry(address).or_insert_with(|| {
                        self.meshes.push(mesh(&shape));
                        (self.meshes.len() - 1, shape)
                    });
                    *form
                });
                if solids.len() <= form {
                    solids.resize(form + 1, vec![]);
                }
                let pose = pose * look.own;
                solids[form].push(Solid {
                    position: wide(pose.translation).to_array(),
                    radius: look.radius,
                    rotation: quaternion(pose.rotation),
                    half: look.half,
                    border: look.border,
                    colour,
                    _pad: 0.0,
                });
            }
        }
        let soft = self.world.soft_bodies().zip(&self.soft_before);
        let soft = soft.map(|((_, soft), before)| {
            let now = soft.particle_positions().zip(before);
            let places: Vec<_> = now.map(|(now, before)| before.lerp(now, part)).collect();
            (skin(soft, &places), painted(soft.user_data))
        });
        Drawing {
            solids,
            soft: soft.collect(),
        }
    }

    fn digest(&self) -> u64 {
        let mut digest = 0xcbf2_9ce4_8422_2325;
        let mut count = |values: &[f32]| {
            for value in values {
                digest = (digest ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3);
            }
        };
        for (_, body) in self.world.bodies.iter() {
            count(&body.translation().to_array());
            count(&quaternion(*body.rotation()));
            count(&body.linvel().to_array());
        }
        for (_, body) in self.world.soft_bodies() {
            for at in body.particle_positions() {
                count(&at.to_array());
            }
        }
        digest
    }
}

impl Stage {
    /// Tie a body to a hand with a spring, which works on every mass in the same way.
    fn hold_rigid(&mut self, body: RigidBodyHandle, hand: RigidBodyHandle, at: Vector) {
        let holds = &self.world.bodies[body];
        let mass = holds.mass();
        let own = holds.position().inverse_transform_point(at);
        let speed = GRIP * std::f32::consts::TAU;
        let mut joint = GenericJointBuilder::new(JointAxesMask::empty()).local_anchor2(own);
        let (straight, around) = AXES;
        for axis in straight {
            joint = joint
                .motor_model(*axis, MotorModel::AccelerationBased)
                .motor_position(*axis, 0.0, speed * speed, 2.0 * speed)
                .motor_max_force(*axis, 1000.0 * mass);
        }
        for axis in around {
            joint = joint
                .motor_model(*axis, MotorModel::AccelerationBased)
                .motor_velocity(*axis, 0.0, 4.0);
        }
        self.world.insert_impulse_joint(hand, body, joint);
    }

    /// Tie the nearest particles of a soft body to a hand.
    fn hold_soft(
        &mut self,
        body: SoftBodyHandle,
        hand: RigidBodyHandle,
        at: Vector,
    ) -> Option<Vec<usize>> {
        let body = self.world.soft_bodies.get_mut(body)?;
        let mut near: Vec<_> = body
            .particle_positions()
            .map(|place| (place - at).length_squared())
            .enumerate()
            .collect();
        near.sort_by(|a, b| a.1.total_cmp(&b.1));
        let near: Vec<_> = near.into_iter().take(4).map(|(i, _)| i).collect();
        for particle in &near {
            body.attach_particle(*particle, hand, &self.world.bodies);
        }
        Some(near)
    }
}
