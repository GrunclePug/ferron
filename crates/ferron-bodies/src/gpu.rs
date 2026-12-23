//! Rigid bodies on the GPU, with [Nexus](https://github.com/dimforge/nexus).
//!
//! It takes over a world of Rapier, and gives the bodies back when asked. Worth it from about
//! 10,000 bodies that touch each other in 3D, or 30,000 in 2D. With fewer, Rapier is faster on a
//! good processor.

use std::sync::Arc;

use ferron_gpu::{GpuContext, GpuError, read_mapped, wgpu};
use khal::backend::{GpuBackend, GpuBuffer, WebGpu};

use super::nexus::math::Pose;
use super::nexus::pipeline::{RbdCapacities, RbdPipeline, RbdResizePolicy, RbdState};
use super::nexus::shaders::dynamics::contact_tiles::TILE_LEN;
use super::nexus::shaders::dynamics::coulomb_tiles::CoulombTile;
use super::nexus::shaders::dynamics::{RbdSimParams, Velocity};
use super::rapier::parry::shape::TypedShape;
use super::rapier::prelude::*;
use super::{also_has_shape, free_inertia, own_parameters};
use crate::free_spin::FreeSpin;

/// Why a world can't be on the GPU, or can't stay there.
#[derive(Debug, thiserror::Error)]
pub enum GpuBodiesError {
    /// The world has something that Nexus would leave out without saying so.
    #[error("the GPU can't simulate {0}")]
    Unsupported(String),
    /// There was no room for all pairs of things that are close to each other. Those that were
    /// left out went through each other, so the bodies are wrong from then on. The world still has
    /// what was read last, to go on from there with new [`GpuBodies`] and more room.
    #[error("{found} pairs of things are close to each other, with room for {room}")]
    TooManyPairs { found: u32, room: u32 },
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("Nexus: {0}")]
    Nexus(String),
}

impl GpuBodiesError {
    fn nexus(error: impl std::fmt::Display) -> Self {
        Self::Nexus(error.to_string())
    }
}

/// How much there is room for. It never grows, because that would happen at a random time and
/// change how things move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    /// Pairs of colliders that are close to each other. A pile has up to eight or so for each.
    pub pairs: u32,
}

/// Contacts are solved in groups that share no body, and those that fit in none of this many
/// groups would be left out. No contact needs more: Nexus splits a body with more than 32 contacts
/// into parts, so there are at most 62 others on the two bodies of a contact.
const GROUPS: u32 = 63;

impl Room {
    /// Enough if everything in a world falls on one pile.
    pub fn for_pile(world: &PhysicsWorld) -> Self {
        let parts = |collider: &Collider| match collider.shape().as_compound() {
            Some(compound) => compound.shapes().len(),
            None => 1,
        };
        let colliders: usize = world.colliders.iter().map(|(_, own)| parts(own)).sum();
        let colliders = u32::try_from(colliders).unwrap_or(u32::MAX);
        Self {
            pairs: colliders.saturating_mul(8).max(4096),
        }
    }
}

/// What a device has to be created with for this much room.
pub fn required_limits(room: Room) -> wgpu::Limits {
    let usual = wgpu::Limits::default();
    // The contacts, of which there may be two groups for each pair. Nexus keeps the space of this
    // many pairs free.
    let tiles = (u64::from(room.pairs) + TILE_LEN as u64).div_ceil(TILE_LEN as u64 / 2);
    let largest = tiles * size_of::<CoulombTile>() as u64;
    wgpu::Limits {
        max_storage_buffer_binding_size: usual.max_storage_buffer_binding_size.max(largest),
        max_buffer_size: usual.max_buffer_size.max(largest),
        ..usual
    }
}

/// The programs of Nexus, for any number of worlds on one device.
pub struct Programs {
    backend: GpuBackend,
    pipeline: RbdPipeline,
}

impl Programs {
    /// Build them. A graphics driver can take 15 seconds for that the first time, so a program with
    /// a window should do it in a thread of its own.
    pub fn new(gpu: &GpuContext) -> Result<Self, GpuBodiesError> {
        let backend = GpuBackend::WebGpu(WebGpu::from_device(
            gpu.instance.clone(),
            gpu.adapter.clone(),
            gpu.device.clone(),
            gpu.queue.clone(),
        ));
        let pipeline = RbdPipeline::new(&backend).map_err(GpuBodiesError::nexus)?;
        Ok(Self { backend, pipeline })
    }
}

/// The bodies of a world, on the GPU.
///
/// Two runs of the same scene give the same bytes on the same adapter and driver.
pub struct GpuBodies {
    programs: Arc<Programs>,
    state: RbdState,
    slots: Arc<[RigidBodyHandle]>,
    room: Room,
    highest: Highest,
    /// Only in 3D.
    spin: Option<FreeSpin>,
    time_step: f32,
}

impl GpuBodies {
    /// Copy the bodies, colliders and joints of a world to the GPU. After a change to the world,
    /// do that again.
    ///
    /// Fails if the device doesn't meet [`required_limits`], or if the world has something that
    /// only Rapier can do:
    ///
    /// * soft bodies, multibodies, kinematic bodies and sensors
    /// * bodies with damping, locked axes, a scale for gravity, a dominance group, a force that
    ///   stays, continuous collision detection or extra solver iterations
    /// * colliders that bounce, or that have a skin, solver groups, hooks, or a shape other than a
    ///   ball, box, capsule, cylinder, cone, convex hull, or a compound of these
    /// * joints with a softness of their own, or between bodies that don't touch each other
    /// * anything that is switched off
    ///
    /// Bodies never fall asleep on the GPU, and there are no events.
    pub fn new(
        gpu: &GpuContext,
        programs: &Arc<Programs>,
        world: &PhysicsWorld,
        room: Room,
    ) -> Result<Self, GpuBodiesError> {
        let backend = &programs.backend;
        gpu.require_limits(&required_limits(room))?;
        if let Some(what) = unsupported(world) {
            return Err(GpuBodiesError::Unsupported(what));
        }
        let settings = &world.integration_parameters;
        let mut bodies = world.bodies.clone();
        for (_, body) in bodies.iter_mut() {
            body.recompute_mass_properties_from_colliders(&world.colliders);
        }
        // Nexus counts bodies when it first sees one of their colliders, and `colliders` has them
        // in the same order as this.
        let slots = bodies.iter().map(|(handle, _)| handle).collect();
        let colliders = colliders(world);
        let mut state = RbdState::from_rapier(
            backend,
            &[(
                &bodies,
                &colliders,
                &world.impulse_joints,
                &world.multibody_joints,
                &parameters(settings),
            )],
            RbdCapacities {
                batches: 1,
                body_capacity: colliders.len() as u32,
                collisions_capacity: room.pairs,
                collisions_resize_policy: RbdResizePolicy::Fixed,
                solver_colors: GROUPS,
                solver_colors_resize_policy: RbdResizePolicy::Fixed,
                ..Default::default()
            },
        );
        state.set_deterministic(backend, true);
        state.set_gravity(backend, wide(world.gravity));

        let highest = Highest::new(gpu, buffer(state.collision_pairs_len_gpu().buffer()));
        let inertia: Option<Vec<_>> = bodies.iter().map(|(_, body)| free_inertia(body)).collect();
        let spin = inertia.map(|inertia| {
            let poses = buffer(state.body_poses().buffer());
            let velocities = buffer(state.vels().buffer());
            FreeSpin::new(
                gpu,
                &inertia,
                settings.num_solver_iterations,
                poses,
                velocities,
            )
        });
        Ok(Self {
            programs: programs.clone(),
            state,
            slots,
            room,
            highest,
            spin,
            time_step: settings.dt,
        })
    }

    /// Submit one step, as long as the `dt` of the world was.
    pub fn step(&mut self, gpu: &GpuContext) -> Result<(), GpuBodiesError> {
        if let Some(spin) = &self.spin {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            spin.before(gpu, &mut encoder, self.time_step);
            gpu.queue.submit(Some(encoder.finish()));
        }
        let Programs { backend, pipeline } = &*self.programs;
        pipeline
            .step(backend, &mut self.state, None)
            .map_err(GpuBodiesError::nexus)?;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        if let Some(spin) = &self.spin {
            spin.after(&mut encoder);
        }
        self.highest.update(&mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// How long the steps are from now on.
    pub fn set_time_step(&mut self, dt: f32) {
        if dt != self.time_step {
            let small_steps = self.state.num_solver_iterations();
            let backend = &self.programs.backend;
            self.state.set_timestep(backend, dt, small_steps);
            self.time_step = dt;
        }
    }

    pub fn set_gravity(&mut self, gravity: Vector) {
        let backend = &self.programs.backend;
        self.state.set_gravity(backend, wide(gravity));
    }

    /// Which body is where in the buffers.
    pub fn slots(&self) -> &[RigidBodyHandle] {
        &self.slots
    }

    /// Where the bodies are. In 2D the cosine and sine of the angle, then the place. In 3D the
    /// rotation as a quaternion with its real part last, then the place and an unused number.
    pub fn poses(&self) -> &wgpu::Buffer {
        buffer(self.state.body_poses().buffer())
    }

    /// How the bodies move. In 2D the velocity and the speed of turning, then an unused number.
    /// In 3D the velocity and the angular velocity, each with an unused number after it.
    pub fn velocities(&self) -> &wgpu::Buffer {
        buffer(self.state.vels().buffer())
    }

    /// Record a change of how one body moves.
    pub fn record_velocity(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        body: RigidBodyHandle,
        velocity: &RigidBodyVelocity<f32>,
    ) {
        if let Some(slot) = self.slots().iter().position(|own| *own == body) {
            let new = Velocity::new(velocity.linvel, velocity.angvel);
            gpu.record_write_at(encoder, self.velocities(), slot, &[new]);
        }
    }

    /// Submit a copy of where the bodies are now, to read it after more steps or while the GPU
    /// takes them.
    pub fn snapshot(&self, gpu: &GpuContext) -> Snapshot {
        let count = self.slots.len() as u64;
        let parts = [
            (&self.highest.value, 4),
            (self.poses(), count * size_of::<Pose>() as u64),
            (self.velocities(), count * size_of::<Velocity>() as u64),
        ];
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snapshot"),
            size: parts.iter().map(|(_, size)| size).sum(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut start = 0;
        for (from, size) in parts {
            encoder.copy_buffer_to_buffer(from, 0, &staging, start, size);
            start += size;
        }
        gpu.queue.submit(Some(encoder.finish()));
        Snapshot {
            staging,
            slots: self.slots.clone(),
            room: self.room,
        }
    }

    /// Wait for the GPU and put where the bodies are, and how they move, into the world that
    /// they came from. The same as [`GpuBodies::snapshot`] and [`Snapshot::read`].
    pub fn read_back(
        &self,
        gpu: &GpuContext,
        world: &mut PhysicsWorld,
    ) -> Result<(), GpuBodiesError> {
        self.snapshot(gpu).read(gpu, world)
    }
}

/// Where bodies were at some moment, on the way from the GPU.
pub struct Snapshot {
    /// The highest number of pairs, then all poses, then all velocities.
    staging: wgpu::Buffer,
    slots: Arc<[RigidBodyHandle]>,
    room: Room,
}

impl Snapshot {
    /// Wait for the GPU and put where the bodies were, and how they moved, into the world that
    /// they came from. Bodies that aren't there any more are skipped.
    ///
    /// Fails if there wasn't enough [`Room`] in any step before the snapshot.
    pub fn read(self, gpu: &GpuContext, world: &mut PhysicsWorld) -> Result<(), GpuBodiesError> {
        let words: Vec<u32> = read_mapped(gpu, &self.staging)?;
        let (found, room) = (words[0], self.room.pairs);
        if found > room {
            return Err(GpuBodiesError::TooManyPairs { found, room });
        }
        let (poses, velocities) = words[1..].split_at(self.slots.len() * size_of::<Pose>() / 4);
        let poses: Vec<Pose> = bytemuck::pod_collect_to_vec(poses);
        let velocities: Vec<Velocity> = bytemuck::pod_collect_to_vec(velocities);
        for ((handle, pose), moving) in self.slots.iter().zip(poses).zip(velocities) {
            if let Some(body) = world.bodies.get_mut(*handle)
                && body.is_dynamic()
            {
                body.set_position(pose, false);
                let velocity = RigidBodyVelocity {
                    linvel: moving.linear,
                    angvel: moving.angular,
                };
                body.set_vels(velocity, false);
            }
        }
        Ok(())
    }
}

/// The highest value that a counter on the GPU ever had.
struct Highest {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    value: wgpu::Buffer,
}

impl Highest {
    fn new(gpu: &GpuContext, counter: &wgpu::Buffer) -> Self {
        let source = "\
            @group(0) @binding(0) var<storage, read> counter: array<u32>;\n\
            @group(0) @binding(1) var<storage, read_write> highest: u32;\n\
            @compute @workgroup_size(1)\n\
            fn keep_highest() { highest = max(highest, counter[0]); }";
        let pipeline = gpu.compute_pipeline(source, "keep_highest");
        let value = gpu.storage_buffer("highest", 1);
        let group = gpu.bind_group(&pipeline, &[(0, counter), (1, &value)]);
        Self {
            pipeline,
            group,
            value,
        }
    }

    fn update(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

fn buffer<T: Copy + Send + Sync + 'static>(buffer: &GpuBuffer<T>) -> &wgpu::Buffer {
    match buffer {
        GpuBuffer::WebGpu(buffer) => buffer,
        _ => unreachable!("the backend is made from a wgpu device"),
    }
}

/// The colliders of a world, in the order of their bodies and with at least one for each. The
/// parts of a compound become colliders of their own.
fn colliders(world: &PhysicsWorld) -> ColliderSet {
    let mut all = ColliderSet::new();
    // Colliders are added to these, but the mass of the real ones has to stay what it is.
    let mut bodies = world.bodies.clone();
    let mut add = |collider: &Collider, parent: Option<RigidBodyHandle>| {
        let own = collider.position_wrt_parent().copied();
        let mut put = |part: Collider| match parent {
            Some(parent) => all.insert_with_parent(part, parent, &mut bodies),
            None => all.insert(part),
        };
        let Some(compound) = collider.shape().as_compound() else {
            put(collider.clone());
            return;
        };
        for (at, shape) in compound.shapes() {
            let mut part = collider.clone();
            part.set_shape(shape.clone());
            match own {
                Some(own) => part.set_position_wrt_parent(own * *at),
                None => part.set_position(*collider.position() * *at),
            }
            put(part);
        }
    };
    for (handle, body) in world.bodies.iter() {
        for collider in body.colliders() {
            add(&world.colliders[*collider], Some(handle));
        }
        if body.colliders().is_empty() {
            let nothing = ColliderBuilder::ball(1e-3)
                .density(0.0)
                .collision_groups(InteractionGroups::none())
                .build();
            add(&nothing, Some(handle));
        }
    }
    for (_, collider) in world.colliders.iter() {
        if collider.parent().is_none() {
            add(collider, None);
        }
    }
    all
}

/// The first thing in a world that Nexus would leave out, change or stop at.
fn unsupported(world: &PhysicsWorld) -> Option<String> {
    let settings = &world.integration_parameters;
    let checks = [
        (world.soft_bodies().next().is_some(), "soft bodies"),
        (
            world.multibody_joints.multibodies().next().is_some(),
            "multibodies",
        ),
        (
            settings.warmstart_joints,
            "joints that start from their last impulse",
        ),
        (
            settings.num_internal_stabilization_iterations != 1,
            "another number of stabilization iterations than one",
        ),
    ];
    let general = checks
        .iter()
        .find_map(|(there, what)| there.then(|| (*what).to_owned()));
    let bodies = || world.bodies.iter().find_map(|(_, body)| refuse_body(body));
    let colliders = || {
        let mut all = world.colliders.iter();
        all.find_map(|(_, collider)| refuse_collider(collider))
    };
    let joints = || {
        let mut all = world.impulse_joints.iter();
        all.find_map(|(_, joint)| refuse_joint(&joint.data))
    };
    general.or_else(bodies).or_else(colliders).or_else(joints)
}

fn refuse_body(body: &RigidBody) -> Option<String> {
    let force = body.user_force() != Vector::ZERO || body.user_torque() != AngVector::default();
    let checks = [
        (!body.is_enabled(), "bodies that are switched off"),
        (body.is_kinematic(), "kinematic bodies"),
        (
            body.linear_damping() != 0.0 || body.angular_damping() != 0.0,
            "bodies with damping",
        ),
        (!body.locked_axes().is_empty(), "bodies with locked axes"),
        (
            body.gravity_scale() != 1.0,
            "bodies with a scale for gravity",
        ),
        (body.dominance_group() != 0, "bodies with a dominance group"),
        (force, "bodies with a force that stays"),
        (
            body.is_ccd_enabled() || body.soft_ccd_prediction() != 0.0,
            "bodies with continuous collision detection",
        ),
        (
            body.additional_solver_iterations() + body.additional_pgs_iterations() != 0,
            "bodies with extra solver iterations",
        ),
    ];
    let fixed = body.is_fixed();
    let found = checks.iter().find(|(there, _)| *there && !fixed);
    let found = found.or_else(|| checks.first().filter(|(there, _)| *there));
    found.map(|(_, what)| (*what).to_owned())
}

fn refuse_collider(collider: &Collider) -> Option<String> {
    let checks = [
        (!collider.is_enabled(), "colliders that are switched off"),
        (collider.is_sensor(), "sensors"),
        // They hardly do: its contacts begin a little early, and then stop the bounce.
        (collider.restitution() != 0.0, "colliders that bounce"),
        (collider.contact_skin() != 0.0, "colliders with a skin"),
        (
            collider.solver_groups() != InteractionGroups::all(),
            "colliders with solver groups",
        ),
        (!collider.active_hooks().is_empty(), "colliders with hooks"),
        (
            collider.active_collision_types() != ActiveCollisionTypes::default(),
            "colliders with a choice of what they touch",
        ),
    ];
    let found = checks.iter().find(|(there, _)| *there);
    found
        .map(|(_, what)| (*what).to_owned())
        .or_else(|| refuse_shape(collider.shape()))
}

fn refuse_shape(shape: &dyn Shape) -> Option<String> {
    match shape.as_typed_shape() {
        TypedShape::Ball(_) | TypedShape::Cuboid(_) | TypedShape::Capsule(_) => None,
        TypedShape::Compound(parts) => {
            let mut parts = parts.shapes().iter();
            parts.find_map(|(_, part)| refuse_shape(&**part))
        }
        shape if also_has_shape(&shape) => None,
        // Nexus has meshes and polylines, but doesn't tell when there is no room for all of their
        // triangles and segments.
        _ => Some(format!("a shape like {:?}", shape.shape_type())),
    }
}

fn refuse_joint(joint: &GenericJoint) -> Option<String> {
    let checks = [
        (
            joint.enabled != JointEnabled::Enabled,
            "joints that are switched off",
        ),
        (
            !joint.contacts_enabled,
            "joints between bodies that don't touch each other",
        ),
        (
            joint.softness != SpringCoefficients::joint_defaults(),
            "joints with a softness of their own",
        ),
    ];
    let found = checks.iter().find(|(there, _)| *there);
    found.map(|(_, what)| (*what).to_owned())
}

/// The settings of Rapier, for Nexus.
fn parameters(settings: &IntegrationParameters) -> RbdSimParams {
    let joints: SpringCoefficients<f32> = SpringCoefficients::joint_defaults();
    let parameters = RbdSimParams {
        dt: settings.dt,
        contact_natural_frequency: settings.contact_softness.natural_frequency,
        contact_damping_ratio: settings.contact_softness.damping_ratio,
        static_contact_natural_frequency: settings.static_contact_softness.natural_frequency,
        static_contact_damping_ratio: settings.static_contact_softness.damping_ratio,
        joint_natural_frequency: joints.natural_frequency,
        joint_damping_ratio: joints.damping_ratio,
        warmstart_coefficient: settings.warmstart_coefficient,
        length_unit: settings.length_unit,
        normalized_allowed_linear_error: settings.normalized_allowed_linear_error,
        normalized_max_corrective_velocity: settings.normalized_max_corrective_velocity,
        normalized_prediction_distance: settings.normalized_prediction_distance,
        normalized_max_linear_velocity: settings.normalized_max_linear_velocity,
        normalized_contact_recycle_distance: if settings.contact_recycling {
            settings.normalized_contact_recycle_distance
        } else {
            0.0
        },
        num_solver_iterations: settings.num_solver_iterations as u32,
        num_internal_pgs_iterations: settings.num_internal_pgs_iterations as u32,
        friction_in_bias_pass: u32::from(settings.friction_in_bias_pass),
        ..RbdSimParams::tgs_soft()
    };
    own_parameters(settings, parameters)
}

/// Gravity with the third number that Nexus expects in 2D as well.
fn wide(gravity: Vector) -> [f32; 3] {
    let mut wide = [0.0; 3];
    for (to, from) in wide.iter_mut().zip(gravity.to_array()) {
        *to = from;
    }
    wide
}
