//! Very many bodies that attract each other, on the GPU.

mod expansions;
mod tree;

use std::marker::PhantomData;
use std::thread;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, GpuError, prelude, read_buffer};
use thiserror::Error;
use wgpu::util::DeviceExt as _;

use crate::Body;
use tree::{FAILED, HEADER, Rooms, STEPS, Tree};

/// How [`ManyBodies`] finds the forces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// Every body and every other. The time grows with the square of their number.
    EachPair,
    /// The fast multipole method: groups of bodies that are far apart count as one. The time
    /// grows with the number of bodies.
    Multipoles {
        /// How exactly the shape of a group counts, from 1 to 6.
        order: u32,
        /// How large two groups can be by their distance, above 0 and below 1. Smaller is more
        /// exact and slower.
        opening: f32,
    },
}

impl Default for Method {
    fn default() -> Self {
        Self::Multipoles {
            order: 5,
            opening: 0.8,
        }
    }
}

/// The rules for [`ManyBodies`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ManySettings {
    /// The constant of gravity, in the units of the bodies.
    pub gravity: f32,
    /// Bodies attract each other as if they were balls of about this size, as in a cluster by
    /// Plummer. That keeps two that come close from throwing each other away, which stars in a
    /// galaxy with far more of them than we can simulate hardly ever do. 0 for points.
    pub softening: f32,
    /// How much time goes by in a step.
    pub time_step: f32,
    pub method: Method,
}

/// Why many bodies can't be simulated.
#[derive(Debug, Error)]
pub enum ManyError {
    /// There are none, or too many.
    #[error("there are {0} bodies, but there have to be 1 to {MAX_BODIES}")]
    Count(usize),
    /// A setting is out of range.
    #[error("{name} is {value}, but has to be {range}")]
    Setting {
        /// Which one.
        name: &'static str,
        /// What it is.
        value: f32,
        /// What it can be.
        range: &'static str,
    },
    /// A body is nowhere, or has a mass below 0.
    #[error("body {0} has no proper place, velocity or mass")]
    Body(usize),
    /// The device can't do it.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Most bodies that [`ManyBodies`] takes.
pub const MAX_BODIES: u32 = 256 * 65_535;

/// `Settings` in `many.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SettingsUniform {
    count: u32,
    planes: u32,
    leaf: u32,
    time_step: f32,
    gravity: f32,
    softening_squared: f32,
    opening_squared: f32,
    counts: u32,
}

const _: () = assert!(size_of::<SettingsUniform>() == 32);

/// Buffers that both methods use.
struct Shared {
    count: u32,
    settings: wgpu::Buffer,
    places: wgpu::Buffer,
    velocities: wgpu::Buffer,
    masses: wgpu::Buffer,
    /// With the potential at the end.
    accelerations: wgpu::Buffer,
    /// In the order of the curve, with the mass at the end.
    bodies: wgpu::Buffer,
    forces: wgpu::Buffer,
}

/// The shaders of a method.
struct Programs(Vec<(&'static str, wgpu::ComputePipeline)>);

impl Programs {
    /// Compile the functions called `entries` from `source`, all at the same time.
    fn new(gpu: &GpuContext, source: &str, entries: &[&'static str]) -> Self {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("many-bodies"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let compile = |entry: &'static str| {
            let pipeline = gpu
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        // They write before they read.
                        zero_initialize_workgroup_memory: false,
                        ..Default::default()
                    },
                    cache: None,
                });
            (entry, pipeline)
        };
        Self(thread::scope(|scope| {
            let threads: Vec<_> = entries
                .iter()
                .map(|entry| scope.spawn(|| compile(entry)))
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().expect("our own shaders compile"))
                .collect()
        }))
    }

    fn stage(
        &self,
        gpu: &GpuContext,
        entry: &str,
        groups: u32,
        buffers: &[(u32, &wgpu::Buffer)],
    ) -> Stage {
        let (_, pipeline) = self
            .0
            .iter()
            .find(|(name, _)| *name == entry)
            .expect("every function that is used is compiled");
        Stage {
            group: gpu.bind_group(pipeline, buffers),
            pipeline: pipeline.clone(),
            groups,
        }
    }
}

/// A shader with its buffers.
struct Stage {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups: u32,
}

impl Stage {
    fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.groups, 1, 1);
    }
}

/// WGSL for going between `Vec` and a `vec4` with something else at the end.
fn vectors<D: Dim>() -> &'static str {
    if D::AXES == 2 {
        "fn part(all: vec4<f32>) -> Vec { return all.xy; }\n\
         fn whole(some: Vec, end: f32) -> vec4<f32> { return vec4(some, 0.0, end); }\n"
    } else {
        "fn part(all: vec4<f32>) -> Vec { return all.xyz; }\n\
         fn whole(some: Vec, end: f32) -> vec4<f32> { return vec4(some, end); }\n"
    }
}

/// Finds the forces from every pair.
struct EachPair {
    stages: [Stage; 3],
    header: wgpu::Buffer,
}

impl EachPair {
    fn new<D: Dim>(gpu: &GpuContext, shared: &Shared) -> Self {
        let source = [
            &prelude::<D>(),
            vectors::<D>(),
            include_str!("shaders/many.wgsl"),
        ]
        .concat();
        let order: Vec<u32> = (0..shared.count).collect();
        let order = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("own-order"),
                contents: bytemuck::cast_slice(&order),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let header = gpu.storage_buffer("header", HEADER as u32);
        let groups = shared.count.div_ceil(256);
        let moving = [
            (0, &shared.settings),
            (2, &shared.bodies),
            (17, &order),
            (18, &shared.places),
            (20, &shared.velocities),
            (21, &shared.accelerations),
        ];
        let programs = Programs::new(gpu, &source, &["gather", "each_pair", "finish"]);
        let stage = |entry, buffers: &[_]| programs.stage(gpu, entry, groups, buffers);
        Self {
            stages: [
                stage("gather", &[&moving[..], &[(19, &shared.masses)]].concat()),
                stage(
                    "each_pair",
                    &[
                        (0, &shared.settings),
                        (2, &shared.bodies),
                        (16, &shared.forces),
                    ],
                ),
                stage(
                    "finish",
                    &[&moving[..], &[(6, &header), (16, &shared.forces)]].concat(),
                ),
            ],
            header,
        }
    }
}

enum Forces {
    EachPair(EachPair),
    Multipoles(Box<Tree>),
}

impl Forces {
    fn header(&self) -> &wgpu::Buffer {
        match self {
            Self::EachPair(each_pair) => &each_pair.header,
            Self::Multipoles(tree) => &tree.header,
        }
    }
}

/// The energy and momentum of all bodies.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub mass: f64,
    /// The energy of motion.
    pub kinetic: f64,
    /// The energy of gravity, which is below 0.
    pub potential: f64,
    pub momentum: [f64; 3],
    pub angular_momentum: [f64; 3],
}

impl Totals {
    pub fn energy(&self) -> f64 {
        self.kinetic + self.potential
    }
}

/// Very many bodies that attract each other, on the GPU in `f32`.
///
/// Each step is a leapfrog: half a push, a move, and the other half of the push. All bodies take
/// the same step, so it has to be short enough for those that turn fastest.
///
/// ```no_run
/// use ferron_core::{D3, Rng};
/// use ferron_gpu::GpuContext;
/// use ferron_gravity::{ManyBodies, ManySettings, Method, starts};
///
/// let gpu = GpuContext::new_headless(false)?;
/// let cluster = starts::plummer(1_000_000, 1.0, 1.0, 1.0, &mut Rng::new(1, 0));
/// let settings = ManySettings {
///     gravity: 1.0,
///     softening: 0.01,
///     time_step: 0.01,
///     method: Method::default(),
/// };
/// let mut many = ManyBodies::<D3>::new(&gpu, settings, &cluster)?;
/// for _ in 0..100 {
///     let mut encoder = gpu.device.create_command_encoder(&Default::default());
///     many.encode(&gpu, &mut encoder, 1);
///     gpu.queue.submit(Some(encoder.finish()));
///     many.make_room(&gpu)?;
/// }
/// println!("energy {}", many.totals(&gpu)?.energy());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ManyBodies<D: Dim> {
    settings: ManySettings,
    shared: Shared,
    forces: Forces,
    /// Steps that the caller has not been told about, from before the forces were replaced.
    done: u32,
    dim: PhantomData<D>,
}

/// The limits a device needs for `count` bodies with multipoles up to `order`.
///
/// Bodies that crowd together in an unusual way may need more. [`ManyBodies::new`] and
/// [`ManyBodies::make_room`] then return an error.
pub fn required_limits<D: Dim>(count: u32, order: u32) -> wgpu::Limits {
    let most = Rooms::guess::<D>(count)
        .largest_buffer::<D>(order)
        .max(u64::from(count) * 16);
    let defaults = wgpu::Limits::default();
    wgpu::Limits {
        max_buffer_size: defaults.max_buffer_size.max(most),
        max_storage_buffer_binding_size: defaults.max_storage_buffer_binding_size.max(most),
        ..defaults
    }
}

fn check(settings: &ManySettings) -> Result<(), ManyError> {
    let setting = |name, value: f32, ok, range| {
        if value.is_finite() && ok {
            Ok(())
        } else {
            Err(ManyError::Setting { name, value, range })
        }
    };
    setting("gravity", settings.gravity, true, "a number")?;
    setting(
        "softening",
        settings.softening,
        settings.softening >= 0.0,
        "0 or more",
    )?;
    setting("time_step", settings.time_step, true, "a number")?;
    if let Method::Multipoles { order, opening } = settings.method {
        setting("order", order as f32, (1..=6).contains(&order), "1 to 6")?;
        setting(
            "opening",
            opening,
            opening > 0.0 && opening < 1.0,
            "above 0 and below 1",
        )?;
    }
    Ok(())
}

impl<D: Dim> ManyBodies<D> {
    /// Copy the bodies to the GPU, and find out what they feel. Waits for the GPU.
    ///
    /// Fails if the settings or bodies make no sense, or the device doesn't meet
    /// [`required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: ManySettings,
        bodies: &[Body<D>],
    ) -> Result<Self, ManyError> {
        check(&settings)?;
        let count = u32::try_from(bodies.len())
            .ok()
            .filter(|count| (1..=MAX_BODIES).contains(count))
            .ok_or(ManyError::Count(bodies.len()))?;
        let narrow = |v: D::DVec| D::vec(|axis| v[axis] as f32);
        for (i, body) in bodies.iter().enumerate() {
            let (place, velocity) = (narrow(body.place), narrow(body.velocity));
            let fine = (0..D::AXES).all(|a| place[a].is_finite() && velocity[a].is_finite());
            let mass = body.mass as f32;
            if !fine || !mass.is_finite() || mass < 0.0 {
                return Err(ManyError::Body(i));
            }
        }
        let order = match settings.method {
            Method::EachPair => 1,
            Method::Multipoles { order, .. } => order,
        };
        gpu.require_limits(&required_limits::<D>(count, order))?;

        let filled = |label, contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                })
        };
        let places: Vec<D::Vec> = bodies.iter().map(|body| narrow(body.place)).collect();
        let velocities: Vec<D::Vec> = bodies.iter().map(|body| narrow(body.velocity)).collect();
        let masses: Vec<f32> = bodies.iter().map(|body| body.mass as f32).collect();
        let shared = Shared {
            count,
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("many-settings"),
                size: size_of::<SettingsUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            places: filled("places", bytemuck::cast_slice(&places)),
            velocities: filled("velocities", bytemuck::cast_slice(&velocities)),
            masses: filled("masses", bytemuck::cast_slice(&masses)),
            accelerations: gpu.storage_buffer("accelerations", count * 4),
            bodies: gpu.storage_buffer("bodies", count * 4),
            forces: gpu.storage_buffer("forces", count * 4),
        };
        let mut many = Self {
            forces: Self::forces(gpu, &shared, settings.method),
            settings,
            shared,
            done: 0,
            dim: PhantomData,
        };
        many.settle(gpu, true)?;
        Ok(many)
    }

    fn forces(gpu: &GpuContext, shared: &Shared, method: Method) -> Forces {
        match method {
            Method::EachPair => Forces::EachPair(EachPair::new::<D>(gpu, shared)),
            Method::Multipoles { order, .. } => {
                let rooms = Rooms::guess::<D>(shared.count);
                Forces::Multipoles(Box::new(Tree::new::<D>(gpu, shared, order, rooms)))
            }
        }
    }

    /// Find out what the bodies feel where they are, with as much room as that takes.
    fn settle(&mut self, gpu: &GpuContext, tight: bool) -> Result<(), ManyError> {
        let mut enough = !tight || matches!(self.forces, Forces::EachPair(_));
        loop {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            self.record(gpu, &mut encoder, None, 1);
            gpu.queue.submit(Some(encoder.finish()));
            let header: Vec<u32> = read_buffer(gpu, self.forces.header(), HEADER)?;
            let failed = header[FAILED] != 0;
            if !failed && enough {
                return Ok(());
            }
            // Once it is known how much room this takes, don't keep more than that.
            enough |= !failed;
            self.replace_tree(gpu, &header, !failed)?;
        }
    }

    /// Start a new tree with as much room as the header of the old one asks for.
    fn replace_tree(
        &mut self,
        gpu: &GpuContext,
        header: &[u32],
        tight: bool,
    ) -> Result<(), ManyError> {
        let Forces::Multipoles(tree) = &mut self.forces else {
            return Ok(());
        };
        let rooms = tree.rooms.for_needs(self.shared.count, header, tight);
        let most = rooms.largest_buffer::<D>(tree.order());
        gpu.require_limits(&wgpu::Limits {
            max_buffer_size: most,
            max_storage_buffer_binding_size: most,
            ..wgpu::Limits::default()
        })?;
        tree.set_rooms(gpu, &self.shared, rooms);
        Ok(())
    }

    /// The rules in use.
    pub fn settings(&self) -> &ManySettings {
        &self.settings
    }

    /// Change the rules from the next step on.
    ///
    /// Fails if they make no sense, and changes nothing then. Another method or order waits for
    /// the GPU.
    pub fn set_settings(
        &mut self,
        gpu: &GpuContext,
        settings: ManySettings,
    ) -> Result<(), ManyError> {
        check(&settings)?;
        let kind = |method| match method {
            Method::EachPair => 0,
            Method::Multipoles { order, .. } => order,
        };
        let new_kind = kind(settings.method) != kind(self.settings.method);
        let other_forces = settings.gravity != self.settings.gravity
            || settings.softening != self.settings.softening;
        self.settings = settings;
        if new_kind {
            let header: Vec<u32> = read_buffer(gpu, self.forces.header(), HEADER)?;
            self.done += header[STEPS];
            self.forces = Self::forces(gpu, &self.shared, settings.method);
        }
        if new_kind || other_forces {
            self.settle(gpu, new_kind)?;
        }
        Ok(())
    }

    /// How many bodies there are.
    pub fn count(&self) -> u32 {
        self.shared.count
    }

    /// Record `steps` steps.
    ///
    /// If the bodies crowd together in a way that there is no room for, the steps from there on
    /// do nothing. Call [`ManyBodies::make_room`] now and then to find out, and to go on.
    pub fn encode(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        self.record(gpu, encoder, Some(self.settings.time_step), steps);
    }

    /// Without a time step, the bodies stay where they are, and that doesn't count as a step.
    fn record(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        time_step: Option<f32>,
        steps: u32,
    ) {
        let (planes, opening) = match (&self.forces, self.settings.method) {
            (Forces::Multipoles(tree), Method::Multipoles { opening, .. }) => {
                (tree.planes(), opening)
            }
            _ => (0, 0.0),
        };
        let uniform = SettingsUniform {
            count: self.shared.count,
            planes,
            leaf: tree::LEAF,
            time_step: time_step.unwrap_or(0.0),
            gravity: self.settings.gravity,
            softening_squared: self.settings.softening * self.settings.softening,
            opening_squared: opening * opening,
            counts: u32::from(time_step.is_some()),
        };
        gpu.record_write(encoder, &self.shared.settings, &[uniform]);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("many-bodies"),
            timestamp_writes: None,
        });
        for _ in 0..steps {
            match &self.forces {
                Forces::EachPair(each_pair) => {
                    for stage in &each_pair.stages {
                        stage.encode(&mut pass);
                    }
                }
                Forces::Multipoles(tree) => tree.encode(&mut pass),
            }
        }
    }

    /// Wait for the GPU, and make more room if some step didn't have enough. Returns how many
    /// steps have been done since the last call, or since the start.
    pub fn make_room(&mut self, gpu: &GpuContext) -> Result<u32, ManyError> {
        let header: Vec<u32> = read_buffer(gpu, self.forces.header(), HEADER)?;
        if header[FAILED] == 0 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(self.forces.header(), (STEPS * 4) as u64, Some(4));
            gpu.queue.submit(Some(encoder.finish()));
        } else {
            // The bodies are still where they were before the step that needs more. They fit there,
            // so only the header knows how much that is.
            self.replace_tree(gpu, &header, false)?;
            self.settle(gpu, false)?;
        }
        Ok(std::mem::take(&mut self.done) + header[STEPS])
    }

    /// The places, one `f32` for each axis.
    pub fn places(&self) -> &wgpu::Buffer {
        &self.shared.places
    }

    /// The velocities, one `f32` for each axis.
    pub fn velocities(&self) -> &wgpu::Buffer {
        &self.shared.velocities
    }

    /// The masses.
    pub fn masses(&self) -> &wgpu::Buffer {
        &self.shared.masses
    }

    /// What gravity does to each body: the acceleration in three `f32`, of which the last is 0
    /// in 2D, and the potential in the fourth, above 0.
    pub fn accelerations(&self) -> &wgpu::Buffer {
        &self.shared.accelerations
    }

    /// Copy the bodies back. Waits for the GPU.
    pub fn read_back(&self, gpu: &GpuContext) -> Result<Vec<Body<D>>, ManyError> {
        let count = self.shared.count as usize;
        let places: Vec<D::Vec> = read_buffer(gpu, &self.shared.places, count)?;
        let velocities: Vec<D::Vec> = read_buffer(gpu, &self.shared.velocities, count)?;
        let masses: Vec<f32> = read_buffer(gpu, &self.shared.masses, count)?;
        let wide = |v: D::Vec| D::dvec(|axis| f64::from(v[axis]));
        Ok((0..count)
            .map(|i| Body {
                mass: f64::from(masses[i]),
                place: wide(places[i]),
                velocity: wide(velocities[i]),
            })
            .collect())
    }

    /// Add up the energy and momentum. Waits for the GPU.
    pub fn totals(&self, gpu: &GpuContext) -> Result<Totals, ManyError> {
        let forces: Vec<[f32; 4]> =
            read_buffer(gpu, &self.shared.accelerations, self.shared.count as usize)?;
        let mut totals = Totals::default();
        for (body, force) in self.read_back(gpu)?.iter().zip(&forces) {
            let space = |v: D::DVec| -> [f64; 3] {
                std::array::from_fn(|axis| if axis < D::AXES { v[axis] } else { 0.0 })
            };
            let (place, velocity) = (space(body.place), space(body.velocity));
            totals.mass += body.mass;
            totals.kinetic += 0.5 * body.mass * D::dot(body.velocity, body.velocity);
            // Each pair is there twice.
            totals.potential -= 0.5 * body.mass * f64::from(force[3]);
            for axis in 0..3 {
                let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
                totals.momentum[axis] += body.mass * velocity[axis];
                totals.angular_momentum[axis] +=
                    body.mass * (place[next] * velocity[last] - place[last] * velocity[next]);
            }
        }
        Ok(totals)
    }
}
