//! Matter on the GPU.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::{DMat3, DVec3, Vec3};
use ferron_gpu::{CountingSort, GpuContext, PrefixSum, prelude, read_buffer};
use wgpu::util::DeviceExt as _;

use crate::obstacle::{MAX_OBSTACLES, Obstacle, Push, wide};
use crate::plain::Grain;
use crate::settings::{MatterError, MatterSettings, Start};

/// Threads in the workgroups that go over all particles or all blocks.
const THREADS: u32 = 256;

/// Everything that can be pushed: the obstacles, then the lower and the upper wall of each axis.
const PUSHED: usize = MAX_OBSTACLES + 6;

/// Numbers for each of those: force and torque.
const NUMBERS: usize = 6;

/// Most particles in one simulation: their numbers have to fit above the material in a label.
pub const MAX_PARTICLES: u32 = (1 << 24) - 1;

/// A hand in the matter, such as the pointer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hand<D: Dim> {
    /// Where it is.
    pub at: D::Vec,
    /// How it reaches into the picture in 3D, as a vector of length 1: it touches everything on
    /// a line in this direction. Nothing in 2D, or for a hand that only touches what is near.
    pub along: Vec3,
    /// How fast it moves.
    pub velocity: D::Vec,
    /// How far it reaches.
    pub reach: f32,
    /// What it does.
    pub tool: Tool,
}

/// What a [`Hand`] does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tool {
    /// Takes matter along. The number is how quickly that matter follows, in 1 over seconds.
    Grab(f32),
    /// Breaks elastic matter.
    Cut,
}

/// What matter did to the solid things around it.
#[derive(Clone, Debug, PartialEq)]
pub struct Pushes<D: Dim> {
    /// To each obstacle.
    pub obstacles: Vec<Push>,
    /// The forces on the lower and the upper wall of each axis, in newtons.
    pub walls: D::PerAxis<[Vec3; 2]>,
}

/// `Around` in `matter.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Around {
    count: u32,
    scale: f32,
    tool: u32,
    reach: f32,
    hand: [f32; 3],
    strength: f32,
    along: [f32; 3],
    pad: u32,
    velocity: [f32; 3],
    pad_too: u32,
    obstacles: [crate::obstacle::Record; MAX_OBSTACLES],
}

const _: () = assert!(size_of::<Around>() == 64 + 112 * MAX_OBSTACLES);

/// Where the words of a particle begin, like the constants in `matter.wgsl`.
struct Layout {
    axes: usize,
    rate: usize,
    strain: usize,
    memory: usize,
    words: usize,
}

const fn layout<D: Dim>() -> Layout {
    let axes = D::AXES;
    let strain = 2 * axes + axes * axes;
    let memory = strain + if axes == 2 { 4 } else { 6 };
    Layout {
        axes,
        rate: 2 * axes,
        strain,
        memory,
        words: memory + 3,
    }
}

/// Nodes that the particles of a block can touch.
const fn halo<D: Dim>() -> u32 {
    if D::AXES == 2 { 10 * 10 } else { 6 * 6 * 6 }
}

/// The limits a device needs for `count` particles with these settings.
///
/// The buffers are large enough for particles that are spread out as far as they can be, so
/// nothing ever runs out of room.
pub fn required_limits<D: Dim>(settings: &MatterSettings<D>, count: u32) -> wgpu::Limits {
    let base = wgpu::Limits::downlevel_defaults();
    let nodes = settings.grid_len();
    let most = [
        u64::from(count) * layout::<D>().words as u64 * 4,
        nodes * 16,
        full_blocks(settings, count) * u64::from(halo::<D>()) * 16,
    ];
    let most = most.into_iter().max().unwrap_or(0);
    wgpu::Limits {
        max_buffer_size: base.max_buffer_size.max(most),
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(most),
        max_storage_buffers_per_shader_stage: 7,
        ..base
    }
}

/// The most blocks that can have particles.
fn full_blocks<D: Dim>(settings: &MatterSettings<D>, count: u32) -> u64 {
    (settings.grid_len() / 64).min(count.into())
}

/// A pipeline with what it works on, for either half of the steps.
struct Stage {
    pipeline: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
}

struct Stages {
    locate: Stage,
    mark: Stage,
    list: Stage,
    scatter: Stage,
    collect: Stage,
    gather: Stage,
    show: Stage,
}

/// Sand, snow, mud, jelly and water in a box on the GPU.
pub struct Matter<D: Dim> {
    settings: MatterSettings<D>,
    count: u32,
    mass: f64,
    obstacles: Vec<Obstacle<D>>,
    hand: Option<Hand<D>>,
    /// Which of the two buffers in `states` has the particles.
    half: usize,
    states: [wgpu::Buffer; 2],
    space: wgpu::Buffer,
    around: wgpu::Buffer,
    pushes: wgpu::Buffer,
    /// How long `pushes` added up, in seconds, and how many whole numbers a newton second is.
    pushed: (f64, f64),
    groups: wgpu::Buffer,
    positions: wgpu::Buffer,
    velocities: wgpu::Buffer,
    labels: wgpu::Buffer,
    sort: CountingSort,
    marks: PrefixSum,
    stages: Stages,
    /// Whether the settings changed since the last step.
    stale: bool,
}

impl<D: Dim> Matter<D> {
    /// Set up the particles in `start`.
    ///
    /// Fails if the settings or the particles make no sense, or the device doesn't meet
    /// [`required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: &MatterSettings<D>,
        start: &Start<D>,
    ) -> Result<Self, MatterError> {
        settings.check()?;
        start.check(settings, MAX_PARTICLES)?;
        let count = start.len() as u32;
        gpu.require_limits(&required_limits(settings, count))?;

        // No grid has more nodes than fit.
        let nodes = settings.grid_len() as u32;
        let blocks = nodes / 64;
        let parts = full_blocks(settings, count) as u32 * halo::<D>() * 4;
        let sort = CountingSort::new(gpu, count, nodes);
        let marks = gpu.storage_buffer("matter-marks", 2 * blocks + 1);
        let lists = gpu.storage_buffer("matter-lists", 2 * blocks);
        let words = count * layout::<D>().words as u32;
        let states = ["matter-a", "matter-b"].map(|label| gpu.storage_buffer(label, words));
        let filled = |label, contents: &[u8], usage| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: usage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let uniform = wgpu::BufferUsages::UNIFORM;
        let labels: Vec<u32> = (0..count)
            .zip(&start.materials)
            .map(|(number, material)| number << 8 | material)
            .collect();
        let space = filled(
            "matter-space",
            bytemuck::bytes_of(&settings.record(count)),
            uniform,
        );
        let around = filled(
            "matter-around",
            bytemuck::bytes_of(&Around::default()),
            uniform,
        );
        let pushes = gpu.storage_buffer("matter-pushes", (PUSHED * NUMBERS * 2) as u32);
        let groups = filled(
            "matter-groups",
            &[0; 24],
            storage | wgpu::BufferUsages::INDIRECT,
        );
        let positions = filled(
            "matter-positions",
            bytemuck::cast_slice(&start.positions),
            storage,
        );
        let velocities = filled(
            "matter-velocities",
            bytemuck::cast_slice(&start.velocities),
            storage,
        );
        let labels = filled("matter-labels", bytemuck::cast_slice(&labels), storage);
        let rooms = gpu.storage_buffer("matter-rooms", nodes * 2);
        let nodes = gpu.storage_buffer("matter-nodes", nodes * 4);
        let room_parts = gpu.storage_buffer("matter-room-parts", parts / 2);
        let parts = gpu.storage_buffer("matter-parts", parts);

        let source = [
            &prelude::<D>(),
            include_str!("shaders/laws.wgsl"),
            include_str!("shaders/matter.wgsl"),
        ]
        .concat();
        let stage = |entry: &str, used: &[u32]| {
            let pipeline = gpu.compute_pipeline(&source, entry);
            let groups = [0, 1].map(|half| {
                let entries: Vec<_> = used
                    .iter()
                    .map(|binding| {
                        let buffer = match binding {
                            0 => &space,
                            1 => &states[half],
                            2 => sort.keys(),
                            3 => sort.starts(),
                            4 => sort.order(),
                            5 => &marks,
                            6 => &lists,
                            7 => &groups,
                            8 => &parts,
                            9 => &nodes,
                            10 => &pushes,
                            11 => &around,
                            12 => &states[1 - half],
                            13 => &positions,
                            14 => &velocities,
                            15 => &labels,
                            16 => &room_parts,
                            _ => &rooms,
                        };
                        (*binding, buffer)
                    })
                    .collect();
                gpu.bind_group(&pipeline, &entries)
            });
            Stage { pipeline, groups }
        };
        let stages = Stages {
            locate: stage("locate", &[0, 1, 2]),
            mark: stage("mark", &[0, 3, 5]),
            list: stage("list", &[0, 5, 6, 7]),
            scatter: stage("scatter", &[0, 1, 3, 4, 5, 6, 8, 16]),
            collect: stage("collect", &[0, 5, 6, 8, 9, 10, 11, 16, 17]),
            gather: stage("gather", &[0, 1, 4, 9, 10, 11, 12, 17]),
            show: stage("show", &[0, 1, 13, 14, 15]),
        };
        let mass = (0..start.len())
            .map(|i| {
                let material = &settings.materials[start.materials[i] as usize];
                f64::from(material.density) * f64::from(start.volumes[i])
            })
            .sum();
        let matter = Self {
            marks: PrefixSum::new(gpu, &marks, 2 * blocks + 1),
            settings: settings.clone(),
            count,
            mass,
            obstacles: vec![],
            hand: None,
            half: 0,
            states,
            space,
            around,
            pushes,
            pushed: (0.0, 1.0),
            groups,
            positions,
            velocities,
            labels,
            sort,
            stages,
            stale: false,
        };
        let grains: Vec<_> = (0..start.len())
            .map(|i| Grain {
                place: wide::<D>(start.positions[i]).as_dvec3(),
                velocity: wide::<D>(start.velocities[i]).as_dvec3(),
                rate: DMat3::ZERO,
                strain: DMat3::ZERO,
                memory: 0.0,
                volume: start.volumes[i].into(),
                material: start.materials[i] as usize,
            })
            .collect();
        matter.write(gpu, &grains);
        Ok(matter)
    }

    /// The settings in use.
    pub fn settings(&self) -> &MatterSettings<D> {
        &self.settings
    }

    /// Change the settings from the next step on. The particles stay as they are.
    ///
    /// The box and its grid can't change: that takes a new [`Matter`]. Fails then, or if the
    /// settings make no sense, and changes nothing.
    pub fn set_settings(&mut self, settings: &MatterSettings<D>) -> Result<(), MatterError> {
        settings.check()?;
        let same = (0..D::AXES).all(|axis| {
            settings.lower[axis] == self.settings.lower[axis]
                && settings.cells[axis] == self.settings.cells[axis]
                && settings.walls[axis].is_some() == self.settings.walls[axis].is_some()
        });
        if !same || settings.cell != self.settings.cell {
            return Err(MatterError::Box);
        }
        if settings.materials.len() < self.settings.materials.len() {
            return Err(MatterError::Materials(settings.materials.len()));
        }
        self.settings = settings.clone();
        self.stale = true;
        Ok(())
    }

    /// The obstacles, where they are now.
    pub fn obstacles(&self) -> &[Obstacle<D>] {
        &self.obstacles
    }

    /// Change the obstacles from the next step on.
    ///
    /// Fails if there are too many or one makes no sense, and changes nothing then.
    pub fn set_obstacles(&mut self, obstacles: &[Obstacle<D>]) -> Result<(), MatterError> {
        if obstacles.len() > MAX_OBSTACLES {
            return Err(MatterError::Obstacles(obstacles.len()));
        }
        if let Some(bad) = obstacles.iter().position(|obstacle| !obstacle.check()) {
            return Err(MatterError::Obstacle(bad));
        }
        self.obstacles = obstacles.to_vec();
        Ok(())
    }

    /// Put a hand into the matter, or take it out.
    pub fn set_hand(&mut self, hand: Option<Hand<D>>) {
        self.hand = hand;
    }

    /// Record `steps` steps.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        if steps == 0 {
            return;
        }
        if self.stale {
            gpu.record_write(encoder, &self.space, &[self.settings.record(self.count)]);
            self.stale = false;
        }
        encoder.clear_buffer(&self.pushes, 0, None);
        let time_step = f64::from(self.settings.time_step);
        // A push of all the matter at once, at the speed of a cell in each step, fits a thousand
        // times. Powers of two don't round anything.
        let most = self.mass * f64::from(self.settings.cell) / time_step;
        let scale = libm::exp2(libm::floor(50.0 - libm::log2(most)));
        self.pushed = (time_step * f64::from(steps), scale);

        let moves = self.obstacles.iter().any(Obstacle::moves);
        let blocks = self.settings.grid_len() as u32 / 64;
        for step in 0..steps {
            if step == 0 || moves {
                let around = self.around(f64::from(step) * time_step, scale as f32);
                gpu.record_write(encoder, &self.around, &[around]);
            }
            let half = self.half;
            let begin = |encoder: &mut wgpu::CommandEncoder| {
                encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("matter"),
                        timestamp_writes: None,
                    })
                    .forget_lifetime()
            };
            let bind = |pass: &mut wgpu::ComputePass<'_>, stage: &Stage| {
                pass.set_pipeline(&stage.pipeline);
                pass.set_bind_group(0, &stage.groups[half], &[]);
            };
            let mut pass = begin(encoder);
            bind(&mut pass, &self.stages.locate);
            pass.dispatch_workgroups(self.count.div_ceil(THREADS), 1, 1);
            drop(pass);
            self.sort.encode(encoder);
            let mut pass = begin(encoder);
            bind(&mut pass, &self.stages.mark);
            pass.dispatch_workgroups((blocks + 1).div_ceil(THREADS), 1, 1);
            self.marks.encode(&mut pass);
            bind(&mut pass, &self.stages.list);
            pass.dispatch_workgroups((2 * blocks).div_ceil(THREADS), 1, 1);
            bind(&mut pass, &self.stages.scatter);
            pass.dispatch_workgroups_indirect(&self.groups, 12);
            bind(&mut pass, &self.stages.collect);
            pass.dispatch_workgroups_indirect(&self.groups, 0);
            bind(&mut pass, &self.stages.gather);
            pass.dispatch_workgroups(self.count.div_ceil(THREADS), 1, 1);
            drop(pass);
            self.half = 1 - half;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("matter-show"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.stages.show.pipeline);
        pass.set_bind_group(0, &self.stages.show.groups[self.half], &[]);
        pass.dispatch_workgroups(self.count.div_ceil(THREADS), 1, 1);
        drop(pass);
        for obstacle in &mut self.obstacles {
            *obstacle = obstacle.after(f64::from(steps) * time_step);
        }
    }

    fn around(&self, time: f64, scale: f32) -> Around {
        let mut around = Around {
            count: self.obstacles.len() as u32,
            scale,
            ..Default::default()
        };
        for (record, obstacle) in around.obstacles.iter_mut().zip(&self.obstacles) {
            *record = obstacle.after(time).record();
        }
        if let Some(hand) = self.hand {
            (around.tool, around.strength) = match hand.tool {
                Tool::Grab(strength) => (1, strength),
                Tool::Cut => (2, 0.0),
            };
            around.reach = hand.reach;
            // It moves on with every step like the obstacles.
            let at = wide::<D>(hand.at) + wide::<D>(hand.velocity) * time as f32;
            around.hand = at.to_array();
            around.along = hand.along.to_array();
            around.velocity = wide::<D>(hand.velocity).to_array();
        }
        around
    }

    /// How many particles there are.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Where the particles are: `AXES` packed `f32` for each. Their order changes with every
    /// step, and is the same in all three buffers.
    pub fn positions(&self) -> &wgpu::Buffer {
        &self.positions
    }

    /// How fast the particles move, laid out like [`Matter::positions`].
    pub fn velocities(&self) -> &wgpu::Buffer {
        &self.velocities
    }

    /// One `u32` for each particle: the number of its material in the lowest 8 bits, and above
    /// that its number in the [`Start`] it came from.
    pub fn labels(&self) -> &wgpu::Buffer {
        &self.labels
    }

    /// Wait for the GPU and read what matter did to the obstacles and the walls, on average over
    /// the steps of the last [`Matter::encode`].
    pub fn read_pushes(&self, gpu: &GpuContext) -> Result<Pushes<D>, MatterError> {
        let words: Vec<u32> = read_buffer(gpu, &self.pushes, PUSHED * NUMBERS * 2)?;
        let (time, scale) = self.pushed;
        let value = |i: usize| {
            let whole = (u64::from(words[2 * i + 1]) << 32 | u64::from(words[2 * i])) as i64;
            if time > 0.0 {
                (whole as f64 / scale / time) as f32
            } else {
                0.0
            }
        };
        let vector = |first: usize| Vec3::new(value(first), value(first + 1), value(first + 2));
        Ok(Pushes {
            obstacles: (0..self.obstacles.len())
                .map(|i| Push {
                    force: vector(i * NUMBERS),
                    torque: vector(i * NUMBERS + 3),
                })
                .collect(),
            walls: D::per_axis(|axis| {
                [0, 1].map(|side| vector((MAX_OBSTACLES + 2 * axis + side) * NUMBERS))
            }),
        })
    }

    /// Wait for the GPU and read the whole state of all particles, in the order of the
    /// [`Start`] they came from.
    pub fn read(&self, gpu: &GpuContext) -> Result<Vec<Grain>, MatterError> {
        let at = layout::<D>();
        let count = self.count as usize;
        let words: Vec<u32> = read_buffer(gpu, &self.states[self.half], count * at.words)?;
        let mut grains = vec![None; count];
        for words in words.chunks_exact(at.words) {
            let value = |i: usize| f64::from(f32::from_bits(words[i]));
            let vector = |first: usize| {
                DVec3::from_array(std::array::from_fn(|axis| {
                    if axis < at.axes {
                        value(first + axis)
                    } else {
                        0.0
                    }
                }))
            };
            let mut rate = DMat3::ZERO;
            for column in 0..at.axes {
                *rate.col_mut(column) = vector(at.rate + column * at.axes);
            }
            let strain = |i: usize| value(at.strain + i);
            let mut across = DMat3::from_diagonal(DVec3::new(strain(0), strain(1), strain(2)));
            let mut pairs = vec![(0, 1, strain(3))];
            if at.axes == 3 {
                pairs.extend([(1, 2, strain(4)), (0, 2, strain(5))]);
            }
            for (a, b, value) in pairs {
                across.col_mut(a)[b] = value;
                across.col_mut(b)[a] = value;
            }
            let label = words[at.memory + 2];
            grains[(label >> 8) as usize] = Some(Grain {
                place: vector(0),
                velocity: vector(at.axes),
                rate,
                strain: across,
                memory: value(at.memory),
                volume: value(at.memory + 1),
                material: (label & 0xff) as usize,
            });
        }
        Ok(grains
            .into_iter()
            .map(|grain| grain.expect("every step keeps all labels"))
            .collect())
    }

    /// Put the particles into another state, such as one from [`Matter::read`].
    ///
    /// # Panics
    ///
    /// If there are more or fewer than [`Matter::count`], or one is of a material that doesn't
    /// exist.
    pub fn write(&self, gpu: &GpuContext, grains: &[Grain]) {
        assert_eq!(grains.len(), self.count as usize, "the number is fixed");
        let at = layout::<D>();
        let mut words = Vec::with_capacity(grains.len() * at.words);
        let mut labels = Vec::with_capacity(grains.len());
        for (number, grain) in grains.iter().enumerate() {
            assert!(grain.material < self.settings.materials.len());
            let mut push = |value: f64| words.push((value as f32).to_bits());
            for vector in [grain.place, grain.velocity] {
                (0..at.axes).for_each(|axis| push(vector[axis]));
            }
            for column in 0..at.axes {
                (0..at.axes).for_each(|row| push(grain.rate.col(column)[row]));
            }
            let strain = grain.strain;
            push(strain.x_axis.x);
            push(strain.y_axis.y);
            push(strain.z_axis.z);
            push(strain.x_axis.y);
            if at.axes == 3 {
                push(strain.y_axis.z);
                push(strain.x_axis.z);
            }
            push(grain.memory);
            push(grain.volume);
            let label = (number as u32) << 8 | grain.material as u32;
            words.push(label);
            labels.push(label);
        }
        let flat = |of: fn(&Grain) -> DVec3| -> Vec<f32> {
            grains
                .iter()
                .flat_map(|grain| (0..at.axes).map(move |axis| of(grain)[axis] as f32))
                .collect()
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &self.states[self.half], &words);
        gpu.record_write(&mut encoder, &self.positions, &flat(|grain| grain.place));
        gpu.record_write(
            &mut encoder,
            &self.velocities,
            &flat(|grain| grain.velocity),
        );
        gpu.record_write(&mut encoder, &self.labels, &labels);
        gpu.queue.submit(Some(encoder.finish()));
    }
}
