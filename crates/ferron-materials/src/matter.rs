//! Matter on the GPU.

use std::mem::offset_of;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::{DMat3, DVec3, Vec3};
use ferron_gpu::{CountingSort, GpuContext, PrefixSum, prelude, read_buffer};
use wgpu::util::DeviceExt as _;

use crate::body::{Body, Frees, MOVERS, Moved, Mover};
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
    first: u32,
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

fn check_obstacles<D: Dim>(obstacles: &[Obstacle<D>]) -> Result<(), MatterError> {
    if obstacles.len() > MAX_OBSTACLES {
        return Err(MatterError::Obstacles(obstacles.len()));
    }
    match obstacles.iter().position(|obstacle| !obstacle.check()) {
        Some(bad) => Err(MatterError::Obstacle(bad)),
        None => Ok(()),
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

/// How often the speeds of bodies are improved in each step.
const ROUNDS: usize = 2;

/// How many whole numbers of 64 bits there are for bodies: what each got, what waits for it, and
/// what the nodes do to it.
const BODY_SUMS: usize = MAX_OBSTACLES * (2 * NUMBERS + 42);

/// What it takes to move bodies.
struct FreeStages {
    ride: Stage,
    weigh: Stage,
    answer: Stage,
    answer_last: Stage,
    slide: Stage,
}

/// Bodies that matter moves.
struct Bodies<D: Dim> {
    bodies: Vec<Body<D>>,
    frees: wgpu::Buffer,
    movers: wgpu::Buffer,
    stages: FreeStages,
    /// Whether they changed since the last step.
    fresh: bool,
}

/// What the stages work on, in the order of their bindings, without the ones that [`Matter`] has.
struct Grid {
    marks: wgpu::Buffer,
    lists: wgpu::Buffer,
    parts: wgpu::Buffer,
    nodes: wgpu::Buffer,
    room_parts: wgpu::Buffer,
    rooms: wgpu::Buffer,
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

/// Everything that the stages can use.
struct Buffers<'a> {
    space: &'a wgpu::Buffer,
    states: &'a [wgpu::Buffer; 2],
    sort: &'a CountingSort,
    grid: &'a Grid,
    groups: &'a wgpu::Buffer,
    pushes: &'a wgpu::Buffer,
    around: &'a wgpu::Buffer,
    shown: [&'a wgpu::Buffer; 3],
    /// `movers` and `frees`.
    bodies: Option<[&'a wgpu::Buffer; 2]>,
}

impl Buffers<'_> {
    fn source<D: Dim>(&self) -> String {
        [
            prelude::<D>().as_str(),
            format!("const MOST: u32 = {MAX_OBSTACLES}u;\n").as_str(),
            include_str!("shaders/laws.wgsl"),
            include_str!("shaders/matter.wgsl"),
            match self.bodies {
                Some(_) => include_str!("shaders/free.wgsl"),
                None => include_str!("shaders/bound.wgsl"),
            },
        ]
        .concat()
    }

    fn stage(&self, gpu: &GpuContext, source: &str, entry: &str, used: &[u32]) -> Stage {
        let pipeline = gpu.compute_pipeline(source, entry);
        let groups = [0, 1].map(|half| {
            let bind = |binding: &u32| {
                let buffer = match binding {
                    0 => self.space,
                    1 => &self.states[half],
                    2 => self.sort.keys(),
                    3 => self.sort.starts(),
                    4 => self.sort.order(),
                    5 => &self.grid.marks,
                    6 => &self.grid.lists,
                    7 => self.groups,
                    8 => &self.grid.parts,
                    9 => &self.grid.nodes,
                    10 => self.pushes,
                    11 => self.around,
                    12 => &self.states[1 - half],
                    13..=15 => self.shown[*binding as usize - 13],
                    16 => &self.grid.room_parts,
                    17 => &self.grid.rooms,
                    _ => self.bodies?[*binding as usize - 18],
                };
                Some((*binding, buffer))
            };
            let entries: Vec<_> = used.iter().filter_map(bind).collect();
            gpu.bind_group(&pipeline, &entries)
        });
        Stage { pipeline, groups }
    }

    fn stages<D: Dim>(&self, gpu: &GpuContext) -> Stages {
        let source = self.source::<D>();
        let stage = |entry: &str, used: &[u32]| self.stage(gpu, &source, entry, used);
        Stages {
            locate: stage("locate", &[0, 1, 2]),
            mark: stage("mark", &[0, 3, 5]),
            list: stage("list", &[0, 5, 6, 7]),
            scatter: stage("scatter", &[0, 1, 3, 4, 5, 6, 8, 16]),
            collect: stage("collect", &[0, 5, 6, 8, 9, 10, 11, 16, 17, 18]),
            gather: stage("gather", &[0, 1, 4, 9, 10, 11, 12, 17, 18]),
            show: stage("show", &[0, 1, 13, 14, 15]),
        }
    }

    fn free_stages<D: Dim>(&self, gpu: &GpuContext) -> FreeStages {
        let source = self.source::<D>();
        let stage = |entry: &str, used: &[u32]| self.stage(gpu, &source, entry, used);
        FreeStages {
            ride: stage("ride", &[0, 11, 18, 19]),
            weigh: stage("weigh", &[0, 5, 6, 9, 10, 11, 17, 18, 19]),
            answer: stage("answer", &[10, 11, 18, 19]),
            answer_last: stage("answer_last", &[10, 11, 18, 19]),
            slide: stage("slide", &[0, 5, 6, 9, 10, 11, 17, 18]),
        }
    }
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
    grid: Grid,
    stages: Stages,
    bodies: Option<Bodies<D>>,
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

        let mass = (0..start.len())
            .map(|i| {
                let material = &settings.materials[start.materials[i] as usize];
                f64::from(material.density) * f64::from(start.volumes[i])
            })
            .sum();
        let grid = Grid {
            marks,
            lists,
            parts,
            nodes,
            room_parts,
            rooms,
        };
        let buffers = Buffers {
            space: &space,
            states: &states,
            sort: &sort,
            grid: &grid,
            groups: &groups,
            pushes: &pushes,
            around: &around,
            shown: [&positions, &velocities, &labels],
            bodies: None,
        };
        let stages = buffers.stages::<D>(gpu);
        let matter = Self {
            marks: PrefixSum::new(gpu, &grid.marks, 2 * blocks + 1),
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
            grid,
            stages,
            bodies: None,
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

    /// The obstacles, where they are now. Those of bodies that matter moves are where the program
    /// has put them last.
    pub fn obstacles(&self) -> &[Obstacle<D>] {
        &self.obstacles
    }

    /// Change the obstacles from the next step on.
    ///
    /// Fails if there are too many or one makes no sense, and changes nothing then.
    pub fn set_obstacles(&mut self, obstacles: &[Obstacle<D>]) -> Result<(), MatterError> {
        check_obstacles(obstacles)?;
        self.obstacles = obstacles.to_vec();
        if let Some(free) = &mut self.bodies {
            free.bodies.clear();
            free.fresh = true;
        }
        Ok(())
    }

    /// Change the obstacles from the next step on, and let matter move some of them.
    ///
    /// Matter finds the speed of a body together with its own step. What little is left over, a
    /// body gets in the next step, also if this was called in between. So bodies should keep their
    /// numbers. [`Matter::read_bodies`] says where they are. If a physics engine moves them, too,
    /// give it the push from there, and then call this with where they are after its step.
    ///
    /// Fails if there are too many obstacles or bodies, or one makes no sense, and changes nothing
    /// then.
    pub fn set_bodies(
        &mut self,
        gpu: &GpuContext,
        obstacles: &[Obstacle<D>],
        bodies: &[Body<D>],
    ) -> Result<(), MatterError> {
        check_obstacles(obstacles)?;
        if bodies.len() > MAX_OBSTACLES {
            return Err(MatterError::Obstacles(bodies.len()));
        }
        if let Some(bad) = bodies.iter().position(|body| !body.check(obstacles)) {
            return Err(MatterError::Body(bad));
        }
        self.obstacles = obstacles.to_vec();
        match &mut self.bodies {
            Some(free) => {
                free.bodies = bodies.to_vec();
                free.fresh = true;
            }
            None => self.connect_bodies(gpu, bodies),
        }
        Ok(())
    }

    /// Set up the stages again, with those for bodies.
    fn connect_bodies(&mut self, gpu: &GpuContext, bodies: &[Body<D>]) {
        let frees = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("matter-frees"),
            size: size_of::<Frees>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let movers = gpu.storage_buffer("matter-movers", MOVERS as u32 / 4);
        let pushes = (PUSHED * NUMBERS + BODY_SUMS) * 2;
        self.pushes = gpu.storage_buffer("matter-pushes", pushes as u32);
        let buffers = Buffers {
            space: &self.space,
            states: &self.states,
            sort: &self.sort,
            grid: &self.grid,
            groups: &self.groups,
            pushes: &self.pushes,
            around: &self.around,
            shown: [&self.positions, &self.velocities, &self.labels],
            bodies: Some([&movers, &frees]),
        };
        self.stages = buffers.stages::<D>(gpu);
        self.bodies = Some(Bodies {
            bodies: bodies.to_vec(),
            stages: buffers.free_stages::<D>(gpu),
            frees,
            movers,
            fresh: true,
        });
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
        let time_step = f64::from(self.settings.time_step);
        // A push of all the matter at once, at the speed of a cell in each step, fits a thousand
        // times. Powers of two don't round anything.
        let most = self.mass * f64::from(self.settings.cell) / time_step;
        let scale = libm::exp2(libm::floor(50.0 - libm::log2(most)));
        // What waits for bodies stays, unless it was counted in another way.
        let kept = scale == self.pushed.1;
        let ended = (PUSHED + MAX_OBSTACLES) * NUMBERS * 2 * size_of::<u32>();
        let ended = (kept && self.bodies.is_some()).then_some(ended as u64);
        encoder.clear_buffer(&self.pushes, 0, ended);
        self.pushed = (time_step * f64::from(steps), scale);

        let lean_scale = self.lean_scale();
        let fresh = self.bodies.as_mut().is_some_and(|free| {
            let mut frees = Frees {
                count: free.bodies.len() as u32,
                scale: lean_scale,
                ..Default::default()
            };
            for (record, body) in frees.bodies.iter_mut().zip(&free.bodies) {
                *record = body.record(self.settings.time_step);
            }
            gpu.record_write(encoder, &free.frees, &[frees]);
            std::mem::take(&mut free.fresh)
        });
        let moves = self
            .hand
            .is_some_and(|hand| wide::<D>(hand.velocity) != Vec3::ZERO)
            || (0..self.obstacles.len())
                .any(|i| self.obstacles[i].moves() && self.holder(i).is_none());
        let blocks = self.settings.grid_len() as u32 / 64;
        for step in 0..steps {
            if step == 0 || moves || (fresh && step == 1) {
                let mut around = self.around(f64::from(step) * time_step, scale as f32);
                around.first = u32::from(fresh && step == 0);
                let used = around.count as usize * size_of::<crate::obstacle::Record>();
                let used = offset_of!(Around, obstacles) + used;
                gpu.record_write(encoder, &self.around, &bytemuck::bytes_of(&around)[..used]);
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
            if let Some(free) = &self.bodies {
                bind(&mut pass, &free.stages.ride);
                pass.dispatch_workgroups(1, 1, 1);
            }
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
            if let Some(free) = &self.bodies {
                let count = free.bodies.len() as u32;
                for round in 0..ROUNDS {
                    bind(&mut pass, &free.stages.weigh);
                    pass.dispatch_workgroups_indirect(&self.groups, 0);
                    let last = round + 1 == ROUNDS;
                    let answer = if last {
                        &free.stages.answer_last
                    } else {
                        &free.stages.answer
                    };
                    bind(&mut pass, answer);
                    pass.dispatch_workgroups(count, 1, 1);
                }
                bind(&mut pass, &free.stages.slide);
                pass.dispatch_workgroups_indirect(&self.groups, 0);
            }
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
        for i in 0..self.obstacles.len() {
            if self.holder(i).is_none() {
                self.obstacles[i] = self.obstacles[i].after(f64::from(steps) * time_step);
            }
        }
    }

    /// The body that an obstacle belongs to.
    fn holder(&self, obstacle: usize) -> Option<usize> {
        let bodies = &self.bodies.as_ref()?.bodies;
        bodies
            .iter()
            .position(|body| body.parts.contains(&obstacle))
    }

    /// How many whole numbers a kilogram is, or one that is a metre away from what it turns about.
    fn lean_scale(&self) -> f32 {
        let sides = (0..D::AXES).map(|axis| {
            let side = f64::from(self.settings.cells[axis]) * f64::from(self.settings.cell);
            side * side
        });
        let most = self.mass * sides.sum::<f64>().max(1.0);
        libm::exp2(libm::floor(60.0 - libm::log2(most))) as f32
    }

    fn around(&self, time: f64, scale: f32) -> Around {
        let mut around = Around {
            count: self.obstacles.len() as u32,
            scale,
            ..Default::default()
        };
        for (i, obstacle) in self.obstacles.iter().enumerate() {
            let holder = self.holder(i);
            let now = match holder {
                Some(_) => *obstacle,
                None => obstacle.after(time),
            };
            around.obstacles[i] = now.record();
            // The first axis has room for the number of its body.
            around.obstacles[i].axes[0][3] = holder.map_or(0.0, |body| body as f32 + 1.0);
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
        let vector = |first: usize| self.mean_push(&words, first);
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

    /// Three of the sums in `pushes`, on average over the steps.
    fn mean_push(&self, words: &[u32], first: usize) -> Vec3 {
        let (time, scale) = self.pushed;
        Vec3::from_array(std::array::from_fn(|axis| {
            let i = 2 * (first + axis);
            let whole = (u64::from(words[i + 1]) << 32 | u64::from(words[i])).cast_signed();
            if time > 0.0 {
                (whole as f64 / scale / time) as f32
            } else {
                0.0
            }
        }))
    }

    /// Wait for the GPU and read where the bodies are, and what matter did to them on average over
    /// the steps of the last [`Matter::encode`].
    pub fn read_bodies(&self, gpu: &GpuContext) -> Result<Vec<Moved<D>>, MatterError> {
        let Some(free) = &self.bodies else {
            return Ok(vec![]);
        };
        let count = free.bodies.len();
        if free.fresh || count == 0 {
            let still = |body: &Body<D>| Moved {
                centre: body.centre,
                velocity: body.velocity,
                spin: body.spin,
                turned: Vec3::ZERO,
                push: Push::default(),
            };
            return Ok(free.bodies.iter().map(still).collect());
        }
        let movers: Vec<Mover> = read_buffer(gpu, &free.movers, count)?;
        let sums = (PUSHED + MAX_OBSTACLES) * NUMBERS * 2;
        let words: Vec<u32> = read_buffer(gpu, &self.pushes, sums)?;
        let push = |body: usize| {
            let first = (PUSHED + body) * NUMBERS;
            Push {
                force: self.mean_push(&words, first),
                torque: self.mean_push(&words, first + 3),
            }
        };
        let movers = movers.iter().enumerate();
        let time_step = self.settings.time_step;
        Ok(movers
            .map(|(i, mover)| mover.moved(push(i), time_step))
            .collect())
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
