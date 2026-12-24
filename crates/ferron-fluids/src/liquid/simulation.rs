//! The liquid itself, and the order of a step.

use ferron_core::Dim;
use ferron_core::glam::Vec3;
use ferron_gpu::{GpuContext, GpuError, PrefixSum, prelude, read_buffer};
use ferron_grid::{Grid, GridError, GridSettings};
use wgpu::util::DeviceExt as _;

use super::fill::Fill;
use super::kernel::REACH;
use super::settings::{
    LiquidError, LiquidSettings, PARKED, Pressure, Uniform, at_most, finite, most_neighbours,
    narrow, widen,
};
use super::solid::{Free, Freedom, Load, MAX_SOLIDS, Motion, Pose, Solid};

/// Most particles that taps let in during a step.
const MAX_SPOUTS: usize = 4096;

/// Most rounds for viscosity.
const MAX_THICK_ROUNDS: u32 = 60;

/// How far each round of the pressure solver goes towards the pressure that would be right if the
/// neighbours kept theirs. It has to stay below one divided by the largest eigenvalue of the
/// scaled system, which is 2.2 for a square pattern, 2.8 for a cubic one, and up to 3.6 when
/// particles are a quarter of their distance out of place.
const RELAXATION: f32 = 0.27;

/// The limits a device needs for `count` particles, and `samples` on all solids together.
pub fn required_limits<D: Dim>(count: u32, samples: u32) -> wgpu::Limits {
    let base = ferron_grid::required_limits::<D>(count.max(samples));
    let list = u64::from(count.next_multiple_of(32)) * u64::from(most_neighbours::<D>()) * 4;
    let most = list.max(u64::from(samples) * 16);
    wgpu::Limits {
        max_buffer_size: base.max_buffer_size.max(most),
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(most),
        max_storage_buffers_per_shader_stage: 8,
        ..base
    }
}

/// How much work the last step was.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Effort {
    /// Rounds of the solver for the pressure.
    pub pressure_rounds: u32,
    /// Rounds of the one that shifts the particles where they are too dense.
    pub shift_rounds: u32,
    /// Rounds of the one for viscosity.
    pub viscosity_rounds: u32,
    /// By how much the pressure lets the liquid get denser in a step, as a fraction. The root of
    /// the mean square over all particles.
    pub growth: f32,
    /// By how much it is still too dense after the shifts, in the same way.
    pub density_error: f32,
}

/// The passes, named like their functions in the shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Queue,
    Pour,
    Foresee,
    Place,
    Arrange,
    Gather,
    Look,
    Fit,
    AimRate,
    Grasp,
    Haul,
    Brace,
    PressRate,
    Tug,
    Heave,
    Shove,
    Carry,
    CorrectRate,
    JudgeRate,
    FinishRate,
    TugLast,
    HeaveLast,
    ShoveLast,
    CarryLast,
    Drive,
    Feel,
    Adopt,
    Cling,
    Answer,
    HoldBack,
    Give,
    Lend,
    Thicken,
    SetOut,
    JudgeStart,
    HoldCourse,
    GiveCourse,
    ShoveCourse,
    Apply,
    Weigh,
    JudgeWay,
    Follow,
    JudgeRest,
    Turn,
    AimShift,
    Press,
    Correct,
    Judge,
    FinishShift,
    Stop,
    Bear,
    Tally,
    Ride,
    MoveOn,
    Leap,
    Measure,
    Descend,
    Settle,
    Stay,
}

/// How often a pass runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Per {
    Particle,
    Sample,
    Solid,
    Step,
}

impl Pass {
    const ALL: [Self; 59] = [
        Self::Queue,
        Self::Pour,
        Self::Foresee,
        Self::Place,
        Self::Arrange,
        Self::Gather,
        Self::Look,
        Self::Fit,
        Self::AimRate,
        Self::Grasp,
        Self::Haul,
        Self::Brace,
        Self::PressRate,
        Self::Tug,
        Self::Heave,
        Self::Shove,
        Self::Carry,
        Self::CorrectRate,
        Self::JudgeRate,
        Self::FinishRate,
        Self::TugLast,
        Self::HeaveLast,
        Self::ShoveLast,
        Self::CarryLast,
        Self::Drive,
        Self::Feel,
        Self::Adopt,
        Self::Cling,
        Self::Answer,
        Self::HoldBack,
        Self::Give,
        Self::Lend,
        Self::Thicken,
        Self::SetOut,
        Self::JudgeStart,
        Self::HoldCourse,
        Self::GiveCourse,
        Self::ShoveCourse,
        Self::Apply,
        Self::Weigh,
        Self::JudgeWay,
        Self::Follow,
        Self::JudgeRest,
        Self::Turn,
        Self::AimShift,
        Self::Press,
        Self::Correct,
        Self::Judge,
        Self::FinishShift,
        Self::Stop,
        Self::Bear,
        Self::Tally,
        Self::Ride,
        Self::MoveOn,
        Self::Leap,
        Self::Measure,
        Self::Descend,
        Self::Settle,
        Self::Stay,
    ];

    /// The function, the numbers of the bindings it uses, and how often it runs. 0 is the grid,
    /// 1 the settings, and the rest are in [`Buffers::get`].
    fn plan(self) -> (&'static str, &'static [u32], Per) {
        use Per::{Particle, Sample, Solid, Step};
        match self {
            Self::Queue => ("queue", &[1, 4, 33], Particle),
            Self::Pour => ("pour", &[1, 2, 3, 4, 5, 33, 34], Particle),
            Self::Foresee => ("foresee", &[1, 27, 36, 37], Step),
            Self::Place => ("place", &[1, 25, 26, 27, 28], Sample),
            Self::Arrange => ("arrange", &[1, 18, 19, 25, 26, 27, 29, 39], Sample),
            Self::Gather => ("gather", &[1, 2, 3, 4, 5, 6, 8, 9, 10], Particle),
            Self::Look => ("look", &[0, 1, 7, 8, 11, 12, 13, 18, 19, 20], Particle),
            Self::Fit => ("fit", &[0, 1, 8, 9, 11, 13, 18, 19, 35], Particle),
            Self::AimRate => ("aim_rate", &[0, 1, 8, 9, 11, 13, 17, 18, 19], Particle),
            Self::Grasp => ("grasp", &[0, 1, 7, 8, 18, 26, 29, 37, 38], Sample),
            Self::Haul => ("haul", &[31, 37, 38], Solid),
            Self::Brace => ("brace", &[0, 1, 8, 11, 13, 18, 26, 29, 37], Particle),
            Self::Tug => ("tug", &[0, 1, 7, 8, 14, 17, 18, 29, 30, 38], Sample),
            Self::Heave => ("heave", &[17, 25, 26, 27, 31, 37, 38], Solid),
            Self::Cling => ("cling", &[0, 1, 7, 8, 18, 19, 26, 29, 37, 40], Sample),
            Self::Answer => ("answer", &[25, 26, 27, 31, 37, 40, 41], Solid),
            Self::HoldBack => ("hold_back", &[0, 1, 7, 8, 9, 18, 19, 29, 38, 40], Sample),
            Self::Give => ("give", &[25, 26, 27, 31, 37, 38, 41], Solid),
            Self::Lend => ("lend", &[1, 19, 39], Sample),
            Self::HoldCourse => ("hold_course", &[0, 1, 7, 8, 17, 18, 19, 22, 29, 38], Sample),
            Self::GiveCourse => ("give_course", &[17, 25, 26, 27, 31, 37, 38, 41], Solid),
            Self::Shove | Self::ShoveCourse => ("shove", &[1, 17, 18, 26, 29, 37, 39], Sample),
            Self::Carry => ("carry", &[0, 1, 8, 11, 13, 15, 17, 18, 39], Particle),
            Self::TugLast => ("tug_last", &[0, 1, 7, 8, 14, 18, 29, 30, 38], Sample),
            Self::HeaveLast => ("heave_last", &[25, 26, 27, 31, 37, 38], Solid),
            Self::ShoveLast => ("shove_last", &[1, 18, 26, 29, 37, 39], Sample),
            Self::CarryLast => ("carry_last", &[0, 1, 8, 11, 13, 18, 39], Particle),
            Self::PressRate | Self::Press => {
                ("press", &[0, 1, 8, 11, 12, 13, 14, 15, 17], Particle)
            }
            Self::CorrectRate | Self::Correct => {
                ("correct", &[0, 1, 8, 11, 12, 13, 14, 15, 16, 17], Particle)
            }
            Self::JudgeRate | Self::Judge => ("judge", &[1, 16, 17], Step),
            Self::FinishRate => ("finish_rate", &[0, 1, 8, 9, 10, 11, 12, 13, 14], Particle),
            Self::Drive => ("drive", &[0, 1, 8, 9, 11, 13, 15, 18, 19, 35], Particle),
            Self::Feel => ("feel", &[0, 1, 7, 8, 9, 18, 19, 29, 30, 35], Sample),
            Self::Adopt => ("adopt", &[1, 9, 10, 14, 15], Particle),
            Self::Thicken => ("thicken", &[0, 1, 8, 9, 11, 13, 18, 19, 21, 24], Particle),
            Self::SetOut => ("set_out", &[1, 9, 16, 21, 22, 24], Particle),
            Self::JudgeStart => ("judge_start", &[1, 16, 17], Step),
            Self::Apply => ("apply", &[0, 1, 8, 11, 13, 17, 18, 22, 23, 39], Particle),
            Self::Weigh => ("weigh", &[1, 16, 17, 22, 23], Particle),
            Self::JudgeWay => ("judge_way", &[1, 16, 17], Step),
            Self::Follow => ("follow", &[1, 9, 16, 17, 21, 22, 23, 24], Particle),
            Self::JudgeRest => ("judge_rest", &[1, 16, 17], Step),
            Self::Turn => ("turn", &[1, 17, 21, 22, 24], Particle),
            Self::AimShift => ("aim_shift", &[0, 1, 8, 9, 10, 11, 12, 13, 14, 17], Particle),
            Self::FinishShift => ("finish_shift", &[0, 1, 8, 10, 11, 12, 13, 14, 15], Particle),
            Self::Stop => ("stop", &[0, 1, 8, 9, 10, 11, 13, 15, 18, 19], Particle),
            Self::Bear => ("bear", &[0, 1, 7, 8, 13, 18, 29, 30], Sample),
            Self::Tally => ("tally", &[25, 26, 27, 30, 31, 32, 37], Solid),
            Self::Ride => ("ride", &[1, 27, 36, 37], Step),
            Self::MoveOn => ("move_on", &[0, 1, 2, 3, 4, 5, 8, 9, 10, 15], Particle),
            Self::Leap => ("leap", &[1, 2, 3, 4], Particle),
            Self::Measure => ("measure", &[0, 1, 8, 11, 12, 13, 18], Particle),
            Self::Descend => ("descend", &[0, 1, 8, 11, 12, 13, 15, 18], Particle),
            Self::Settle => ("settle", &[1, 8, 9, 15], Particle),
            Self::Stay => ("stay", &[0, 1, 2, 3, 4, 5, 8, 9], Particle),
        }
    }

    /// Which of the three solvers it belongs to, which keep their own counts.
    fn solver(self) -> usize {
        match self {
            Self::AimRate
            | Self::PressRate
            | Self::Tug
            | Self::Heave
            | Self::Shove
            | Self::Carry
            | Self::CorrectRate
            | Self::JudgeRate => 0,
            Self::JudgeStart
            | Self::HoldCourse
            | Self::GiveCourse
            | Self::ShoveCourse
            | Self::Apply
            | Self::Weigh
            | Self::JudgeWay
            | Self::Follow
            | Self::JudgeRest
            | Self::Turn => 2,
            _ => 1,
        }
    }
}

/// Buffers by the number of their binding in `common.wgsl`.
struct Buffers {
    slots: Vec<Option<wgpu::Buffer>>,
    /// Binding 17, for each of the solvers.
    controls: [wgpu::Buffer; 3],
}

impl Buffers {
    fn get(&self, binding: u32, solver: usize) -> &wgpu::Buffer {
        if binding == 17 {
            return &self.controls[solver];
        }
        self.slots[binding as usize]
            .as_ref()
            .expect("every binding in a plan has a buffer")
    }
}

/// The solids, and what is known about them on the CPU.
struct Solids<D: Dim> {
    solids: Vec<Solid<D>>,
    samples: u32,
    grid: Grid<D>,
    /// Whether they have to be sorted into their grid again.
    moved: bool,
    /// Those that are somewhere else than the GPU thinks.
    stale: Vec<bool>,
    /// Whether the liquid moves some of them, and whether the GPU knows how.
    float: bool,
    told: bool,
}

impl<D: Dim> Solids<D> {
    fn floats(&self) -> bool {
        self.solids.iter().any(|solid| solid.free.is_some())
    }
}

/// Lets particles of a tap out at the right moments.
#[derive(Clone, Copy, Debug, Default)]
struct Flow {
    /// How far the last layer has come.
    since: f32,
}

/// Liquids in a tank on the GPU.
pub struct Liquid<D: Dim> {
    settings: LiquidSettings<D>,
    count: u32,
    grid: Grid<D>,
    solids: Solids<D>,
    buffers: Buffers,
    queue: PrefixSum,
    pipelines: Vec<wgpu::ComputePipeline>,
    groups: Vec<wgpu::BindGroup>,
    flows: Vec<Flow>,
    steps: u64,
}

fn storage(gpu: &GpuContext, label: &str, contents: &[u8]) -> wgpu::Buffer {
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
}

/// The parking lot is a part of the grid below the tank, so that parked particles are nobody's
/// neighbours, and don't crowd in one cell.
struct Parking {
    /// How many fit next to each other along x and z.
    rows: [u32; 2],
    height: f32,
}

impl Parking {
    fn new<D: Dim>(settings: &LiquidSettings<D>, count: u32) -> Self {
        let fit = |axis: usize| ((settings.size[axis] / settings.spacing) as u32).max(1);
        let rows = [fit(0), if D::AXES == 3 { fit(2) } else { 1 }];
        let layers = count.div_ceil(rows[0].saturating_mul(rows[1]).max(1));
        Self {
            rows,
            // Out of reach of the tank.
            height: (layers as f32 + 2.0 * REACH + 2.0) * settings.spacing,
        }
    }

    /// The highest corner of the lot.
    fn top<D: Dim>(settings: &LiquidSettings<D>) -> Vec3 {
        let gap = (2.0 * REACH + 1.0) * settings.spacing;
        widen::<D>(settings.lower) - Vec3::new(0.0, gap, 0.0)
    }

    fn place<D: Dim>(&self, settings: &LiquidSettings<D>, number: u32) -> D::Vec {
        let [across, deep] = self.rows;
        let spot = Vec3::new(
            (number % across) as f32 + 0.5,
            -((number / (across * deep)) as f32 + 0.5),
            ((number / across) % deep) as f32 + 0.5,
        );
        narrow::<D>(Self::top(settings) + spot * settings.spacing)
    }
}

/// The space of the settings, with room to park if some particles need that.
fn space<D: Dim>(settings: &LiquidSettings<D>, parking: Option<&Parking>) -> GridSettings<D> {
    let mut grid = settings.grid();
    if let Some(parking) = parking {
        grid.lower[1] -= parking.height;
        grid.size[1] += parking.height;
    }
    grid
}

impl<D: Dim> Liquid<D> {
    /// Fill a tank.
    ///
    /// Particles of the kind [`PARKED`] wait for a [`Tap`](super::Tap). Settings with taps or
    /// drains can't wrap around along y.
    ///
    /// Fails if the settings, the liquid or the solids make no sense, or the device doesn't meet
    /// [`required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: LiquidSettings<D>,
        fill: &Fill<D>,
        solids: &[Solid<D>],
    ) -> Result<Self, LiquidError> {
        settings.check()?;
        check_fill(fill, &settings)?;
        at_most("solids", solids.len(), 0, MAX_SOLIDS)?;
        let count = u32::try_from(fill.len()).unwrap_or(u32::MAX);
        let samples: usize = solids.iter().map(|solid| solid.samples.len()).sum();
        let samples = u32::try_from(samples).unwrap_or(u32::MAX);
        for solid in solids {
            at_most("samples of a solid", solid.samples.len(), 1, 1 << 24)?;
            check_motion(&solid.motion)?;
            if let Some(free) = &solid.free {
                check_free(free, settings.pressure)?;
            }
            for sample in &solid.samples {
                finite::<D>("sample", *sample)?;
            }
        }
        let limits = required_limits::<D>(count, samples);
        gpu.require_limits(&limits).map_err(GridError::from)?;

        let parking = Parking::new(&settings, count);
        let parks = parks(&settings, fill)?;
        let grid_settings = space(&settings, parks.then_some(&parking));
        let grid = Grid::new(gpu, &grid_settings, count)?;
        let solids = Solids {
            grid: Grid::new(gpu, &grid_settings, samples.max(1))?,
            solids: solids.to_vec(),
            samples,
            moved: true,
            stale: vec![true; solids.len()],
            float: solids.iter().any(|solid| solid.free.is_some()),
            told: false,
        };

        let positions: Vec<D::Vec> = (0..count)
            .zip(fill.positions.iter().zip(&fill.kinds))
            .map(|(number, (position, kind))| {
                if *kind == PARKED {
                    parking.place(&settings, number)
                } else {
                    *position
                }
            })
            .collect();
        // A grid holds fewer than 2^24 particles, so their numbers fit above the kind.
        let labels: Vec<u32> = (0..count)
            .zip(&fill.kinds)
            .map(|(number, kind)| number << 8 | kind)
            .collect();
        let buffers = buffers(gpu, &settings, fill, &positions, &labels, &solids, &grid);
        let axes = match D::AXES {
            2 => include_str!("shaders/plane.wgsl"),
            _ => include_str!("shaders/space.wgsl"),
        };
        let source = [
            &prelude::<D>(),
            ferron_grid::WGSL,
            axes,
            include_str!("shaders/common.wgsl"),
            include_str!("shaders/step.wgsl"),
            include_str!("shaders/pressure.wgsl"),
            include_str!("shaders/viscosity.wgsl"),
            include_str!("shaders/implicit.wgsl"),
            include_str!("shaders/solids.wgsl"),
            include_str!("shaders/free.wgsl"),
            include_str!("shaders/cling.wgsl"),
            include_str!("shaders/taps.wgsl"),
        ]
        .concat();
        let pipelines: Vec<_> = Pass::ALL
            .iter()
            .map(|pass| gpu.compute_pipeline(&source, pass.plan().0))
            .collect();
        let mut liquid = Self {
            flows: vec![Flow::default(); settings.taps.len()],
            queue: PrefixSum::new(gpu, buffers.get(33, 0), count),
            groups: vec![],
            settings,
            count,
            grid,
            solids,
            buffers,
            pipelines,
            steps: 0,
        };
        liquid.bind(gpu);
        Ok(liquid)
    }

    fn bind(&mut self, gpu: &GpuContext) {
        self.groups = Pass::ALL
            .iter()
            .zip(&self.pipelines)
            .map(|(pass, pipeline)| {
                let (_, bindings, _) = pass.plan();
                let bound: Vec<_> = bindings
                    .iter()
                    .map(|binding| (*binding, self.buffers.get(*binding, pass.solver())))
                    .collect();
                gpu.bind_group(pipeline, &bound)
            })
            .collect();
    }

    /// The settings in use.
    pub fn settings(&self) -> &LiquidSettings<D> {
        &self.settings
    }

    /// Change the settings from the next step on. The liquid stays where it is.
    ///
    /// The space, whether it wraps around, and the distance between particles can't change.
    ///
    /// Fails if the settings make no sense, and changes nothing then.
    pub fn set_settings(&mut self, settings: LiquidSettings<D>) -> Result<(), LiquidError> {
        settings.check()?;
        let same = settings.grid() == self.settings.grid();
        if !same {
            return Err(LiquidError::Setting {
                name: "spacing",
                value: settings.spacing,
                range: "the same as before, like the space",
            });
        }
        let wet = |s: &LiquidSettings<D>| !(s.taps.is_empty() && s.drains.is_empty());
        if wet(&settings) && !wet(&self.settings) {
            return Err(LiquidError::Count {
                name: "taps and drains",
                count: settings.taps.len() + settings.drains.len(),
                least: 0,
                most: 0,
            });
        }
        if self.solids.float {
            check_pressure(settings.pressure)?;
        }
        self.flows.resize(settings.taps.len(), Flow::default());
        self.settings = settings;
        Ok(())
    }

    /// The solids, where they are now. Those that the liquid moves are where the program last put
    /// them: see [`Liquid::read_motions`].
    pub fn solids(&self) -> &[Solid<D>] {
        &self.solids.solids
    }

    /// Put a solid somewhere else or change how it moves, from the next step on. Between two calls
    /// it keeps its velocities.
    pub fn set_motion(&mut self, solid: usize, motion: Motion<D>) -> Result<(), LiquidError> {
        check_motion(&motion)?;
        let slot = self
            .solids
            .solids
            .get_mut(solid)
            .ok_or(LiquidError::Solid(solid))?;
        if slot.motion != motion || slot.free.is_some() {
            slot.motion = motion;
            self.solids.moved = true;
            self.solids.stale[solid] = true;
        }
        Ok(())
    }

    /// Let the liquid move a solid from the next step on, or stop that.
    ///
    /// Fails with [`Pressure::PositionBased`], which has no pressures to push it with. A solid that
    /// stops being free is where the program last put it.
    pub fn set_free(&mut self, solid: usize, free: Option<Free<D>>) -> Result<(), LiquidError> {
        if let Some(free) = &free {
            check_free(free, self.settings.pressure)?;
        }
        let slot = self
            .solids
            .solids
            .get_mut(solid)
            .ok_or(LiquidError::Solid(solid))?;
        if slot.free != free {
            if free.is_none() {
                self.solids.stale[solid] = true;
                self.solids.moved = true;
            }
            slot.free = free;
            self.solids.float = self.solids.floats();
            self.solids.told = false;
        }
        Ok(())
    }

    /// Record `steps` steps.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        let uniform = Uniform::new(&self.settings, self.count, self.solids.samples)
            .with_relaxation(RELAXATION)
            .with_thick(self.thick())
            .with_parking(
                Parking::top(&self.settings),
                Parking::new(&self.settings, self.count).rows,
            );
        gpu.record_write(encoder, self.buffers.get(1, 0), &[uniform]);
        encoder.clear_buffer(self.buffers.get(32, 0), 0, None);
        if !self.solids.told {
            let solids = self.solids.solids.iter();
            let freedoms: Vec<_> = solids.map(|s| Freedom::new(s.free.as_ref())).collect();
            gpu.record_write(encoder, self.buffers.get(36, 0), &freedoms);
            self.solids.told = true;
        }
        for _ in 0..steps {
            self.encode_step(gpu, encoder);
        }
        if self.solids.samples > 0 && steps > 0 && !self.solids.float {
            self.run(encoder, &[Pass::Tally]);
        }
    }

    /// Whether to solve for viscosity. It pushes light solids much further than the liquid itself.
    fn thick(&self) -> bool {
        let most = if self.solids.float { 0.005 } else { 0.05 };
        self.settings.thicker_than(most)
    }

    fn encode_step(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let implicit = matches!(self.settings.pressure, Pressure::PositionBased { .. });
        self.encode_taps(gpu, encoder);
        if implicit {
            self.move_solids();
        }
        self.encode_solids(gpu, encoder);
        if implicit {
            self.run(encoder, &[Pass::Leap]);
        }
        self.grid.encode(gpu, encoder, self.buffers.get(2, 0));

        let mut passes = vec![Pass::Gather, Pass::Look];
        let float = self.solids.float;
        let explicit = !self.thick();
        let forces = |passes: &mut Vec<Pass>| {
            if self.settings.settling > 0.0 || self.settings.pulls() {
                passes.push(Pass::Fit);
            }
            passes.push(Pass::Drive);
            if explicit {
                passes.extend([Pass::Feel, Pass::Adopt]);
                return;
            }
            passes.push(Pass::Adopt);
            let give_in = [Pass::HoldBack, Pass::Give, Pass::ShoveLast, Pass::Lend];
            if float {
                passes.extend([Pass::Cling, Pass::Answer]);
                passes.extend(give_in);
            }
            passes.extend([Pass::Thicken, Pass::SetOut, Pass::JudgeStart]);
            for _ in 0..MAX_THICK_ROUNDS {
                if float {
                    passes.extend([Pass::HoldCourse, Pass::GiveCourse, Pass::ShoveCourse]);
                }
                passes.extend([
                    Pass::Apply,
                    Pass::Weigh,
                    Pass::JudgeWay,
                    Pass::Follow,
                    Pass::JudgeRest,
                    Pass::Turn,
                ]);
            }
            if float {
                passes.push(Pass::Arrange);
                passes.extend(give_in);
            }
            passes.push(Pass::Feel);
            if float {
                passes.push(Pass::Arrange);
            }
        };
        match self.settings.pressure {
            Pressure::DivergenceFree { most, .. } => {
                forces(&mut passes);
                passes.push(Pass::AimRate);
                if float {
                    passes.extend([Pass::Grasp, Pass::Haul, Pass::Brace]);
                }
                for _ in 0..most {
                    passes.push(Pass::PressRate);
                    if float {
                        passes.extend([Pass::Tug, Pass::Heave, Pass::Shove, Pass::Carry]);
                    }
                    passes.extend([Pass::CorrectRate, Pass::JudgeRate]);
                }
                passes.push(Pass::FinishRate);
                if float {
                    passes.extend([
                        Pass::TugLast,
                        Pass::HeaveLast,
                        Pass::ShoveLast,
                        Pass::CarryLast,
                    ]);
                }
                passes.push(Pass::AimShift);
                for _ in 0..most {
                    passes.extend([Pass::Press, Pass::Correct, Pass::Judge]);
                }
                passes.extend([Pass::FinishShift, Pass::Stop, Pass::Bear]);
                if float {
                    passes.extend([Pass::Tally, Pass::Ride]);
                }
                passes.push(Pass::MoveOn);
            }
            Pressure::PositionBased { rounds } => {
                for _ in 0..rounds {
                    passes.extend([Pass::Measure, Pass::Descend, Pass::Settle]);
                }
                forces(&mut passes);
                passes.push(Pass::Stay);
            }
        }
        self.run(encoder, &passes);
        if !implicit {
            self.move_solids();
        }
        self.steps += 1;
    }

    fn move_solids(&mut self) {
        for (solid, stale) in self.solids.solids.iter_mut().zip(&mut self.solids.stale) {
            if !solid.motion.still() && solid.free.is_none() {
                solid.motion = solid.motion.after(self.settings.time_step);
                self.solids.moved = true;
                *stale = true;
            }
        }
    }

    /// Bring the samples of solids to where they are now.
    fn encode_solids(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if self.solids.samples == 0 || !(self.solids.moved || self.solids.float) {
            return;
        }
        // The GPU knows better where the others are.
        let mut first = 0;
        for run in self.solids.stale.chunk_by(|a, b| a == b) {
            let next = first + run.len();
            if run[0] {
                let solids = self.solids.solids[first..next].iter();
                let poses: Vec<Pose> = solids.map(|s| s.pose(&s.motion)).collect();
                gpu.record_write_at(encoder, self.buffers.get(27, 0), first, &poses);
            }
            first = next;
        }
        self.solids.stale.fill(false);
        if self.solids.float {
            self.run(encoder, &[Pass::Foresee]);
        }
        self.run(encoder, &[Pass::Place]);
        self.solids
            .grid
            .encode(gpu, encoder, self.buffers.get(28, 0));
        self.run(encoder, &[Pass::Arrange]);
        // Velocities count, too, so one that just stopped has to be brought up to date once more.
        self.solids.moved = false;
    }

    /// Let in what the taps give during this step.
    fn encode_taps(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut spouts = vec![];
        for (tap, flow) in self.settings.taps.iter().zip(&mut self.flows) {
            let spacing = self.settings.spacing;
            let velocity = widen::<D>(tap.velocity);
            let speed = velocity.length();
            let ahead = velocity / speed;
            flow.since += speed * self.settings.time_step;
            while flow.since >= spacing {
                flow.since -= spacing;
                let middle = widen::<D>(tap.at) + ahead * flow.since;
                for offset in opening::<D>(ahead, tap.radius, spacing) {
                    spouts.push(Spout {
                        place: (middle + offset).extend(0.0).to_array(),
                        velocity: velocity.extend(0.0).to_array(),
                        kind: tap.kind,
                        _pad: [0; 3],
                    });
                }
            }
        }
        spouts.truncate(MAX_SPOUTS);
        if spouts.is_empty() {
            return;
        }
        let target = self.buffers.get(34, 0);
        gpu.record_write(encoder, target, &[spouts.len() as u32, 0, 0, 0]);
        // After the count, which takes a third of a spout.
        let words: &[u32] = bytemuck::cast_slice(&spouts);
        gpu.record_write_at(encoder, target, 4, words);
        self.run(encoder, &[Pass::Queue]);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("liquid-queue"),
            timestamp_writes: None,
        });
        self.queue.encode(&mut pass);
        drop(pass);
        self.run(encoder, &[Pass::Pour]);
    }

    fn run(&self, encoder: &mut wgpu::CommandEncoder, passes: &[Pass]) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("liquid"),
            timestamp_writes: None,
        });
        for step in passes {
            let groups = match step.plan().2 {
                Per::Particle => self.count.div_ceil(256),
                Per::Sample => self.solids.samples.div_ceil(256),
                Per::Solid => self.solids.solids.len() as u32,
                Per::Step => 1,
            };
            if groups > 0 {
                pass.set_pipeline(&self.pipelines[*step as usize]);
                pass.set_bind_group(0, &self.groups[*step as usize], &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
    }

    /// How many particles there are, with the parked ones.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// How many steps were recorded.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Where the particles are: `AXES` packed `f32` for each. Their order changes with every
    /// step, and is the same in all buffers.
    pub fn positions(&self) -> &wgpu::Buffer {
        self.buffers.get(2, 0)
    }

    /// How fast they move, laid out like [`Liquid::positions`].
    pub fn velocities(&self) -> &wgpu::Buffer {
        self.buffers.get(3, 0)
    }

    /// One `u32` for each particle: its kind in the lowest 8 bits, or [`PARKED`], and above that
    /// its number in the [`Fill`] it came from.
    pub fn labels(&self) -> &wgpu::Buffer {
        self.buffers.get(4, 0)
    }

    /// Two `f32` for each particle. The first is the pressure in pascals during the last step, and
    /// the second only helps the solver.
    ///
    /// With surface tension this includes how strongly the liquid pulls itself together, the same
    /// for all particles inside it. Particles that touch a solid carry its share, too, so theirs
    /// is higher. All zero with [`Pressure::PositionBased`], which has no pressures.
    pub fn pressures(&self) -> &wgpu::Buffer {
        self.buffers.get(5, 0)
    }

    /// What the liquid did to each solid during the last [`Liquid::encode`]: 8 `f32` for each, the
    /// impulse with one unused number, and the same for turning around its origin.
    ///
    /// With [`Pressure::PositionBased`] the part from pressure is missing.
    pub fn loads(&self) -> &wgpu::Buffer {
        self.buffers.get(32, 0)
    }

    /// Wait for the GPU and read [`Liquid::loads`].
    pub fn read_loads(&self, gpu: &GpuContext) -> Result<Vec<Load>, GpuError> {
        let count = self.solids.solids.len();
        if count == 0 {
            return Ok(vec![]);
        }
        let raw: Vec<[f32; 8]> = read_buffer(gpu, self.loads(), count)?;
        Ok(raw
            .iter()
            .map(|[x, y, z, _, a, b, c, _]| Load {
                impulse: Vec3::new(*x, *y, *z),
                turning: Vec3::new(*a, *b, *c),
            })
            .collect())
    }

    /// Wait for the GPU and see where the solids are and how they move, also those that the liquid
    /// moves.
    pub fn read_motions(&self, gpu: &GpuContext) -> Result<Vec<Motion<D>>, GpuError> {
        let mut motions: Vec<_> = self
            .solids
            .solids
            .iter()
            .map(|solid| solid.motion)
            .collect();
        if !self.solids.float {
            return Ok(motions);
        }
        let poses: Vec<Pose> = read_buffer(gpu, self.buffers.get(27, 0), motions.len())?;
        for (number, motion) in motions.iter_mut().enumerate() {
            if self.solids.solids[number].free.is_some() && !self.solids.stale[number] {
                *motion = poses[number].motion();
            }
        }
        Ok(motions)
    }

    /// Wait for the GPU and see how hard the last step was.
    pub fn read_effort(&self, gpu: &GpuContext) -> Result<Effort, GpuError> {
        let read = |solver: usize| -> Result<[u32; 8], GpuError> {
            let words = read_buffer(gpu, &self.buffers.controls[solver], 8)?;
            Ok(std::array::from_fn(|i| words[i]))
        };
        let [rate, shift, viscosity] = [read(0)?, read(1)?, read(2)?];
        Ok(Effort {
            pressure_rounds: rate[1],
            shift_rounds: shift[1],
            viscosity_rounds: viscosity[1],
            growth: f32::from_bits(rate[2]),
            density_error: f32::from_bits(shift[2]),
        })
    }
}

/// `Spout` in `taps.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Spout {
    place: [f32; 4],
    velocity: [f32; 4],
    kind: u32,
    _pad: [u32; 3],
}

const _: () = assert!(size_of::<Spout>() == 48);

/// Places for a layer of particles across a round opening, as seen from its middle.
fn opening<D: Dim>(ahead: Vec3, radius: f32, spacing: f32) -> Vec<Vec3> {
    let side = if D::AXES == 2 {
        Vec3::new(-ahead.y, ahead.x, 0.0)
    } else {
        ahead.any_orthonormal_vector()
    };
    let up = if D::AXES == 2 {
        Vec3::ZERO
    } else {
        ahead.cross(side)
    };
    let most = libm::ceilf(radius / spacing) as i32;
    let deep = if D::AXES == 2 { 0..=0 } else { -most..=most };
    let mut places = vec![];
    for j in deep {
        for i in -most..=most {
            let [x, y] = [i as f32 * spacing, j as f32 * spacing];
            // The outer half of a particle belongs to the opening, too.
            if libm::hypotf(x, y) <= (radius - spacing / 2.0).max(0.0) {
                places.push(side * x + up * y);
            }
        }
    }
    places
}

fn check_fill<D: Dim>(fill: &Fill<D>, settings: &LiquidSettings<D>) -> Result<(), LiquidError> {
    let len = fill.positions.len();
    if fill.velocities.len() != len || fill.kinds.len() != len {
        return Err(LiquidError::Lengths {
            positions: len,
            velocities: fill.velocities.len(),
            kinds: fill.kinds.len(),
        });
    }
    let known = settings.liquids.len() as u32;
    match fill.kinds.iter().find(|&&k| k >= known && k != PARKED) {
        Some(kind) => Err(LiquidError::Kind(*kind)),
        None => Ok(()),
    }
}

fn check_motion<D: Dim>(motion: &Motion<D>) -> Result<(), LiquidError> {
    finite::<D>("place", motion.place)?;
    finite::<D>("velocity", motion.velocity)?;
    finite::<ferron_core::D3>("spin", motion.spin)?;
    let turn = motion.turn.length_squared();
    if (turn - 1.0).abs() < 1e-3 {
        Ok(())
    } else {
        Err(LiquidError::Setting {
            name: "turn",
            value: turn,
            range: "a quaternion of length 1",
        })
    }
}

fn check_pressure(pressure: Pressure) -> Result<(), LiquidError> {
    match pressure {
        Pressure::DivergenceFree { .. } => Ok(()),
        Pressure::PositionBased { .. } => Err(LiquidError::Free),
    }
}

fn check_free<D: Dim>(free: &Free<D>, pressure: Pressure) -> Result<(), LiquidError> {
    check_pressure(pressure)?;
    finite::<D>("inverse mass", free.inverse_mass)?;
    finite::<D>("centre of mass", free.middle)?;
    finite::<D>("pull", free.pull)?;
    finite::<ferron_core::D3>("twist", free.twist)?;
    for axis in 0..3 {
        finite::<ferron_core::D3>("inverse inertia", free.inverse_inertia.row(axis))?;
    }
    match (0..D::AXES).find(|axis| free.inverse_mass[*axis] < 0.0) {
        Some(axis) => Err(LiquidError::Setting {
            name: "inverse mass",
            value: free.inverse_mass[axis],
            range: "0 or more",
        }),
        None => Ok(()),
    }
}

/// Whether some particles may have to be parked.
fn parks<D: Dim>(settings: &LiquidSettings<D>, fill: &Fill<D>) -> Result<bool, LiquidError> {
    let parks =
        !(settings.taps.is_empty() && settings.drains.is_empty()) || fill.kinds.contains(&PARKED);
    if parks && settings.wrap[1] {
        return Err(LiquidError::Setting {
            name: "wrap along y",
            value: 1.0,
            range: "off with taps, drains or parked particles",
        });
    }
    Ok(parks)
}

fn buffers<D: Dim>(
    gpu: &GpuContext,
    settings: &LiquidSettings<D>,
    fill: &Fill<D>,
    positions: &[D::Vec],
    labels: &[u32],
    solids: &Solids<D>,
    grid: &Grid<D>,
) -> Buffers {
    let count = labels.len() as u32;
    let axes = D::AXES as u32;
    let walls = solids.samples.max(1);
    let mut samples = vec![];
    let mut owners = vec![];
    let mut stretches = vec![];
    for (number, solid) in solids.solids.iter().enumerate() {
        let first = samples.len() as u32;
        for (sample, volume) in solid.samples.iter().zip(solid.volumes(settings.spacing)) {
            samples.push(widen::<D>(*sample).extend(volume).to_array());
            owners.push(number as u32);
        }
        stretches.push([first, samples.len() as u32]);
    }
    // Buffers can't be empty.
    if samples.is_empty() {
        samples.push([0.0; 4]);
        owners.push(0);
    }
    if stretches.is_empty() {
        stretches.push([0; 2]);
    }
    let words = |bytes: usize| (stretches.len() * bytes / 4) as u32;
    let empty = |label, len| gpu.storage_buffer(label, len);
    let groups = count.div_ceil(256);
    let slots = vec![
        Some(grid.params().clone()),
        Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("liquid-settings"),
            size: size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })),
        Some(storage(gpu, "positions", bytemuck::cast_slice(positions))),
        Some(storage(
            gpu,
            "velocities",
            bytemuck::cast_slice(&fill.velocities),
        )),
        Some(storage(gpu, "labels", bytemuck::cast_slice(labels))),
        Some(empty("memory", count * 2)),
        Some(grid.order().clone()),
        Some(grid.starts().clone()),
        Some(empty("near", count * 4)),
        Some(empty("speed", count * 4)),
        Some(empty("warm", count * 2)),
        Some(empty(
            "neighbours",
            count.next_multiple_of(32) * most_neighbours::<D>(),
        )),
        Some(empty("slopes", count * 4)),
        Some(empty("facts", count * 5)),
        Some(empty("pressure", count * 2)),
        Some(empty("push", count * 4)),
        Some(empty("parts", groups * 4)),
        None,
        Some(empty("wall-near", walls * 4)),
        Some(empty("wall-speed", walls * 4)),
        Some(solids.grid.starts().clone()),
        Some(empty("rest", count * 4)),
        Some(empty("course", count * 4)),
        Some(empty("image", count * 4)),
        Some(empty("scale", count * 4)),
        Some(storage(gpu, "samples", bytemuck::cast_slice(&samples))),
        Some(storage(gpu, "owners", bytemuck::cast_slice(&owners))),
        Some(empty("poses", words(size_of::<Pose>()))),
        Some(empty("wall-places", walls * axes)),
        Some(solids.grid.order().clone()),
        Some(empty("blows", walls * 4)),
        Some(storage(gpu, "stretches", bytemuck::cast_slice(&stretches))),
        Some(empty("loads", stretches.len() as u32 * 8)),
        Some(empty("waiting", count)),
        Some(empty("spouts", 4 + 12 * MAX_SPOUTS as u32)),
        Some(empty("around", count * 16)),
        Some(empty("freedoms", words(size_of::<Freedom>()))),
        // `Heave` in `free.wgsl` is as large.
        Some(empty("heaves", words(size_of::<Freedom>()))),
        Some(empty("thrust", walls * 4)),
        Some(empty("wall-push", walls * 4)),
        Some(empty("clings", walls * 8)),
        Some(empty("answers", words(size_of::<[[f32; 6]; 6]>()))),
    ];
    Buffers {
        slots,
        controls: std::array::from_fn(|_| empty("solver", 8)),
    }
}
