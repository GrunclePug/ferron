//! Smoke that rises, fire, and warm air, much slower than sound.
//!
//! [`Smoke`] keeps the speed of the air on the faces of cells, and smoke, heat, fuel and burnt air
//! inside them. In a step all of it moves with the air, heat and other pushes change the speed,
//! and then the pressure makes sure that as much air leaves every cell as comes in.
//!
//! Heat is the temperature above the one far away, as a part of that (in kelvin): 1 is twice as
//! hot. Air at a constant pressure then takes up twice the room.

use std::fmt;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, GpuError, read_buffer, write_out_loops};

mod pressure;

use crate::solids::{FORCE_WORDS, GpuShape, MOST_BODIES, NOTHING, SOURCE, forces, no_shape, wide};
pub use crate::solids::{Force, Form, Motion, Shape, Solid, turned};
use pressure::{Pressure, group_size, header};

/// How the speed of the air moves with the air.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    /// Look where the air was and take the speed from there (Stam 1999). It never gets out of
    /// hand, but swirls fade much too fast. The simplest one, to compare the others with.
    Simple,
    /// Go there and back, and take away what that changed (Selle and others 2008).
    Corrected,
    /// The same, but the pressure and other pushes change the speed by half before the air moves
    /// and by the rest after. For the first half, the pressure of the last step is close enough.
    Halves,
}

/// One side of the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Border {
    /// Goes on at the opposite side, which must be the same. The number of cells must be even, and
    /// the pressure is found much faster if it can be halved many times.
    Wrap,
    /// A wall. `heat` is what it is held at, or none if it keeps heat in. Thick air sticks to it,
    /// or slides along it.
    Wall { heat: Option<f32>, sticky: bool },
    /// Air comes in and leaves as it likes. What comes in is clean and has no extra heat.
    Open,
}

/// Something that gives off smoke, heat or fuel around it, but not inside solid things.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source<D: Dim> {
    pub centre: D::Vec,
    /// All of the inner half gets as much as it says here, and less and less of it out to this.
    pub radius: f32,
    /// How much of these the air there gets in a unit of time.
    pub smoke: f32,
    pub heat: f32,
    pub fuel: f32,
    /// Acceleration.
    pub push: D::Vec,
}

/// How many sources there can be.
pub const MOST_SOURCES: usize = 8;

/// How fuel burns. It is a gas that takes the place of air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fire {
    /// It burns where the heat is above this.
    pub ignition: f32,
    /// The part of the fuel that burns in a unit of time if there is enough air.
    pub speed: f32,
    /// How much air it needs, as a multiple of the fuel.
    pub air: f32,
    /// The heat and smoke that the fuel turns into.
    pub heat: f32,
    pub smoke: f32,
}

/// The size of the grid, the air and what is around it, in any consistent units.
#[derive(Clone, Debug, PartialEq)]
pub struct SmokeSettings<D: Dim> {
    /// How many cells the box has along each axis. The box starts at zero.
    pub cells: D::PerAxis<u32>,
    pub cell_size: f32,
    pub time_step: f32,
    /// The density of the usual air, for pressure and forces.
    pub density: f32,
    pub sides: D::PerAxis<[Border; 2]>,
    /// Kinematic viscosity, a length squared divided by a time. The grid adds some of its own.
    pub viscosity: f32,
    /// The part of its speed that the air loses in a unit of time, for small values. Air between
    /// two panes loses `12 * viscosity / gap^2` to them. In 2D this also stands for what isn't
    /// there: large eddies in a flat flow never break up, and would fill the box.
    pub drag: f32,
    /// How fast smoke, heat and fuel spread in still air, in the same units.
    pub spread: [f32; 3],
    /// Acceleration of all of the air.
    pub push: D::Vec,
    /// The acceleration of things that fall. Hot air is pushed the other way.
    pub gravity: D::Vec,
    /// How much heavier smoke makes the air: a smoke of 1 cancels the lift of this much heat.
    pub smoke_weight: f32,
    pub sources: Vec<Source<D>>,
    pub fire: Option<Fire>,
    /// How fast hot air glows its heat away: the heat that air twice as hot as usual loses in a
    /// unit of time is 15 times this, and it goes with the fourth power of the temperature.
    pub glow: f32,
    /// How much faster it does for each unit of smoke.
    pub smoke_glow: f32,
    /// The part of the smoke that is gone after a unit of time, for small values.
    pub fading: f32,
    /// The soot of a flame burns at its tip, or its smoke would be as black as that of a tyre: the
    /// heat from which smoke burns, and the part of it that does in a unit of time, for small values,
    /// in air of which nothing has burnt. That is so little that it needs no air and gives no heat.
    pub smoke_burns: [f32; 2],
    /// Hot air is thin: the same pressure moves it more, and it needs more room while it gets
    /// hotter. Without this, heat only makes it rise, which is right for small differences.
    pub thin: bool,
    pub transport: Transport,
    /// How often the pressure is improved each time.
    pub pressure_rounds: u32,
    /// In how many rounds smoke and heat move in a step. Air can go about one cell along each axis
    /// in a round, and smoke is left behind by air that goes farther. In 2D, two rounds for each
    /// cell are more exact and take no more time.
    pub stuff_rounds: u32,
    /// Make room for a force on the air in every cell, see [`Smoke::outside_push`].
    pub outside_push: bool,
}

/// What can go wrong.
#[derive(Debug, thiserror::Error)]
pub enum SmokeError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("{name} is {value}, but it must be {range}")]
    Setting {
        name: &'static str,
        value: String,
        range: &'static str,
    },
    #[error("{0} can't change after the start")]
    Fixed(&'static str),
}

/// `Settings` in `smoke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Uniform {
    cells: [u32; 4],
    stored: [u32; 4],
    sides: [[f32; 4]; 6],
    time: [f32; 4],
    push: [f32; 4],
    lift: [f32; 4],
    spread: [f32; 4],
    fire: [f32; 4],
    burnt: [f32; 4],
    rest: [f32; 4],
    /// Place and radius, what it gives, and push.
    sources: [[[f32; 4]; 3]; MOST_SOURCES],
}

const _: () = assert!(size_of::<Uniform>() == 624);

/// `Gap` in `smoke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Gap {
    open: u32,
    speed: f32,
}

impl Gap {
    fn open_part(self) -> f32 {
        (self.open & 0xffff) as f32 / 65535.0
    }
}

fn wrong(name: &'static str, value: impl fmt::Display, range: &'static str) -> SmokeError {
    SmokeError::Setting {
        name,
        value: value.to_string(),
        range,
    }
}

impl<D: Dim> SmokeSettings<D> {
    /// Still, clean air in a closed box with smooth walls.
    pub fn new(cells: D::PerAxis<u32>, cell_size: f32, time_step: f32) -> Self {
        Self {
            cells,
            cell_size,
            time_step,
            density: 1.0,
            sides: D::per_axis(|_| {
                [Border::Wall {
                    heat: None,
                    sticky: false,
                }; 2]
            }),
            viscosity: 0.0,
            drag: 0.0,
            spread: [0.0; 3],
            push: D::vec(|_| 0.0),
            gravity: D::vec(|_| 0.0),
            smoke_weight: 0.0,
            sources: Vec::new(),
            fire: None,
            glow: 0.0,
            smoke_glow: 0.0,
            fading: 0.0,
            smoke_burns: [1.0, 0.0],
            thin: false,
            transport: Transport::Halves,
            pressure_rounds: 4,
            stuff_rounds: if D::AXES == 2 { 2 } else { 1 },
            outside_push: false,
        }
    }

    /// The longest `time_step` that these settings allow, or infinity. In a longer one, viscosity
    /// and what spreads by itself would overshoot.
    pub fn longest_time_step(&self) -> f32 {
        let quarter = 0.25 * self.cell_size * self.cell_size;
        let spread = self.spread.into_iter().fold(0.0, f32::max);
        // Smoke and heat spread along one axis at a time.
        let stuff = quarter * self.stuff_rounds as f32 / spread;
        stuff.min(quarter / (D::AXES as f32 * self.viscosity))
    }

    fn wraps(&self) -> D::PerAxis<bool> {
        D::per_axis(|axis| self.sides[axis][0] == Border::Wrap)
    }

    /// Cells along an axis with room for the faces at the high end.
    fn stored(&self, axis: usize) -> u32 {
        self.cells[axis] + u32::from(!self.wraps()[axis])
    }

    fn faces(&self) -> u32 {
        (0..D::AXES).map(|axis| self.stored(axis)).product()
    }

    fn count(&self) -> u32 {
        (0..D::AXES).map(|axis| self.cells[axis]).product()
    }

    fn open(&self) -> bool {
        (0..D::AXES).any(|axis| self.sides[axis].contains(&Border::Open))
    }

    fn check(&self) -> Result<(), SmokeError> {
        for (name, value) in [
            ("cell_size", self.cell_size),
            ("time_step", self.time_step),
            ("density", self.density),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(wrong(name, value, "positive"));
            }
        }
        for (name, value) in [
            ("viscosity", self.viscosity),
            ("drag", self.drag),
            ("the spread of smoke", self.spread[0]),
            ("the spread of heat", self.spread[1]),
            ("the spread of fuel", self.spread[2]),
            ("smoke_weight", self.smoke_weight),
            ("glow", self.glow),
            ("smoke_glow", self.smoke_glow),
            ("fading", self.fading),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(wrong(name, value, "0 or more"));
            }
        }
        for (name, value) in [
            ("pressure_rounds", self.pressure_rounds),
            ("stuff_rounds", self.stuff_rounds),
        ] {
            if !(1..=100).contains(&value) {
                return Err(wrong(name, value, "from 1 to 100"));
            }
        }
        if self.time_step > self.longest_time_step() {
            return Err(wrong(
                "time_step",
                self.time_step,
                "no more than `SmokeSettings::longest_time_step` says",
            ));
        }
        if self.sources.len() > MOST_SOURCES {
            return Err(wrong(
                "the number of sources",
                self.sources.len(),
                "at most 8",
            ));
        }
        if let Some(source) = self.sources.iter().find(|source| source.radius <= 0.0) {
            return Err(wrong("the radius of a source", source.radius, "positive"));
        }
        if let Some(fire) = self.fire
            && !(fire.ignition > 0.0 && fire.speed > 0.0 && fire.air > 0.0)
        {
            return Err(wrong(
                "ignition, speed and air of the fire",
                format!("{}, {} and {}", fire.ignition, fire.speed, fire.air),
                "positive",
            ));
        }
        let [heat, speed] = self.smoke_burns;
        if !(heat > 0.0 && speed >= 0.0) {
            return Err(wrong(
                "heat and speed of burning smoke",
                format!("{heat} and {speed}"),
                "positive",
            ));
        }
        for axis in 0..D::AXES {
            if !(4..=2048).contains(&self.cells[axis]) {
                return Err(wrong("cells", self.cells[axis], "from 4 to 2048"));
            }
            let [low, high] = self.sides[axis];
            if (low == Border::Wrap) != (high == Border::Wrap) {
                return Err(wrong(
                    "sides",
                    format!("{high:?}"),
                    "Wrap at both ends or at none",
                ));
            }
            if low == Border::Wrap && !self.cells[axis].is_multiple_of(2) {
                return Err(wrong("cells", self.cells[axis], "even where the box wraps"));
            }
        }
        Ok(())
    }

    /// `part` is how much of a step this is for.
    fn uniform(&self, part: f32) -> Uniform {
        let step = self.time_step * part;
        let cells = step / (self.cell_size * self.cell_size);
        let mut sides = [[0.0; 4]; 6];
        let mut size = [1, 1, 1, self.sources.len() as u32];
        let mut stored = [1; 4];
        for axis in 0..D::AXES {
            size[axis] = self.cells[axis];
            stored[axis] = self.stored(axis);
            for end in 0..2 {
                sides[2 * axis + end] = match self.sides[axis][end] {
                    Border::Wrap => [0.0; 4],
                    Border::Wall { heat, sticky } => [
                        1.0,
                        f32::from(u8::from(heat.is_some())),
                        heat.unwrap_or(0.0),
                        f32::from(u8::from(sticky)),
                    ],
                    Border::Open => [2.0, 0.0, 0.0, 0.0],
                };
            }
        }
        let mut sources = [[[0.0; 4]; 3]; MOST_SOURCES];
        for (out, source) in sources.iter_mut().zip(&self.sources) {
            *out = [
                wide::<D>(
                    |axis| source.centre[axis] / self.cell_size,
                    source.radius / self.cell_size,
                ),
                [source.smoke, source.heat, source.fuel, 0.0],
                wide::<D>(|axis| source.push[axis], 0.0),
            ];
        }
        let fire = self.fire.unwrap_or(Fire {
            ignition: 1.0,
            speed: 0.0,
            air: 1.0,
            heat: 0.0,
            smoke: 0.0,
        });
        let [smoke, heat, fuel] = self.spread.map(|spread| spread * cells);
        Uniform {
            cells: size,
            stored,
            sides,
            time: [
                step / self.cell_size,
                step,
                1.0 / self.stuff_rounds as f32,
                self.cell_size,
            ],
            push: wide::<D>(|axis| self.push[axis], self.viscosity * cells),
            lift: wide::<D>(|axis| -self.gravity[axis], self.smoke_weight),
            spread: [smoke, heat, fuel, fuel],
            fire: [fire.ignition, fire.speed, fire.air, 1.0 / self.density],
            burnt: [fire.heat, fire.smoke, self.glow, self.fading],
            rest: [
                libm::expf(-self.drag * step),
                self.smoke_glow,
                self.smoke_burns[0],
                self.smoke_burns[1],
            ],
            sources,
        }
    }
}

/// The limits a device needs for a box with these settings.
pub fn required_limits<D: Dim>(settings: &SmokeSettings<D>) -> wgpu::Limits {
    let numbers = pressure::values::<D>(settings.cells, settings.wraps());
    let largest = (u64::from(numbers) * D::AXES as u64 * 4)
        .max(u64::from(settings.faces()) * D::AXES as u64 * 8)
        .max(u64::from(settings.count()) * 16);
    let base = wgpu::Limits::downlevel_defaults();
    let [x, y, z] = group_size::<D>();
    wgpu::Limits {
        max_storage_buffers_per_shader_stage: 6,
        max_storage_buffer_binding_size: largest.max(base.max_storage_buffer_binding_size),
        max_buffer_size: largest.max(base.max_buffer_size),
        max_compute_invocations_per_workgroup: (x * y * z).max(64),
        max_compute_workgroup_size_x: 64,
        ..base
    }
}

/// One part of a step.
enum Action {
    Pass {
        pipeline: usize,
        group: wgpu::BindGroup,
        size: [u32; 3],
    },
    /// The faces of the coarser grids.
    JoinFaces,
    Solve,
    /// Smoke, heat and fuel move with the air.
    MoveStuff,
}

/// Air with smoke and heat in a box, on the GPU.
pub struct Smoke<D: Dim> {
    settings: SmokeSettings<D>,
    /// For a whole step and for half of one.
    uniforms: [wgpu::Buffer; 2],
    speeds: wgpu::Buffer,
    gaps: wgpu::Buffer,
    stuff: wgpu::Buffer,
    flow: wgpu::Buffer,
    pressure: Pressure,
    pipelines: Vec<wgpu::ComputePipeline>,
    /// Everything in a step, and what makes speeds from the caller fit together.
    step: Vec<Action>,
    /// How smoke moves in even and in odd steps.
    moves: [Vec<Action>; 2],
    settle: Vec<Action>,
    look: Vec<Action>,
    steps: u64,
    bodies: u32,
    pushes: Option<wgpu::Buffer>,
    motions: wgpu::Buffer,
    forces: wgpu::Buffer,
    still: wgpu::Buffer,
    shapes: wgpu::Buffer,
    /// How many shapes there are, and what puts them where they are.
    shape_count: usize,
    place: Vec<Action>,
    /// How many steps `forces` has the sum of.
    summed: u32,
}

/// Moving smoke along each axis, as the first one, in the middle, and as the last one.
const SWEEPS: [&str; 9] = [
    "x_first", "x_middle", "x_last", "y_first", "y_middle", "y_last", "z_first", "z_middle",
    "z_last",
];

/// The functions with those names.
fn sweeps<D: Dim>() -> String {
    SWEEPS[..3 * D::AXES]
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let axis = i / 3;
            let masses = if i % 3 == 0 {
                "array(1.0, 1.0, 1.0)".to_string()
            } else {
                format!("masses_near(at, {axis}u)")
            };
            let then = if i % 3 == 2 {
                "come_to_rest"
            } else {
                "keep_going"
            };
            format!(
                "\n@compute @workgroup_size(GX, GY, GZ)\n\
                 fn {name}(@builtin(global_invocation_id) id: vec3<u32>) {{\n    \
                 let at = own_part(id);\n    if !outside(at) {{\n        \
                 {then}(at, sweep(at, {axis}u, {masses}));\n    }}\n}}\n"
            )
        })
        .collect()
}

/// Creates the parts of a step.
struct Planner<'a> {
    gpu: &'a GpuContext,
    source: String,
    names: Vec<&'static str>,
    pipelines: Vec<wgpu::ComputePipeline>,
    cells: [u32; 3],
    faces: [u32; 3],
}

impl Planner<'_> {
    /// A pass over all cells, or over all faces.
    fn pass(
        &mut self,
        name: &'static str,
        faces: bool,
        buffers: &[(u32, &wgpu::Buffer)],
    ) -> Action {
        let pipeline = self
            .names
            .iter()
            .position(|known| *known == name)
            .unwrap_or_else(|| {
                self.names.push(name);
                self.pipelines
                    .push(self.gpu.compute_pipeline(&self.source, name));
                self.names.len() - 1
            });
        Action::Pass {
            pipeline,
            group: self.gpu.bind_group(&self.pipelines[pipeline], buffers),
            size: if faces { self.faces } else { self.cells },
        }
    }
}

impl<D: Dim> Smoke<D> {
    /// Air with the velocity that `start` gives for each place, and the smoke, heat and fuel. Where
    /// the velocity would press air together, the pressure changes it. There is room for the
    /// motion of `bodies` things in it.
    ///
    /// # Errors
    ///
    /// If a setting is out of range, or the device can't hold that many cells.
    pub fn new(
        gpu: &GpuContext,
        settings: SmokeSettings<D>,
        bodies: u32,
        start: impl Fn(D::Vec) -> (D::Vec, [f32; 3]),
    ) -> Result<Self, SmokeError> {
        settings.check()?;
        gpu.require_limits(&required_limits(&settings))?;
        if bodies > MOST_BODIES {
            return Err(wrong("bodies", bodies, "at most 32767"));
        }
        let axes = D::AXES as u32;
        let (faces, cells) = (settings.faces() * axes, settings.count());
        let buffer = |label: &str, len: u32| gpu.storage_buffer(label, len);
        let uniforms = [0, 1].map(|_| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smoke-settings"),
                size: size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let speeds = buffer("smoke-speeds", faces);
        let gaps = buffer("smoke-gaps", 2 * faces);
        let stuff = buffer("smoke-stuff", 4 * cells);
        let moved = buffer("smoke-moved", 4 * cells);
        let growth = buffer("smoke-growth", cells);
        let dense = ["smoke-dense", "smoke-denser"].map(|label| buffer(label, cells));
        let flow = buffer("smoke-flow", (axes + 1) * cells);
        let trails = [
            buffer("smoke-back", axes * cells),
            buffer("smoke-on", axes * cells),
        ];
        let [a, b, c] = ["smoke-a", "smoke-b", "smoke-c"].map(|label| buffer(label, faces));
        let before = buffer("smoke-before", faces);
        let ahead = buffer("smoke-ahead", faces);
        let halves = settings.transport == Transport::Halves;
        let pushed = buffer("smoke-pushed", if halves { faces } else { 1 });
        let held = buffer("smoke-held", if halves { settings.faces() } else { 1 });
        let pressure = Pressure::new::<D>(gpu, settings.cells, settings.wraps(), settings.open());

        let pushes = settings
            .outside_push
            .then(|| buffer("smoke-pushes", axes * cells));
        let motions = buffer("smoke-motions", bodies.max(1) * 12);
        let forces = buffer("smoke-forces", bodies.max(1) * FORCE_WORDS as u32);
        let still = buffer("smoke-still", faces);
        let shapes = buffer("smoke-shapes", size_of::<GpuShape>() as u32 / 4);

        let thin = settings.thin;
        let push = if pushes.is_some() {
            "0.5 * smoke.fire.w * (pushes[cell_of(beside[0]) * DIM + axis] \
             + pushes[cell_of(beside[1]) * DIM + axis])"
        } else {
            "0.0"
        };
        let mut planner = Planner {
            gpu,
            source: write_out_loops(&format!(
                "{}const THIN = {thin};\n{}{SOURCE}\n// What the caller pushes the air at a face \
                 with.\nfn push_outside(beside: array<UVec, 2>, axis: u32) -> f32 {{\n    \
                 return {push};\n}}\n\n// Where the sums for a body start.\n\
                 fn sums_of(body: u32) -> u32 {{\n    return 12u * body;\n}}\n{}",
                header::<D>(),
                include_str!("smoke/shaders/smoke.wgsl"),
                sweeps::<D>()
            )),
            names: Vec::new(),
            pipelines: Vec::new(),
            cells: blocks::<D>(|axis| settings.cells[axis]),
            faces: blocks::<D>(|axis| settings.stored(axis)),
        };
        let mut step = Vec::new();
        let u = &uniforms[0];
        let drive = |planner: &mut Planner<'_>,
                     into: &mut Vec<Action>,
                     u: &wgpu::Buffer,
                     from: &wgpu::Buffer,
                     to: &wgpu::Buffer| {
            let mut used = vec![(0, u), (1, from), (3, to), (6, &gaps), (7, &stuff)];
            used.extend(pushes.iter().map(|pushes| (18, pushes)));
            into.push(planner.pass("drive", true, &used));
        };
        if halves {
            drive(&mut planner, &mut step, &uniforms[1], &speeds, &pushed);
            step.push(planner.pass(
                "press_half",
                true,
                &[
                    (0, u),
                    (1, &pushed),
                    (6, &gaps),
                    (7, &stuff),
                    (12, &pressure.pressure),
                ],
            ));
            step.push(planner.pass(
                "hold_half",
                false,
                &[(0, u), (12, &pressure.pressure), (13, &held)],
            ));
        }

        step.push(planner.pass(
            "look_ahead",
            true,
            &[(0, u), (1, &speeds), (2, &before), (3, &ahead)],
        ));
        // Smoke and heat first, with the air as it is.
        step.push(Action::MoveStuff);
        step.push(planner.pass(
            "change_stuff",
            false,
            &[(0, u), (6, &gaps), (7, &stuff), (9, &growth)],
        ));
        let weigh = |planner: &mut Planner<'_>, into: &mut Vec<Action>| {
            into.push(planner.pass(
                "weigh",
                true,
                &[(0, u), (6, &gaps), (7, &stuff), (10, &pressure.faces)],
            ));
            into.push(Action::JoinFaces);
        };
        if thin {
            weigh(&mut planner, &mut step);
        }

        // Then the air: from `speeds` to `to`, carried by `carry`.
        let transport = |planner: &mut Planner<'_>,
                         into: &mut Vec<Action>,
                         u: &wgpu::Buffer,
                         from: &wgpu::Buffer,
                         carry: &wgpu::Buffer,
                         to: &wgpu::Buffer,
                         spare: [&wgpu::Buffer; 2]| {
            let [back, on] = &trails;
            into.push(planner.pass("follow_back", false, &[(0, u), (2, carry), (5, back)]));
            if settings.transport == Transport::Simple {
                into.push(planner.pass("pull", true, &[(0, u), (1, from), (3, to), (5, back)]));
                return;
            }
            let [there, again] = spare;
            into.push(planner.pass("follow_on", false, &[(0, u), (2, carry), (5, on)]));
            into.push(planner.pass("pull", true, &[(0, u), (1, from), (3, there), (5, back)]));
            into.push(planner.pass("pull", true, &[(0, u), (1, there), (3, again), (5, on)]));
            into.push(planner.pass("mend", true, &[(0, u), (1, from), (2, again)]));
            into.push(planner.pass(
                "pull_limited",
                true,
                &[(0, u), (1, again), (3, to), (4, from), (5, back)],
            ));
        };
        let press = |planner: &mut Planner<'_>,
                     into: &mut Vec<Action>,
                     u: &wgpu::Buffer,
                     speeds: &wgpu::Buffer| {
            // The growth is for a whole step.
            into.push(planner.pass(
                "set_task",
                false,
                &[
                    (0, &uniforms[0]),
                    (1, speeds),
                    (6, &gaps),
                    (7, &stuff),
                    (9, &growth),
                    (11, &pressure.task),
                ],
            ));
            into.push(Action::Solve);
            into.push(planner.pass(
                "press",
                true,
                &[
                    (0, u),
                    (1, speeds),
                    (6, &gaps),
                    (7, &stuff),
                    (12, &pressure.pressure),
                ],
            ));
        };
        let from = if halves { &pushed } else { &speeds };
        transport(&mut planner, &mut step, u, from, &ahead, &a, [&b, &c]);
        drive(
            &mut planner,
            &mut step,
            &uniforms[usize::from(halves)],
            &a,
            &speeds,
        );
        press(&mut planner, &mut step, u, &speeds);
        if halves {
            step.push(planner.pass(
                "add_held",
                false,
                &[(0, u), (12, &pressure.pressure), (13, &held)],
            ));
        }

        if bodies > 0 {
            step.push(planner.pass(
                "press_solids",
                true,
                &[
                    (0, u),
                    (6, &gaps),
                    (12, &pressure.pressure),
                    (14, &motions),
                    (15, &forces),
                ],
            ));
        }

        // There and back, and the other way around in every other step, so that no axis is always the
        // first one (Strang 1968).
        let moves = [0, 1].map(|turn| {
            let mut out = Vec::new();
            let ends = [&stuff, &moved];
            for (now, (round, place)) in (0..settings.stuff_rounds as usize)
                .flat_map(|round| (0..D::AXES).map(move |place| (round, place)))
                .enumerate()
            {
                let axis = [place, D::AXES - 1 - place][(round + turn) % 2];
                let mut used = vec![(0, u), (1, &ahead), (6, &gaps)];
                used.extend([(7, ends[now % 2]), (8, ends[(now + 1) % 2])]);
                let part = if place == 0 {
                    0
                } else if place + 1 < D::AXES {
                    1
                } else {
                    2
                };
                if part > 0 {
                    used.push((19, &dense[(place + 1) % 2]));
                }
                if part < 2 {
                    used.push((20, &dense[place % 2]));
                }
                out.push(planner.pass(SWEEPS[3 * axis + part], false, &used));
            }
            if !out.len().is_multiple_of(2) {
                out.push(planner.pass("keep_moved", false, &[(0, u), (7, &stuff), (8, &moved)]));
            }
            out
        });

        let mut place = vec![planner.pass(
            "place_shapes",
            true,
            &[
                (0, u),
                (6, &gaps),
                (14, &motions),
                (16, &still),
                (17, &shapes),
            ],
        )];
        weigh(&mut planner, &mut place);

        let mut settle = Vec::new();
        weigh(&mut planner, &mut settle);
        press(&mut planner, &mut settle, u, &speeds);
        press(&mut planner, &mut settle, u, &speeds);
        settle.push(planner.pass("copy", true, &[(0, u), (1, &speeds), (3, &before)]));
        let look = vec![planner.pass(
            "look",
            false,
            &[(0, u), (1, &speeds), (3, &flow), (12, &pressure.pressure)],
        )];

        let pipelines = planner.pipelines;
        let mut smoke = Self {
            settings,
            uniforms,
            speeds,
            gaps,
            stuff,
            flow,
            pressure,
            pipelines,
            step,
            moves,
            settle,
            look,
            steps: 0,
            bodies: bodies.max(1),
            pushes,
            motions,
            forces,
            still,
            shapes,
            shape_count: 0,
            place,
            summed: 0,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        smoke.write_settings(gpu, &mut encoder);
        let nothing = vec![NOTHING; faces as usize];
        gpu.record_write(&mut encoder, &smoke.still, &nothing);
        gpu.record_write(&mut encoder, &smoke.shapes, &[no_shape()]);
        smoke.run(&mut encoder, &smoke.place, None);
        smoke.restart(gpu, &mut encoder, start);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(smoke)
    }

    /// The settings in use.
    pub fn settings(&self) -> &SmokeSettings<D> {
        &self.settings
    }

    /// Steps since the start.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Smoke, heat, fuel and burnt air of every cell, as `vec4<f32>`, the cells along x first.
    pub fn stuff(&self) -> &wgpu::Buffer {
        &self.stuff
    }

    /// Velocity and pressure of every cell after the last [`Smoke::encode_flow`]: `DIM + 1` values
    /// of `f32` each, the cells along x first.
    pub fn flow(&self) -> &wgpu::Buffer {
        &self.flow
    }

    /// The force on the air for each volume of it, `DIM` values of `f32` for each cell, the cells
    /// along x first. A shader of the caller can write it, and it acts in every step until it
    /// is changed. There is one if [`SmokeSettings::outside_push`] is on, with zeros at the start.
    pub fn outside_push(&self) -> Option<&wgpu::Buffer> {
        self.pushes.as_ref()
    }

    /// Settings that decide what a step consists of can't change: `cells`, what kind the sides are,
    /// `thin`, `transport`, `outside_push` and the numbers of rounds. All others can change at any
    /// time.
    ///
    /// # Errors
    ///
    /// If one of those is different, or a setting is out of range. Nothing changes then.
    pub fn change(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        settings: SmokeSettings<D>,
    ) -> Result<(), SmokeError> {
        settings.check()?;
        let old = &self.settings;
        let kinds = |settings: &SmokeSettings<D>| {
            D::per_axis(|axis| settings.sides[axis].map(|side| std::mem::discriminant(&side)))
        };
        for (same, name) in [
            (old.cells == settings.cells, "cells"),
            (kinds(old) == kinds(&settings), "the kind of a side"),
            (old.thin == settings.thin, "thin"),
            (old.transport == settings.transport, "transport"),
            (old.outside_push == settings.outside_push, "outside_push"),
            (
                old.pressure_rounds == settings.pressure_rounds,
                "pressure_rounds",
            ),
            (old.stuff_rounds == settings.stuff_rounds, "stuff_rounds"),
        ] {
            if !same {
                return Err(SmokeError::Fixed(name));
            }
        }
        self.settings = settings;
        self.write_settings(gpu, encoder);
        Ok(())
    }

    fn write_settings(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        for (buffer, part) in self.uniforms.iter().zip([1.0, 0.5]) {
            gpu.record_write(encoder, buffer, &[self.settings.uniform(part)]);
        }
    }

    /// The middle of the low face of a stored cell along `axis`, and whether there is one.
    fn face(&self, mut place: usize, axis: usize) -> (D::Vec, bool) {
        let mut there = true;
        let at = D::vec(|other| {
            let stored = self.settings.stored(other) as usize;
            let at = place % stored;
            place /= stored;
            let half = if other == axis { 0.0 } else { 0.5 };
            there &= other == axis || at < self.settings.cells[other] as usize;
            (at as f32 + half) * self.settings.cell_size
        });
        (at, there)
    }

    /// Start again with the velocity, smoke, heat and fuel that `start` gives for each place.
    pub fn restart(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        start: impl Fn(D::Vec) -> (D::Vec, [f32; 3]),
    ) {
        let faces = self.settings.faces() as usize;
        let mut speeds = vec![0.0; faces * D::AXES];
        for place in 0..faces {
            for axis in 0..D::AXES {
                if let (at, true) = self.face(place, axis) {
                    speeds[place * D::AXES + axis] = start(at).0[axis];
                }
            }
        }
        let stuff: Vec<[f32; 4]> = (0..self.settings.count() as usize)
            .map(|mut cell| {
                let at = D::vec(|axis| {
                    let cells = self.settings.cells[axis] as usize;
                    let at = cell % cells;
                    cell /= cells;
                    (at as f32 + 0.5) * self.settings.cell_size
                });
                let [smoke, heat, fuel] = start(at).1;
                [smoke, heat, fuel, 0.0]
            })
            .collect();
        gpu.record_write(encoder, &self.speeds, &speeds);
        gpu.record_write(encoder, &self.stuff, &stuff);
        encoder.clear_buffer(&self.pressure.pressure, 0, None);
        self.steps = 0;
        self.summed = 0;
        encoder.clear_buffer(&self.forces, 0, None);
        self.run(encoder, &self.settle, None);
        // What this needed is not the pressure of the air.
        encoder.clear_buffer(&self.pressure.pressure, 0, None);
    }

    /// Say what is solid and stays where it is. `solid` gives the distance to the closest surface
    /// from the middle of every face of the grid, and whose it is.
    pub fn set_solids(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        solid: impl Fn(D::Vec) -> Solid,
    ) {
        let faces = self.settings.faces() as usize;
        let mut words = vec![NOTHING; faces * D::AXES];
        for place in 0..faces {
            for axis in 0..D::AXES {
                if let (at, true) = self.face(place, axis) {
                    words[place * D::AXES + axis] =
                        solid(at).word(self.settings.cell_size, self.bodies);
                }
            }
        }
        gpu.record_write(encoder, &self.still, &words);
        self.run(encoder, &self.place, None);
        self.run(encoder, &self.settle, None);
    }

    /// Say where the solid things that move are now, on top of what [`Smoke::set_solids`] said. It
    /// is all worked out on the GPU, so this is fast enough for every step. How fast they move is
    /// in [`Smoke::set_motions`], which must come first. The air they leave behind has their
    /// velocity. Smoke that they cover stays where it is until they are gone.
    pub fn set_shapes(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shapes: &[Shape<D>],
    ) {
        let mut list: Vec<GpuShape> = shapes
            .iter()
            .map(|shape| shape.gpu(self.settings.cell_size, 0.0, self.bodies))
            .collect();
        if list.is_empty() {
            list.push(no_shape());
        }
        if self.shape_count.max(1) != list.len() {
            let words = list.len() * size_of::<GpuShape>() / 4;
            self.shapes = gpu.storage_buffer("smoke-shapes", words as u32);
            if let Action::Pass {
                pipeline, group, ..
            } = &mut self.place[0]
            {
                *group = gpu.bind_group(
                    &self.pipelines[*pipeline],
                    &[
                        (0, &self.uniforms[0]),
                        (6, &self.gaps),
                        (14, &self.motions),
                        (16, &self.still),
                        (17, &self.shapes),
                    ],
                );
            }
        }
        self.shape_count = shapes.len();
        gpu.record_write(encoder, &self.shapes, &list);
        self.run(encoder, &self.place, None);
    }

    /// Say how the bodies move, the first one first. Others are at rest. It counts from the next
    /// [`Smoke::set_solids`] or [`Smoke::set_shapes`].
    pub fn set_motions(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        motions: &[Motion<D>],
    ) {
        let settings = &self.settings;
        let motions: Vec<_> = motions
            .iter()
            .take(self.bodies as usize)
            .map(|motion| motion.gpu(settings.cell_size, settings.time_step, 0.0))
            .collect();
        gpu.record_write(encoder, &self.motions, &motions);
    }

    /// Wait for the GPU and read the mean force on each body during the last [`Smoke::encode`].
    /// It is only that of the pressure: how the air rubs on a surface is far too fine for the
    /// grid. It needs the number of bodies in [`Smoke::new`].
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read_forces(&self, gpu: &GpuContext) -> Result<Vec<Force<D>>, SmokeError> {
        let words: Vec<u32> = read_buffer(gpu, &self.forces, self.bodies as usize * FORCE_WORDS)?;
        let size = f64::from(self.settings.cell_size);
        let speed = size / f64::from(self.settings.time_step);
        let area = if D::AXES == 2 { size } else { size * size };
        let unit = f64::from(self.settings.density) * speed * speed * area;
        let units = [unit / f64::from(1 << 24), unit * size / f64::from(1 << 20)];
        Ok(forces(&words, self.summed, units))
    }

    fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        actions: &[Action],
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("smoke"),
            timestamp_writes,
        });
        self.run_in(&mut pass, actions, self.steps);
    }

    fn run_in(&self, pass: &mut wgpu::ComputePass<'_>, actions: &[Action], step: u64) {
        for action in actions {
            match action {
                Action::Pass {
                    pipeline,
                    group,
                    size: [x, y, z],
                } => {
                    pass.set_pipeline(&self.pipelines[*pipeline]);
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(*x, *y, *z);
                }
                Action::JoinFaces => self.pressure.join_faces(pass),
                Action::Solve => self.pressure.solve(pass, self.settings.pressure_rounds),
                Action::MoveStuff => {
                    self.run_in(pass, &self.moves[usize::from(step % 2 == 1)], step)
                }
            }
        }
    }

    /// Record `steps` steps.
    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        self.encode_timed(encoder, steps, None);
    }

    /// The same as [`Smoke::encode`], with the time on the GPU.
    pub fn encode_timed(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        encoder.clear_buffer(&self.forces, 0, None);
        self.summed = steps;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("smoke"),
            timestamp_writes,
        });
        for step in 0..u64::from(steps) {
            self.run_in(&mut pass, &self.step, self.steps + step);
        }
        self.steps += u64::from(steps);
    }

    /// Record writing the velocity and pressure of every cell to [`Smoke::flow`].
    pub fn encode_flow(&self, encoder: &mut wgpu::CommandEncoder) {
        self.run(encoder, &self.look, None);
    }

    /// Wait for the GPU and read the velocity and pressure of every cell.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read_flow(&self, gpu: &GpuContext) -> Result<Vec<(D::Vec, f32)>, SmokeError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode_flow(&mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let values: Vec<f32> = read_buffer(
            gpu,
            &self.flow,
            self.settings.count() as usize * (D::AXES + 1),
        )?;
        Ok(values
            .chunks_exact(D::AXES + 1)
            .map(|cell| (D::vec(|axis| cell[axis]), cell[D::AXES]))
            .collect())
    }

    /// Wait for the GPU and read the momentum of all of the air, if none of it is thin.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read_momentum(&self, gpu: &GpuContext) -> Result<D::DVec, SmokeError> {
        let settings = &self.settings;
        let len = settings.faces() as usize * D::AXES;
        let speeds: Vec<f32> = read_buffer(gpu, &self.speeds, len)?;
        let gaps: Vec<Gap> = read_buffer(gpu, &self.gaps, len)?;
        let size = f64::from(settings.cell_size);
        let mass = f64::from(settings.density) * libm::pow(size, D::AXES as f64);
        let mut sum = D::dvec(|_| 0.0);
        for (place, (speed, gap)) in speeds.iter().zip(&gaps).enumerate() {
            sum[place % D::AXES] += f64::from(*speed) * f64::from(gap.open_part()) * mass;
        }
        Ok(sum)
    }

    /// Wait for the GPU and read smoke, heat, fuel and burnt air of every cell.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read_stuff(&self, gpu: &GpuContext) -> Result<Vec<[f32; 4]>, SmokeError> {
        Ok(read_buffer(
            gpu,
            &self.stuff,
            self.settings.count() as usize,
        )?)
    }

    /// Wait for the GPU and read how much more air leaves each cell than comes in, as a speed: the
    /// sum over its faces.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read_leaks(&self, gpu: &GpuContext) -> Result<Vec<f32>, SmokeError> {
        let settings = &self.settings;
        let len = settings.faces() as usize * D::AXES;
        let speeds: Vec<f32> = read_buffer(gpu, &self.speeds, len)?;
        let gaps: Vec<Gap> = read_buffer(gpu, &self.gaps, len)?;
        let through = |place: usize, axis: usize| {
            let (gap, speed) = (gaps[place * D::AXES + axis], speeds[place * D::AXES + axis]);
            let open = gap.open_part();
            open * speed + (1.0 - open) * gap.speed
        };
        Ok((0..settings.count() as usize)
            .map(|mut cell| {
                let mut at = [0; 3];
                for (axis, at) in at.iter_mut().enumerate().take(D::AXES) {
                    *at = cell % settings.cells[axis] as usize;
                    cell /= settings.cells[axis] as usize;
                }
                let place = |at: [usize; 3]| {
                    (0..D::AXES).rev().fold(0, |place, axis| {
                        let stored = settings.stored(axis) as usize;
                        place * stored + at[axis] % stored
                    })
                };
                (0..D::AXES)
                    .map(|axis| {
                        let mut next = at;
                        next[axis] += 1;
                        through(place(next), axis) - through(place(at), axis)
                    })
                    .sum()
            })
            .collect())
    }
}

/// Groups that cover a box.
fn blocks<D: Dim>(size: impl Fn(usize) -> u32) -> [u32; 3] {
    let group = group_size::<D>();
    std::array::from_fn(|axis| {
        if axis < D::AXES {
            size(axis).div_ceil(group[axis])
        } else {
            1
        }
    })
}
