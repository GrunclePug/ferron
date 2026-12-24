//! Air that flows around things, slower than sound.
//!
//! [`Air`] uses the lattice Boltzmann method. Each cell holds how much air moves in each of 9
//! directions in 2D or 27 in 3D. In a step the air in a cell collides, which brings it closer to
//! what is usual for its density and velocity, and then moves on to the cells next to it. That
//! gives the Navier-Stokes equations for a gas whose sound is slow: one cell per step and axis,
//! divided by the square root of 3. As long as the air is much slower than that, it behaves like
//! air that can't be squeezed, but its sound is not real.

use std::fmt;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, GpuError, read_buffer};

mod program;

use crate::solids::{
    FORCE_WORDS, FREE_VECTORS, GpuMotion, GpuShape, MOST_BODIES, NOTHING, forces, no_shape, wide,
};
pub use crate::solids::{Force, Form, Free, Motion, Shape, Solid, turned};

/// What happens in the collisions. All of them have the viscosity that is set. They differ in
/// what they do with everything that viscosity doesn't decide, and so in how well they cope with
/// little of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collision {
    /// Everything goes back at the same rate (Bhatnagar, Gross and Krook 1954). The simplest one,
    /// to compare the others with.
    OneRate,
    /// One rate for each half of a pair of directions (Ginzburg and others 2008). It puts flat
    /// walls exactly half-way between cells, whatever the viscosity.
    TwoRates,
    /// Moments seen from the moving air, all but the stress go back at once (Geier and others
    /// 2006).
    CentralMoments,
    /// Everything but the stress is rebuilt from the stress (Malaspinas 2015).
    Regularized,
    /// Cumulants instead of moments, which don't depend on each other (Geier and others 2015).
    Cumulants,
    /// Cumulants with the rates of Geier, Pasquali and Schönherr (2017), which make waves fade
    /// more exactly where the air is thin. The same as [`Collision::Cumulants`] in 2D and where
    /// it is thick.
    Sharp,
}

/// How the numbers are kept between steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// 32 bits each: 36 bytes for each cell in 2D, 108 in 3D.
    Full,
    /// 16 bits each, which is half of that and faster. Only the difference from still air is
    /// kept. Collisions still use 32 bits.
    Half,
}

/// One side of the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Side<D: Dim> {
    /// Goes on at the opposite side, which must be the same.
    Wrap,
    /// A wall that air sticks to, with a velocity along it. It is half a cell beyond the centres
    /// of the last cells.
    Wall { velocity: D::Vec },
    /// A wall that air slides along, in the same place.
    Slip,
    /// Air comes in, or is drawn out, with this velocity. With `duct`, it is the velocity in the
    /// middle, and falls like a parabola to zero at sides that are a [`Side::Wall`]. The side
    /// goes through the centres of the last cells.
    Wind { velocity: D::Vec, duct: bool },
    /// Air leaves, or comes in, as it likes, and the pressure is 0 on average. It goes through
    /// the centres of the last cells.
    Open,
}

/// Something that pushes the air around it, most in the middle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fan<D: Dim> {
    pub centre: D::Vec,
    /// Where the push has fallen to `1/e`.
    pub radius: f32,
    /// Acceleration in the middle.
    pub push: D::Vec,
}

/// How many fans there can be.
pub const MOST_FANS: usize = 4;

/// The size of the grid, the air and what is around it, in any consistent units.
#[derive(Clone, Debug, PartialEq)]
pub struct AirSettings<D: Dim> {
    /// How many cells the box has along each axis. The centre of the first one is at half a
    /// `cell_size` from zero along each axis.
    pub cells: D::PerAxis<u32>,
    pub cell_size: f32,
    /// The time in a step. The air must stay much slower than `cell_size / time_step`.
    pub time_step: f32,
    /// Kinematic viscosity, a length squared divided by a time.
    pub viscosity: f32,
    /// The density of still air, for pressure and forces.
    pub density: f32,
    /// Acceleration of all of the air.
    pub push: D::Vec,
    /// Low and high end of each axis.
    pub sides: D::PerAxis<[Side<D>; 2]>,
    pub fans: Vec<Fan<D>>,
    pub collision: Collision,
    pub storage: Storage,
    /// The constant of Smagorinsky (1963), or 0. Eddies that are too small for the grid then act
    /// like more viscosity. About 0.1 to 0.17 for rough air, but it also acts where the air is
    /// smooth.
    pub small_eddies: f32,
    /// How long wind and open sides take to get their speed or pressure back after a sound has
    /// gone through. 0 holds them all the time, but then sound comes back from them like from a
    /// wall. The time that sound needs to cross the box is a good choice.
    pub settle_time: f32,
    /// Make room for a force on the air in every cell, see [`Air::outside_push`].
    pub outside_push: bool,
}

/// What can go wrong.
#[derive(Debug, thiserror::Error)]
pub enum AirError {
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

/// `Settings` in `air.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Uniform {
    cells: [u32; 4],
    inner: [u32; 4],
    push: [f32; 4],
    sides: [[f32; 4]; 6],
    memory: [u32; 4],
    units: [f32; 4],
    more: [f32; 4],
    /// Centre and radius, then push.
    fans: [[[f32; 4]; 2]; MOST_FANS],
}

const _: () = assert!(size_of::<Uniform>() == 320);

const WORKGROUP: u32 = 64;

impl<D: Dim> Side<D> {
    fn number(&self) -> f32 {
        match self {
            Self::Wrap => 0.0,
            Self::Wall { .. } => 1.0,
            Self::Slip => 2.0,
            Self::Wind { duct: false, .. } => 3.0,
            Self::Wind { duct: true, .. } => 4.0,
            Self::Open => 5.0,
        }
    }

    fn velocity(&self) -> D::Vec {
        match self {
            Self::Wall { velocity } | Self::Wind { velocity, .. } => *velocity,
            _ => D::vec(|_| 0.0),
        }
    }
}

impl<D: Dim> fmt::Display for Side<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

fn wrong(name: &'static str, value: impl fmt::Display, range: &'static str) -> AirError {
    AirError::Setting {
        name,
        value: value.to_string(),
        range,
    }
}

impl<D: Dim> AirSettings<D> {
    /// Air with a density of 1 in a box that wraps around, with nothing that pushes it.
    pub fn new(cells: D::PerAxis<u32>, cell_size: f32, time_step: f32, viscosity: f32) -> Self {
        Self {
            cells,
            cell_size,
            time_step,
            viscosity,
            density: 1.0,
            push: D::vec(|_| 0.0),
            sides: D::per_axis(|_| [Side::Wrap; 2]),
            fans: Vec::new(),
            collision: Collision::Sharp,
            storage: Storage::Full,
            small_eddies: 0.0,
            settle_time: 0.0,
            outside_push: false,
        }
    }

    /// The speed of a cell in a step.
    fn speed(&self) -> f32 {
        self.cell_size / self.time_step
    }

    /// Cells along an axis with the layer beyond the sides.
    fn stored(&self, axis: usize) -> u32 {
        self.cells[axis] + u32::from(self.sides[axis][0] != Side::Wrap)
    }

    /// How many numbers there are for each direction. It is even, for two numbers in a word.
    fn stride(&self) -> u64 {
        (0..D::AXES)
            .map(|axis| u64::from(self.stored(axis)))
            .product::<u64>()
            .next_multiple_of(2)
    }

    /// How many cells hold air.
    fn count(&self) -> u64 {
        (0..D::AXES)
            .map(|axis| u64::from(self.cells[axis]))
            .product()
    }

    /// Where the memory of the sides of an axis starts, and how long all of it is.
    fn memory(&self) -> ([u32; 4], u64) {
        let mut starts = [0; 4];
        let mut len = 0;
        for axis in 0..D::AXES {
            starts[axis] = len as u32;
            if self.sides[axis][0] != Side::Wrap {
                len += 2 * self.count() / u64::from(self.cells[axis]);
            }
        }
        (starts, len.max(1))
    }

    /// The fraction of a disturbance that goes away in a step.
    fn rate(&self) -> f32 {
        let viscosity = self.viscosity / (self.cell_size * self.speed());
        1.0 / (3.0 * viscosity + 0.5)
    }

    fn check(&self) -> Result<(), AirError> {
        for (name, value) in [
            ("cell_size", self.cell_size),
            ("time_step", self.time_step),
            ("viscosity", self.viscosity),
            ("density", self.density),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(wrong(name, value, "positive"));
            }
        }
        for (name, value) in [
            ("small_eddies", self.small_eddies),
            ("settle_time", self.settle_time),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(wrong(name, value, "0 or more"));
            }
        }
        if self.rate() > 1.9999 {
            return Err(wrong(
                "viscosity",
                self.viscosity,
                "at least 0.00002 * cell_size^2 / time_step",
            ));
        }
        if self.fans.len() > MOST_FANS {
            return Err(wrong("the number of fans", self.fans.len(), "at most 4"));
        }
        if let Some(fan) = self.fans.iter().find(|fan| fan.radius <= 0.0) {
            return Err(wrong("the radius of a fan", fan.radius, "positive"));
        }
        for axis in 0..D::AXES {
            if self.cells[axis] < 3 {
                return Err(wrong("cells", self.cells[axis], "at least 3"));
            }
            let [low, high] = self.sides[axis];
            if (low == Side::Wrap) != (high == Side::Wrap) {
                return Err(wrong("sides", high, "Wrap at both ends or at none"));
            }
            for side in [low, high] {
                let velocity = side.velocity();
                let square: f32 = (0..D::AXES).map(|a| velocity[a] * velocity[a]).sum();
                if square > 0.09 * self.speed() * self.speed() {
                    return Err(wrong(
                        "the speed of a side",
                        square.sqrt(),
                        "at most 0.3 * cell_size / time_step",
                    ));
                }
                if matches!(side, Side::Wall { .. }) && velocity[axis] != 0.0 {
                    return Err(wrong("the velocity of a wall", velocity[axis], "along it"));
                }
            }
        }
        Ok(())
    }

    fn uniform(&self, odd: bool) -> Uniform {
        let speed = self.speed();
        let acceleration = speed / self.time_step;
        let mut inner = [1, 1, 1, u32::from(odd)];
        let mut cells = [1, 1, 1, self.stride() as u32];
        let mut sides = [[0.0; 4]; 6];
        for axis in 0..D::AXES {
            inner[axis] = self.cells[axis];
            cells[axis] = self.stored(axis);
            for end in 0..2 {
                let side = self.sides[axis][end];
                let velocity = side.velocity();
                sides[2 * axis + end] = wide::<D>(|a| velocity[a] / speed, side.number());
            }
        }
        let mut fans = [[[0.0; 4]; 2]; MOST_FANS];
        for (out, fan) in fans.iter_mut().zip(&self.fans) {
            *out = [
                wide::<D>(
                    |a| fan.centre[a] / self.cell_size - 0.5,
                    fan.radius / self.cell_size,
                ),
                wide::<D>(|a| fan.push[a] / acceleration, 0.0),
            ];
        }
        Uniform {
            cells,
            inner,
            push: wide::<D>(|a| self.push[a] / acceleration, self.rate()),
            sides,
            memory: self.memory().0,
            units: [
                speed,
                self.density * speed * speed / 3.0,
                self.fans.len() as f32,
                1.0 / (self.density * acceleration),
            ],
            more: [
                1.0 / (1.0 + self.settle_time / self.time_step),
                18.0 * std::f32::consts::SQRT_2 * self.small_eddies * self.small_eddies,
                0.0,
                0.0,
            ],
            fans,
        }
    }
}

/// The limits a device needs for a box with these settings.
pub fn required_limits<D: Dim>(settings: &AirSettings<D>) -> wgpu::Limits {
    let largest = settings.stride()
        * 3_u64.pow(D::AXES as u32)
        * if settings.storage == Storage::Full {
            4
        } else {
            2
        };
    let flow = settings.count() * (D::AXES as u64 + 1) * 4;
    // One more than this without bodies that the air moves, so they can be added at any time.
    let used = if settings.outside_push { 8 } else { 7 };
    let most = largest.max(flow).next_multiple_of(4);
    let base = wgpu::Limits::downlevel_defaults();
    wgpu::Limits {
        max_storage_buffers_per_shader_stage: used,
        max_storage_buffer_binding_size: most.max(base.max_storage_buffer_binding_size),
        max_buffer_size: most.max(base.max_buffer_size),
        max_compute_invocations_per_workgroup: WORKGROUP,
        max_compute_workgroup_size_x: WORKGROUP,
        ..base
    }
}

/// Air in a box, on the GPU.
pub struct Air<D: Dim> {
    settings: AirSettings<D>,
    bodies: u32,
    uniforms: [wgpu::Buffer; 2],
    populations: wgpu::Buffer,
    solids: wgpu::Buffer,
    shape: wgpu::Buffer,
    motions: wgpu::Buffer,
    memory: wgpu::Buffer,
    flow: wgpu::Buffer,
    forces: wgpu::Buffer,
    pushes: Option<wgpu::Buffer>,
    pipelines: Pipelines,
    /// One for each value of the parity, which changes in every step.
    groups: [Groups; 2],
    steps: u64,
    /// How many steps `forces` has the sum of.
    summed: u32,
    moving: Option<Moving>,
    /// `forces` has something for the next steps already.
    early: bool,
    /// What the program last said about how the bodies move.
    told: Vec<GpuMotion>,
    /// For bodies that the air moves, if there ever was one. See `free.wgsl`.
    frees: Option<Frees>,
}

/// What it takes to move bodies.
struct Frees {
    bodies: wgpu::Buffer,
    /// The cells next to something solid, after 4 numbers that begin with those of `groups`.
    nears: wgpu::Buffer,
    /// How many workgroups it takes for all of them.
    groups: wgpu::Buffer,
}

/// Shapes that move, on top of what stays.
struct Moving {
    still: wgpu::Buffer,
    shapes: wgpu::Buffer,
    count: usize,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
}

struct Pipelines {
    step: wgpu::ComputePipeline,
    look: wgpu::ComputePipeline,
    start: wgpu::ComputePipeline,
    change: [wgpu::ComputePipeline; 3],
    /// The passes that find the speeds of free bodies.
    free: Option<[wgpu::ComputePipeline; 2]>,
}

struct Groups {
    step: wgpu::BindGroup,
    look: wgpu::BindGroup,
    start: wgpu::BindGroup,
    change: [wgpu::BindGroup; 3],
    free: Option<[wgpu::BindGroup; 2]>,
}

/// The passes, and what each of them uses. `buffers` are the ones with the numbers 1 to 7.
fn connect<D: Dim>(
    gpu: &GpuContext,
    settings: &AirSettings<D>,
    uniforms: &[wgpu::Buffer; 2],
    buffers: [&wgpu::Buffer; 7],
    pushes: Option<&wgpu::Buffer>,
    frees: Option<&Frees>,
) -> (Pipelines, [Groups; 2]) {
    let source = program::source::<D>(
        settings.collision,
        settings.storage,
        settings.small_eddies > 0.0,
        settings.outside_push,
        frees.is_some(),
    );
    let pipelines = Pipelines {
        step: gpu.compute_pipeline(&source, "step"),
        look: gpu.compute_pipeline(&source, "look"),
        start: gpu.compute_pipeline(&source, "start"),
        change: ["hand_over", "fill", "keep_shape"]
            .map(|entry| gpu.compute_pipeline(&source, entry)),
        free: frees
            .is_some()
            .then(|| ["foresee", "settle"].map(|entry| gpu.compute_pipeline(&source, entry))),
    };
    let groups = uniforms.each_ref().map(|uniform| {
        // The buffers from 10 on are only there if the shader has them.
        let group = |pipeline: &wgpu::ComputePipeline, used: &[u32]| {
            let all: Vec<_> = used
                .iter()
                .filter_map(|&b| {
                    let buffer = match b {
                        0 => Some(uniform),
                        10 => pushes,
                        11 => frees.map(|frees| &frees.bodies),
                        12 => frees.map(|frees| &frees.nears),
                        _ => Some(buffers[b as usize - 1]),
                    };
                    buffer.map(|buffer| (b, buffer))
                })
                .collect();
            gpu.bind_group(pipeline, &all)
        };
        let [hand_over, fill, keep_shape] = &pipelines.change;
        Groups {
            step: group(&pipelines.step, &[0, 1, 2, 3, 4, 5, 10, 11]),
            look: group(&pipelines.look, &[0, 1, 2, 3, 4, 5, 6, 10, 11]),
            start: group(&pipelines.start, &[0, 1, 2, 5, 6, 10]),
            change: [
                group(hand_over, &[0, 1, 2, 3, 4, 7, 11]),
                group(fill, &[0, 1, 2, 3, 4, 7, 11]),
                group(keep_shape, &[0, 2, 7, 12]),
            ],
            free: pipelines.free.as_ref().map(|[foresee, settle]| {
                [
                    group(foresee, &[0, 1, 2, 3, 4, 11, 12]),
                    group(settle, &[3, 4, 11]),
                ]
            }),
        }
    });
    (pipelines, groups)
}

impl<D: Dim> Air<D> {
    /// Air with the velocity and pressure that `start` gives for each place, and room for the
    /// motion of `bodies` things in it. The pressure is the difference from the one far away.
    ///
    /// # Errors
    ///
    /// If a setting is out of range, or the device can't hold that many cells.
    pub fn new(
        gpu: &GpuContext,
        settings: AirSettings<D>,
        bodies: u32,
        start: impl Fn(D::Vec) -> (D::Vec, f32),
    ) -> Result<Self, AirError> {
        settings.check()?;
        gpu.require_limits(&required_limits(&settings))?;
        if bodies > MOST_BODIES {
            return Err(wrong("bodies", bodies, "at most 32767"));
        }
        let numbers = settings.stride() as u32 * 3_u32.pow(D::AXES as u32);
        let populations = gpu.storage_buffer(
            "air-populations",
            match settings.storage {
                Storage::Full => numbers,
                Storage::Half => numbers / 2,
            },
        );
        let stride = settings.stride() as u32;
        let bodies = bodies.max(1);
        let uniform = || {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("air-settings"),
                size: size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniforms = [uniform(), uniform()];
        let solids = gpu.storage_buffer("air-solids", stride);
        let shape = gpu.storage_buffer("air-shape", stride);
        let motions = gpu.storage_buffer("air-motions", bodies * 12);
        // For free bodies there are also the sums that wait, and the 21 numbers that say how the
        // push depends on the speed.
        let forces = gpu.storage_buffer("air-forces", bodies * (2 * FORCE_WORDS as u32 + 42));
        let memory = gpu.storage_buffer(
            "air-memory",
            settings.memory().1 as u32 * 2 * D::AXES as u32,
        );
        let flow = gpu.storage_buffer("air-flow", settings.count() as u32 * (D::AXES as u32 + 1));
        let pushes = settings
            .outside_push
            .then(|| gpu.storage_buffer("air-pushes", settings.count() as u32 * D::AXES as u32));
        let buffers = [
            &populations,
            &solids,
            &motions,
            &forces,
            &memory,
            &flow,
            &shape,
        ];
        let (pipelines, groups) =
            connect::<D>(gpu, &settings, &uniforms, buffers, pushes.as_ref(), None);
        let mut air = Self {
            settings,
            bodies,
            uniforms,
            populations,
            solids,
            shape,
            motions,
            memory,
            flow,
            forces,
            pushes,
            pipelines,
            groups,
            steps: 0,
            summed: 0,
            moving: None,
            early: false,
            told: vec![GpuMotion::default(); bodies as usize],
            frees: None,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        air.write_settings(gpu, &mut encoder);
        let nothing = vec![NOTHING; stride as usize];
        gpu.record_write(&mut encoder, &air.solids, &nothing);
        gpu.record_write(&mut encoder, &air.shape, &nothing);
        air.restart(gpu, &mut encoder, start);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(air)
    }

    /// The settings in use.
    pub fn settings(&self) -> &AirSettings<D> {
        &self.settings
    }

    /// Steps since the start.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Velocity and pressure of every cell after the last [`Air::encode_flow`]: `DIM + 1` values
    /// of `f32` each, the cells along x first. The pressure is the difference from still air.
    pub fn flow(&self) -> &wgpu::Buffer {
        &self.flow
    }

    /// What is solid: a word for each cell, with the distance to the surface in quarters of a cell
    /// and 16 bits below, as `pack2x16snorm` writes it, and the body above. The top bit says
    /// that a solid cell is near. Rows are one longer than the box where an axis has sides.
    pub fn solids(&self) -> &wgpu::Buffer {
        &self.solids
    }

    /// The force on each body: 6 numbers of 64 bits each, the low half first. Three are the force
    /// in units of 2^-30, three the torque in units of 2^-20, summed over the steps of the last
    /// [`Air::encode`]. Multiply by [`Air::force_unit`] and [`Air::torque_unit`] and divide by
    /// the number of steps.
    pub fn forces(&self) -> &wgpu::Buffer {
        &self.forces
    }

    /// The force on the air for each volume of it, `DIM` values of `f32` for each cell, the cells
    /// along x first. A shader of the caller can write it, and it acts in every step until it
    /// is changed. There is one if [`AirSettings::outside_push`] is on, with zeros at the start.
    pub fn outside_push(&self) -> Option<&wgpu::Buffer> {
        self.pushes.as_ref()
    }

    /// What a force of 1 in the units of the grid is outside.
    pub fn force_unit(&self) -> f64 {
        let size = f64::from(self.settings.cell_size);
        let speed = size / f64::from(self.settings.time_step);
        f64::from(self.settings.density)
            * speed
            * speed
            * if D::AXES == 2 { size } else { size * size }
    }

    /// What a torque of 1 in the units of the grid is outside.
    pub fn torque_unit(&self) -> f64 {
        self.force_unit() * f64::from(self.settings.cell_size)
    }

    /// Everything but `cells`, `collision`, `storage`, `outside_push`, whether there are small
    /// eddies, and which axes wrap can change at any time.
    ///
    /// # Errors
    ///
    /// If one of those is different, or a setting is out of range. Nothing changes then.
    pub fn change(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        settings: AirSettings<D>,
    ) -> Result<(), AirError> {
        settings.check()?;
        let old = &self.settings;
        let wraps = |s: &AirSettings<D>| D::per_axis(|axis| s.sides[axis][0] == Side::Wrap);
        for (same, name) in [
            (old.cells == settings.cells, "cells"),
            (old.collision == settings.collision, "collision"),
            (old.storage == settings.storage, "storage"),
            (old.outside_push == settings.outside_push, "outside_push"),
            (wraps(old) == wraps(&settings), "which axes wrap"),
            (
                (old.small_eddies > 0.0) == (settings.small_eddies > 0.0),
                "whether there are small eddies",
            ),
        ] {
            if !same {
                return Err(AirError::Fixed(name));
            }
        }
        self.settings = settings;
        self.write_settings(gpu, encoder);
        Ok(())
    }

    fn write_settings(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        for (buffer, odd) in self.uniforms.iter().zip([false, true]) {
            gpu.record_write(encoder, buffer, &[self.settings.uniform(odd)]);
        }
    }

    /// The centre of the cell with this number.
    fn place(&self, mut cell: usize) -> D::Vec {
        D::vec(|axis| {
            let cells = self.settings.cells[axis] as usize;
            let at = cell % cells;
            cell /= cells;
            (at as f32 + 0.5) * self.settings.cell_size
        })
    }

    /// Start again with the velocity and pressure that `start` gives for each place.
    pub fn restart(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        start: impl Fn(D::Vec) -> (D::Vec, f32),
    ) {
        let cells = self.settings.count() as usize;
        let mut flow = Vec::with_capacity(cells * (D::AXES + 1));
        for cell in 0..cells {
            let (velocity, pressure) = start(self.place(cell));
            flow.extend((0..D::AXES).map(|axis| velocity[axis]));
            flow.push(pressure);
        }
        gpu.record_write(encoder, &self.flow, &flow);
        self.steps = 0;
        self.summed = 0;
        self.early = false;
        encoder.clear_buffer(&self.forces, 0, None);
        encoder.clear_buffer(&self.memory, 0, None);
        self.dispatch(encoder, &self.pipelines.start, &self.groups[0].start, 1);
    }

    /// Say what is solid and stays where it is. `solid` gives the distance to the closest surface
    /// from the centre of every cell, and whose it is. Where something solid goes away, the air
    /// starts with its velocity.
    pub fn set_solids(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        solid: impl Fn(D::Vec) -> Solid,
    ) {
        let mut words = vec![NOTHING; self.settings.stride() as usize];
        for cell in 0..self.settings.count() as usize {
            let (mut rest, mut place, mut stride) = (cell, 0, 1);
            for axis in 0..D::AXES {
                let cells = self.settings.cells[axis] as usize;
                place += rest % cells * stride;
                rest /= cells;
                stride *= self.settings.stored(axis) as usize;
            }
            words[place] = solid(self.place(cell)).word(self.settings.cell_size, self.bodies);
        }
        let to = self
            .moving
            .as_ref()
            .map_or(&self.shape, |moving| &moving.still);
        gpu.record_write(encoder, to, &words);
        self.move_solids(gpu, encoder, false);
    }

    /// Say where the solid things that move are now, on top of what [`Air::set_solids`] said. It
    /// is all worked out on the GPU, so this is fast enough for every step. How fast they move is
    /// in [`Air::set_motions`], which must come first.
    ///
    /// Air that a body covers gives it its momentum, and the air it leaves behind gets its
    /// velocity and takes momentum from it. Both are part of the forces of the next
    /// [`Air::encode`], so none is lost. Only when the number of shapes changes, they are
    /// there without having moved, and there is no force from that.
    pub fn set_shapes(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shapes: &[Shape<D>],
    ) {
        let mut list: Vec<GpuShape> = shapes
            .iter()
            .map(|shape| shape.gpu(self.settings.cell_size, 0.5, self.bodies))
            .collect();
        if list.is_empty() {
            list.push(no_shape());
        }
        let same = self
            .moving
            .as_ref()
            .is_some_and(|moving| moving.count == shapes.len());
        if !same {
            let (still, pipeline) = match self.moving.take() {
                Some(moving) => (moving.still, moving.pipeline),
                None => {
                    let still = gpu.storage_buffer("air-still", self.settings.stride() as u32);
                    encoder.copy_buffer_to_buffer(&self.shape, 0, &still, 0, None);
                    let source = program::source::<D>(
                        self.settings.collision,
                        self.settings.storage,
                        self.settings.small_eddies > 0.0,
                        self.settings.outside_push,
                        false,
                    );
                    (still, gpu.compute_pipeline(&source, "place_shapes"))
                }
            };
            let words = list.len() * size_of::<GpuShape>() / 4;
            let buffer = gpu.storage_buffer("air-shapes", words as u32);
            let group = gpu.bind_group(
                &pipeline,
                &[
                    (0, &self.uniforms[0]),
                    (7, &self.shape),
                    (8, &still),
                    (9, &buffer),
                ],
            );
            self.moving = Some(Moving {
                still,
                shapes: buffer,
                count: shapes.len(),
                pipeline,
                group,
            });
        }
        if let Some(moving) = &self.moving {
            gpu.record_write(encoder, &moving.shapes, &list);
        }
        self.move_solids(gpu, encoder, same);
    }

    /// Go from what was solid to what is now. With `count`, forces from that count.
    fn move_solids(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, count: bool) {
        self.clear_forces(encoder);
        if let Some(moving) = &self.moving {
            self.dispatch(encoder, &moving.pipeline, &moving.group, 1);
        }
        let groups = &self.groups[(self.steps % 2) as usize].change;
        for (pipeline, group) in self.pipelines.change.iter().zip(groups).take(2) {
            self.dispatch(encoder, pipeline, group, 1);
        }
        self.keep_shape(gpu, encoder);
        self.early = count;
    }

    /// The last part of that: what should be solid is solid now.
    fn keep_shape(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if let Some(frees) = &self.frees {
            gpu.record_write(encoder, &frees.nears, &[0_u32, 1, 1, 0]);
        }
        let group = &self.groups[(self.steps % 2) as usize].change[2];
        self.dispatch(encoder, &self.pipelines.change[2], group, 1);
        if let Some(frees) = &self.frees {
            encoder.copy_buffer_to_buffer(&frees.nears, 0, &frees.groups, 0, Some(12));
        }
    }

    /// Forget the forces of the last steps, but not what waits for the next one.
    fn clear_forces(&self, encoder: &mut wgpu::CommandEncoder) {
        if !self.early {
            let size = self.bodies as usize * FORCE_WORDS * size_of::<u32>();
            encoder.clear_buffer(&self.forces, 0, Some(size as u64));
        }
    }

    /// Say which bodies the air moves, the first one first. The others move as the program says.
    ///
    /// The air finds the speed of a free body together with its own step, so nothing goes wrong if
    /// the body is much lighter than the air. It only changes how fast the body moves, starting from
    /// [`Air::set_motions`]. Where the body goes is up to the caller: read the new speeds with
    /// [`Air::read_motions`], or give a physics engine the push of [`Air::read_forces`], and then
    /// call [`Air::set_motions`] and [`Air::set_shapes`].
    pub fn set_free(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        bodies: &[Option<Free<D>>],
    ) {
        if self.frees.is_none() {
            if bodies.iter().all(Option::is_none) {
                return;
            }
            let vectors = self.bodies * (FREE_VECTORS as u32 + 4);
            let bodies = gpu.storage_buffer("air-free-bodies", 4 * vectors);
            let mut start = vec![[0.0_f32; 4]; vectors as usize];
            let told = &mut start[self.bodies as usize * FREE_VECTORS..];
            for (body, motion) in told.as_chunks_mut::<4>().0.iter_mut().zip(&self.told) {
                body[..2].copy_from_slice(&motion.speeds());
            }
            gpu.record_write(encoder, &bodies, &start);
            let groups = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("air-near-groups"),
                size: 12,
                usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let frees = Frees {
                bodies,
                nears: gpu.storage_buffer("air-near-cells", self.settings.stride() as u32 + 4),
                groups,
            };
            let buffers = [
                &self.populations,
                &self.solids,
                &self.motions,
                &self.forces,
                &self.memory,
                &self.flow,
                &self.shape,
            ];
            (self.pipelines, self.groups) = connect::<D>(
                gpu,
                &self.settings,
                &self.uniforms,
                buffers,
                self.pushes.as_ref(),
                Some(&frees),
            );
            self.frees = Some(frees);
            // Nothing moves, but now the cells next to something solid are written down.
            self.keep_shape(gpu, encoder);
        }
        let settings = &self.settings;
        let mut words: Vec<_> = bodies
            .iter()
            .take(self.bodies as usize)
            .flat_map(|body| {
                body.map_or([[0.0; 4]; _], |body| {
                    body.gpu(settings.cell_size, settings.time_step, settings.density)
                })
            })
            .collect();
        words.resize(self.bodies as usize * FREE_VECTORS, [0.0; 4]);
        if let Some(frees) = &self.frees {
            gpu.record_write(encoder, &frees.bodies, &words);
        }
    }

    /// Say how the bodies move, the first one first. Others are at rest.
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
            .map(|motion| motion.gpu(settings.cell_size, settings.time_step, 0.5))
            .collect();
        self.told[..motions.len()].copy_from_slice(&motions);
        gpu.record_write(encoder, &self.motions, &motions);
    }

    fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        times: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        for _ in 0..times {
            self.cover(&mut pass);
        }
    }

    /// One invocation for each cell that holds air.
    fn cover(&self, pass: &mut wgpu::ComputePass<'_>) {
        let cells = |axis: usize| {
            if axis < D::AXES {
                self.settings.cells[axis]
            } else {
                1
            }
        };
        pass.dispatch_workgroups(cells(0).div_ceil(WORKGROUP), cells(1), cells(2));
    }

    /// Record `steps` steps. [`Air::forces`] gets their sum.
    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        self.encode_timed(encoder, steps, None);
    }

    /// The same as [`Air::encode`], with the time on the GPU.
    pub fn encode_timed(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        if steps == 0 {
            return;
        }
        self.clear_forces(encoder);
        self.early = false;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("air"),
            timestamp_writes,
        });
        for _ in 0..steps {
            let groups = &self.groups[(self.steps % 2) as usize];
            if let (Some(pipelines), Some(free), Some(frees)) =
                (&self.pipelines.free, &groups.free, &self.frees)
            {
                pass.set_pipeline(&pipelines[0]);
                pass.set_bind_group(0, &free[0], &[]);
                pass.dispatch_workgroups_indirect(&frees.groups, 0);
                pass.set_pipeline(&pipelines[1]);
                pass.set_bind_group(0, &free[1], &[]);
                pass.dispatch_workgroups(self.bodies.div_ceil(16), 1, 1);
            }
            pass.set_pipeline(&self.pipelines.step);
            pass.set_bind_group(0, &groups.step, &[]);
            self.cover(&mut pass);
            self.steps += 1;
        }
        self.summed = steps;
    }

    /// Record writing the velocity and pressure of every cell to [`Air::flow`].
    pub fn encode_flow(&self, encoder: &mut wgpu::CommandEncoder) {
        let odd = (self.steps % 2) as usize;
        self.dispatch(encoder, &self.pipelines.look, &self.groups[odd].look, 1);
    }

    /// Wait for the GPU and read the mean force on each body during the last [`Air::encode`].
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read_forces(&self, gpu: &GpuContext) -> Result<Vec<Force<D>>, AirError> {
        let words: Vec<u32> = read_buffer(gpu, &self.forces, self.bodies as usize * FORCE_WORDS)?;
        let units = [
            self.force_unit() / f64::from(1 << 30),
            self.torque_unit() / f64::from(1 << 20),
        ];
        Ok(forces(&words, self.summed, units))
    }

    /// Wait for the GPU and read how the bodies move after the last [`Air::encode`].
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read_motions(&self, gpu: &GpuContext) -> Result<Vec<Motion<D>>, AirError> {
        let motions: Vec<GpuMotion> = read_buffer(gpu, &self.motions, self.bodies as usize)?;
        let settings = &self.settings;
        Ok(motions
            .iter()
            .map(|motion| motion.read(settings.cell_size, settings.time_step, 0.5))
            .collect())
    }

    /// Wait for the GPU and read the velocity and pressure of every cell.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read_flow(&self, gpu: &GpuContext) -> Result<Vec<(D::Vec, f32)>, AirError> {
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
}
