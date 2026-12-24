//! Shallow water: waves that are much longer than the water is deep, such as tides, tsunamis,
//! floods and the last part of the way to a beach.
//!
//! All water in a column flows at the same speed, and all waves go at the same one, which is
//! that of falling by half the depth. Fronts break into steps, land can fall dry and be flooded.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec2;
use ferron_gpu::{GpuContext, read_buffer};

use crate::error::{check, check_not_negative, check_positive};
use crate::lattice::{Stage, compute_pass, filled, uniform_buffer};
use crate::{FieldError, Signal};

/// The steps that one upload of swells is for.
const BEATS: u32 = 64;

/// The ground below water, and the land around it: a height for each cell of a grid.
///
/// A grid that is one cell wide is a canal, seen from the side. All others are a sea, seen from
/// above, with x and z as the axes of the grid and y up.
#[derive(Clone, Debug, PartialEq)]
pub struct Floor {
    size: [u32; 2],
    spacing: f32,
    heights: Vec<f32>,
}

impl Floor {
    /// A canal of `cells` cells that are `spacing` long. `height` gets the middle of each.
    ///
    /// # Panics
    ///
    /// If there are no cells, or `spacing` isn't above 0.
    pub fn canal(cells: u32, spacing: f32, height: impl Fn(f32) -> f32) -> Self {
        Self::sea([cells, 1], spacing, |place| height(place.x))
    }

    /// A sea with cells along x and z. `height` gets the middle of each.
    ///
    /// # Panics
    ///
    /// If there are no cells, more than fit into a `u32`, or `spacing` isn't above 0.
    pub fn sea(size: [u32; 2], spacing: f32, height: impl Fn(Vec2) -> f32) -> Self {
        assert!(spacing.is_finite() && spacing > 0.0, "a cell needs a width");
        let count = size[0].checked_mul(size[1]);
        assert!(count.is_some_and(|count| count > 0), "a grid needs cells");
        let mut floor = Self {
            size,
            spacing,
            heights: vec![],
        };
        floor.heights = floor.places().map(height).collect();
        floor
    }

    /// The middles of all cells, with neighbours along x next to each other.
    pub fn places(&self) -> impl Iterator<Item = Vec2> + use<> {
        let Self { size, spacing, .. } = *self;
        (0..size[1]).flat_map(move |z| {
            (0..size[0]).map(move |x| (Vec2::new(x as f32, z as f32) + 0.5) * spacing)
        })
    }

    /// How many cells there are along x and along z.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// How wide a cell is.
    pub fn spacing(&self) -> f32 {
        self.spacing
    }

    /// The height of the ground in each cell, in the order of [`Floor::places`].
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// Change the height of all cells. `change` gets the middle of each and its height.
    pub fn reshape(&mut self, change: impl Fn(Vec2, f32) -> f32) {
        let places = self.places();
        for (height, place) in self.heights.iter_mut().zip(places) {
            *height = change(place, *height);
        }
    }

    /// Along how many axes water can flow.
    fn axes(&self) -> u32 {
        self.size.iter().filter(|&&cells| cells > 1).count().max(1) as u32
    }
}

/// What water does at one end of an axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shore {
    /// A wall.
    Wall,
    /// The other end follows. It has to say the same.
    Wrap,
    /// Waves leave.
    Open,
    /// Waves leave, and others come in from still water.
    Swell {
        /// How high they are.
        height: f32,
        /// What they look like over time.
        signal: Signal,
    },
}

/// How water moves on in a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Flow {
    /// All values are the same in a whole cell, and each step is one simple one (Godunov, Euler).
    Simple,
    /// They are sloped, and a step is the mean of two (van Leer, Heun).
    #[default]
    Sharp,
}

/// Everything about shallow water but the ground.
#[derive(Clone, Debug, PartialEq)]
pub struct ShallowSettings {
    /// How fast things fall.
    pub gravity: f32,
    /// How rough the ground is, as Manning's number: 0.02 for sand or concrete, 0.1 for woods. It
    /// is in SI units.
    pub roughness: f32,
    /// How high still water is outside of open ends.
    pub level: f32,
    /// What is at the ends of x and z.
    pub shores: [[Shore; 2]; 2],
    /// Water that is less deep than this doesn't flow.
    pub dry: f32,
    /// How steps are taken.
    pub flow: Flow,
    /// How much time a step takes.
    pub time_step: f32,
}

impl ShallowSettings {
    /// Smooth ground and walls around it, in SI units, with steps that suit this ground and
    /// water that is up to `deepest` deep.
    pub fn new(floor: &Floor, deepest: f32) -> Self {
        let mut settings = Self {
            gravity: 9.81,
            roughness: 0.0,
            level: 0.0,
            shores: [[Shore::Wall; 2]; 2],
            dry: 1e-4 * deepest,
            flow: Flow::default(),
            time_step: 0.0,
        };
        settings.time_step = 0.5 * settings.longest_time_step(floor, deepest);
        settings
    }

    /// The longest step for water that is this deep and almost still. The water of a dam that
    /// breaks is twice as fast as a wave in it, and needs steps of half the length.
    pub fn longest_time_step(&self, floor: &Floor, deepest: f32) -> f32 {
        let wave = libm::sqrtf(self.gravity * deepest);
        floor.spacing / wave / floor.axes() as f32
    }

    fn check(&self, floor: &Floor) -> Result<(), FieldError> {
        check_positive("gravity", self.gravity)?;
        check_not_negative("the roughness", self.roughness)?;
        check_positive("the depth that counts as dry", self.dry)?;
        check_positive("the time step", self.time_step)?;
        check("the level", self.level, self.level.is_finite(), "a number")?;
        for (axis, [below, above]) in self.shores.iter().enumerate() {
            if (*below == Shore::Wrap) != (*above == Shore::Wrap) {
                return Err(FieldError::Wrap(axis));
            }
        }
        let ok = floor.heights.iter().all(|height| height.is_finite());
        check("a height of the ground", f32::NAN, ok, "a number")
    }
}

/// `Water` in `shallow.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    size: [u32; 3],
    edges: u32,
    spacing: f32,
    gravity: f32,
    time_step: f32,
    friction: f32,
    dry: f32,
    level: f32,
    most: f32,
    _pad: u32,
}

const _: () = assert!(size_of::<Uniform>() == 48);

/// `Poke` in `splash.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Poke {
    at: [f32; 2],
    radius: f32,
    height: f32,
    size: [u32; 2],
    _pad: [u32; 2],
}

/// How much water there is, and what it does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShallowTotals {
    /// The volume. In a canal it is for each unit of width.
    pub volume: f64,
    /// The energy by the density of water, compared with still water at a level of 0.
    pub energy: f64,
    /// How much of that is in the motion.
    pub motion: f64,
    /// The speed of the fastest wave, with that of the water it is on.
    pub fastest: f64,
    /// How many cells that wave goes in a step. Above about 1, or a half in a sea, the method
    /// can't follow.
    pub courant: f64,
}

/// Shallow water on a grid.
pub struct Shallow {
    settings: ShallowSettings,
    floor: Floor,
    buffers: Buffers,
    /// The parts of a step.
    parts: Vec<Stage>,
    tick: Stage,
    totals: [Stage; 2],
    splash: Stage,
    splashes: Vec<Poke>,
    /// Whether the ground or the settings changed since the last step.
    changed: bool,
    steps: u64,
    time: f64,
}

struct Buffers {
    uniform: wgpu::Buffer,
    ground: wgpu::Buffer,
    now: wgpu::Buffer,
    swells: wgpu::Buffer,
    clock: wgpu::Buffer,
    total: wgpu::Buffer,
    poke: wgpu::Buffer,
}

impl Shallow {
    /// The limits a device needs for a grid of `size` cells along x and z.
    pub fn required_limits(size: [u32; 2]) -> wgpu::Limits {
        let faces = (u64::from(size[0]) + 1) * (u64::from(size[1]) + 1) * 32;
        let base = wgpu::Limits::default();
        wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(faces),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(faces),
            max_compute_workgroups_per_dimension: base
                .max_compute_workgroups_per_dimension
                .max(size[1] + 1),
            ..base
        }
    }

    /// Set up still water. `level` says how high its surface is at a place on the grid. Where the
    /// ground is higher, it is dry.
    ///
    /// Fails if the settings make no sense, a step is too long for the deepest water, or the device doesn't meet
    /// [`Shallow::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: ShallowSettings,
        floor: Floor,
        level: impl Fn(Vec2) -> f32,
    ) -> Result<Self, FieldError> {
        settings.check(&floor)?;
        gpu.require_limits(&Self::required_limits(floor.size))?;
        let size = floor.size;
        let count = size[0] * size[1];
        let levels = floor.places().zip(&floor.heights);
        let mut start: Vec<f32> = levels.map(|(at, ground)| level(at).max(*ground)).collect();
        let depths = start
            .iter()
            .zip(&floor.heights)
            .map(|(level, ground)| level - ground);
        let deepest = depths.fold(0.0, f32::max);
        let longest = settings.longest_time_step(&floor, deepest);
        if settings.time_step > longest {
            return Err(FieldError::TimeStep {
                time_step: f64::from(settings.time_step),
                longest: f64::from(longest),
            });
        }
        start.resize(count as usize * 3, 0.0);
        let buffers = Buffers {
            uniform: uniform_buffer(gpu, "water", bytemuck::bytes_of(&raw(&settings, &floor))),
            ground: filled(gpu, "ground", bytemuck::cast_slice(&floor.heights)),
            now: filled(gpu, "water", bytemuck::cast_slice(&start)),
            swells: gpu.storage_buffer("swells", BEATS * 4),
            clock: gpu.storage_buffer("clock", 1),
            total: gpu.storage_buffer("total", 4),
            poke: uniform_buffer(gpu, "poke", bytemuck::bytes_of(&Poke::zeroed())),
        };
        let middle = gpu.storage_buffer("water halfway", count * 3);
        let faces = gpu.storage_buffer("faces", (size[0] + 1) * (size[1] + 1) * 8);
        let drains = gpu.storage_buffer("drains", count);
        let rows = gpu.storage_buffer("rows", size[1] * 4);
        let shader = include_str!("shaders/shallow.wgsl");
        let sharp = settings.flow == Flow::Sharp;
        // One simple step, or two and the mean of the start and the end.
        let halves = if sharp {
            vec![
                (&buffers.now, &middle, false),
                (&middle, &buffers.now, true),
            ]
        } else {
            vec![(&buffers.now, &middle, true)]
        };
        let source = |last: bool| {
            let blend = sharp && last;
            format!(
                "const SHARP = {sharp};\nconst BLEND = {blend};\nconst LAST = {last};\n{shader}"
            )
        };
        let Buffers {
            uniform,
            ground,
            swells,
            clock,
            ..
        } = &buffers;
        let mut parts = vec![];
        for (from, to, last) in halves {
            let source = source(last);
            let around = [size[0].div_ceil(64), size[1], 1];
            let flow = [
                (0, uniform),
                (1, ground),
                (2, from),
                (4, &faces),
                (6, swells),
                (7, clock),
            ];
            let faces_too = [(size[0] + 1).div_ceil(64), size[1] + 1, 1];
            parts.push(Stage::new(gpu, &source, "flow", &flow, faces_too));
            let drain = [
                (0, uniform),
                (1, ground),
                (2, from),
                (4, &faces),
                (5, &drains),
            ];
            parts.push(Stage::new(gpu, &source, "drain", &drain, around));
            let update = [
                (0, uniform),
                (1, ground),
                (2, from),
                (3, to),
                (4, &faces),
                (5, &drains),
                (6, swells),
                (7, clock),
            ];
            parts.push(Stage::new(gpu, &source, "update", &update, around));
        }
        if !sharp {
            // The step ended in the other buffer.
            let copy = include_str!("shaders/copy.wgsl");
            let groups = [size[0].div_ceil(64), size[1] * 3, 1];
            let buffers = [(0, &middle), (1, &buffers.now)];
            parts.push(Stage::new(gpu, copy, "copy", &buffers, groups));
        }
        let plain = source(true);
        let totals = [&plain, include_str!("shaders/totals.wgsl")].concat();
        Ok(Self {
            parts,
            tick: Stage::new(gpu, &plain, "tick", &[(7, clock)], [1; 3]),
            totals: [
                Stage::new(
                    gpu,
                    &totals,
                    "add_rows",
                    &[(0, uniform), (1, ground), (2, &buffers.now), (8, &rows)],
                    [size[1].div_ceil(64), 1, 1],
                ),
                Stage::new(
                    gpu,
                    &totals,
                    "add_all",
                    &[(0, uniform), (8, &rows), (9, &buffers.total)],
                    [1; 3],
                ),
            ],
            splash: Stage::new(
                gpu,
                include_str!("shaders/splash.wgsl"),
                "splash",
                &[(0, &buffers.poke), (1, &buffers.now), (2, ground)],
                [size[0].div_ceil(64), size[1], 1],
            ),
            splashes: vec![],
            changed: false,
            settings,
            floor,
            buffers,
            steps: 0,
            time: 0.0,
        })
    }

    /// The settings in use.
    pub fn settings(&self) -> &ShallowSettings {
        &self.settings
    }

    /// The ground in use.
    pub fn floor(&self) -> &Floor {
        &self.floor
    }

    /// Other ground from the next step on. The surface of the water stays where it is, so ground
    /// that rises takes the place of water, and water that falls dry is gone.
    pub fn set_floor(&mut self, floor: Floor) -> Result<(), FieldError> {
        if floor.size != self.floor.size || floor.spacing.to_bits() != self.floor.spacing.to_bits()
        {
            return Err(FieldError::OtherSize);
        }
        self.settings.check(&floor)?;
        self.floor = floor;
        self.changed = true;
        Ok(())
    }

    /// Other settings from the next step on. [`ShallowSettings::flow`] has to stay as it is.
    pub fn set_settings(&mut self, settings: ShallowSettings) -> Result<(), FieldError> {
        if settings.flow != self.settings.flow {
            return Err(FieldError::OtherSize);
        }
        settings.check(&self.floor)?;
        self.settings = settings;
        self.changed = true;
        Ok(())
    }

    /// Add water in a round patch before the next step, or take some if `height` is below 0. The
    /// surface moves by this much in its middle.
    pub fn splash(&mut self, at: Vec2, radius: f32, height: f32) {
        let spacing = self.floor.spacing;
        self.splashes.push(Poke {
            at: (at / spacing).to_array(),
            radius: radius / spacing,
            height,
            size: self.floor.size,
            _pad: [0; 2],
        });
    }

    /// Record `steps` steps.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        if self.changed {
            self.changed = false;
            let raw = raw(&self.settings, &self.floor);
            gpu.record_write(encoder, &self.buffers.uniform, &[raw]);
            gpu.record_write(encoder, &self.buffers.ground, &self.floor.heights);
        }
        for poke in std::mem::take(&mut self.splashes) {
            gpu.record_write(encoder, &self.buffers.poke, &[poke]);
            self.splash.encode(&mut compute_pass(encoder, "splash"));
        }
        let step = f64::from(self.settings.time_step);
        let mut left = steps;
        while left > 0 {
            let some = left.min(BEATS);
            left -= some;
            let swells: Vec<[f32; 4]> = (0..some)
                .map(|i| {
                    let time = self.time + (f64::from(i) + 0.5) * step;
                    let [[a, b], [c, d]] = self.settings.shores.map(|ends| {
                        ends.map(|shore| match shore {
                            Shore::Swell { height, signal } => height * signal.at(time) as f32,
                            _ => 0.0,
                        })
                    });
                    [a, b, c, d]
                })
                .collect();
            gpu.record_write(encoder, &self.buffers.swells, &swells);
            encoder.clear_buffer(&self.buffers.clock, 0, None);
            let mut pass = compute_pass(encoder, "water");
            for _ in 0..some {
                self.parts.iter().for_each(|part| part.encode(&mut pass));
                self.tick.encode(&mut pass);
            }
            drop(pass);
            self.steps += u64::from(some);
            self.time += f64::from(some) * step;
        }
    }

    /// Time that has passed.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps recorded so far.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// One `f32` for each cell, in the order of [`Floor::places`]: how high the surface is, or the
    /// ground where it is dry. Then as many for the water that flows along x through each unit of
    /// width, and then for that along z.
    pub fn values(&self) -> &wgpu::Buffer {
        &self.buffers.now
    }

    /// The height of the ground in each cell.
    pub fn ground(&self) -> &wgpu::Buffer {
        &self.buffers.ground
    }

    /// Record replacing all [`Shallow::values`].
    pub fn encode_values(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        values: &[f32],
    ) -> Result<(), FieldError> {
        if values.len() != self.floor.heights.len() * 3 {
            return Err(FieldError::OtherSize);
        }
        gpu.record_write(encoder, &self.buffers.now, values);
        Ok(())
    }

    /// Record adding up the water, into [`Shallow::totals`].
    pub fn encode_totals(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = compute_pass(encoder, "totals");
        self.totals.iter().for_each(|stage| stage.encode(&mut pass));
    }

    /// Four `f32`, for [`Shallow::totals_from`].
    pub fn totals(&self) -> &wgpu::Buffer {
        &self.buffers.total
    }

    /// What the numbers in [`Shallow::totals`] mean.
    pub fn totals_from(&self, raw: [f32; 4]) -> ShallowTotals {
        let spacing = f64::from(self.floor.spacing);
        let cell = libm::pow(spacing, f64::from(self.floor.axes()));
        let [depth, energy, fastest, motion] = raw.map(f64::from);
        ShallowTotals {
            volume: depth * cell,
            energy: energy * cell,
            motion: motion * cell,
            fastest: fastest.max(0.0),
            courant: fastest.max(0.0) * f64::from(self.settings.time_step) / spacing,
        }
    }

    /// Add up, and wait for the result.
    pub fn read_totals(&self, gpu: &GpuContext) -> Result<ShallowTotals, FieldError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode_totals(&mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let raw: Vec<f32> = read_buffer(gpu, self.totals(), 4)?;
        Ok(self.totals_from(std::array::from_fn(|i| raw[i])))
    }
}

fn raw(settings: &ShallowSettings, floor: &Floor) -> Uniform {
    let mut edges = 0;
    for (axis, ends) in settings.shores.iter().enumerate() {
        for (end, shore) in ends.iter().enumerate() {
            let kind = match shore {
                Shore::Wall => 0,
                Shore::Open | Shore::Swell { .. } => 1,
                Shore::Wrap => 2,
            };
            edges |= kind << (2 * (2 * axis + end));
        }
    }
    Uniform {
        size: [floor.size[0], floor.size[1], 1],
        edges,
        spacing: floor.spacing,
        gravity: settings.gravity,
        time_step: settings.time_step,
        friction: settings.roughness * settings.roughness,
        dry: settings.dry,
        level: settings.level,
        most: floor.spacing / settings.time_step / floor.axes() as f32,
        _pad: 0,
    }
}
