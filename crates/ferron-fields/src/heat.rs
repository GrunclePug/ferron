//! Heat that spreads through materials, and leaves through surfaces.
//!
//! Each cell gives heat to its neighbours, as much as they get. A simple step can't be longer than
//! the time heat needs to cross a cell, which gets four times as short with cells of half the
//! size. The default is a method of many stages, of which each step takes about as many as the
//! square root of the simple steps that it replaces.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, read_buffer, write_out_loops};

use crate::error::{check, check_not_negative, check_positive};
use crate::lattice::{Stage, compute_pass, filled, sizes, uniform_buffer};
use crate::sound::check_materials;
use crate::source::wide;
use crate::stepping::parts;
use crate::{FieldError, Map, Stepping};

/// The most stages that a step can have.
const MOST_STAGES: u32 = 1001;

/// Each stage has its own settings, at a distance that all devices can handle.
const APART: u64 = 256;

/// What a cell is filled with, as far as heat goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Substance {
    /// Something that heat goes through, and that gets warmer.
    Conductor {
        /// The power that goes through each area for each degree of temperature along each length.
        conductivity: f32,
        /// The heat that each volume needs for each degree: the density times the specific heat.
        capacity: f32,
        /// The power that each volume makes, or takes away if it is below 0.
        power: f32,
    },
    /// Something so large that it stays at its temperature.
    Held {
        /// Its temperature.
        temperature: f32,
    },
    /// Moving air or water, that carries heat off a surface.
    Coolant {
        /// Its temperature far from the surface.
        temperature: f32,
        /// The power that goes over from each area of a surface for each degree.
        transfer: f32,
    },
}

impl Substance {
    /// Aluminium, in SI units and without a power of its own.
    pub const ALUMINIUM: Self = Self::conductor(237.0, 2.42e6);
    /// Copper.
    pub const COPPER: Self = Self::conductor(401.0, 3.45e6);
    /// Steel.
    pub const STEEL: Self = Self::conductor(45.0, 3.8e6);
    /// Silicon.
    pub const SILICON: Self = Self::conductor(148.0, 1.66e6);
    /// Window glass.
    pub const GLASS: Self = Self::conductor(1.0, 2.1e6);
    /// Brick.
    pub const BRICK: Self = Self::conductor(0.7, 1.4e6);
    /// Foam, as in the walls of houses.
    pub const FOAM: Self = Self::conductor(0.035, 4.5e4);

    /// Something without a power of its own.
    pub const fn conductor(conductivity: f32, capacity: f32) -> Self {
        Self::Conductor {
            conductivity,
            capacity,
            power: 0.0,
        }
    }

    /// The same with a power for each volume.
    pub fn with_power(self, power: f32) -> Self {
        match self {
            Self::Conductor {
                conductivity,
                capacity,
                ..
            } => Self::Conductor {
                conductivity,
                capacity,
                power,
            },
            other => other,
        }
    }
}

/// What heat does at one end of an axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeatEdge {
    /// It stays inside.
    Insulated,
    /// The other end follows. It has to say the same.
    Wrap,
    /// The surface stays at a temperature.
    Held(f32),
    /// Something flows past and carries heat off.
    Cooled {
        /// Its temperature.
        temperature: f32,
        /// The power that goes over for each area and degree.
        transfer: f32,
    },
}

/// Everything about the heat but the map.
#[derive(Clone, Debug, PartialEq)]
pub struct HeatSettings<D: Dim> {
    /// What the numbers in the map stand for.
    pub substances: Vec<Substance>,
    /// What is at the ends of each axis.
    pub edges: D::PerAxis<[HeatEdge; 2]>,
    /// How warm everything is at the start.
    pub temperature: f32,
    /// How steps are taken.
    pub stepping: Stepping,
    /// How much time a step takes. It can be long.
    pub time_step: f32,
}

impl<D: Dim> HeatSettings<D> {
    /// These substances with insulated edges, at 20 degrees.
    pub fn new(substances: Vec<Substance>, time_step: f32) -> Self {
        Self {
            substances,
            edges: D::per_axis(|_| [HeatEdge::Insulated; 2]),
            temperature: 20.0,
            stepping: Stepping::default(),
            time_step,
        }
    }

    fn check(&self, map: &Map<D>) -> Result<(), FieldError> {
        let finite = |name, value: f32| check(name, value, value.is_finite(), "a number");
        for substance in &self.substances {
            match *substance {
                Substance::Conductor {
                    conductivity,
                    capacity,
                    power,
                } => {
                    check_positive("the conductivity of a substance", conductivity)?;
                    check_positive("the capacity of a substance", capacity)?;
                    finite("the power of a substance", power)?;
                }
                Substance::Held { temperature } => finite("a held temperature", temperature)?,
                Substance::Coolant {
                    temperature,
                    transfer,
                } => {
                    finite("the temperature of a coolant", temperature)?;
                    check_not_negative("the transfer to a coolant", transfer)?;
                }
            }
        }
        for axis in 0..D::AXES {
            let [below, above] = self.edges[axis];
            if (below == HeatEdge::Wrap) != (above == HeatEdge::Wrap) {
                return Err(FieldError::Wrap(axis));
            }
            for edge in [below, above] {
                match edge {
                    HeatEdge::Insulated | HeatEdge::Wrap => {}
                    HeatEdge::Held(temperature) => {
                        finite("the temperature of an edge", temperature)?
                    }
                    HeatEdge::Cooled {
                        temperature,
                        transfer,
                    } => {
                        finite("the temperature of an edge", temperature)?;
                        check_not_negative("the transfer of an edge", transfer)?;
                    }
                }
            }
        }
        finite("the temperature at the start", self.temperature)?;
        check_positive("the time step", self.time_step)?;
        let count = self.substances.len();
        let ok = (1..=256).contains(&count);
        check(
            "the number of substances",
            count as u32,
            ok,
            "from 1 to 256",
        )?;
        check_materials(map, count)
    }

    /// What is in a cell: how it conducts, and its capacity. Nothing if it doesn't conduct.
    fn conductor(&self, cell: u32) -> Option<[f64; 2]> {
        let of = |i: u32| match self.substances[(i & 0xff) as usize] {
            Substance::Conductor {
                conductivity,
                capacity,
                ..
            } => Some([conductivity, capacity].map(f64::from)),
            _ => None,
        };
        let share = f64::from(cell >> 16 & 0xff) / 255.0;
        if share == 0.0 {
            return of(cell);
        }
        match (of(cell), of(cell >> 8)) {
            (Some(a), Some(b)) => Some([0, 1].map(|i| a[i] + (b[i] - a[i]) * share)),
            (a, b) => {
                if share > 0.5 {
                    b
                } else {
                    a
                }
            }
        }
    }

    /// The longest simple step that is stable for a map: the time in which some cell would give
    /// away all its heat.
    pub fn longest_simple_step(&self, map: &Map<D>) -> f64 {
        let spacing = f64::from(map.spacing());
        let size = sizes(map);
        let strides = [1, size[0] as usize, (size[0] * size[1]) as usize];
        let conductors: Vec<Option<[f64; 2]>> = map
            .cells()
            .iter()
            .map(|&cell| self.conductor(cell))
            .collect();
        let mut fastest: f64 = 0.0;
        for (i, own) in conductors.iter().enumerate() {
            let Some([conductivity, capacity]) = own else {
                continue;
            };
            let half = spacing / 2.0 / conductivity;
            let mut sum = 0.0;
            for axis in 0..D::AXES {
                let at = i / strides[axis] % size[axis] as usize;
                for (end, up) in [(0, false), (size[axis] as usize - 1, true)] {
                    // Next to anything else heat goes at most as fast as to a held surface.
                    let mut resistance = half;
                    if at == end {
                        let edge = self.edges[axis][usize::from(up)];
                        match edge {
                            HeatEdge::Insulated => continue,
                            HeatEdge::Cooled { transfer, .. } => {
                                resistance += 1.0 / f64::from(transfer);
                            }
                            HeatEdge::Held(_) | HeatEdge::Wrap => {}
                        }
                    } else {
                        let other = if up {
                            i + strides[axis]
                        } else {
                            i - strides[axis]
                        };
                        if let Some([conductivity, _]) = conductors[other] {
                            resistance += spacing / 2.0 / conductivity;
                        } else if let Substance::Coolant { transfer, .. } =
                            self.substances[usize::from(map.material(other))]
                        {
                            resistance += 1.0 / f64::from(transfer);
                        }
                    }
                    sum += 1.0 / resistance;
                }
            }
            fastest = fastest.max(sum / spacing / capacity);
        }
        1.0 / fastest
    }
}

/// `Side` in `heat.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RawSide {
    kind: u32,
    temperature: f32,
    transfer: f32,
    _pad: u32,
}

/// `Stage` in `heat.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RawStage {
    size: [u32; 3],
    wraps: u32,
    spacing: f32,
    last: f32,
    older: f32,
    step: f32,
    first: f32,
    number: u32,
    _pad: [u32; 2],
    sides: [RawSide; 6],
}

const _: () = assert!(size_of::<RawStage>() == 144);
const _: () = assert!(std::mem::offset_of!(RawStage, sides) == 48);

/// What a grid holds, and what goes in and out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatTotals {
    /// All heat above that at a temperature of 0. In 2D it is for each unit of depth.
    pub heat: f64,
    /// The power of all sources.
    pub input: f64,
    /// The power that leaves through the edges, and to what is held or carries heat off.
    pub output: f64,
    /// The highest temperature.
    pub hottest: f64,
}

/// Heat on a grid.
pub struct Heat<D: Dim> {
    settings: HeatSettings<D>,
    map: Map<D>,
    buffers: Buffers,
    pipeline: wgpu::ComputePipeline,
    stages: Vec<wgpu::BindGroup>,
    totals: [Stage; 2],
    poke: Stage,
    /// Patches to warm before the next step.
    pokes: Vec<Poke>,
    /// Whether the map or the settings changed since the last step.
    changed: bool,
    steps: u64,
}

struct Buffers {
    /// One block for each stage of a step.
    stages: wgpu::Buffer,
    cells: wgpu::Buffer,
    materials: wgpu::Buffer,
    now: wgpu::Buffer,
    next: wgpu::Buffer,
    starts: wgpu::Buffer,
    total: wgpu::Buffer,
    poke: wgpu::Buffer,
}

/// `Poke` in `warm.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Poke {
    at: [f32; 3],
    radius: f32,
    size: [u32; 3],
    warmer: f32,
}

impl<D: Dim> Heat<D> {
    /// The limits a device needs for a grid of `size` cells.
    pub fn required_limits(size: D::PerAxis<u32>) -> wgpu::Limits {
        let count: u64 = (0..D::AXES).map(|axis| u64::from(size[axis])).product();
        let longest = (0..D::AXES).map(|axis| size[axis]).max().unwrap_or(1);
        let base = wgpu::Limits::default();
        wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(count * 8),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(count * 8),
            max_compute_workgroups_per_dimension: base
                .max_compute_workgroups_per_dimension
                .max(longest),
            ..base
        }
    }

    /// Set up a place where everything is equally warm.
    ///
    /// Fails if the settings make no sense for the map, a step would need too many stages, or
    /// the device doesn't meet [`Heat::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: HeatSettings<D>,
        map: Map<D>,
    ) -> Result<Self, FieldError> {
        settings.check(&map)?;
        gpu.require_limits(&Self::required_limits(map.size()))?;
        let size = sizes(&map);
        let count = size.iter().product::<u32>();
        let rows = size[1] * size[2];
        let start = vec![settings.temperature; count as usize];
        let start = |label| filled(gpu, label, bytemuck::cast_slice(&start));
        let raw = raw_stages(&settings, &map)?;
        let buffers = Buffers {
            stages: uniform_buffer(gpu, "stages", &raw),
            cells: filled(gpu, "cells", bytemuck::cast_slice(map.cells())),
            materials: filled(
                gpu,
                "materials",
                bytemuck::cast_slice(&raw_materials(&settings)),
            ),
            now: start("temperatures"),
            next: start("next temperatures"),
            starts: gpu.storage_buffer("starts", count * 2),
            total: gpu.storage_buffer("total", 4),
            poke: uniform_buffer(gpu, "poke", bytemuck::bytes_of(&Poke::zeroed())),
        };
        let all = [size[0].div_ceil(64), size[1], size[2]];
        let source = [
            &format!("const AXES: u32 = {}u;\n", D::AXES),
            include_str!("shaders/heat.wgsl"),
        ]
        .concat();
        let totals = [&source, include_str!("shaders/totals.wgsl")].concat();
        let pipeline = gpu.compute_pipeline(&write_out_loops(&source), "stage");
        // Only the settings that all stages share matter here, so any of them will do.
        let shared = uniform_buffer(gpu, "stage", &raw[..size_of::<RawStage>()]);
        let rows_buffer = gpu.storage_buffer("rows", rows * 4);
        Ok(Self {
            stages: bind_stages(gpu, &pipeline, &buffers),
            totals: [
                Stage::new(
                    gpu,
                    &totals,
                    "add_rows",
                    &[
                        (0, &shared),
                        (1, &buffers.cells),
                        (2, &buffers.materials),
                        (3, &buffers.now),
                        (8, &rows_buffer),
                    ],
                    [rows.div_ceil(64), 1, 1],
                ),
                Stage::new(
                    gpu,
                    &totals,
                    "add_all",
                    &[(0, &shared), (8, &rows_buffer), (9, &buffers.total)],
                    [1; 3],
                ),
            ],
            poke: Stage::new(
                gpu,
                include_str!("shaders/warm.wgsl"),
                "warm",
                &[(0, &buffers.poke), (1, &buffers.now)],
                all,
            ),
            pokes: vec![],
            changed: false,
            pipeline,
            buffers,
            settings,
            map,
            steps: 0,
        })
    }

    /// The settings in use.
    pub fn settings(&self) -> &HeatSettings<D> {
        &self.settings
    }

    /// What is where.
    pub fn map(&self) -> &Map<D> {
        &self.map
    }

    /// How many times a step goes through all cells.
    pub fn stages(&self) -> usize {
        self.stages.len()
    }

    /// Put other things on the grid, from the next step on. They are as warm as what was there.
    pub fn set_map(&mut self, map: Map<D>) -> Result<(), FieldError> {
        check_materials(&map, self.settings.substances.len())?;
        if map.size() != self.map.size() || map.spacing() != self.map.spacing() {
            return Err(FieldError::OtherSize);
        }
        raw_stages(&self.settings, &map)?;
        self.map = map;
        self.changed = true;
        Ok(())
    }

    /// Change what the substances are, the edges or the steps, from the next step on. There have
    /// to be as many substances as before.
    pub fn set_settings(&mut self, settings: HeatSettings<D>) -> Result<(), FieldError> {
        if settings.substances.len() != self.settings.substances.len() {
            return Err(FieldError::OtherSize);
        }
        settings.check(&self.map)?;
        raw_stages(&settings, &self.map)?;
        self.settings = settings;
        self.changed = true;
        Ok(())
    }

    /// Make the middle of a round patch warmer by some degrees before the next step, and less
    /// towards its rim.
    pub fn warm(&mut self, at: D::Vec, radius: f32, warmer: f32) {
        let spacing = self.map.spacing();
        self.pokes.push(Poke {
            at: wide::<D>(at).map(|x| x as f32 / spacing),
            radius: radius / spacing,
            size: sizes(&self.map),
            warmer,
        });
    }

    /// Record `steps` steps.
    ///
    /// # Panics
    ///
    /// Never, because settings that need too many stages have been refused before.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        if self.changed {
            self.changed = false;
            let raw = raw_stages(&self.settings, &self.map).expect("the settings were checked");
            if raw.len() as u64 == self.buffers.stages.size() {
                gpu.record_write(encoder, &self.buffers.stages, &raw);
            } else {
                self.buffers.stages = uniform_buffer(gpu, "stages", &raw);
                self.stages = bind_stages(gpu, &self.pipeline, &self.buffers);
            }
            gpu.record_write(encoder, &self.buffers.cells, self.map.cells());
            let materials = raw_materials(&self.settings);
            gpu.record_write(encoder, &self.buffers.materials, &materials);
        }
        for poke in std::mem::take(&mut self.pokes) {
            gpu.record_write(encoder, &self.buffers.poke, &[poke]);
            self.poke.encode(&mut compute_pass(encoder, "warm"));
        }
        let size = sizes(&self.map);
        for _ in 0..steps {
            let mut pass = compute_pass(encoder, "heat");
            pass.set_pipeline(&self.pipeline);
            for stage in &self.stages {
                pass.set_bind_group(0, stage, &[]);
                pass.dispatch_workgroups(size[0].div_ceil(64), size[1], size[2]);
            }
            drop(pass);
            if self.stages.len() % 2 == 1 {
                let Buffers { now, next, .. } = &self.buffers;
                encoder.copy_buffer_to_buffer(next, 0, now, 0, now.size());
            }
        }
        self.steps += u64::from(steps);
    }

    /// Time that has passed.
    pub fn time(&self) -> f64 {
        self.steps as f64 * f64::from(self.settings.time_step)
    }

    /// Steps recorded so far.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The temperature: one `f32` for each cell, in the order of [`Map::cells`].
    pub fn values(&self) -> &wgpu::Buffer {
        &self.buffers.now
    }

    /// Record replacing all [`Heat::values`].
    pub fn encode_values(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        values: &[f32],
    ) -> Result<(), FieldError> {
        if values.len() != self.map.cells().len() {
            return Err(FieldError::OtherSize);
        }
        gpu.record_write(encoder, &self.buffers.now, values);
        Ok(())
    }

    /// Record adding up what there is, into [`Heat::totals`].
    pub fn encode_totals(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = compute_pass(encoder, "totals");
        self.totals.iter().for_each(|stage| stage.encode(&mut pass));
    }

    /// Four `f32`, for [`Heat::totals_from`].
    pub fn totals(&self) -> &wgpu::Buffer {
        &self.buffers.total
    }

    /// What the numbers in [`Heat::totals`] mean.
    pub fn totals_from(&self, raw: [f32; 4]) -> HeatTotals {
        let cell = libm::pow(f64::from(self.map.spacing()), D::AXES as f64);
        let [heat, input, hottest, output] = raw.map(f64::from);
        HeatTotals {
            heat: heat * cell,
            input: input * cell,
            output: output * cell,
            hottest,
        }
    }

    /// Add up, and wait for the result.
    pub fn read_totals(&self, gpu: &GpuContext) -> Result<HeatTotals, FieldError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode_totals(&mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let raw: Vec<f32> = read_buffer(gpu, self.totals(), 4)?;
        Ok(self.totals_from(std::array::from_fn(|i| raw[i])))
    }
}

/// `Material` in `heat.wgsl`.
fn raw_materials<D: Dim>(settings: &HeatSettings<D>) -> Vec<[u32; 4]> {
    let raw = |substance: &Substance| {
        let (kind, a, b, c) = match *substance {
            Substance::Conductor {
                conductivity,
                capacity,
                power,
            } => (0, conductivity, capacity, power),
            Substance::Held { temperature } => (1, temperature, 0.0, 0.0),
            Substance::Coolant {
                temperature,
                transfer,
            } => (2, temperature, transfer, 0.0),
        };
        [kind, a.to_bits(), b.to_bits(), c.to_bits()]
    };
    settings.substances.iter().map(raw).collect()
}

/// The settings of all stages, each at the start of its own block.
fn raw_stages<D: Dim>(settings: &HeatSettings<D>, map: &Map<D>) -> Result<Vec<u8>, FieldError> {
    let step = f64::from(settings.time_step);
    let long = step / settings.longest_simple_step(map) * 1.001;
    let ok = long < f64::from(MOST_STAGES * MOST_STAGES) / 8.0;
    check("the time step", step, ok, "shorter for such small cells")?;
    let parts = parts(settings.stepping, long);
    let ok = parts.len() <= MOST_STAGES as usize;
    check("the time step", step, ok, "shorter for such small cells")?;
    let mut wraps = 0;
    let mut sides = [RawSide::zeroed(); 6];
    for axis in 0..D::AXES {
        for (end, edge) in settings.edges[axis].iter().enumerate() {
            let (kind, temperature, transfer) = match *edge {
                HeatEdge::Insulated => (0, 0.0, 0.0),
                HeatEdge::Wrap => {
                    wraps |= 1 << axis;
                    (0, 0.0, 0.0)
                }
                HeatEdge::Held(temperature) => (1, temperature, 0.0),
                HeatEdge::Cooled {
                    temperature,
                    transfer,
                } => (2, temperature, transfer),
            };
            sides[2 * axis + end] = RawSide {
                kind,
                temperature,
                transfer,
                _pad: 0,
            };
        }
    }
    let mut raw = vec![0; parts.len() * APART as usize];
    for (i, part) in parts.iter().enumerate() {
        let stage = RawStage {
            size: sizes(map),
            wraps,
            spacing: map.spacing(),
            last: part.last as f32,
            older: part.older as f32,
            step: (part.step * step) as f32,
            first: (part.first * step) as f32,
            number: if settings.stepping == Stepping::Simple {
                0
            } else {
                i as u32
            },
            _pad: [0; 2],
            sides,
        };
        raw[i * APART as usize..][..size_of::<RawStage>()]
            .copy_from_slice(bytemuck::bytes_of(&stage));
    }
    Ok(raw)
}

/// Each stage reads what the one before it wrote.
fn bind_stages(
    gpu: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    buffers: &Buffers,
) -> Vec<wgpu::BindGroup> {
    let layout = pipeline.get_bind_group_layout(0);
    (0..buffers.stages.size() / APART)
        .map(|i| {
            let [from, to] = if i % 2 == 0 {
                [&buffers.now, &buffers.next]
            } else {
                [&buffers.next, &buffers.now]
            };

            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("stage"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &buffers.stages,
                            offset: i * APART,
                            size: wgpu::BufferSize::new(size_of::<RawStage>() as u64),
                        }),
                    },
                    whole(1, &buffers.cells),
                    whole(2, &buffers.materials),
                    whole(3, from),
                    whole(4, to),
                    whole(5, &buffers.starts),
                ],
            })
        })
        .collect()
}

fn whole(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}
