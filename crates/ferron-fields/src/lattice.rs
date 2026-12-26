//! What sound and light share: a staggered grid on the GPU, its walls and open edges, what makes
//! waves on it, and what listens to them.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, read_buffer};
use wgpu::util::DeviceExt as _;

use crate::error::check;
use crate::force::RawCage;
use crate::gauge::Meter;
use crate::{FieldError, Map, Signal, Weights};

/// What happens at one end of an axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// A wall, which waves bounce off.
    Wall,
    /// The other end follows. It has to say the same.
    Wrap,
    /// Waves leave. The outermost cells, a [perfectly matched layer](Layer), take them in.
    Open,
}

/// How open edges take in waves, with a convolutional perfectly matched layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// How many cells deep it is.
    pub depth: u32,
    /// What part of a wave comes back if it falls straight on the edge and the grid is fine.
    pub reflection: f32,
    /// Makes the layer better for waves that fade away along it, and worse for long ones. In
    /// inverse time.
    pub shift: f32,
}

impl Default for Layer {
    fn default() -> Self {
        Self {
            depth: 10,
            reflection: 1e-6,
            shift: 0.0,
        }
    }
}

/// `Lattice` in `lattice.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Uniform {
    size: [u32; 3],
    edges: u32,
    weights: [f32; 4],
    memory: [u32; 3],
    depth: u32,
    below: [f32; 4],
    above: [f32; 4],
    solid: [u32; 8],
}

const _: () = assert!(size_of::<Uniform>() == 112);
const _: () = assert!(std::mem::offset_of!(Uniform, below) == 48);

/// `Poke` in `poke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Poke {
    at: [f32; 3],
    radius: f32,
    first: u32,
    strength: f32,
    _pad: [u32; 2],
}

/// A function in a shader, and the bindings it uses.
pub(crate) type Step = (&'static str, &'static [u32]);

/// Shader names for a kind of wave, and which buffers its functions use.
pub(crate) struct Kind {
    /// WGSL after `slopes.wgsl`, with the functions `flow` and `brightness`.
    pub shader: &'static str,
    /// WGSL after that, with the functions in `halves`.
    pub steps: String,
    /// Constants for both, and for `survey.wgsl`.
    pub names: String,
    /// What to run for both halves of a step.
    pub halves: [Vec<Step>; 2],
    /// WGSL after `steps` with a function `measure`, if that isn't there yet, and the bindings it
    /// uses. The first gives the energy, and the second one something to count, if there is any.
    pub measures: Vec<Step>,
    /// Values for each cell.
    pub parts: u32,
    /// Values for the poles of each cell.
    pub poles: u32,
    /// Slopes across an axis that need their own memory in open edges.
    pub slots: u32,
}

/// What a simulation tells the grid about its settings.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rules {
    pub materials: Vec<[f32; 4]>,
    /// One bit for each material that is a wall.
    pub solid: [u32; 8],
    pub weights: Weights,
    /// Four values for each end of the axes.
    pub sides: [[f32; 4]; 2],
    /// Three factors for the middle and the lower face of each cell in an open edge.
    pub layers: Vec<[f32; 4]>,
    /// What materials follow in time.
    pub changes: Vec<Signal>,
}

/// The factors for open edges, for waves that go `courant` cells in a step at most.
pub(crate) fn layers(layer: Layer, courant: f64, time_step: f64) -> Vec<[f32; 4]> {
    let deep = f64::from(layer.depth);
    // How much it takes in for each step at its end. It grows with the third power of the depth.
    let most = -4.0 * libm::log(f64::from(layer.reflection)) * courant / (2.0 * deep);
    let factors = |depth: f64| {
        let depth = (depth / deep).clamp(0.0, 1.0);
        let loss = most * depth * depth * depth;
        let shift = f64::from(layer.shift) * time_step * (1.0 - depth);
        let keep = libm::exp(-(loss + shift));
        let add = if loss > 0.0 {
            loss / (loss + shift) * (keep - 1.0)
        } else {
            0.0
        };
        [keep as f32, add as f32, 1.0, 0.0]
    };
    (0..2 * layer.depth)
        .flat_map(|k| {
            let k = f64::from(k);
            let [middle, face] = if k < deep {
                [deep - k - 0.5, deep - k]
            } else {
                [k - deep + 0.5, k - deep]
            };
            [factors(middle), factors(face)]
        })
        .collect()
}

/// Whether the edges make sense and there are enough cells.
pub(crate) fn check_edges<D: Dim>(
    map: &Map<D>,
    edges: &D::PerAxis<[Edge; 2]>,
    layer: Layer,
    reach: usize,
) -> Result<(), FieldError> {
    let ok = layer.reflection > 0.0 && layer.reflection < 1.0;
    check(
        "the reflection of a layer",
        layer.reflection,
        ok,
        "between 0 and 1",
    )?;
    let ok = layer.shift.is_finite() && layer.shift >= 0.0;
    check(
        "the shift of a layer",
        layer.shift,
        ok,
        "a number, and not below 0",
    )?;
    let ok = (1..=256).contains(&layer.depth);
    check("the depth of a layer", layer.depth, ok, "from 1 to 256")?;
    for axis in 0..D::AXES {
        let [below, above] = edges[axis];
        if (below == Edge::Wrap) != (above == Edge::Wrap) {
            return Err(FieldError::Wrap(axis));
        }
        let open = [below, above].contains(&Edge::Open);
        let least = if open {
            2 * layer.depth + 1
        } else {
            reach as u32
        };
        let cells = map.size()[axis];
        if cells < least {
            return Err(FieldError::Size {
                axis,
                cells,
                needs: format!("needs at least {least} for its edges and slopes"),
            });
        }
    }
    Ok(())
}

/// How many `f32` the open edges have to remember, and where the part of each axis starts.
fn memory<D: Dim>(
    size: [u32; 3],
    edges: &D::PerAxis<[Edge; 2]>,
    layer: Layer,
    slots: u32,
) -> (u32, [u32; 3]) {
    let mut total = 0;
    let mut starts = [0; 3];
    for axis in 0..D::AXES {
        starts[axis] = total;
        if edges[axis].contains(&Edge::Open) {
            let across = size[(axis + 1) % 3] * size[(axis + 2) % 3];
            total += across * slots * 2 * layer.depth;
        }
    }
    (total, starts)
}

/// All axes of a grid. A flat one is one cell deep.
pub(crate) fn sizes<D: Dim>(map: &Map<D>) -> [u32; 3] {
    let size = map.size();
    std::array::from_fn(|axis| if axis < D::AXES { size[axis] } else { 1 })
}

/// The limits that a device needs for a grid of `size` cells with waves of `kind`.
pub(crate) fn required_limits<D: Dim>(size: D::PerAxis<u32>, kind: &Kind) -> wgpu::Limits {
    let count: u64 = (0..D::AXES).map(|axis| u64::from(size[axis])).product();
    let most = count * u64::from(kind.parts.max(kind.poles).max(1)) * 4;
    let longest = (0..D::AXES).map(|axis| size[axis]).max().unwrap_or(1);
    let base = wgpu::Limits::default();
    wgpu::Limits {
        max_buffer_size: base.max_buffer_size.max(most),
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(most),
        max_compute_workgroups_per_dimension: base
            .max_compute_workgroups_per_dimension
            .max(longest),
        ..base
    }
}

/// A function in a shader, ready to run.
pub(crate) struct Stage {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    /// Work groups along each axis.
    groups: [u32; 3],
}

impl Stage {
    pub(crate) fn new(
        gpu: &GpuContext,
        source: &str,
        entry: &str,
        buffers: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    ) -> Self {
        let pipeline = gpu.compute_pipeline(source, entry);
        let group = gpu.bind_group(&pipeline, buffers);
        Self {
            pipeline,
            group,
            groups,
        }
    }

    /// Bind other buffers.
    pub(crate) fn rebind(&mut self, gpu: &GpuContext, buffers: &[(u32, &wgpu::Buffer)]) {
        self.group = gpu.bind_group(&self.pipeline, buffers);
    }

    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        let [x, y, z] = self.groups;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(x, y, z);
    }
}

pub(crate) fn compute_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &str,
) -> wgpu::ComputePass<'a> {
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    })
}

/// Something that adds to one value of the grid in every step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Emitter {
    /// Which value.
    pub index: u32,
    /// How much it adds in a step when its signal is 1.
    pub weight: f32,
    /// How much later its signal comes.
    pub delay: f32,
    /// The number of its signal.
    pub signal: u32,
}

/// The steps that one upload of beats is for.
const BEATS: u32 = 64;

/// The moments that materials know: one more, for what is measured after the last step.
pub(crate) const MOMENTS: u32 = BEATS + 1;

/// What makes waves, before and after the second half of a step.
struct Sources {
    signals: Vec<Signal>,
    beats: wgpu::Buffer,
    stages: [Option<Stage>; 2],
}

/// Waves on a grid.
pub(crate) struct Lattice {
    size: [u32; 3],
    parts: u32,
    uniform: Uniform,
    /// What changed since the last step.
    news: News,
    time_step: f64,
    steps: u64,
    buffers: Buffers,
    survey: [Stage; 2],
    halves: [Vec<Stage>; 2],
    totals: [Stage; 2],
    /// The same for what else there is to count.
    counts: Option<[Stage; 2]>,
    /// What materials follow in time.
    changes: Vec<Signal>,
    poke: Stage,
    sources: Sources,
    listen: Stage,
    /// What measures the flow through gates before and after the second half of a step.
    gauges: Option<[Stage; 2]>,
    /// What takes means over time.
    blend: Option<Stage>,
    /// What picks frequencies out of the waves.
    tune: Option<Stage>,
    /// What measures forces on boxes after a step.
    weigh: Option<Stage>,
    shaders: Shaders,
}

/// WGSL that is needed again when something is added.
struct Shaders {
    sources: String,
    /// What the grid and its kind of wave have for all others.
    shared: String,
    gauge: String,
}

#[derive(Default)]
struct News {
    cells: Option<Vec<u32>>,
    rules: Option<Rules>,
    pokes: Vec<Poke>,
}

struct Buffers {
    uniform: wgpu::Buffer,
    waves: wgpu::Buffer,
    cells: wgpu::Buffer,
    marks: wgpu::Buffer,
    memory: wgpu::Buffer,
    layers: wgpu::Buffer,
    materials: wgpu::Buffer,
    poles: wgpu::Buffer,
    rows: wgpu::Buffer,
    total: wgpu::Buffer,
    counted: wgpu::Buffer,
    moments: wgpu::Buffer,
    clock: wgpu::Buffer,
    ears: wgpu::Buffer,
    heard: wgpu::Buffer,
    flows: wgpu::Buffer,
    forces: wgpu::Buffer,
    average: wgpu::Buffer,
    tones: wgpu::Buffer,
    poke: wgpu::Buffer,
}

impl Buffers {
    /// The ones with these binding numbers.
    fn pick(&self, bindings: &[u32]) -> Vec<(u32, &wgpu::Buffer)> {
        let find = |i| match i {
            0 => &self.uniform,
            1 => &self.waves,
            2 => &self.cells,
            3 => &self.marks,
            4 => &self.memory,
            5 => &self.layers,
            6 => &self.materials,
            7 => &self.poles,
            8 => &self.rows,
            14 => &self.clock,
            21 => &self.moments,
            _ => unreachable!("no kind of wave uses binding {i}"),
        };
        bindings.iter().map(|&i| (i, find(i))).collect()
    }
}

/// A buffer of `f32` for shaders, or of one if there are none.
pub(crate) fn filled(gpu: &GpuContext, label: &str, contents: &[u8]) -> wgpu::Buffer {
    let contents = if contents.is_empty() {
        &[0; 16]
    } else {
        contents
    };
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
}

pub(crate) fn uniform_buffer(gpu: &GpuContext, label: &str, contents: &[u8]) -> wgpu::Buffer {
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
}

impl Lattice {
    /// Set up a grid at rest. The settings have been checked.
    pub(crate) fn new<D: Dim>(
        gpu: &GpuContext,
        map: &Map<D>,
        kind: &Kind,
        rules: Rules,
        edges: &D::PerAxis<[Edge; 2]>,
        layer: Layer,
        time_step: f64,
    ) -> Result<Self, FieldError> {
        gpu.require_limits(&required_limits::<D>(map.size(), kind))?;
        let size = sizes(map);
        let count = size.iter().product::<u32>();
        let mut bits = 0;
        for axis in 0..D::AXES {
            for (end, edge) in edges[axis].iter().enumerate() {
                match edge {
                    Edge::Wall => {}
                    Edge::Wrap => bits |= 1 << (8 + axis),
                    Edge::Open => bits |= 1 << (2 * axis + end),
                }
            }
        }
        let (remembered, starts) = memory::<D>(size, edges, layer, kind.slots);
        let uniform = Uniform {
            size,
            edges: bits,
            memory: starts,
            depth: layer.depth,
            ..Zeroable::zeroed()
        };
        let uniform = with_rules(uniform, &rules);
        let rows = size[1] * size[2];
        let mut moments = moments_from(&rules.changes, 0, 1, time_step);
        moments.resize(MOMENTS as usize * rules.changes.len().max(1), [0.0; 4]);
        let buffers = Buffers {
            uniform: uniform_buffer(gpu, "lattice", bytemuck::bytes_of(&uniform)),
            waves: gpu.storage_buffer("waves", count * kind.parts),
            cells: filled(gpu, "cells", bytemuck::cast_slice(map.cells())),
            marks: gpu.storage_buffer("marks", count),
            memory: gpu.storage_buffer("memory", remembered.max(1)),
            layers: filled(gpu, "layers", bytemuck::cast_slice(&rules.layers)),
            materials: filled(gpu, "materials", bytemuck::cast_slice(&rules.materials)),
            poles: gpu.storage_buffer("poles", (count * kind.poles).max(1)),
            rows: gpu.storage_buffer("rows", rows * 4),
            total: gpu.storage_buffer("total", 4),
            counted: gpu.storage_buffer("counted", 4),
            moments: uniform_buffer(gpu, "moments", bytemuck::cast_slice(&moments)),
            // Shaders for matter only read it.
            clock: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("clock"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            ears: gpu.storage_buffer("ears", 1),
            heard: gpu.storage_buffer("heard", 1),
            flows: gpu.storage_buffer("flows", 1),
            forces: gpu.storage_buffer("forces", 4),
            average: gpu.storage_buffer("average", 1),
            tones: gpu.storage_buffer("tones", 1),
            poke: uniform_buffer(gpu, "poke", bytemuck::bytes_of(&Poke::zeroed())),
        };
        let names = format!(
            "const AXES: u32 = {}u;\nconst REACH: u32 = {}u;\n{}",
            D::AXES,
            rules.weights.reach(),
            kind.names
        );
        let base = [&names, include_str!("shaders/lattice.wgsl")].concat();
        let survey = [&base, include_str!("shaders/survey.wgsl")].concat();
        let shared = [&base, include_str!("shaders/slopes.wgsl"), kind.shader].concat();
        let source = [&shared[..], &kind.steps].concat();
        let poke = [&base, include_str!("shaders/poke.wgsl")].concat();
        let all = [size[0].div_ceil(64), size[1], size[2]];
        let stage = |source: &str, entry, bindings: &[u32], groups| {
            Stage::new(gpu, source, entry, &buffers.pick(bindings), groups)
        };
        let halves = [0, 1].map(|half: usize| {
            let steps = kind.halves[half].iter();
            steps
                .map(|(entry, bindings)| stage(&source, entry, bindings, all))
                .collect()
        });
        let add_up = |(measure, bindings): &Step, total: &wgpu::Buffer| {
            let source = [&source[..], measure, include_str!("shaders/totals.wgsl")].concat();
            let bindings = [bindings, &[8][..]].concat();
            let rows = [rows.div_ceil(64), 1, 1];
            let each = buffers.pick(&[0, 8]);
            [
                stage(&source, "add_rows", &bindings, rows),
                Stage::new(
                    gpu,
                    &source,
                    "add_all",
                    &[&each[..], &[(9, total)]].concat(),
                    [1; 3],
                ),
            ]
        };
        let totals = add_up(&kind.measures[0], &buffers.total);
        let counts = kind
            .measures
            .get(1)
            .map(|measure| add_up(measure, &buffers.counted));
        let sources = include_str!("shaders/sources.wgsl").to_owned();
        Ok(Self {
            survey: [
                stage(&survey, "touch", &[0, 1, 2, 3], all),
                stage(&survey, "look", &[0, 3], all),
            ],
            halves,
            totals,
            counts,
            changes: rules.changes,
            poke: Stage::new(
                gpu,
                &poke,
                "poke",
                &[&buffers.pick(&[0, 1, 2])[..], &[(3, &buffers.poke)]].concat(),
                all,
            ),
            sources: Sources {
                signals: vec![],
                beats: gpu.storage_buffer("beats", 1),
                stages: [None, None],
            },
            listen: Stage::new(
                gpu,
                &[&sources, "const STAGE: u32 = 0u;"].concat(),
                "listen",
                &[
                    (1, &buffers.waves),
                    (14, &buffers.clock),
                    (15, &buffers.ears),
                    (16, &buffers.heard),
                ],
                [1; 3],
            ),
            gauges: None,
            blend: None,
            tune: None,
            weigh: None,
            shaders: Shaders {
                sources,
                gauge: [&shared, include_str!("shaders/gauge.wgsl")].concat(),
                shared,
            },
            size,
            parts: kind.parts,
            uniform,
            news: News {
                // The marks have to be made before the first step.
                cells: Some(map.cells().to_vec()),
                ..News::default()
            },
            time_step,
            steps: 0,
            buffers,
        })
    }

    /// How many cells there are.
    fn count(&self) -> u32 {
        self.size.iter().product()
    }

    /// Where the values of a part start.
    pub(crate) fn first(&self, part: u32) -> u32 {
        part * self.count()
    }

    pub(crate) fn time(&self) -> f64 {
        self.steps as f64 * self.time_step
    }

    pub(crate) fn steps(&self) -> u64 {
        self.steps
    }

    pub(crate) fn waves(&self) -> &wgpu::Buffer {
        &self.buffers.waves
    }

    /// Other materials in the cells, from the next step on.
    pub(crate) fn set_cells(&mut self, cells: &[u32]) -> Result<(), FieldError> {
        if cells.len() != self.count() as usize {
            return Err(FieldError::OtherSize);
        }
        self.news.cells = Some(cells.to_vec());
        Ok(())
    }

    /// Other settings from the next step on, for waves that take as many values for a slope.
    pub(crate) fn set_rules(&mut self, rules: Rules) {
        self.news.rules = Some(rules);
    }

    /// Add `strength` in the middle of a round patch, and less towards its rim, to one part.
    /// Lengths are in cells.
    pub(crate) fn poke(&mut self, part: u32, at: [f32; 3], radius: f32, strength: f32) {
        self.news.pokes.push(Poke {
            at,
            radius,
            first: self.first(part),
            strength,
            _pad: [0; 2],
        });
    }

    /// Replace what makes waves. The first list adds to the grid before the second half of a
    /// step, and the other one after it.
    pub(crate) fn set_sources(
        &mut self,
        gpu: &GpuContext,
        signals: Vec<Signal>,
        emitters: [Vec<Emitter>; 2],
    ) {
        let raw: Vec<[u32; 3]> = signals.iter().map(raw_signal).collect();
        let raw = filled(gpu, "signals", bytemuck::cast_slice(&raw));
        let beats = gpu.storage_buffer("beats", BEATS * 2 * 2 * signals.len().max(1) as u32);
        let mut number = 0;
        let stages = emitters.map(|mut emitters| {
            number += 1;
            if emitters.is_empty() || signals.is_empty() {
                return None;
            }
            // Those that add to the same value have to do so together.
            emitters.sort_by_key(|emitter| emitter.index);
            let mut spots: Vec<[u32; 3]> = vec![];
            for (i, emitter) in emitters.iter().enumerate() {
                let end = i as u32 + 1;
                match spots.last_mut() {
                    Some(spot) if spot[0] == emitter.index => spot[2] = end,
                    _ => spots.push([emitter.index, i as u32, end]),
                }
            }
            let raw_emitters: Vec<[u32; 3]> = emitters
                .iter()
                .map(|e| [e.weight.to_bits(), e.delay.to_bits(), e.signal])
                .collect();
            Some(Stage::new(
                gpu,
                &format!(
                    "{}const STAGE: u32 = {}u;",
                    self.shaders.sources,
                    number - 1
                ),
                "emit",
                &[
                    (1, &self.buffers.waves),
                    (10, &filled(gpu, "spots", bytemuck::cast_slice(&spots))),
                    (
                        11,
                        &filled(gpu, "emitters", bytemuck::cast_slice(&raw_emitters)),
                    ),
                    (12, &raw),
                    (13, &beats),
                    (14, &self.buffers.clock),
                ],
                [(spots.len() as u32).div_ceil(64), 1, 1],
            ))
        });
        self.sources = Sources {
            signals,
            beats,
            stages,
        };
    }

    /// Write down some values after every step, and keep the last `samples` of each.
    pub(crate) fn set_ears(&mut self, gpu: &GpuContext, ears: &[u32], samples: u32) {
        self.buffers.ears = filled(gpu, "ears", bytemuck::cast_slice(ears));
        let many = ears.len().max(1) as u32;
        self.buffers.heard = gpu.storage_buffer("heard", many * samples.max(1));
        let Buffers {
            waves,
            clock,
            ears,
            heard,
            ..
        } = &self.buffers;
        self.listen
            .rebind(gpu, &[(1, waves), (14, clock), (15, ears), (16, heard)]);
    }

    pub(crate) fn heard(&self) -> &wgpu::Buffer {
        &self.buffers.heard
    }

    /// Write down what goes through some gates in every step, and keep the last `samples`.
    pub(crate) fn set_meters(&mut self, gpu: &GpuContext, meters: &[Meter], samples: u32) {
        self.gauges = None;
        let many = meters.len() as u32;
        self.buffers.flows = gpu.storage_buffer("flows", many.max(1) * samples.max(1));
        if meters.is_empty() {
            return;
        }
        let raw = filled(gpu, "meters", bytemuck::cast_slice(meters));
        self.gauges = Some([0, 1].map(|half| {
            Stage::new(
                gpu,
                &format!("{}const HALF: u32 = {half}u;", self.shaders.gauge),
                "gauge",
                &[
                    (0, &self.buffers.uniform),
                    (1, &self.buffers.waves),
                    (14, &self.buffers.clock),
                    (17, &raw),
                    (18, &self.buffers.flows),
                ],
                [many, 1, 1],
            )
        }));
    }

    pub(crate) fn flows(&self) -> &wgpu::Buffer {
        &self.buffers.flows
    }

    /// Write down the forces on some boxes after every step, and keep the last `samples`.
    pub(crate) fn set_cages(&mut self, gpu: &GpuContext, cages: &[RawCage], samples: u32) {
        self.weigh = None;
        let many = cages.len() as u32;
        self.buffers.forces = gpu.storage_buffer("forces", 4 * many.max(1) * samples.max(1));
        if cages.is_empty() {
            return;
        }
        let raw = filled(gpu, "cages", bytemuck::cast_slice(cages));
        self.weigh = Some(Stage::new(
            gpu,
            &[&self.shaders.shared, include_str!("shaders/force.wgsl")].concat(),
            "weigh",
            &[
                (0, &self.buffers.uniform),
                (1, &self.buffers.waves),
                (14, &self.buffers.clock),
                (22, &raw),
                (23, &self.buffers.forces),
            ],
            [many, 1, 1],
        ));
    }

    pub(crate) fn forces(&self) -> &wgpu::Buffer {
        &self.buffers.forces
    }

    /// Keep the mean of the square of the waves over this many steps, from now on.
    pub(crate) fn set_average(&mut self, gpu: &GpuContext, steps: Option<f32>) {
        self.blend = None;
        let Some(steps) = steps else {
            self.buffers.average = gpu.storage_buffer("average", 1);
            return;
        };
        self.buffers.average = gpu.storage_buffer("average", self.count());
        // The clock in the shader has as many bits.
        let start = self.steps as u32;
        let span = filled(gpu, "span", bytemuck::cast_slice(&[start, steps.to_bits()]));
        self.blend = Some(Stage::new(
            gpu,
            &format!("{}const HALF: u32 = 1u;", self.shaders.gauge),
            "blend",
            &[
                (0, &self.buffers.uniform),
                (1, &self.buffers.waves),
                (14, &self.buffers.clock),
                (19, &self.buffers.average),
                (20, &span),
            ],
            [self.size[0].div_ceil(64), self.size[1], self.size[2]],
        ));
    }

    pub(crate) fn average(&self) -> &wgpu::Buffer {
        &self.buffers.average
    }

    /// Keep how strong some tones are in the first `parts` of the electric field, over this many
    /// steps from now on. `turns` are the turns of each in a step.
    pub(crate) fn set_tones(
        &mut self,
        gpu: &GpuContext,
        turns: &[f64],
        parts: u32,
        steps: f32,
    ) -> Result<(), FieldError> {
        self.tune = None;
        let values = 2 * u64::from(self.count()) * u64::from(parts) * turns.len() as u64;
        if values == 0 {
            self.buffers.tones = gpu.storage_buffer("tones", 1);
            return Ok(());
        }
        let base = wgpu::Limits::default();
        gpu.require_limits(&wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(4 * values),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(4 * values),
            ..base
        })?;
        self.buffers.tones = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tones"),
            size: 4 * values,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut raw = vec![self.steps as u32, steps.to_bits()];
        // Casts of floats stop at the ends of the range, and 2^32 parts are a whole turn.
        raw.extend(turns.iter().map(|turns| {
            let part = turns - turns.floor();
            (part * 4_294_967_296.0).round() as u32
        }));
        let raw = filled(gpu, "tones", bytemuck::cast_slice(&raw));
        self.tune = Some(Stage::new(
            gpu,
            &[&self.shaders.shared, include_str!("shaders/tones.wgsl")].concat(),
            "tune_in",
            &[
                (0, &self.buffers.uniform),
                (1, &self.buffers.waves),
                (14, &self.buffers.clock),
                (19, &self.buffers.tones),
                (20, &raw),
            ],
            [self.size[0].div_ceil(64), self.size[1], self.size[2]],
        ));
        Ok(())
    }

    pub(crate) fn tones(&self) -> &wgpu::Buffer {
        &self.buffers.tones
    }

    /// Record what changed, and `steps` steps.
    pub(crate) fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) {
        let news = std::mem::take(&mut self.news);
        if let Some(rules) = &news.rules {
            self.uniform = with_rules(self.uniform, rules);
            gpu.record_write(encoder, &self.buffers.uniform, &[self.uniform]);
            gpu.record_write(encoder, &self.buffers.layers, &rules.layers);
            gpu.record_write(encoder, &self.buffers.materials, &rules.materials);
            self.changes.clone_from(&rules.changes);
            // For what is measured before the next step.
            self.encode_moments(gpu, encoder, 0);
        }
        if let Some(cells) = &news.cells {
            gpu.record_write(encoder, &self.buffers.cells, cells);
        }
        if news.cells.is_some() || news.rules.is_some() {
            let mut pass = compute_pass(encoder, "survey");
            self.survey.iter().for_each(|stage| stage.encode(&mut pass));
        }
        for poke in news.pokes {
            gpu.record_write(encoder, &self.buffers.poke, &[poke]);
            self.poke.encode(&mut compute_pass(encoder, "poke"));
        }
        let mut left = steps;
        while left > 0 {
            let some = left.min(BEATS);
            left -= some;
            let mut beats: Vec<[f32; 2]> = vec![];
            for step in 0..some {
                for half in [0.0, 0.5] {
                    let steps = self.steps as f64 + f64::from(step) + half;
                    let time = steps * self.time_step;
                    let signals = self.sources.signals.iter();
                    beats.extend(signals.map(|signal| signal.beat(time).map(|x| x as f32)));
                }
            }
            gpu.record_write(encoder, &self.sources.beats, &beats);
            self.encode_moments(gpu, encoder, some);
            let mut pass = compute_pass(encoder, "waves");
            for _ in 0..some {
                for half in 0..2 {
                    self.halves[half]
                        .iter()
                        .for_each(|stage| stage.encode(&mut pass));
                    if let Some(source) = &self.sources.stages[half] {
                        source.encode(&mut pass);
                    }
                    if let Some(gauges) = &self.gauges {
                        gauges[half].encode(&mut pass);
                    }
                }
                if let Some(weigh) = &self.weigh {
                    weigh.encode(&mut pass);
                }
                self.listen.encode(&mut pass);
                for stage in [&self.blend, &self.tune].into_iter().flatten() {
                    stage.encode(&mut pass);
                }
            }
            drop(pass);
            self.steps += u64::from(some);
        }
    }

    /// Record starting the short clock again, and what materials follow in the next `steps`.
    fn encode_moments(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        encoder.clear_buffer(&self.buffers.clock, 0, Some(4));
        if !self.changes.is_empty() {
            let moments = moments_from(&self.changes, self.steps, steps + 1, self.time_step);
            gpu.record_write(encoder, &self.buffers.moments, &moments);
        }
    }

    /// Record adding up what the grid holds, into [`Lattice::total`].
    pub(crate) fn encode_totals(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = compute_pass(encoder, "totals");
        self.totals.iter().for_each(|stage| stage.encode(&mut pass));
    }

    pub(crate) fn total(&self) -> &wgpu::Buffer {
        &self.buffers.total
    }

    /// Record counting what else there is, into [`Lattice::counted`].
    pub(crate) fn encode_counts(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(counts) = &self.counts {
            let mut pass = compute_pass(encoder, "counts");
            counts.iter().for_each(|stage| stage.encode(&mut pass));
        }
    }

    pub(crate) fn counted(&self) -> &wgpu::Buffer {
        &self.buffers.counted
    }

    /// Count, and wait for the result.
    pub(crate) fn read_counts(&self, gpu: &GpuContext) -> Result<[f32; 4], FieldError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode_counts(&mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let counted: Vec<f32> = read_buffer(gpu, self.counted(), 4)?;
        Ok(std::array::from_fn(|i| counted[i]))
    }

    pub(crate) fn poles(&self) -> &wgpu::Buffer {
        &self.buffers.poles
    }

    /// Record replacing what matter remembers, from the values with the number `first` on.
    pub(crate) fn encode_poles(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        first: u32,
        values: &[f32],
    ) {
        let staging = filled(gpu, "new poles", bytemuck::cast_slice(values));
        let start = u64::from(self.first(first)) * 4;
        let size = values.len() as u64 * 4;
        encoder.copy_buffer_to_buffer(&staging, 0, &self.buffers.poles, start, size);
    }

    /// Add up, and wait for the result.
    pub(crate) fn read_totals(&self, gpu: &GpuContext) -> Result<[f32; 4], FieldError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode_totals(&mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let total: Vec<f32> = read_buffer(gpu, self.total(), 4)?;
        Ok(std::array::from_fn(|i| total[i]))
    }

    /// Record replacing all values, part after part.
    pub(crate) fn encode_values(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        values: &[f32],
    ) -> Result<(), FieldError> {
        if values.len() != (self.count() * self.parts) as usize {
            return Err(FieldError::OtherSize);
        }
        gpu.record_write(encoder, &self.buffers.waves, values);
        Ok(())
    }
}

fn with_rules(uniform: Uniform, rules: &Rules) -> Uniform {
    let values = rules.weights.values();
    Uniform {
        weights: std::array::from_fn(|i| values.get(i).copied().unwrap_or(0.0) as f32),
        below: rules.sides[0],
        above: rules.sides[1],
        solid: rules.solid,
        ..uniform
    }
}

/// `moments` in `rich.wgsl`: for each of these steps and each signal, its turns and the time since it
/// began, before the step and after it.
fn moments_from(signals: &[Signal], first: u64, steps: u32, time_step: f64) -> Vec<[f32; 4]> {
    let beat = |signal: &Signal, step: u64| signal.beat(step as f64 * time_step).map(|x| x as f32);
    (first..first + u64::from(steps))
        .flat_map(|step| {
            signals.iter().map(move |signal| {
                let [turns, since] = beat(signal, step);
                let [next, later] = beat(signal, step + 1);
                [turns, since, next, later]
            })
        })
        .collect()
}

/// `Signal` in `sources.wgsl`.
fn raw_signal(signal: &Signal) -> [u32; 3] {
    use crate::Envelope::{Burst, Steady};
    let (width, burst) = match signal.envelope {
        Steady { rise } => (rise, 0),
        Burst { length, .. } => (length, 1),
    };
    [
        signal.frequency.to_bits(),
        width.max(1e-12).to_bits(),
        burst,
    ]
}
