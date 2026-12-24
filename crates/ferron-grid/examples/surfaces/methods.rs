//! The ways to find a surface that are compared.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec3;
use ferron_gpu::{GpuContext, prelude};
use ferron_grid::surface::{Particles, Room, Surface, SurfaceSettings};
use ferron_grid::{D3, Grid, GridSettings, WGSL};
use wgpu::util::DeviceExt as _;

/// One way to find a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// How full each node is, cut at a level.
    Plain,
    /// The distance to the mean place of the particles around (Zhu and Bridson 2005).
    Mean,
    /// The same with a fix for hollows (Solenthaler et al. 2007).
    Fixed,
    /// The same, followed by this many rounds of smoothing on the grid.
    Rounds(u32),
    /// [`Method::Plain`], followed by such rounds.
    PlainRounds(u32),
    /// Anisotropic kernels (Yu and Turk 2013).
    Stretched,
    /// Counting particles (Quispe and Paiva 2022).
    Counted,
    /// What `ferron_grid::surface` does.
    Chosen,
    /// The same, with colours and velocities.
    Painted,
}

impl Method {
    fn is_ours(self) -> bool {
        matches!(self, Self::Chosen | Self::Painted)
    }
}

impl Method {
    /// How far away a particle counts, in spacings.
    fn reach(self) -> f32 {
        match self {
            // The best of 2, 3 and 4.
            Self::Stretched => 4.0,
            _ => 2.0,
        }
    }

    /// The one number of each method that decides how high the surface is: a level, or a distance
    /// in spacings. They are chosen so that a pool and a ball get about the right size.
    fn level(self) -> f32 {
        match self {
            Self::Plain | Self::PlainRounds(_) | Self::Counted => 0.5,
            Self::Chosen | Self::Painted => 0.5,
            Self::Mean | Self::Rounds(_) | Self::Fixed => 0.71,
            Self::Stretched => 0.1,
        }
    }
}

/// `Task` in the shaders.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Task {
    lower: [f32; 4],
    nodes: [u32; 4],
    spacing: f32,
    reach: f32,
    level: f32,
    around: f32,
}

/// The grid that a surface is wanted on.
#[derive(Clone, Copy, Debug)]
pub struct Nodes {
    pub lower: Vec3,
    pub step: f32,
    pub counts: [u32; 3],
}

impl Nodes {
    /// Around `particles`, with `margin` beyond them on each side and `shift` nodes further.
    pub fn around(particles: &[Vec3], step: f32, margin: f32, shift: Vec3) -> Self {
        let low = particles.iter().copied().fold(Vec3::MAX, Vec3::min);
        let high = particles.iter().copied().fold(Vec3::MIN, Vec3::max);
        let lower = low - margin - shift * step;
        let counts = ((high + margin - lower) / step).ceil() + 2.0;
        Self {
            lower,
            step,
            counts: counts.to_array().map(|n| n as u32),
        }
    }

    pub fn len(&self) -> u32 {
        self.counts.iter().product()
    }
}

/// Every pipeline that is needed.
pub struct Methods {
    rearrange: wgpu::ComputePipeline,
    stretch: wgpu::ComputePipeline,
    /// One for each number in the shader.
    gather: Vec<wgpu::ComputePipeline>,
    inwards: wgpu::ComputePipeline,
    outwards: wgpu::ComputePipeline,
    tally: wgpu::ComputePipeline,
    spread: wgpu::ComputePipeline,
    soften: wgpu::ComputePipeline,
}

/// A method that is ready for some particles.
pub struct Ready<'a> {
    methods: &'a Methods,
    method: Method,
    nodes: Nodes,
    count: u32,
    positions: &'a wgpu::Buffer,
    task: wgpu::Buffer,
    grids: Vec<Grid<D3>>,
    sorted: wgpu::Buffer,
    kernels: wgpu::Buffer,
    values: wgpu::Buffer,
    others: wgpu::Buffer,
    counts: wgpu::Buffer,
    chosen: Option<(Surface<D3>, SurfaceSettings<D3>, [wgpu::Buffer; 2])>,
}

impl Methods {
    pub fn new(gpu: &GpuContext) -> Self {
        let gather = |method: u32| {
            [
                &prelude::<D3>(),
                WGSL,
                &format!("const METHOD: u32 = {method}u;\n"),
                include_str!("gather.wgsl"),
            ]
            .concat()
        };
        let nodes = |factor: f32| {
            let shader = include_str!("grid_only.wgsl");
            format!("const FACTOR: f32 = {factor:?};\n{shader}")
        };
        let mut made = gpu
            .compute_pipelines(&[
                (gather(0), "rearrange"),
                (gather(0), "stretch"),
                (nodes(0.5), "even_out"),
                (nodes(-0.53), "even_out"),
                (nodes(0.0), "tally"),
                (nodes(0.0), "spread"),
                (nodes(0.0), "soften"),
                (gather(0), "gather"),
                (gather(1), "gather"),
                (gather(2), "gather"),
                (gather(3), "gather"),
            ])
            .into_iter();
        let mut next = || made.next().expect("one pipeline for each shader");
        Self {
            rearrange: next(),
            stretch: next(),
            inwards: next(),
            outwards: next(),
            tally: next(),
            spread: next(),
            soften: next(),
            gather: made.collect(),
        }
    }

    /// Get everything that `method` needs. Only ours uses `walls`.
    pub fn ready<'a>(
        &'a self,
        gpu: &GpuContext,
        method: Method,
        nodes: Nodes,
        (positions, count): (&'a wgpu::Buffer, u32),
        spacing: f32,
        walls: [[Option<f32>; 2]; 3],
    ) -> Ready<'a> {
        let around = 4.0 * spacing;
        let reach = method.reach() * spacing;
        let task = Task {
            lower: nodes.lower.extend(nodes.step).to_array(),
            nodes: [nodes.counts[0], nodes.counts[1], nodes.counts[2], count],
            spacing,
            reach,
            level: method.level(),
            around,
        };
        let grid = |radius: f32| {
            let settings = GridSettings::<D3> {
                lower: nodes.lower,
                size: Vec3::from_array(nodes.counts.map(|n| n as f32)) * nodes.step,
                wrap: [false; 3],
                radius,
            };
            Grid::new(gpu, &settings, count).expect("the device can hold the grid")
        };
        let grids = match method {
            Method::Chosen | Method::Painted | Method::Counted => vec![],
            // Kernels can get longer than those of particles deep inside.
            Method::Stretched => vec![grid(1.5 * reach), grid(around)],
            _ => vec![grid(reach)],
        };
        let chosen = method.is_ours().then(|| {
            let painted = method == Method::Painted;
            let settings = SurfaceSettings::<D3> {
                walls,
                colours: painted.then(|| vec![[0.2, 0.4, 0.8]]),
                velocities: painted,
                ..SurfaceSettings::new(nodes.lower, nodes.step, nodes.counts, spacing)
            };
            let room = Room {
                colours: painted,
                velocities: painted,
                ..Room::new(nodes.counts, count)
            };
            let surface = Surface::new(gpu, room).expect("the device can hold the surface");
            let others = [3, 1].map(|n| gpu.storage_buffer("nothing", n * count));
            (surface, settings, others)
        });
        let len = |wanted: bool, len: u32| if wanted { len } else { 4 };
        let others = matches!(
            method,
            Method::Rounds(_) | Method::PlainRounds(_) | Method::Counted
        );
        Ready {
            methods: self,
            method,
            nodes,
            count,
            positions,
            task: gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("task"),
                    contents: bytemuck::bytes_of(&task),
                    usage: wgpu::BufferUsages::UNIFORM,
                }),
            grids,
            sorted: gpu.storage_buffer("sorted", 4 * count),
            kernels: gpu.storage_buffer("kernels", len(method == Method::Stretched, 12 * count)),
            values: gpu.storage_buffer("values", len(chosen.is_none(), nodes.len())),
            others: gpu.storage_buffer("others", len(others, nodes.len())),
            counts: gpu.storage_buffer("counts", len(method == Method::Counted, nodes.len())),
            chosen,
        }
    }
}

impl Ready<'_> {
    /// One number for each node, below 0 inside.
    pub fn values(&self) -> &wgpu::Buffer {
        match &self.chosen {
            Some((surface, ..)) => surface.distances(),
            None => &self.values,
        }
    }

    pub fn encode(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let make = self.methods;
        if let Some((surface, settings, [velocities, labels])) = &self.chosen {
            let particles = Particles {
                positions: self.positions,
                velocities,
                labels,
                colours: None,
                count: self.count,
            };
            surface
                .encode(gpu, encoder, settings, &particles)
                .expect("the settings are right");
            return;
        }
        let run = |encoder: &mut wgpu::CommandEncoder,
                   pipeline: &wgpu::ComputePipeline,
                   buffers: &[(u32, &wgpu::Buffer)],
                   groups: [u32; 3]| {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &gpu.bind_group(pipeline, buffers), &[]);
            pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        };
        let each_particle = [self.count.div_ceil(256), 1, 1];
        // Workgroups are rows of 64 nodes.
        let [x, y, z] = self.nodes.counts;
        let each_node = [x.div_ceil(64), y, z];
        let task = (1, &self.task);
        if self.method == Method::Counted {
            encoder.clear_buffer(&self.counts, 0, None);
            let (positions, counts) = ((4, self.positions), (9, &self.counts));
            let (values, others) = ((7, &self.values), (8, &self.others));
            run(
                encoder,
                &make.tally,
                &[task, positions, counts],
                each_particle,
            );
            run(encoder, &make.spread, &[task, others, counts], each_node);
            run(encoder, &make.soften, &[task, values, others], each_node);
            return;
        }

        let sort = |encoder: &mut wgpu::CommandEncoder, grid: &Grid<D3>| {
            grid.encode(gpu, encoder, self.positions);
            let buffers = [
                task,
                (3, grid.order()),
                (4, self.positions),
                (5, &self.sorted),
            ];
            run(encoder, &make.rearrange, &buffers, each_particle);
        };
        let number = match self.method {
            Method::Plain | Method::PlainRounds(_) => 0,
            Method::Mean | Method::Rounds(_) => 1,
            Method::Fixed => 2,
            _ => 3,
        };
        if let [_, grid] = &self.grids[..] {
            sort(encoder, grid);
            let buffers = [
                (0, grid.params()),
                task,
                (2, grid.starts()),
                (3, grid.order()),
                (5, &self.sorted),
                (6, &self.kernels),
            ];
            run(encoder, &make.stretch, &buffers, each_particle);
        }
        let grid = &self.grids[0];
        sort(encoder, grid);
        let buffers = [
            (0, grid.params()),
            task,
            (2, grid.starts()),
            (3, grid.order()),
            (5, &self.sorted),
            (6, &self.kernels),
            (7, &self.values),
        ];
        run(encoder, &make.gather[number], &buffers, each_node);
        if let Method::Rounds(rounds) | Method::PlainRounds(rounds) = self.method {
            for _ in 0..rounds {
                for (pipeline, to, from) in [
                    (&make.inwards, &self.others, &self.values),
                    (&make.outwards, &self.values, &self.others),
                ] {
                    run(encoder, pipeline, &[task, (7, to), (8, from)], each_node);
                }
            }
        }
    }
}
