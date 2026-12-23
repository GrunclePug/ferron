//! What all particle simulations share: the particles themselves, and the order of a step.

use std::fmt::Debug;

use ferron_core::{Dim, Rng};
use ferron_gpu::{GpuContext, RANDOM, prelude};
use ferron_grid::{Grid, GridError, GridSettings};
use thiserror::Error;
use wgpu::util::DeviceExt as _;

/// Most species that a [`Start`] can have. The rules may allow fewer.
const MAX_LABEL: u32 = 256;

/// What particles do to each other: [`ParticleLife`](crate::ParticleLife),
/// [`Flock`](crate::Flock), [`Vicsek`](crate::Vicsek) or [`Lenia`](crate::Lenia). There can't be
/// others outside this crate.
pub trait Rules: Clone + Debug + PartialEq + Sealed {
    /// Whether the particles move on a plane or in space.
    type Dim: Dim;

    /// The box and the distance over which particles notice each other.
    fn grid(&self) -> &GridSettings<Self::Dim>;
}

/// How [`Particles`] runs some rules.
pub trait Sealed {
    /// WGSL with the function `interact`, which moves the particles after the grid sorted them.
    /// It comes after `particles.wgsl`.
    const SHADER: &'static str;
    /// Whether the WGSL also has the function `drift`, which moves them before that.
    const DRIFTS: bool;
    /// Whether `interact` looks at the velocities.
    const FEELS_SPEED: bool;
    /// Whether the uniform depends on the step.
    const NOISY: bool;

    /// Whether the rules make sense for particles whose highest species is `highest`.
    fn check(&self, highest: u32) -> Result<(), ParticleError>;

    /// The uniform at binding 1, for step number `step`.
    fn uniform(&self, step: u32) -> Vec<u8>;
}

/// Particles to start with. All three have the same length.
#[derive(Clone, Debug, PartialEq)]
pub struct Start<D: Dim> {
    /// Where they are.
    pub positions: Vec<D::Vec>,
    /// How fast they move.
    pub velocities: Vec<D::Vec>,
    /// What they are, counted from 0.
    pub species: Vec<u32>,
}

impl<D: Dim> Start<D> {
    /// `count` particles at rest, spread over the box, each of a random one of `species` species.
    ///
    /// # Panics
    ///
    /// If `species` is 0.
    pub fn scattered(grid: &GridSettings<D>, count: u32, species: u32, rng: &mut Rng) -> Self {
        Self {
            positions: (0..count)
                .map(|_| D::vec(|axis| grid.lower[axis] + rng.next_f32() * grid.size[axis]))
                .collect(),
            velocities: (0..count).map(|_| D::vec(|_| 0.0)).collect(),
            species: (0..count).map(|_| rng.below(species)).collect(),
        }
    }

    /// The same particles, each moving in a random direction at `speed`.
    pub fn moving(mut self, speed: f32, rng: &mut Rng) -> Self {
        for velocity in &mut self.velocities {
            // Points spread evenly over a ball have no favourite direction.
            *velocity = loop {
                let point = D::vec(|_| rng.next_f32() * 2.0 - 1.0);
                let squared: f32 = (0..D::AXES).map(|axis| point[axis] * point[axis]).sum();
                if squared > 0.01 && squared < 1.0 {
                    let scale = speed / libm::sqrtf(squared);
                    break D::vec(|axis| point[axis] * scale);
                }
            };
        }
        self
    }
}

/// Why particles can't be simulated.
#[derive(Debug, Error)]
pub enum ParticleError {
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
    /// The lists of positions, velocities and species have different lengths.
    #[error("{positions} positions, {velocities} velocities and {species} species")]
    Lengths {
        /// How many positions there are.
        positions: usize,
        /// How many velocities there are.
        velocities: usize,
        /// How many species there are.
        species: usize,
    },
    /// A particle belongs to a species that the rules don't have.
    #[error("a particle is of species {found}, but there are only {species}")]
    Species {
        /// The highest species of a particle, counted from 0.
        found: u32,
        /// How many species there can be.
        species: u32,
    },
    /// The box, the radius, the number of particles or the device doesn't work.
    #[error(transparent)]
    Grid(#[from] GridError),
}

/// An error that names the setting unless `ok`.
pub(crate) fn check(
    name: &'static str,
    value: f32,
    ok: bool,
    range: &'static str,
) -> Result<(), ParticleError> {
    if ok {
        Ok(())
    } else {
        Err(ParticleError::Setting { name, value, range })
    }
}

/// An error that names the setting unless it is a finite number above 0.
pub(crate) fn check_positive(name: &'static str, value: f32) -> Result<(), ParticleError> {
    check(
        name,
        value,
        value.is_finite() && value > 0.0,
        "a number above 0",
    )
}

/// An error that names the setting unless it is a finite number, and not below 0.
pub(crate) fn check_not_negative(name: &'static str, value: f32) -> Result<(), ParticleError> {
    check(
        name,
        value,
        value.is_finite() && value >= 0.0,
        "a number, and not below 0",
    )
}

/// The limits a device needs for `count` particles, whatever the rules.
pub fn required_limits<D: Dim>(count: u32) -> wgpu::Limits {
    let base = ferron_grid::required_limits::<D>(count);
    let near = u64::from(count) * 16;
    wgpu::Limits {
        max_buffer_size: base.max_buffer_size.max(near),
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(near),
        max_storage_buffers_per_shader_stage: base.max_storage_buffers_per_shader_stage.max(6),
        ..base
    }
}

/// Particles in a box on the GPU that follow some [`Rules`].
pub struct Particles<R: Rules> {
    rules: R,
    count: u32,
    /// The highest species of a particle.
    highest: u32,
    /// Steps recorded so far.
    step: u32,
    grid: Grid<R::Dim>,
    buffers: Buffers,
    /// `gather`, `interact`, and `drift` if the rules have it.
    pipelines: Vec<wgpu::ComputePipeline>,
    /// For the pipelines, in the same order.
    groups: Vec<wgpu::BindGroup>,
}

impl<R: Rules> Particles<R> {
    /// Set up the particles in `start`.
    ///
    /// Fails if the rules or the particles make no sense, or the device doesn't meet
    /// [`required_limits`].
    pub fn new(gpu: &GpuContext, rules: R, start: &Start<R::Dim>) -> Result<Self, ParticleError> {
        let len = start.positions.len();
        if start.velocities.len() != len || start.species.len() != len {
            return Err(ParticleError::Lengths {
                positions: len,
                velocities: start.velocities.len(),
                species: start.species.len(),
            });
        }
        let highest = start.species.iter().copied().max().unwrap_or(0);
        if highest >= MAX_LABEL {
            return Err(ParticleError::Species {
                found: highest,
                species: MAX_LABEL,
            });
        }
        rules.check(highest)?;
        let count = u32::try_from(len).unwrap_or(u32::MAX);
        let grid = Grid::new(gpu, rules.grid(), count)?;
        gpu.require_limits(&required_limits::<R::Dim>(count))
            .map_err(GridError::from)?;

        // A grid holds fewer than 2^24 particles, so their numbers fit above the species.
        let labels: Vec<u32> = (0..count)
            .zip(&start.species)
            .map(|(number, species)| number << 8 | species)
            .collect();
        let filled = |label, contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                })
        };
        let axes = R::Dim::AXES as u32;
        let buffers = Buffers {
            uniform: gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("particle-rules"),
                    contents: &rules.uniform(0),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
            positions: filled("positions", bytemuck::cast_slice(&start.positions)),
            velocities: filled("velocities", bytemuck::cast_slice(&start.velocities)),
            labels: filled("labels", bytemuck::cast_slice(&labels)),
            near: gpu.storage_buffer("near", count * 4),
            speeds: gpu.storage_buffer("speeds", count * axes),
        };
        let source = [
            &prelude::<R::Dim>(),
            RANDOM,
            ferron_grid::WGSL,
            include_str!("shaders/particles.wgsl"),
            R::SHADER,
        ]
        .concat();
        let entries: &[&str] = if R::DRIFTS {
            &["gather", "interact", "drift"]
        } else {
            &["gather", "interact"]
        };
        let pipelines: Vec<_> = entries
            .iter()
            .map(|entry| gpu.compute_pipeline(&source, entry))
            .collect();
        Ok(Self {
            groups: buffers.bind::<R>(gpu, &pipelines, &grid),
            rules,
            highest,
            count,
            step: 0,
            grid,
            buffers,
            pipelines,
        })
    }

    /// The rules in use.
    pub fn rules(&self) -> &R {
        &self.rules
    }

    /// Change the rules from the next step on. The particles stay where they are.
    ///
    /// Fails if the rules make no sense or lack a species that some particle has, and changes
    /// nothing then.
    pub fn set_rules(&mut self, gpu: &GpuContext, rules: R) -> Result<(), ParticleError> {
        rules.check(self.highest)?;
        if rules.grid() != self.rules.grid() {
            self.grid.resize(gpu, rules.grid(), self.count)?;
            self.groups = self.buffers.bind::<R>(gpu, &self.pipelines, &self.grid);
        }
        self.rules = rules;
        Ok(())
    }

    /// Record `steps` steps.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        for step in 0..steps {
            if step == 0 || R::NOISY {
                gpu.record_write(
                    encoder,
                    &self.buffers.uniform,
                    &self.rules.uniform(self.step),
                );
            }
            self.pass(encoder, 2..self.pipelines.len());
            self.grid.encode(gpu, encoder, &self.buffers.positions);
            self.pass(encoder, 0..2);
            // Random numbers repeat after four billion steps.
            self.step = self.step.wrapping_add(1);
        }
    }

    fn pass(&self, encoder: &mut wgpu::CommandEncoder, stages: std::ops::Range<usize>) {
        if stages.is_empty() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("particles"),
            timestamp_writes: None,
        });
        for stage in stages {
            pass.set_pipeline(&self.pipelines[stage]);
            pass.set_bind_group(0, &self.groups[stage], &[]);
            pass.dispatch_workgroups(self.count.div_ceil(256), 1, 1);
        }
    }

    /// How many particles there are.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Where the particles are: `AXES` packed `f32` for each. Their order changes with every
    /// step, and is the same in all three buffers.
    pub fn positions(&self) -> &wgpu::Buffer {
        &self.buffers.positions
    }

    /// How fast the particles move, laid out like [`Particles::positions`].
    pub fn velocities(&self) -> &wgpu::Buffer {
        &self.buffers.velocities
    }

    /// One `u32` for each particle: its species in the lowest 8 bits, and above that its number
    /// in the [`Start`] it came from.
    pub fn labels(&self) -> &wgpu::Buffer {
        &self.buffers.labels
    }
}

struct Buffers {
    uniform: wgpu::Buffer,
    positions: wgpu::Buffer,
    velocities: wgpu::Buffer,
    labels: wgpu::Buffer,
    /// Positions and labels in the order of the grid.
    near: wgpu::Buffer,
    /// Velocities in the order of the grid.
    speeds: wgpu::Buffer,
}

impl Buffers {
    /// Bind groups for `gather`, `interact` and `drift`.
    fn bind<R: Rules>(
        &self,
        gpu: &GpuContext,
        pipelines: &[wgpu::ComputePipeline],
        grid: &Grid<R::Dim>,
    ) -> Vec<wgpu::BindGroup> {
        let (space, starts, order) = ((0, grid.params()), (6, grid.starts()), (5, grid.order()));
        let rules = (1, &self.uniform);
        let state = [(2, &self.positions), (3, &self.velocities)];
        let copies = [(4, &self.labels), (7, &self.near)];
        let speeds = (8, &self.speeds);
        let mut entries = [
            [&state[..], &copies, &[order, speeds]].concat(),
            [&state[..], &copies, &[space, rules, starts]].concat(),
            [&state[..], &[space, rules]].concat(),
        ];
        if R::FEELS_SPEED {
            entries[1].push(speeds);
        }
        pipelines
            .iter()
            .zip(entries)
            .map(|(pipeline, entries)| gpu.bind_group(pipeline, &entries))
            .collect()
    }
}
