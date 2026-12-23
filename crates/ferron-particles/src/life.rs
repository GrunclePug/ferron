//! Particle life.

use std::f64::consts::LN_2;

use bytemuck::{Pod, Zeroable};
use ferron_core::{Dim, Rng};
use ferron_gpu::{GpuContext, prelude};
use ferron_grid::{Grid, GridError, GridSettings};
use thiserror::Error;
use wgpu::util::DeviceExt as _;

/// Most species that [`ParticleLife`] can tell apart.
pub const MAX_SPECIES: u32 = 16;

/// How much each species is drawn to each other species: 1 is the strongest attraction, 0 means
/// it doesn't care, and -1 is the strongest repulsion.
#[derive(Clone, Debug, PartialEq)]
pub struct Attraction {
    species: u32,
    values: Vec<f32>,
}

impl Attraction {
    /// No attraction between any of `species` species.
    ///
    /// # Panics
    ///
    /// If `species` is 0 or above [`MAX_SPECIES`].
    pub fn none(species: u32) -> Self {
        assert!(
            (1..=MAX_SPECIES).contains(&species),
            "{species} species, but there can be 1 to {MAX_SPECIES}"
        );
        Self {
            species,
            values: vec![0.0; (species * species) as usize],
        }
    }

    /// Any value from -1 to 1 for each pair, equally likely.
    ///
    /// # Panics
    ///
    /// Like [`Attraction::none`].
    pub fn random(species: u32, rng: &mut Rng) -> Self {
        let mut attraction = Self::none(species);
        for value in &mut attraction.values {
            *value = rng.next_f32() * 2.0 - 1.0;
        }
        attraction
    }

    /// The number of species.
    pub fn species(&self) -> u32 {
        self.species
    }

    /// How much `who` is drawn to `whom`.
    ///
    /// # Panics
    ///
    /// If there is no such species.
    pub fn get(&self, who: u32, whom: u32) -> f32 {
        self.values[self.index(who, whom)]
    }

    /// Change how much `who` is drawn to `whom`. The other way around stays as it is.
    ///
    /// # Panics
    ///
    /// If there is no such species.
    pub fn set(&mut self, who: u32, whom: u32, value: f32) {
        let index = self.index(who, whom);
        self.values[index] = value;
    }

    fn index(&self, who: u32, whom: u32) -> usize {
        assert!(
            who < self.species && whom < self.species,
            "species {who} and {whom} of {}",
            self.species
        );
        (who * self.species + whom) as usize
    }
}

/// The rules of [`ParticleLife`].
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleLifeSettings<D: Dim> {
    /// The box and the distance over which particles notice each other. Walls bounce them back.
    pub grid: GridSettings<D>,
    /// Particles repel each other when they are closer than this fraction of the radius, more so
    /// the closer they get. Above 0 and below 1.
    pub core: f32,
    /// Who is drawn to whom.
    pub attraction: Attraction,
    /// How strong the forces are: the acceleration of a force of 1, in radii per second squared.
    pub strength: f32,
    /// Seconds in which friction halves the speed. [`f32::INFINITY`] for none.
    pub half_life: f32,
    /// Seconds in one step.
    pub time_step: f32,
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
    /// `count` particles at rest, spread over the box, of random species.
    pub fn scattered(settings: &ParticleLifeSettings<D>, count: u32, rng: &mut Rng) -> Self {
        let GridSettings { lower, size, .. } = settings.grid;
        Self {
            positions: (0..count)
                .map(|_| D::vec(|axis| lower[axis] + rng.next_f32() * size[axis]))
                .collect(),
            velocities: (0..count).map(|_| D::vec(|_| 0.0)).collect(),
            species: (0..count)
                .map(|_| rng.below(settings.attraction.species))
                .collect(),
        }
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
    /// A particle belongs to a species that the settings don't have.
    #[error("a particle is of species {found}, but there are only {species}")]
    Species {
        /// The highest species of a particle, counted from 0.
        found: u32,
        /// The number of species in the settings.
        species: u32,
    },
    /// The box, the radius, the number of particles or the device doesn't work.
    #[error(transparent)]
    Grid(#[from] GridError),
}

/// `Life` in `life.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Life {
    radius: f32,
    core: f32,
    kick: f32,
    drift: f32,
    decay: f32,
    count: u32,
    pad: [u32; 2],
    attraction: [[f32; MAX_SPECIES as usize]; MAX_SPECIES as usize],
}

const _: () = assert!(size_of::<Life>() == 32 + 16 * 64);

impl<D: Dim> ParticleLifeSettings<D> {
    /// Check the settings for particles whose highest species is `found`.
    fn check(&self, found: u32) -> Result<(), ParticleError> {
        let species = self.attraction.species;
        if found >= species {
            return Err(ParticleError::Species { found, species });
        }
        let check = |name, value: f32, ok, range| {
            if ok {
                Ok(())
            } else {
                Err(ParticleError::Setting { name, value, range })
            }
        };
        let positive = "a number above 0";
        let (core, strength) = (self.core, self.strength);
        let (half_life, time_step) = (self.half_life, self.time_step);
        check("core", core, core > 0.0 && core < 1.0, "between 0 and 1")?;
        check("strength", strength, strength.is_finite(), "a number")?;
        check("half_life", half_life, half_life > 0.0, positive)?;
        check(
            "time_step",
            time_step,
            time_step.is_finite() && time_step > 0.0,
            positive,
        )?;
        for value in &self.attraction.values {
            check("attraction", *value, value.is_finite(), "a number")?;
        }
        Ok(())
    }

    fn uniform(&self, count: u32) -> Life {
        let half_step = f64::from(self.time_step) / 2.0;
        // Friction slows particles down by dv/dt = -rate * v. Over half a step that leaves
        // exp(-rate * t) of the speed, and moves them (1 - exp(-rate * t)) / rate for each unit
        // of speed.
        let rate = LN_2 / f64::from(self.half_life);
        let lost = -libm::expm1(-rate * half_step);
        let drift = if lost > 0.0 { lost / rate } else { half_step };

        let mut attraction = [[0.0; MAX_SPECIES as usize]; MAX_SPECIES as usize];
        let species = self.attraction.species as usize;
        for (row, values) in attraction
            .iter_mut()
            .zip(self.attraction.values.chunks_exact(species))
        {
            row[..species].copy_from_slice(values);
        }
        Life {
            radius: self.grid.radius,
            core: self.core,
            kick: self.strength * self.grid.radius * self.time_step,
            drift: drift as f32,
            decay: (1.0 - lost) as f32,
            count,
            pad: [0; 2],
            attraction,
        }
    }
}

/// Particles of several species that attract and repel each other.
///
/// Each particle feels all others within the radius. Closer than the core it is pushed away.
/// Further out it is pulled or pushed by the [`Attraction`] between the two species, most of all
/// halfway between the core and the radius.
pub struct ParticleLife<D: Dim> {
    settings: ParticleLifeSettings<D>,
    count: u32,
    /// The highest species of a particle.
    highest: u32,
    grid: Grid<D>,
    buffers: Buffers,
    pipelines: [wgpu::ComputePipeline; 3],
    /// For the pipelines `drift`, `gather` and `interact`.
    groups: [wgpu::BindGroup; 3],
}

impl<D: Dim> ParticleLife<D> {
    /// The limits a device needs for `count` particles.
    pub fn required_limits(count: u32) -> wgpu::Limits {
        let base = ferron_grid::required_limits::<D>(count);
        let near = u64::from(count) * 16;
        wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(near),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(near),
            max_storage_buffers_per_shader_stage: base.max_storage_buffers_per_shader_stage.max(6),
            ..base
        }
    }

    /// Set up the particles in `start`.
    ///
    /// Fails if the settings or the particles make no sense, or the device doesn't meet
    /// [`ParticleLife::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: ParticleLifeSettings<D>,
        start: &Start<D>,
    ) -> Result<Self, ParticleError> {
        let len = start.positions.len();
        if start.velocities.len() != len || start.species.len() != len {
            return Err(ParticleError::Lengths {
                positions: len,
                velocities: start.velocities.len(),
                species: start.species.len(),
            });
        }
        let highest = start.species.iter().copied().max().unwrap_or(0);
        settings.check(highest)?;
        let count = u32::try_from(len).unwrap_or(u32::MAX);
        let grid = Grid::new(gpu, &settings.grid, count)?;
        gpu.require_limits(&Self::required_limits(count))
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
        let axes = D::AXES as u32;
        let buffers = Buffers {
            uniform: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("life-settings"),
                size: size_of::<Life>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            positions: filled("life-positions", bytemuck::cast_slice(&start.positions)),
            velocities: filled("life-velocities", bytemuck::cast_slice(&start.velocities)),
            labels: filled("life-labels", bytemuck::cast_slice(&labels)),
            near: gpu.storage_buffer("life-near", count * 4),
            speeds: gpu.storage_buffer("life-speeds", count * axes),
        };
        let source = [
            &prelude::<D>(),
            ferron_grid::WGSL,
            include_str!("shaders/life.wgsl"),
        ]
        .concat();
        let pipelines =
            ["drift", "gather", "interact"].map(|entry| gpu.compute_pipeline(&source, entry));
        Ok(Self {
            groups: buffers.bind(gpu, &pipelines, &grid),
            settings,
            highest,
            count,
            grid,
            buffers,
            pipelines,
        })
    }

    /// The rules in use.
    pub fn settings(&self) -> &ParticleLifeSettings<D> {
        &self.settings
    }

    /// Change the rules from the next step on. The particles stay where they are.
    ///
    /// Fails if the settings make no sense or lack a species that some particle has, and changes
    /// nothing then.
    pub fn set_settings(
        &mut self,
        gpu: &GpuContext,
        settings: ParticleLifeSettings<D>,
    ) -> Result<(), ParticleError> {
        settings.check(self.highest)?;
        if settings.grid != self.settings.grid {
            self.grid.resize(gpu, &settings.grid, self.count)?;
            self.groups = self.buffers.bind(gpu, &self.pipelines, &self.grid);
        }
        self.settings = settings;
        Ok(())
    }

    /// Record `steps` steps.
    pub fn encode(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        let uniform = self.settings.uniform(self.count);
        gpu.record_write(encoder, &self.buffers.uniform, &[uniform]);
        let [drift, gather, interact] = [0, 1, 2].map(|i| (&self.pipelines[i], &self.groups[i]));
        for _ in 0..steps {
            self.pass(encoder, &[drift]);
            self.grid.encode(gpu, encoder, &self.buffers.positions);
            self.pass(encoder, &[gather, interact]);
        }
    }

    fn pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stages: &[(&wgpu::ComputePipeline, &wgpu::BindGroup)],
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("particle-life"),
            timestamp_writes: None,
        });
        for (pipeline, group) in stages {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, *group, &[]);
            pass.dispatch_workgroups(self.count.div_ceil(256), 1, 1);
        }
    }

    /// How many particles there are.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Where the particles are: `D::AXES` packed `f32` for each. Their order changes with every
    /// step, and is the same in all three buffers.
    pub fn positions(&self) -> &wgpu::Buffer {
        &self.buffers.positions
    }

    /// How fast the particles move, laid out like [`ParticleLife::positions`].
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
    fn bind<D: Dim>(
        &self,
        gpu: &GpuContext,
        [drift, gather, interact]: &[wgpu::ComputePipeline; 3],
        grid: &Grid<D>,
    ) -> [wgpu::BindGroup; 3] {
        let state = [
            (1, &self.uniform),
            (2, &self.positions),
            (3, &self.velocities),
        ];
        let copies = [(4, &self.labels), (7, &self.near), (8, &self.speeds)];
        let with = |pipeline, extra: &[(u32, &wgpu::Buffer)]| {
            gpu.bind_group(pipeline, &[&state, extra].concat())
        };
        [
            with(drift, &[(0, grid.params())]),
            with(gather, &[&copies[..], &[(5, grid.order())]].concat()),
            with(
                interact,
                &[&copies[..], &[(0, grid.params()), (6, grid.starts())]].concat(),
            ),
        ]
    }
}
