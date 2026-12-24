//! What all particle simulations share: the particles themselves, and the order of a step.

use std::fmt::Debug;

use ferron_core::Dim;
use ferron_gpu::{GpuContext, RANDOM, prelude};
use ferron_grid::{Grid, GridError, GridSettings};
use thiserror::Error;
use wgpu::util::DeviceExt as _;

use crate::start::{Bond, Hinge, Start};

/// Most species that a [`Start`] can have. The rules may allow fewer.
const MAX_LABEL: u32 = 256;

/// What particles do to each other: [`ParticleLife`](crate::ParticleLife),
/// [`Flock`](crate::Flock), [`Vicsek`](crate::Vicsek), [`Lenia`](crate::Lenia) or
/// [`Springs`](crate::Springs). There can't be others outside this crate.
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
    /// Whether the particles have masses and bonds. The WGSL then has the function `place` for
    /// finding the other end of a bond.
    const TIED: bool = false;
    /// Whether the uniform depends on the step.
    const NOISY: bool;

    /// Whether the rules make sense for these particles.
    fn check(&self, facts: &Facts) -> Result<(), ParticleError>;

    /// The uniform at binding 1, for step number `step`.
    fn uniform(&self, step: u32) -> Vec<u8>;
}

/// What rules may need to know about the particles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facts {
    /// The highest species of a particle.
    pub highest: u32,
    /// The smallest mass.
    pub lightest: f32,
    /// The stiffness of all bonds of a particle by its mass, where that is the most. For hinges,
    /// it is that of springs which would swing as fast.
    pub stiffest: f64,
    /// The number of bonds of a particle by its mass, where that is the most.
    pub busiest: f64,
}

impl Facts {
    pub fn of<D: Dim>(start: &Start<D>) -> Self {
        let mass = |i: usize| start.masses.get(i).copied().unwrap_or(1.0);
        let mut sums = vec![(0.0, 0.0); start.positions.len()];
        for bond in &start.bonds {
            for end in bond.ends {
                if let Some((stiffness, count)) = sums.get_mut(end as usize) {
                    *stiffness += f64::from(bond.stiffness);
                    *count += 1.0;
                }
            }
        }
        for hinge in &start.hinges {
            // Half the sum of how much each of the three acts on this one.
            for (end, share) in hinge.row.into_iter().zip([2.0, 4.0, 2.0]) {
                if let Some((stiffness, _)) = sums.get_mut(end as usize) {
                    *stiffness += share * f64::from(hinge.stiffness);
                }
            }
        }
        let mut facts = Self {
            highest: start.species.iter().copied().max().unwrap_or(0),
            lightest: f32::INFINITY,
            stiffest: 0.0,
            busiest: 0.0,
        };
        for (i, (stiffness, count)) in sums.into_iter().enumerate() {
            facts.lightest = facts.lightest.min(mass(i));
            facts.stiffest = facts.stiffest.max(stiffness / f64::from(mass(i)));
            facts.busiest = facts.busiest.max(count / f64::from(mass(i)));
        }
        facts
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
    /// The lists of positions, velocities, species and masses have different lengths.
    #[error("{positions} positions, {velocities} velocities, {species} species, {masses} masses")]
    Lengths {
        /// How many positions there are.
        positions: usize,
        /// How many velocities there are.
        velocities: usize,
        /// How many species there are.
        species: usize,
        /// How many masses there are. None is fine, too.
        masses: usize,
    },
    /// A particle belongs to a species that the rules don't have.
    #[error("a particle is of species {found}, but there are only {species}")]
    Species {
        /// The highest species of a particle, counted from 0.
        found: u32,
        /// How many species there can be.
        species: u32,
    },
    /// Only [`Springs`](crate::Springs) has masses, bonds and hinges.
    #[error("these rules don't work with masses, bonds and hinges")]
    Untied,
    /// A mass isn't above 0.
    #[error("particle {0} has a mass of {1}, but it has to be above 0")]
    Mass(usize, f32),
    /// A bond has the same particle or none at an end, or a bad length or stiffness.
    #[error("bond {0} makes no sense: {1:?}")]
    Bond(usize, Bond),
    /// A hinge has the same particle twice or none in its row, or a bad length or stiffness.
    #[error("hinge {0} makes no sense: {1:?}")]
    Hinge(usize, Hinge),
    /// Some particle would swing faster than the steps can follow.
    #[error("a time step of {time_step} is too long for these springs, which need {longest}")]
    TimeStep {
        /// The time step asked for.
        time_step: f32,
        /// The longest that works.
        longest: f32,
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

/// The limits a device needs for `count` particles with `bonds` bonds, whatever the rules. A hinge
/// counts as three bonds.
pub fn required_limits<D: Dim>(count: u32, bonds: u32) -> wgpu::Limits {
    let base = ferron_grid::required_limits::<D>(count);
    let near = u64::from(count) * 16;
    // Two values for each particle and one more, and three for each end of a bond.
    let ties = (2 * u64::from(count) + 1 + 6 * u64::from(bonds)) * 4;
    let most = near.max(ties);
    let tied = if bonds > 0 { 8 } else { 6 };
    wgpu::Limits {
        max_buffer_size: base.max_buffer_size.max(most),
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(most),
        max_storage_buffers_per_shader_stage: base.max_storage_buffers_per_shader_stage.max(tied),
        ..base
    }
}

/// Particles in a box on the GPU that follow some [`Rules`].
pub struct Particles<R: Rules> {
    rules: R,
    count: u32,
    facts: Facts,
    /// Steps recorded so far.
    step: u32,
    grid: Grid<R::Dim>,
    buffers: Buffers,
    /// What to run before the grid sorts the particles.
    before: Vec<Stage>,
    /// What to run after that.
    after: Vec<Stage>,
}

impl<R: Rules> Particles<R> {
    /// Set up the particles in `start`.
    ///
    /// Fails if the rules or the particles make no sense, or the device doesn't meet
    /// [`required_limits`].
    pub fn new(gpu: &GpuContext, rules: R, start: &Start<R::Dim>) -> Result<Self, ParticleError> {
        check_start(start, R::TIED)?;
        let facts = Facts::of(start);
        rules.check(&facts)?;
        let count = u32::try_from(start.positions.len()).unwrap_or(u32::MAX);
        let bonds = start.bonds.len() + 3 * start.hinges.len();
        let bonds = u32::try_from(bonds).unwrap_or(u32::MAX);
        let grid = Grid::new(gpu, rules.grid(), count)?;
        let mut limits = required_limits::<R::Dim>(count, bonds);
        if R::TIED {
            // Even if there happen to be none.
            limits.max_storage_buffers_per_shader_stage = 8;
        }
        gpu.require_limits(&limits).map_err(GridError::from)?;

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
            ties: R::TIED.then(|| Ties {
                places: gpu.storage_buffer("places", count),
                ties: filled("ties", bytemuck::cast_slice(&ties(start))),
            }),
        };
        let source = [
            &prelude::<R::Dim>(),
            RANDOM,
            ferron_grid::WGSL,
            include_str!("shaders/particles.wgsl"),
            R::SHADER,
        ]
        .concat();
        let stages = |entries: &[(bool, Entry)]| {
            entries
                .iter()
                .filter(|(needed, _)| *needed)
                .map(|(_, entry)| {
                    let pipeline = gpu.compute_pipeline(&source, entry.name());
                    Stage {
                        group: buffers.bind::<R>(gpu, *entry, &pipeline, &grid),
                        entry: *entry,
                        pipeline,
                    }
                })
                .collect()
        };
        Ok(Self {
            before: stages(&[(R::DRIFTS, Entry::Drift)]),
            after: stages(&[
                (true, Entry::Gather),
                (R::TIED, Entry::Place),
                (true, Entry::Interact),
            ]),
            rules,
            facts,
            count,
            step: 0,
            grid,
            buffers,
        })
    }

    /// The rules in use.
    pub fn rules(&self) -> &R {
        &self.rules
    }

    /// Change the rules from the next step on. The particles stay where they are.
    ///
    /// Fails if the rules make no sense for these particles, and changes nothing then.
    pub fn set_rules(&mut self, gpu: &GpuContext, rules: R) -> Result<(), ParticleError> {
        rules.check(&self.facts)?;
        if rules.grid() != self.rules.grid() {
            self.grid.resize(gpu, rules.grid(), self.count)?;
            for stage in self.before.iter_mut().chain(&mut self.after) {
                stage.group = self
                    .buffers
                    .bind::<R>(gpu, stage.entry, &stage.pipeline, &self.grid);
            }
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
            self.pass(encoder, &self.before);
            self.grid.encode(gpu, encoder, &self.buffers.positions);
            self.pass(encoder, &self.after);
            // Random numbers repeat after four billion steps.
            self.step = self.step.wrapping_add(1);
        }
    }

    fn pass(&self, encoder: &mut wgpu::CommandEncoder, stages: &[Stage]) {
        if stages.is_empty() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("particles"),
            timestamp_writes: None,
        });
        for stage in stages {
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.group, &[]);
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

/// Whether the lists in `start` fit together, and only have masses and bonds if they can be
/// `tied`.
fn check_start<D: Dim>(start: &Start<D>, tied: bool) -> Result<(), ParticleError> {
    let len = start.positions.len();
    let masses = start.masses.len();
    if start.velocities.len() != len || start.species.len() != len || (masses != len && masses != 0)
    {
        return Err(ParticleError::Lengths {
            positions: len,
            velocities: start.velocities.len(),
            species: start.species.len(),
            masses,
        });
    }
    let highest = start.species.iter().copied().max().unwrap_or(0);
    if highest >= MAX_LABEL {
        return Err(ParticleError::Species {
            found: highest,
            species: MAX_LABEL,
        });
    }
    let plain = start.masses.is_empty() && start.bonds.is_empty() && start.hinges.is_empty();
    if !tied && !plain {
        return Err(ParticleError::Untied);
    }
    for (i, mass) in start.masses.iter().enumerate() {
        if mass.is_nan() || *mass <= 0.0 {
            return Err(ParticleError::Mass(i, *mass));
        }
    }
    let number = |value: f32| value.is_finite() && value >= 0.0;
    for (i, bond) in start.bonds.iter().enumerate() {
        let [a, b] = bond.ends;
        if a == b
            || a.max(b) as usize >= len
            || !number(bond.length)
            || bond.length == 0.0
            || !number(bond.stiffness)
        {
            return Err(ParticleError::Bond(i, *bond));
        }
    }
    for (i, hinge) in start.hinges.iter().enumerate() {
        let [a, b, c] = hinge.row;
        if a == b
            || b == c
            || c == a
            || a.max(b).max(c) as usize >= len
            || !number(hinge.length)
            || hinge.length == 0.0
            || !number(hinge.stiffness)
        {
            return Err(ParticleError::Hinge(i, *hinge));
        }
    }
    Ok(())
}

/// In `springs.wgsl`, with the first of the other two particles of a hinge. No particle has a number
/// that large.
const HINGE: u32 = 1 << 31;
/// The same, for the particle in the middle.
const MIDDLE: u32 = 1 << 30;

/// The array `ties` in `springs.wgsl`.
fn ties<D: Dim>(start: &Start<D>) -> Vec<u32> {
    let len = start.positions.len();
    let mut ends = vec![Vec::new(); len];
    for bond in &start.bonds {
        let [a, b] = bond.ends;
        for (this, other) in [(a, b), (b, a)] {
            ends[this as usize].extend([other, bond.length.to_bits(), bond.stiffness.to_bits()]);
        }
    }
    for hinge in &start.hinges {
        let [a, b, c] = hinge.row;
        for (this, first, second) in [(a, b, c), (b, a | MIDDLE, c), (c, b, a)] {
            let (length, stiffness) = (hinge.length.to_bits(), hinge.stiffness.to_bits());
            ends[this as usize].extend([first | HINGE, length, stiffness, second, 0, 0]);
        }
    }
    let mut ties =
        Vec::with_capacity(2 * len + 1 + 6 * start.bonds.len() + 18 * start.hinges.len());
    let mut begin = 2 * len as u32 + 1;
    for (i, ends) in ends.iter().enumerate() {
        let mass = start.masses.get(i).copied().unwrap_or(1.0);
        ties.extend([begin, (1.0 / mass).to_bits()]);
        begin += ends.len() as u32;
    }
    ties.push(begin);
    ties.extend(ends.into_iter().flatten());
    ties
}

/// A function in the shaders that runs once for each particle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    Drift,
    Gather,
    Place,
    Interact,
}

impl Entry {
    fn name(self) -> &'static str {
        match self {
            Self::Drift => "drift",
            Self::Gather => "gather",
            Self::Place => "place",
            Self::Interact => "interact",
        }
    }
}

struct Stage {
    entry: Entry,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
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
    /// If the rules use them.
    ties: Option<Ties>,
}

struct Ties {
    /// Where each particle is now in the order of the grid.
    places: wgpu::Buffer,
    /// Masses and bonds.
    ties: wgpu::Buffer,
}

impl Buffers {
    fn bind<R: Rules>(
        &self,
        gpu: &GpuContext,
        entry: Entry,
        pipeline: &wgpu::ComputePipeline,
        grid: &Grid<R::Dim>,
    ) -> wgpu::BindGroup {
        let space = (0, grid.params());
        let rules = (1, &self.uniform);
        let state = [(2, &self.positions), (3, &self.velocities)];
        let copies = [(4, &self.labels), (7, &self.near)];
        let speeds = (8, &self.speeds);
        let places = self.ties.as_ref().map(|ties| (9, &ties.places));
        let entries = match entry {
            Entry::Drift => [&state[..], &[space, rules]].concat(),
            Entry::Gather => [&state[..], &copies, &[(5, grid.order()), speeds]].concat(),
            Entry::Place => [(7, &self.near)].into_iter().chain(places).collect(),
            Entry::Interact => {
                let mut entries =
                    [&state[..], &copies, &[space, rules, (6, grid.starts())]].concat();
                if R::FEELS_SPEED {
                    entries.push(speeds);
                }
                entries.extend(places);
                entries.extend(self.ties.as_ref().map(|ties| (10, &ties.ties)));
                entries
            }
        };
        gpu.bind_group(pipeline, &entries)
    }
}
