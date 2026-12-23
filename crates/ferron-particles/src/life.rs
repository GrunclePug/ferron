//! Particle life.

use std::f64::consts::LN_2;

use bytemuck::{Pod, Zeroable};
use ferron_core::{Dim, Rng};
use ferron_grid::GridSettings;

use crate::particles::{Facts, ParticleError, Rules, Sealed, check, check_positive};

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

/// Particles of several species that attract and repel each other.
///
/// Each particle feels all others within the radius. Closer than the core it is pushed away.
/// Further out it is pulled or pushed by the [`Attraction`] between the two species, most of all
/// halfway between the core and the radius.
///
/// This isn't a model of anything in nature. What one particle does to another is not what the
/// other does back, so energy and momentum aren't conserved. Speed, friction and time do follow
/// the usual laws of motion.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleLife<D: Dim> {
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

/// `Life` in `life.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Life {
    radius: f32,
    core: f32,
    kick: f32,
    drift: f32,
    decay: f32,
    pad: [u32; 3],
    attraction: [[f32; MAX_SPECIES as usize]; MAX_SPECIES as usize],
}

const _: () = assert!(size_of::<Life>() == 32 + 16 * 64);

impl<D: Dim> Rules for ParticleLife<D> {
    type Dim = D;

    fn grid(&self) -> &GridSettings<D> {
        &self.grid
    }
}

impl<D: Dim> Sealed for ParticleLife<D> {
    const SHADER: &'static str = include_str!("shaders/life.wgsl");
    const DRIFTS: bool = true;
    const FEELS_SPEED: bool = true;
    const NOISY: bool = false;

    fn check(&self, facts: &Facts) -> Result<(), ParticleError> {
        let species = self.attraction.species;
        if facts.highest >= species {
            return Err(ParticleError::Species {
                found: facts.highest,
                species,
            });
        }
        let (core, strength, half_life) = (self.core, self.strength, self.half_life);
        check("core", core, core > 0.0 && core < 1.0, "between 0 and 1")?;
        check("strength", strength, strength.is_finite(), "a number")?;
        check("half_life", half_life, half_life > 0.0, "a number above 0")?;
        check_positive("time_step", self.time_step)?;
        for value in &self.attraction.values {
            check("attraction", *value, value.is_finite(), "a number")?;
        }
        Ok(())
    }

    fn uniform(&self, _step: u32) -> Vec<u8> {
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
        bytemuck::bytes_of(&Life {
            radius: self.grid.radius,
            core: self.core,
            kick: self.strength * self.grid.radius * self.time_step,
            drift: drift as f32,
            decay: (1.0 - lost) as f32,
            pad: [0; 3],
            attraction,
        })
        .to_vec()
    }
}
