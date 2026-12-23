//! The Vicsek model.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_grid::GridSettings;

use crate::particles::{Facts, ParticleError, Rules, Sealed, check, check_positive};

/// Particles that turn the way their neighbours go (Vicsek et al. 1995, "Novel Type of Phase
/// Transition in a System of Self-Driven Particles").
///
/// In every step each particle takes the mean direction of all particles within the radius, itself
/// included, with some noise, and moves on in the new direction. All have the same speed. With
/// much noise they go everywhere. Below a certain amount, they agree on a direction.
///
/// The noise is as in Chaté et al. 2008, "Collective motion of self-propelled particles
/// interacting without cohesion", which also measured where that happens. The model has no unit of
/// time but the step, so velocities are the way in one step. The particles should start with the
/// same speed, whatever it is. Species don't matter.
#[derive(Clone, Debug, PartialEq)]
pub struct Vicsek<D: Dim> {
    /// The box, and how far a particle sees. Walls bounce it back.
    pub grid: GridSettings<D>,
    /// How far a particle moves in one step, in radii. Above 0.
    pub speed: f32,
    /// What keeps particles from agreeing.
    pub noise: Noise,
    /// Chooses the random numbers.
    pub seed: u32,
}

/// Where the randomness in [`Vicsek`] comes in. The amount goes from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Noise {
    /// Particles see the mean direction well, but then turn off it by accident. The new direction
    /// is anywhere in an arc or cap around it that covers this share of all directions.
    Angular(f32),
    /// Particles see each neighbour badly. A random vector is added to the sum of directions, as
    /// long as the number of neighbours times this amount.
    Vectorial(f32),
}

impl Noise {
    /// From 0 to 1.
    pub fn amount(self) -> f32 {
        match self {
            Self::Angular(amount) | Self::Vectorial(amount) => amount,
        }
    }
}

/// `Vicsek` in `vicsek.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    radius: f32,
    speed: f32,
    noise: f32,
    vectorial: u32,
    seed: u32,
    step: u32,
    pad: [u32; 2],
}

const _: () = assert!(size_of::<Uniform>() == 32);

impl<D: Dim> Rules for Vicsek<D> {
    type Dim = D;

    fn grid(&self) -> &GridSettings<D> {
        &self.grid
    }
}

impl<D: Dim> Sealed for Vicsek<D> {
    const SHADER: &'static str = include_str!("shaders/vicsek.wgsl");
    const DRIFTS: bool = false;
    const FEELS_SPEED: bool = true;
    const NOISY: bool = true;

    fn check(&self, _facts: &Facts) -> Result<(), ParticleError> {
        let noise = self.noise.amount();
        check("noise", noise, (0.0..=1.0).contains(&noise), "from 0 to 1")?;
        check_positive("speed", self.speed)
    }

    fn uniform(&self, step: u32) -> Vec<u8> {
        bytemuck::bytes_of(&Uniform {
            radius: self.grid.radius,
            speed: self.speed * self.grid.radius,
            noise: self.noise.amount(),
            vectorial: u32::from(matches!(self.noise, Noise::Vectorial(_))),
            seed: self.seed,
            step,
            pad: [0; 2],
        })
        .to_vec()
    }
}
