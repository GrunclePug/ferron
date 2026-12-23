//! Boids.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_grid::GridSettings;

use crate::particles::{
    Facts, ParticleError, Rules, Sealed, check, check_not_negative, check_positive,
};

/// Birds or fish that stay together (Reynolds 1987, "Flocks, Herds and Schools: A Distributed
/// Behavioral Model").
///
/// Each particle follows three rules. It keeps some distance from others, it matches the velocity
/// of its neighbours, and it moves towards the middle of them. The last two only count neighbours
/// of its own species that it can see, so several flocks can share a box.
///
/// It is made to look right, not to predict what animals do. For something that can be compared
/// with measurements, see [`Vicsek`](crate::Vicsek).
#[derive(Clone, Debug, PartialEq)]
pub struct Flock<D: Dim> {
    /// The box, and how far a particle sees. Walls bounce it back.
    pub grid: GridSettings<D>,
    /// How far particles stay away from others, as a fraction of the radius. From 0 to 1.
    pub space: f32,
    /// How strongly they stay away: the acceleration at half that distance, in radii per second
    /// squared.
    pub separation: f32,
    /// How strongly they match the velocity of their neighbours: the acceleration for each unit
    /// of difference, per second.
    pub alignment: f32,
    /// How strongly they move towards the middle of their neighbours: the acceleration for each
    /// unit of distance, per second squared.
    pub cohesion: f32,
    /// The largest acceleration from these three together, in radii per second squared.
    pub limit: f32,
    /// The speed they want to have, in radii per second.
    pub speed: f32,
    /// Seconds in which the difference to that speed halves.
    pub half_life: f32,
    /// How wide they see, in radians: 2 pi is all around. They keep their distance from what is
    /// behind them either way.
    pub view: f32,
    /// Seconds in one step. The error shrinks in proportion to it.
    pub time_step: f32,
}

/// `Flock` in `flock.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    radius: f32,
    space: f32,
    separation: f32,
    alignment: f32,
    cohesion: f32,
    limit: f32,
    speed: f32,
    catch_up: f32,
    behind: f32,
    time_step: f32,
    pad: [u32; 2],
}

const _: () = assert!(size_of::<Uniform>() == 48);

impl<D: Dim> Rules for Flock<D> {
    type Dim = D;

    fn grid(&self) -> &GridSettings<D> {
        &self.grid
    }
}

impl<D: Dim> Sealed for Flock<D> {
    const SHADER: &'static str = include_str!("shaders/flock.wgsl");
    const DRIFTS: bool = true;
    const FEELS_SPEED: bool = true;
    const NOISY: bool = false;

    fn check(&self, _facts: &Facts) -> Result<(), ParticleError> {
        let (space, view) = (self.space, self.view);
        let tau = std::f32::consts::TAU;
        check("space", space, (0.0..=1.0).contains(&space), "from 0 to 1")?;
        check("view", view, (0.0..=tau).contains(&view), "from 0 to 2 pi")?;
        for (name, value) in [
            ("separation", self.separation),
            ("alignment", self.alignment),
            ("cohesion", self.cohesion),
            ("limit", self.limit),
            ("speed", self.speed),
        ] {
            check_not_negative(name, value)?;
        }
        check_positive("half_life", self.half_life)?;
        check_positive("time_step", self.time_step)
    }

    fn uniform(&self, _step: u32) -> Vec<u8> {
        let radius = self.grid.radius;
        let behind = if self.view < std::f32::consts::TAU {
            libm::cosf(self.view / 2.0)
        } else {
            // Below any cosine, so that rounding can't hide what is right behind.
            -2.0
        };
        bytemuck::bytes_of(&Uniform {
            radius,
            space: self.space * radius,
            separation: self.separation * radius,
            alignment: self.alignment,
            cohesion: self.cohesion,
            limit: self.limit * radius,
            speed: self.speed * radius,
            catch_up: libm::exp2f(-self.time_step / self.half_life),
            behind,
            time_step: self.time_step,
            pad: [0; 2],
        })
        .to_vec()
    }
}
