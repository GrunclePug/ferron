//! Particles held together by springs.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_grid::GridSettings;

use crate::particles::{
    Facts, ParticleError, Rules, Sealed, check, check_not_negative, check_positive,
};
use crate::start::Start;

/// Particles tied to each other by springs, for jelly, cloth, ropes and nets.
///
/// The bonds and masses are in the [`Start`]. A bond pulls when it is longer than it wants to be
/// and pushes when it is shorter, in proportion to the difference (Hooke's law). It can break.
/// Particles that come too close push each other away, bonded or not, so things can lie on top of
/// each other. Species don't matter.
///
/// Bonds don't resist bending. That is what a [`Hinge`](crate::Hinge) is for, and
/// [`Start::stiffened`] makes them for a whole row. They break like bonds.
///
/// These are real mechanics. Forces come in pairs, so momentum is conserved, and without damping,
/// drag or bonds that break, so is energy. How stiff a material is follows from its
/// bonds. For particles packed as tightly as [`Start::packed`] does, with bonds of stiffness `k`
/// between those that touch, Young's modulus is `2 k / sqrt(3)` in 2D, and Poisson's ratio is 1/3.
///
/// A step is half a drift, a kick by the forces at that point, and the other half of the drift.
/// The error shrinks with the square of the time step, or in proportion to it with damping. This
/// needs steps short enough for the stiffest spring. Longer ones are refused, because everything
/// would fly apart: see [`Springs::longest_time_step`].
#[derive(Clone, Debug, PartialEq)]
pub struct Springs<D: Dim> {
    /// The box, and how close particles come before they push each other away. Walls bounce them
    /// back.
    pub grid: GridSettings<D>,
    /// Multiplies the stiffness of all bonds and hinges, to change it while they are in use.
    pub stiffness: f32,
    /// How hard particles that are too close push: the force for each unit of distance.
    pub contact: f32,
    /// How much bonds and contacts resist being stretched or pressed: the force for each unit of
    /// speed at which two particles approach each other or part. This turns motion into heat.
    pub damping: f32,
    /// How far a bond stretches before it breaks, as a fraction of its length. Infinity for bonds
    /// that never do.
    pub stretch: f32,
    /// The acceleration of everything that isn't fixed.
    pub gravity: D::Vec,
    /// Seconds in which drag by the air halves the speed of everything. Infinity for none.
    pub half_life: f32,
    /// Something that pulls on the particles, such as a hand.
    pub pull: Option<Pull<D>>,
    /// Seconds in one step.
    pub time_step: f32,
}

/// Something that holds on to particles around a point, or in 3D around a line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pull<D: Dim> {
    /// The point, or any point on the line.
    pub at: D::Vec,
    /// The direction of the line, as a vector of length 1. Zero for a point.
    pub along: D::Vec,
    /// How fast it moves. This doesn't move `at`.
    pub velocity: D::Vec,
    /// How far it reaches. The pull fades to nothing towards there.
    pub reach: f32,
    /// How strong it is: the acceleration for each unit of distance, close by.
    pub strength: f32,
    /// How firmly it carries particles along: the acceleration for each unit that their speed
    /// differs from its own, close by. A strong pull squeezes what it holds, but this doesn't.
    pub drag: f32,
}

impl<D: Dim> Springs<D> {
    /// The longest time step that these springs are sure to be stable with, whatever `time_step`
    /// is now. The fastest that anything can swing takes about three such steps, so shorter ones
    /// are only for accuracy.
    pub fn longest_time_step(&self, start: &Start<D>) -> f32 {
        self.longest(&Facts::of(start))
    }

    fn longest(&self, facts: &Facts) -> f32 {
        // As many particles of the same size as can touch one.
        let touching = if D::AXES == 2 { 6.0 } else { 12.0 };
        let lightness = 1.0 / f64::from(facts.lightest);
        // Gershgorin's circles: the square of the highest frequency is at most twice the
        // stiffness of all springs on one particle by its mass. The same goes for damping.
        let (pull, drag) = self.pull.map_or((0.0, 0.0), |pull| {
            (f64::from(pull.strength), f64::from(pull.drag))
        });
        let square = 2.0
            * (facts.stiffest * f64::from(self.stiffness)
                + touching * f64::from(self.contact) * lightness)
            + pull;
        let damping = 2.0 * f64::from(self.damping) * (facts.busiest + touching * lightness) + drag;
        // The steps are stable while `square * h^2 + 2 * damping * h < 4`.
        if square > 0.0 {
            ((libm::sqrt(damping * damping + 4.0 * square) - damping) / square) as f32
        } else if damping > 0.0 {
            (2.0 / damping) as f32
        } else {
            f32::INFINITY
        }
    }
}

/// `Springs` in `springs.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    gravity: [f32; 4],
    pull_at: [f32; 4],
    pull_along: [f32; 4],
    pull_velocity: [f32; 4],
    pull_reach: f32,
    pull_strength: f32,
    pull_drag: f32,
    radius: f32,
    contact: f32,
    damping: f32,
    longest: f32,
    time_step: f32,
    drift: f32,
    decay: f32,
    stiffness: f32,
    pad: u32,
}

const _: () = assert!(size_of::<Uniform>() == 112);

impl<D: Dim> Rules for Springs<D> {
    type Dim = D;

    fn grid(&self) -> &GridSettings<D> {
        &self.grid
    }
}

impl<D: Dim> Sealed for Springs<D> {
    const SHADER: &'static str = include_str!("shaders/springs.wgsl");
    const DRIFTS: bool = true;
    const FEELS_SPEED: bool = true;
    const TIED: bool = true;
    const NOISY: bool = false;

    fn check(&self, facts: &Facts) -> Result<(), ParticleError> {
        check_not_negative("stiffness", self.stiffness)?;
        check_not_negative("contact", self.contact)?;
        check_not_negative("damping", self.damping)?;
        let above = "a number above 0, or infinity";
        check("stretch", self.stretch, self.stretch > 0.0, above)?;
        check("half_life", self.half_life, self.half_life > 0.0, above)?;
        let finite = |name, vec: D::Vec| {
            (0..D::AXES).try_for_each(|axis| {
                check(name, vec[axis], vec[axis].is_finite(), "a finite number")
            })
        };
        finite("gravity", self.gravity)?;
        if let Some(pull) = self.pull {
            finite("pull.at", pull.at)?;
            finite("pull.along", pull.along)?;
            finite("pull.velocity", pull.velocity)?;
            check_positive("pull.reach", pull.reach)?;
            check_not_negative("pull.strength", pull.strength)?;
            check_not_negative("pull.drag", pull.drag)?;
        }
        check_positive("time_step", self.time_step)?;
        let longest = self.longest(facts);
        if self.time_step > longest {
            return Err(ParticleError::TimeStep {
                time_step: self.time_step,
                longest,
            });
        }
        Ok(())
    }

    fn uniform(&self, _step: u32) -> Vec<u8> {
        let half = f64::from(self.time_step) / 2.0;
        let rate = std::f64::consts::LN_2 / f64::from(self.half_life);
        let wide = |vec: D::Vec| {
            let mut out = [0.0; 4];
            for (axis, value) in out.iter_mut().enumerate().take(D::AXES) {
                *value = vec[axis];
            }
            out
        };
        let zero = D::vec(|_| 0.0);
        let pull = self.pull.unwrap_or(Pull {
            at: zero,
            along: zero,
            velocity: zero,
            reach: 1.0,
            strength: 0.0,
            drag: 0.0,
        });
        bytemuck::bytes_of(&Uniform {
            gravity: wide(self.gravity),
            pull_at: wide(pull.at),
            pull_along: wide(pull.along),
            pull_velocity: wide(pull.velocity),
            pull_reach: pull.reach,
            pull_strength: pull.strength,
            pull_drag: pull.drag,
            radius: self.grid.radius,
            contact: self.contact,
            damping: self.damping,
            // WGSL has no infinity.
            longest: (1.0 + self.stretch).min(f32::MAX),
            time_step: self.time_step,
            drift: if rate > 0.0 {
                (-libm::expm1(-rate * half) / rate) as f32
            } else {
                half as f32
            },
            decay: libm::exp(-rate * half) as f32,
            stiffness: self.stiffness,
            pad: 0,
        })
        .to_vec()
    }
}
