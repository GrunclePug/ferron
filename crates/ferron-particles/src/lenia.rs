//! Particle Lenia.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_grid::GridSettings;

use crate::particles::{
    Facts, ParticleError, Rules, Sealed, check, check_not_negative, check_positive,
};

/// How many widths from the ring a neighbour still counts. Beyond this it would add less than a
/// millionth of what it adds on the ring.
const REACH: f32 = 4.0;

/// Particles that gather into something like living cells (Mordvintsev, Niklasson and Randazzo
/// 2022, "Particle Lenia and the energy-based formulation").
///
/// Each particle feels how many others are at a certain distance, on a ring or a shell around it.
/// It wants that density to be just right, and doesn't want others too close. Both together are
/// its energy, and it always moves to where that is lower. All of them do so at once and only for
/// themselves, so they never quite settle, and form shapes that turn, crawl and divide.
///
/// It is artificial life and doesn't model anything real. Particles have no momentum, as if they
/// were in thick syrup, so their velocities at the start don't matter. Nor do species.
///
/// Lengths other than the radius are in units of the distance at which particles begin to push
/// each other away: [`Lenia::unit`].
#[derive(Clone, Debug, PartialEq)]
pub struct Lenia<D: Dim> {
    /// The box, and how far a particle feels others: as far as the outer edge of the ring. The
    /// other lengths follow from that. Walls bounce it back.
    pub grid: GridSettings<D>,
    /// The distance at which others count the most.
    pub ring: f32,
    /// How wide the ring is. Above 0. At this distance from its middle, others count about a third
    /// as much.
    pub width: f32,
    /// The density they want to feel, in particles for each square or cube of one unit.
    pub density: f32,
    /// How far from that density they still care. Above 0.
    pub tolerance: f32,
    /// How strongly they push each other away.
    pub repulsion: f32,
    /// The time in one step. A particle with an energy that falls by 1 in each unit of length
    /// moves one unit in a time of 1. The error shrinks in proportion to the time step.
    pub time_step: f32,
}

impl<D: Dim> Lenia<D> {
    /// The distance at which particles begin to push each other away, and the unit for the other
    /// lengths.
    pub fn unit(&self) -> f32 {
        self.grid.radius / (self.ring + REACH * self.width)
    }

    /// How much a neighbour on the ring counts, so that evenly spread particles feel their real
    /// density.
    fn weight(&self) -> f64 {
        const STEPS: u32 = 64;
        let (ring, width) = (f64::from(self.ring), f64::from(self.width));
        let reach = f64::from(REACH) * width;
        let first = (ring - reach).max(0.0);
        let step = (ring + reach - first) / f64::from(STEPS);
        // Simpson's rule for the space in thin shells, times how much they count.
        let mut sum = 0.0;
        for i in 0..=STEPS {
            let r = first + step * f64::from(i);
            let part = match i {
                0 | STEPS => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            let away = (r - ring) / width;
            let shell = if D::AXES == 2 {
                std::f64::consts::TAU * r
            } else {
                2.0 * std::f64::consts::TAU * r * r
            };
            sum += part * shell * libm::exp(-away * away);
        }
        3.0 / (sum * step)
    }
}

/// `Lenia` in `lenia.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    radius: f32,
    unit: f32,
    ring: f32,
    width: f32,
    weight: f32,
    density: f32,
    tolerance: f32,
    repulsion: f32,
    time_step: f32,
    pad: [u32; 3],
}

const _: () = assert!(size_of::<Uniform>() == 48);

impl<D: Dim> Rules for Lenia<D> {
    type Dim = D;

    fn grid(&self) -> &GridSettings<D> {
        &self.grid
    }
}

impl<D: Dim> Sealed for Lenia<D> {
    const SHADER: &'static str = include_str!("shaders/lenia.wgsl");
    const DRIFTS: bool = false;
    const FEELS_SPEED: bool = false;
    const NOISY: bool = false;

    fn check(&self, _facts: &Facts) -> Result<(), ParticleError> {
        check_not_negative("ring", self.ring)?;
        check_positive("width", self.width)?;
        let reach = self.ring + REACH * self.width;
        check(
            "ring",
            self.ring,
            reach >= 1.0,
            "large enough to notice others at a distance of 1",
        )?;
        check_not_negative("density", self.density)?;
        check_positive("tolerance", self.tolerance)?;
        check_not_negative("repulsion", self.repulsion)?;
        check_positive("time_step", self.time_step)
    }

    fn uniform(&self, _step: u32) -> Vec<u8> {
        bytemuck::bytes_of(&Uniform {
            radius: self.grid.radius,
            unit: self.unit(),
            ring: self.ring,
            width: self.width,
            weight: self.weight() as f32,
            density: self.density,
            tolerance: self.tolerance,
            repulsion: self.repulsion,
            time_step: self.time_step,
            pad: [0; 3],
        })
        .to_vec()
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;

    fn rules<D: Dim>(ring: f32, width: f32) -> Lenia<D> {
        Lenia {
            grid: GridSettings {
                lower: D::vec(|_| 0.0),
                size: D::vec(|_| 100.0),
                wrap: D::per_axis(|_| true),
                radius: 8.0,
            },
            ring,
            width,
            density: 0.6,
            tolerance: 0.15,
            repulsion: 1.0,
            time_step: 0.1,
        }
    }

    /// The paper rounds this to 0.022 in 2D. A ring whose inner edge isn't cut off has a formula.
    #[test]
    fn the_weight_is_as_published() {
        let pi = std::f64::consts::PI;
        let flat = rules::<D2>(4.0, 1.0);
        assert!((flat.weight() - 0.022).abs() < 0.0005);
        for (got, expected) in [
            (flat.weight(), 1.0 / (2.0 * pi * pi.sqrt() * 4.0)),
            (
                rules::<D3>(4.0, 1.0).weight(),
                1.0 / (4.0 * pi * pi.sqrt() * (16.0 + 0.5)),
            ),
        ] {
            assert!((got / expected - 1.0).abs() < 1e-5, "{got}, not {expected}");
        }
        assert_eq!(flat.unit(), 1.0);
    }
}
