//! A screen on which photons arrive one after the other.

use ferron_core::Rng;

use super::Plate;
use crate::{Complex, fraction};

/// A flat screen behind a plate, and the chance for each of its cells.
#[derive(Clone, Debug, PartialEq)]
pub struct Screen {
    /// Cells along y and z.
    pub size: [usize; 2],
    spacing: f64,
    chances: Vec<f64>,
    /// The chance for all cells up to this one.
    up_to: Vec<f64>,
}

impl Screen {
    /// A screen at `x`. All photons that count arrive on the part of it that is up to `wide` from the
    /// middle along each axis.
    pub fn new(plate: &Plate, x: f64, wide: f64) -> Self {
        let settings = plate.settings();
        let mut flow = vec![0.0; settings.plate_cells()];
        for [colour, weight] in plate.colours() {
            for (sum, part) in flow.iter_mut().zip(plate.flow(x, colour)) {
                *sum += part * weight;
            }
        }
        let high = settings.size[1] as usize;
        for (cell, part) in flow.iter_mut().enumerate() {
            let y = settings.along(1, cell % high);
            let z = if settings.size[2] > 1 {
                settings.along(2, cell / high)
            } else {
                0.0
            };
            if y.abs() > wide || z.abs() > wide {
                *part = 0.0;
            }
        }
        Self::from_chances([high, settings.size[2] as usize], settings.spacing, &flow)
    }

    /// A screen with these chances for its cells, up to a factor. Those below 0 count as 0.
    ///
    /// # Panics
    ///
    /// If there isn't one for each cell.
    pub fn from_chances(size: [usize; 2], spacing: f64, chances: &[f64]) -> Self {
        assert_eq!(chances.len(), size[0] * size[1], "one for each cell");
        let total: f64 = chances.iter().map(|chance| chance.max(0.0)).sum();
        let by = if total > 0.0 { 1.0 / total } else { 0.0 };
        let chances: Vec<f64> = chances.iter().map(|chance| chance.max(0.0) * by).collect();
        let mut sum = 0.0;
        let up_to = chances
            .iter()
            .map(|chance| {
                sum += chance;
                sum
            })
            .collect();
        Self {
            size,
            spacing,
            chances,
            up_to,
        }
    }

    /// The chance for each cell. They add up to 1.
    pub fn chances(&self) -> &[f64] {
        &self.chances
    }

    /// Let one photon arrive. Inside of a cell, all places are as likely.
    pub fn draw(&self, rng: &mut Rng) -> [f64; 2] {
        let total = self.up_to.last().copied().unwrap_or(0.0);
        let level = fraction(rng) * total;
        let cell = self.up_to.partition_point(|sum| *sum <= level);
        let cell = cell.min(self.up_to.len() - 1);
        let at = [cell % self.size[0], cell / self.size[0]];
        [0, 1].map(|axis| {
            if self.size[axis] == 1 {
                0.0
            } else {
                let within = at[axis] as f64 + fraction(rng) - 0.5 * self.size[axis] as f64;
                within * self.spacing
            }
        })
    }

    /// How clear stripes along y are around the middle: the part of the chance that goes up and
    /// down with a distance between stripes, by what doesn't, over `count` stripes. The means
    /// are weighted with a soft window.
    pub fn visibility(&self, stripes: f64, count: f64) -> f64 {
        visibility(
            self.chances.iter().enumerate().map(|(cell, chance)| {
                let at = (cell % self.size[0]) as f64 + 0.5 - 0.5 * self.size[0] as f64;
                (at * self.spacing, *chance)
            }),
            stripes,
            count,
        )
    }
}

/// How clear stripes are around 0, from places with weights. See [`Screen::visibility`].
pub fn visibility(places: impl Iterator<Item = (f64, f64)>, stripes: f64, count: f64) -> f64 {
    let half = 0.5 * count * stripes;
    let mut steady = 0.0;
    let mut wave = Complex::ZERO;
    for (place, weight) in places {
        if place.abs() >= half {
            continue;
        }
        let turn = std::f64::consts::PI * place / half;
        let window = weight * 0.5 * (1.0 + libm::cos(turn));
        steady += window;
        wave += Complex::turned(window, std::f64::consts::TAU * place / stripes);
    }
    if steady > 0.0 {
        2.0 * wave.size() / steady
    } else {
        0.0
    }
}
