//! The pull of a nucleus on an electron, for a grid.
//!
//! The potential goes to minus infinity at the nucleus, which no grid can follow. Values in the
//! middle of cells, or means over cells, make the lowest energy of hydrogen several percent wrong.
//! But the lowest state is known. So this asks the other way around: for which potential is this
//! state, as it is on the grid, a state that stays? Only cells close to the nucleus differ.

use super::WaveSettings;
use crate::Complex;
use crate::fourier::{Fourier, each_line, wave_number};

/// The potential of nuclei in hartrees for each cell, for the lengths, masses and charges of atoms.
/// Each nucleus has a charge, and is at a corner between cells: this many cells from the middle of
/// the grid.
///
/// In a flat world the pull is the same as in space, but the electron can't leave the plane.
pub fn nuclei(settings: &WaveSettings, all: &[(f64, [i32; 3])]) -> Vec<f64> {
    let mut potential = vec![0.0; settings.cells()];
    for (charge, corner) in all {
        let near = Near::new(settings, *charge);
        for (cell, sum) in potential.iter_mut().enumerate() {
            let place = settings.place(cell);
            let away: [f64; 3] = std::array::from_fn(|axis| {
                if settings.size[axis] > 1 {
                    place[axis] - f64::from(corner[axis]) * settings.spacing
                } else {
                    0.0
                }
            });
            *sum += near.at(away);
        }
    }
    potential
}

/// The energy of the lowest state of one electron at a nucleus, in 2D or 3D.
pub fn lowest_energy(axes: usize, charge: f64, mass: f64) -> f64 {
    let decay = decay(axes, charge, mass);
    -decay * decay / (2.0 * mass)
}

/// How fast the lowest state fades away from the nucleus.
fn decay(axes: usize, charge: f64, mass: f64) -> f64 {
    2.0 * charge * mass / (axes.max(2) - 1) as f64
}

/// What is different close to the nucleus.
struct Near {
    size: [usize; 3],
    spacing: f64,
    charge: f64,
    decay: f64,
    values: Vec<f64>,
}

impl Near {
    fn new(settings: &WaveSettings, charge: f64) -> Self {
        let decay = decay(settings.axes(), charge, settings.mass);
        let spacing = settings.spacing;
        // Wide enough that the state is almost gone at the ends.
        let needed = (16.0 / (decay * spacing)).max(8.0) as usize;
        let long = needed.next_power_of_two().min(256);
        let size = settings.size.map(|cells| if cells > 1 { long } else { 1 });
        let place = |cell: usize| {
            let at = [
                cell % size[0],
                cell / size[0] % size[1],
                cell / size[0] / size[1],
            ];
            let mut square = 0.0;
            for axis in (0..3).filter(|axis| size[*axis] > 1) {
                let x = (at[axis] as f64 + 0.5 - 0.5 * long as f64) * spacing;
                square += x * x;
            }
            libm::sqrt(square)
        };
        let count = size.iter().product();
        let state: Vec<f64> = (0..count).map(|i| libm::exp(-decay * place(i))).collect();
        // What motion does to it, for each axis.
        let mut moved = vec![0.0; count];
        let fourier = Fourier::new(long);
        for axis in (0..3).filter(|axis| size[*axis] > 1) {
            let mut field: Vec<Complex> = state.iter().map(|value| (*value).into()).collect();
            each_line(&mut field, size, axis, |_, _, line| {
                fourier.there(line);
                for (k, value) in line.iter_mut().enumerate() {
                    let wave = wave_number(k, long, spacing);
                    *value = *value * (wave * wave / (2.0 * settings.mass));
                }
                fourier.back(line);
            });
            for (sum, value) in moved.iter_mut().zip(&field) {
                *sum += value.re;
            }
        }
        let energy = -decay * decay / (2.0 * settings.mass);
        let values = moved
            .iter()
            .zip(&state)
            .map(|(moved, state)| energy - moved / state)
            .collect();
        Self {
            size,
            spacing,
            charge,
            decay,
            values,
        }
    }

    fn at(&self, away: [f64; 3]) -> f64 {
        let square: f64 = away.iter().map(|x| x * x).sum();
        let far = libm::sqrt(square);
        let pull = -self.charge / far;
        // Softly from one to the other, where both are almost the same.
        let t = ((5.0 - far * self.decay) / 2.0).clamp(0.0, 1.0);
        let near = t * t * (3.0 - 2.0 * t);
        if near == 0.0 {
            return pull;
        }
        let mut cell = 0;
        for axis in (0..3).rev().filter(|axis| self.size[*axis] > 1) {
            let at = away[axis] / self.spacing + 0.5 * self.size[axis] as f64;
            cell = cell * self.size[axis] + (at as usize).min(self.size[axis] - 1);
        }
        near * self.values[cell] + (1.0 - near) * pull
    }
}
