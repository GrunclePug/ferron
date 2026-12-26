//! A matter wave on the CPU with `f64`: the simple version that the one on the GPU has to agree
//! with. It also works without a graphics card.

use super::splitting::Op;
use super::{Totals, WaveError, WaveSettings};
use crate::Complex;
use crate::fourier::{Fourier, each_line, wave_number};

/// One particle on a grid, on the CPU.
#[derive(Clone, Debug)]
pub struct PlainWave {
    settings: WaveSettings,
    /// The amplitude in each cell. The sum of all squares times the volume of a cell is the chance
    /// that the particle is there.
    field: Vec<Complex>,
    potential: Vec<f64>,
    /// The square of the slope of the potential.
    slope: Vec<f64>,
    loss: Vec<f64>,
    caught: Vec<f64>,
    fourier: [Fourier; 3],
    steps: u64,
}

impl PlainWave {
    /// A particle with this amplitude in each cell. The amplitudes are scaled so that it is there
    /// for sure.
    ///
    /// # Errors
    ///
    /// If a setting makes no sense, or the lists don't fit to the grid.
    pub fn new(
        settings: WaveSettings,
        field: Vec<Complex>,
        potential: Vec<f64>,
    ) -> Result<Self, WaveError> {
        settings.check()?;
        settings.check_cells(field.len())?;
        settings.check_cells(potential.len())?;
        let total: f64 = field.iter().map(|value| value.power()).sum();
        let by = 1.0 / libm::sqrt(total * settings.volume());
        let loss = settings.sample(|place| settings.loss(place));
        Ok(Self {
            field: field.into_iter().map(|value| value * by).collect(),
            slope: slopes(&settings, &potential),
            caught: vec![0.0; potential.len()],
            fourier: settings.size.map(|long| Fourier::new(long as usize)),
            loss,
            potential,
            settings,
            steps: 0,
        })
    }

    /// The settings.
    pub fn settings(&self) -> &WaveSettings {
        &self.settings
    }

    /// The amplitude in each cell.
    pub fn field(&self) -> &[Complex] {
        &self.field
    }

    /// The chance for each cell that the particle was taken in there, by its volume.
    pub fn caught(&self) -> &[f64] {
        &self.caught
    }

    /// Time that has passed.
    pub fn time(&self) -> f64 {
        self.steps as f64 * self.settings.time_step
    }

    /// Go on by some steps.
    pub fn step(&mut self, steps: u32) {
        let ops = self.settings.splitting.ops();
        for _ in 0..steps {
            for op in &ops {
                match *op {
                    Op::Kick { share, slope } => self.kick(share, slope),
                    Op::Move(share) => self.shift(share),
                }
            }
        }
        self.steps += u64::from(steps);
    }

    fn kick(&mut self, share: f64, slope: f64) {
        let time = share * self.settings.time_step;
        let correct = slope * self.settings.time_step * self.settings.time_step;
        let correct = correct / self.settings.mass;
        for (i, value) in self.field.iter_mut().enumerate() {
            let energy = self.potential[i] - correct * self.slope[i];
            let keep = libm::exp(-self.loss[i] * time);
            // In a step back in time nothing comes out of the strips again.
            let keep = keep.min(1.0);
            self.caught[i] += value.power() * (1.0 - keep);
            *value = *value * Complex::turned(libm::sqrt(keep), -energy * time);
        }
    }

    fn shift(&mut self, share: f64) {
        if self.settings.magnet.is_off() {
            for axis in 0..3 {
                self.shift_along(axis, share);
            }
        } else {
            // With a field it matters which axis comes first, so half of them go backwards.
            let last = self.settings.axes() - 1;
            for axis in 0..last {
                self.shift_along(axis, 0.5 * share);
            }
            self.shift_along(last, share);
            for axis in (0..last).rev() {
                self.shift_along(axis, 0.5 * share);
            }
        }
    }

    fn shift_along(&mut self, axis: usize, share: f64) {
        let settings = &self.settings;
        let size = settings.size.map(|n| n as usize);
        let long = size[axis];
        if long == 1 {
            return;
        }
        let time = share * settings.time_step;
        let turns: Vec<Complex> = (0..long)
            .map(|k| {
                let wave = wave_number(k, long, settings.spacing);
                Complex::turned(1.0, -wave * wave / (2.0 * settings.mass) * time)
            })
            .collect();
        let magnet = &settings.magnet;
        let fourier = &self.fourier[axis];
        each_line(&mut self.field, size, axis, |first, apart, line| {
            let angle = |i: usize| magnet.angle(axis, settings.place(first + i * apart));
            if !magnet.is_off() {
                for (i, value) in line.iter_mut().enumerate() {
                    *value = *value * Complex::turned(1.0, -angle(i));
                }
            }
            fourier.there(line);
            for (value, turn) in line.iter_mut().zip(&turns) {
                *value = *value * *turn;
            }
            fourier.back(line);
            if !magnet.is_off() {
                for (i, value) in line.iter_mut().enumerate() {
                    *value = *value * Complex::turned(1.0, angle(i));
                }
            }
        });
    }

    /// What is known about the particle all together.
    pub fn totals(&self) -> Totals {
        let settings = &self.settings;
        let volume = settings.volume();
        let mut totals = Totals {
            caught: self.caught.iter().sum::<f64>() * volume,
            ..Totals::default()
        };
        let mut squares = [0.0; 3];
        for (i, value) in self.field.iter().enumerate() {
            let chance = value.power() * volume;
            let place = settings.place(i);
            totals.norm += chance;
            totals.potential += chance * self.potential[i];
            for axis in 0..3 {
                totals.position[axis] += chance * place[axis];
                squares[axis] += chance * place[axis] * place[axis];
            }
        }
        let size = settings.size.map(|n| n as usize);
        for axis in (0..3).filter(|axis| size[*axis] > 1) {
            let long = size[axis];
            let mut field = self.field.clone();
            let mut sums = [0.0; 2];
            each_line(&mut field, size, axis, |first, apart, line| {
                for (i, value) in line.iter_mut().enumerate() {
                    let angle = settings
                        .magnet
                        .angle(axis, settings.place(first + i * apart));
                    *value = *value * Complex::turned(1.0, -angle);
                }
                self.fourier[axis].there(line);
                for (k, value) in line.iter().enumerate() {
                    let wave = wave_number(k, long, settings.spacing);
                    let chance = value.power() * volume / long as f64;
                    // The shortest wave goes both ways.
                    if 2 * k != long {
                        sums[0] += chance * wave;
                    }
                    sums[1] += chance * wave * wave / (2.0 * settings.mass);
                }
            });
            totals.momentum[axis] = sums[0];
            totals.kinetic += sums[1];
        }
        finish(&mut totals, squares);
        totals
    }
}

/// Turn sums into means of a particle that is there.
pub(super) fn finish(totals: &mut Totals, squares: [f64; 3]) {
    let norm = totals.norm.max(f64::MIN_POSITIVE);
    totals.kinetic /= norm;
    totals.potential /= norm;
    for (axis, square) in squares.into_iter().enumerate() {
        totals.position[axis] /= norm;
        totals.momentum[axis] /= norm;
        let mean = totals.position[axis];
        totals.spread[axis] = libm::sqrt((square / norm - mean * mean).max(0.0));
    }
}

/// The square of the slope of a potential, from neighbours up to four cells away.
pub(super) fn slopes(settings: &WaveSettings, potential: &[f64]) -> Vec<f64> {
    const WEIGHTS: [f64; 4] = [4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0];
    let size = settings.size.map(|n| n as usize);
    let mut squares = vec![0.0; potential.len()];
    let mut apart = 1;
    for long in size {
        if long > 1 {
            for (cell, square) in squares.iter_mut().enumerate() {
                let i = cell / apart % long;
                let at = |step: usize| potential[cell - i * apart + (i + step) % long * apart];
                let slope: f64 = WEIGHTS
                    .iter()
                    .enumerate()
                    .map(|(near, by)| {
                        let step = (near + 1) % long;
                        by * (at(step) - at(long - step))
                    })
                    .sum();
                let slope = slope / settings.spacing;
                *square += slope * slope;
            }
        }
        apart *= long;
    }
    squares
}
