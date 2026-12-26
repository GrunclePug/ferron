//! What both versions of a matter wave share: the one on the CPU and the one on the GPU.
//!
//! Planck's constant divided by `2 pi` is 1, and so is the charge. With the mass of the electron as
//! 1 as well, lengths are in Bohr's radii (0.0529 nm), energies in hartrees (27.2 eV), and times in
//! units of 0.0242 femtoseconds.

#[cfg(feature = "gpu")]
pub(crate) mod gpu;
mod magnet;
mod nucleus;
mod plain;
mod splitting;

use thiserror::Error;

use crate::Complex;
use crate::fourier::{Fourier, each_line, wave_number};

#[cfg(feature = "gpu")]
pub use gpu::{Drive, Touch, Wave};
pub use magnet::{Gauge, Magnet, Tube};
pub use nucleus::{lowest_energy, nuclei};
pub use plain::PlainWave;
pub use splitting::Splitting;

/// Why a wave can't be followed.
#[derive(Debug, Error)]
pub enum WaveError {
    /// A setting is out of range.
    #[error("{name} is {value}, but has to be {range}")]
    Setting {
        /// Which one.
        name: &'static str,
        /// What it is.
        value: f64,
        /// What it can be.
        range: &'static str,
    },
    /// The number of cells along an axis doesn't work.
    #[error("axis {axis} has {cells} cells, but needs a power of two up to {most}")]
    Size {
        /// Which axis, counted from 0.
        axis: usize,
        /// How many cells it has.
        cells: u32,
        /// The most it can have.
        most: u32,
    },
    /// A list has another length than the grid.
    #[error("there are {given} values for {cells} cells")]
    Cells {
        /// How many values there are.
        given: usize,
        /// How many there have to be.
        cells: usize,
    },
    /// This way to split a step doesn't work with a magnet.
    #[error("with a magnet, a step has to be split by Strang or Yoshida")]
    Splitting,
    /// The device doesn't work, or isn't enough.
    #[cfg(feature = "gpu")]
    #[error(transparent)]
    Gpu(#[from] ferron_gpu::GpuError),
}

/// Everything about a particle except where it is.
#[derive(Clone, Debug, PartialEq)]
pub struct WaveSettings {
    /// Cells along x, y and z: powers of two up to 2048. With one along z the world is flat, and
    /// with one along y as well it is a line.
    pub size: [u32; 3],
    /// How wide a cell is. The middle of the grid is at 0.
    pub spacing: f64,
    /// The mass of the particle.
    pub mass: f64,
    /// How much time a step takes.
    pub time_step: f64,
    /// How a step is put together.
    pub splitting: Splitting,
    /// How wide the strips at both ends of each axis are that take in the wave. With 0 the other
    /// end follows.
    pub margins: [[f64; 2]; 3],
    /// Magnetic fields.
    pub magnet: Magnet,
}

/// The longest line of cells.
pub const LONGEST: u32 = 2048;

impl WaveSettings {
    /// An electron on a grid whose ends follow each other, in units of atoms.
    pub fn new(size: [u32; 3], spacing: f64) -> Self {
        Self {
            size,
            spacing,
            mass: 1.0,
            time_step: 0.5 * spacing * spacing,
            splitting: Splitting::Strang,
            margins: [[0.0; 2]; 3],
            magnet: Magnet::default(),
        }
    }

    /// How many cells there are.
    pub fn cells(&self) -> usize {
        self.size.iter().map(|n| *n as usize).product()
    }

    /// How many axes have more than one cell.
    pub fn axes(&self) -> usize {
        self.size.iter().filter(|n| **n > 1).count()
    }

    /// Where the middle of a cell is.
    pub fn place(&self, cell: usize) -> [f64; 3] {
        let [wide, high, _] = self.size.map(|n| n as usize);
        let at = [cell % wide, cell / wide % high, cell / wide / high];
        std::array::from_fn(|axis| self.along(axis, at[axis]))
    }

    /// Where the middle of a cell is along one axis. An axis with one cell is at 0.
    pub fn along(&self, axis: usize, cell: usize) -> f64 {
        (cell as f64 + 0.5 - 0.5 * f64::from(self.size[axis])) * self.spacing
    }

    /// A value for each cell, from where it is.
    pub fn sample<T>(&self, value: impl Fn([f64; 3]) -> T) -> Vec<T> {
        (0..self.cells()).map(|i| value(self.place(i))).collect()
    }

    /// The chance for each momentum of a wave that has one value for each cell. They add up to the
    /// chance to be on the grid, and [`WaveSettings::momentum`] says which one a number is for.
    ///
    /// # Panics
    ///
    /// If there isn't a value for each cell.
    pub fn momenta(&self, field: &[Complex]) -> Vec<f64> {
        assert_eq!(field.len(), self.cells(), "a value for each cell");
        let size = self.size.map(|n| n as usize);
        let mut waves = field.to_vec();
        for (axis, long) in size.into_iter().enumerate() {
            let fourier = Fourier::new(long);
            each_line(&mut waves, size, axis, |_, _, line| fourier.there(line));
        }
        let by = self.volume() / self.cells() as f64;
        waves.iter().map(|value| value.power() * by).collect()
    }

    /// The momentum that a number of [`WaveSettings::momenta`] is for.
    pub fn momentum(&self, number: usize) -> [f64; 3] {
        let [wide, high, _] = self.size.map(|n| n as usize);
        let at = [number % wide, number / wide % high, number / wide / high];
        std::array::from_fn(|axis| wave_number(at[axis], self.size[axis] as usize, self.spacing))
    }

    /// How large a cell is: a length, an area or a volume.
    pub fn volume(&self) -> f64 {
        (0..self.axes()).fold(1.0, |all, _| all * self.spacing)
    }

    /// The energy of the shortest wave along one axis. Steps longer than about 3 divided by the sum
    /// for all axes can turn the shortest waves by half a turn, which makes them grow with some
    /// potentials.
    pub fn highest_energy(&self) -> f64 {
        let most = std::f64::consts::PI / self.spacing;
        most * most / (2.0 * self.mass)
    }

    /// How fast the strips at the ends take in the chance to be there.
    ///
    /// This is the profile of Manolopoulos (2002), which lets nothing through, and sends back less
    /// than 1% of waves with more than about 6.6 radians in the strip.
    pub fn loss(&self, place: [f64; 3]) -> f64 {
        const C: f64 = 2.622_06;
        const DELTA: f64 = 0.2;
        let mut loss = 0.0;
        for axis in (0..3).filter(|axis| self.size[*axis] > 1) {
            let end = 0.5 * f64::from(self.size[axis]) * self.spacing;
            for (side, margin) in self.margins[axis].into_iter().enumerate() {
                if margin <= 0.0 {
                    continue;
                }
                let to_end = if side == 0 {
                    end + place[axis]
                } else {
                    end - place[axis]
                };
                let deep = margin - to_end;
                if deep <= 0.0 {
                    continue;
                }
                let slowest = C / (2.0 * DELTA * margin);
                let energy = slowest * slowest / (2.0 * self.mass);
                let x = C * (deep / margin).min(1.0);
                let away = (C - x).max(0.02 * C);
                let shape = 4.0 / (away * away) + 4.0 / ((C + x) * (C + x)) - 8.0 / (C * C);
                loss += 2.0 * energy * shape.max(0.0);
            }
        }
        loss
    }

    pub(crate) fn check(&self) -> Result<(), WaveError> {
        for (name, value) in [
            ("the width of a cell", self.spacing),
            ("the mass", self.mass),
            ("the time step", self.time_step),
        ] {
            if !(value.is_finite() && value > 0.0) {
                let range = "a number above 0";
                return Err(WaveError::Setting { name, value, range });
            }
        }
        for (axis, &cells) in self.size.iter().enumerate() {
            let most = LONGEST;
            if !cells.is_power_of_two() || cells > most {
                return Err(WaveError::Size { axis, cells, most });
            }
            let long = f64::from(cells) * self.spacing;
            let wide: f64 = self.margins[axis].iter().sum();
            if cells > 1 && !(wide >= 0.0 && wide <= long) {
                return Err(WaveError::Setting {
                    name: "the margin",
                    value: wide,
                    range: "at most as wide as the grid",
                });
            }
        }
        if !self.magnet.is_off() && !self.splitting.is_composed() {
            return Err(WaveError::Splitting);
        }
        Ok(())
    }

    pub(crate) fn check_cells(&self, given: usize) -> Result<(), WaveError> {
        let cells = self.cells();
        if given == cells {
            Ok(())
        } else {
            Err(WaveError::Cells { given, cells })
        }
    }
}

/// What is known about a particle all together.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    /// The chance that it is on the grid.
    pub norm: f64,
    /// The chance that a strip at the ends has taken it in.
    pub caught: f64,
    /// Where it is on average, if it is on the grid.
    pub position: [f64; 3],
    /// How far it is from there: one standard deviation.
    pub spread: [f64; 3],
    /// Its momentum on average, without what a magnetic field adds.
    pub momentum: [f64; 3],
    /// Its energy of motion.
    pub kinetic: f64,
    /// Its energy in the potential.
    pub potential: f64,
}
