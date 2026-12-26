//! The wave of one photon behind a plate with openings.
//!
//! Every wave is a sum of flat waves, and each of those goes on for ever. So the light behind a
//! plate follows from the light in its openings in one step, however far away: that is its angular
//! spectrum, and it is exact for light without polarisation.
//!
//! Lengths are in wavelengths, and times are in periods. Light goes along x. The plate is at x = 0.
//!
//! What is simpler here than in nature:
//!
//! * In an opening, the light is what came, and behind solid parts there is none. Close to the edge
//!   of a real plate, the fields of its metal or glass change that a little.
//! * Light has no polarisation. For openings of a few wavelengths and more, that hardly matters.
//! * The grid ends at the sides, and light that would leave it is taken away softly. With holes of
//!   four wavelengths in a grid that is 64 wide, amplitudes are off by 0.02 at most, and with half
//!   that width by 0.03.
//! * For a photon with a length, light that only skims along the plate is missing. That matters within
//!   two wavelengths behind it.

#[cfg(feature = "gpu")]
mod gpu;
mod screen;

use std::f64::consts::TAU;

use crate::Complex;
use crate::fourier::{Fourier, each_line, wave_number};
use crate::wave::{LONGEST, WaveError};

#[cfg(feature = "gpu")]
pub use gpu::Photon;
pub use screen::{Screen, visibility};

/// The space around a plate, and the light that comes.
#[derive(Clone, Debug, PartialEq)]
pub struct PhotonSettings {
    /// Cells along x, y and z: powers of two up to 2048. With one along z the world is flat.
    ///
    /// Light that leaves at the sides would come back in on the other side. It is left out as soon
    /// as it is half a grid away from where it came through the plate. So the grid should be twice as
    /// wide as what is looked at.
    pub size: [u32; 3],
    /// How wide a cell is, in wavelengths: at most a half.
    pub spacing: f64,
    /// How much room there is before the plate.
    pub before: f64,
    /// How long the photon is: one standard deviation of the chance along x. `None` for light of
    /// one colour, which is everywhere at once.
    pub length: Option<f64>,
    /// How far from the middle the beam has `exp(-1)` of its amplitude. It can be infinite.
    pub beam: f64,
    /// How well a mark on the photon says which part of the plate it came through: the overlap of
    /// both marks, from 1 for no mark at all to 0 for certainty.
    pub overlap: f64,
}

impl PhotonSettings {
    /// One long photon in a wide beam.
    pub fn new(size: [u32; 3], spacing: f64) -> Self {
        Self {
            size,
            spacing,
            before: 0.2 * f64::from(size[0]) * spacing,
            length: Some(3.0),
            beam: f64::INFINITY,
            overlap: 1.0,
        }
    }

    /// How many cells the plate has.
    pub fn plate_cells(&self) -> usize {
        self.size[1] as usize * self.size[2] as usize
    }

    /// Where the middle of a cell is along one axis.
    pub fn along(&self, axis: usize, cell: usize) -> f64 {
        let place = (cell as f64 + 0.5) * self.spacing;
        if axis == 0 {
            place - self.before
        } else {
            place - 0.5 * f64::from(self.size[axis]) * self.spacing
        }
    }

    /// How far light can go to the side before it is left out.
    fn reach(&self) -> f64 {
        let sides = self.size[1..].iter().filter(|cells| **cells > 1);
        0.5 * f64::from(sides.min().copied().unwrap_or(1)) * self.spacing
    }

    /// The values of a plate for each of its cells: how much light goes on through its first and
    /// through its second part at a place, as factors for the amplitude. Each is a mean over
    /// the cell, so that edges can lie anywhere.
    pub fn plate(&self, parts: impl Fn([f64; 2]) -> [Complex; 2]) -> Vec<[Complex; 2]> {
        const FINE: usize = 6;
        let [high, deep] = [self.size[1] as usize, self.size[2] as usize];
        let layers = if deep > 1 { FINE } else { 1 };
        let within =
            |fine: usize, of: usize| ((fine as f64 + 0.5) / of as f64 - 0.5) * self.spacing;
        let by = 1.0 / (FINE * layers) as f64;
        (0..high * deep)
            .map(|cell| {
                let y = self.along(1, cell % high);
                let z = if deep > 1 {
                    self.along(2, cell / high)
                } else {
                    0.0
                };
                let mut sum = [Complex::ZERO; 2];
                for i in 0..FINE {
                    for j in 0..layers {
                        let [a, b] = parts([y + within(i, FINE), z + within(j, layers)]);
                        sum[0] += a;
                        sum[1] += b;
                    }
                }
                sum.map(|part| part * by)
            })
            .collect()
    }

    /// The amplitude of the beam at a place of the plate.
    fn beam_at(&self, cell: usize) -> f64 {
        if self.beam.is_infinite() {
            return 1.0;
        }
        let high = self.size[1] as usize;
        let y = self.along(1, cell % high);
        let z = if self.size[2] > 1 {
            self.along(2, cell / high)
        } else {
            0.0
        };
        libm::exp(-(y * y + z * z) / (self.beam * self.beam))
    }

    pub(crate) fn check(&self) -> Result<(), WaveError> {
        for (axis, &cells) in self.size.iter().enumerate() {
            let most = LONGEST;
            let least = if axis < 2 { 2 } else { 1 };
            if !cells.is_power_of_two() || !(least..=most).contains(&cells) {
                return Err(WaveError::Size { axis, cells, most });
            }
        }
        let length = self.length.unwrap_or(1.0);
        for (name, value, ok, range) in [
            (
                "the width of a cell",
                self.spacing,
                self.spacing > 0.0 && self.spacing <= 0.5,
                "above 0, and at most half a wavelength",
            ),
            (
                "the length of the photon",
                length,
                length.is_finite() && length >= 1.0,
                "at least one wavelength",
            ),
            ("the beam", self.beam, self.beam > 0.0, "above 0"),
            (
                "the overlap",
                self.overlap,
                (0.0..=1.0).contains(&self.overlap),
                "from 0 to 1",
            ),
            (
                "the room before the plate",
                self.before,
                self.before >= 0.0 && self.before <= f64::from(self.size[0]) * self.spacing,
                "inside the grid",
            ),
        ] {
            if !ok {
                return Err(WaveError::Setting { name, value, range });
            }
        }
        Ok(())
    }
}

/// A plate with light on it, as a sum of flat waves.
#[derive(Clone, Debug)]
pub struct Plate {
    settings: PhotonSettings,
    /// For each of three layers and each cell of the plate, how strong a flat wave is: the light
    /// that comes, and both parts behind the plate that can't interfere with each other.
    waves: [Vec<Complex>; 3],
    fourier: [Fourier; 2],
}

/// How fast flat waves are left out when they are too far to the side, as parts of the way.
const SOFT: f64 = 0.4;

impl Plate {
    /// Light on a plate. `parts` is what [`PhotonSettings::plate`] returns.
    ///
    /// # Errors
    ///
    /// If a setting makes no sense, or there isn't a value for each cell.
    pub fn new(settings: PhotonSettings, parts: &[[Complex; 2]]) -> Result<Self, WaveError> {
        settings.check()?;
        let cells = settings.plate_cells();
        if parts.len() != cells {
            let given = parts.len();
            return Err(WaveError::Cells { given, cells });
        }
        let fourier = [1, 2].map(|axis| Fourier::new(settings.size[axis] as usize));
        // Marks aren't quite different: what they share can still interfere.
        let same = settings.overlap;
        let other = libm::sqrt(1.0 - same * same);
        let layer = |value: &dyn Fn([Complex; 2]) -> Complex| -> Vec<Complex> {
            let values = parts.iter().enumerate();
            values
                .map(|(cell, parts)| value(*parts) * settings.beam_at(cell))
                .collect()
        };
        let mut waves = [
            layer(&|_| Complex::ONE),
            layer(&|[a, b]| a + b * same),
            layer(&|[_, b]| b * other),
        ];
        for layer in &mut waves {
            both_ways(layer, &settings, &fourier, true);
        }
        Ok(Self {
            settings,
            waves,
            fourier,
        })
    }

    /// The settings.
    pub fn settings(&self) -> &PhotonSettings {
        &self.settings
    }

    /// How fast a flat wave turns along y and z, in radians for each wavelength.
    fn sideways(&self, cell: usize) -> f64 {
        let high = self.settings.size[1] as usize;
        let [y, z] = [cell % high, cell / high];
        let a = wave_number(y, high, self.settings.spacing);
        let b = wave_number(z, self.settings.size[2] as usize, self.settings.spacing);
        libm::hypot(a, b)
    }

    /// The light of one colour in a plane at `x` behind the plate, and its slope along x, for one
    /// of three layers: what comes, and both parts behind the plate. `colour` is the frequency
    /// by that of the photon.
    pub fn slice(&self, layer: usize, x: f64, colour: f64) -> [Vec<Complex>; 2] {
        let whole = TAU * colour;
        let reach = self.settings.reach();
        let mut field = self.waves[layer].clone();
        let mut slope = field.clone();
        for cell in 0..field.len() {
            let sideways = self.sideways(cell);
            let square = whole * whole - sideways * sideways;
            let (turn, along) = if square > 0.0 {
                let along = libm::sqrt(square);
                let keep = kept(sideways / along * x.abs(), reach);
                let turn = Complex::turned(keep, along * x);
                (turn, Complex::new(0.0, along))
            } else {
                // These fade within a few wavelengths.
                let fade = libm::sqrt(-square);
                (Complex::from(libm::exp(-fade * x.abs())), (-fade).into())
            };
            field[cell] = field[cell] * turn;
            slope[cell] = field[cell] * along;
        }
        both_ways(&mut field, &self.settings, &self.fourier, false);
        both_ways(&mut slope, &self.settings, &self.fourier, false);
        [field, slope]
    }

    /// How much light of one colour goes through each cell of a plane at `x` behind the plate, by
    /// how much comes where the beam is strongest.
    pub fn flow(&self, x: f64, colour: f64) -> Vec<f64> {
        let mut flow = vec![0.0; self.settings.plate_cells()];
        for layer in 1..3 {
            let [field, slope] = self.slice(layer, x, colour);
            for ((sum, value), slope) in flow.iter_mut().zip(&field).zip(&slope) {
                *sum += (value.conj() * *slope).im / (TAU * colour);
            }
        }
        flow
    }

    /// The colours of the photon with how much of it has each: frequencies by the mean one.
    pub fn colours(&self) -> Vec<[f64; 2]> {
        let Some(length) = self.settings.length else {
            return vec![[1.0, 1.0]];
        };
        // The chance for a frequency is a bell curve.
        let wide = 1.0 / (2.0 * TAU * length);
        let weights = (-8..=8).map(|step| {
            let off = f64::from(step) * 0.5;
            [1.0 + off * wide, libm::exp(-0.5 * off * off)]
        });
        let total: f64 = weights.clone().map(|[_, weight]| weight).sum();
        weights
            .map(|[colour, weight]| [colour, weight / total])
            .collect()
    }

    /// How much of the photon goes on behind the plate, by what comes.
    pub fn passes(&self) -> f64 {
        let power = |layer: usize| -> f64 {
            let waves = self.waves[layer].iter().enumerate();
            waves
                .map(|(cell, value)| {
                    let square = 1.0 - (self.sideways(cell) / TAU) * (self.sideways(cell) / TAU);
                    value.power() * libm::sqrt(square.max(0.0))
                })
                .sum()
        };
        (power(1) + power(2)) / power(0)
    }

    /// Lines along which the photon goes on average if its direction is measured softly at each
    /// place (Kocsis and others, 2011), for a flat world. Each has a point for each of `places`,
    /// and between two lines there is always the same chance.
    ///
    /// Nobody can say that a single photon takes one of them.
    pub fn mean_paths(&self, places: &[f64], count: usize) -> Vec<Vec<[f64; 2]>> {
        let mut paths = vec![Vec::with_capacity(places.len()); count];
        for &x in places {
            let flow = self.flow(x, 1.0);
            // The chance to go through below each cell. Lines can't cross, so each stays at its
            // own share.
            let total: f64 = flow.iter().map(|part| part.max(0.0)).sum();
            let mut below = 0.0;
            let mut next = 0;
            for (cell, part) in flow.iter().enumerate() {
                let part = part.max(0.0) / total;
                while next < count {
                    let share = (next as f64 + 0.5) / count as f64;
                    if share > below + part {
                        break;
                    }
                    let within = (share - below) / part - 0.5;
                    let y = self.settings.along(1, cell) + within * self.settings.spacing;
                    paths[next].push([x, y]);
                    next += 1;
                }
                below += part;
            }
        }
        paths
    }
}

/// How much of a flat wave still counts when it is this far to the side.
fn kept(aside: f64, reach: f64) -> f64 {
    let t = ((1.0 + SOFT) * reach - aside) / (2.0 * SOFT * reach);
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The transform of a plane along y and z, or the way back.
fn both_ways(
    plane: &mut [Complex],
    settings: &PhotonSettings,
    fourier: &[Fourier; 2],
    there: bool,
) {
    let size = [settings.size[1] as usize, settings.size[2] as usize, 1];
    for (axis, fourier) in fourier.iter().enumerate() {
        each_line(plane, size, axis, |_, _, line| {
            if there {
                fourier.there(line);
            } else {
                fourier.back(line);
            }
        });
    }
}
