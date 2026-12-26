//! The sky seen from one height, in tables that a game can mix for any place of the Sun.

use std::f64::consts::PI;
use std::num::NonZero;

use super::face::Shape;
use super::gases::{Columns, GROUND, Gases, KINDS};
use super::haze::Glow;
use super::orders::{Field, Ray, Towards, share};
use super::waves::{Nodes, Waves};

/// Heights of the Sun in degrees for which the sky is known.
const SUNS: [f64; 38] = [
    -18.0, -17.0, -16.0, -15.0, -14.0, -13.0, -12.0, -11.0, -10.0, -9.0, -8.0, -7.0, -6.0, -5.0,
    -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0,
    30.0, 37.0, 45.0, 55.0, 65.0, 75.0, 90.0,
];
/// Directions above and below the horizon, close together near it, and around, close together near the Sun.
const ABOVE: usize = 32;
const BELOW: usize = 10;
const UPS: usize = ABOVE + BELOW;
const AROUND: usize = 24;

/// Light in four bands: what haze scatters once, over how much it scatters there at 550 nm, and all the rest.
type Parts = [f32; 8];

/// The sky from one height for every height of the Sun.
#[derive(Clone, Debug)]
pub(crate) struct Dome {
    pub height: f64,
    /// By how much the horizon is below the flat one, in radians.
    pub dip: f32,
    /// Logarithms of how bright the whole sky is.
    bright: Vec<f32>,
    table: Vec<Vec<Parts>>,
}

/// The sky for one height of the Sun.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Mixed {
    pub table: Vec<Parts>,
}

/// Between which rows of the tables an angle over the horizon in radians is, and how far it is from the first
/// to the second.
pub(crate) fn row_of(over: f32, dip: f32) -> (usize, f32) {
    let half = std::f32::consts::FRAC_PI_2;
    let (first, count, part) = if over >= 0.0 {
        (0, ABOVE, over / (half + dip))
    } else {
        (ABOVE, BELOW, -over / (half - dip))
    };
    let at = (part.clamp(0.0, 1.0).sqrt() * (count - 1) as f32).min(count as f32 - 1.001);
    (first + at as usize, at.fract())
}

impl Dome {
    pub fn new(
        gases: &Gases,
        columns: &Columns,
        field: &Field,
        ground: &Waves,
        height: f64,
        threads: NonZero<usize>,
    ) -> Self {
        let dip = libm::acos(GROUND / (GROUND + height));
        let rows = share(threads, UPS, |i| {
            // The first directions of both halves are as close to the horizon as can be told apart.
            let over = if i < ABOVE {
                let part = i as f64 / (ABOVE - 1) as f64;
                ((PI / 2.0 + dip) * part * part).max(1e-6)
            } else {
                let part = (i - ABOVE) as f64 / (BELOW - 1) as f64;
                -((PI / 2.0 - dip) * part * part).max(1e-6)
            };
            let up = libm::sin(over - dip);
            let ray = Ray::new(gases, height, up, 0.1, super::gases::ORDER);
            let suns: Vec<Towards> = SUNS
                .iter()
                .flat_map(|sun| (0..AROUND).map(move |around| (*sun, around)))
                .map(|(sun, around)| {
                    let part = around as f64 / (AROUND - 1) as f64;
                    Towards::new(up, libm::sin(sun.to_radians()), libm::cos(PI * part * part))
                })
                .collect();
            let found = field.look(gases, columns, ground, &ray, height, &suns);
            found
                .iter()
                .zip(&suns)
                .map(|([rest, haze], towards)| {
                    let by = gases.haze.glow_550.at(towards.with as f32);
                    let (rest, haze) = (gases.nodes.bands(rest), gases.nodes.bands(haze));
                    std::array::from_fn(|i| if i < 4 { rest[i] } else { haze[i - 4] / by })
                })
                .collect::<Vec<Parts>>()
        });
        let mut bright = Vec::new();
        let mut table = Vec::new();
        for sun in 0..SUNS.len() {
            let mut parts: Vec<Parts> = rows
                .iter()
                .flat_map(|row| row[sun * AROUND..][..AROUND].iter().copied())
                .collect();
            let mean = parts
                .iter()
                .map(|parts| parts[..4].iter().sum::<f32>())
                .sum::<f32>()
                / parts.len() as f32;
            let mean = mean.max(1e-12);
            for part in parts.iter_mut().flatten() {
                *part /= mean;
            }
            bright.push(libm::logf(mean));
            table.push(parts);
        }
        Self {
            height,
            dip: dip as f32,
            bright,
            table,
        }
    }

    /// The sky for the Sun at an angle over the flat horizon in radians, without the bending of light.
    pub fn mix(&self, sun: f32) -> Mixed {
        let degrees = f64::from(sun).to_degrees().clamp(SUNS[0], 90.0);
        let i = SUNS
            .partition_point(|at| *at <= degrees)
            .clamp(1, SUNS.len() - 1)
            - 1;
        let share = ((degrees - SUNS[i]) / (SUNS[i + 1] - SUNS[i])) as f32;
        let mut bright = self.bright[i] + (self.bright[i + 1] - self.bright[i]) * share;
        // Below the last one, it fades as fast as before that.
        let lower = (SUNS[0] - f64::from(sun).to_degrees()).max(0.0) as f32;
        bright -= lower * (self.bright[1] - self.bright[0]);
        let bright = libm::expf(bright);
        let (a, b) = (bright * (1.0 - share), bright * share);
        Mixed {
            table: self.table[i]
                .iter()
                .zip(&self.table[i + 1])
                .map(|(low, high)| std::array::from_fn(|i| low[i] * a + high[i] * b))
                .collect(),
        }
    }
}

impl Mixed {
    /// Light from some rows of the table with their weights, at an angle around from the Sun in radians: what
    /// haze scatters once for each steradian it would scatter into at 550 nm, and the rest.
    #[inline]
    pub fn at(&self, rows: &[(u32, f32)], around: f32) -> Parts {
        let at = ((around * std::f32::consts::FRAC_1_PI)
            .clamp(0.0, 1.0)
            .sqrt()
            * (AROUND - 1) as f32)
            .min(AROUND as f32 - 1.001);
        let (i, across) = (at as usize, at.fract());
        let mut sum = [0.0; 8];
        for (row, weight) in rows {
            let from = *row as usize * AROUND + i;
            let pair = &self.table[from..from + 2];
            let (first, second) = (weight * (1.0 - across), weight * across);
            for part in 0..8 {
                sum[part] += pair[0][part] * first + pair[1][part] * second;
            }
        }
        sum
    }
}

/// Angles from the first to the last at which light goes on from haze, spread over the size of a pixel.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spread {
    pub table: Vec<f32>,
}

const ANGLES: usize = 512;

impl Spread {
    /// `radius` is that of a pixel, in radians.
    pub fn new(glow: &Glow, radius: f64) -> Self {
        let table = (0..ANGLES)
            .map(|i| {
                let part = i as f64 / (ANGLES - 1) as f64;
                let (sin, cos) = libm::sincos(PI * part * part);
                // Rings of the pixel.
                let mut sum = 0.0;
                for ring in 0..8 {
                    let (out, down) = libm::sincos(radius * ((f64::from(ring) + 0.5) / 8.0).sqrt());
                    for turn in 0..12 {
                        let around = PI * (f64::from(turn) + 0.5) / 12.0;
                        sum += glow.at((cos * down + sin * out * libm::cos(around)) as f32);
                    }
                }
                sum / 96.0
            })
            .collect();
        Self { table }
    }

    #[inline]
    pub fn at(&self, cosine: f32) -> f32 {
        // The angle by a formula within 0.0001 (Abramowitz and Stegun 4.4.45).
        let x = cosine.abs().min(1.0);
        let root = (1.0 - x).sqrt();
        let angle = root * (1.570_728_8 + x * (-0.212_114_4 + x * (0.074_261 - x * 0.018_729_3)));
        let angle = if cosine < 0.0 {
            std::f32::consts::PI - angle
        } else {
            angle
        };
        let at = ((angle / std::f32::consts::PI).max(0.0).sqrt() * (ANGLES - 1) as f32)
            .min(ANGLES as f32 - 1.001);
        let i = at as usize;
        self.table[i] + (self.table[i + 1] - self.table[i]) * at.fract()
    }
}

/// The light of the Sun itself at one height, for each of its angles over the horizon.
#[derive(Clone, Debug)]
pub(crate) struct Beam {
    /// Bands in lux on a surface that faces it, and the angle in radians at which one sees it.
    table: Vec<([f32; 4], f32)>,
    /// How its disc looks then.
    shapes: Vec<Shape>,
    /// The angle where the table begins.
    first: f64,
}

const ANGLES_SUN: usize = 256;

impl Beam {
    pub fn new(gases: &Gases, columns: &Columns, height: f64) -> Self {
        // All of the spectrum, because little is left of blue and green at the horizon, and sixteen wavelengths
        // are too few to follow how fast that changes.
        let sets: Vec<(Nodes, [Waves; KINDS])> = (0..4)
            .map(|set| {
                let nodes = Nodes::new(std::array::from_fn(|i| {
                    390.0 + 22.0 * (i as f64 + (f64::from(set) - 1.5) / 4.0)
                }));
                let takes = gases.takes_at(&nodes);
                (nodes, takes)
            })
            .collect();
        let first = -libm::acos(GROUND / (GROUND + height)) - 1.3_f64.to_radians();
        let angle_of = |i: usize| {
            let part = i as f64 / (ANGLES_SUN - 1) as f64;
            first + (PI / 2.0 - first) * part * part
        };
        let shapes = (0..ANGLES_SUN)
            .map(|i| columns.disc_seen(gases, height, libm::sin(angle_of(i))))
            .collect();
        let table = (0..ANGLES_SUN)
            .map(|i| {
                let angle = angle_of(i);
                let up = libm::sin(angle);
                let mut bands = [0.0; 4];
                let mut seen_at = angle;
                for (nodes, takes) in &sets {
                    if let Some((light, seen)) = columns.sun_seen(takes, height, up) {
                        let found = nodes.bands(&light);
                        for band in 0..4 {
                            bands[band] += found[band] / sets.len() as f32;
                        }
                        seen_at = seen;
                    }
                }
                (bands, seen_at as f32)
            })
            .collect();
        Self {
            table,
            shapes,
            first,
        }
    }

    fn place(&self, angle: f32) -> (usize, f32) {
        let part = ((f64::from(angle) - self.first) / (PI / 2.0 - self.first)).clamp(0.0, 1.0);
        let at = (part.sqrt() * (ANGLES_SUN - 1) as f64).min(ANGLES_SUN as f64 - 1.001);
        (at as usize, at.fract() as f32)
    }

    /// How the disc of the Sun looks at an angle.
    pub fn shape(&self, angle: f32) -> Shape {
        let (i, share) = self.place(angle);
        self.shapes[i].mix(self.shapes[i + 1], share)
    }

    /// Light on a surface that faces the Sun, and at which angle one sees it.
    pub fn at(&self, angle: f32) -> ([f32; 4], f32) {
        let (i, share) = self.place(angle);
        let (a, b) = (&self.table[i], &self.table[i + 1]);
        let mix = |a: f32, b: f32| a + (b - a) * share;
        (std::array::from_fn(|i| mix(a.0[i], b.0[i])), mix(a.1, b.1))
    }
}
