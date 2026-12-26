//! Stars that one can tell apart.

use glam::Vec3;

use super::night::square;
use crate::{Bands, Sky};

/// Light in lux of a star with a magnitude of 0.
const LUX: f32 = 2.54e-6;
/// The largest radius in radians over which the light of a star is spread in a picture: 0.3°. For wider rays,
/// stars are a faint glow.
pub(crate) const REACH: f32 = 0.0053;
/// Cells on each side of the square of the sky that say which stars are close.
pub(crate) const CELLS: usize = 64;

/// A star for the night.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Star {
    /// Where it is among the stars: the north pole of the sky is at +Z, and the spring point at +X.
    pub towards: Vec3,
    /// How bright it is (V). The brightest one has -1.46, and an eye in the dark sees them down to 6.
    pub magnitude: f32,
    /// Its colour (B-V), from -0.3 for a blue one to 2 for a red one. The Sun has 0.65.
    pub redness: f32,
}

impl Star {
    /// The 1,630 stars down to a magnitude of 5. [`Air`](crate::Air) has them from the start.
    pub fn brightest() -> Vec<Self> {
        include_str!("../../data/stars.txt")
            .lines()
            .filter_map(|line| {
                let mut numbers = line.split(' ').map_while(|word| word.parse::<f32>().ok());
                let mut next = || numbers.next();
                let (right, up) = (next()? * 1e-3, next()? * 1e-3);
                let (up, flat) = libm::sincosf(up.to_radians());
                let (sin, cos) = libm::sincosf(right.to_radians());
                Some(Self {
                    towards: Vec3::new(flat * cos, flat * sin, up),
                    magnitude: next()? * 1e-2,
                    redness: next()? * 1e-2,
                })
            })
            .collect()
    }

    /// Its light in lux above the air.
    fn lux(&self) -> f32 {
        LUX * libm::powf(10.0, -0.4 * self.magnitude)
    }

    /// Its colour as that of something hot (Ballesteros 2012).
    fn light(&self) -> Bands {
        let at = 0.92 * f64::from(self.redness.clamp(-0.4, 3.0));
        Bands::of_heat(4600.0 * (1.0 / (at + 1.7) + 1.0 / (at + 0.62))) * self.lux()
    }
}

/// All stars, sorted by where they are.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Points {
    /// For each cell, where its stars begin and how many there are.
    pub cells: Vec<[u32; 2]>,
    /// Stars that are in a cell, or so close that some of their light is.
    pub stars: Vec<(Vec3, Bands)>,
    /// Luminance of a cell with the light of its stars all over it.
    pub glow: Vec<f32>,
}

/// The cell of a direction among the stars.
pub(crate) fn cell(towards: Vec3) -> usize {
    let at = square(Vec3::new(towards.x, towards.z, towards.y));
    let [x, y] = at.map(|x| ((x * CELLS as f32) as usize).min(CELLS - 1));
    y * CELLS + x
}

impl Points {
    pub fn new(stars: &[Star]) -> Self {
        let mut lists = vec![Vec::new(); CELLS * CELLS];
        let mut glow = vec![0.0; CELLS * CELLS];
        let wide = 4.0 * std::f32::consts::PI / (CELLS * CELLS) as f32;
        for star in stars {
            let towards = star.towards.normalize_or(Vec3::Z);
            let light = star.light();
            glow[cell(towards)] += light.luminance() / wide;
            let (x, y) = towards.any_orthonormal_pair();
            let mut there = vec![cell(towards)];
            for i in 0..24 {
                let (sin, cos) = libm::sincosf(i as f32 / 24.0 * std::f32::consts::TAU);
                there.push(cell(
                    (towards + (x * cos + y * sin) * (1.05 * REACH)).normalize(),
                ));
            }
            there.sort_unstable();
            there.dedup();
            for cell in there {
                lists[cell].push((towards, light));
            }
        }
        let mut first = 0;
        let cells = lists
            .iter()
            .map(|list| {
                let start = first;
                first += list.len() as u32;
                [start, list.len() as u32]
            })
            .collect();
        Self {
            cells,
            stars: lists.concat(),
            glow,
        }
    }

    /// Luminance in one direction among the stars, with the light of each star spread over a radius.
    pub fn at(&self, towards: Vec3, radius: f32) -> Bands {
        let [first, count] = self.cells[cell(towards)];
        let mut sum = Bands::NONE;
        for (star, light) in &self.stars[first as usize..][..count as usize] {
            sum += *light * spot(towards.cross(*star).length_squared(), radius);
        }
        sum
    }
}

/// How much of the light of a star falls into each steradian, at the square of a small angle from it.
fn spot(off: f32, radius: f32) -> f32 {
    let square = radius * radius;
    2.0 / (std::f32::consts::PI * square) * (1.0 - off / square).max(0.0)
}

/// The middle of a cell among the stars.
pub(crate) fn middle(cell: usize) -> Vec3 {
    let place = |i: usize| (i as f32 + 0.5) / CELLS as f32;
    let up = Sky::direction(place(cell % CELLS), place(cell / CELLS));
    Vec3::new(up.x, up.z, up.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All light of a star is there, also over the edge of its cell.
    #[test]
    fn stars_keep_their_light() {
        let stars = Star::brightest();
        assert_eq!(stars.len(), 1630);
        assert!((stars[0].magnitude + 1.46).abs() < 1e-5);
        let points = Points::new(&stars);
        let mut worst = 0.0_f32;
        for star in stars.iter().step_by(37) {
            let alone = Points::new(&[*star]);
            let (x, y) = star.towards.any_orthonormal_pair();
            let radius = 0.004;
            let (count, wide) = (64, 2.2 * radius);
            let mut sum = 0.0;
            for i in 0..count * count {
                let place = |i: i32| ((i as f32 + 0.5) / count as f32 - 0.5) * wide;
                let towards = star.towards + x * place(i % count) + y * place(i / count);
                sum += alone.at(towards.normalize(), radius).luminance();
            }
            sum *= (wide / count as f32) * (wide / count as f32);
            worst = worst.max((sum / star.lux() - 1.0).abs());
        }
        let most = points.cells.iter().map(|cell| cell[1]).max();
        println!(
            "{worst} off, {} rows, at most {most:?} in a cell",
            points.stars.len()
        );
        assert!(worst < 0.01);
        let mean = points.glow.iter().sum::<f32>() / points.glow.len() as f32;
        let sum = stars.iter().map(Star::lux).sum::<f32>() / (4.0 * std::f32::consts::PI);
        assert!((mean / sum - 1.0).abs() < 1e-3);
    }
}
