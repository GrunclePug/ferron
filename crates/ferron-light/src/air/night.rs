//! Faint light that is always there, and that one sees when the Sun is far below the horizon: the air's own
//! glow, dust between the planets, and stars too small to tell apart.

use glam::{Mat3, Vec3};

use super::stars::{self, CELLS, Points, Star};

/// Luminance in cd/m² of a sky with a magnitude of 0 in each square arcsecond. (A star of magnitude 0 gives
/// 2.54e-6 lux.)
const OF_MAGNITUDE: f64 = 1.08e5;

/// How bright the glow of the air is straight up, dust, and stars, in cd/m², as a mean over a year at 40° north
/// (Masana and others 2021, table 4, with their radiance for a magnitude of 0).
pub(crate) const OWN: f64 = 165e-9 / 143.17 * OF_MAGNITUDE;
const STARS: f64 = 85e-9 / 143.17 * OF_MAGNITUDE;

/// Magnitudes in each square arcsecond of the light from dust, by the angle from the Sun along the ecliptic in
/// steps of 15° from 0° to 180°, and by that away from the ecliptic in steps of 15° (Leinert and others 1998, as
/// in the handbook of the STIS instrument, table 6.2). It doesn't list directions close to the Sun, where
/// twilight is much brighter: those are guesses that go on evenly.
const DUST: [[f32; 7]; 13] = [
    [16.0, 19.0, 21.0, 22.0, 22.5, 23.0, 23.2],
    [17.9, 19.6, 21.2, 22.1, 22.5, 23.0, 23.2],
    [19.6, 20.6, 21.6, 22.2, 22.7, 23.0, 23.2],
    [20.6, 21.3, 22.0, 22.4, 22.8, 23.1, 23.2],
    [21.2, 21.8, 22.3, 22.6, 23.0, 23.1, 23.2],
    [21.6, 22.1, 22.5, 22.8, 23.0, 23.2, 23.2],
    [21.9, 22.2, 22.6, 22.9, 23.1, 23.2, 23.2],
    [22.1, 22.4, 22.8, 23.0, 23.2, 23.2, 23.2],
    [22.3, 22.5, 22.8, 23.1, 23.2, 23.3, 23.2],
    [22.4, 22.5, 22.8, 23.1, 23.2, 23.3, 23.2],
    [22.3, 22.5, 22.8, 23.0, 23.2, 23.3, 23.2],
    [22.2, 22.4, 22.7, 22.9, 23.2, 23.3, 23.2],
    [22.0, 22.3, 22.6, 22.9, 23.1, 23.3, 23.2],
];

/// The pole of the ecliptic, the way of the Earth around the Sun.
pub(crate) const POLE: Vec3 = Vec3::new(0.0, -0.397_777, 0.917_482);

/// Light from beyond the air.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Beyond {
    /// Luminance of stars in cd/m² for each cell of [`Points`]: first of those that are too faint to tell apart,
    /// then of all of them.
    pub stars: Vec<[f32; 2]>,
    pub points: Points,
    /// `DUST` in cd/m².
    pub dust: [[f32; 7]; 13],
}

impl Beyond {
    pub fn new(stars: &[Star]) -> Self {
        let points = Points::new(stars);
        let faint: Vec<f32> = (0..CELLS * CELLS)
            .map(|cell| milky_way(stars::middle(cell)))
            .collect();
        let mean = |light: &[f32]| light.iter().sum::<f32>() / light.len() as f32;
        // What is measured is all light of stars.
        let rest = (STARS as f32 - mean(&points.glow)).max(0.2 * STARS as f32) / mean(&faint);
        Self {
            stars: faint
                .iter()
                .zip(&points.glow)
                .map(|(faint, glow)| [faint * rest, faint * rest + glow])
                .collect(),
            points,
            dust: DUST
                .map(|row| row.map(|size| OF_MAGNITUDE as f32 * libm::powf(10.0, -0.4 * size))),
        }
    }

    /// Luminance of dust and of stars in cd/m² for a direction among the stars, with the Sun at another. The
    /// stars are those too faint to tell apart, and all of them.
    pub fn at(&self, towards: Vec3, sun: Vec3) -> (f32, [f32; 2]) {
        let over = libm::asinf(towards.dot(POLE).clamp(-1.0, 1.0)).abs();
        let flat = (towards - POLE * towards.dot(POLE)).normalize_or(sun);
        let along = libm::acosf(flat.dot(sun).clamp(-1.0, 1.0));
        let place = |angle: f32, count: usize| {
            let at = (angle.to_degrees() / 15.0).clamp(0.0, count as f32 - 1.001);
            (at as usize, at.fract())
        };
        let ((i, x), (j, y)) = (place(along, 13), place(over, 7));
        let row = |i: usize| self.dust[i][j] + (self.dust[i][j + 1] - self.dust[i][j]) * y;
        let dust = row(i) + (row(i + 1) - row(i)) * x;
        (dust, self.stars_at(towards))
    }

    fn stars_at(&self, towards: Vec3) -> [f32; 2] {
        let at = square(Vec3::new(towards.x, towards.z, towards.y));
        between(at, CELLS as i32, |x, y| self.stars[y * CELLS + x])
    }
}

/// Look up a place from 0 to 1 on a square of the sky, between its pixels.
pub(crate) fn between<const N: usize>(
    at: [f32; 2],
    side: i32,
    pixel: impl Fn(usize, usize) -> [f32; N],
) -> [f32; N] {
    let at = at.map(|x| x * side as f32 - 0.5);
    let low = at.map(libm::floorf);
    let share = [at[0] - low[0], at[1] - low[1]];
    let mut sum = [0.0; N];
    for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let (mut x, mut y) = (low[0] as i32 + i, low[1] as i32 + j);
        // Over an edge of the square, the sky goes on at the other half of the same edge.
        if x < 0 || x >= side {
            (x, y) = (x.clamp(0, side - 1), side - 1 - y);
        }
        if y < 0 || y >= side {
            (x, y) = (side - 1 - x, y.clamp(0, side - 1));
        }
        let part = |i: i32, share: f32| if i == 0 { 1.0 - share } else { share };
        let share = part(i, share[0]) * part(j, share[1]);
        for (sum, more) in sum.iter_mut().zip(pixel(x as usize, y as usize)) {
            *sum += more * share;
        }
    }
    sum
}

/// The place on the square of a [`Sky`] for a direction (Clarberg 2008).
pub(crate) fn square(towards: Vec3) -> [f32; 2] {
    let radius = (1.0 - towards.y.abs()).max(0.0).sqrt();
    let turn = libm::atan2f(towards.z.abs(), towards.x.abs()) * std::f32::consts::FRAC_2_PI;
    let (mut u, mut v) = (radius * (1.0 - turn), radius * turn);
    if towards.y < 0.0 {
        (u, v) = (1.0 - v, 1.0 - u);
    }
    [u.copysign(towards.x), v.copysign(towards.z)].map(|x| x * 0.5 + 0.5)
}

/// How bright the Milky Way is in a direction among the stars, over some fixed amount: stars in a flat disc that
/// gets thinner outwards and in a ball around its middle, with a flatter disc of dust between them.
fn milky_way(towards: Vec3) -> f32 {
    /// From directions among the stars to those with the middle of the Milky Way at +X and its north at +Z.
    const TURN: Mat3 = Mat3::from_cols(
        Vec3::new(-0.054_876, 0.494_109, -0.867_666),
        Vec3::new(-0.873_437, -0.444_830, -0.198_076),
        Vec3::new(-0.483_835, 0.746_982, 0.455_984),
    );
    let towards = (TURN * towards).as_dvec3();
    // In thousands of parsecs. The Sun is a little above the middle of the disc.
    let from = glam::DVec3::new(-8.2, 0.0, 0.02);
    let (mut sum, mut depth) = (0.0, 0.0);
    let mut far = 0.0;
    while far < 25.0 {
        let step = 0.02 + far * 0.05;
        let at = from + towards * (far + step / 2.0);
        let middle = libm::hypot(at.x, at.y);
        let disc = |long: f64, high: f64| libm::exp(-(middle - 8.2) / long - at.z.abs() / high);
        let ball = 6.0 * libm::exp(-libm::sqrt(middle * middle + 4.0 * at.z * at.z) / 0.5);
        // A magnitude per thousand parsecs here.
        let takes = 0.92 * disc(3.5, 0.1).min(6.0);
        depth += takes * step / 2.0;
        sum += (disc(2.6, 0.25) + 0.1 * disc(3.6, 0.9) + ball * 12.0) * libm::exp(-depth) * step;
        depth += takes * step / 2.0;
        far += step;
    }
    sum as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sky;

    #[test]
    fn the_square_and_back() {
        for i in 0..400 {
            let (x, y) = (
                (i % 20) as f32 / 20.0 + 0.021,
                (i / 20) as f32 / 20.0 + 0.017,
            );
            let found = square(Sky::direction(x, y));
            assert!(
                (found[0] - x).abs() < 1e-4 && (found[1] - y).abs() < 1e-4,
                "{x} {y} {found:?}"
            );
        }
    }

    #[test]
    fn the_milky_way_is_brightest_in_the_archer() {
        let look = |hours: f32, over: f32| {
            let (sin, cos) = libm::sincosf(hours * 15.0_f32.to_radians());
            let (up, flat) = libm::sincosf(over.to_radians());
            milky_way(Vec3::new(flat * cos, flat * sin, up))
        };
        let pole = look(12.85, 27.1);
        for (name, hours, over) in [
            ("pole", 12.85, 27.1),
            ("30° from the disc", 15.5, 0.0),
            ("Archer", 18.0, -29.0),
            ("Swan", 20.7, 42.0),
            ("Charioteer", 5.8, 29.0),
        ] {
            println!("{name}: {:.2}", look(hours, over) / pole);
        }
        assert!(look(18.0, -27.0) > 3.0 * pole);
    }
}
