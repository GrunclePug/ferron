//! What a radio telescope as large as the Earth makes of a picture, and the numbers that
//! astronomers read from it.

use std::f64::consts::PI;

/// A square picture with `I`, `Q`, `U` and `V` in each pixel, row by row from the top. North is up
/// and east is on the left.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub pixels: usize,
    pub light: Vec<[f64; 4]>,
}

/// Numbers for a whole picture, as in paper VIII of the Event Horizon Telescope (2021).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// The sum of `I` over all pixels.
    pub total: f64,
    /// How much of all light together swings along a line.
    pub net: f64,
    /// The same for each pixel, on average over the light.
    pub average: f64,
    /// How much of all light together turns in circles, with its sign.
    pub circular: f64,
    /// The angle along which all light together swings, from north towards east, in radians.
    pub angle: f64,
    /// `β2`: how much the polarisation turns along with the ring, and how it is wound. Real and
    /// imaginary part. Spokes have 1, rings around the middle have -1, and swirls are between.
    pub swirl: [f64; 2],
}

impl Picture {
    /// The picture through a round beam that is this many pixels wide at half its height.
    pub fn blurred(&self, width: f64) -> Self {
        let n = self.pixels;
        let sigma = width / libm::sqrt(8.0 * std::f64::consts::LN_2);
        if sigma <= 0.0 {
            return self.clone();
        }
        let reach = libm::ceil(4.0 * sigma) as usize;
        let weights: Vec<f64> = (0..=reach)
            .map(|at| {
                let x = at as f64 / sigma;
                libm::exp(-0.5 * x * x)
            })
            .collect();
        let all = 2.0 * weights.iter().sum::<f64>() - weights[0];
        // Along the rows, and then the same along the columns.
        let along = |from: &[[f64; 4]]| {
            let mut to = vec![[0.0; 4]; n * n];
            for row in 0..n {
                for column in 0..n {
                    let first = column.saturating_sub(reach);
                    for other in first..n.min(column + reach + 1) {
                        let weight = weights[column.abs_diff(other)] / all;
                        let light = from[row * n + other];
                        // Turned over, so that doing it twice does both.
                        for (sum, part) in to[column * n + row].iter_mut().zip(light) {
                            *sum += weight * part;
                        }
                    }
                }
            }
            to
        };
        Self {
            pixels: n,
            light: along(&along(&self.light)),
        }
    }

    /// The numbers for this picture.
    pub fn summary(&self) -> Summary {
        let mut sum = [0.0; 4];
        let (mut lines, mut swirl) = (0.0, [0.0; 2]);
        for (index, light) in self.light.iter().enumerate() {
            for (sum, part) in sum.iter_mut().zip(light) {
                *sum += part;
            }
            let [_, q, u, _] = *light;
            lines += libm::hypot(q, u);
            // Where it is, from north towards east.
            let middle = 0.5 * (self.pixels as f64 - 1.0);
            let left = middle - (index % self.pixels) as f64;
            let up = middle - (index / self.pixels) as f64;
            let square = left * left + up * up;
            if square > 0.0 {
                // e^(-2iφ)
                let (cos, sin) = ((up * up - left * left) / square, -2.0 * left * up / square);
                swirl[0] += q * cos - u * sin;
                swirl[1] += q * sin + u * cos;
            }
        }
        let [i, q, u, v] = sum;
        Summary {
            total: i,
            net: libm::hypot(q, u) / i,
            average: lines / i,
            circular: v / i,
            angle: 0.5 * libm::atan2(u, q),
            swirl: swirl.map(|part| part / i),
        }
    }

    /// Diameter and width of the ring in pixels, as in paper IV of the Event Horizon Telescope
    /// (2019): the brightest place in each direction from the middle of the ring, and how wide it
    /// is at half of that. The middle is where the brightest places are equally far away.
    pub fn ring(&self) -> [f64; 2] {
        const DIRECTIONS: usize = 180;
        let n = self.pixels as f64;
        let at = |x: f64, y: f64| {
            let (x, y) = (x.clamp(0.0, n - 1.001), y.clamp(0.0, n - 1.001));
            let (column, row) = (x as usize, y as usize);
            let (right, down) = (x - column as f64, y - row as f64);
            let pixel = |c: usize, r: usize| self.light[r * self.pixels + c][0];
            (pixel(column, row) * (1.0 - right) + pixel(column + 1, row) * right) * (1.0 - down)
                + (pixel(column, row + 1) * (1.0 - right) + pixel(column + 1, row + 1) * right)
                    * down
        };
        let mut middle = [0.5 * (n - 1.0); 2];
        let mut found = [0.0; 2];
        for _ in 0..20 {
            let (mut radii, mut widths, mut shift) = (0.0, 0.0, [0.0; 2]);
            for direction in 0..DIRECTIONS {
                let (sin, cos) = libm::sincos(2.0 * PI * direction as f64 / DIRECTIONS as f64);
                let along = |r: f64| at(middle[0] + r * cos, middle[1] + r * sin);
                let steps = (2.0 * n) as usize;
                let (mut best, mut peak) = (0.0, 0.0);
                for step in 0..steps {
                    let r = 0.25 * step as f64;
                    if along(r) > peak {
                        (best, peak) = (r, along(r));
                    }
                }
                let half = |sign: f64| {
                    let mut r = best;
                    while along(r) > 0.5 * peak && r > 0.0 && r < n {
                        r += 0.25 * sign;
                    }
                    r
                };
                radii += best;
                widths += half(1.0) - half(-1.0);
                shift[0] += best * cos;
                shift[1] += best * sin;
            }
            let share = 1.0 / DIRECTIONS as f64;
            found = [2.0 * radii * share, widths * share];
            middle[0] += 2.0 * shift[0] * share;
            middle[1] += 2.0 * shift[1] * share;
            if libm::hypot(shift[0], shift[1]) * share < 0.01 {
                break;
            }
        }
        found
    }
}

/// The length `G M / c²` of a hole with this many suns, at a distance in parsecs, as an angle on
/// the sky in millionths of a second of arc.
pub fn angle(suns: f64, parsecs: f64) -> f64 {
    use crate::synchrotron::{LIGHT, PARSEC, SUN_SECONDS};
    let radians = suns * SUN_SECONDS * LIGHT / (parsecs * PARSEC);
    radians.to_degrees() * 3600.0 * 1e6
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thin ring around the middle whose polarisation points along spokes, turned by `turn`.
    fn ring(pixels: usize, radius: f64, turn: f64) -> Picture {
        let middle = 0.5 * (pixels as f64 - 1.0);
        let light = (0..pixels * pixels)
            .map(|index| {
                let left = middle - (index % pixels) as f64;
                let up = middle - (index / pixels) as f64;
                let off = libm::hypot(left, up) - radius;
                let i = libm::exp(-0.5 * off * off);
                let (sin, cos) = libm::sincos(2.0 * (libm::atan2(left, up) + turn));
                [i, 0.6 * i * cos, 0.6 * i * sin, 0.0]
            })
            .collect();
        Picture { pixels, light }
    }

    #[test]
    fn rings_have_their_numbers() {
        for turn in [0.0, 0.4, -1.1] {
            let ring = ring(128, 40.0, turn);
            let summary = ring.summary();
            let (sin, cos) = libm::sincos(2.0 * turn);
            assert!((summary.swirl[0] - 0.6 * cos).abs() < 1e-6);
            assert!((summary.swirl[1] - 0.6 * sin).abs() < 1e-6);
            assert!(summary.net < 1e-6 && (summary.average - 0.6).abs() < 1e-9);
            let [diameter, width] = ring.ring();
            assert!((diameter - 80.0).abs() < 0.5, "{diameter}");
            assert!((width - 2.355).abs() < 0.6, "{width}");
        }
    }

    /// A blur keeps the light, and makes a point as wide as it says.
    #[test]
    fn blur_keeps_the_light() {
        let mut point = Picture {
            pixels: 65,
            light: vec![[0.0; 4]; 65 * 65],
        };
        point.light[32 * 65 + 32] = [1.0, 0.5, 0.0, 0.1];
        let blurred = point.blurred(10.0);
        let summary = blurred.summary();
        assert!((summary.total - 1.0).abs() < 1e-4 && (summary.net - 0.5).abs() < 1e-9);
        let half = blurred.light[32 * 65 + 37][0] / blurred.light[32 * 65 + 32][0];
        assert!((half - 0.5).abs() < 1e-9, "{half}");
    }

    /// The hole of M87 as it was measured: 6.5 billion suns, 16.8 million parsecs away, so 3.8
    /// millionths of a second [228].
    #[test]
    fn angles_on_the_sky() {
        assert!((angle(6.5e9, 16.8e6) - 3.82).abs() < 0.01);
    }
}
