//! The light in a layer of haze that lies over all the land, far from everything in the world.
//!
//! Fog by day shines from all sides, because light of the Sun and the sky comes through it after many turns.
//! Photons of a game only fly near what is in it. So the rest is worked out here, for haze that is the same in
//! each direction: with discrete ordinates (Chandrasekhar 1950), whose equations have the solution
//! `sum of c * exp(-k * depth)` for each order of the angle around (Stamnes and others 1988). Below, the haze
//! goes on without an end. That needs one small matrix for each order and band, and no steps.
//!
//! Depths are metres of the thickest haze that light goes through straight down, times what is lost on a metre.

use std::f64::consts::PI;

use glam::Vec3;

use crate::air::{between, gauss, square};
use crate::haze::{Haze, HazeRow, Split};
use crate::world::Sky;

/// Directions from above, and as many from below.
const N: usize = 8;
/// Orders of the angle around, and of the lobe.
const ORDERS: usize = 2 * N;
/// Heights, directions up and down, and directions around in the table.
pub(crate) const TALL: usize = 12;
pub(crate) const UPS: usize = 32;
pub(crate) const AROUNDS: usize = 32;

type Square<const M: usize> = [[f64; M]; M];

/// Parts of light that fade away with the depth in the same way, for one order of the angle around.
struct Mode {
    /// How fast they do.
    fades: [f64; N],
    /// What of each goes up or down, spread over the harmonics.
    parts: [[f64; ORDERS]; N],
    /// From the light that comes from above to how much there is of each.
    amounts: Square<N>,
    /// For the light of the Sun: one minus what is sent on, for the sum and the difference of both sides.
    even: Square<N>,
    odd: Square<N>,
}

/// One band of light in haze.
struct Band {
    /// Lost on a metre, once light that only turns a little counts as light that goes straight on.
    out: f64,
    /// Also if it doesn't.
    whole: f64,
    keeps: f64,
    /// Part of the light by the order of the harmonics.
    moments: [f64; ORDERS],
    modes: Vec<Mode>,
}

/// Haze, ready for any sky.
pub(crate) struct Mist {
    haze: Haze,
    row: HazeRow,
    split: Split,
    bands: [Band; 4],
}

/// `sqrt((l - m)! / (l + m)!)` times the function of Legendre for each `l`.
fn legendre(m: usize, up: f64) -> [f64; ORDERS] {
    let mut all = [0.0; ORDERS];
    let flat = (1.0 - up * up).max(0.0).sqrt();
    let mut value = 1.0;
    for i in 1..=m {
        value *= flat * ((2 * i - 1) as f64 / (2 * i) as f64).sqrt();
    }
    all[m] = value;
    let mut before = 0.0;
    for l in m..ORDERS - 1 {
        let next = ((2 * l + 1) as f64 * up * value - ((l * l - m * m) as f64).sqrt() * before)
            / (((l + 1) * (l + 1) - m * m) as f64).sqrt();
        (before, value) = (value, next);
        all[l + 1] = value;
    }
    all
}

/// Solve `left * x = right` (Gauss, with the largest number of each column).
fn solve<const M: usize>(mut left: Square<M>, mut right: [f64; M]) -> [f64; M] {
    for i in 0..M {
        let largest = (i..M)
            .max_by(|a, b| left[*a][i].abs().total_cmp(&left[*b][i].abs()))
            .unwrap_or(i);
        left.swap(i, largest);
        right.swap(i, largest);
        let row = left[i];
        for k in i + 1..M {
            let scale = left[k][i] / row[i];
            for j in i..M {
                left[k][j] -= scale * row[j];
            }
            right[k] -= scale * right[i];
        }
    }
    for i in (0..M).rev() {
        let sum: f64 = (i + 1..M).map(|j| left[i][j] * right[j]).sum();
        right[i] = (right[i] - sum) / left[i][i];
    }
    right
}

/// The numbers and columns that a symmetric matrix only makes longer or shorter (Jacobi).
fn axes(mut a: Square<N>) -> ([f64; N], Square<N>) {
    let mut turned: Square<N> = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    for _ in 0..40 {
        let mut most = 0.0_f64;
        for i in 0..N {
            for j in i + 1..N {
                let size = (a[i][i] * a[j][j]).abs().sqrt().max(1e-300);
                most = most.max(a[i][j].abs() / size);
                if a[i][j] == 0.0 {
                    continue;
                }
                let half = (a[j][j] - a[i][i]) / (2.0 * a[i][j]);
                let t = half.signum() / (half.abs() + (half * half + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in &mut a {
                    let (x, y) = (row[i], row[j]);
                    (row[i], row[j]) = (c * x - s * y, s * x + c * y);
                }
                for k in 0..N {
                    let (x, y) = (a[i][k], a[j][k]);
                    (a[i][k], a[j][k]) = (c * x - s * y, s * x + c * y);
                }
                for row in &mut turned {
                    let (x, y) = (row[i], row[j]);
                    (row[i], row[j]) = (c * x - s * y, s * x + c * y);
                }
            }
        }
        if most < 1e-14 {
            break;
        }
    }
    (std::array::from_fn(|i| a[i][i]), turned)
}

/// The integral over the way of a ray that comes from above, of light that fades like `exp(-fades * t)` and is
/// lost like `exp(-steep * t)`: `(exp(-fades * depth) - exp(-steep * depth)) / (1 - fades / steep)`.
fn from_above(fades: f64, steep: f64, depth: f64) -> f64 {
    let y = (steep - fades).abs() * depth;
    let part = if y < 1e-6 {
        1.0 - y / 2.0
    } else {
        -libm::expm1(-y) / y
    };
    steep * depth * libm::exp(-fades.min(steep) * depth) * part
}

/// The same from below, where the haze never ends.
fn from_below(fades: f64, steep: f64, depth: f64) -> f64 {
    libm::exp(-fades * depth) / (1.0 + fades / steep)
}

impl Mode {
    fn new(m: usize, keeps: f64, moments: &[f64; ORDERS], nodes: &[(f64, f64)]) -> Self {
        let shapes: Vec<[f64; ORDERS]> = nodes.iter().map(|(up, _)| legendre(m, *up)).collect();
        // What is left once the part that is sent on is taken off, for sums and differences of both sides.
        let rest = |side: usize| -> Square<N> {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let sent: f64 = (m..ORDERS)
                        .filter(|l| (l + m) % 2 == side)
                        .map(|l| (2 * l + 1) as f64 * moments[l] * shapes[i][l] * shapes[j][l])
                        .sum();
                    f64::from(i == j) - keeps * sent * (nodes[i].1 * nodes[j].1).sqrt()
                })
            })
        };
        let (even, odd) = (rest(0), rest(1));
        // even = root * root^T (Cholesky)
        let mut root: Square<N> = [[0.0; N]; N];
        for i in 0..N {
            for j in 0..=i {
                let sum: f64 = (0..j).map(|k| root[i][k] * root[j][k]).sum();
                root[i][j] = if i == j {
                    (even[i][i] - sum).max(1e-14).sqrt()
                } else {
                    (even[i][j] - sum) / root[j][j]
                };
            }
        }
        // root^T / up * odd / up * root is symmetric, too, and what fades alone are its axes.
        let across: Square<N> = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..N)
                    .map(|k| odd[i][k] / (nodes[i].0 * nodes[k].0) * root[k][j])
                    .sum()
            })
        });
        let both = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..N).map(|k| root[k][i] * across[k][j]).sum())
        });
        let (squares, turned) = axes(both);
        let fades = squares.map(|v| v.max(1e-14).sqrt());
        let mut from_top = [[0.0; N]; N];
        let mut parts = [[0.0; ORDERS]; N];
        for n in 0..N {
            let times =
                |a: &Square<N>, i: usize| (0..N).map(|k| a[i][k] * turned[k][n]).sum::<f64>();
            let mut sum: [f64; N] =
                std::array::from_fn(|i| times(&across, i) / squares[n].max(1e-14));
            let mut difference: [f64; N] =
                std::array::from_fn(|i| times(&root, i) / (nodes[i].0 * fades[n]));
            let most = sum.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
            for i in 0..N {
                let scale = 1.0 / (most * nodes[i].1.sqrt());
                sum[i] *= scale;
                difference[i] *= scale;
                from_top[i][n] = (sum[i] + difference[i]) / 2.0;
            }
            parts[n] = spread(m, keeps, moments, nodes, &shapes, &sum, &difference);
        }
        let columns: Square<N> =
            std::array::from_fn(|i| solve(from_top, std::array::from_fn(|j| f64::from(i == j))));
        let amounts = std::array::from_fn(|j| std::array::from_fn(|i| columns[i][j]));
        Self {
            fades,
            parts,
            amounts,
            even,
            odd,
        }
    }
}

/// Light from the nodes that haze sends on, by harmonics.
fn spread(
    m: usize,
    keeps: f64,
    moments: &[f64; ORDERS],
    nodes: &[(f64, f64)],
    shapes: &[[f64; ORDERS]],
    sum: &[f64; N],
    difference: &[f64; N],
) -> [f64; ORDERS] {
    std::array::from_fn(|l| {
        if l < m {
            return 0.0;
        }
        let side = if (l + m).is_multiple_of(2) {
            sum
        } else {
            difference
        };
        let arrives: f64 = (0..N).map(|i| nodes[i].1 * shapes[i][l] * side[i]).sum();
        keeps / 2.0 * (2 * l + 1) as f64 * moments[l] * arrives
    })
}

/// Light by bands as the table has it.
type Row = [f32; 4];

impl Mist {
    pub fn new(haze: &Haze) -> Self {
        let row = haze.row();
        let split = haze.split();
        let nodes = gauss(N);
        let moments = split.moments::<ORDERS>();
        let bands = std::array::from_fn(|i| {
            let whole = f64::from(row.out.0[i]);
            let keeps = f64::from(row.keeps.0[i]);
            let out = whole * (1.0 - keeps * split.ahead);
            // White haze without an end gives everything back after an endless time.
            let keeps = (keeps * (1.0 - split.ahead) / (1.0 - keeps * split.ahead)).min(1.0 - 1e-9);
            Band {
                out,
                whole,
                keeps,
                moments,
                modes: (0..ORDERS)
                    .map(|m| Mode::new(m, keeps, &moments, &nodes))
                    .collect(),
            }
        });
        Self {
            haze: *haze,
            row,
            split,
            bands,
        }
    }

    pub fn is_for(&self, haze: &Haze) -> bool {
        self.haze == *haze
    }

    /// The metres of the thickest haze above a height.
    fn above(&self, height: f64) -> f64 {
        let (top, fade) = (f64::from(self.row.top), f64::from(self.row.fade));
        if height < top {
            top - height + fade
        } else {
            fade * libm::exp((top - height) / fade)
        }
    }

    /// The light at some heights, by directions up and around. It doesn't have the light that comes straight
    /// through, or that goes on nearly straight: a ray works those out itself.
    pub fn light(&self, sky: &Sky, heights: &[f32]) -> Vec<Row> {
        let nodes = gauss(N);
        let map = |towards: Vec3| {
            between(square(towards), sky.side as i32, |x, y| {
                sky.pixels[y * sky.side as usize + x].0
            })
        };
        // The Sun, if it is up: the light on a surface that faces it, its height, and the angle around.
        let sun = sky
            .sun
            .filter(|sun| sun.towards.normalize_or_zero().y > 1e-3);
        let sun = sun.map(|sun| {
            let towards = sun.towards.normalize_or_zero().as_dvec3();
            (sun.light.0.map(f64::from), towards)
        });
        // The light of the sky by rings, for each order of the angle around.
        const TRIES: usize = 4;
        const STEPS: usize = 64;
        let mut rings = vec![[[[0.0_f64; 2]; 4]; ORDERS]; N];
        let mut low = 0.0;
        for (i, (_, weight)) in nodes.iter().enumerate() {
            for a in 0..STEPS {
                let turn = 2.0 * PI * (a as f64 + 0.5) / STEPS as f64;
                let mut light = [0.0_f64; 4];
                for t in 0..TRIES {
                    let up = low + weight * (t as f64 + 0.5) / TRIES as f64;
                    let there = map(direction(up, turn));
                    for band in 0..4 {
                        light[band] += f64::from(there[band]) / (TRIES * STEPS) as f64;
                    }
                }
                for (m, bands) in rings[i].iter_mut().enumerate() {
                    let (sin, cos) = libm::sincos(m as f64 * turn);
                    let scale = if m == 0 { 1.0 } else { 2.0 };
                    for (parts, light) in bands.iter_mut().zip(light) {
                        parts[0] += scale * cos * light;
                        parts[1] += scale * sin * light;
                    }
                }
            }
            low += weight;
        }

        let ups: [f64; UPS] = std::array::from_fn(up_of);
        let turns: [f64; AROUNDS] =
            std::array::from_fn(|a| 2.0 * PI * (a as f64 + 0.5) / AROUNDS as f64);
        let waves: Vec<[[f64; 2]; AROUNDS]> = (0..ORDERS)
            .map(|m| {
                turns.map(|turn| {
                    let (sin, cos) = libm::sincos(m as f64 * turn);
                    [cos, sin]
                })
            })
            .collect();
        let sky_there: Vec<[f32; 4]> = ups
            .iter()
            .flat_map(|up| turns.iter().map(|turn| map(direction(*up, *turn))))
            .collect();
        let lobe_there: Vec<f64> = ups
            .iter()
            .flat_map(|up| {
                turns.iter().map(|turn| {
                    sun.map_or(0.0, |(_, towards)| {
                        let along = direction(*up, *turn).as_dvec3();
                        self.split.sends(along.dot(towards))
                    })
                })
            })
            .collect();

        let mut rows = vec![[0.0_f32; 4]; heights.len() * UPS * AROUNDS];
        for (band, known) in self.bands.iter().enumerate() {
            // With the harmonics of each direction, for each order around: the light that fades, and the Sun's.
            let steep_sun = sun.map(|(_, towards)| self.steep(known, 1.0 / towards.y));
            let mut parts = vec![];
            for (m, mode) in known.modes.iter().enumerate() {
                let mut top: [[f64; 2]; N] = std::array::from_fn(|i| rings[i][m][band]);
                let mut twice = [[0.0; ORDERS]; 2];
                if let (Some((light, towards)), Some(steep)) = (sun, steep_sun) {
                    let turn = m as f64 * libm::atan2(towards.z, towards.x);
                    let (sin, cos) = libm::sincos(turn);
                    let (down, by_order) = known.of_sun(m, mode, &nodes, steep, towards.y);
                    for (side, wave) in [cos, sin].into_iter().enumerate() {
                        for i in 0..N {
                            top[i][side] -= light[band] * wave * down[i];
                        }
                        twice[side] = by_order.map(|v| v * light[band] * wave);
                    }
                }
                let amounts: [[f64; 2]; N] = std::array::from_fn(|n| {
                    [0, 1].map(|side| (0..N).map(|i| mode.amounts[n][i] * top[i][side]).sum())
                });
                parts.push((amounts, twice));
            }
            for (r, up) in ups.iter().enumerate() {
                let steep = 1.0 / up.abs();
                let way = if *up > 0.0 { from_above } else { from_below };
                // By height and order around.
                let mut sums = vec![[[0.0_f64; 2]; ORDERS]; heights.len()];
                for (m, mode) in known.modes.iter().enumerate() {
                    let shape = legendre(m, *up);
                    let sent: [f64; N] = std::array::from_fn(|n| dot(&mode.parts[n], &shape));
                    let (amounts, twice) = &parts[m];
                    let from_sun = [dot(&twice[0], &shape), dot(&twice[1], &shape)];
                    for (sum, height) in sums.iter_mut().zip(heights) {
                        let depth = known.out * self.above(f64::from(*height));
                        for n in 0..N {
                            let much = sent[n] * way(mode.fades[n], steep, depth);
                            sum[m][0] += amounts[n][0] * much;
                            sum[m][1] += amounts[n][1] * much;
                        }
                        if let Some(fades) = steep_sun {
                            let much = way(fades, steep, depth);
                            sum[m][0] += from_sun[0] * much;
                            sum[m][1] += from_sun[1] * much;
                        }
                    }
                }
                for (h, height) in heights.iter().enumerate() {
                    let metres = self.above(f64::from(*height));
                    let depth = known.out * metres;
                    // What only turned a little, on its way from the sky.
                    let turned = if *up > 0.0 {
                        libm::exp(-steep * depth) - libm::exp(-steep * known.whole * metres)
                    } else {
                        0.0
                    };
                    let once = steep_sun.map_or(0.0, |fades| {
                        known.keeps
                            * sun.map_or(0.0, |(light, _)| light[band])
                            * way(fades, steep, depth)
                    });
                    for a in 0..AROUNDS {
                        let mut light = 0.0;
                        for m in 0..ORDERS {
                            light +=
                                sums[h][m][0] * waves[m][a][0] + sums[h][m][1] * waves[m][a][1];
                        }
                        light += once * lobe_there[r * AROUNDS + a]
                            + turned * f64::from(sky_there[r * AROUNDS + a][band]);
                        rows[(h * UPS + r) * AROUNDS + a][band] = light.max(0.0) as f32;
                    }
                }
            }
        }
        rows
    }

    /// How steeply the Sun shines, but never as something that fades just like that.
    fn steep(&self, band: &Band, steep: f64) -> f64 {
        let same = band
            .modes
            .iter()
            .flat_map(|mode| mode.fades)
            .any(|fades| (fades / steep - 1.0).abs() < 1e-5);
        if same { steep * 1.0001 } else { steep }
    }
}

impl Band {
    /// Light that the haze has turned, from a Sun of 1 that fades like `exp(-steep * depth)`: what goes down in
    /// the nodes, and what is sent on after that by harmonics. The first turn isn't in the second.
    fn of_sun(
        &self,
        m: usize,
        mode: &Mode,
        nodes: &[(f64, f64)],
        steep: f64,
        up: f64,
    ) -> ([f64; N], [f64; ORDERS]) {
        let shapes: Vec<[f64; ORDERS]> = nodes.iter().map(|(up, _)| legendre(m, *up)).collect();
        let own = legendre(m, up);
        let scale = self.keeps / (4.0 * PI) * if m == 0 { 1.0 } else { 2.0 };
        let sent = |i: usize, side: usize| -> f64 {
            (m..ORDERS)
                .filter(|l| (l + m) % 2 == side)
                .map(|l| (2 * l + 1) as f64 * self.moments[l] * shapes[i][l] * own[l])
                .sum::<f64>()
                * scale
                * 2.0
                * nodes[i].1.sqrt()
        };
        let mut left = [[0.0; 2 * N]; 2 * N];
        let mut right = [0.0; 2 * N];
        for i in 0..N {
            for j in 0..N {
                left[i][j] = mode.even[i][j];
                left[N + i][N + j] = mode.odd[i][j];
            }
            left[i][N + i] = -steep * nodes[i].0;
            left[N + i][i] = -steep * nodes[i].0;
            right[i] = sent(i, 0);
            right[N + i] = sent(i, 1);
        }
        let both = solve(left, right);
        let sum = std::array::from_fn(|i| both[i] / nodes[i].1.sqrt());
        let difference = std::array::from_fn(|i| both[N + i] / nodes[i].1.sqrt());
        (
            std::array::from_fn(|i| (sum[i] + difference[i]) / 2.0),
            spread(
                m,
                self.keeps,
                &self.moments,
                nodes,
                &shapes,
                &sum,
                &difference,
            ),
        )
    }
}

fn dot(a: &[f64; ORDERS], b: &[f64; ORDERS]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The height of a direction for a row of the table: finer near the horizon.
fn up_of(row: usize) -> f64 {
    let v = (2 * row + 1) as f64 / UPS as f64 - 1.0;
    v * v.abs()
}

fn direction(up: f64, turn: f64) -> Vec3 {
    let flat = (1.0 - up * up).max(0.0).sqrt();
    let (sin, cos) = libm::sincos(turn);
    Vec3::new((flat * cos) as f32, up as f32, (flat * sin) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::Sun;
    use crate::{Bands, HazeKind};

    /// Numbers that look random (SplitMix64).
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
        }
    }

    /// A direction after haze has turned the light, as `haze_turn` in `haze.wgsl`.
    fn turn(
        along: glam::DVec3,
        [first, second, alpha, part]: [f64; 4],
        dice: &mut Dice,
    ) -> glam::DVec3 {
        let (g, alpha) = if dice.roll() < part {
            (second, alpha)
        } else {
            (first, 0.0)
        };
        let cosine = loop {
            let v = dice.roll();
            let cosine = if g.abs() < 1e-3 {
                2.0 * v - 1.0
            } else {
                let t = (1.0 - g * g) / (1.0 - g + 2.0 * g * v);
                ((1.0 + g * g - t * t) / (2.0 * g)).clamp(-1.0, 1.0)
            };
            if dice.roll() * (1.0 + alpha) <= 1.0 + alpha * cosine * cosine {
                break cosine;
            }
        };
        let (x, y) = along.any_orthonormal_pair();
        let (sin, cos) = libm::sincos(2.0 * PI * dice.roll());
        let flat = (1.0 - cosine * cosine).max(0.0).sqrt();
        (x * flat * cos + y * flat * sin + along * cosine).normalize()
    }

    /// The light from a direction, without what comes straight from the Sun or the sky, by random walks.
    fn walks(haze: &Haze, sky: &Sky, height: f64, from: Vec3, count: usize) -> f64 {
        let row = haze.row();
        let lobes = crate::haze::lobes(f64::from(haze.drops));
        let (out, keeps) = (f64::from(row.out.0[1]), f64::from(row.keeps.0[1]));
        let mist = Mist::new(haze);
        let sun = sky.sun.expect("it shines");
        let sun_towards = sun.towards.normalize().as_dvec3();
        let mut dice = Dice(7);
        let mut sum = 0.0;
        for _ in 0..count {
            let mut along = from.as_dvec3();
            // Metres of the thickest haze above.
            let mut above = mist.above(height);
            let mut left = 1.0;
            for i in 0..2000 {
                let far = -libm::log(1.0 - dice.roll()) / out;
                above -= far * along.y;
                if above <= 0.0 {
                    if i > 0 {
                        sum += left * f64::from(sky.light_from(along.as_vec3()).0[1]);
                    }
                    break;
                }
                left *= keeps;
                if left < 1e-4 {
                    break;
                }
                sum += left
                    * f64::from(sun.light.0[1])
                    * crate::haze::sends(lobes, along.dot(sun_towards))
                    * libm::exp(-out * above / sun_towards.y);
                along = turn(along, lobes, &mut dice);
            }
        }
        sum / count as f64
    }

    fn sky() -> Sky {
        let mut sky = Sky::from_fn(32, |towards| {
            Bands([500.0 + 1500.0 * (1.0 - towards.y.max(0.0)) + 800.0 * towards.x; 4])
        });
        sky.sun = Some(Sun {
            towards: Vec3::new(-0.5, 0.6, 0.2),
            light: Bands([10_000.0; 4]),
            radius: 0.005,
        });
        sky
    }

    #[test]
    fn far_haze_is_as_bright_as_random_walks_say() {
        let sky = sky();
        let thin = Haze::of(HazeKind::City, 300.0).up_to(30.0, 20.0);
        let smoke = Haze {
            sends: Bands([0.05; 4]),
            takes: Bands([0.01; 4]),
            drops: 0.5,
            top: 10.0,
            fade: 10.0,
        };
        // Drops of 15 µm agree, too, but need millions of walks because they send so much light ahead.
        let fog = Haze {
            takes: Bands([0.004; 4]),
            drops: 4.0,
            ..Haze::fog(40.0)
        };
        let soot = Haze {
            sends: Bands([0.0075; 4]),
            takes: Bands([0.02; 4]),
            ..fog
        };
        for (name, haze) in [
            ("soot", soot),
            ("thin", thin),
            ("smoke", smoke),
            ("fog", fog),
        ] {
            let mist = Mist::new(&haze);
            for height in [0.0_f32, 25.0] {
                let table = mist.light(&sky, &[height]);
                for (r, a) in [(4, 3), (12, 20), (17, 9), (22, 28), (30, 10)] {
                    let up = up_of(r);
                    let from = direction(up, 2.0 * PI * (a as f64 + 0.5) / AROUNDS as f64);
                    let truth = walks(&haze, &sky, f64::from(height), from, 200_000);
                    let mut found = f64::from(table[r * AROUNDS + a][1]);
                    if up > 0.0 {
                        // What came from the sky and only turned a little is a part of it.
                        let sun = sky.sun.expect("it shines").towards.normalize();
                        assert!(from.dot(sun) < 0.95, "too close to the Sun");
                    }
                    found /= truth;
                    println!("{name}, {height} m, {up:.2}: {found:.4} of {truth:.1}");
                    assert!((found - 1.0).abs() < 0.08, "{name} {height} {up}: {found}");
                }
            }
        }
    }

    /// White haze under a white sky is as white from everywhere.
    #[test]
    fn white_haze_far_away_vanishes_under_a_white_sky() {
        let mist = Mist::new(&Haze::fog(30.0));
        let sky = Sky::even(Bands::ALL);
        for (r, row) in mist.light(&sky, &[5.0]).chunks(AROUNDS).enumerate() {
            let up = up_of(r);
            let straight = if up > 0.0 {
                libm::exp(-mist.bands[0].whole * mist.above(5.0) / up)
            } else {
                0.0
            };
            for light in row {
                let all = f64::from(light[0]) + straight;
                assert!((all - 1.0).abs() < 0.004, "{up}: {all}");
            }
        }
    }
}
