//! The light in a layer of haze that lies over all the land, far from everything in the world.
//!
//! Fog by day shines from all sides, because light of the Sun and the sky comes through it after many turns.
//! Photons of a game only fly near what is in it. So the rest is worked out here, for haze that is the same in
//! each direction: with discrete ordinates (Chandrasekhar 1950), whose equations have the solution
//! `sum of c * exp(-k * depth)` for each order of the angle around (Stamnes and others 1988). Below, the haze
//! ends at a ground that the sky shows under the horizon, or it goes on without an end. Light that comes from
//! below does the same as light from above, upside down. So that needs two small matrices for each order and
//! band, and no steps.
//!
//! Depths are metres of the thickest haze that light goes through straight down, times what is lost on a metre.

use std::f64::consts::PI;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::Bands;
use crate::air::{between, gauss, square};
use crate::haze::{Haze, HazeRow, NOWHERE, Split};
use crate::world::{Sky, Sun};

/// Directions from above, and as many from below.
const N: usize = 8;
/// Orders of the angle around, and of the lobe.
const ORDERS: usize = 2 * N;
/// Heights, directions up and down, and directions around in the table.
pub(crate) const TALL: usize = 12;
pub(crate) const UPS: usize = 32;
pub(crate) const AROUNDS: usize = 32;

/// How much closer together heights are near the ground and the top.
const CLOSER: f64 = 30.0;

type Square<const M: usize> = [[f64; M]; M];

/// Parts of light that fade away with the depth in the same way, for one order of the angle around.
struct Mode {
    /// How fast they do.
    fades: [f64; N],
    /// What of each goes up or down, spread over the harmonics.
    parts: [[f64; ORDERS]; N],
    /// From the light that comes from above and below, to how much there is of each and of the same upside down:
    /// half of the sum of both, and half of the difference.
    sums: Square<N>,
    differences: Square<N>,
    /// What goes down in each, and what goes up.
    ahead: Square<N>,
    back: Square<N>,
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
    /// The depth down to the ground.
    whole_depth: f64,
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

/// The same from below, where the haze goes on for so much more depth.
fn from_below(fades: f64, steep: f64, depth: f64, more: f64) -> f64 {
    libm::exp(-fades * depth) * -libm::expm1(-(fades + steep) * more) / (1.0 + fades / steep)
}

impl Mode {
    fn new(
        m: usize,
        keeps: f64,
        moments: &[f64; ORDERS],
        nodes: &[(f64, f64)],
        whole_depth: f64,
    ) -> Self {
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
        // What goes down in each, and what goes up.
        let mut ahead = [[0.0; N]; N];
        let mut back = [[0.0; N]; N];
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
                ahead[i][n] = (sum[i] + difference[i]) / 2.0;
                back[i][n] = (sum[i] - difference[i]) / 2.0;
            }
            parts[n] = spread(m, keeps, moments, nodes, &shapes, &sum, &difference);
        }
        // At the top, all that goes down comes from the sky, and at the ground, all that goes up comes from there.
        let amounts = |sign: f64| -> Square<N> {
            let both = std::array::from_fn(|i| {
                std::array::from_fn(|n| {
                    ahead[i][n] + sign * back[i][n] * libm::exp(-fades[n] * whole_depth)
                })
            });
            let columns: Square<N> =
                std::array::from_fn(|i| solve(both, std::array::from_fn(|j| f64::from(i == j))));
            std::array::from_fn(|j| std::array::from_fn(|i| columns[i][j] / 2.0))
        };
        Self {
            fades,
            parts,
            ahead,
            back,
            sums: amounts(1.0),
            differences: amounts(-1.0),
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

/// The metres of the thickest haze above a height, if it had no end below.
fn above(row: &HazeRow, height: f64) -> f64 {
    let (top, fade) = (f64::from(row.top), f64::from(row.fade));
    if height < top {
        top - height + fade
    } else {
        fade * libm::exp((top - height) / fade)
    }
}

/// The height of the ground, or minus infinity if there is none.
fn bottom_of(row: &HazeRow) -> f64 {
    if row.bottom > NOWHERE {
        f64::from(row.bottom)
    } else {
        f64::NEG_INFINITY
    }
}

/// Light by bands as the table has it.
type Row = [f32; 4];

/// The heights that the table has. The light changes most near the top of the haze and near the ground, so they are
/// closer together there: evenly along `ln(1 + depth from the lowest) - ln(1 + depth from the highest)`, without the
/// first one if there is no ground.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct Span {
    /// The metres of the thickest haze above the lowest one, and above the highest one.
    pub low: f32,
    pub high: f32,
    /// How much a metre of it counts here near the highest one, and near the lowest one.
    pub thick: [f32; 2],
}

impl Span {
    /// Where a height is among them, from 0 to 1, by the metres above it. As `mist_light` in `live_haze.wgsl`.
    fn place(&self, above: f64) -> f64 {
        let (low, high) = (f64::from(self.low), f64::from(self.high));
        let log =
            |end: usize, metres: f64| libm::log1p(f64::from(self.thick[end]) * metres.max(0.0));
        let whole = log(0, low - high);
        (whole - log(0, above - high) + log(1, low - above))
            / (whole + log(1, low - high)).max(1e-9)
    }

    /// The metres above each of them.
    pub fn all(&self) -> [f64; TALL] {
        std::array::from_fn(|i| {
            let wanted = i as f64 / (TALL - 1) as f64;
            let (mut high, mut low) = (f64::from(self.high), f64::from(self.low));
            for _ in 0..60 {
                let middle = 0.5 * (high + low);
                if self.place(middle) > wanted {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            0.5 * (high + low)
        })
    }
}

/// The light of the map of a sky in one direction.
fn map_of(sky: &Sky, towards: Vec3) -> Row {
    between(square(towards), sky.side as i32, |x, y| {
        sky.pixels[y * sky.side as usize + x].0
    })
}

/// The light of a sky on a ring around straight up, for each order of the angle around, by bands.
type Ring = [[[f64; 2]; 4]; ORDERS];

/// The rings of a sky for all nodes, and those of the ground.
fn rings_of(sky: &Sky) -> [Vec<Ring>; 2] {
    const TRIES: usize = 4;
    const STEPS: usize = 64;
    let ring = |side: f64, low: f64, weight: f64| {
        let mut ring: Ring = [[[0.0; 2]; 4]; ORDERS];
        for a in 0..STEPS {
            let turn = 2.0 * PI * (a as f64 + 0.5) / STEPS as f64;
            let mut light = [0.0_f64; 4];
            for t in 0..TRIES {
                let up = low + weight * (t as f64 + 0.5) / TRIES as f64;
                let there = map_of(sky, direction(side * up, turn));
                for band in 0..4 {
                    light[band] += f64::from(there[band]) / (TRIES * STEPS) as f64;
                }
            }
            for (m, bands) in ring.iter_mut().enumerate() {
                let (sin, cos) = libm::sincos(m as f64 * turn);
                let scale = if m == 0 { 1.0 } else { 2.0 };
                for (parts, light) in bands.iter_mut().zip(light) {
                    parts[0] += scale * cos * light;
                    parts[1] += scale * sin * light;
                }
            }
        }
        ring
    };
    let mut low = 0.0;
    let nodes: Vec<[f64; 2]> = (gauss(N).iter())
        .map(|(_, weight)| {
            let from = low;
            low += weight;
            [from, *weight]
        })
        .collect();
    // Pictures wait for this.
    std::thread::scope(|scope| {
        let ring = &ring;
        [1.0, -1.0]
            .map(|side| {
                let work = |some: &[[f64; 2]]| {
                    let some = some.to_vec();
                    scope.spawn(move || -> Vec<Ring> {
                        some.iter()
                            .map(|[low, weight]| ring(side, *low, *weight))
                            .collect()
                    })
                };
                nodes.chunks(N.div_ceil(3)).map(work).collect::<Vec<_>>()
            })
            .map(|work| {
                (work.into_iter())
                    .flat_map(|work| work.join().expect("nothing in it can fail"))
                    .collect()
            })
    })
}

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
            let whole_depth = out * above(&row, bottom_of(&row));
            Band {
                out,
                whole,
                keeps,
                moments,
                modes: (0..ORDERS)
                    .map(|m| Mode::new(m, keeps, &moments, &nodes, whole_depth))
                    .collect(),
                whole_depth,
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

    /// The metres of the thickest haze below a height with so many above it, down to the ground.
    fn below(&self, over: f64) -> f64 {
        (above(&self.row, bottom_of(&self.row)) - over).max(0.0)
    }

    /// The metres of the thickest haze above a height.
    fn over(&self, height: f32) -> f64 {
        above(&self.row, f64::from(height).max(bottom_of(&self.row)))
    }

    /// For a table that is good between two heights.
    pub fn span(&self, low: f32, high: f32) -> Span {
        let out = self.bands.iter().map(|band| band.out).sum::<f64>() / 4.0;
        // So deep, haze without a ground is as bright as further down.
        let (deep, near_ground) = if self.row.bottom > NOWHERE {
            (f64::INFINITY, CLOSER)
        } else {
            (40.0 / out, 0.0)
        };
        Span {
            low: self.over(low).min(self.over(high) + deep) as f32,
            high: self.over(high) as f32,
            thick: [CLOSER, near_ground].map(|v| (v * out) as f32),
        }
    }

    /// The light at some heights, given by the metres of the thickest haze above them, by directions up and around.
    /// It doesn't have the light that comes straight through, or that goes on nearly straight: a ray works those out
    /// itself.
    ///
    /// Also returns how bright the ground is under the haze, over how bright the sky shows it: by as much, less
    /// light gets there.
    #[cfg(test)]
    pub fn light(&self, sky: &Sky, heights: &[f64]) -> (Vec<Row>, Bands) {
        self.light_of(sky, &rings_of(sky), sky.sunlight(), heights)
    }

    /// The same for a sky with another Sun, or without any.
    fn light_of(
        &self,
        sky: &Sky,
        rings: &[Vec<Ring>; 2],
        sun: Option<Sun>,
        heights: &[f64],
    ) -> (Vec<Row>, Bands) {
        let nodes = gauss(N);
        // If it is up: the light on a surface that faces it, its height, and the angle around.
        let sun = sun.filter(|sun| sun.towards.normalize_or_zero().y > 1e-3);
        let sun = sun.map(|sun| {
            let towards = sun.towards.normalize_or_zero().as_dvec3();
            (sun.light.0.map(f64::from), towards)
        });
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
            .flat_map(|up| turns.iter().map(|turn| map_of(sky, direction(*up, *turn))))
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

        // How bright the ground is, and the light at each height, up and around.
        let of_band = |band: usize, known: &Band| {
            let mut lights = vec![0.0_f32; heights.len() * UPS * AROUNDS];
            let from_sun = sun.map(|(light, towards)| (light[band], towards.y));
            let part = known.ground(&nodes, from_sun, |side, i| rings[side][i][0][band][0]);
            // With the harmonics of each direction, for each order around: the light that fades, and the Sun's.
            let steep_sun = sun.map(|(_, towards)| known.steep(1.0 / towards.y));
            let mut parts = vec![];
            for (m, mode) in known.modes.iter().enumerate() {
                let [mut top, mut ground] = [0, 1].map(|side| -> [[f64; 2]; N] {
                    std::array::from_fn(|i| rings[side][i][m][band])
                });
                if known.whole_depth == f64::INFINITY {
                    // There is none.
                    ground = [[0.0; 2]; N];
                }
                ground = ground.map(|light| light.map(|v| v * part));
                let mut twice = [[0.0; ORDERS]; 2];
                if let (Some((light, towards)), Some(steep)) = (sun, steep_sun) {
                    let turn = m as f64 * libm::atan2(towards.z, towards.x);
                    let (sin, cos) = libm::sincos(turn);
                    let ([down, up], by_order) = known.of_sun(m, mode, &nodes, steep, towards.y);
                    let left = libm::exp(-steep * known.whole_depth);
                    for (side, wave) in [cos, sin].into_iter().enumerate() {
                        for i in 0..N {
                            top[i][side] -= light[band] * wave * down[i];
                            ground[i][side] -= light[band] * wave * up[i] * left;
                        }
                        twice[side] = by_order.map(|v| v * light[band] * wave);
                    }
                }
                // Those that begin at the top, and those that begin at the ground.
                let amounts: [[[f64; 2]; N]; 2] = [1.0, -1.0].map(|sign| {
                    std::array::from_fn(|n| {
                        [0, 1].map(|side| {
                            (0..N)
                                .map(|i| {
                                    let (a, b) = (top[i][side], ground[i][side]);
                                    mode.sums[n][i] * (a + b)
                                        + sign * mode.differences[n][i] * (a - b)
                                })
                                .sum()
                        })
                    })
                });
                parts.push((amounts, twice));
            }
            for (r, up) in ups.iter().enumerate() {
                let steep = 1.0 / up.abs();
                // Of light that fades from the top on.
                let way = |fades: f64, [over, under]: [f64; 2]| {
                    if *up > 0.0 {
                        from_above(fades, steep, over)
                    } else {
                        from_below(fades, steep, over, under)
                    }
                };
                // Of light that fades from the ground on.
                let way_up = |fades: f64, [over, under]: [f64; 2]| {
                    if under == f64::INFINITY {
                        0.0
                    } else if *up > 0.0 {
                        from_below(fades, steep, under, over)
                    } else {
                        from_above(fades, steep, under)
                    }
                };
                // By height and order around.
                let mut sums = vec![[[0.0_f64; 2]; ORDERS]; heights.len()];
                for (m, mode) in known.modes.iter().enumerate() {
                    let [shape, turned] = [legendre(m, *up), legendre(m, -*up)];
                    let [sent, sent_up]: [[f64; N]; 2] = [&shape, &turned]
                        .map(|shape| std::array::from_fn(|n| dot(&mode.parts[n], shape)));
                    let ([amounts, amounts_up], twice) = &parts[m];
                    let from_sun = [dot(&twice[0], &shape), dot(&twice[1], &shape)];
                    for (sum, height) in sums.iter_mut().zip(heights) {
                        let depths = [*height, self.below(*height)].map(|v| known.out * v);
                        for n in 0..N {
                            let much = sent[n] * way(mode.fades[n], depths);
                            let much_up = sent_up[n] * way_up(mode.fades[n], depths);
                            for side in 0..2 {
                                sum[m][side] +=
                                    amounts[n][side] * much + amounts_up[n][side] * much_up;
                            }
                        }
                        if let Some(fades) = steep_sun {
                            let much = way(fades, depths);
                            sum[m][0] += from_sun[0] * much;
                            sum[m][1] += from_sun[1] * much;
                        }
                    }
                }
                for (h, height) in heights.iter().enumerate() {
                    let metres = [*height, self.below(*height)];
                    let depths = metres.map(|v| known.out * v);
                    // What only turned a little, on its way from the sky or the ground.
                    let to_there = usize::from(*up < 0.0);
                    let turned = (libm::exp(-steep * depths[to_there])
                        - libm::exp(-steep * known.whole * metres[to_there]))
                        * if *up > 0.0 { 1.0 } else { part };
                    let once = steep_sun.map_or(0.0, |fades| {
                        known.keeps * sun.map_or(0.0, |(light, _)| light[band]) * way(fades, depths)
                    });
                    for a in 0..AROUNDS {
                        let mut light = 0.0;
                        for m in 0..ORDERS {
                            light +=
                                sums[h][m][0] * waves[m][a][0] + sums[h][m][1] * waves[m][a][1];
                        }
                        light += once * lobe_there[r * AROUNDS + a]
                            + turned * f64::from(sky_there[r * AROUNDS + a][band]);
                        lights[(h * UPS + r) * AROUNDS + a] = light.max(0.0) as f32;
                    }
                }
            }
            (part as f32, lights)
        };
        let mut rows = vec![[0.0_f32; 4]; heights.len() * UPS * AROUNDS];
        let mut dark = [1.0_f32; 4];
        // This takes a few milliseconds, and pictures wait for it.
        std::thread::scope(|scope| {
            let of_band = &of_band;
            let work: Vec<_> = (self.bands.iter().enumerate())
                .map(|(band, known)| scope.spawn(move || of_band(band, known)))
                .collect();
            for (band, work) in work.into_iter().enumerate() {
                let (part, lights) = work.join().expect("nothing in it can fail");
                dark[band] = part;
                for (row, light) in rows.iter_mut().zip(lights) {
                    row[band] = light;
                }
            }
        });
        (rows, Bands(dark))
    }
}

/// The light of far haze under one sky, or under one on its way to another.
#[derive(Clone, Debug)]
pub(crate) struct Far {
    /// From [`Mist::light`].
    pub rows: Vec<Row>,
    pub ground: Bands,
    /// The mean luminance from all sides in the middle, and what of that comes from the Sun.
    all: f32,
    by_sun: f32,
}

impl Far {
    pub fn new(mist: &Mist, sky: &Sky, heights: &[f64; TALL]) -> Self {
        let rings = rings_of(sky);
        let (rows, ground) = mist.light_of(sky, &rings, sky.sunlight(), heights);
        let mean = |rows: &[Row]| {
            let of = |(r, row): (usize, &Row)| {
                // Rows of directions are closer together near the horizon.
                let wide = up_of(r / AROUNDS).abs().sqrt() as f32;
                wide * Bands(*row).luminance()
            };
            rows.iter().enumerate().map(of).sum::<f32>()
        };
        let all = mean(&rows[TALL / 2 * UPS * AROUNDS..][..UPS * AROUNDS]);
        let by_sun = if sky.sun.is_some() {
            let height = &heights[TALL / 2..=TALL / 2];
            all - mean(&mist.light_of(sky, &rings, None, height).0)
        } else {
            0.0
        };
        Self {
            rows,
            ground,
            all,
            by_sun: by_sun.max(0.0),
        }
    }

    /// Light goes over from one sky to another as evenly as these do.
    pub fn mix(&self, other: &Self, share: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * share;
        let row = |a: &Row, b: &Row| std::array::from_fn(|i| mix(a[i], b[i]));
        Self {
            rows: (self.rows.iter().zip(&other.rows))
                .map(|(a, b)| row(a, b))
                .collect(),
            ground: Bands(row(&self.ground.0, &other.ground.0)),
            all: mix(self.all, other.all),
            by_sun: mix(self.by_sun, other.by_sun),
        }
    }

    /// The part of its light that comes from the Sun.
    pub fn sunny(&self) -> f32 {
        self.by_sun / self.all.max(1e-30)
    }
}

impl Band {
    /// How bright the ground is under all of this haze, over how bright it is without. The light from the Sun and
    /// the height of it are of the Sun, and `light` is that of the sky (0) and the ground (1) by nodes.
    fn ground(
        &self,
        nodes: &[(f64, f64)],
        sun: Option<(f64, f64)>,
        light: impl Fn(usize, usize) -> f64,
    ) -> f64 {
        if self.whole_depth == f64::INFINITY {
            return 1.0;
        }
        let mode = &self.modes[0];
        let falls = |down: &dyn Fn(usize) -> f64| -> f64 {
            (0..N)
                .map(|i| 2.0 * PI * nodes[i].1 * nodes[i].0 * down(i))
                .sum()
        };
        // What goes down at the ground, if so much comes in from above and below.
        let arrives = |top: [f64; N], ground: [f64; N]| -> f64 {
            let by = |sign: f64| -> [f64; N] {
                std::array::from_fn(|n| {
                    (0..N)
                        .map(|i| {
                            mode.sums[n][i] * (top[i] + ground[i])
                                + sign * mode.differences[n][i] * (top[i] - ground[i])
                        })
                        .sum()
                })
            };
            let (from_top, from_ground) = (by(1.0), by(-1.0));
            falls(&|i| {
                (0..N)
                    .map(|n| {
                        mode.ahead[i][n]
                            * libm::exp(-mode.fades[n] * self.whole_depth)
                            * from_top[n]
                            + mode.back[i][n] * from_ground[n]
                    })
                    .sum()
            })
        };
        let mut clear = falls(&|i| light(0, i));
        let mut top: [f64; N] = std::array::from_fn(|i| light(0, i));
        let mut ground = [0.0; N];
        let mut under = 0.0;
        if let Some((shines, up)) = sun {
            let steep = self.steep(1.0 / up);
            let ([down, back], _) = self.of_sun(0, mode, nodes, steep, up);
            let left = shines * libm::exp(-steep * self.whole_depth);
            for i in 0..N {
                top[i] -= shines * down[i];
                ground[i] -= left * back[i];
            }
            clear += shines * up;
            under = left * up + left * falls(&|i| down[i]);
        }
        under += arrives(top, ground);
        // The ground lights the haze, and that the ground.
        let again = arrives([0.0; N], std::array::from_fn(|i| light(1, i)));
        if clear - again <= 0.0 {
            return 1.0;
        }
        (under / (clear - again)).clamp(0.0, 1.0)
    }

    /// How steeply the Sun shines, but never as something that fades just like that.
    fn steep(&self, steep: f64) -> f64 {
        let same = self
            .modes
            .iter()
            .flat_map(|mode| mode.fades)
            .any(|fades| (fades / steep - 1.0).abs() < 1e-5);
        if same { steep * 1.0001 } else { steep }
    }

    /// Light that the haze has turned, from a Sun of 1 that fades like `exp(-steep * depth)`: what goes down in
    /// the nodes, what goes up, and what is sent on after that by harmonics. The first turn isn't in the last one.
    fn of_sun(
        &self,
        m: usize,
        mode: &Mode,
        nodes: &[(f64, f64)],
        steep: f64,
        up: f64,
    ) -> ([[f64; N]; 2], [f64; ORDERS]) {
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
            [1.0, -1.0].map(|sign| std::array::from_fn(|i| (sum[i] + sign * difference[i]) / 2.0)),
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
    use crate::HazeKind;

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

    /// The mean light from some directions, without what comes straight from the Sun or the sky, by random walks.
    /// The ground is `dark` times as bright as the sky shows it.
    fn walks(
        haze: &Haze,
        sky: &Sky,
        dark: f64,
        height: f64,
        count: usize,
        from: impl Fn(&mut Dice) -> Vec3,
    ) -> f64 {
        let row = haze.row();
        let lobes = crate::haze::lobes(f64::from(haze.drops));
        let (out, keeps) = (f64::from(row.out.0[1]), f64::from(row.keeps.0[1]));
        let mist = Mist::new(haze);
        let sun = sky.sun.expect("it shines");
        let sun_towards = sun.towards.normalize().as_dvec3();
        let mut dice = Dice(7);
        let mut sum = 0.0;
        for _ in 0..count {
            let mut along = from(&mut dice).as_dvec3();
            // Metres of the thickest haze above.
            let mut above = mist.over(height as f32);
            let whole = above + mist.below(above);
            let mut left = 1.0;
            for i in 0..2000 {
                let far = -libm::log(1.0 - dice.roll()) / out;
                above -= far * along.y;
                if above <= 0.0 || above >= whole {
                    if i > 0 {
                        let part = if along.y < 0.0 { dark } else { 1.0 };
                        sum += left * part * f64::from(sky.light_from(along.as_vec3()).0[1]);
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
    fn far_haze_goes_over_with_the_sky() {
        let mist = Mist::new(&Haze::fog(40.0).down_to(-5.0));
        let heights = mist.span(-5.0, 20.0).all();
        let day = sky();
        let dull = Sky::from_fn(32, |towards| Bands([300.0 + 200.0 * towards.z; 4]));
        let far = |sky: &Sky| Far::new(&mist, sky, &heights);
        let (a, b) = (far(&day), far(&dull));
        let (mixed, real) = (a.mix(&b, 0.3), far(&day.mix(&dull, 0.3)));
        for (x, y) in mixed.rows.iter().zip(&real.rows) {
            // The ground has the light of the map times how much gets there, and both of them change.
            assert!((x[1] - y[1]).abs() <= 1e-2 * y[1], "{x:?} and {y:?}");
        }
        // What the Sun brings is what is missing without it.
        let sunny = [&a, &mixed, &real, &b].map(Far::sunny);
        println!("{sunny:?} of the light comes from the Sun");
        assert!((sunny[1] / sunny[2] - 1.0).abs() < 5e-3 && sunny[3] == 0.0);
        let dark = Sky {
            sun: day.sun,
            ..Sky::from_fn(32, |_| Bands::NONE)
        };
        assert!((far(&dark).sunny() - 1.0).abs() < 1e-6);
        assert!((0.3..0.95).contains(&sunny[0]) && sunny[1] < sunny[0]);
    }

    #[test]
    fn far_haze_is_as_bright_as_random_walks_say() {
        let sky = sky();
        let thin = Haze::of(HazeKind::City, 300.0).up_to(30.0, 20.0);
        let smoke = Haze {
            sends: Bands([0.05; 4]),
            takes: Bands([0.01; 4]),
            drops: 0.5,
            ..Haze::fog(40.0).up_to(10.0, 10.0)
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
            ("thin over a ground", thin.down_to(-1.0)),
            ("smoke over a ground", smoke.down_to(-1.0)),
            ("fog over a ground", fog.down_to(-5.0)),
        ] {
            let mist = Mist::new(&haze);
            for height in [0.0_f32, 25.0] {
                let (table, dark) = mist.light(&sky, &[mist.over(height)]);
                let dark = f64::from(dark.0[1]);
                for (r, a) in [(4, 3), (12, 20), (17, 9), (22, 28), (30, 10)] {
                    let up = up_of(r);
                    let from = direction(up, 2.0 * PI * (a as f64 + 0.5) / AROUNDS as f64);
                    let truth = walks(&haze, &sky, dark, f64::from(height), 200_000, |_| from);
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

    /// Between two heights of the table, a shader takes the mean of both.
    #[test]
    fn heights_are_close_enough_together() {
        let sky = sky();
        let dust = Haze::of(HazeKind::City, 60.0).up_to(20.0, 20.0);
        let fog = |sight| Haze::fog(sight).up_to(20.0, 20.0);
        for (name, haze) in [
            ("15 m", fog(15.0)),
            ("60 m", fog(60.0)),
            ("1 km", fog(1000.0)),
            ("smoke", dust),
            ("15 m over a ground", fog(15.0).down_to(-50.0)),
            ("60 m over a ground", fog(60.0).down_to(-50.0)),
            ("60 m over a close ground", fog(60.0).down_to(-1.0)),
            ("smoke over a ground", dust.down_to(-1.0)),
        ] {
            let mist = Mist::new(&haze);
            for radius in [20.0, 200.0, 5000.0] {
                let span = mist.span(-radius, radius);
                let table = mist.light(&sky, &span.all()).0;
                let (mut worst, mut sum, mut count) = (0.0_f64, 0.0, 0.0);
                let heights = [-1.0_f32, 0.0, 2.0, 5.0, 10.0, 15.0, 19.0];
                let truth = mist.light(&sky, &heights.map(|height| mist.over(height))).0;
                let whole = truth.iter().map(|l| f64::from(l[1])).sum::<f64>() / truth.len() as f64;
                for (h, height) in heights.into_iter().enumerate() {
                    let at = span.place(mist.over(height)).clamp(0.0, 1.0) * (TALL - 1) as f64;
                    let i = (at as usize).min(TALL - 2);
                    let share = at - i as f64;
                    for k in 0..UPS * AROUNDS {
                        let light = |i: usize| f64::from(table[i * UPS * AROUNDS + k][1]);
                        let found = light(i) * (1.0 - share) + light(i + 1) * share;
                        let right = f64::from(truth[h * UPS * AROUNDS + k][1]);
                        let off = (found - right).abs() / whole;
                        worst = worst.max(off);
                        sum += off;
                        count += 1.0;
                    }
                }
                let mean = sum / count;
                println!("{name}, {radius} m: {mean:.4}, {worst:.3}");
                assert!(
                    mean < 0.03 && worst < 0.5,
                    "{name}, {radius} m: {mean} {worst}"
                );
            }
        }
    }

    /// The ground gets what the haze lets through and what it turns, and some of that light came from the ground.
    #[test]
    fn haze_darkens_the_ground_as_random_walks_say() {
        let sky = sky();
        let sun = sky.sun.expect("it shines");
        let up = f64::from(sun.towards.normalize().y);
        let shines = f64::from(sun.light.0[1]) * up;
        let any =
            |dice: &mut Dice| direction(libm::sqrt(1.0 - dice.roll()), 2.0 * PI * dice.roll());
        for (sends, takes, drops, sight) in [
            (0.05, 0.01, 0.5, "smoke"),
            (0.05, 0.0, 4.0, "fog"),
            (0.004, 0.0, 4.0, "thin fog"),
            (0.4, 0.0, 4.0, "thick fog"),
        ] {
            let haze = Haze {
                sends: Bands([sends; 4]),
                takes: Bands([takes; 4]),
                drops,
                ..Haze::fog(40.0).up_to(10.0, 10.0).down_to(-1.0)
            };
            let mist = Mist::new(&haze);
            let dark = f64::from(mist.light(&sky, &[mist.over(0.0)]).1.0[1]);
            let depth = f64::from(haze.row().out.0[1]) * mist.over(-1.0);
            let mut dice = Dice(3);
            let (mut clear, mut straight) = (0.0, 0.0);
            let count = 200_000;
            for _ in 0..count {
                let from = any(&mut dice);
                let light = PI / f64::from(count) * f64::from(sky.light_from(from).0[1]);
                clear += light;
                straight += light * libm::exp(-depth / f64::from(from.y));
            }
            clear += shines;
            straight += shines * libm::exp(-depth / up);
            let turned = PI * walks(&haze, &sky, dark, -1.0, count as usize, any);
            let truth = (straight + turned) / clear;
            println!("{sight}: {dark:.4} for {truth:.4}");
            assert!(
                (dark / truth - 1.0).abs() < 0.02,
                "{sight}: {dark} for {truth}"
            );
        }
    }

    /// White haze under a white sky is as white from everywhere.
    #[test]
    fn white_haze_far_away_vanishes_under_a_white_sky() {
        let mist = Mist::new(&Haze::fog(30.0));
        let sky = Sky::even(Bands::ALL);
        for (r, row) in mist
            .light(&sky, &[mist.over(5.0)])
            .0
            .chunks(AROUNDS)
            .enumerate()
        {
            let up = up_of(r);
            let straight = if up > 0.0 {
                libm::exp(-mist.bands[0].whole * mist.over(5.0) / up)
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
