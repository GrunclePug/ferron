//! A layer of clouds on the map of the sky.
//!
//! Each piece of cloud is a flat slab of drops with its own depth. How much light such a slab lets through and
//! sends back in each direction is worked out once, for light that is scattered as often as it likes (adding
//! and doubling, van de Hulst 1963, Hansen 1971). Light that was scattered only once keeps the exact glow of the
//! drops, so thin edges of clouds shine around the Sun.

use std::f32::consts::PI;

use glam::{Vec2, Vec3};

use super::dome::Spread;
use super::gases::GROUND;
use super::haze::{Drops, legendre};
use super::orders::gauss;
use super::{Air, Level};
use crate::Sun;

/// A layer of clouds. The eye has to be below it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clouds {
    /// The part of the layer that has clouds, from 0 to 1.
    pub cover: f32,
    /// How deep the clouds are on average: what gets straight through is e to the power of minus this. Thin
    /// ones have 1 to 5, those that bring rain 30 and more.
    pub depth: f32,
    /// How high the layer is above the sea in metres.
    pub height: f32,
    /// How large the largest clouds are in metres.
    pub size: f32,
    /// How far the wind has moved them, in metres to the east and to the south.
    pub drift: Vec2,
    /// Clouds with another number have another shape, and between numbers one becomes the other. One that grows by
    /// 1 in half an hour looks natural.
    pub age: f32,
}

impl Default for Clouds {
    fn default() -> Self {
        Self {
            cover: 0.4,
            depth: 12.0,
            height: 1500.0,
            size: 2500.0,
            drift: Vec2::ZERO,
            age: 0.0,
        }
    }
}

impl Clouds {
    /// How deep the cloud is at a place, in metres to the east and to the south. Lumps smaller than `fine`
    /// metres may be left out.
    fn depth_at(&self, place: Vec2, fine: f32, edge: f32, mean: f32) -> f32 {
        let size = self.size.max(1.0);
        let place = (place - self.drift) / size;
        let over = noise(Vec3::new(place.x, place.y, self.age), fine / size) - edge;
        if over <= 0.0 {
            0.0
        } else {
            self.depth.max(0.0) * over / mean
        }
    }

    /// Above which value of the noise there are clouds, and how far they are above it on average.
    fn edge(&self) -> (f32, f32) {
        // By halving, because the area under a bell curve has no simple inverse.
        let area = |x: f32| 0.5 * libm::erfcf(x / std::f32::consts::SQRT_2);
        let cover = self.cover.clamp(0.0, 1.0);
        let (mut low, mut high) = (-3.0, 4.0);
        for _ in 0..30 {
            let middle = (low + high) / 2.0;
            if area(middle) > cover {
                low = middle
            } else {
                high = middle
            }
        }
        let bell = libm::expf(-0.5 * low * low) / (2.0 * PI).sqrt();
        (low, (bell / area(low) - low).max(1e-3))
    }
}

/// Even noise with a mean of 0 and a mean square of 1, whose lumps have a size of about 1 and less, down to
/// `fine`.
fn noise(at: Vec3, fine: f32) -> f32 {
    let (mut sum, mut high, mut size, mut place) = (0.0, 4.05, 1.0, at);
    for octave in 0..5 {
        sum += lumps(place, octave) * high;
        high *= 0.6;
        size *= 0.5;
        if size < fine {
            break;
        }
        // Turned a little each time, so that the grids don't line up.
        let (x, z) = (1.6 * place.x + 1.2 * place.y, 1.6 * place.y - 1.2 * place.x);
        place = Vec3::new(x, z, place.z * 1.6);
    }
    sum
}

/// Lumps between random slopes on a grid (Perlin 2002).
#[inline]
fn lumps(at: Vec3, seed: u32) -> f32 {
    let down = |x: f32| {
        let i = x as i32;
        i - i32::from(i as f32 > x)
    };
    let corner = [down(at.x), down(at.y), down(at.z)];
    let part = at - Vec3::new(corner[0] as f32, corner[1] as f32, corner[2] as f32);
    let soft = part * part * part * (part * (part * 6.0 - 15.0) + 10.0);
    // Each number of a corner is mixed by itself first, so that all eight are quick.
    let along = |i: i32, by: u32| (i as u32).wrapping_mul(by);
    let slope = |x: i32, y: i32, z: i32| {
        let mut mixed = along(corner[0] + x, 0x8da6_b343)
            ^ along(corner[1] + y, 0xd816_3841)
            ^ along(corner[2] + z, 0xcb1a_b31f)
            ^ seed.wrapping_mul(0x9e37_79b9);
        mixed = (mixed ^ (mixed >> 15)).wrapping_mul(0x85eb_ca6b);
        mixed = (mixed ^ (mixed >> 13)).wrapping_mul(0xc2b2_ae35);
        let number = |shift: u32| ((mixed >> shift) & 0x3ff) as f32 * (2.0 / 1023.0) - 1.0;
        number(2) * (part.x - x as f32)
            + number(12) * (part.y - y as f32)
            + number(22) * (part.z - z as f32)
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y: i32, z: i32| mix(slope(0, y, z), slope(1, y, z), soft.x);
    let sheet = |z: i32| mix(row(0, z), row(1, z), soft.y);
    mix(sheet(0), sheet(1), soft.z)
}

/// Directions on each side of the slab.
const N: usize = 16;
/// Depths, each √2 times the one before.
const DEPTHS: usize = 26;
const FIRST: f32 = 0.0625;

/// The cosine of the lowest angle at which light meets a layer.
const SIDES: f32 = 0.1;

type Matrix = Box<[[f64; N]; N]>;

/// What slabs of drops do with light, by their depth and by the cosines of directions with straight up.
#[derive(Clone, Debug)]
pub(super) struct Slab {
    /// Cosines, falling, and their weights.
    ups: [f32; N],
    table: Vec<Depth>,
    /// The part of light that goes nearly straight on from a drop, and counts as not scattered at all.
    peak: f32,
    drops: Drops,
}

/// For one depth: what comes out, by where it goes (first) and where it came from.
#[derive(Clone, Debug)]
struct Depth {
    /// For each lux of a beam: light scattered at least twice, through the slab.
    through: [[f32; N]; N],
    /// For each lux of a beam: light that is sent back.
    returns: [[f32; N]; N],
    /// For even light of 1 from above, without what isn't scattered.
    from_above: [f32; N],
    /// For even light of 1 from below, what comes back.
    from_below: [f32; N],
    /// The part of a beam that gets through in any way.
    passes: [f32; N],
    /// The part of even light that gets sent back.
    back: f32,
}

impl Slab {
    pub fn new() -> Self {
        let drops = Drops::cloud();
        let nodes = gauss(N);
        let moments: Vec<f64> = (0..=2 * N)
            .map(|order| drops.glow_550.moment(order))
            .collect();
        let peak = moments[2 * N];
        let shape = |a: f64, b: f64| -> f64 {
            (0..2 * N)
                .map(|l| {
                    let part = (moments[l] - peak) / (1.0 - peak);
                    (2 * l + 1) as f64 * part * legendre(l, a) * legendre(l, b)
                })
                .sum()
        };
        let empty = || Box::new([[0.0; N]; N]);
        let (mut on, mut back) = (empty(), empty());
        for i in 0..N {
            for j in 0..N {
                on[i][j] = shape(nodes[i].0, nodes[j].0);
                back[i][j] = shape(nodes[i].0, -nodes[j].0);
            }
        }
        // The quadrature is exact up to rounding for all of these, so no light is made.
        let slabs = |root: f64| -> Vec<Depth> {
            const THIN: i32 = 14;
            // The slab's own depth, without the light that goes nearly straight on.
            let mut depth =
                f64::from(FIRST) * root * (1.0 - peak) / libm::pow(2.0, f64::from(THIN));
            let (mut r, mut t) = (empty(), empty());
            for i in 0..N {
                let taken = -libm::expm1(-depth / nodes[i].0);
                for j in 0..N {
                    r[i][j] = taken * nodes[j].1 * back[i][j] / 2.0;
                    t[i][j] = taken * nodes[j].1 * on[i][j] / 2.0;
                }
                t[i][i] += 1.0 - taken;
            }
            let mut found = Vec::new();
            for step in 0..THIN + (DEPTHS / 2) as i32 {
                if step >= THIN {
                    found.push(Depth::new(&r, &t, &on, depth, &nodes));
                }
                // Light may go back and forth between both halves for as long as it likes.
                let between = invert(&add(&one(), &times(&r, &r), -1.0));
                let into = times(&t, &between);
                let more = times(&into, &times(&r, &t));
                t = times(&into, &t);
                r = add(&r, &more, 1.0);
                depth *= 2.0;
            }
            found
        };
        let (even, odd) = (slabs(1.0), slabs(std::f64::consts::SQRT_2));
        Self {
            ups: std::array::from_fn(|i| nodes[i].0 as f32),
            table: even
                .into_iter()
                .zip(odd)
                .flat_map(|(a, b)| [a, b])
                .collect(),
            peak: peak as f32,
            drops,
        }
    }

    /// Between which depths and with which shares a depth is.
    fn row(&self, depth: f32) -> (&Depth, f32, &Depth, f32) {
        let at = 2.0 * libm::log2f(depth.max(1e-6) / FIRST);
        if at <= 0.0 {
            // Thinner ones do as much less.
            return (&self.table[0], depth / FIRST, &self.table[1], 0.0);
        }
        let at = at.min(DEPTHS as f32 - 1.001);
        let (i, share) = (at as usize, at.fract());
        (&self.table[i], 1.0 - share, &self.table[i + 1], share)
    }

    /// The place of a cosine among the directions.
    fn column(&self, up: f32) -> (usize, f32) {
        let i = self.ups.partition_point(|at| *at < up).clamp(1, N - 1) - 1;
        (
            i,
            ((up - self.ups[i]) / (self.ups[i + 1] - self.ups[i])).clamp(0.0, 1.0),
        )
    }

    /// The part of a beam that gets through a slab in any way, and that of even light that it sends back.
    fn passes(&self, depth: f32, up: f32) -> (f32, f32) {
        let (j, y) = self.column(up);
        let (a, x, b, z) = self.row(depth);
        let loses =
            |slab: &Depth| 1.0 - (slab.passes[j] + (slab.passes[j + 1] - slab.passes[j]) * y);
        (1.0 - loses(a) * x - loses(b) * z, a.back * x + b.back * z)
    }

    /// What one sees from below, in a direction with a cosine.
    fn seen(&self, depth: f32, up: f32, beam: f32) -> Seen {
        let ((i, x), (j, y)) = (self.column(up), self.column(beam));
        let mut seen = Seen {
            behind: libm::expf(-depth * (1.0 - self.peak) / up.max(0.01)),
            ..Seen::default()
        };
        let (a, first, b, second) = self.row(depth);
        for (slab, share) in [(a, first), (b, second)] {
            for (i, share) in [(i, share * (1.0 - x)), (i + 1, share * x)] {
                let pair = |row: &[f32; N]| (row[j] + (row[j + 1] - row[j]) * y) * share;
                seen.through += pair(&slab.through[i]);
                seen.returns += pair(&slab.returns[i]);
                seen.from_above += slab.from_above[i] * share;
                seen.from_below += slab.from_below[i] * share;
            }
        }
        seen
    }

    /// Light for each lux of a beam and for each steradian that a drop would scatter it into, scattered once.
    fn once(&self, depth: f32, up: f32, beam: f32) -> f32 {
        once(depth * (1.0 - self.peak), up, beam) / (1.0 - self.peak)
    }

    pub fn spread(&self, radius: f64) -> Spread {
        Spread::new(&self.drops.glow_550, radius)
    }
}

/// How bright a slab looks from below.
#[derive(Clone, Copy, Debug, Default)]
struct Seen {
    /// For each lux of a beam from above that was scattered at least twice, and from a beam from below.
    through: f32,
    returns: f32,
    /// For even light of 1 from above and from below.
    from_above: f32,
    from_below: f32,
    /// The part of what is behind it that comes through.
    behind: f32,
}

/// Light that a slab scatters once, from one direction into another on its other side.
fn once(depth: f32, up: f32, beam: f32) -> f32 {
    let (up, beam) = (up.max(0.01), beam.max(0.01));
    if (up - beam).abs() < 1e-3 * beam {
        return depth / beam * libm::expf(-depth / beam);
    }
    beam / (beam - up) * (libm::expf(-depth / beam) - libm::expf(-depth / up))
}

impl Depth {
    fn new(r: &Matrix, t: &Matrix, on: &Matrix, depth: f64, nodes: &[(f64, f64)]) -> Self {
        let left = |i: usize| libm::exp(-depth / nodes[i].0);
        let two_pi = 2.0 * std::f64::consts::PI;
        let flux: f64 = nodes.iter().map(|(up, weight)| up * weight).sum();
        Self {
            through: std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let straight = if i == j { left(i) } else { 0.0 };
                    let single =
                        f64::from(once(depth as f32, nodes[i].0 as f32, nodes[j].0 as f32));
                    let all = (t[i][j] - straight) / (two_pi * nodes[j].1);
                    (all - single * on[i][j] / (2.0 * two_pi)).max(0.0) as f32
                })
            }),
            returns: std::array::from_fn(|i| {
                std::array::from_fn(|j| (r[i][j] / (two_pi * nodes[j].1)) as f32)
            }),
            from_above: std::array::from_fn(|i| (t[i].iter().sum::<f64>() - left(i)) as f32),
            from_below: std::array::from_fn(|i| r[i].iter().sum::<f64>() as f32),
            passes: std::array::from_fn(|j| {
                let out: f64 = (0..N).map(|i| nodes[i].0 * nodes[i].1 * t[i][j]).sum();
                (out / (nodes[j].0 * nodes[j].1)) as f32
            }),
            back: ((0..N)
                .map(|i| nodes[i].0 * nodes[i].1 * r[i].iter().sum::<f64>())
                .sum::<f64>()
                / flux) as f32,
        }
    }
}

fn one() -> Matrix {
    let mut one = Box::new([[0.0; N]; N]);
    for (i, row) in one.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    one
}

fn add(a: &Matrix, b: &Matrix, times: f64) -> Matrix {
    let mut sum = a.clone();
    for (sum, b) in sum.iter_mut().flatten().zip(b.iter().flatten()) {
        *sum += b * times;
    }
    sum
}

fn times(a: &Matrix, b: &Matrix) -> Matrix {
    let mut found = Box::new([[0.0; N]; N]);
    for (found, a) in found.iter_mut().zip(a.iter()) {
        for (a, b) in a.iter().zip(b.iter()) {
            for (found, b) in found.iter_mut().zip(b) {
                *found += a * b;
            }
        }
    }
    found
}

/// The inverse of a matrix (Gauss and Jordan, with the largest number of each column).
fn invert(matrix: &Matrix) -> Matrix {
    let (mut left, mut right) = (matrix.clone(), one());
    for i in 0..N {
        let largest = (i..N)
            .max_by(|a, b| left[*a][i].abs().total_cmp(&left[*b][i].abs()))
            .unwrap_or(i);
        left.swap(i, largest);
        right.swap(i, largest);
        let scale = 1.0 / left[i][i];
        for j in 0..N {
            left[i][j] *= scale;
            right[i][j] *= scale;
        }
        let (from_left, from_right) = (left[i], right[i]);
        for k in 0..N {
            if k != i {
                let scale = left[k][i];
                for j in 0..N {
                    left[k][j] -= scale * from_left[j];
                    right[k][j] -= scale * from_right[j];
                }
            }
        }
    }
    right
}

impl Air {
    /// Put clouds in front of a clear sky, and in front of the lamp in it.
    pub(super) fn cover(
        &self,
        clouds: &Clouds,
        level: &Level,
        pixels: &mut [[f32; 4]],
        lamp: &mut Option<Sun>,
        source: Vec3,
        scale: [f32; 4],
    ) {
        let eye = level.dome.height as f32;
        let high = clouds.height * 1e-3 - eye;
        if high <= 0.0 || clouds.cover <= 0.0 || clouds.depth <= 0.0 {
            return;
        }
        let (edge, mean) = clouds.edge();
        let round = GROUND as f32 + eye;
        // From the eye to the layer above the round Earth, with straight up there.
        let meet = |towards: Vec3| {
            let from = round * towards.y;
            let far = high * (2.0 * round + high)
                / (from + (from * from + high * (2.0 * round + high)).sqrt());
            let at = towards * far;
            (at, (at + Vec3::Y * round) / (round + high))
        };
        let depth_at =
            |at: Vec3, fine: f32| clouds.depth_at(Vec2::new(at.x, at.z) * 1000.0, fine, edge, mean);
        // How wide a pixel is on a layer straight above, over its distance.
        let wide = 3.5 / self.kind.side as f32;
        let beam = self.beam_at(clouds.height * 1e-3);
        let light_at = |up: f32| {
            let light = beam.at(libm::asinf(up.clamp(-1.0, 1.0))).0;
            std::array::from_fn::<f32, 4, _>(|i| light[i] * scale[i])
        };

        // Light of the clear sky on flat ground.
        let mut sky = [0.0; 4];
        for (light, pixel) in pixels.iter().zip(&level.pixels) {
            for band in 0..4 {
                sky[band] += light[band] * pixel.falls;
            }
        }
        // What gets through the layer on average, at places all over it.
        let up = source.y.max(0.0);
        let (mut passes, mut even, mut back) = (0.0, 0.0, 0.0);
        const PLACES: usize = 128;
        for i in 0..PLACES {
            // Spread evenly (Roberts 2018).
            let part = |by: f32| (i as f32 * by).fract() * 40.0 * clouds.size;
            let depth = clouds.depth_at(
                Vec2::new(part(0.754_877_7), part(0.569_840_3)),
                0.0,
                edge,
                mean,
            );
            if depth > 0.0 {
                let (beam, sent_back) = self.slab.passes(depth, up);
                passes += beam;
                even += 1.0 - sent_back;
                back += sent_back;
            } else {
                passes += 1.0;
                even += 1.0;
            }
        }
        let [passes, even, back] = [passes, even, back].map(|sum: f32| sum / PLACES as f32);
        let direct = light_at(source.y).map(|light| light * up);
        // Light on the ground, with what goes up and comes back again.
        let ground: [f32; 4] = std::array::from_fn(|band| {
            (direct[band] * passes + sky[band] * even) / (1.0 - self.ground.0[band] * back)
        });
        let dimmer: [f32; 4] = std::array::from_fn(|band| {
            (ground[band] / (direct[band] + sky[band]).max(1e-20)).min(1.5)
        });

        for (light, pixel) in pixels.iter_mut().zip(&level.pixels) {
            if pixel.over <= 0.0 {
                // The ground is darker where the clouds take light.
                for band in 0..4 {
                    light[band] *= dimmer[band];
                }
                continue;
            }
            let clear = *light;
            let mut sum = [0.0; 4];
            let share = 1.0 / pixel.looks.len() as f32;
            // Of the air, the part below the clouds.
            let front: [f32; 4] = std::array::from_fn(|band| {
                let haze = 1.0 - libm::expf(-high / self.kind.haze.height() as f32);
                let air = 1.0 - libm::expf(-high / 8.0);
                libm::expf(-(pixel.air[band] * air + pixel.haze[band] * haze))
            });
            for look in &pixel.looks {
                let (at, zenith) = meet(*look);
                let up = zenith.dot(*look).max(0.02);
                let depth = if look.y > -0.01 {
                    depth_at(at, wide * 1000.0 * at.length() / up.sqrt())
                } else {
                    0.0
                };
                let beam_up = zenith.dot(source);
                let mut seen = Seen {
                    behind: 1.0,
                    ..Seen::default()
                };
                let mut lit = [0.0; 4];
                if depth > 0.0 {
                    // Clouds have sides, so light that comes along the layer still meets them.
                    let slope = beam_up.abs().max(SIDES);
                    seen = self.slab.seen(depth, up, slope);
                    let once =
                        self.slab.once(depth, up, slope) * self.cloud_spread.at(look.dot(source));
                    // When the Sun is lower than the layer, it lights the clouds from below.
                    let above = ((beam_up + SIDES) / (2.0 * SIDES)).clamp(0.0, 1.0);
                    let glow = above * (seen.through + once) + (1.0 - above) * seen.returns;
                    lit = light_at(beam_up).map(|light| light * glow);
                }
                for band in 0..4 {
                    let all = 1.0 - libm::expf(-(pixel.air[band] + pixel.haze[band]));
                    let near = ((1.0 - front[band]) / all.max(1e-6)).min(1.0);
                    // Air in front of the clouds gets as much less light as the ground.
                    let air = clear[band] * near * dimmer[band].min(1.0);
                    let behind = clear[band] * (1.0 - near);
                    let cloud = lit[band]
                        + sky[band] / PI * seen.from_above
                        + ground[band] * self.ground.0[band] / PI * seen.from_below;
                    sum[band] += (air + behind * seen.behind + cloud * front[band]) * share;
                }
            }
            *light = sum;
        }
        if let Some(sun) = lamp {
            let (at, zenith) = meet(sun.towards);
            let left = libm::expf(-depth_at(at, 0.0) / zenith.dot(sun.towards).max(0.02));
            if left < 1e-5 {
                *lamp = None;
            } else {
                sun.light = sun.light * left;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slab that takes nothing lets through or sends back all light. How much a deep one lets through has a
    /// formula (van de Hulst 1980).
    #[test]
    fn slabs_lose_no_light() {
        let slab = Slab::new();
        let g = slab.drops.glow_550.moment(1);
        println!("g {g:.4}, peak {:.4}", slab.peak);
        for depth in [0.1, 1.0, 4.0, 16.0, 64.0, 256.0] {
            let (passes, back) = slab.passes(depth, 0.5);
            // Even light: what gets through, by the light seen from below.
            let even: f32 = {
                let nodes = gauss(N);
                nodes
                    .iter()
                    .map(|(up, weight)| {
                        let seen = slab.seen(depth, *up as f32, 0.5);
                        2.0 * (up * weight) as f32 * (seen.from_above + seen.behind)
                    })
                    .sum()
            };
            // For deep slabs (van de Hulst 1980): 4/3 over depth times (1 - g) plus 1.42.
            let formula = 4.0 / 3.0 / (f64::from(depth) * (1.0 - g) + 1.42);
            println!(
                "{depth}: {passes:.4} of a beam, {even:.4} + {back:.4} of even light, deep: {formula:.4}"
            );
            assert!((even + back - 1.0).abs() < 0.01, "{depth}: {even} {back}");
            if depth >= 16.0 {
                assert!(
                    (f64::from(even) / formula - 1.0).abs() < 0.02,
                    "{depth}: {even} {formula}"
                );
            }
        }
    }

    #[test]
    fn clouds_cover_what_they_should() {
        let (mut mean, mut square) = (0.0, 0.0);
        let count = 40_000;
        let place = |i: usize| Vec2::new((i % 200) as f32, (i / 200) as f32) * 0.37;
        for i in 0..count {
            let found = noise(place(i).extend(0.3), 0.0);
            mean += found / count as f32;
            square += found * found / count as f32;
        }
        println!("mean {mean}, square {square}");
        for cover in [0.1, 0.4, 0.8, 1.0] {
            let clouds = Clouds {
                cover,
                size: 1.0,
                ..Clouds::default()
            };
            let (edge, mean) = clouds.edge();
            let depths: Vec<f32> = (0..count)
                .map(|i| clouds.depth_at(place(i), 0.0, edge, mean))
                .collect();
            let found = depths.iter().filter(|depth| **depth > 0.0).count() as f32 / count as f32;
            let deep = depths.iter().sum::<f32>() / count as f32 / found;
            println!("{cover}: {found}, deep {deep}");
            assert!((found - cover).abs() < 0.05);
            assert!((deep / clouds.depth - 1.0).abs() < 0.2);
        }
    }
}
