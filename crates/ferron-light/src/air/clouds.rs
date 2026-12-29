//! A layer of clouds on the map of the sky.
//!
//! Each piece of cloud is a flat slab of drops with its own depth. How much light such a slab lets through and
//! sends back in each direction is worked out once, for light that is scattered as often as it likes (adding
//! and doubling, van de Hulst 1963, Hansen 1971). Light that was scattered only once keeps the exact glow of the
//! drops, so thin edges of clouds shine around the Sun.

use std::f32::consts::PI;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4};

use super::dome::Spread;
use super::gases::GROUND;
use super::haze::{Drops, legendre};
use super::orders::gauss;
use super::{Air, Level};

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
    /// How tall a cloud of that depth is, in metres. At 0 they are a flat layer, which costs nearly nothing. Heaps of
    /// clouds on a fine day have 300 to 1000.
    pub tall: f32,
    /// How far the wind has moved them, in metres to the east and to the south. From about ten million metres on, `f32`
    /// has steps that one can see.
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
            tall: 0.0,
            drift: Vec2::ZERO,
            age: 0.0,
        }
    }
}

impl Clouds {
    /// The part of a place that has clouds, and how deep they are there on average. The place is in metres to the
    /// east and to the south, and `fine` metres wide.
    fn at(&self, place: Vec2, fine: f32, edge: f32, mean: f32) -> (f32, f32) {
        let size = self.size.max(1.0);
        let place = (place - self.drift) / size;
        let (value, rest) = noise(place, self.age, fine / size, edge);
        // What is smaller than the place goes up and down like a bell curve. This is how much of it is over the
        // edge, and by how much.
        let over = (value - edge) / rest;
        if over < -4.0 {
            return (0.0, 0.0);
        }
        let bell = libm::expf(-0.5 * over * over) * 0.398_942_3;
        let share = 0.5 * libm::erfcf(-over * std::f32::consts::FRAC_1_SQRT_2);
        let much = rest * (bell + over * share);
        (share, self.depth.max(0.0) * much / (share * mean))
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

/// How many times the noise gets finer, each time by a half, and lower, by this much.
const OCTAVES: u32 = 9;
const LOWER: f32 = 0.6;
const HIGHEST: f32 = 3.7087;
/// The mean square of `lumps`.
const LUMPS: f32 = 0.046_531;

/// Even noise with a mean of 0 and a mean square of 1, whose lumps have a size of about 1 and less, down to
/// `fine`. The second number is the root of the mean square of what is finer. It may end earlier where all of it
/// stays far below `edge`.
fn noise(at: Vec2, age: f32, fine: f32, edge: f32) -> (f32, f32) {
    let (mut sum, mut high, mut size) = (0.0, HIGHEST, 1.0);
    let (mut place, mut age) = (at, age);
    let mut rest = HIGHEST * HIGHEST * LUMPS / (1.0 - LOWER * LOWER);
    for octave in 0..OCTAVES {
        // They fade before they get finer than that. The largest ones are always there.
        let share = if octave == 0 {
            1.0
        } else {
            (size / fine.max(1e-9) - 1.0).clamp(0.0, 1.0)
        };
        if share <= 0.0 {
            break;
        }
        sum += lumps(place, age, octave) * high * share;
        rest = (rest - high * high * LUMPS * share * share).max(1e-6);
        if (edge - sum) * (edge - sum).abs() > 20.0 * rest {
            break;
        }
        high *= LOWER;
        size *= 0.5;
        // Turned a little each time, so that the grids don't line up.
        place = Vec2::new(1.6 * place.x + 1.2 * place.y, 1.6 * place.y - 1.2 * place.x);
        age *= 1.6;
    }
    (sum, rest.sqrt())
}

/// Lumps between random slopes on a grid (Perlin 2002), which turn with the age, each at its own speed (Perlin and
/// Neyret 2001).
#[inline]
fn lumps(at: Vec2, age: f32, seed: u32) -> f32 {
    let corner = [down(at.x), down(at.y)];
    let part = at - Vec2::new(corner[0] as f32, corner[1] as f32);
    let soft = part * part * part * (part * (part * 6.0 - 15.0) + 10.0);
    // All four corners at the same time.
    let mixed = [[0, 0], [1, 0], [0, 1], [1, 1]].map(|[x, y]| {
        let mut mixed = ((corner[0] + x) as u32).wrapping_mul(0x8da6_b343)
            ^ ((corner[1] + y) as u32).wrapping_mul(0xd816_3841)
            ^ seed.wrapping_mul(0x9e37_79b9);
        mixed = (mixed ^ (mixed >> 15)).wrapping_mul(0x85eb_ca6b);
        (mixed ^ (mixed >> 13)).wrapping_mul(0xc2b2_ae35)
    });
    // Whole turns: where a slope is at the start, and how fast it goes, in one direction or the other.
    let start = Vec4::from_array(mixed.map(|mixed| (mixed >> 16) as f32)) / 65536.0;
    let speed = Vec4::from_array(mixed.map(|mixed| (mixed & 0xffff) as f32)) / 65536.0 - 0.5;
    let turn = start + age * speed;
    let (x, y) = (part.x, part.y);
    let slopes = Vec4::new(x, x - 1.0, x, x - 1.0) * wave(turn + 0.25)
        + Vec4::new(y, y, y - 1.0, y - 1.0) * wave(turn);
    let (right, up) = (soft.x, soft.y);
    let (left, low) = (1.0 - right, 1.0 - up);
    slopes.dot(Vec4::new(left * low, right * low, left * up, right * up))
}

/// The next whole number below.
#[inline]
fn down(x: f32) -> i32 {
    let i = x as i32;
    i - i32::from(i as f32 > x)
}

/// About the sine of so many turns, within 0.001, with nothing but sums and products.
#[inline]
fn wave(turns: Vec4) -> Vec4 {
    let x = 2.0 * (turns - (turns + 0.5).floor());
    let y = 4.0 * x * (1.0 - x.abs());
    y * (0.775 + 0.225 * y.abs())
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
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Slab {
    /// Cosines, falling, and their weights.
    ups: [f32; N],
    table: Vec<Depth>,
    /// The part of light that goes nearly straight on from a drop, and counts as not scattered at all.
    peak: f32,
    pub drops: Drops,
}

/// For one depth: what comes out, by where it goes (first) and where it came from.
#[derive(Clone, Debug, PartialEq)]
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
    pub fn seen(&self, depth: f32, up: f32, beam: f32) -> Seen {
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
    pub fn once(&self, depth: f32, up: f32, beam: f32) -> f32 {
        once(depth * (1.0 - self.peak), up, beam) / (1.0 - self.peak)
    }

    /// All of it for the graphics card: the cosines, light from everywhere evenly for each depth, and then that of
    /// beams for each depth, direction and beam, once through the slab and once sent back.
    pub fn numbers(&self) -> Vec<f32> {
        let ups = self.ups.iter().copied();
        let even = self
            .table
            .iter()
            .flat_map(|slab| slab.from_above.iter().zip(&slab.from_below))
            .flat_map(|(above, below)| [*above, *below]);
        let beams = self.table.iter().flat_map(|slab| {
            let rows = slab.through.iter().zip(&slab.returns);
            rows.flat_map(|(through, returns)| through.iter().zip(returns))
                .flat_map(|(through, returns)| [*through, *returns])
        });
        ups.chain(even).chain(beams).collect()
    }

    pub fn peak(&self) -> f32 {
        self.peak
    }

    pub fn spread(&self, radius: f64) -> Spread {
        Spread::new(&self.drops.glow_550, radius)
    }
}

/// How bright a slab looks from below.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Seen {
    /// For each lux of a beam from above that was scattered at least twice, and from a beam from below.
    pub through: f32,
    pub returns: f32,
    /// For even light of 1 from above and from below.
    pub from_above: f32,
    pub from_below: f32,
    /// The part of what is behind it that comes through.
    pub behind: f32,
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

/// A layer of clouds at a moment, with all light that falls on it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Layer {
    pub clouds: Clouds,
    /// The direction of the Sun or the Moon.
    pub source: Vec3,
    /// From `Clouds::edge`.
    pub edge: f32,
    pub mean: f32,
    /// Its height over the eye, and that of the eye over the middle of the Earth, in km.
    pub high: f32,
    pub round: f32,
    /// The parts of haze and of the other air that are below it.
    below: [f32; 2],
    /// Light of the source on a surface that faces it, by the cosine of its angle with straight up around that
    /// at the eye.
    beams: [[f32; 4]; BEAMS],
    /// Even light from above and from below.
    even_above: [f32; 4],
    even_below: [f32; 4],
    /// How much less light the ground and the air below the clouds get.
    dimmer: [f32; 4],
}

const BEAMS: usize = 32;
/// How far the cosines of [`Layer::beams`] go to both sides. A layer 14 km up is seen up to 420 km away.
const BEAMS_REACH: f32 = 0.07;

/// `Layer` in `sky.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct LayerRow {
    source: Vec3,
    /// 0 if there is none.
    depth: f32,
    drift: Vec2,
    size: f32,
    age: f32,
    edge: f32,
    mean: f32,
    high: f32,
    round: f32,
    below: [f32; 2],
    /// Where [`Layer::beams`] are, and the part of light that goes nearly straight on from a drop.
    beams: u32,
    peak: f32,
    even_above: [f32; 4],
    even_below: [f32; 4],
    dimmer: [f32; 4],
}

impl Layer {
    /// Work out the light on clouds from that of the clear sky. There are none if the eye is above them.
    pub fn new(
        air: &Air,
        clouds: &Clouds,
        level: &Level,
        pixels: &[[f32; 4]],
        source: Vec3,
        scale: [f32; 4],
    ) -> Option<Self> {
        let eye = level.dome.height as f32;
        let high = clouds.height * 1e-3 - eye;
        if high <= 0.0 || clouds.cover <= 0.0 || clouds.depth <= 0.0 {
            return None;
        }
        let (edge, mean) = clouds.edge();
        let beam = air.beam_at(clouds.height * 1e-3);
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
        const PLACES: usize = 256;
        for i in 0..PLACES {
            // Spread evenly (Roberts 2018).
            let part = |by: f32| (i as f32 * by).fract() * 40.0 * clouds.size;
            let place = Vec2::new(part(0.754_877_7), part(0.569_840_3));
            let (share, depth) = clouds.at(place, 0.1 * clouds.size, edge, mean);
            let (beam, sent_back) = air.fixed.slab.passes(depth, up);
            passes += 1.0 - share * (1.0 - beam);
            even += 1.0 - share * sent_back;
            back += share * sent_back;
        }
        let [passes, even, back] = [passes, even, back].map(|sum: f32| sum / PLACES as f32);
        let direct = light_at(source.y).map(|light| light * up);
        // Light on the ground, with what goes up and comes back again.
        let albedo = air.kind.ground.0;
        let ground: [f32; 4] = std::array::from_fn(|band| {
            (direct[band] * passes + sky[band] * even) / (1.0 - albedo[band] * back)
        });
        Some(Self {
            clouds: *clouds,
            source,
            edge,
            mean,
            high,
            round: GROUND as f32 + eye,
            below: [8.0, air.kind.haze.height() as f32]
                .map(|high_as| 1.0 - libm::expf(-high / high_as)),
            beams: std::array::from_fn(|i| {
                let part = i as f32 / (BEAMS - 1) as f32;
                light_at(source.y + (2.0 * part - 1.0) * BEAMS_REACH)
            }),
            even_above: sky.map(|sky| sky / PI),
            even_below: std::array::from_fn(|band| ground[band] * albedo[band] / PI),
            dimmer: std::array::from_fn(|band| {
                (ground[band] / (direct[band] + sky[band]).max(1e-20)).min(1.5)
            }),
        })
    }

    /// What it is like on the way to another one, unless that has other clouds.
    pub fn mix(&self, other: &Self, share: f32) -> Option<Self> {
        let mix = |a: f32, b: f32| a + (b - a) * share;
        let four = |a: [f32; 4], b: [f32; 4]| std::array::from_fn(|i| mix(a[i], b[i]));
        let clouds = Clouds {
            drift: self.clouds.drift.lerp(other.clouds.drift, share),
            age: mix(self.clouds.age, other.clouds.age),
            ..self.clouds
        };
        let there = Clouds {
            drift: clouds.drift,
            age: clouds.age,
            ..other.clouds
        };
        (clouds == there).then(|| Self {
            clouds,
            source: self.source.lerp(other.source, share),
            beams: std::array::from_fn(|i| four(self.beams[i], other.beams[i])),
            even_above: four(self.even_above, other.even_above),
            even_below: four(self.even_below, other.even_below),
            dimmer: four(self.dimmer, other.dimmer),
            ..self.clone()
        })
    }

    pub fn row(&self, first: u32, peak: f32) -> LayerRow {
        LayerRow {
            source: self.source,
            depth: self.clouds.depth,
            drift: self.clouds.drift,
            size: self.clouds.size.max(1.0),
            age: self.clouds.age,
            edge: self.edge,
            mean: self.mean,
            high: self.high,
            round: self.round,
            below: self.below,
            beams: first,
            peak,
            even_above: self.even_above,
            even_below: self.even_below,
            dimmer: self.dimmer,
        }
    }

    pub fn beams(&self) -> &[[f32; 4]] {
        &self.beams
    }

    /// Light of the source up there, by the cosine of its angle with straight up.
    fn light_at(&self, up: f32) -> [f32; 4] {
        let part = ((up - self.source.y) / BEAMS_REACH * 0.5 + 0.5).clamp(0.0, 1.0);
        let at = (part * (BEAMS - 1) as f32).min(BEAMS as f32 - 1.001);
        let (i, share) = (at as usize, at.fract());
        let (a, b) = (self.beams[i], self.beams[i + 1]);
        std::array::from_fn(|band| a[band] + (b[band] - a[band]) * share)
    }

    /// Where a ray from the eye meets the layer over the round Earth, in km, and straight up there.
    fn meet(&self, towards: Vec3) -> (Vec3, Vec3) {
        let from = self.round * towards.y;
        let more = self.high * (2.0 * self.round + self.high);
        let at = towards * (more / (from + (from * from + more).sqrt()));
        (at, (at + Vec3::Y * self.round) / (self.round + self.high))
    }

    /// The part with clouds and their depth, where a ray that is `wide` radians wide meets the layer.
    fn depth(&self, at: Vec3, up: f32, wide: f32) -> (f32, f32) {
        let place = Vec2::new(at.x, at.z) * 1000.0;
        let fine = wide * 1000.0 * at.length() / up.sqrt();
        self.clouds.at(place, fine, self.edge, self.mean)
    }

    /// Put the clouds in front of light from the clear sky. `depths` are those of the air in this direction, `over`
    /// is the angle over the horizon, and `glow` the light of the drops for the angle to the source. Also returns
    /// how much of a small light beyond the clouds one still sees.
    #[expect(clippy::too_many_arguments, reason = "everything about one direction")]
    pub fn cover(
        &self,
        slab: &Slab,
        clear: [f32; 4],
        [air, haze]: [[f32; 4]; 2],
        over: f32,
        towards: Vec3,
        wide: f32,
        glow: f32,
    ) -> ([f32; 4], f32) {
        if over <= 0.0 {
            return (self.on_ground(clear), 0.0);
        }
        let (cloud, left) = self.look(slab, towards, wide, glow);
        (self.behind_air(clear, [air, haze], cloud, left), left)
    }

    /// The ground is darker where the clouds take light.
    pub fn on_ground(&self, clear: [f32; 4]) -> [f32; 4] {
        std::array::from_fn(|band| clear[band] * self.dimmer[band])
    }

    /// The light of the clouds in one direction, and how much one still sees of what is beyond them.
    pub fn look(&self, slab: &Slab, towards: Vec3, wide: f32, glow: f32) -> ([f32; 4], f32) {
        let (at, zenith) = self.meet(towards);
        let up = zenith.dot(towards).max(0.02);
        let (share, depth) = self.depth(at, up, wide);
        let mut seen = Seen::default();
        let mut lit = [0.0; 4];
        if share > 0.0 {
            // Clouds have sides, so light that comes along the layer still meets them.
            let beam_up = zenith.dot(self.source);
            let slope = beam_up.abs().max(SIDES);
            seen = slab.seen(depth, up, slope);
            let once = slab.once(depth, up, slope) * glow;
            // When the Sun is lower than the layer, it lights the clouds from below.
            let above = ((beam_up + SIDES) / (2.0 * SIDES)).clamp(0.0, 1.0);
            let glows = above * (seen.through + once) + (1.0 - above) * seen.returns;
            lit = self.light_at(beam_up).map(|light| light * glows);
        }
        let cloud = std::array::from_fn(|band| {
            let even =
                self.even_above[band] * seen.from_above + self.even_below[band] * seen.from_below;
            (lit[band] + even) * share
        });
        (cloud, 1.0 - share * (1.0 - seen.behind))
    }

    /// The same with the air in front of it. Both may be means over several directions.
    pub fn behind_air(
        &self,
        clear: [f32; 4],
        [air, haze]: [[f32; 4]; 2],
        cloud: [f32; 4],
        left: f32,
    ) -> [f32; 4] {
        std::array::from_fn(|band| {
            // Of the air, the part below the clouds.
            let front = libm::expf(-(air[band] * self.below[0] + haze[band] * self.below[1]));
            let all = 1.0 - libm::expf(-(air[band] + haze[band]));
            let near = ((1.0 - front) / all.max(1e-6)).min(1.0);
            // Air in front of the clouds gets as much less light as the ground.
            clear[band] * near * self.dimmer[band].min(1.0)
                + clear[band] * (1.0 - near) * left
                + cloud[band] * front
        })
    }

    /// What the clouds leave of a lamp in the sky, for the eye.
    pub fn leaves(&self, towards: Vec3) -> f32 {
        let (at, zenith) = self.meet(towards);
        let up = zenith.dot(towards).max(0.02);
        let (share, depth) = self.depth(at, up, 0.0);
        1.0 - share * (1.0 - libm::expf(-depth / up))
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
            let found = noise(place(i), 0.3, 0.0, -100.0).0;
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
            // A wider look finds as much, however little of the lumps it can tell apart.
            for fine in [0.0, 0.05, 0.3, 2.0] {
                let (mut found, mut deep) = (0.0, 0.0);
                for i in 0..count {
                    let (share, depth) = clouds.at(place(i), fine, edge, mean);
                    found += share / count as f32;
                    deep += share * depth / count as f32;
                }
                println!(
                    "{cover}, looking {fine} wide: {found}, deep {}",
                    deep / found
                );
                assert!((found - cover).abs() < 0.05);
                assert!((deep / found / clouds.depth - 1.0).abs() < 0.2);
            }
        }
    }
}
