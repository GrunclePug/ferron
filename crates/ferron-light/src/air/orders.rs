//! Sunlight that air, haze and the ground scatter many times over, everywhere above a round Earth.
//!
//! One scattering after the other (van de Hulst 1948). Each time, rays go from many heights in all
//! directions, for each height of the Sun, and add up what the time before has scattered towards them. The
//! light that arrives from all sides is kept as spherical harmonics, because the air can't scatter it into
//! anything sharper: molecules need two orders, haze a few more. The sharp peak of haze straight on counts as
//! light that was never scattered (delta-M, Wiscombe 1977).

use std::f64::consts::PI;
use std::num::NonZero;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::gases::{AIR, Columns, GROUND, Gases, HAZE, HIGH, KINDS, ORDER, TOP};
use super::gases::{height_after, horizon, molecule_glow, step, way_out};
use super::waves::{WAVES, Waves, exp};

/// How finely to work.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Detail {
    pub heights: usize,
    pub suns: usize,
    /// Directions from straight down to straight up, half of them below the horizon.
    pub ups: usize,
    pub arounds: usize,
    /// Of how much each step may change the height, over the height plus 1 km.
    pub step: f64,
    /// How often light is scattered before the rest is estimated.
    pub times: usize,
    /// The highest order of spherical harmonics, up to [`ORDER`]. With 0, light arrives evenly from all sides,
    /// as in Hillaire (2020).
    pub order: usize,
    pub threads: NonZero<usize>,
}

impl Default for Detail {
    fn default() -> Self {
        Self {
            heights: 24,
            suns: 36,
            ups: 32,
            arounds: 8,
            step: 0.15,
            times: 6,
            order: ORDER,
            threads: std::thread::available_parallelism().unwrap_or(NonZero::<usize>::MIN),
        }
    }
}

/// How many spherical harmonics there are that are the same on both sides of the Sun.
pub(crate) const HARMONICS: usize = (ORDER + 1) * (ORDER + 2) / 2;

/// The place of a harmonic in a list.
const fn harmonic(order: usize, around: usize) -> usize {
    order * (order + 1) / 2 + around
}

/// The part of the harmonics that depends on the height of a direction. With `cos(around * angle)` for the rest,
/// the square of each has the integral 1 over all directions.
pub(crate) fn harmonics(up: f64) -> [f32; HARMONICS] {
    let side = (1.0 - up * up).max(0.0).sqrt();
    let mut found = [0.0; HARMONICS];
    let mut first = (1.0 / (4.0 * PI)).sqrt();
    for around in 0..=ORDER {
        let m = around as f64;
        if around > 0 {
            first *= -((2.0 * m + 1.0) / (2.0 * m)).sqrt() * side;
        }
        let (mut before, mut now) = (0.0, first);
        for order in around..=ORDER {
            found[harmonic(order, around)] = now;
            let l = (order + 1) as f64;
            let a = ((4.0 * l * l - 1.0) / (l * l - m * m)).sqrt();
            let l1 = l - 1.0;
            let b = ((l1 * l1 - m * m) / (4.0 * l1 * l1 - 1.0)).max(0.0).sqrt();
            (before, now) = (now, a * (up * now - b * before));
        }
    }
    // cos² has a mean of a half.
    std::array::from_fn(|i| {
        let mut order = 0;
        while harmonic(order + 1, 0) <= i {
            order += 1;
        }
        let around = i - harmonic(order, 0);
        (found[i] * if around > 0 { 2.0_f64.sqrt() } else { 1.0 }) as f32
    })
}

/// How bright light is by harmonics.
type Harmonics = [Waves; HARMONICS];

/// Light from all sides for many heights and many heights of the Sun.
#[derive(Clone, Debug)]
pub(crate) struct Field {
    heights: usize,
    suns: usize,
    /// Logarithms of how bright it is on average, by height and Sun.
    bright: Vec<f32>,
    /// Harmonics over that.
    light: Vec<Harmonics>,
    /// The same for light that falls on the ground.
    ground_bright: Vec<f32>,
    ground: Vec<Waves>,
}

/// Where the grid for the Sun is fine: near the horizon.
const NEAR: f32 = 0.07;
/// The lowest Sun, as the cosine of its angle from straight up.
const LOWEST: f32 = -0.342;

/// The place of the Sun in a list of so many.
#[inline]
fn sun_place(suns: usize, up: f32) -> (usize, f32) {
    let first = asinh(LOWEST / NEAR);
    let last = asinh(1.0 / NEAR);
    let at = (asinh(up / NEAR) - first) / (last - first) * (suns - 1) as f32;
    let at = at.clamp(0.0, (suns - 1) as f32 - 1e-3);
    (at as usize, at.fract())
}

#[inline]
fn asinh(x: f32) -> f32 {
    let size = libm::logf(x.abs() + (x * x + 1.0).sqrt());
    if x < 0.0 { -size } else { size }
}

fn sun_of(suns: usize, i: usize) -> f64 {
    let near = f64::from(NEAR);
    let first = libm::asinh(f64::from(LOWEST) / near);
    let last = libm::asinh(1.0 / near);
    (near * libm::sinh(first + (last - first) * i as f64 / (suns - 1) as f64)).min(1.0)
}

#[inline]
fn height_place(heights: usize, height: f64) -> (usize, f32) {
    let at = ((height / TOP).max(0.0).sqrt() * (heights - 1) as f64).min(heights as f64 - 1.001);
    (at as usize, at.fract() as f32)
}

fn height_of(heights: usize, i: usize) -> f64 {
    TOP * (i as f64 / (heights - 1) as f64) * (i as f64 / (heights - 1) as f64)
}

/// A row of a [`Field`] at one place on a ray, for every Sun, with what the air there does to it.
struct Row {
    bright: Vec<f32>,
    /// By Sun, then by how often it changes around.
    light: Vec<[Waves; ORDER + 1]>,
}

impl Field {
    pub fn new(detail: &Detail) -> Self {
        let count = detail.heights * detail.suns;
        Self {
            heights: detail.heights,
            suns: detail.suns,
            bright: vec![-80.0; count],
            light: vec![[[0.0; WAVES]; HARMONICS]; count],
            ground_bright: vec![-80.0; detail.suns],
            ground: vec![[0.0; WAVES]; detail.suns],
        }
    }

    /// Bring everything to about 1 and keep how bright it was as a logarithm. Twilight fades by a million times,
    /// and that is nearly even between the logarithms of neighbours.
    fn set(&mut self, light: &[Harmonics], ground: &[Waves]) {
        let even = |bright: &mut [f32]| {
            for sun in (0..bright.len()).rev() {
                let next = bright.get(sun + 1).map_or(-60.0, |next| next - 4.0);
                bright[sun] = bright[sun].max(next).max(-80.0);
            }
        };
        let mean = |waves: &Waves| libm::logf(waves.iter().sum::<f32>() / WAVES as f32);
        for (height, rows) in light.chunks(self.suns).enumerate() {
            let bright = &mut self.bright[height * self.suns..][..self.suns];
            for (bright, light) in bright.iter_mut().zip(rows) {
                *bright = mean(&light[0]);
            }
            even(bright);
        }
        for (bright, light) in self.ground_bright.iter_mut().zip(ground) {
            *bright = mean(light);
        }
        even(&mut self.ground_bright);
        for ((to, from), bright) in self.light.iter_mut().zip(light).zip(&self.bright) {
            let scale = libm::expf(-bright);
            *to = from.map(|waves| waves.map(|part| part * scale));
        }
        for ((to, from), bright) in self.ground.iter_mut().zip(ground).zip(&self.ground_bright) {
            let scale = libm::expf(-bright);
            *to = from.map(|part| part * scale);
        }
    }

    /// Light on the ground, without what comes straight from the Sun.
    pub fn on_ground(&self, sun_up: f32) -> Waves {
        let (i, share) = sun_place(self.suns, sun_up);
        let bright =
            self.ground_bright[i] + (self.ground_bright[i + 1] - self.ground_bright[i]) * share;
        let scale = libm::expf(bright);
        let (a, b) = (&self.ground[i], &self.ground[i + 1]);
        std::array::from_fn(|wave| (a[wave] + (b[wave] - a[wave]) * share) * scale)
    }

    /// What the air at a height scatters into rays with one cosine from straight up.
    fn row(&self, row: &mut Row, height: f64, up: f64, parts: &[Waves; ORDER + 1]) {
        let (i, share) = height_place(self.heights, height);
        let shapes = harmonics(up);
        let (low, high) = (i * self.suns, (i + 1) * self.suns);
        for sun in 0..self.suns {
            row.bright[sun] =
                self.bright[low + sun] + (self.bright[high + sun] - self.bright[low + sun]) * share;
            let (a, b) = (&self.light[low + sun], &self.light[high + sun]);
            let sums = &mut row.light[sun];
            *sums = [[0.0; WAVES]; ORDER + 1];
            for (order, part) in parts.iter().enumerate() {
                for (around, sum) in sums.iter_mut().enumerate().take(order + 1) {
                    let i = harmonic(order, around);
                    let (a, b, shape) = (&a[i], &b[i], shapes[i]);
                    for wave in 0..WAVES {
                        sum[wave] += (a[wave] + (b[wave] - a[wave]) * share) * part[wave] * shape;
                    }
                }
            }
        }
    }
}

impl Row {
    fn new(suns: usize) -> Self {
        Self {
            bright: vec![0.0; suns],
            light: vec![[[0.0; WAVES]; ORDER + 1]; suns],
        }
    }

    /// Light into one ray, with the Sun at a height and to a side.
    #[inline]
    fn add(&self, sun_up: f32, side: f32, weight: &Waves, sum: &mut Waves) {
        let (i, share) = sun_place(self.bright.len(), sun_up);
        let bright = self.bright[i] + (self.bright[i + 1] - self.bright[i]) * share;
        let scale = libm::expf(bright);
        let (a, b) = (&self.light[i], &self.light[i + 1]);
        let mut found = [0.0; WAVES];
        // Cosines of multiples of the angle.
        let (mut before, mut now) = (side, 1.0);
        for (a, b) in a.iter().zip(b) {
            for wave in 0..WAVES {
                found[wave] += (a[wave] + (b[wave] - a[wave]) * share) * now;
            }
            (before, now) = (now, 2.0 * side * now - before);
        }
        for wave in 0..WAVES {
            sum[wave] += found[wave] * weight[wave] * scale;
        }
    }
}

/// A piece of a ray.
struct Piece {
    /// From the start of the ray to the middle of the piece.
    far: f64,
    height: f64,
    /// Cosine of the ray with straight up there.
    up: f64,
    dense: [f32; KINDS],
    /// Kilometres that count, after what is lost in front of them and in them.
    weight: Waves,
}

/// Cut a ray into pieces. Returns the way to the ground and what is left there, too, if it gets there.
fn cut(gases: &Gases, height: f64, up: f64, fine: f64) -> (Vec<Piece>, Option<(f64, Waves)>) {
    let (end, ground) = way_out(height, up);
    let mut pieces = Vec::new();
    let mut left = [1.0; WAVES];
    let mut far = 0.0;
    while far < end * (1.0 - 1e-9) {
        let here = height_after(height, up, far);
        let up_here = ((GROUND + height) * up + far) / (GROUND + here);
        let mut long = step(here, up_here, fine).min(end - far);
        // No crumbs at the end.
        if end - far - long < long * 0.3 {
            long = end - far;
        }
        let middle = far + long / 2.0;
        let start = (GROUND + height) * up;
        let height = height_after(height, up, middle);
        let up = ((start + middle) / (GROUND + height)).clamp(-1.0, 1.0);
        let dense = gases.dense(height);
        let mut takes = [0.0; WAVES];
        for (dense, by) in dense.iter().zip(&gases.takes) {
            for (sum, by) in takes.iter_mut().zip(by) {
                *sum += dense * by;
            }
        }
        let after = exp(&takes.map(|takes| -takes * long as f32));
        let weight = std::array::from_fn(|wave| {
            let depth = takes[wave] * long as f32;
            let mean = if depth > 1e-3 {
                (1.0 - after[wave]) / depth
            } else {
                1.0 - depth / 2.0
            };
            left[wave] * mean * long as f32
        });
        for (left, after) in left.iter_mut().zip(&after) {
            *left *= after;
        }
        pieces.push(Piece {
            far: middle,
            height,
            up,
            dense,
            weight,
        });
        far += long;
    }
    (pieces, ground.then_some((end, left)))
}

/// Do a number of jobs on some threads. The results come in the order of the jobs, whoever did them.
pub(crate) fn share<T: Send>(
    threads: NonZero<usize>,
    jobs: usize,
    job: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut done: Vec<(usize, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.get().min(jobs))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= jobs {
                            return done;
                        }
                        done.push((i, job(i)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("a job for the air doesn't panic"))
            .collect()
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, found)| found).collect()
}

/// Places between 0 and 1 with weights, so that sums with them are integrals (Gauss and Legendre).
pub(crate) fn gauss(count: usize) -> Vec<(f64, f64)> {
    (0..count)
        .map(|i| {
            let mut x = libm::cos(PI * (i as f64 + 0.75) / (count as f64 + 0.5));
            let mut slope = 1.0;
            for _ in 0..50 {
                let (mut before, mut now) = (1.0, x);
                for n in 2..=count {
                    let n = n as f64;
                    (before, now) = (now, ((2.0 * n - 1.0) * x * now - (n - 1.0) * before) / n);
                }
                slope = count as f64 * (x * now - before) / (x * x - 1.0);
                let change = now / slope;
                x -= change;
                if change.abs() < 1e-15 {
                    break;
                }
            }
            ((1.0 - x) / 2.0, 1.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

/// A ray from a height of the grid, with what is the same for each Sun.
pub(crate) struct Ray {
    up: f64,
    /// Steradians, for each direction around.
    weight: f64,
    shapes: [f32; HARMONICS],
    pieces: Vec<Piece>,
    /// What is scattered in each piece, by the order of the harmonics.
    parts: Vec<[Waves; ORDER + 1]>,
    ground: Option<(f64, Waves)>,
}

/// Light that reaches a height of the grid.
struct Arrives {
    /// By Sun.
    light: Vec<Harmonics>,
    /// Through a flat surface, from above and from below.
    down: Vec<Waves>,
    rise: Vec<Waves>,
}

/// Everything that the air scatters.
#[derive(Clone, Debug)]
pub(crate) struct Orders {
    /// Light that was scattered at least once, by air or ground.
    pub all: Field,
    /// Light that leaves the top of the air, for each Sun of the grid: its cosine from straight up, and how
    /// much.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "for a test of whether light is lost")
    )]
    pub leaves: Vec<(f64, Waves)>,
}

impl Orders {
    /// Follow the light. `ground` is what the ground reflects.
    pub fn new(gases: &Gases, columns: &Columns, ground: &Waves, detail: &Detail) -> Self {
        let suns: Vec<f64> = (0..detail.suns).map(|i| sun_of(detail.suns, i)).collect();
        let rays: Vec<Vec<Ray>> = share(detail.threads, detail.heights, |i| {
            rays(gases, height_of(detail.heights, i), detail)
        });
        // Straight from the Sun to the ground.
        let mut on_ground: Vec<Waves> = suns
            .iter()
            .map(|sun| straight(&gases.takes, columns, *sun))
            .collect();
        let count = detail.heights * detail.suns;
        let mut sum = vec![[[0.0; WAVES]; HARMONICS]; count];
        let mut sum_ground = vec![[0.0; WAVES]; detail.suns];
        let mut sum_leaves = vec![[0.0; WAVES]; detail.suns];
        let mut before = Field::new(detail);
        before.set(&vec![[[0.0; WAVES]; HARMONICS]; count], &on_ground);
        let mut last: Option<(Vec<Harmonics>, Vec<Waves>, Vec<Waves>)> = None;
        for time in 0..detail.times {
            let found = share(detail.threads, detail.heights, |i| {
                let height = height_of(detail.heights, i);
                let first = (time == 0).then_some((gases, columns));
                arrive(&before, first, ground, height, &rays[i], &suns, detail)
            });
            let light: Vec<_> = found
                .iter()
                .flat_map(|found| found.light.iter().copied())
                .collect();
            on_ground.clone_from(&found[0].down);
            let leaves = found[detail.heights - 1].rise.clone();
            // All later times together, as if each added the same part of the one before.
            let rest = |now: f32, before: f32| {
                let part = if before > 0.0 {
                    (now / before).clamp(0.0, 0.95)
                } else {
                    0.0
                };
                part / (1.0 - part)
            };
            let end = time + 1 == detail.times;
            let more = |now: &Waves, before: Option<&Waves>| -> Waves {
                match before {
                    Some(before) if end => std::array::from_fn(|i| 1.0 + rest(now[i], before[i])),
                    _ => [1.0; WAVES],
                }
            };
            let add = |sum: &mut Waves, light: &Waves, more: &Waves| {
                for wave in 0..WAVES {
                    sum[wave] += light[wave] * more[wave];
                }
            };
            for (i, (sum, light)) in sum.iter_mut().zip(&light).enumerate() {
                let more = more(&light[0], last.as_ref().map(|last| &last.0[i][0]));
                for (sum, light) in sum.iter_mut().zip(light) {
                    add(sum, light, &more);
                }
            }
            for i in 0..detail.suns {
                let more_ground = more(&on_ground[i], last.as_ref().map(|last| &last.1[i]));
                add(&mut sum_ground[i], &on_ground[i], &more_ground);
                let more_leaves = more(&leaves[i], last.as_ref().map(|last| &last.2[i]));
                add(&mut sum_leaves[i], &leaves[i], &more_leaves);
            }
            before.set(&light, &on_ground);
            last = Some((light, on_ground.clone(), leaves));
        }
        let mut all = Field::new(detail);
        all.set(&sum, &sum_ground);
        Self {
            all,
            leaves: suns.into_iter().zip(sum_leaves).collect(),
        }
    }
}

/// Light straight from the Sun on flat ground.
pub(crate) fn straight(takes: &[Waves; KINDS], columns: &Columns, up: f64) -> Waves {
    columns
        .sun_seen(takes, 0.0, up)
        .map_or([0.0; WAVES], |(sun, angle)| {
            let slope = libm::sin(angle).max(0.0) as f32;
            sun.map(|part| part * slope)
        })
}

/// All rays from a height.
fn rays(gases: &Gases, height: f64, detail: &Detail) -> Vec<Ray> {
    let horizon = horizon(height);
    let half = gauss(detail.ups / 2);
    // Close together near the horizon, where the light changes most.
    let above = half.iter().map(|(x, w)| {
        let wide = 1.0 - horizon;
        (horizon + wide * x * x, 2.0 * x * w * wide)
    });
    let below = half.iter().map(|(x, w)| {
        let wide = 1.0 + horizon;
        (horizon - wide * x * x, 2.0 * x * w * wide)
    });
    above
        .chain(below)
        .map(|(up, weight)| {
            let mut ray = Ray::new(gases, height, up, detail.step, detail.order);
            ray.weight = weight * 2.0 * PI / detail.arounds as f64;
            ray
        })
        .collect()
}

impl Ray {
    pub fn new(gases: &Gases, height: f64, up: f64, fine: f64, order: usize) -> Self {
        let (pieces, ground) = cut(gases, height, up, fine);
        let parts = pieces
            .iter()
            .map(|piece| {
                let mut parts = [[0.0; WAVES]; ORDER + 1];
                for kind in [AIR, HAZE, HIGH] {
                    for (part, moment) in parts.iter_mut().zip(&gases.moments[kind]).take(order + 1)
                    {
                        for wave in 0..WAVES {
                            part[wave] +=
                                piece.dense[kind] * gases.scatters[kind][wave] * moment[wave];
                        }
                    }
                }
                parts
            })
            .collect();
        Self {
            up,
            weight: 1.0,
            shapes: harmonics(up),
            pieces,
            parts,
            ground,
        }
    }
}

/// A direction seen from somewhere, with the Sun somewhere else.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Towards {
    /// Cosines of the Sun with straight up, and with the direction.
    pub sun: f64,
    pub with: f64,
}

impl Towards {
    /// From the cosines of both with straight up, and of the angle between them around.
    pub fn new(up: f64, sun: f64, side: f64) -> Self {
        let flat = |up: f64| (1.0 - up * up).max(0.0).sqrt();
        Self {
            sun,
            with: up * sun + flat(up) * flat(sun) * side,
        }
    }

    /// The same seen from further along a ray: cosines of the Sun with straight up, and with the ray around.
    #[inline]
    fn after(&self, from: f64, far: f64, height: f64, up: f64) -> (f64, f64) {
        let sun = ((from * self.sun + far * self.with) / (GROUND + height)).clamp(-1.0, 1.0);
        let across = ((1.0 - up * up).max(0.0) * (1.0 - sun * sun))
            .max(0.0)
            .sqrt();
        let side = if across > 1e-9 {
            ((self.with - up * sun) / across).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        (sun, side)
    }
}

impl Field {
    /// What one sees in one direction, for several places of the Sun: the light that haze scatters only once,
    /// and all the rest.
    pub fn look(
        &self,
        gases: &Gases,
        columns: &Columns,
        ground: &Waves,
        ray: &Ray,
        height: f64,
        suns: &[Towards],
    ) -> Vec<[Waves; 2]> {
        let from = GROUND + height;
        let mut found = vec![[[0.0; WAVES]; 2]; suns.len()];
        let mut row = Row::new(self.suns);
        let glows: Vec<[Waves; 2]> = suns
            .iter()
            .map(|sun| [&gases.haze, &gases.high].map(|drops| drops.at(sun.with as f32)))
            .collect();
        for (piece, parts) in ray.pieces.iter().zip(&ray.parts) {
            self.row(&mut row, piece.height, piece.up, parts);
            for ((found, towards), glows) in found.iter_mut().zip(suns).zip(&glows) {
                let (sun, side) = towards.after(from, piece.far, piece.height, piece.up);
                row.add(sun as f32, side as f32, &piece.weight, &mut found[0]);
                let Some(sun) = columns.sun(&gases.takes, piece.height, sun) else {
                    continue;
                };
                let air = piece.dense[AIR] * molecule_glow(towards.with as f32);
                for wave in 0..WAVES {
                    let light = sun[wave] * piece.weight[wave];
                    found[0][wave] += light * air * gases.scatters_all[AIR][wave];
                    found[1][wave] += light
                        * (piece.dense[HAZE] * gases.scatters_all[HAZE][wave] * glows[0][wave]
                            + piece.dense[HIGH] * gases.scatters_all[HIGH][wave] * glows[1][wave]);
                }
            }
        }
        if let Some((far, left)) = &ray.ground {
            for (found, towards) in found.iter_mut().zip(suns) {
                let (sun, _) = towards.after(from, *far, 0.0, ray.up);
                let direct = straight(&gases.takes, columns, sun);
                let rest = self.on_ground(sun as f32);
                for wave in 0..WAVES {
                    found[0][wave] +=
                        (direct[wave] + rest[wave]) * ground[wave] * left[wave] / PI as f32;
                }
            }
        }
        found
    }
}

/// Add up the light that gets to a height. `first` is for light straight from the Sun, which isn't in `before`.
fn arrive(
    before: &Field,
    first: Option<(&Gases, &Columns)>,
    ground: &Waves,
    height: f64,
    rays: &[Ray],
    suns: &[f64],
    detail: &Detail,
) -> Arrives {
    let from = GROUND + height;
    let count = suns.len();
    let mut light = vec![[[0.0; WAVES]; HARMONICS]; count];
    let mut down = vec![[0.0; WAVES]; count];
    let mut rise = vec![[0.0; WAVES]; count];
    let mut row = Row::new(count);
    let angles: Vec<f64> = (0..detail.arounds)
        .map(|i| PI * (i as f64 + 0.5) / detail.arounds as f64)
        .collect();
    let mut sums = vec![[0.0; WAVES]; count * detail.arounds];
    for ray in rays {
        sums.fill([0.0; WAVES]);
        let side = (1.0 - ray.up * ray.up).max(0.0).sqrt();
        // Cosines between ray and Sun, and polynomials of them.
        let with: Vec<f64> = suns
            .iter()
            .flat_map(|sun| {
                let flat = (1.0 - sun * sun).max(0.0).sqrt() * side;
                angles
                    .iter()
                    .map(move |angle| ray.up * sun + flat * libm::cos(*angle))
            })
            .collect();
        let shapes: Vec<[f32; ORDER + 1]> =
            with.iter().map(|cosine| polynomials(*cosine)).collect();
        for (piece, parts) in ray.pieces.iter().zip(&ray.parts) {
            if first.is_none() {
                before.row(&mut row, piece.height, piece.up, parts);
            }
            let over = 1.0 / (GROUND + piece.height);
            let flat = (1.0 - piece.up * piece.up).max(0.0).sqrt();
            for (i, sum) in sums.iter_mut().enumerate() {
                let sun = suns[i / detail.arounds];
                let sun_up = ((from * sun + piece.far * with[i]) * over).clamp(-1.0, 1.0);
                if let Some((gases, columns)) = first {
                    let Some(sun) = columns.sun(&gases.takes, piece.height, sun_up) else {
                        continue;
                    };
                    let mut glow = [0.0; WAVES];
                    for (part, shape) in parts.iter().zip(&shapes[i]) {
                        for wave in 0..WAVES {
                            glow[wave] += part[wave] * shape;
                        }
                    }
                    for wave in 0..WAVES {
                        sum[wave] += glow[wave] * sun[wave] * piece.weight[wave];
                    }
                } else {
                    let across = flat * (1.0 - sun_up * sun_up).max(0.0).sqrt();
                    let side = if across > 1e-9 {
                        ((with[i] - piece.up * sun_up) / across).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    row.add(sun_up as f32, side as f32, &piece.weight, sum);
                }
            }
        }
        if let Some((far, left)) = &ray.ground {
            for (i, sum) in sums.iter_mut().enumerate() {
                let sun_up = (from * suns[i / detail.arounds] + far * with[i]) / GROUND;
                let on_ground = before.on_ground(sun_up.clamp(-1.0, 1.0) as f32);
                for wave in 0..WAVES {
                    sum[wave] += on_ground[wave] * ground[wave] * left[wave] / PI as f32;
                }
            }
        }
        for (i, sum) in sums.iter().enumerate() {
            let sun = i / detail.arounds;
            let angle = angles[i % detail.arounds];
            let weight = ray.weight as f32;
            for around in 0..=ORDER {
                let part = libm::cos(around as f64 * angle) as f32 * weight;
                for order in around..=ORDER {
                    let harmonic = harmonic(order, around);
                    let part = part * ray.shapes[harmonic];
                    let to = &mut light[sun][harmonic];
                    for wave in 0..WAVES {
                        to[wave] += sum[wave] * part;
                    }
                }
            }
            let flat = (ray.weight * ray.up) as f32;
            let to = if flat > 0.0 {
                &mut down[sun]
            } else {
                &mut rise[sun]
            };
            for wave in 0..WAVES {
                to[wave] += sum[wave] * flat.abs();
            }
        }
    }
    Arrives { light, down, rise }
}

/// Legendre polynomials times (2 order + 1) / 4π, which make a phase function from its moments.
fn polynomials(cosine: f64) -> [f32; ORDER + 1] {
    let (mut before, mut now) = (0.0, 1.0);
    std::array::from_fn(|order| {
        let l = order as f64;
        let found = now * (2.0 * l + 1.0) / (4.0 * PI);
        (before, now) = (
            now,
            ((2.0 * l + 1.0) * cosine * now - l * before) / (l + 1.0),
        );
        found as f32
    })
}

#[cfg(test)]
mod tests {
    use super::super::gases::Contents;
    use super::super::gases::tests::usual;
    use super::super::haze::{Drops, HazeKind};
    use super::super::waves::Nodes;
    use super::*;

    /// Harmonics have the integral 1, and together they make the polynomials.
    #[test]
    fn harmonics_are_even() {
        let (up, sun, angle) = (0.3, -0.6, 1.1);
        let side = |up: f64| (1.0 - up * up).sqrt();
        let cosine = up * sun + side(up) * side(sun) * libm::cos(angle);
        let (a, b) = (harmonics(up), harmonics(sun));
        for (order, want) in polynomials(cosine).into_iter().enumerate() {
            let found: f32 = (0..=order)
                .map(|m| {
                    let i = harmonic(order, m);
                    a[i] * b[i] * libm::cos(m as f64 * angle) as f32
                })
                .sum();
            assert!((found - want).abs() < 1e-6, "{order}: {found} {want}");
        }
    }

    /// With air that takes nothing and white ground, all light that comes in goes out again.
    #[test]
    fn no_light_is_lost() {
        let nodes = Nodes::default();
        let clear = |drops: Drops| Drops {
            goes_on: [1.0; WAVES],
            ..drops
        };
        let gases = Gases::new(
            nodes.clone(),
            &Contents {
                haze: 0.075,
                haze_height: 1.77,
                high: 0.018,
                ozone: 0.0,
                bends: true,
            },
            clear(Drops::haze(HazeKind::Usual, &nodes)),
            clear(Drops::high(&nodes)),
        );
        let columns = Columns::new(&gases, Detail::default().threads);
        let orders = Orders::new(&gases, &columns, &[1.0; WAVES], &Detail::default());
        for wave in 0..WAVES {
            // Over the whole Earth: rings around the axis to the Sun.
            let out: f64 = orders
                .leaves
                .windows(2)
                .map(|pair| {
                    let ((a, low), (b, high)) = (&pair[0], &pair[1]);
                    (b - a) * f64::from(low[wave] + high[wave]) / 2.0
                })
                .sum();
            // Sunlight that passes by the ground through the air, without being scattered.
            let past: f64 = (0..400)
                .filter_map(|i| {
                    let up = -(f64::from(i) + 0.5) / 400.0 * 0.2;
                    let sun = columns.sun(&gases.takes, TOP, up)?;
                    Some(-up * f64::from(sun[wave]) * 0.2 / 400.0)
                })
                .sum();
            let found = 2.0 * (out + past);
            println!("{found:.4} of the light goes out");
            assert!((found - 1.0).abs() < 0.005, "{found}");
        }
    }

    /// Finer work changes little.
    #[test]
    fn the_grid_is_fine_enough() {
        let gases = usual();
        let columns = Columns::new(&gases, Detail::default().threads);
        let run = |detail: Detail| Orders::new(&gases, &columns, &[0.2; WAVES], &detail);
        let usual = Detail::default();
        let found = run(usual);
        let better = run(Detail {
            heights: 36,
            suns: 54,
            ups: 40,
            arounds: 10,
            step: 0.08,
            times: 8,
            ..usual
        });
        for (degrees, within) in [
            (90.0_f64, 0.005),
            (20.0, 0.005),
            (0.0, 0.005),
            (-3.0, 0.01),
            (-6.0, 0.03),
        ] {
            let up = libm::sin(degrees.to_radians()) as f32;
            let (found, better) = (found.all.on_ground(up), better.all.on_ground(up));
            for wave in 0..WAVES {
                let off = found[wave] / better[wave] - 1.0;
                assert!(off.abs() < within, "{degrees}°, wave {wave}: {off}");
            }
        }
    }
}
