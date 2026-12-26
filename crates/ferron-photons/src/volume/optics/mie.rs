//! How small drops of water turn light, by Mie's theory.
//!
//! [`Drop`] solves Maxwell's equations for a ball, as a sum of the waves that fit around it (Mie 1908, in
//! the form of Bohren and Huffman 1983). A [`Mist`] has drops of many sizes, whose light adds up without
//! phases, because the drops are far apart and move. That gives what the rays of
//! [`Toward::Drops`](super::super::scene::Toward::Drops) can't: extra bows inside the rainbow, the white
//! fog bow, the glory around the point opposite the Sun, and the corona around the Sun.
//!
//! The strength of a [`Haze`](super::super::scene::Haze) counts for all colours alike. Real drops scatter
//! red light a little more than blue: by 3% from 400 to 700 nm for 4 micrometres, by 22% for 1 micrometre.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::num::NonZero;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::spectrum::Glass;
use super::Row;
use super::complex::{Complex, complex};

/// Drops of water in the air, with a spread of sizes: the gamma distribution of Hansen and Travis (1974).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mist {
    /// Mean radius of the drops in micrometres, each counted by its area. From 0.5 to 500.
    pub radius: f32,
    /// How much the sizes differ: the variance over the square of the radius. From 0 to 0.3, where clouds
    /// have about 0.1.
    pub spread: f32,
}

/// A ball in a wave.
#[derive(Debug, Clone, PartialEq)]
pub struct Drop {
    /// Its circumference over the wavelength.
    size: f64,
    /// Strengths of the electric and the magnetic waves around it, from the first one on.
    waves: Vec<[Complex; 2]>,
}

/// What a [`Drop`] does to light in all, over its cross section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Efficiencies {
    /// Light that is taken out of the beam.
    pub taken: f64,
    /// Light that is scattered.
    pub scattered: f64,
    /// Light that goes straight back, as radar counts it.
    pub back: f64,
    /// Mean cosine of the angle that light is turned by.
    pub lean: f64,
}

impl Drop {
    /// A ball with an index of refraction over that of what is around it, and with a circumference of
    /// `size` wavelengths.
    pub fn new(index: Complex, size: f64) -> Self {
        // As many waves as Wiscombe (1980) found to be needed.
        let count = (size + 4.05 * libm::cbrt(size) + 2.0) as usize;
        let inside = index * size;
        // How the field inside changes at the surface, from far above the last wave down. An error at the
        // start fades by `exp(-2 sqrt(2 / long) 2/3 more^1.5)` until the waves fit into the ball.
        let long = inside.abs();
        let above = count.max((long + 8.0 * libm::cbrt(long)) as usize) + 16;
        let mut slopes = vec![Complex::ZERO; above + 1];
        for n in (1..=above).rev() {
            let part = Complex::from(n as f64) / inside;
            slopes[n - 1] = part - Complex::ONE / (slopes[n] + part);
        }
        // The waves outside: `size` times the spherical Bessel functions of both kinds.
        let (sine, cosine) = (libm::sin(size), libm::cos(size));
        let (mut before, mut now) = ([cosine, -sine], [sine, cosine]);
        let mut waves = Vec::with_capacity(count);
        for (n, slope) in (1..=count).zip(&slopes[1..]) {
            let turn = (2 * n - 1) as f64 / size;
            let next = [turn * now[0] - before[0], turn * now[1] - before[1]];
            (before, now) = (now, next);
            let part = Complex::from(n as f64 / size);
            let strength = |slope: Complex| {
                let slope = slope + part;
                let leaving = |[regular, other]: [f64; 2]| complex(regular, -other);
                (slope * now[0] - before[0].into()) / (slope * leaving(now) - leaving(before))
            };
            waves.push([strength(*slope / index), strength(*slope * index)]);
        }
        Self { size, waves }
    }

    /// What it does in all.
    pub fn efficiencies(&self) -> Efficiencies {
        let (mut taken, mut scattered, mut lean) = (0.0, 0.0, 0.0);
        let mut back = Complex::ZERO;
        let mut sign = -1.0;
        for (at, [a, b]) in self.waves.iter().enumerate() {
            let n = (at + 1) as f64;
            taken += (2.0 * n + 1.0) * (*a + *b).re;
            scattered += (2.0 * n + 1.0) * (a.square() + b.square());
            back += (*a - *b) * (sign * (2.0 * n + 1.0));
            sign = -sign;
            lean += (2.0 * n + 1.0) / (n * (n + 1.0)) * (*a * b.conj()).re;
            if let Some([next_a, next_b]) = self.waves.get(at + 1) {
                lean += n * (n + 2.0) / (n + 1.0) * (*a * next_a.conj() + *b * next_b.conj()).re;
            }
        }
        let area = self.size * self.size;
        Efficiencies {
            taken: 2.0 * taken / area,
            scattered: 2.0 * scattered / area,
            back: back.square() / area,
            lean: 2.0 * lean / scattered,
        }
    }

    /// The fields that light turned by an angle has, for light whose field stands across the plane of both
    /// directions, and for light whose field lies in it. Their squares over `pi size²` are what goes there
    /// for each steradian, over the cross section.
    pub fn fields(&self, angle: f64) -> [Complex; 2] {
        let mut sums = [Sums::default()];
        self.add_fields(&[libm::cos(angle)], &mut sums);
        sums[0].ahead()
    }

    /// The same for many angles at once, by their cosines, and for those that are as far from the way back.
    fn add_fields(&self, cosines: &[f64], sums: &mut [Sums]) {
        for (cosines, sums) in cosines.chunks(LANES).zip(sums.chunks_mut(LANES)) {
            let mut cosine = [0.0; LANES];
            cosine[..cosines.len()].copy_from_slice(cosines);
            let mut all = [[0.0; LANES]; 8];
            let (mut before, mut now) = ([0.0; LANES], [1.0; LANES]);
            let mut sign = 1.0;
            for (at, [a, b]) in self.waves.iter().enumerate() {
                let n = (at + 1) as f64;
                let scale = (2.0 * n + 1.0) / (n * (n + 1.0));
                let (both, other) = ((*a + *b) * scale, (*a - *b) * scale);
                let (grow, back) = ((n + 1.0) / n, sign);
                for lane in 0..LANES {
                    let turned = cosine[lane] * now[lane];
                    let more = turned - before[lane];
                    let slope = n * more - before[lane];
                    let (up, down) = (now[lane] + slope, now[lane] - slope);
                    all[0][lane] += both.re * up;
                    all[1][lane] += both.im * up;
                    all[2][lane] += other.re * down;
                    all[3][lane] += other.im * down;
                    all[4][lane] += both.re * down * back;
                    all[5][lane] += both.im * down * back;
                    all[6][lane] += other.re * up * back;
                    all[7][lane] += other.im * up * back;
                    before[lane] = now[lane];
                    now[lane] = turned + grow * more;
                }
                sign = -sign;
            }
            for (lane, sum) in sums.iter_mut().enumerate() {
                sum.0 = all.map(|part| part[lane]);
            }
        }
    }
}

/// Angles that are worked out together.
const LANES: usize = 8;

/// Sum and difference of both fields for an angle, then for the angle that is as far from the way back.
#[derive(Debug, Clone, Copy, Default)]
struct Sums([f64; 8]);

impl Sums {
    fn ahead(&self) -> [Complex; 2] {
        Self::apart(&self.0[..4])
    }

    fn back(&self) -> [Complex; 2] {
        Self::apart(&self.0[4..])
    }

    fn apart(parts: &[f64]) -> [Complex; 2] {
        let (sum, difference) = (complex(parts[0], parts[1]), complex(parts[2], parts[3]));
        [(sum + difference) * 0.5, (sum - difference) * 0.5]
    }
}

/// Steps of the table from straight on to a right angle, and from there to straight back. `CLOUD_STEPS` in
/// `shaders/volume_cloud.wgsl`.
const STEPS: usize = 720;
/// Angles of the table. The one in the middle is there twice.
const ANGLES: usize = 2 * (STEPS + 1);
/// Rows that the shader gets: four for each angle, then one for each step.
pub(in super::super) const ROWS: usize = 4 * ANGLES + 2 * STEPS;
/// Wavelengths in the table, from 380 to 780 nm.
const COLOURS: usize = 33;

/// Angle from the nearer end of a place in the table, in steps. The steps are ten times finer at the ends
/// than at a right angle, where nothing is narrow. `cloud_angle` in the shader.
fn angle_at(place: f64) -> f64 {
    let root = 1.0 + 9.0 * place / STEPS as f64;
    FRAC_PI_2 * (root * root - 1.0) / 99.0
}

/// Solid angle of a ring, from the angles of its edges to the nearer end.
fn ring(from: f64, to: f64) -> f64 {
    let half = |angle: f64| {
        let sine = libm::sin(0.5 * angle);
        sine * sine
    };
    2.0 * TAU * (half(to) - half(from))
}

/// Circumference of a drop over the wavelength.
fn waves_around(micrometres: f64, nanometres: f64) -> f64 {
    TAU * micrometres * 1e3 / nanometres
}

fn wavelength(colour: usize) -> f64 {
    380.0 + 400.0 * colour as f64 / (COLOURS - 1) as f64
}

impl Mist {
    /// Fog, or a low cloud.
    pub const FOG: Self = Self {
        radius: 8.0,
        spread: 0.05,
    };

    /// The sizes in micrometres that stand for all in light of one wavelength, and the part of the area that
    /// each has.
    ///
    /// Light around a drop changes with every wavelength that fits into it, so small drops need steps of
    /// about half a wave to be right within 1%. Large ones get fewer, and what is too fine for the steps
    /// averages out over angles and colours, because each wavelength has other sizes.
    fn sizes(&self, nanometres: f64) -> Vec<[f64; 2]> {
        let radius = f64::from(self.radius).clamp(0.5, 500.0);
        let spread = f64::from(self.spread).clamp(1e-5, 0.3);
        // As many as take a second or a few on one thread for all colours.
        let count = (60_000.0 / waves_around(radius, 580.0)).clamp(64.0, 384.0) as usize;
        let shift = (0.5 + (nanometres - 380.0) / 12.5 * 0.618_034).fract();
        // Counted by area, the sizes follow a gamma distribution with this shape.
        let shape = 1.0 / spread;
        let wide = spread.sqrt();
        let from = (1.0 - 4.5 * wide).max(0.0);
        let to = 1.0 + 6.0 * wide;
        let mut sizes: Vec<[f64; 2]> = (0..count)
            .map(|at| {
                let part = from + (to - from) * (at as f64 + shift) / count as f64;
                // Over the value at the mean, so that nothing leaves the range of the numbers.
                let share = libm::exp((shape - 1.0) * libm::log(part) - shape * (part - 1.0));
                [radius * part, share]
            })
            .filter(|[_, share]| *share > 1e-6)
            .collect();
        let sum: f64 = sizes.iter().map(|[_, share]| share).sum();
        for [_, share] in &mut sizes {
            *share /= sum;
        }
        sizes
    }

    /// How it turns light of one wavelength by some angles, directly from the sums over the waves: the part
    /// of all scattered light for each steradian, the part of that which is polarised across the plane of
    /// both directions, and how the last two of Stokes' numbers turn into each other, as a cosine and a
    /// sine.
    pub fn turns(&self, nanometres: f64, angles: &[f64]) -> Vec<[f64; 4]> {
        let index = Glass::Water.index(nanometres);
        let (mut light, mut all) = (vec![[0.0; 4]; angles.len()], 0.0);
        for [radius, share] in self.sizes(nanometres) {
            let size = waves_around(radius, nanometres);
            let drop = Drop::new(index.into(), size);
            all += share * drop.efficiencies().scattered;
            for (light, angle) in light.iter_mut().zip(angles) {
                add(light, drop.fields(*angle), share / (PI * size * size));
            }
        }
        for light in &mut light {
            *light = [
                light[0] / all,
                light[1] / light[0],
                light[2] / light[0],
                light[3] / light[0],
            ];
        }
        light
    }

    /// What it does to light of all wavelengths.
    pub(in super::super) fn table(&self) -> Table {
        let cosines: Vec<f64> = (0..=STEPS)
            .map(|step| libm::cos(angle_at(step as f64)))
            .collect();
        // Each size of each colour is a piece of work.
        let work: Vec<(usize, f64, f64)> = (0..COLOURS)
            .flat_map(|colour| {
                let sizes = self.sizes(wavelength(colour)).into_iter();
                sizes.map(move |[radius, share]| (colour, radius, share))
            })
            .collect();
        let sums = Mutex::new(vec![[0.0_f64; 4]; COLOURS * ANGLES]);
        let next = AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map_or(1, NonZero::get);
        std::thread::scope(|scope| {
            for _ in 0..threads.min(8) {
                scope.spawn(|| {
                    let mut own = vec![[0.0_f64; 4]; COLOURS * ANGLES];
                    let mut fields = vec![Sums::default(); STEPS + 1];
                    loop {
                        let piece = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(colour, radius, share)) = work.get(piece) else {
                            break;
                        };
                        let length = wavelength(colour);
                        let size = waves_around(radius, length);
                        let index = Glass::Water.index(length);
                        Drop::new(index.into(), size).add_fields(&cosines, &mut fields);
                        let scale = share / (size * size);
                        let row = &mut own[colour * ANGLES..][..ANGLES];
                        for (at, sums) in fields.iter().enumerate() {
                            for (place, both) in [(at, sums.ahead()), (STEPS + 1 + at, sums.back())]
                            {
                                add(&mut row[place], both, scale);
                            }
                        }
                    }
                    let mut sums = sums.lock().expect("no thread panics with this");
                    for (sum, own) in sums.iter_mut().zip(&own) {
                        for (sum, own) in sum.iter_mut().zip(own) {
                            *sum += own;
                        }
                    }
                });
            }
        });
        let sums = sums.into_inner().expect("no thread panicked with this");
        Table::new(&sums)
    }
}

/// Add the light of one size: all of it, the difference between both directions of the field, and what
/// turns the last two numbers of its polarisation into each other.
fn add(sum: &mut [f64; 4], [across, within]: [Complex; 2], scale: f64) {
    let turn = across.conj() * within;
    let (a, b) = (across.square(), within.square());
    for (sum, part) in sum
        .iter_mut()
        .zip([0.5 * (a + b), 0.5 * (a - b), turn.re, turn.im])
    {
        *sum += scale * part;
    }
}

/// How a [`Mist`] turns light, for each steradian, over all light that it scatters.
#[derive(Debug, Clone, PartialEq)]
pub(in super::super) struct Table {
    /// All angles of the first wavelength, then of the next. The four numbers are those of [`add`].
    light: Vec<Row>,
    /// Sum of the light up to the end of each step, over that in its half of the angles, and its mean there
    /// for each steradian. The first row also has the part of the light that the first half has. Paths are
    /// chosen by these.
    steps: Vec<Row>,
}

impl Table {
    fn new(sums: &[[f64; 4]]) -> Self {
        let mut light = Vec::with_capacity(sums.len());
        let mut parts = vec![0.0; 2 * STEPS];
        for sums in sums.chunks(ANGLES) {
            // The shader goes in a straight line from one angle to the next.
            let own: Vec<f64> = (0..2 * STEPS).map(|step| step_light(sums, step)).collect();
            let all: f64 = own.iter().sum();
            for (part, own) in parts.iter_mut().zip(&own) {
                *part += own / all / COLOURS as f64;
            }
            light.extend(sums.iter().map(|sum| sum.map(|part| (part / all) as f32)));
        }
        let ahead: f64 = parts[..STEPS].iter().sum();
        let mut sum = 0.0;
        let steps = (parts.iter().enumerate())
            .map(|(step, part)| {
                let (before, half) = if step < STEPS {
                    (0.0, ahead)
                } else {
                    (ahead, 1.0 - ahead)
                };
                sum += part;
                let density = part / step_size(step);
                [
                    ((sum - before) / half) as f32,
                    density as f32,
                    ahead as f32,
                    0.0,
                ]
            })
            .collect();
        Self { light, steps }
    }

    /// The rows for the shader at four wavelengths in nanometres.
    pub(in super::super) fn rows(&self, nanometres: [f64; 4]) -> Vec<Row> {
        let places = nanometres.map(|nanometres| {
            let place = (nanometres - 380.0) / 400.0 * (COLOURS - 1) as f64;
            let place = place.clamp(0.0, (COLOURS - 1) as f64 - 1e-6);
            (place as usize * ANGLES, place.fract() as f32)
        });
        let mut rows = Vec::with_capacity(ROWS);
        for angle in 0..ANGLES {
            let both = places.map(|(first, part)| {
                let (near, far) = (
                    &self.light[first + angle],
                    &self.light[first + ANGLES + angle],
                );
                [0, 1, 2, 3].map(|kind| near[kind] * (1.0 - part) + far[kind] * part)
            });
            rows.extend([0, 1, 2, 3].map(|kind| both.map(|parts| parts[kind])));
        }
        rows.extend(&self.steps);
        rows
    }
}

/// Edges of a step, as angles to the nearer end. Steps from [`STEPS`] on count from the way back.
fn edges(step: usize) -> [f64; 2] {
    let step = (step % STEPS) as f64;
    [angle_at(step), angle_at(step + 1.0)]
}

fn step_size(step: usize) -> f64 {
    let [from, to] = edges(step);
    ring(from, to)
}

/// Light in a step.
fn step_light(sums: &[[f64; 4]], step: usize) -> f64 {
    const PARTS: usize = 8;
    let first = step + step / STEPS;
    let (near, far) = (sums[first][0], sums[first + 1][0]);
    let place = |part: usize| (step % STEPS) as f64 + part as f64 / PARTS as f64;
    (0..PARTS)
        .map(|part| {
            let middle = (part as f64 + 0.5) / PARTS as f64;
            let size = ring(angle_at(place(part)), angle_at(place(part + 1)));
            (near * (1.0 - middle) + far * middle) * size
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::super::super::drops;
    use super::super::{Needs, check};
    use super::*;

    /// The ball in appendix A of Bohren and Huffman, 0.525 micrometres wide in light of 632.8 nm.
    const EXAMPLE: f64 = TAU * 0.525 / 0.6328;

    /// Numbers of Wiscombe's MIEV0 (1979), and of the example in appendix A of Bohren and Huffman (1983),
    /// as the tests of miepython 3.2 (MIT licence) list them.
    #[test]
    fn efficiencies_are_those_of_published_tables() {
        for (index, size, taken, scattered, back, lean) in [
            (
                complex(1.55, 0.0),
                EXAMPLE,
                Some(3.10543),
                3.10543,
                Some(2.92534),
                0.63314,
            ),
            (
                complex(0.75, 0.0),
                10.0,
                None,
                2.232265,
                Some(0.04658441),
                0.896473,
            ),
            (
                complex(0.75, 0.0),
                1000.0,
                None,
                1.997908,
                Some(0.9391602),
                0.844944,
            ),
            (
                complex(1.33, 1e-5),
                1.0,
                None,
                0.093923,
                Some(0.08462445),
                0.184517,
            ),
            (
                complex(1.33, 1e-5),
                100.0,
                None,
                2.096594,
                Some(2.146326),
                0.868959,
            ),
            (
                complex(1.33, 1e-5),
                10_000.0,
                None,
                1.723857,
                Some(0.03757191),
                0.907840,
            ),
        ] {
            let found = Drop::new(index, size).efficiencies();
            println!("{index:?}, size {size}: {found:?}");
            assert!((found.scattered - scattered).abs() < 5e-6);
            assert!((found.lean - lean).abs() < 5e-6);
            if let Some(back) = back {
                assert!((found.back / back - 1.0).abs() < 1e-4);
            }
            if let Some(taken) = taken {
                assert!((found.taken - taken).abs() < 5e-6);
            }
            if index.im == 0.0 {
                assert!((found.taken - found.scattered).abs() < 1e-9);
            }
        }
    }

    /// The table in appendix A of Bohren and Huffman (1983) for its example with an index of 1.55:
    /// light over that straight on, part that is polarised, and the two numbers that turn the rest.
    #[test]
    fn fields_are_those_of_a_published_table() {
        let drop = Drop::new(complex(1.55, 0.0), EXAMPLE);
        let parts = |angle: f64| {
            let mut sum = [0.0; 4];
            add(&mut sum, drop.fields(angle), 1.0);
            sum
        };
        let ahead = parts(0.0)[0];
        let mut worst = 0.0_f64;
        for (degrees, light, polarised, third, fourth) in [
            (0.0, 1.0, 0.0, 1.0, 0.0),
            (45.0, 0.0701845, 0.00959953, 0.959825, -0.280434),
            (18.0, 0.356897, -0.0458541, 0.986022, 0.160184),
            (27.0, 0.0766119, -0.364744, 0.843603, 0.394076),
            (36.0, 0.0355355, -0.534997, 0.686967, -0.491787),
            (63.0, 0.0219660, -0.440604, 0.648043, 0.621216),
            (90.0, 0.0124601, 0.230462, 0.937497, 0.260742),
            (117.0, 0.00863419, -0.281215, 0.536251, -0.795835),
            (144.0, 0.0160243, -0.706334, 0.495254, -0.505781),
            (162.0, 0.0195254, -0.783319, -0.391613, 0.482752),
            (180.0, 0.0383189, 0.0, -1.0, 0.0),
        ] {
            let [all, q, re, im] = parts(f64::to_radians(degrees));
            worst = worst
                .max((all / ahead - light).abs())
                .max((q / all - polarised).abs())
                .max((re / all - third).abs())
                .max((im / all - fourth).abs());
        }
        println!("largest difference from the table: {worst:.1e}");
        assert!(worst < 1e-5);
    }

    /// Wiscombe's test case 14 at all angles that he lists, for an index of 1.5 + i.
    #[test]
    fn fields_are_those_of_miev0() {
        let drop = Drop::new(complex(1.5, 1.0), 1.0);
        let mut worst = 0.0_f64;
        for (degrees, s1, s2) in [
            (0.0, [0.584080, 0.190515], [0.584080, 0.190515]),
            (30.0, [0.565702, 0.187200], [0.500161, 0.145611]),
            (60.0, [0.517525, 0.178443], [0.287964, 0.041054]),
            (90.0, [0.456340, 0.167167], [0.0362285, -0.0618265]),
            (120.0, [0.400212, 0.156643], [-0.174875, -0.122959]),
            (150.0, [0.362157, 0.149391], [-0.305682, -0.143846]),
            (180.0, [0.348844, 0.146829], [-0.348844, -0.146829]),
        ] {
            let angle = f64::to_radians(degrees);
            let found = drop.fields(angle);
            for (found, [re, im]) in found.iter().zip([s1, s2]) {
                // MIEV0 counts time the other way.
                worst = worst.max((*found - complex(re, -im)).abs());
            }
            // The other half of the angles goes by symmetry.
            let mut sums = [Sums::default()];
            drop.add_fields(&[-libm::cos(angle)], &mut sums);
            for (found, back) in found.iter().zip(sums[0].back()) {
                assert!((*found - back).abs() < 1e-12);
            }
        }
        println!("largest difference from MIEV0: {worst:.1e}");
        assert!(worst < 2e-6);
    }

    /// Light in the table between two angles in degrees, for one wavelength, over all of it.
    fn between(table: &Table, colour: usize, from: f64, to: f64) -> f64 {
        let own = &table.light[colour * ANGLES..][..ANGLES];
        let own: Vec<[f64; 4]> = own.iter().map(|row| row.map(f64::from)).collect();
        (0..2 * STEPS)
            .filter(|step| {
                let middle = angle_at((step % STEPS) as f64 + 0.5).to_degrees();
                let middle = if *step < STEPS {
                    middle
                } else {
                    180.0 - middle
                };
                (from..to).contains(&middle)
            })
            .map(|step| step_light(&own, step))
            .sum()
    }

    /// The table has all the light that the drops scatter by the sum over their waves: its steps are fine
    /// enough.
    #[test]
    fn the_table_holds_all_light() {
        for mist in [
            Mist::FOG,
            Mist {
                radius: 1.0,
                spread: 0.1,
            },
            Mist {
                radius: 30.0,
                spread: 0.02,
            },
        ] {
            let angles: Vec<f64> = (0..ANGLES)
                .map(|place| {
                    let angle = angle_at((place % (STEPS + 1)) as f64);
                    if place <= STEPS { angle } else { PI - angle }
                })
                .collect();
            let table = mist.turns(580.0, &angles);
            let found: f64 = (0..2 * STEPS).map(|step| step_light(&table, step)).sum();
            println!("{mist:?}: {found:.5} of the light is in the table");
            assert!((found - 1.0).abs() < 1e-3);
        }
    }

    /// For drops of 0.2 mm, waves and rays agree on how much light goes where, as long as the angles are
    /// wide enough to hold the small bows. Half of all light only bends around the drops, which rays leave
    /// out.
    #[test]
    fn large_drops_follow_rays() {
        let table = Mist {
            radius: 200.0,
            spread: 0.01,
        }
        .table();
        let rays = drops::tables([580.0; 4]);
        let count = drops::ROWS;
        let by_rays = |from: f64, to: f64| -> f64 {
            let edge = |row: usize| libm::cos(row as f64 / count as f64 * PI);
            (0..count)
                .filter(|row| (from..to).contains(&((*row as f64 + 0.5) / count as f64 * 180.0)))
                .map(|row| f64::from(rays[row][0]) * TAU * (edge(row) - edge(row + 1)))
                .sum()
        };
        for (from, to) in [
            (5.0, 20.0),
            (20.0, 40.0),
            (40.0, 70.0),
            (70.0, 100.0),
            (100.0, 125.0),
            (125.0, 150.0),
            (150.0, 180.0),
        ] {
            let (waves, rays) = (2.0 * between(&table, 16, from, to), by_rays(from, to));
            println!("{from} to {to} degrees: {waves:.5} by waves, {rays:.5} by rays");
            assert!((waves / rays - 1.0).abs() < 0.08 && (waves - rays).abs() < 0.01);
        }
    }

    /// The bow and the smaller ones inside of it are where Airy's theory (1838) puts them.
    #[test]
    fn bows_are_where_airy_put_them() {
        let radius = 200.0;
        let table = Mist {
            radius: radius as f32,
            spread: 1e-4,
        }
        .table();
        for colour in [2, 16, 28] {
            let length = wavelength(colour);
            let index = Glass::Water.index(length);
            let size = TAU * radius * 1e3 / length;
            let square = index * index;
            let bend = 2.25 * ((4.0 - square) / libm::pow(square - 1.0, 3.0)).sqrt();
            let step = libm::cbrt(bend) / libm::pow(size, 2.0 / 3.0);
            let bow = 180.0 - drops::bow(index, 1).to_degrees();
            // The first places where the slope of Airy's function is zero.
            for place in [1.018_793, 3.248_198, 4.820_099] {
                let wanted = bow + (place * step).to_degrees();
                let own = &table.light[colour * ANGLES + STEPS + 1..][..STEPS + 1];
                let angle = |at: usize| 180.0 - angle_at(at as f64).to_degrees();
                let best = (0..=STEPS)
                    .filter(|at| (angle(*at) - wanted).abs() < (0.5 * step).to_degrees())
                    .max_by(|a, b| own[*a][0].total_cmp(&own[*b][0]))
                    .unwrap();
                let found = angle(best);
                println!("{length} nm: a bow at {found:.2}, by Airy at {wanted:.2} degrees");
                assert!((found - wanted).abs() < 0.1);
            }
        }
    }

    /// What the shader makes of the table is what the waves give.
    #[test]
    fn shader_turns_light_like_the_waves() {
        let mist = Mist {
            radius: 5.0,
            spread: 0.08,
        };
        let angles: Vec<f64> = (0..=400)
            .map(|step| PI * f64::from(step) / 400.0)
            .chain([1e-4, 1e-3, 0.01, 0.02, 0.03])
            .collect();
        let right = mist.turns(580.0, &angles);
        let needs = Needs {
            polar: true,
            clouds: true,
            ..Default::default()
        };
        let mut rows = vec![[0.0; 4]; super::super::HEAD];
        rows[3][0] = rows.len() as f32;
        rows.extend(mist.table().rows([580.0; 4]));
        let along = glam::DVec3::new(0.48, -0.6, 0.64);
        let side = along.any_orthonormal_vector();
        let inputs: Vec<[Row; 2]> = (angles.iter())
            .map(|angle| {
                let out = along * libm::cos(*angle) + side * libm::sin(*angle);
                [along, out].map(|side| side.as_vec3().extend(0.0).to_array())
            })
            .collect();
        let body = "    let light = cloud_lobe(CLOUDS_LEAN, a.xyz, b.xyz);
            let change = cloud_change(CLOUDS_LEAN, a.xyz, b.xyz);
            out[0] = vec4(light.light.y, light.ahead, light.back, change.whole.x);
            out[1] = vec4(change.cross.y, change.re.y, change.im.y, change.keep.y);";
        let found = check::run(needs, &rows, &inputs, body);
        let (mut light, mut rest, mut density) = (0.0_f64, 0.0_f64, 0.0_f64);
        for ([first, second], right) in found.iter().zip(&right) {
            light = light.max((f64::from(first[0]) / right[0] - 1.0).abs());
            density = density.max((f64::from(first[1]) / right[0] - 1.0).abs());
            for (found, right) in second.iter().zip(&right[1..]) {
                rest = rest.max((f64::from(*found) - right).abs());
            }
            assert_eq!((first[3], second[3]), (1.0, 1.0));
        }
        println!("light is off by {light:.1e} of it at most, its polarisation by {rest:.1e}");
        println!("the density for choosing is off by {density:.1e} of it at most");
        assert!(light < 0.01 && rest < 0.02);
    }
}
