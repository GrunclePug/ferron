//! Fine grooves that send each colour its own way, as on a disc with music or films.
//!
//! Where light goes follows from the spacing of the grooves alone: the part of its direction along the
//! face, across the grooves, changes by a whole number of `wavelength / spacing`. How much goes into each
//! order depends on the shape of the grooves. [`Grooves::orders`] solves Maxwell's equations for grooves
//! with a rectangular profile in a metal that conducts perfectly, as a sum of the waves that fit into a
//! groove (the modal method, as in Botten et al. 1981). For light that arrives at an angle to the grooves,
//! the fields along the grooves still go alone, so this falls apart into two problems in a plane (Li 1993).
//! How well the metal reflects is a factor.
//!
//! The metal can lie below a clear cover, as in a disc. All that the cover throws back meets the grooves
//! again. Phases of those meetings are left out, because covers are thousands of waves thick.

use std::f64::consts::{PI, TAU};
use std::num::NonZero;

use glam::Vec3;

use super::super::spectrum::Metal;
use super::Row;
use super::complex::{Complex, complex};

/// A face with grooves. The thing has to be flat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grating {
    /// The profile.
    pub grooves: Grooves,
    /// Which way the grooves go.
    pub tracks: Tracks,
    /// What they are pressed into.
    pub metal: Metal,
    /// Index of a clear cover in front of the metal, or 1.
    pub cover: f32,
}

/// A profile of rectangular grooves. Lengths are in nanometres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grooves {
    /// From one to the next.
    pub spacing: f32,
    /// Width of each.
    pub width: f32,
    /// How deep it is.
    pub depth: f32,
}

/// Which way grooves go.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tracks {
    /// Around the middle of the thing.
    Round,
    /// Along a direction in the frame of the thing, which should lie in it.
    Straight(Vec3),
}

impl Grating {
    /// A compact disc. Its data are in pits, which count as endless grooves here.
    pub const CD: Self = Self {
        grooves: Grooves {
            spacing: 1600.0,
            width: 500.0,
            depth: 100.0,
        },
        tracks: Tracks::Round,
        metal: Metal::Aluminium,
        cover: 1.58,
    };

    /// A DVD, whose tracks are closer.
    pub const DVD: Self = Self {
        grooves: Grooves {
            spacing: 740.0,
            width: 320.0,
            depth: 100.0,
        },
        ..Self::CD
    };

    /// What `cross_grating` in `shaders/volume_grating.wgsl` reads. `table` is the first row of its
    /// [`Table`].
    pub(super) fn rows(&self, lengths: [f64; 4], table: u32) -> [Row; 4] {
        let [n, k] = self.metal.index();
        let metal = lengths.map(|length| {
            // Straight down from the cover. At other angles, metals reflect about as much.
            let index = complex(n.at(length), k.at(length));
            let front = Complex::from(f64::from(self.cover));
            ((front - index) / (front + index)).square() as f32
        });
        let direction = match self.tracks {
            Tracks::Round => [0.0; 4],
            Tracks::Straight(along) => along.normalize_or(Vec3::X).extend(1.0).to_array(),
        };
        [
            [7.0, self.cover, table as f32, self.most_waves() as f32],
            direction,
            // Spacings in a wave of the cover.
            lengths.map(|length| (f64::from(self.cover * self.grooves.spacing) / length) as f32),
            metal,
        ]
    }

    /// Most waves in the cover that fit into a spacing.
    fn most_waves(&self) -> f64 {
        f64::from(self.cover * self.grooves.spacing) / ferron_view::spectrum::LAMBDA_MIN_NM
    }

    /// Its orders for the shader.
    pub(in super::super) fn table(&self) -> Table {
        Table::new(self.grooves, self.most_waves())
    }
}

/// What a set of grooves reflects into one order: the field along the grooves, and the magnetic field along
/// them, over those that arrive. The squares are parts of the light.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Order {
    /// Which one. 0 is what a mirror does.
    pub number: i32,
    /// For light without a magnetic field along the grooves.
    pub electric: Complex,
    /// For light without an electric field along them.
    pub magnetic: Complex,
}

/// Rows and columns of the table of an order.
const STEPS: [usize; 2] = [96, 48];
/// Most orders to each side that a table holds. Higher ones count as light that the metal keeps.
pub(super) const MOST_ORDERS: usize = 15;

impl Grooves {
    /// All orders for light whose wavelength fits `waves` times into the spacing, and whose direction has
    /// the part `sine` across the grooves. Both count only the part of the light's direction in the plane
    /// across the grooves.
    pub fn orders(&self, waves: f64, sine: f64) -> Vec<Order> {
        // The spacing is the unit of length.
        let width = f64::from(self.width / self.spacing);
        let depth = f64::from(self.depth / self.spacing);
        let k = TAU * waves;
        // As many waves in a groove as can travel there, and some that fade.
        let modes = (2.0 * waves * width) as usize + 9;
        // Outside, waves as fine as the finest of those.
        let reach = (modes as f64 / (2.0 * width)) as i32 + 4;
        let outside: Vec<(i32, f64, Complex)> = (-reach..=reach)
            .map(|n| {
                let along = k * sine + TAU * f64::from(n);
                let mut deep = complex(k * k - along * along, 0.0).fading_root();
                if deep.square() < 1e-12 * k * k {
                    // An order right along the surface.
                    deep = complex(1e-6 * k, 0.0);
                }
                (n, along, deep)
            })
            .collect();
        let first = outside[reach as usize];
        // How each wave outside fits those in a groove: the integrals of `exp(i along x)` times a sine
        // and a cosine.
        let fits: Vec<Vec<[Complex; 2]>> = (outside.iter())
            .map(|&(_, along, _)| (0..=modes).map(|mode| fit(along, mode, width)).collect())
            .collect();
        // `cot(m depth)` times the wave number `m` down the groove, and over it.
        let down: Vec<[f64; 2]> = (0..=modes)
            .map(|mode| {
                let across = mode as f64 * PI / width;
                let square = k * k - across * across;
                let m = square.abs().sqrt().max(1e-9);
                if square > 0.0 {
                    let cot = libm::cos(m * depth) / libm::sin(m * depth);
                    [m * cot, cot / m]
                } else {
                    let coth = 1.0 / libm::tanh(m * depth);
                    [m * coth, -coth / m]
                }
            })
            .collect();
        // The field along the grooves: sines, whose strengths at the opening are the unknown numbers.
        let electric = {
            let mut lines = vec![vec![Complex::ZERO; modes + 1]; modes];
            for (p, line) in lines.iter_mut().enumerate() {
                for (m, cell) in line[..modes].iter_mut().enumerate() {
                    for (fits, (_, _, deep)) in fits.iter().zip(&outside) {
                        *cell += Complex::I * *deep * fits[p + 1][0] * fits[m + 1][0].conj();
                    }
                }
                line[p] += (-0.5 * width * down[p + 1][0]).into();
                line[modes] = Complex::I * first.2 * fits[reach as usize][p + 1][0] * 2.0;
            }
            solve(lines)
        };
        // The magnetic one: cosines, whose slopes are the unknown numbers.
        let magnetic = {
            let mut lines = vec![vec![Complex::ZERO; modes + 1]; modes];
            for (p, line) in lines.iter_mut().enumerate() {
                for (m, cell) in line[..modes].iter_mut().enumerate() {
                    for (fits, (_, _, deep)) in fits.iter().zip(&outside) {
                        *cell += Complex::I / *deep * fits[p][1] * fits[m][1].conj();
                    }
                }
                let share = if p == 0 { width } else { 0.5 * width };
                line[p] += (-share * down[p][1]).into();
                line[modes] = fits[reach as usize][p][1] * -2.0;
            }
            solve(lines)
        };
        let mut orders = Vec::new();
        for (fits, &(number, along, deep)) in fits.iter().zip(&outside) {
            if along.abs() >= k {
                continue;
            }
            let own = if number == 0 { 1.0 } else { 0.0 };
            let sum = |strong: &[Complex], shift: usize, kind: usize| {
                let mut sum = Complex::ZERO;
                for (strong, fit) in strong.iter().zip(&fits[shift..]) {
                    sum += *strong * fit[kind].conj();
                }
                sum
            };
            // Light through a face goes with the square and the direction.
            let share = libm::sqrt(deep.re / first.2.re);
            orders.push(Order {
                number,
                electric: (sum(&electric, 1, 0) - own.into()) * share,
                magnetic: (sum(&magnetic, 0, 1) * Complex::I / deep + own.into()) * share,
            });
        }
        orders
    }
}

/// Integral of `exp(i along x)` times `sin(mode pi x / width)` and `cos(...)` from 0 to `width`.
fn fit(along: f64, mode: usize, width: f64) -> [Complex; 2] {
    let across = mode as f64 * PI / width;
    let sign = if mode.is_multiple_of(2) { 1.0 } else { -1.0 };
    // Next to a place where the formula has no value, one a little away will do.
    let along = if (along.abs() - across).abs() < 1e-7 {
        along + 2e-7
    } else {
        along
    };
    let end = Complex::turn(along * width) * sign - Complex::ONE;
    let over = 1.0 / (across * across - along * along);
    [end * (-across * over), Complex::I * end * (along * over)]
}

/// Solve linear equations. Each line ends with its right side.
fn solve(mut lines: Vec<Vec<Complex>>) -> Vec<Complex> {
    let count = lines.len();
    for step in 0..count {
        let best = (step..count)
            .max_by(|&a, &b| lines[a][step].square().total_cmp(&lines[b][step].square()))
            .unwrap_or(step);
        lines.swap(step, best);
        let (done, rest) = lines.split_at_mut(step + 1);
        let pivot = &done[step];
        for line in rest {
            let part = line[step] / pivot[step];
            for (cell, above) in line[step..].iter_mut().zip(&pivot[step..]) {
                *cell = *cell - part * *above;
            }
        }
    }
    let mut found = vec![Complex::ZERO; count];
    for step in (0..count).rev() {
        let mut right = lines[step][count];
        for later in step + 1..count {
            right = right - lines[step][later] * found[later];
        }
        found[step] = right / lines[step][step];
    }
    found
}

/// The orders of a set of grooves for all wavelengths and directions.
///
/// Light that goes the other way gets as much, so an order depends on how far the middle between both
/// directions is from straight up, and not on the side. That is `s = sine + number / (2 waves)`, from 0 to
/// where the order ends, `1 - |number| / (2 waves)`. So the table of an order has no cells without light.
#[derive(Debug, Clone, PartialEq)]
pub(in super::super) struct Table {
    grooves: Grooves,
    most_waves: f64,
    pub(in super::super) rows: Vec<Row>,
}

impl Table {
    /// Whether it is for the same grooves.
    pub(in super::super) fn is_for(&self, grating: &Grating) -> bool {
        self.grooves == grating.grooves && self.most_waves == grating.most_waves()
    }

    fn new(grooves: Grooves, most_waves: f64) -> Self {
        let [columns, lines] = STEPS;
        let orders = orders_in(most_waves);
        let mut rows = vec![[0.0; 4]; (orders + 1) * columns * lines];
        let share = (columns * lines).div_ceil(8);
        let free = std::thread::available_parallelism().map_or(1, NonZero::get);
        let work = std::sync::atomic::AtomicUsize::new(0);
        let parts: Vec<std::sync::Mutex<&mut [Row]>> =
            rows.chunks_mut(share).map(std::sync::Mutex::new).collect();
        std::thread::scope(|scope| {
            for _ in 0..free.min(4) {
                scope.spawn(|| {
                    loop {
                        let part = work.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(cells) = parts.get(part) else {
                            return;
                        };
                        let mut cells = cells.lock().expect("no thread panics with this");
                        for (index, cell) in cells.iter_mut().enumerate() {
                            *cell = Self::cell(grooves, most_waves, part * share + index);
                        }
                    }
                });
            }
        });
        Self {
            grooves,
            most_waves,
            rows,
        }
    }

    /// Both parts of the light, and what turns the last two numbers of its polarisation into each other.
    fn cell(grooves: Grooves, most_waves: f64, index: usize) -> Row {
        let [columns, lines] = STEPS;
        let number = index / (columns * lines);
        let (column, line) = (index / lines % columns, index % lines);
        // More steps where the order ends. There, everything changes with a root.
        let end = 1.0 - line as f64 / (lines - 1) as f64;
        let part = (1.0 - end * end).min(1.0 - 1e-6);
        let least = 0.5 * number as f64;
        let waves = least + (most_waves - least) * column as f64 / (columns - 1) as f64;
        let waves = waves.max(least + 1e-3);
        let shift = least / waves;
        let sine = part * (1.0 - shift) - shift;
        let orders = grooves.orders(waves, sine);
        let Some(order) = orders.iter().find(|order| order.number == number as i32) else {
            return [0.0; 4];
        };
        let both = order.magnetic.conj() * order.electric;
        [
            order.magnetic.square() as f32,
            order.electric.square() as f32,
            both.re as f32,
            both.im as f32,
        ]
    }
}

/// Highest order that there can be.
fn orders_in(most_waves: f64) -> usize {
    ((2.0 * most_waves) as usize).min(MOST_ORDERS)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CASES: [(Grooves, f64, f64); 6] = [
        (Grating::CD.grooves, 2.5, 0.1),
        (Grating::CD.grooves, 5.8, 0.55),
        (Grating::DVD.grooves, 1.7, -0.3),
        (Grating::DVD.grooves, 2.9, 0.92),
        (
            Grooves {
                spacing: 1000.0,
                width: 700.0,
                depth: 600.0,
            },
            1.3,
            0.2,
        ),
        (
            Grooves {
                spacing: 1000.0,
                width: 300.0,
                depth: 50.0,
            },
            0.6,
            0.7,
        ),
    ];

    #[test]
    fn no_light_is_lost_in_the_orders() {
        for (grooves, waves, sine) in CASES {
            let orders = grooves.orders(waves, sine);
            let electric: f64 = orders.iter().map(|order| order.electric.square()).sum();
            let magnetic: f64 = orders.iter().map(|order| order.magnetic.square()).sum();
            println!("{} orders: {electric:.12} {magnetic:.12}", orders.len());
            assert!((electric - 1.0).abs() < 1e-9 && (magnetic - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn orders_are_the_same_both_ways() {
        let mut worst = 0.0_f64;
        for (grooves, waves, sine) in CASES {
            for order in grooves.orders(waves, sine) {
                // The light that comes back along this order.
                let back = grooves.orders(waves, -(sine + f64::from(order.number) / waves));
                let there = back
                    .iter()
                    .find(|other| other.number == order.number)
                    .unwrap();
                worst = worst
                    .max((there.electric.square() - order.electric.square()).abs())
                    .max((there.magnetic.square() - order.magnetic.square()).abs());
            }
        }
        println!("there and back differ by {worst:.1e}");
        assert!(worst < 2e-3);
    }

    /// Grooves much wider than a wave are steps in a mirror: light from their floors comes back later. For
    /// light straight down, theory without polarisation gives each order.
    #[test]
    fn wide_grooves_are_steps_in_a_mirror() {
        let grooves = Grooves {
            spacing: 60_000.0,
            width: 24_000.0,
            depth: 170.0,
        };
        let waves = 100.0;
        let (width, depth) = (0.4, 170.0 / 60_000.0);
        let orders = grooves.orders(waves, 0.0);
        for number in 0..5 {
            let order = orders.iter().find(|order| order.number == number).unwrap();
            let step = Complex::turn(2.0 * TAU * waves * depth) - Complex::ONE;
            let right = if number == 0 {
                (Complex::ONE + step * width).square()
            } else {
                let n = f64::from(number);
                let part = libm::sin(PI * n * width) / (PI * n);
                step.square() * part * part
            };
            let (electric, magnetic) = (order.electric.square(), order.magnetic.square());
            println!("order {number}: {electric:.4} {magnetic:.4}, should be {right:.4}");
            assert!((electric - right).abs() < 0.02 && (magnetic - right).abs() < 0.02);
        }
    }

    #[test]
    fn the_table_is_close_to_the_orders() {
        for grating in [Grating::CD, Grating::DVD] {
            let table = grating.table();
            let [columns, lines] = STEPS;
            let look = |number: usize, waves: f64, sine: f64| {
                let least = 0.5 * number as f64;
                let place = sine + least / waves;
                let end = 1.0 - (place.abs() / (1.0 - least / waves)).min(1.0);
                let line = (1.0 - end.sqrt()) * (lines - 1) as f64;
                let column = (waves - least) / (table.most_waves - least) * (columns - 1) as f64;
                let mut sum = [0.0; 4];
                let (low, first) = (
                    (line as usize).min(lines - 2),
                    (column as usize).min(columns - 2),
                );
                for (i, a) in [1.0 - (line - low as f64), line - low as f64]
                    .into_iter()
                    .enumerate()
                {
                    for (j, b) in [1.0 - (column - first as f64), column - first as f64]
                        .into_iter()
                        .enumerate()
                    {
                        let row = table.rows[(number * columns + first + j) * lines + low + i];
                        for (sum, part) in sum.iter_mut().zip(row) {
                            *sum += a * b * f64::from(part);
                        }
                    }
                }
                sum
            };
            let (mut worst, mut squares, mut whole) = (0.0_f64, 0.0, 0.0_f64);
            let mut count = 0.0;
            let (mut light, mut spread) = (0.0, 0.0);
            for index in 0..300_u32 {
                let pair = ferron_core::random_at([3, 3], [index, 0]);
                let [a, b] = pair.map(|bits| f64::from(bits) / 4_294_967_296.0);
                let waves = table.most_waves * (0.35 + 0.65 * a);
                let sine = 1.9 * b - 0.95;
                let mut sums = [0.0; 2];
                for order in grating.grooves.orders(waves, sine) {
                    let number = order.number.unsigned_abs() as usize;
                    let sine = if order.number < 0 { -sine } else { sine };
                    let found = look(number, waves, sine);
                    let off = [
                        found[0] - order.magnetic.square(),
                        found[1] - order.electric.square(),
                    ];
                    for part in 0..2 {
                        worst = worst.max(off[part].abs());
                        squares += off[part] * off[part];
                        sums[part] += found[part];
                        count += 1.0;
                    }
                }
                whole = whole.max((sums[0] - 1.0).abs()).max((sums[1] - 1.0).abs());
                light += (sums[0] + sums[1] - 2.0) / 600.0;
                spread +=
                    ((sums[0] - 1.0) * (sums[0] - 1.0) + (sums[1] - 1.0) * (sums[1] - 1.0)) / 600.0;
            }
            let mean = libm::sqrt(squares / count);
            println!(
                "spacing {}: {} rows, off by {mean:.1e} in the mean, {worst:.1e} at worst; all orders together \
                 by {whole:.1e} at worst, {:.1e} in the mean, spread {:.1e}",
                grating.grooves.spacing,
                table.rows.len(),
                light,
                libm::sqrt(spread)
            );
            assert!(mean < 1.5e-2 && light.abs() < 2e-3 && spread < 1e-3);
        }
    }
}
