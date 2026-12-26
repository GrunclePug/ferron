//! The film of a soap bubble, which flows and gets thinner.
//!
//! A soap film is so thin that all of it moves together, and its area can hardly change, because the
//! soap on its two surfaces resists that. So it is a fluid in two dimensions that keeps its area, in
//! which thick places are heavier than thin ones: these sink, and thin film rises (Couder, Chomaz and
//! Rabaud 1989; Chomaz 2001). This solves that on the ball, for the spin of the flow. What is left out
//! of the equation of the flow is how the film's own acceleration counts next to gravity.
//!
//! Three things change the thickness of the film where it is. Water runs down between the two
//! surfaces, which is slow in a film thinner than a micrometre. Water evaporates. And next to the drop
//! at the bottom, the film is sucked into the drop and comes back thinner, in patches that rise from
//! there (marginal regeneration; Mysels, Shinoda and Frankel 1959), which thins most films. For the
//! last one there is no simple law. Here, patches of a set size lose thickness at a set rate.
//!
//! The spin and the thickness move with the flow by looking up where each place came from
//! (semi-Lagrangian), and Poisson's equation gives the flow for the spin, by a Fourier transform around
//! the ball and a direct solution from its top to its bottom.

use std::f64::consts::PI;
use std::num::NonZero;

use ferron_core::random_at;
use glam::{DVec3, Vec3};

use super::complex::{Complex, complex};
use super::film::FilmMap;

/// What a bubble is made of, and what is around it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Soap {
    /// Radius of the bubble in metres.
    pub radius: f64,
    /// Gravity in m/s², along `-y`.
    pub gravity: f64,
    /// Mass of the water in kg/m³.
    pub density: f64,
    /// How viscous the water is, in Pa s.
    pub viscosity: f64,
    /// Thickness of the air on each side that the film drags along, in metres. It slows the flow down,
    /// and more so if the film is thin.
    pub air: f64,
    /// Nanometres that evaporate in a second.
    pub evaporation: f64,
    /// Size of the drop at the bottom, as an angle seen from the middle of the bubble.
    pub drop: f64,
    /// Part of the thickness that patches of the film lose next to the drop in a second.
    pub thinning: f64,
}

impl Default for Soap {
    /// A bubble of 6 cm in still, damp air.
    fn default() -> Self {
        Self {
            radius: 0.03,
            gravity: 9.81,
            density: 1000.0,
            viscosity: 1e-3,
            air: 2e-3,
            evaporation: 0.0,
            drop: 0.3,
            thinning: 1.5,
        }
    }
}

/// How viscous air is, in Pa s.
const AIR: f64 = 1.8e-5;
/// The thinnest film, in nanometres: two layers of soap with next to no water in between.
const THINNEST: f64 = 5.0;
/// Cells that are copied to each side of a field, so that a lookup never has to think about edges.
const HALO: usize = 3;
/// Most threads that work on a step.
const MOST_THREADS: usize = 4;

/// The film of a soap bubble.
#[derive(Debug, Clone)]
pub struct Bubble {
    soap: Soap,
    grid: Grid,
    /// Thickness in nanometres.
    thick: Vec<f64>,
    /// Spin of the flow in 1/s: twice the rate at which the film turns around each place. It is above
    /// zero if the film turns from the downward direction towards the one from `x` to `z`.
    spin: Vec<f64>,
    /// Velocity over the radius, as a vector in space.
    flow: Vec<DVec3>,
    seconds: f64,
    seed: u32,
}

impl Bubble {
    /// A new bubble whose film is about so many nanometres thick, on a grid with this many rows from
    /// its top to its bottom and twice as many columns.
    ///
    /// # Panics
    ///
    /// If `rows` isn't a power of two from 8 to 1024.
    pub fn new(soap: Soap, rows: usize, nanometres: f64, seed: u32) -> Self {
        assert!(
            rows.is_power_of_two() && (8..=1024).contains(&rows),
            "rows have to be a power of two from 8 to 1024"
        );
        let grid = Grid::new(rows);
        let cells = rows * grid.columns;
        let mut bubble = Self {
            soap,
            thick: vec![nanometres; cells],
            spin: vec![0.0; cells],
            flow: vec![DVec3::ZERO; cells],
            grid,
            seconds: 0.0,
            seed,
        };
        // Blowing it left thick and thin places, and whirls.
        let random = |index: u32, which: u32| {
            random_at([seed, which], [index, 0]).map(|bits| f64::from(bits) / 4_294_967_296.0)
        };
        for blob in 0..24 {
            let ([a, b], [c, d]) = (random(blob, 0), random(blob, 1));
            let down = 2.0 * a - 1.0;
            let wide = (1.0 - down * down).sqrt();
            let turn = 2.0 * PI * b;
            let middle = DVec3::new(wide * libm::cos(turn), down, wide * libm::sin(turn));
            let size = 0.15 + 0.35 * c;
            let strong = 2.0 * d - 1.0;
            for (index, thick) in bubble.thick.iter_mut().enumerate() {
                let near = bump(bubble.grid.toward(index), middle, size);
                *thick *= 1.0 + 0.25 * strong * near;
                bubble.spin[index] += 12.0 * (c - 0.5) * near;
            }
        }
        bubble.find_flow();
        bubble
    }

    /// What it is made of.
    pub fn soap(&self) -> Soap {
        self.soap
    }

    /// Change what it is made of.
    pub fn set_soap(&mut self, soap: Soap) {
        self.soap = soap;
    }

    /// Set the thickness in nanometres and the spin in 1/s at each place, given as directions from the
    /// middle.
    pub fn set(&mut self, thick: impl Fn(DVec3) -> f64, spin: impl Fn(DVec3) -> f64) {
        for index in 0..self.thick.len() {
            let toward = self.grid.toward(index);
            self.thick[index] = thick(toward);
            self.spin[index] = spin(toward);
        }
        self.find_flow();
    }

    /// Seconds since the start.
    pub fn seconds(&self) -> f64 {
        self.seconds
    }

    /// Mean thickness in nanometres.
    pub fn mean_thickness(&self) -> f64 {
        self.grid.mean(&self.thick)
    }

    /// Thickness in nanometres in a direction from the middle.
    pub fn thickness(&self, toward: Vec3) -> f64 {
        let padded = self.grid.padded(&self.thick, 0.0, |&value| value);
        self.grid
            .cubic(&padded, toward.as_dvec3().normalize_or(DVec3::Y), true)
    }

    /// Spin in 1/s in a direction from the middle.
    pub fn spin(&self, toward: Vec3) -> f64 {
        let padded = self.grid.padded(&self.spin, 0.0, |&value| value);
        self.grid
            .cubic(&padded, toward.as_dvec3().normalize_or(DVec3::Y), false)
    }

    /// Highest speed in m/s.
    pub fn top_speed(&self) -> f64 {
        let square = self.flow.iter().map(|flow| flow.length_squared());
        self.soap.radius * square.fold(0.0, f64::max).sqrt()
    }

    /// Thickness of each cell for a [`Film`](super::Film) on a ball.
    pub fn map(&self) -> FilmMap {
        FilmMap {
            size: [self.grid.columns as u32, self.grid.rows as u32],
            factors: self.thick.iter().map(|&thick| thick as f32).collect(),
        }
    }

    /// Push the film in a direction from the middle, as a breath or a finger close to it does. This adds
    /// `velocity` in m/s there, and less around it. `size` is in metres.
    pub fn push(&mut self, toward: Vec3, velocity: Vec3, size: f64) {
        let middle = toward.as_dvec3().normalize_or(DVec3::Y);
        let velocity = velocity.as_dvec3() / self.soap.radius;
        let size = (size / self.soap.radius).max(2.0 * self.grid.step);
        let grid = &self.grid;
        let columns = grid.columns;
        let pushed: Vec<[f64; 2]> = (0..self.thick.len())
            .map(|index| {
                let near = bump(grid.toward(index), middle, size);
                let [down, around] = grid.frame(index);
                [velocity.dot(down) * near, velocity.dot(around) * near]
            })
            .collect();
        for (index, spin) in self.spin.iter_mut().enumerate() {
            let (row, column) = (index / columns, index % columns);
            let at = |row: usize, column: usize| pushed[row * columns + column % columns];
            // Along the edges to the rows above and below. Those at the poles have no length.
            let edge = |low: usize| {
                if low == 0 || low == grid.rows {
                    return 0.0;
                }
                0.5 * (at(low - 1, column)[1] + at(low, column)[1]) * grid.edge[low]
            };
            let along = (edge(row + 1) - edge(row)) / grid.step;
            let across =
                (at(row, column + 1)[0] - at(row, column + columns - 1)[0]) / (2.0 * grid.step);
            *spin += (along - across) / grid.sine[row];
        }
        self.find_flow();
    }

    /// Go on by some seconds. A sixtieth is a good step.
    pub fn step(&mut self, seconds: f64) {
        self.carry(seconds);
        self.drain(seconds);
        // Gravity pulls thick film down: the curl of gravity times the logarithm of the thickness.
        let soap = self.soap;
        let pull = seconds * soap.gravity / soap.radius / (2.0 * self.grid.step);
        // Both layers of air that come along slow the film down.
        let weight = soap.density * self.mean_thickness() * 1e-9;
        let slower = 1.0 / (1.0 + seconds * 2.0 * AIR / (soap.air * weight));
        let columns = self.grid.columns;
        let thick = &self.thick;
        by_rows(&mut self.spin, columns, |row, spin| {
            let logs: Vec<f64> = (thick[row * columns..][..columns].iter())
                .map(|&thick| libm::log(thick))
                .collect();
            for (column, spin) in spin.iter_mut().enumerate() {
                let ahead = logs[(column + 1) % columns];
                let behind = logs[(column + columns - 1) % columns];
                *spin = (*spin - pull * (ahead - behind)) * slower;
            }
        });
        self.find_flow();
        self.seconds += seconds;
    }

    /// Move the thickness and the spin with the flow.
    fn carry(&mut self, seconds: f64) {
        let grid = &self.grid;
        let flow = grid.padded(&self.flow, DVec3::ZERO, |&flow| flow);
        let thick = grid.padded(&self.thick, 0.0, |&value| value);
        let spin = grid.padded(&self.spin, 0.0, |&value| value);
        let own = &self.flow;
        let mut both = vec![[0.0; 2]; own.len()];
        by_rows(&mut both, grid.columns, |row, cells| {
            for (column, cell) in cells.iter_mut().enumerate() {
                let index = row * grid.columns + column;
                let toward = grid.toward(index);
                // Where it was, by the flow half way there.
                let half = (toward - 0.5 * seconds * own[index]).normalize();
                let from = (toward - seconds * grid.linear(&flow, half)).normalize();
                *cell = [
                    grid.cubic(&thick, from, true),
                    grid.cubic(&spin, from, false),
                ];
            }
        });
        let before = grid.mean(&self.thick);
        for ((thick, spin), both) in self.thick.iter_mut().zip(&mut self.spin).zip(&both) {
            [*thick, *spin] = *both;
        }
        // Lookups don't keep the amount of water by themselves.
        let factor = before / grid.mean(&self.thick);
        for thick in &mut self.thick {
            *thick *= factor;
        }
    }

    /// Make the film thinner: by water that runs down inside of it, by what evaporates, and by the drop.
    fn drain(&mut self, seconds: f64) {
        let soap = self.soap;
        let grid = &self.grid;
        let columns = grid.columns;
        // Flow between two surfaces that stand still: `density gravity thick³ / (12 viscosity)`, with all
        // thicknesses in nanometres.
        let run = soap.density * soap.gravity / (12.0 * soap.viscosity) * 1e-18;
        let part = seconds * run / (soap.radius * grid.step);
        let mut above = vec![0.0; columns];
        for row in 0..grid.rows {
            let edge = grid.edge[row + 1];
            let cells = &mut self.thick[row * columns..][..columns];
            for (thick, above) in cells.iter_mut().zip(&mut above) {
                let down = edge * edge * *thick * *thick * *thick;
                *thick += part / grid.sine[row] * (*above - down);
                *above = down;
            }
        }
        let patches = self.patches();
        for row in 0..grid.rows {
            let up = PI - (row as f64 + 0.5) * grid.step;
            // Next to the drop, and less and less a drop's size further up.
            let near = bump_of((up - soap.drop).max(0.0) / (0.25 * soap.drop).max(grid.step));
            let cells = &mut self.thick[row * columns..][..columns];
            for (thick, patch) in cells.iter_mut().zip(&patches) {
                let left = libm::exp(-seconds * soap.thinning * near * patch);
                *thick = (*thick * left - seconds * soap.evaporation).max(THINNEST);
            }
        }
    }

    /// How fast the film gets thinner next to the drop, for each column: patches that come and go.
    fn patches(&self) -> Vec<f64> {
        const PATCHES: usize = 16;
        const PER_SECOND: f64 = 3.0;
        let time = self.seconds * PER_SECOND;
        let now = time.floor();
        let part = time - now;
        let value = |place: usize, later: u32| {
            let key = [self.seed, 2];
            let bits = random_at(key, [(place % PATCHES) as u32, now as u32 + later])[0];
            f64::from(bits) / 4_294_967_296.0
        };
        let smooth = |x: f64| x * x * (3.0 - 2.0 * x);
        let mix = |a: f64, b: f64, x: f64| a + (b - a) * smooth(x);
        let columns = self.grid.columns;
        (0..columns)
            .map(|column| {
                let at = (column * PATCHES) as f64 / columns as f64;
                let place = at.floor() as usize;
                let between = at - at.floor();
                let both =
                    [0, 1].map(|later| mix(value(place, later), value(place + 1, later), between));
                // Most of the ring stays as it is, and a few patches lose a lot.
                let strong = (2.0 * mix(both[0], both[1], part) - 1.0).max(0.0);
                4.0 * strong
            })
            .collect()
    }

    /// Find the flow that has the spin.
    fn find_flow(&mut self) {
        let stream = self.grid.stream(&self.spin);
        let grid = &self.grid;
        let padded = grid.padded(&stream, 0.0, |&value| value);
        let long = grid.columns + 2 * HALO;
        by_rows(&mut self.flow, grid.columns, |row, cells| {
            for (column, cell) in cells.iter_mut().enumerate() {
                let at = (row + HALO) * long + column + HALO;
                let around = (padded[at + 1] - padded[at - 1]) / (2.0 * grid.step);
                let down = (padded[at + long] - padded[at - long]) / (2.0 * grid.step);
                let frame = grid.frame(row * grid.columns + column);
                *cell = -around / grid.sine[row] * frame[0] + down * frame[1];
            }
        });
    }
}

/// How near a direction is to another one, from 1 to 0, for a bump of a size in radians.
fn bump(toward: DVec3, middle: DVec3, size: f64) -> f64 {
    bump_of((toward - middle).length() / size)
}

fn bump_of(away: f64) -> f64 {
    libm::exp(-0.5 * away * away)
}

/// Work on the rows of a field with a few threads. What they find doesn't depend on how many there are.
fn by_rows<T: Send>(cells: &mut [T], columns: usize, work: impl Fn(usize, &mut [T]) + Sync) {
    let rows = cells.len() / columns;
    let free = std::thread::available_parallelism().map_or(1, NonZero::get);
    // A thread has to have enough to do to be worth its start.
    let threads = free.min(MOST_THREADS).min(rows / 32).max(1);
    let share = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut parts = cells.chunks_mut(share * columns).enumerate();
        let own = parts.next();
        let work = &work;
        let all = |part: usize, cells: &mut [T]| {
            for (row, cells) in cells.chunks_mut(columns).enumerate() {
                work(part * share + row, cells);
            }
        };
        for (part, cells) in parts {
            scope.spawn(move || all(part, cells));
        }
        if let Some((part, cells)) = own {
            all(part, cells);
        }
    });
}

/// Cells on a ball. Rows go from its top to its bottom, and columns around it from `-x` over `-z`, as in
/// a [`FilmMap`]. No cell has its middle at a pole.
#[derive(Debug, Clone)]
struct Grid {
    rows: usize,
    columns: usize,
    /// Edge of a cell, in radians.
    step: f64,
    /// Sine of the angle from the top, in the middle of each row.
    sine: Vec<f64>,
    cosine: Vec<f64>,
    /// The same sine at the edge above each row, and at the lowest edge.
    edge: Vec<f64>,
    /// Direction of the middle of each column from the axis, as `x` and `z`.
    around: Vec<[f64; 2]>,
    /// `exp(-2 pi i k / columns)`.
    turns: Vec<Complex>,
    /// What the solution of Poisson's equation needs, for each row and each wave around the ball: one
    /// over what is left on the diagonal.
    pivots: Vec<f64>,
}

impl Grid {
    fn new(rows: usize) -> Self {
        let columns = 2 * rows;
        let step = PI / rows as f64;
        let angle = |row: usize| (row as f64 + 0.5) * step;
        let sine: Vec<f64> = (0..rows).map(|row| libm::sin(angle(row))).collect();
        let edge: Vec<f64> = (0..=rows)
            .map(|row| {
                if row == rows {
                    0.0
                } else {
                    libm::sin(row as f64 * step)
                }
            })
            .collect();
        let waves = rows + 1;
        let mut pivots = vec![0.0; rows * waves];
        for wave in 0..waves {
            for row in 0..rows {
                let turning = (wave * wave) as f64 * step * step / sine[row];
                let mut diagonal = edge[row] + edge[row + 1] + turning;
                if row > 0 {
                    diagonal -= edge[row] * edge[row] * pivots[(row - 1) * waves + wave];
                } else if wave == 0 {
                    // A constant can be added to the solution. This one makes it zero at the top.
                    diagonal += 1.0;
                }
                pivots[row * waves + wave] = 1.0 / diagonal;
            }
        }
        Self {
            rows,
            columns,
            step,
            cosine: (0..rows).map(|row| libm::cos(angle(row))).collect(),
            sine,
            edge,
            around: (0..columns)
                .map(|column| {
                    let turn = (column as f64 + 0.5) * step - PI;
                    [libm::cos(turn), libm::sin(turn)]
                })
                .collect(),
            turns: (0..columns / 2)
                .map(|k| Complex::turn(-2.0 * PI * k as f64 / columns as f64))
                .collect(),
            pivots,
        }
    }

    /// Direction of the middle of a cell from the middle of the ball.
    fn toward(&self, index: usize) -> DVec3 {
        let (row, [x, z]) = (index / self.columns, self.around[index % self.columns]);
        DVec3::new(self.sine[row] * x, self.cosine[row], self.sine[row] * z)
    }

    /// The directions down and around there.
    fn frame(&self, index: usize) -> [DVec3; 2] {
        let (row, [x, z]) = (index / self.columns, self.around[index % self.columns]);
        [
            DVec3::new(self.cosine[row] * x, -self.sine[row], self.cosine[row] * z),
            DVec3::new(-z, 0.0, x),
        ]
    }

    /// Mean over the area.
    fn mean(&self, field: &[f64]) -> f64 {
        let (mut sum, mut all) = (0.0, 0.0);
        for (row, cells) in field.chunks(self.columns).enumerate() {
            sum += self.sine[row] * cells.iter().sum::<f64>();
            all += self.sine[row] * self.columns as f64;
        }
        sum / all
    }

    /// A field with [`HALO`] cells more on each side. Beyond a pole, the ball goes on on its other side.
    fn padded<T: Copy + Send + Sync>(
        &self,
        field: &[T],
        zero: T,
        of: impl Fn(&T) -> T + Sync,
    ) -> Vec<T> {
        let (rows, columns) = (self.rows, self.columns);
        let long = columns + 2 * HALO;
        let mut padded = vec![zero; long * (rows + 2 * HALO)];
        for (at, line) in padded.chunks_mut(long).enumerate() {
            let (row, over) = if at < HALO {
                (HALO - 1 - at, columns / 2)
            } else if at >= rows + HALO {
                (2 * rows + HALO - 1 - at, columns / 2)
            } else {
                (at - HALO, 0)
            };
            let own = &field[row * columns..][..columns];
            for (place, cell) in line.iter_mut().enumerate() {
                *cell = of(&own[(place + columns - HALO + over) % columns]);
            }
        }
        padded
    }

    /// The first of the four cells around a direction in a padded field, and how far beyond its middle
    /// the direction is.
    fn place(&self, toward: DVec3) -> (usize, [f64; 2]) {
        let wide = (toward.x * toward.x + toward.z * toward.z).sqrt();
        let row = libm::atan2(wide, toward.y) / self.step - 0.5 + HALO as f64;
        let column = (libm::atan2(toward.z, toward.x) + PI) / self.step - 0.5 + HALO as f64;
        let (low, first) = (row.floor(), column.floor());
        let index = low as usize * (self.columns + 2 * HALO) + first as usize;
        (index, [row - low, column - first])
    }

    fn linear(&self, padded: &[DVec3], toward: DVec3) -> DVec3 {
        let (index, [down, across]) = self.place(toward);
        let long = self.columns + 2 * HALO;
        let line = |at: usize| padded[at] * (1.0 - across) + padded[at + 1] * across;
        line(index) * (1.0 - down) + line(index + long) * down
    }

    /// The value there, by a polynomial of the third degree through four cells each way. `within` keeps
    /// it between the values of the four nearest cells.
    fn cubic(&self, padded: &[f64], toward: DVec3, within: bool) -> f64 {
        let (index, parts) = self.place(toward);
        let long = self.columns + 2 * HALO;
        let [down, across] = parts.map(|x| {
            let (a, b, c) = (x + 1.0, x - 1.0, x - 2.0);
            [
                -x * b * c / 6.0,
                a * b * c / 2.0,
                -a * x * c / 2.0,
                a * x * b / 6.0,
            ]
        });
        let corner = index - long - 1;
        let mut sum = 0.0;
        for (i, down) in down.iter().enumerate() {
            let line = &padded[corner + i * long..][..4];
            sum += down * (0..4).map(|j| across[j] * line[j]).sum::<f64>();
        }
        if within {
            let near = [index, index + 1, index + long, index + long + 1].map(|at| padded[at]);
            let low = near.iter().copied().fold(f64::INFINITY, f64::min);
            let high = near.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            sum = sum.clamp(low, high);
        }
        sum
    }

    /// The stream function whose Laplacian on a ball with a radius of one is the spin. The mean of the spin
    /// doesn't count, because there is none on a closed ball.
    fn stream(&self, spin: &[f64]) -> Vec<f64> {
        let (rows, columns) = (self.rows, self.columns);
        let waves = rows + 1;
        let mean = self.mean(spin);
        // Two rows are transformed together, as the real and the imaginary part of one.
        let mut lines = vec![Complex::ZERO; rows / 2 * columns];
        by_rows(&mut lines, columns, |pair, line| {
            let both = &spin[2 * pair * columns..][..2 * columns];
            for (column, cell) in line.iter_mut().enumerate() {
                *cell = complex(both[column] - mean, both[columns + column] - mean);
            }
            self.transform(line);
        });
        // Down from the top, and back up.
        let mut found = vec![Complex::ZERO; rows * waves];
        for row in 0..rows {
            let line = &lines[row / 2 * columns..][..columns];
            let weight = -self.sine[row] * self.step * self.step;
            for wave in 0..waves {
                let (one, other) = (line[wave], line[(columns - wave) % columns].conj());
                let own = if row % 2 == 0 {
                    (one + other) * 0.5
                } else {
                    (one - other) * complex(0.0, -0.5)
                };
                let mut value = own * weight;
                if row > 0 {
                    value += found[(row - 1) * waves + wave] * self.edge[row];
                }
                found[row * waves + wave] = value * self.pivots[row * waves + wave];
            }
        }
        for row in (0..rows - 1).rev() {
            for wave in 0..waves {
                let below = found[(row + 1) * waves + wave];
                let part = self.edge[row + 1] * self.pivots[row * waves + wave];
                found[row * waves + wave] += below * part;
            }
        }
        // The way back is the same transform of the conjugate.
        by_rows(&mut lines, columns, |pair, line| {
            let own = &found[2 * pair * waves..][..2 * waves];
            for (column, cell) in line.iter_mut().enumerate() {
                let value = |row: usize| {
                    let row = &own[row * waves..][..waves];
                    if column < waves {
                        row[column]
                    } else {
                        row[columns - column].conj()
                    }
                };
                *cell = (value(0) + value(1) * Complex::I).conj();
            }
            self.transform(line);
        });
        let mut stream = vec![0.0; rows * columns];
        let scale = 1.0 / columns as f64;
        for (row, cells) in stream.chunks_mut(columns).enumerate() {
            let line = &lines[row / 2 * columns..][..columns];
            for (cell, value) in cells.iter_mut().zip(line) {
                *cell = scale * if row % 2 == 0 { value.re } else { -value.im };
            }
        }
        stream
    }

    /// The Fourier transform of a row, with the sign of `exp(-i k x)` (Cooley and Tukey 1965).
    fn transform(&self, line: &mut [Complex]) {
        let count = line.len();
        let bits = count.trailing_zeros();
        for index in 0..count {
            let other = index.reverse_bits() >> (usize::BITS - bits);
            if index < other {
                line.swap(index, other);
            }
        }
        let mut half = 1;
        while half < count {
            let stride = count / (2 * half);
            for block in line.chunks_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                for (k, (a, b)) in low.iter_mut().zip(high).enumerate() {
                    let turned = *b * self.turns[k * stride];
                    *b = *a - turned;
                    *a += turned;
                }
            }
            half *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ball of water skin without anything that slows it down or thins it.
    fn free() -> Soap {
        Soap {
            air: f64::INFINITY,
            viscosity: f64::INFINITY,
            thinning: 0.0,
            ..Soap::default()
        }
    }

    /// A pattern on the ball of the second degree that isn't along the grid.
    fn wave(toward: DVec3) -> f64 {
        toward.x * toward.y
    }

    #[test]
    fn a_pattern_has_the_flow_of_its_spin() {
        // For a pattern of degree `l`, the stream function is the spin over `-l (l + 1)`.
        let mut last = f64::INFINITY;
        for rows in [16, 32, 64] {
            let grid = Grid::new(rows);
            let field = |of: fn(DVec3) -> f64| -> Vec<f64> {
                (0..2 * rows * rows)
                    .map(|index| of(grid.toward(index)))
                    .collect()
            };
            let mut worst = 0.0_f64;
            for (of, degree) in [
                (wave as fn(DVec3) -> f64, 2.0),
                (|v| v.x * v.y * v.z, 3.0),
                (|v| v.y, 1.0),
                (|v| v.x, 1.0),
            ] {
                let spin = field(of);
                let stream = grid.stream(&spin);
                let mean = grid.mean(&stream);
                for (stream, spin) in stream.iter().zip(&spin) {
                    let off = stream - mean + spin / (degree * (degree + 1.0));
                    worst = worst.max(off.abs());
                }
            }
            println!("{rows} rows: off by {worst:.2e}");
            assert!(worst < 0.3 * last);
            last = worst;
        }
        assert!(last < 3e-4);
    }

    #[test]
    fn a_film_that_turns_as_a_whole_carries_its_pattern_around() {
        let mut last = f64::INFINITY;
        for rows in [32, 64] {
            let soap = Soap {
                gravity: 0.0,
                ..free()
            };
            let mut bubble = Bubble::new(soap, rows, 500.0, 1);
            // Around `x`, right through both poles of the grid.
            let rate = 2.0;
            let pattern = |v: DVec3| 500.0 * (1.0 + 0.3 * wave(v) + 0.2 * v.z);
            bubble.set(pattern, |v| 2.0 * rate * v.x);
            let steps = 60 * rows / 32;
            for _ in 0..steps {
                bubble.step(1.0 / steps as f64);
            }
            // Turned back by hand. Its sense: the spin is above zero from down towards around.
            let (sine, cosine) = (libm::sin(rate), libm::cos(rate));
            let worst = (0..bubble.thick.len())
                .map(|index| {
                    let v = bubble.grid.toward(index);
                    let back =
                        DVec3::new(v.x, cosine * v.y - sine * v.z, sine * v.y + cosine * v.z);
                    (bubble.thick[index] - pattern(back)).abs() / 500.0
                })
                .fold(0.0, f64::max);
            println!("{rows} rows: off by {worst:.2e} of the thickness after a turn by 2 radians");
            assert!(worst < 0.45 * last);
            last = worst;
        }
        assert!(last < 5e-3);
    }

    /// Film that lies in layers, thick below and thin above, swings back if it is moved. For a small pattern
    /// of degree `l` and order `m` and a thickness of `exp(-a y)`, the square of its rate is
    /// `gravity a / radius` times `m² / (l (l + 1))`.
    #[test]
    fn a_layered_film_swings_at_the_right_rate() {
        for (of, degree, order) in [
            ((|v| v.x) as fn(DVec3) -> f64, 1.0, 1.0),
            (wave, 2.0, 1.0),
            (|v| v.x * v.z, 2.0, 2.0),
        ] {
            let mut bubble = Bubble::new(free(), 64, 500.0, 1);
            let layers: f64 = 0.8;
            bubble.set(|v| 500.0 * libm::exp(-layers * v.y), |v| 0.02 * of(v));
            let soap = bubble.soap;
            let right = libm::sqrt(
                soap.gravity * layers / soap.radius * order * order / (degree * (degree + 1.0)),
            );
            // The spin of a place starts at its highest and goes as a cosine.
            let toward = DVec3::new(0.6, 0.5, 0.6).normalize().as_vec3();
            let step = 1.0 / 240.0;
            let mut crossings = Vec::new();
            let mut before = bubble.spin(toward);
            for index in 0..600 {
                bubble.step(step);
                let now = bubble.spin(toward);
                if (now > 0.0) != (before > 0.0) {
                    crossings.push((f64::from(index) + before / (before - now)) * step);
                }
                before = now;
            }
            let half =
                (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
            let rate = PI / half;
            println!("degree {degree}, order {order}: {rate:.4} per second, should be {right:.4}");
            assert!((rate / right - 1.0).abs() < 5e-3);
        }
    }

    #[test]
    fn the_top_thins_by_the_law_of_water_between_two_walls() {
        // There, `1 / thick²` grows by `density gravity / (3 viscosity radius)` in each second.
        let soap = Soap {
            thinning: 0.0,
            ..Soap::default()
        };
        let mut bubble = Bubble::new(soap, 64, 3000.0, 1);
        bubble.set(|_| 20_000.0, |_| 0.0);
        let before = bubble.mean_thickness();
        for _ in 0..200 {
            bubble.step(0.05);
        }
        let rate = soap.density * soap.gravity / (3.0 * soap.viscosity * soap.radius);
        let right = 1e9 / libm::sqrt(1.0 / (2e-5 * 2e-5) + rate * 10.0);
        let found = bubble.thickness(Vec3::Y);
        println!("top: {found:.1} nm after 10 s, should be {right:.1}");
        assert!((found / right - 1.0).abs() < 0.01);
        // No water is lost.
        assert!((bubble.mean_thickness() / before - 1.0).abs() < 1e-9);
    }

    #[test]
    fn air_slows_the_film_down() {
        let soap = Soap {
            gravity: 0.0,
            viscosity: f64::INFINITY,
            thinning: 0.0,
            ..Soap::default()
        };
        let mut bubble = Bubble::new(soap, 32, 800.0, 1);
        bubble.set(|_| 800.0, |v| 5.0 * v.y);
        let rate = 2.0 * AIR / (soap.air * soap.density * 800e-9);
        let before = bubble.top_speed();
        for _ in 0..1000 {
            bubble.step(1e-4);
        }
        let found = bubble.top_speed() / before;
        let right = libm::exp(-0.1 * rate);
        println!("{found:.5} of the speed is left, should be {right:.5}");
        assert!((found - right).abs() < 1e-3);
    }

    #[test]
    fn a_push_moves_the_film_that_way() {
        let mut bubble = Bubble::new(free(), 64, 500.0, 1);
        bubble.set(|_| 500.0, |_| 0.0);
        bubble.push(Vec3::Z, Vec3::X * 0.1, 0.01);
        let near = |toward: Vec3| {
            let flow = bubble.grid.padded(&bubble.flow, DVec3::ZERO, |&flow| flow);
            bubble.grid.linear(&flow, toward.as_dvec3()) * bubble.soap.radius
        };
        let there = near(Vec3::Z);
        println!(
            "flow there: {there:.4?}, on the other side: {:.4?}",
            near(Vec3::NEG_Z)
        );
        // The film can't pile up, so a part of the push goes into pressure: half of it.
        assert!(there.x > 0.03 && there.x < 0.1 && there.y.abs() < 1e-3);
        assert!(near(Vec3::NEG_Z).length() < 0.1 * there.x);
    }

    #[test]
    fn a_bubble_gets_thin_from_its_top_and_repeats_itself() {
        let run = || {
            let mut bubble = Bubble::new(Soap::default(), 64, 600.0, 7);
            for _ in 0..600 {
                bubble.step(1.0 / 60.0);
            }
            bubble
        };
        let (bubble, again) = (run(), run());
        let (top, middle, low) = (
            bubble.thickness(Vec3::Y),
            bubble.thickness(Vec3::X),
            bubble.thickness(Vec3::new(0.7, -0.7, 0.0)),
        );
        let mean = bubble.mean_thickness();
        println!(
            "after 10 s: {top:.0} nm at the top, {middle:.0} in the middle, {low:.0} below, mean \
             {mean:.0}, speed {:.3} m/s",
            bubble.top_speed()
        );
        assert!(top < middle && middle < low);
        assert!(mean < 600.0 && mean > 100.0);
        assert_eq!(bubble.map(), again.map());
    }
}
