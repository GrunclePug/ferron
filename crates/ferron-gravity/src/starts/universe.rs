//! A piece of a young universe, which gravity turns into a web of galaxies.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::DVec3;
use ferron_core::{D3, Rng};

use super::normal;
use crate::Body;

/// A ball cut out of a universe that is filled with matter and expands just fast enough to never
/// stop, as Einstein and de Sitter described in 1932. What surrounds an even ball doesn't pull on
/// it, so it can be simulated alone, in ordinary space.
///
/// The matter starts almost even. How uneven it is at each scale comes from cold dark matter, as
/// in Bardeen, Bond, Kaiser and Szalay 1986, and the bodies are moved to match that as in
/// Zel'dovich 1970.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Universe {
    /// The radius that the ball will have today, in units that `megaparsec` tells.
    pub radius: f64,
    /// About how many bodies there are. They start on a lattice, so not every number fits.
    pub count: usize,
    /// How large the universe is at the start, by its size today. Everything has to be nearly
    /// even still, so at most about 0.1.
    pub start: f64,
    /// How uneven it would be today over 8 megaparsecs (by h) if nothing had fallen together,
    /// known as sigma-8. The real one has about 0.8.
    pub unevenness: f64,
    /// How fast it expands today: the speed of something by its distance.
    pub hubble: f64,
    /// Length of a million parsecs.
    pub megaparsec: f64,
    /// The constant of gravity.
    pub gravity: f64,
}

/// The Hubble constant that turns megaparsecs into those "by h", in km/s for each megaparsec.
const HUBBLE: f64 = 0.68;

/// Most cells along each side of the grid for the first unevenness.
const MOST: usize = 128;

impl Universe {
    /// How long after the beginning the universe has a `size`, by its size today.
    pub fn time(&self, size: f64) -> f64 {
        2.0 / (3.0 * self.hubble) * size * size.sqrt()
    }

    /// How large it is at a time after the beginning, by its size today.
    pub fn size(&self, time: f64) -> f64 {
        libm::pow(1.5 * self.hubble * time, 2.0 / 3.0)
    }

    /// The mass of everything in the ball.
    pub fn mass(&self) -> f64 {
        self.hubble * self.hubble * self.radius * self.radius * self.radius / (2.0 * self.gravity)
    }

    /// The bodies at the start. All have the same mass.
    pub fn bodies(&self, rng: &mut Rng) -> Vec<Body<D3>> {
        // How far apart they are, and a grid that has a cell for each if that isn't too much.
        let apart = self.radius * libm::cbrt(4.0 / 3.0 * PI / self.count.max(1) as f64);
        let across = 2.0 * self.radius / apart + 1.0;
        let cells = (across as usize).next_power_of_two().clamp(8, MOST);
        let cell = apart.max(across * apart / cells as f64);
        let shifts = Shifts::new(self, cells, cell, rng);

        let rows = (self.radius / apart) as i32 + 1;
        let mut bodies = Vec::new();
        // The growth of what is uneven goes with the size of the universe.
        let speed = self.hubble / self.start.sqrt();
        for x in -rows..rows {
            for y in -rows..rows {
                for z in -rows..rows {
                    let place = [x, y, z].map(|i| (f64::from(i) + 0.5) * apart);
                    let place = DVec3::from_array(place);
                    if place.length() < self.radius {
                        let shift = shifts.at(place) * self.start;
                        bodies.push(Body {
                            mass: 0.0,
                            place: (place + shift) * self.start,
                            velocity: (place + 2.0 * shift) * speed,
                        });
                    }
                }
            }
        }
        let mass = self.mass() / bodies.len() as f64;
        for body in &mut bodies {
            body.mass = mass;
        }
        bodies
    }

    /// How uneven the matter is at waves of `k` radians in a megaparsec by h. Not to scale.
    fn power(k: f64) -> f64 {
        let q = k / 0.21;
        let near = libm::log1p(2.34 * q) / (2.34 * q);
        let (a, b, c) = (16.1 * q, 5.46 * q, 6.71 * q);
        let far = 1.0 + 3.89 * q + a * a + b * b * b + c * c * c * c;
        libm::pow(k, 0.965) * near * near / far.sqrt()
    }

    /// What to multiply [`Universe::power`] with, for the right unevenness.
    fn scale(&self) -> f64 {
        const STEPS: u32 = 2000;
        let step = libm::log(1e6) / f64::from(STEPS);
        let sum: f64 = (0..STEPS)
            .map(|i| {
                let k = 1e-4 * libm::exp((f64::from(i) + 0.5) * step);
                let x = 8.0 * k;
                // What a wave does on average to a ball with a radius of 8.
                let ball = 3.0 * (libm::sin(x) - x * libm::cos(x)) / (x * x * x);
                k * k * k * Self::power(k) * ball * ball * step
            })
            .sum();
        self.unevenness * self.unevenness * TAU * PI / sum
    }
}

/// How far matter has moved by today, on a grid that repeats.
struct Shifts {
    cells: usize,
    cell: f64,
    shifts: Vec<DVec3>,
}

impl Shifts {
    fn new(universe: &Universe, cells: usize, cell: f64, rng: &mut Rng) -> Self {
        let count = cells * cells * cells;
        // Noise is as uneven at every scale. Then each wave gets the height it should have.
        let mut noise: Vec<[f64; 2]> = (0..count).map(|_| [normal(rng), 0.0]).collect();
        waves(&mut noise, cells, false);
        let unit = universe.megaparsec / HUBBLE;
        let apart = cell / unit;
        let scale = universe.scale() / (apart * apart * apart);
        let turn = |i: usize| {
            // The second half are waves that go the other way. The one in the middle has none.
            let i = match i.cmp(&(cells / 2)) {
                std::cmp::Ordering::Less => i as f64,
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => i as f64 - cells as f64,
            };
            TAU * i / (cells as f64 * apart)
        };
        // Two real numbers fit in a complex one: x and y in the first, and z in the second.
        let mut flat = vec![[0.0; 2]; count];
        let mut up = vec![[0.0; 2]; count];
        for (i, &[re, im]) in noise.iter().enumerate() {
            let k = DVec3::new(
                turn(i / (cells * cells)),
                turn(i / cells % cells),
                turn(i % cells),
            );
            let square = k.length_squared();
            if square > 0.0 {
                let height = (scale * Universe::power(square.sqrt())).sqrt() / square;
                // Times i k.
                let (re, im) = (-im * height, re * height);
                flat[i] = [re * k.x - im * k.y, im * k.x + re * k.y];
                up[i] = [re * k.z, im * k.z];
            }
        }
        waves(&mut flat, cells, true);
        waves(&mut up, cells, true);
        let shifts = flat.iter().zip(&up);
        Self {
            cells,
            cell,
            shifts: shifts
                .map(|(&[x, y], &[z, _])| DVec3::new(x, y, z) * unit)
                .collect(),
        }
    }

    /// Between the middles of the cells around a place.
    fn at(&self, place: DVec3) -> DVec3 {
        let at = place / self.cell + DVec3::splat(0.5 * self.cells as f64 - 0.5);
        // On a lattice that fits, all of this is right in the middle of a cell.
        let at = (at * 1e6).round() / 1e6;
        let low = at.floor();
        let part = at - low;
        let mut sum = DVec3::ZERO;
        for corner in 0..8 {
            let mut share = 1.0;
            let mut index = 0;
            for axis in 0..3 {
                let up = corner >> axis & 1;
                share *= if up == 1 {
                    part[axis]
                } else {
                    1.0 - part[axis]
                };
                let i = (low[axis] as i64 + up).rem_euclid(self.cells as i64);
                index = index * self.cells + i as usize;
            }
            sum += self.shifts[index] * share;
        }
        sum
    }
}

/// The Fourier transform of a cube of complex numbers in place, or its inverse. The number of
/// `cells` along a side has to be a power of 2.
fn waves(cube: &mut [[f64; 2]], cells: usize, back: bool) {
    let sign = if back { 1.0 } else { -1.0 };
    let turns: Vec<[f64; 2]> = (0..cells / 2)
        .map(|i| {
            let angle = sign * TAU * i as f64 / cells as f64;
            [libm::cos(angle), libm::sin(angle)]
        })
        .collect();
    let bits = cells.trailing_zeros();
    let mut line = vec![[0.0; 2]; cells];
    for stride in [1, cells, cells * cells] {
        for start in (0..cube.len()).filter(|i| i / stride % cells == 0) {
            // Cooley and Tukey 1965: put them in the order of their reversed bits, and then join
            // pairs, pairs of pairs and so on.
            for (i, to) in line.iter_mut().enumerate() {
                let from = i.reverse_bits() >> (usize::BITS - bits);
                *to = cube[start + from * stride];
            }
            let mut half = 1;
            while half < cells {
                let step = cells / (2 * half);
                for pair in line.chunks_exact_mut(2 * half) {
                    let (low, high) = pair.split_at_mut(half);
                    for (i, (a, b)) in low.iter_mut().zip(high).enumerate() {
                        let [cos, sin] = turns[i * step];
                        let turned = [b[0] * cos - b[1] * sin, b[0] * sin + b[1] * cos];
                        *b = [a[0] - turned[0], a[1] - turned[1]];
                        *a = [a[0] + turned[0], a[1] + turned[1]];
                    }
                }
                half *= 2;
            }
            let scale = if back { 1.0 / cells as f64 } else { 1.0 };
            for (i, &[re, im]) in line.iter().enumerate() {
                cube[start + i * stride] = [re * scale, im * scale];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNIVERSE: Universe = Universe {
        radius: 60.0,
        count: 30_000,
        start: 0.05,
        unevenness: 0.8,
        hubble: 0.07,
        megaparsec: 1.0,
        gravity: 4.4983e-5,
    };

    #[test]
    fn waves_go_there_and_back() {
        let mut rng = Rng::new(5, 0);
        let start: Vec<[f64; 2]> = (0..512)
            .map(|_| [normal(&mut rng), normal(&mut rng)])
            .collect();
        let mut cube = start.clone();
        waves(&mut cube, 8, false);
        // The sum that a transform stands for, for one of its waves.
        let mut sum = [0.0; 2];
        for (i, &[re, im]) in start.iter().enumerate() {
            let turn = -TAU * (3 * (i / 64) + 5 * (i / 8 % 8) + 6 * (i % 8)) as f64 / 8.0;
            sum[0] += re * libm::cos(turn) - im * libm::sin(turn);
            sum[1] += re * libm::sin(turn) + im * libm::cos(turn);
        }
        let got = cube[3 * 64 + 5 * 8 + 6];
        assert!((got[0] - sum[0]).abs() + (got[1] - sum[1]).abs() < 1e-10);
        waves(&mut cube, 8, true);
        for (a, b) in cube.iter().zip(&start) {
            assert!((a[0] - b[0]).abs() + (a[1] - b[1]).abs() < 1e-12);
        }
    }

    #[test]
    fn it_is_as_uneven_as_it_should_be() {
        // The matter in cells of about 8 megaparsecs by h: move the bodies as far as they would
        // go by today, but only by a hundredth, so that they don't cross.
        let universe = Universe {
            radius: 200.0,
            count: 250_000,
            ..UNIVERSE
        };
        let apart = universe.radius * libm::cbrt(4.0 / 3.0 * PI / universe.count as f64);
        let shifts = Shifts::new(&universe, 128, apart, &mut Rng::new(6, 0));
        // How much less matter there is in a ball: what has left through its surface.
        let radius = 8.0 / HUBBLE;
        let mut rng = Rng::new(7, 0);
        let mut squares = 0.0;
        const BALLS: usize = 1500;
        for _ in 0..BALLS {
            let middle = DVec3::from_array(std::array::from_fn(|_| {
                f64::from(rng.next_f32()) * 64.0 * apart
            }));
            let mut out = 0.0;
            for _ in 0..300 {
                let to: DVec3 = super::super::direction::<D3>(&mut rng);
                out += shifts.at(middle + to * radius).dot(to) / 300.0;
            }
            squares += libm::pow(3.0 * out / radius, 2.0) / BALLS as f64;
        }
        // The grid cuts off the smallest waves, and there are only so many of the largest.
        let got = squares.sqrt();
        assert!((0.68..0.86).contains(&got), "{got}");
    }

    #[test]
    fn it_expands_just_fast_enough() {
        let bodies = UNIVERSE.bodies(&mut Rng::new(8, 0));
        assert!((bodies.len() as f64 / 30_000.0 - 1.0).abs() < 0.02);
        let mass: f64 = bodies.iter().map(|body| body.mass).sum();
        assert!((mass / UNIVERSE.mass() - 1.0).abs() < 1e-9);
        // The kinetic energy is the opposite of the potential energy of an even ball.
        let kinetic: f64 = bodies
            .iter()
            .map(|b| 0.5 * b.mass * b.velocity.length_squared())
            .sum();
        let radius = UNIVERSE.radius * UNIVERSE.start;
        let potential = 0.6 * UNIVERSE.gravity * mass * mass / radius;
        assert!((kinetic / potential - 1.0).abs() < 0.02);
        assert!((UNIVERSE.size(UNIVERSE.time(0.3)) - 0.3).abs() < 1e-12);
    }
}
