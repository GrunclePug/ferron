//! Disc galaxies that start close to a steady state.
//!
//! The halo of dark matter and the bulge have the shape of Hernquist 1990. Their speeds come from
//! the formula of Eddington 1916, in the potential of everything together, as in Yurin and
//! Springel 2014 and Miki and Umemura 2018. The disc is exponential, and its bodies go round with
//! the random motion that Toomre 1964 found to keep it from falling to pieces.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::{DMat3, DVec3};
use ferron_core::{D3, Rng};

use super::{direction, normal, random, rest};
use crate::Body;

/// One part of a [`Galaxy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Part {
    pub mass: f64,
    /// For the halo and the bulge, a quarter of the mass is within this radius. For the disc it
    /// is how far one goes until the density has dropped by a factor of e.
    pub radius: f64,
    /// How many bodies make it up. Without any it is not there at all.
    pub count: usize,
}

/// A disc galaxy around the origin, which turns counter-clockwise when seen from above, where z
/// is up. Use whatever units you like, as long as `gravity` has the same.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Galaxy {
    /// Dark matter.
    pub halo: Part,
    /// The old stars in the middle.
    pub bulge: Part,
    pub disc: Part,
    /// How thick the disc is: three quarters of it are within this height of the middle.
    pub height: f64,
    /// How much random motion the disc has. Below 1 it falls to pieces. From 1.2 to 2 it grows
    /// spiral arms, and with more it is too hot for them.
    pub toomre: f64,
    /// The constant of gravity.
    pub gravity: f64,
}

/// The bodies of a [`Galaxy`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GalaxyBodies {
    pub halo: Vec<Body<D3>>,
    pub bulge: Vec<Body<D3>>,
    pub disc: Vec<Body<D3>>,
}

impl GalaxyBodies {
    /// Tilt the galaxy around the x axis, turn it around the z axis (both in radians), and send
    /// it on its way.
    pub fn moved(mut self, tilt: f64, turn: f64, place: DVec3, velocity: DVec3) -> Self {
        let turn = DMat3::from_cols(
            DVec3::new(libm::cos(turn), libm::sin(turn), 0.0),
            DVec3::new(-libm::sin(turn), libm::cos(turn), 0.0),
            DVec3::Z,
        ) * DMat3::from_cols(
            DVec3::X,
            DVec3::new(0.0, libm::cos(tilt), libm::sin(tilt)),
            DVec3::new(0.0, -libm::sin(tilt), libm::cos(tilt)),
        );
        for part in [&mut self.halo, &mut self.bulge, &mut self.disc] {
            for body in part {
                body.place = turn * body.place + place;
                body.velocity = turn * body.velocity + velocity;
            }
        }
        self
    }
}

impl Part {
    fn is_there(&self) -> bool {
        self.count > 0 && self.mass > 0.0
    }

    fn real_mass(&self) -> f64 {
        if self.is_there() { self.mass } else { 0.0 }
    }

    /// Bodies at distances as in Hernquist 1990, without the outermost 3% of the mass, which go
    /// on forever.
    fn far(&self, rng: &mut Rng) -> f64 {
        let root = (0.97 * random(rng)).sqrt();
        self.radius * root / (1.0 - root)
    }
}

impl Galaxy {
    /// How deep the potential is at a distance, with the disc spread over a ball.
    fn depth(&self, r: f64) -> f64 {
        let ball = |part: &Part| part.real_mass() / (r + part.radius);
        // 1 - e^-x over x, which is 1 in the middle.
        let x = r / self.disc.radius;
        let disc = self.disc.real_mass() * -libm::expm1(-x) / r;
        self.gravity * (ball(&self.halo) + ball(&self.bulge) + disc)
    }

    /// The mass within a distance, with the disc spread over a ball.
    fn inside(&self, r: f64) -> f64 {
        let ball = |part: &Part| part.real_mass() * r * r / ((r + part.radius) * (r + part.radius));
        let x = r / self.disc.radius;
        let disc = self.disc.real_mass() * (1.0 - (1.0 + x) * libm::exp(-x));
        ball(&self.halo) + ball(&self.bulge) + disc
    }

    /// The density at a distance, times 4π.
    fn density(&self, r: f64) -> f64 {
        let ball = |part: &Part| {
            2.0 * part.real_mass() * part.radius
                / (r * (r + part.radius) * (r + part.radius) * (r + part.radius))
        };
        let x = r / self.disc.radius;
        let disc =
            self.disc.real_mass() * libm::exp(-x) / (self.disc.radius * self.disc.radius * r);
        ball(&self.halo) + ball(&self.bulge) + disc
    }

    /// The speed that a body needs at a distance from the middle to get away for good.
    pub fn escape_speed(&self, distance: f64) -> f64 {
        (2.0 * self.depth(distance)).sqrt()
    }

    /// Make the bodies. Those of each part have the same mass.
    pub fn bodies(&self, rng: &mut Rng) -> GalaxyBodies {
        let mut bodies = GalaxyBodies {
            halo: self.ball(&self.halo, rng),
            bulge: self.ball(&self.bulge, rng),
            disc: self.disc(rng),
        };
        for part in [&mut bodies.halo, &mut bodies.bulge, &mut bodies.disc] {
            rest(part);
        }
        bodies
    }

    fn ball(&self, part: &Part, rng: &mut Rng) -> Vec<Body<D3>> {
        if !part.is_there() {
            return Vec::new();
        }
        let speeds = Speeds::new(self, part);
        (0..part.count)
            .map(|_| {
                let far = part.far(rng);
                let speed = speeds.pick(far, random(rng)) * self.escape_speed(far);
                Body {
                    mass: part.mass / part.count as f64,
                    place: direction::<D3>(rng) * far,
                    velocity: direction::<D3>(rng) * speed,
                }
            })
            .collect()
    }

    /// The square of the speed that keeps a body on a circle in the plane of the disc.
    ///
    /// The part of the disc itself is that of Freeman 1970.
    fn circular_squared(&self, r: f64) -> f64 {
        let ball = |part: &Part| part.real_mass() * r / ((r + part.radius) * (r + part.radius));
        let y = 0.5 * r / self.disc.radius;
        let disc = 2.0 * self.disc.real_mass() / self.disc.radius * y * y * bessel(y);
        self.gravity * (ball(&self.halo) + ball(&self.bulge) + disc)
    }

    fn disc(&self, rng: &mut Rng) -> Vec<Body<D3>> {
        let disc = &self.disc;
        if !disc.is_there() {
            return Vec::new();
        }
        const POINTS: usize = 512;
        const MOST: f64 = 12.0;
        let step = MOST * disc.radius / POINTS as f64;
        let circular: Vec<f64> = (0..=POINTS + 1)
            .map(|i| self.circular_squared(step * (i as f64).max(0.01)))
            .collect();
        // The squares of how often a body goes round, and how often it goes in and out.
        let rates = |r: f64| {
            let at = (r / step).clamp(1.0, POINTS as f64);
            let i = (at as usize).min(POINTS);
            let part = at - i as f64;
            let square = circular[i] + (circular[i + 1] - circular[i]) * part;
            let slope = (circular[i + 1] - circular[i]) / step;
            let r = r.max(step);
            let round = square / (r * r);
            (square, round, (2.0 * round + slope / r).max(round))
        };
        let surface =
            |r: f64| disc.mass / (TAU * disc.radius * disc.radius) * libm::exp(-r / disc.radius);
        // Random motion along the radius falls off with the density, so that the disc is equally
        // thick everywhere. It is what Toomre asks for where that is most, near 2 radii.
        let reference = 2.0 * disc.radius;
        let (_, _, in_and_out) = rates(reference);
        let radial = self.toomre * 3.36 * self.gravity * surface(reference) / in_and_out.sqrt();
        let radial_squared = |r: f64| radial * radial * libm::exp((reference - r) / disc.radius);

        (0..disc.count)
            .map(|_| {
                let r = disc.radius * exponential(random(rng) * 0.999);
                let angle = TAU * random(rng);
                let z = self.height * libm::atanh((2.0 * random(rng) - 1.0) * 0.9999);
                let (square, round, in_and_out) = rates(r);
                // Never more than the orbits have to spare.
                let radial = radial_squared(r).min(0.25 * square);
                let share = in_and_out / (4.0 * round);
                // Those with random motion lag behind (Binney and Tremaine 2008, 4.228).
                let mean = square + radial * (1.0 - share - 2.0 * r / disc.radius);
                let up = PI * self.gravity * surface(r) * self.height;
                let outward = radial.sqrt() * normal(rng);
                let along = mean.max(0.0).sqrt() + (radial * share).sqrt() * normal(rng);
                let (sin, cos) = (libm::sin(angle), libm::cos(angle));
                Body {
                    mass: disc.mass / disc.count as f64,
                    place: DVec3::new(r * cos, r * sin, z),
                    velocity: DVec3::new(
                        outward * cos - along * sin,
                        outward * sin + along * cos,
                        up.sqrt() * normal(rng),
                    ),
                }
            })
            .collect()
    }
}

/// The `x` for which `1 - (1 + x) e^-x` is `part`: how far out that part of an exponential disc
/// reaches.
fn exponential(part: f64) -> f64 {
    let (mut low, mut high) = (0.0, 40.0);
    for _ in 0..40 {
        let middle = 0.5 * (low + high);
        if 1.0 - (1.0 + middle) * libm::exp(-middle) < part {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// `I0(y) K0(y) - I1(y) K1(y)` with the modified Bessel functions, from their integrals.
fn bessel(y: f64) -> f64 {
    const STEPS: usize = 200;
    // Even steps are as good as it gets for functions that are periodic, or vanish at the end.
    let (mut i0, mut i1) = (0.0, 0.0);
    for step in 0..STEPS {
        let cos = libm::cos(PI * (step as f64 + 0.5) / STEPS as f64);
        let part = libm::exp(y * (cos - 1.0)) / STEPS as f64;
        i0 += part;
        i1 += part * cos;
    }
    // Beyond this, `y cosh t` is so large that nothing is left.
    let end = libm::acosh(1.0 + 40.0 / y);
    let (mut k0, mut k1) = (0.0, 0.0);
    for step in 0..=STEPS {
        let cosh = libm::cosh(end * step as f64 / STEPS as f64);
        let ends = if step == 0 || step == STEPS { 0.5 } else { 1.0 };
        let part = ends * libm::exp(y * (1.0 - cosh)) * end / STEPS as f64;
        k0 += part;
        k1 += part * cosh;
    }
    i0 * k0 - i1 * k1
}

/// How fast bodies of a ball move, at each distance.
struct Speeds {
    /// The logarithm of the first distance, and the step between two.
    first: f64,
    step: f64,
    /// For each distance: speeds that more and more of the bodies stay below, by the speed to
    /// escape from there. The fastest are few, so steps get smaller towards them: `i` steps
    /// before the end, `(i / PARTS)²` of the bodies are faster.
    parts: Vec<[f64; PARTS + 1]>,
}

const PARTS: usize = 128;
const DISTANCES: usize = 200;
const ENERGIES: usize = 600;

impl Speeds {
    fn new(galaxy: &Galaxy, part: &Part) -> Self {
        let (nearest, furthest) = (1e-4 * part.radius, 1e4 * part.radius);
        // How many bodies there are for each energy, on a grid of distances where that energy
        // is just enough to be at rest. Closer to the middle there are always more.
        let step = libm::log(furthest / nearest) / ENERGIES as f64;
        let first = libm::log(nearest);
        let depths: Vec<f64> = (0..=ENERGIES)
            .map(|i| galaxy.depth(libm::exp(first + step * i as f64)))
            .collect();
        let bend: Vec<f64> = (0..=ENERGIES)
            .map(|i| bend(galaxy, part, libm::exp(first + step * i as f64)))
            .collect();
        // Eddington: the integral of `bend / √(energy - depth)` over the depth, from here on out.
        // Over one step the bend is taken as even, and the rest is solved exactly.
        let number: Vec<f64> = (0..=ENERGIES)
            .map(|i| {
                (i..ENERGIES)
                    .map(|j| {
                        let root = |k: usize| (depths[i] - depths[k]).max(0.0).sqrt();
                        (bend[j] + bend[j + 1]) * (root(j + 1) - root(j))
                    })
                    .sum::<f64>()
                    .max(0.0)
            })
            .collect();
        // Depths fall with the distance.
        let number_at = |energy: f64| {
            let i = depths.partition_point(|&depth| depth > energy);
            if i == 0 {
                return number[0];
            }
            if i > ENERGIES {
                return 0.0;
            }
            let part = (depths[i - 1] - energy) / (depths[i - 1] - depths[i]);
            number[i - 1] + (number[i] - number[i - 1]) * part
        };

        const STEPS: usize = 512;
        let step = libm::log(furthest / nearest) / DISTANCES as f64;
        let parts = (0..=DISTANCES)
            .map(|i| {
                let depth = galaxy.depth(libm::exp(first + step * i as f64));
                let mut sums = [0.0; STEPS + 1];
                for j in 0..STEPS {
                    let q = (j as f64 + 0.5) / STEPS as f64;
                    sums[j + 1] = sums[j] + q * q * number_at(depth * (1.0 - q * q));
                }
                let mut j = 0;
                std::array::from_fn(|part| {
                    let faster = 1.0 - part as f64 / PARTS as f64;
                    let sum = sums[STEPS] * (1.0 - faster * faster);
                    while j + 1 < STEPS && sums[j + 1] < sum {
                        j += 1;
                    }
                    let inside = (sum - sums[j]) / (sums[j + 1] - sums[j]).max(f64::MIN_POSITIVE);
                    (j as f64 + inside.clamp(0.0, 1.0)) / STEPS as f64
                })
            })
            .collect();
        Self { first, step, parts }
    }

    /// The speed that a `part` of the bodies at distance `r` stay below.
    fn pick(&self, r: f64, part: f64) -> f64 {
        let at = ((libm::log(r.max(1e-300)) - self.first) / self.step)
            .clamp(0.0, DISTANCES as f64 - 1e-9);
        let steps = (1.0 - (1.0 - part).sqrt()) * PARTS as f64;
        let (i, j) = (at as usize, (steps as usize).min(PARTS - 1));
        let (x, y) = (at - i as f64, steps - j as f64);
        let row = |i: usize| self.parts[i][j] + (self.parts[i][j + 1] - self.parts[i][j]) * y;
        row(i) + (row(i + 1) - row(i)) * x
    }
}

/// The density of a ball, derived twice by the depth of the potential. Without factors that are
/// the same everywhere.
fn bend(galaxy: &Galaxy, part: &Part, r: f64) -> f64 {
    let a = part.radius;
    // 1 / (r (r + a)³) and its derivatives by the distance.
    let density = 1.0 / (r * (r + a) * (r + a) * (r + a));
    let (x, y) = (1.0 / r, 1.0 / (r + a));
    let slope = -density * (x + 3.0 * y);
    let curve = density * ((x + 3.0 * y) * (x + 3.0 * y) + x * x + 3.0 * y * y);
    // And those of the depth.
    let depth_slope = -galaxy.gravity * galaxy.inside(r) / (r * r);
    let depth_curve = -2.0 * depth_slope / r - galaxy.gravity * galaxy.density(r);
    (curve - slope * depth_curve / depth_slope) / (depth_slope * depth_slope)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GALAXY: Galaxy = Galaxy {
        halo: Part {
            mass: 100.0,
            radius: 30.0,
            count: 40_000,
        },
        bulge: Part {
            mass: 1.0,
            radius: 0.5,
            count: 40_000,
        },
        disc: Part {
            mass: 5.0,
            radius: 3.0,
            count: 40_000,
        },
        height: 0.3,
        toomre: 1.3,
        gravity: 44_983.0,
    };

    #[test]
    fn bessel_functions_match_tables() {
        // From Abramowitz and Stegun, tables 9.8 and 9.11.
        for (y, right) in [
            (0.1, 1.002_502 * 2.427_069 - 0.050_063 * 9.853_845),
            (1.0, 1.266_066 * 0.421_024 - 0.565_159 * 0.601_907),
            (5.0, 27.239_872 * 0.003_691_1 - 24.335_642 * 0.004_044_6),
        ] {
            assert!((bessel(y) - right).abs() < 2e-5, "{y}: {}", bessel(y));
        }
    }

    /// In a ball that stays as it is, the kinetic energy is half of what gravity pulls.
    #[test]
    fn balls_are_in_balance() {
        let alone = Galaxy {
            bulge: Part {
                count: 0,
                ..GALAXY.bulge
            },
            disc: Part {
                count: 0,
                ..GALAXY.disc
            },
            ..GALAXY
        };
        for (name, galaxy, bulge) in [
            ("halo alone", alone, false),
            ("halo", GALAXY, false),
            ("bulge", GALAXY, true),
        ] {
            let bodies = galaxy.bodies(&mut Rng::new(3, 0));
            let bodies = if bulge { bodies.bulge } else { bodies.halo };
            // Those far out are so few that they would add noise.
            let radius = if bulge { 0.5 } else { 30.0 };
            for (from, to) in [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0)] {
                // From the equation of Jeans: the density times the square of the speed along
                // one axis is the weight of all that is further out.
                let density = |r: f64| 1.0 / (r * libm::pow(r + radius, 3.0));
                let middle = 0.5 * (from + to) * radius;
                let weight: f64 = (0..4000)
                    .map(|i| {
                        let step = libm::log(1e4) / 4000.0;
                        let r = middle * libm::exp((f64::from(i) + 0.5) * step);
                        density(r) * galaxy.gravity * galaxy.inside(r) / r * step
                    })
                    .sum();
                let right = weight / density(middle);
                let near: Vec<_> = bodies
                    .iter()
                    .filter(|b| (b.place.length() / middle - 1.0).abs() < 0.1)
                    .map(|b| b.velocity.length_squared() / 3.0)
                    .collect();
                let got = near.iter().sum::<f64>() / near.len() as f64;
                println!("{name} at {middle}: {} of {}", got / right, near.len());
                assert!((got / right - 1.0).abs() < 0.07, "{name} at {middle}");
            }
        }
    }

    #[test]
    fn a_disc_goes_round() {
        let bodies = GALAXY.bodies(&mut Rng::new(4, 0)).disc;
        let inside = bodies
            .iter()
            .filter(|b| b.place.truncate().length() < 3.0)
            .count();
        // 1 - 2 / e
        assert!((inside as f64 / 40_000.0 - 0.264).abs() < 0.01);
        // Those about 8 out are nearly as fast as a circle, and seen from above they turn
        // counter-clockwise.
        let speeds: Vec<f64> = bodies
            .iter()
            .filter(|b| (b.place.truncate().length() - 8.0).abs() < 0.3)
            .map(|b| b.place.cross(b.velocity).z / b.place.truncate().length())
            .collect();
        let mean = speeds.iter().sum::<f64>() / speeds.len() as f64;
        let circle = GALAXY.circular_squared(8.0).sqrt();
        assert!(mean > 0.94 * circle && mean < circle, "{mean} of {circle}");
        // 220 km/s is about 225 kpc in a billion years.
        assert!((200.0..260.0).contains(&circle), "{circle}");
    }
}
