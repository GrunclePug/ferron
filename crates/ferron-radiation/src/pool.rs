//! The blue glow around the fuel of a reactor in a pool of water.
//!
//! Gamma rays from the fuel hit electrons in the water, and those are faster than light is there. First
//! [`Glow`] follows many gamma rays and collects where the light starts. Then `PoolRenderer` follows
//! light from a camera back to those places, through the water and off everything that it meets.

use std::f64::consts::{PI, TAU};

use crate::charged::Motion;
use crate::dice::{Dice, Vec3};
use crate::sparks::Shine;
use crate::{
    Body, Cuts, Kind, Ledger, Matter, Particle, RadiationError, Space, Step, Watcher, histories,
};

/// Wavelengths that eyes see \[nm\].
pub(crate) const BAND: [f64; 2] = [380.0, 730.0];

/// Cells of the grid between the rods: across, and along z. It is as wide as [`FINE`] says.
pub(crate) const FINE_CELLS: [usize; 2] = [96, 160];
/// Half of its size \[m\].
pub(crate) const FINE: [f64; 2] = [0.24, 0.40];
/// Rings and layers further away, where the light is the same all around.
pub(crate) const COARSE_CELLS: [usize; 2] = [44, 160];
pub(crate) const COARSE: f64 = 0.0225;

/// Half as high as the space in which gamma rays are followed \[m\]. Beyond that no light starts.
pub(crate) const REACH: f64 = 1.8;

/// A core of round rods in five rings, in a round pool. The middle of the fuel is at 0, and z is up. All
/// sizes are in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pool {
    pub radius: f64,
    /// Where the floor and the surface of the water are.
    pub floor: f64,
    pub surface: f64,
    /// Rods are this thick inside, and with their shell.
    pub rod: [f64; 2],
    /// Half the length of the fuel, of fuel and graphite, and of the whole rod.
    pub half: [f64; 3],
    /// From one ring to the next. Each has six rods more.
    pub ring: f64,
    pub rings: u32,
    /// The plates that hold the rods: their radius, how far they are from the middle, and half of how
    /// thick they are.
    pub plate: [f64; 3],
}

impl Pool {
    /// Rods like in the TRIGA reactor of Pavia (Cammi et al. 2015), in a pool like that of Vienna, 1.98 m
    /// wide and 6.2 m deep. Theirs have a ring of graphite around the core. This one is open, like others
    /// of the kind.
    pub fn triga() -> Self {
        Self {
            radius: 0.99,
            floor: -1.0,
            surface: 5.2,
            rod: [0.0179, 0.0188],
            half: [0.178, 0.278, 0.3603],
            ring: 0.0398,
            rings: 5,
            plate: [0.232, 0.324, 0.008],
        }
    }

    /// Where the rods stand. The first ones are the innermost.
    pub fn rods(&self) -> Vec<[f64; 2]> {
        (1..=self.rings)
            .flat_map(|ring| {
                (0..6 * ring).map(move |i| {
                    let angle = TAU * f64::from(i) / f64::from(6 * ring);
                    let (sin, cos) = libm::sincos(angle);
                    [0, 1].map(|k| f64::from(ring) * self.ring * [cos, sin][k])
                })
            })
            .collect()
    }

    /// Weight of the fuel in the rods \[kg\].
    pub fn fuel(&self) -> f64 {
        let area = PI * self.rod[0] * self.rod[0];
        self.rods().len() as f64 * area * 2.0 * self.half[0] * FUEL_DENSITY * 1e3
    }

    /// The same for particles: water, with rods of fuel, graphite and aluminium in it.
    ///
    /// # Errors
    ///
    /// If a size isn't positive.
    pub fn space(&self) -> Result<Space, RadiationError> {
        let matters = vec![
            Matter::water(),
            Matter::aluminium(),
            Matter::element("graphite", 6, 1.7)?,
            fuel()?,
        ];
        let mut bodies = vec![Body::tube(0, self.radius, REACH)];
        for side in [-1.0, 1.0] {
            let [radius, far, half] = self.plate;
            bodies.push(Body::tube(1, radius, half).at([0.0, 0.0, side * far]));
        }
        let [inside, shell] = self.rod;
        for (matter, radius, half) in [
            (1, shell, self.half[2]),
            (2, inside, self.half[1]),
            (3, inside, self.half[0]),
        ] {
            let rods = self.rods().into_iter();
            bodies.extend(rods.map(|[x, y]| Body::tube(matter, radius, half).at([x, y, 0.0])));
        }
        Space::new(matters, bodies)
    }

    /// A gamma ray of a fission somewhere in the fuel. The middle has more of them than the rim, as a
    /// cosine along the rods and a parabola across.
    fn gamma(&self, dice: &mut Dice) -> Particle {
        let rim = (f64::from(self.rings) + 0.5) * self.ring;
        let rods = self.rods();
        let [x, y] = loop {
            let rod = rods[((dice.roll() * rods.len() as f64) as usize).min(rods.len() - 1)];
            let far = (rod[0] * rod[0] + rod[1] * rod[1]) / (rim * rim);
            if dice.roll() < 1.0 - 0.7 * far {
                break rod;
            }
        };
        let (sin, cos) = libm::sincos(TAU * dice.roll());
        let out = self.rod[0] * dice.roll().sqrt();
        // The fuel ends a little before the cosine does.
        let steep = 0.8 * 0.5 * PI;
        let up = libm::asin((2.0 * dice.roll() - 1.0) * libm::sin(steep)) / steep;
        Particle {
            kind: Kind::Photon,
            at: [x + out * cos, y + out * sin, up * self.half[0]],
            along: dice.direction(false),
            energy: fission_gamma(dice.roll()),
            time: 0.0,
        }
    }
}

const FUEL_DENSITY: f64 = 6.0;

/// Zirconium hydride with 8% of uranium.
fn fuel() -> Result<Matter, RadiationError> {
    let parts = [(92, 0.08), (40, 0.904), (1, 0.016)];
    Matter::new("fuel", FUEL_DENSITY, &parts, 0.0)
}

/// Gamma rays of a fission of uranium: `[a, b, least, most]`, for a·exp(−b·E) of them for each MeV
/// between two energies \[MeV\]. A fit to a table in Lane and Parma (2015), within some 20% up to 6 MeV.
const GAMMAS: [f64; 4] = [9.5, 1.21, 0.1, 8.0];

/// What a fission sets free altogether \[MeV\].
const FISSION: f64 = 200.0;

fn fission_gamma(dice: f64) -> f64 {
    let [_, b, least, most] = GAMMAS;
    let [low, high] = [least, most].map(|e| libm::exp(-b * e));
    -libm::log(low + dice * (high - low)) / b
}

/// Gamma rays each second for a power \[W\], those that a fission sets free at once.
pub fn gammas_a_second(power: f64) -> f64 {
    let [a, b, least, most] = GAMMAS;
    let each = a / b * (libm::exp(-b * least) - libm::exp(-b * most));
    power / (FISSION * 1.602_176_634e-13) * each
}

/// How the power of a reactor goes up and down again by itself after a rod was shot out of it, by the
/// model of Fuchs, Hansen and Nordheim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    /// The highest power \[W\].
    pub most: f64,
    /// How fast it rises at first \[1/s\].
    pub rise: f64,
}

impl Pulse {
    /// `more` is by how much the reactivity is above what the prompt neutrons alone need, in units of the
    /// share of the delayed ones, for a weight of fuel \[kg\].
    pub fn new(more: f64, fuel: f64) -> Self {
        // Share of the delayed neutrons, and time between two generations [s] (Ravnik).
        const DELAYED: f64 = 0.007;
        const GENERATION: f64 = 40e-6;
        // What a degree takes away (Cammi et al. 2015), and heat [J/(kg K)] (Barros et al. 2026).
        const COOLER: f64 = 0.010_72 * DELAYED;
        const HEAT: f64 = 341.6;
        let more = more * DELAYED;
        Self {
            most: more * more * HEAT * fuel / (2.0 * COOLER * GENERATION),
            rise: more / GENERATION,
        }
    }

    /// The power \[W\] at a time after the highest one \[s\].
    pub fn at(&self, time: f64) -> f64 {
        let cosh = libm::cosh(0.5 * self.rise * time);
        self.most / (cosh * cosh)
    }

    /// How long it has more than half of the highest power \[s\].
    pub fn width(&self) -> f64 {
        4.0 * libm::acosh(std::f64::consts::SQRT_2) / self.rise
    }

    /// All of it \[J\].
    pub fn energy(&self) -> f64 {
        4.0 * self.most / self.rise
    }
}

/// Where the light starts, from many gamma rays.
#[derive(Clone, Debug)]
pub struct Glow {
    pool: Pool,
    /// Photons in each cell, x fastest.
    fine: Vec<f64>,
    /// By ring and layer, rings fastest.
    coarse: Vec<f64>,
    /// Photons of all gamma rays together, and how many those are.
    pub photons: f64,
    pub gammas: u64,
}

impl Glow {
    pub fn new(pool: Pool) -> Self {
        Self {
            pool,
            fine: vec![0.0; FINE_CELLS[0] * FINE_CELLS[0] * FINE_CELLS[1]],
            coarse: vec![0.0; COARSE_CELLS[0] * COARSE_CELLS[1]],
            photons: 0.0,
            gammas: 0,
        }
    }

    /// Follow more gamma rays, on all processors. The same seed and `gammas` give the same.
    ///
    /// # Errors
    ///
    /// Never for a space of [`Pool::space`].
    pub fn follow(
        &mut self,
        space: &Space,
        count: u64,
        seed: u64,
    ) -> Result<Ledger, RadiationError> {
        let cuts = Cuts {
            // Slower electrons don't shine, and weaker photons don't make one that does.
            charged: 0.25,
            photon: 0.41,
            hit: 0.3,
            light: 0.41,
            ..Cuts::default()
        };
        let (pool, before) = (self.pool, self.gammas);
        let shine = Shine::new(&space.matters[0], BAND);
        let parts = histories(
            space,
            cuts,
            |_, dice| vec![pool.gamma(dice)],
            |first| Sparks {
                shine: &shine,
                dice: Dice::new(seed, 0x910c ^ (before + first)),
                seen: vec![],
                photons: 0.0,
            },
            count,
            count.div_ceil(64).max(1),
            seed.wrapping_add(before.wrapping_mul(0x9e37_79b9)),
        )?;
        let mut ledger = Ledger::default();
        for (sparks, own) in parts {
            ledger.add(&own);
            self.photons += sparks.photons;
            for (at, photons) in sparks.seen {
                self.collect(at.map(f64::from), f64::from(photons));
            }
        }
        self.gammas += count;
        Ok(ledger)
    }

    /// The core looks the same after a sixth of a turn, in a mirror, and upside down. So each place
    /// stands for 24.
    fn collect(&mut self, [x, y, z]: Vec3, photons: f64) {
        let ring = ((x * x + y * y).sqrt() / COARSE) as usize;
        for z in [z, -z] {
            let layer = (z + REACH) / (2.0 * REACH) * COARSE_CELLS[1] as f64;
            if ring < COARSE_CELLS[0] && layer >= 0.0 && layer < COARSE_CELLS[1] as f64 {
                self.coarse[ring + COARSE_CELLS[0] * layer as usize] += photons / 2.0;
            }
        }
        let [wide, high] = FINE;
        if x * x + y * y > 2.0 * wide * wide || z.abs() >= high {
            return;
        }
        let half = 0.75_f64.sqrt();
        for (cos, sin) in [
            (1.0, 0.0),
            (0.5, half),
            (-0.5, half),
            (-1.0, 0.0),
            (-0.5, -half),
            (0.5, -half),
        ] {
            let (a, b) = (cos * x - sin * y, sin * x + cos * y);
            for (b, z) in [(b, z), (-b, z), (b, -z), (-b, -z)] {
                let cell = [(a, wide, 0), (b, wide, 0), (z, high, 1)]
                    .map(|(v, half, i)| (v + half) / (2.0 * half) * FINE_CELLS[i] as f64);
                let inside = |v: f64| v >= 0.0 && v < FINE_CELLS[0] as f64;
                if inside(cell[0]) && inside(cell[1]) {
                    let [x, y, z] = cell.map(|v| v as usize);
                    self.fine[x + FINE_CELLS[0] * (y + FINE_CELLS[0] * z)] += photons / 24.0;
                }
            }
        }
    }

    /// Photons from each cubic metre of water for each gamma ray: first the cells between the rods, and
    /// then rings and layers.
    pub fn density(&self) -> Vec<f32> {
        let each = 1.0 / self.gammas.max(1) as f64;
        let width = 2.0 * FINE[0] / FINE_CELLS[0] as f64;
        let height = 2.0 * FINE[1] / FINE_CELLS[1] as f64;
        // How much of a cell is water, from a few places in it.
        let rods = self.pool.rods();
        const PLACES: usize = 5;
        let share = |x: usize, y: usize| {
            let place = |i: usize, k: usize| {
                (i as f64 + (k as f64 + 0.5) / PLACES as f64) * width - FINE[0]
            };
            let free = (0..PLACES * PLACES)
                .filter(|k| {
                    let (a, b) = (place(x, k % PLACES), place(y, k / PLACES));
                    rods.iter().all(|[c, d]| {
                        let (a, b) = (a - c, b - d);
                        a * a + b * b > self.pool.rod[1] * self.pool.rod[1]
                    })
                })
                .count();
            free as f64 / (PLACES * PLACES) as f64
        };
        let shares: Vec<f64> = (0..FINE_CELLS[0] * FINE_CELLS[0])
            .map(|i| share(i % FINE_CELLS[0], i / FINE_CELLS[0]))
            .collect();
        let fine = self.fine.iter().enumerate().map(|(i, photons)| {
            let z = (i / shares.len()) as f64 + 0.5;
            let beside = (z * height - FINE[1]).abs() < self.pool.half[2];
            let share = if beside {
                shares[i % shares.len()]
            } else {
                1.0
            };
            // Hardly any water means hardly any light, but a wild guess of how much.
            photons * each / (width * width * height * share.max(0.1))
        });
        let layer = 2.0 * REACH / COARSE_CELLS[1] as f64;
        let coarse = self.coarse.iter().enumerate().map(|(i, photons)| {
            let ring = (i % COARSE_CELLS[0]) as f64;
            let area = PI * COARSE * COARSE * (2.0 * ring + 1.0);
            photons * each / (area * layer)
        });
        fine.chain(coarse).map(|v| v as f32).collect()
    }
}

/// Light that starts in the water, for one group of gamma rays.
struct Sparks<'a> {
    shine: &'a Shine,
    dice: Dice,
    seen: Vec<([f32; 3], f32)>,
    photons: f64,
}

impl Watcher for Sparks<'_> {
    fn step(&mut self, step: &Step) {
        // The first body is the water.
        if step.kind == Kind::Photon || step.body != 0 {
            return;
        }
        let far = (0..3)
            .map(|i| (step.to[i] - step.from[i]) * (step.to[i] - step.from[i]))
            .sum::<f64>()
            .sqrt();
        let energy = 0.5 * (step.energy[0] + step.energy[1]);
        let motion = Motion::new(step.kind, energy);
        let photons = far * self.shine.photons(motion.charge, motion.beta2);
        if photons > 0.0 {
            let share = self.dice.roll();
            let at = std::array::from_fn(|i| {
                (step.from[i] + share * (step.to[i] - step.from[i])) as f32
            });
            self.photons += photons;
            self.seen.push((at, photons as f32));
        }
    }
}
