//! The blue glow around the fuel of a reactor in a pool of water.
//!
//! Gamma rays from the fuel hit electrons in the water, and those are faster than light is there. First
//! [`Glow`] follows many gamma rays and collects where the light starts. Then [`PoolRenderer`] follows
//! light from a camera back to those places, through the water and off everything that it meets.

use std::f64::consts::{PI, TAU};

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, RANDOM, wgpu};

use crate::charged::Motion;
use crate::dice::{Dice, Vec3};
use crate::{
    Body, Cuts, HC, Kind, Ledger, Matter, Particle, RadiationError, Space, Step, Watcher,
    cherenkov, histories,
};

/// Wavelengths that eyes see \[nm\].
const BAND: [f64; 2] = [380.0, 730.0];

/// Cells of the grid between the rods: across, and along z. It is as wide as [`FINE`] says.
const FINE_CELLS: [usize; 2] = [96, 160];
/// Half of its size \[m\].
const FINE: [f64; 2] = [0.24, 0.40];
/// Rings and layers further away, where the light is the same all around.
const COARSE_CELLS: [usize; 2] = [44, 160];
const COARSE: f64 = 0.0225;

/// Half as high as the space in which gamma rays are followed \[m\]. Beyond that no light starts.
const REACH: f64 = 1.8;

/// Colours of the light by how far it went through water.
const COLOURS: usize = 256;
const COLOUR_STEP: f64 = 0.1;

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
        let parts = histories(
            space,
            cuts,
            |_, dice| vec![pool.gamma(dice)],
            |first| Sparks {
                water: &space.matters[0],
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
    water: &'a Matter,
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
        let photons = far * cherenkov(self.water, motion.charge, motion.beta2.sqrt(), BAND);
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

/// The colour of Cherenkov light after ways through water that are longer and longer, with a brightness
/// of 1 at first, and how many lumens that is for a photon. `eye` turns a wavelength \[nm\] into a colour
/// whose middle part is its brightness, 1 for green, and `screen` what is left of the sum of all into
/// what a screen shows.
fn colours(
    eye: impl Fn(f64) -> [f64; 3],
    screen: impl Fn([f64; 3]) -> [f64; 3],
) -> Result<(Vec<[f32; 4]>, f64), RadiationError> {
    let water = Matter::water();
    let optics = water
        .optics
        .as_ref()
        .ok_or(RadiationError::Settings("water is clear"))?;
    let waves: Vec<(f64, f64, [f64; 3])> = (0..70)
        .map(|i| {
            let nm = BAND[0] + (f64::from(i) + 0.5) * (BAND[1] - BAND[0]) / 70.0;
            let row = optics.at(nm);
            // The electrons are about as fast as light in empty space.
            let photons = (1.0 - 1.0 / (row.index * row.index)) / (nm * nm);
            (row.absorb, photons, eye(nm).map(|v| 683.0 * v * joule(nm)))
        })
        .collect();
    let all: f64 = waves.iter().map(|(_, photons, _)| photons).sum();
    let rows: Vec<[f64; 3]> = (0..COLOURS)
        .map(|i| {
            let far = i as f64 * COLOUR_STEP;
            let mut sum = [0.0; 3];
            for (absorb, photons, colour) in &waves {
                let left = photons / all * libm::exp(-absorb * far);
                for (sum, colour) in sum.iter_mut().zip(colour) {
                    *sum += left * colour;
                }
            }
            sum
        })
        .collect();
    let lumens = rows[0][1];
    let rows = rows.iter().map(|row| {
        let [r, g, b] = screen(row.map(|v| v / lumens)).map(|v| v as f32);
        [r, g, b, 0.0]
    });
    Ok((rows.collect(), lumens))
}

/// The energy of a photon \[J\].
fn joule(nm: f64) -> f64 {
    HC / (nm * 1e-7) * 1.602_176_634e-13
}

/// `Camera` in `pool.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuSettings {
    /// From places on the picture, −1 to 1 with y up, to directions.
    right: [f32; 3],
    seed: u32,
    up: [f32; 3],
    first: u32,
    ahead: [f32; 3],
    rays: u32,
    eye: [f32; 3],
    bounces: u32,
    size: [u32; 2],
    colour_step: f32,
    rods: u32,
    pool: [f32; 4],
    rod: [f32; 4],
    plate: [f32; 4],
    fine: [f32; 2],
    fine_cells: [u32; 2],
    coarse: [f32; 2],
    coarse_cells: [u32; 2],
    albedo: [f32; 4],
}

const _: () = assert!(size_of::<GpuSettings>() == 176);

/// Where a picture is taken from. Directions are those of [`Pool`], with z up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub at: [f32; 3],
    pub ahead: [f32; 3],
    /// To the right edge and the upper edge, for an `ahead` with a length of 1.
    pub right: [f32; 3],
    pub up: [f32; 3],
}

/// Pictures of the glow. Light starts in the water, is swallowed by it on its way, and is thrown back by
/// rods, plates and walls. It isn't scattered by the water, which would turn 1 to 3% of it on a metre.
pub struct PoolRenderer {
    pool: Pool,
    pipeline: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    rods: wgpu::Buffer,
    colours: wgpu::Buffer,
    glow: wgpu::Buffer,
    /// Lumens of the light for each photon where it starts.
    lumens: f64,
    /// The share of light that rods, plates, walls and the floor throw back.
    pub albedo: [f32; 4],
    /// How often light may meet something.
    pub bounces: u32,
    pub seed: u32,
    /// The sum of all rays for each pixel, and the picture.
    picture: Option<(wgpu::Buffer, wgpu::Texture, Eye)>,
    rays: u32,
}

impl PoolRenderer {
    /// `eye` turns a wavelength \[nm\] into a colour whose middle part is its brightness, 1 for green (CIE
    /// XYZ), and `screen` turns sums of those into linear colours of a screen.
    ///
    /// # Errors
    ///
    /// Never for water as it is here.
    pub fn new(
        gpu: &GpuContext,
        pool: Pool,
        eye: impl Fn(f64) -> [f64; 3],
        screen: impl Fn([f64; 3]) -> [f64; 3],
    ) -> Result<Self, RadiationError> {
        let (colours, lumens) = colours(eye, screen)?;
        let rods: Vec<[f32; 4]> = pool
            .rods()
            .iter()
            .map(|[x, y]| [*x as f32, *y as f32, 0.0, 0.0])
            .collect();
        let uniform = |label, size: usize| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let source = format!("{}{RANDOM}", include_str!("shaders/pool.wgsl"));
        let this = Self {
            pool,
            pipeline: gpu.compute_pipeline(&source, "look"),
            settings: uniform("camera", size_of::<GpuSettings>()),
            rods: uniform("rods", 128 * 16),
            colours: uniform("colours", COLOURS * 16),
            glow: gpu.storage_buffer("glow", glow_cells() as u32),
            lumens,
            albedo: [0.55, 0.6, 0.5, 0.35],
            bounces: 5,
            seed: 1,
            picture: None,
            rays: 0,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &this.rods, &rods);
        gpu.record_write(&mut encoder, &this.colours, &colours);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(this)
    }

    /// Lumens of a number of photons in a second.
    pub fn lumens(&self, photons: f64) -> f64 {
        self.lumens * photons
    }

    /// Show the light of [`Glow::density`]. The picture begins again.
    pub fn light(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, density: &[f32]) {
        gpu.record_write(encoder, &self.glow, &density[..glow_cells()]);
        self.rays = 0;
    }

    /// Rays through each pixel so far.
    pub fn rays(&self) -> u32 {
        self.rays
    }

    /// Follow more rays through each pixel. Pictures of up to 3840 by 2160 pixels work on every device.
    /// Multiply the colours with [`Self::lumens`] of the number of
    /// gamma rays in a second to have candela for each square metre.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        eye: Eye,
        size: [u32; 2],
        rays: u32,
    ) -> &wgpu::Texture {
        self.picture.take_if(|(_, picture, before)| {
            [picture.width(), picture.height()] != size || *before != eye
        });
        if self.picture.is_none() {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pool"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let sums = gpu.storage_buffer("sums of rays", 4 * size[0] * size[1]);
            self.picture = Some((sums, texture, eye));
            self.rays = 0;
        }
        let pool = &self.pool;
        let settings = GpuSettings {
            right: eye.right,
            seed: self.seed,
            up: eye.up,
            first: self.rays,
            ahead: eye.ahead,
            rays,
            eye: eye.at,
            bounces: self.bounces,
            size,
            colour_step: COLOUR_STEP as f32,
            rods: pool.rods().len() as u32,
            pool: [pool.radius, pool.floor, pool.surface, 1.335].map(|v| v as f32),
            rod: [pool.rod[1], pool.half[2], 0.0, 0.0].map(|v| v as f32),
            plate: [pool.plate[0], pool.plate[1], pool.plate[2], 0.0].map(|v| v as f32),
            fine: FINE.map(|v| v as f32),
            fine_cells: FINE_CELLS.map(|v| v as u32),
            coarse: [COARSE, REACH].map(|v| v as f32),
            coarse_cells: COARSE_CELLS.map(|v| v as u32),
            albedo: self.albedo,
        };
        gpu.record_write(encoder, &self.settings, &[settings]);
        let (sums, texture, _) = self.picture.as_ref().expect("it was just made");
        let view = texture.create_view(&Default::default());
        let buffers = [&self.settings, &self.rods, &self.colours, &self.glow, sums];
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 5,
            resource: wgpu::BindingResource::TextureView(&view),
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pool"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        if rays > 0 {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        self.rays += rays;
        texture
    }
}

fn glow_cells() -> usize {
    FINE_CELLS[0] * FINE_CELLS[0] * FINE_CELLS[1] + COARSE_CELLS[0] * COARSE_CELLS[1]
}
