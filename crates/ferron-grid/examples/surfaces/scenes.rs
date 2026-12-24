//! Liquids whose surface is known, with particles where the simulations leave them.

use ferron_core::glam::Vec3;
use ferron_core::{D3, Rng};
use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, Solid, Substance};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_materials::{Contact, Material, Matter, MatterSettings, Piece, Start};

/// Distance between particles at rest, in metres.
pub const SPACING: f32 = 0.02;

/// Between two pictures.
const PICTURE: f32 = 1.0 / 60.0;

/// A place on the known surface, and the direction that is outwards there.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub place: Vec3,
    pub normal: Vec3,
}

/// Particles, and what their surface should be.
pub struct Scene {
    pub name: &'static str,
    /// Where the particles are, in one picture after another.
    pub pictures: Vec<Vec<Vec3>>,
    pub marks: Vec<Mark>,
    /// The corners of the part of space in which the volume is known.
    pub part: [Vec3; 2],
    /// The volume in there, in cubic metres.
    pub volume: f32,
}

struct Tank {
    liquid: Liquid<D3>,
}

impl Tank {
    fn new(gpu: &GpuContext, size: Vec3, wrap: [bool; 3], still: bool, fill: &Fill<D3>) -> Self {
        let water = Substance {
            tension: if still { Substance::WATER.tension } else { 0.0 },
            ..Substance::WATER
        };
        let mut settings = LiquidSettings::<D3>::new(Vec3::ZERO, size, SPACING, vec![water]);
        settings.wrap = wrap;
        if still {
            settings.gravity = Vec3::ZERO;
        }
        let mut tank = Solid::tank(Vec3::ZERO, size, SPACING);
        tank.samples.retain(|sample: &Vec3| {
            (0..3).all(|axis| !wrap[axis] || (sample[axis] > 0.0 && sample[axis] < size[axis]))
        });
        let solids = if tank.samples.is_empty() {
            vec![]
        } else {
            vec![tank]
        };
        let liquid = Liquid::new(gpu, settings, fill, &solids).expect("the device can hold it");
        Self { liquid }
    }

    fn pass(&mut self, gpu: &GpuContext, seconds: f32) {
        let mut left = libm::roundf(seconds / self.liquid.settings().time_step).max(1.0) as u32;
        while left > 0 {
            let steps = left.min(20);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            self.liquid.encode(gpu, &mut encoder, steps);
            gpu.queue.submit(Some(encoder.finish()));
            left -= steps;
        }
    }

    fn look(&self, gpu: &GpuContext) -> Vec<Vec3> {
        read_buffer(gpu, self.liquid.positions(), self.liquid.count() as usize)
            .expect("the positions can be read")
    }

    fn film(&mut self, gpu: &GpuContext, pictures: usize) -> Vec<Vec<Vec3>> {
        let mut film = vec![self.look(gpu)];
        while film.len() < pictures {
            self.pass(gpu, PICTURE);
            film.push(self.look(gpu));
        }
        film
    }
}

fn shaken(fill: &mut Fill<D3>, rng: &mut Rng) {
    for place in &mut fill.positions {
        *place += Vec3::from_array([0; 3].map(|_| rng.next_f32() - 0.5)) * 0.6 * SPACING;
    }
}

fn cube(edge: f32) -> f32 {
    edge * edge * edge
}

/// All of space.
const ALL: [Vec3; 2] = [Vec3::NEG_INFINITY, Vec3::INFINITY];

/// The middle of a square floor, away from the sides where the particles just end.
fn middle(wide: f32) -> [Vec3; 2] {
    let away = Vec3::new(6.0, f32::NEG_INFINITY, 6.0) * SPACING;
    let far = Vec3::new(wide - 6.0, f32::INFINITY, wide - 6.0) * SPACING;
    [away, far]
}

/// Marks on a surface over the middle of a square floor `wide` particles wide.
fn over_floor(wide: f32, height: impl Fn(f32, f32) -> f32) -> Vec<Mark> {
    let from = 6.0 * SPACING;
    let to = (wide - 6.0) * SPACING;
    let steps = 41;
    let place = |i: usize| from + (to - from) * (i as f32 + 0.37) / steps as f32;
    let small = 0.01 * SPACING;
    (0..steps * steps)
        .map(|number| {
            let (x, z) = (place(number % steps), place(number / steps));
            let slope = |a: f32, b: f32| (a - b) / (2.0 * small);
            let normal = Vec3::new(
                -slope(height(x + small, z), height(x - small, z)),
                1.0,
                -slope(height(x, z + small), height(x, z - small)),
            );
            Mark {
                place: Vec3::new(x, height(x, z), z),
                normal: normal.normalize(),
            }
        })
        .collect()
}

/// Water that came to rest in a tank without sides.
fn pool(gpu: &GpuContext, layers: u32, pictures: usize) -> (Vec<Vec<Vec3>>, f32, f32) {
    let wide = 28.0;
    let mut rng = Rng::new(3, u64::from(layers));
    let mut fill = Fill::<D3>::default();
    let size = Vec3::new(wide, layers as f32, wide) * SPACING;
    fill.block(SPACING, Vec3::ZERO, size, 0);
    shaken(&mut fill, &mut rng);
    for (velocity, place) in fill.velocities.iter_mut().zip(&fill.positions) {
        let turn = std::f32::consts::TAU / (wide * SPACING);
        *velocity = Vec3::new(
            libm::sinf(turn * place.z),
            libm::sinf(turn * place.x) * 0.5,
            libm::cosf(turn * place.x),
        ) * 0.4
            * libm::sqrtf(9.81 * size.y);
    }
    let high = Vec3::new(wide, layers as f32 + 12.0, wide) * SPACING;
    let mut tank = Tank::new(gpu, high, [true, false, true], false, &fill);
    tank.pass(gpu, 0.5);
    // Water would go on sloshing for a long time, so it is thick for a while.
    let thin = tank.liquid.settings().clone();
    let mut thick = thin.clone();
    thick.liquids[0].viscosity = 20.0;
    tank.liquid.set_settings(thick).expect("valid settings");
    tank.pass(gpu, 3.0);
    tank.liquid.set_settings(thin).expect("valid settings");
    tank.pass(gpu, 0.5);
    let count = fill.len() as f32;
    let height = count * SPACING / (wide * wide);
    (tank.film(gpu, pictures), wide, height)
}

/// The scenes with a known surface.
pub fn known(gpu: &GpuContext) -> Vec<Scene> {
    let mut scenes = vec![];
    let volume = |wide: f32, high: f32| (wide - 12.0) * (wide - 12.0) * SPACING * SPACING * high;

    let (film, wide, height) = pool(gpu, 12, 9);
    let still = film[0].clone();
    scenes.push(Scene {
        name: "pool",
        part: middle(wide),
        volume: volume(wide, height),
        marks: over_floor(wide, |_, _| height),
        pictures: film,
    });

    // Moving columns of water up and down doesn't change its volume.
    for (name, length, high) in [("wave", 16.0, 2.0), ("ripple", 8.0, 0.7)] {
        let turn = std::f32::consts::TAU / (length * SPACING);
        let rise = move |x: f32| high * SPACING * libm::sinf(turn * x);
        let bent = still
            .iter()
            .map(|place| *place + Vec3::Y * rise(place.x))
            .collect();
        scenes.push(Scene {
            name,
            part: middle(wide),
            volume: volume(wide, height),
            marks: over_floor(wide, |x, _| height + rise(x)),
            pictures: vec![bent],
        });
    }

    for (name, layers) in [("sheet 1", 1), ("sheet 2", 2), ("sheet 3", 3)] {
        let (film, wide, height) = pool(gpu, layers, 1);
        let mut marks = over_floor(wide, |_, _| height);
        marks.extend(over_floor(wide, |_, _| 0.0).iter().map(|mark| Mark {
            normal: -mark.normal,
            ..*mark
        }));
        scenes.push(Scene {
            name,
            part: middle(wide),
            volume: volume(wide, height),
            marks,
            pictures: film,
        });
    }

    let middle = Vec3::splat(16.0 * SPACING);
    for (name, radius) in [("ball", 8.0), ("drop 3", 3.0), ("drop 1.5", 1.5)] {
        let mut fill = Fill::<D3>::default();
        fill.ball(SPACING, middle, radius * SPACING, 0);
        shaken(&mut fill, &mut Rng::new(5, radius as u64));
        let mut tank = Tank::new(gpu, middle * 2.0, [false; 3], true, &fill);
        tank.pass(gpu, 0.4);
        let film = tank.film(gpu, 1);
        scenes.push(round(name, film));
    }
    scenes.push(round("drop", vec![vec![middle]]));

    // A jet, for a moment, because it falls apart into drops.
    let mut fill = Fill::<D3>::default();
    let long = 32.0;
    let radius = 1.5 * SPACING;
    fill.shape(SPACING, Vec3::ZERO, middle * 2.0, |place| {
        let away = place - middle;
        (away.y * away.y + away.z * away.z < radius * radius).then_some(0)
    });
    shaken(&mut fill, &mut Rng::new(6, 0));
    let mut tank = Tank::new(gpu, middle * 2.0, [true, false, false], true, &fill);
    tank.pass(gpu, 0.02);
    let film = tank.film(gpu, 1);
    let count = film[0].len() as f32;
    let radius = libm::sqrtf(count * cube(SPACING) / (long * SPACING * std::f32::consts::PI));
    let axis = film[0].iter().sum::<Vec3>() / count;
    let marks = (0..800)
        .map(|i| {
            let along = (6.0 + 20.0 * i as f32 / 800.0) * SPACING;
            let (sin, cos) = libm::sincosf(i as f32 * 2.399_963);
            let normal = Vec3::new(0.0, cos, sin);
            Mark {
                place: Vec3::new(along, axis.y, axis.z) + normal * radius,
                normal,
            }
        })
        .collect();
    scenes.push(Scene {
        name: "jet",
        part: [
            Vec3::new(6.0 * SPACING, f32::NEG_INFINITY, f32::NEG_INFINITY),
            Vec3::new(26.0 * SPACING, f32::INFINITY, f32::INFINITY),
        ],
        volume: count * cube(SPACING) * 20.0 / long,
        marks,
        pictures: film,
    });
    scenes
}

fn round(name: &'static str, pictures: Vec<Vec<Vec3>>) -> Scene {
    let particles = &pictures[0];
    let count = particles.len() as f32;
    let volume = count * cube(SPACING);
    let centre = particles.iter().sum::<Vec3>() / count;
    let radius = libm::cbrtf(volume * 0.75 / std::f32::consts::PI);
    let marks = (0..800)
        .map(|i| {
            let y = 1.0 - (2 * i + 1) as f32 / 800.0;
            let across = libm::sqrtf(1.0 - y * y);
            let (sin, cos) = libm::sincosf(i as f32 * 2.399_963);
            let normal = Vec3::new(cos * across, y, sin * across);
            Mark {
                place: centre + normal * radius,
                normal,
            }
        })
        .collect();
    Scene {
        name,
        pictures,
        marks,
        part: ALL,
        volume,
    }
}

/// A block of water that fell over, in a tank with a side of 1 and a quarter full. Returns the
/// distance between its particles, too.
pub fn splash(gpu: &GpuContext, count: u32, seconds: f32) -> (f32, Vec<Vec3>) {
    let spacing = libm::cbrtf(0.25 / count as f32);
    let water = Substance {
        tension: 0.0,
        ..Substance::WATER
    };
    let mut settings = LiquidSettings::<D3>::new(Vec3::ZERO, Vec3::ONE, spacing, vec![water]);
    settings.time_step *= 1.5;
    let mut fill = Fill::<D3>::default();
    fill.block(spacing, Vec3::ZERO, Vec3::new(0.5, 0.5, 1.0), 0);
    let solid = Solid::tank(Vec3::ZERO, Vec3::ONE, spacing);
    let liquid = Liquid::new(gpu, settings, &fill, &[solid]).expect("the device can hold it");
    let mut tank = Tank { liquid };
    tank.pass(gpu, seconds);
    (spacing, tank.look(gpu))
}

/// Matter at rest in a tank with walls.
pub struct Filled {
    pub name: &'static str,
    pub places: Vec<Vec3>,
    /// The upper corner of the tank. The lower one is the origin.
    pub size: Vec3,
    /// How high the matter is.
    pub height: f32,
    /// The middle and the radius of a ball in it.
    pub ball: Option<(Vec3, f32)>,
}

/// Matter at rest from several simulations.
pub fn filled(gpu: &GpuContext) -> [Filled; 3] {
    [
        water_around_ball(gpu),
        grains(gpu, "sand", Material::SAND),
        grains(gpu, "jelly", Material::JELLY),
    ]
}

/// Water around a ball that is half under water.
fn water_around_ball(gpu: &GpuContext) -> Filled {
    let (wide, deep) = (28.0 * SPACING, 12.0 * SPACING);
    let size = Vec3::new(wide, deep + 10.0 * SPACING, wide);
    let radius = 4.0 * SPACING;
    let middle = Vec3::new(0.5 * wide, deep, 0.5 * wide);
    let mut fill = Fill::<D3>::default();
    fill.shape(SPACING, Vec3::ZERO, Vec3::new(wide, deep, wide), |place| {
        (place.distance(middle) > radius + 0.4 * SPACING).then_some(0)
    });
    shaken(&mut fill, &mut Rng::new(9, 0));
    let thin = Substance {
        tension: 0.0,
        ..Substance::WATER
    };
    let thick = Substance {
        viscosity: 20.0,
        ..thin
    };
    let mut settings = LiquidSettings::<D3>::new(Vec3::ZERO, size, SPACING, vec![thick]);
    let solids = [
        Solid::tank(Vec3::ZERO, size, SPACING),
        Solid::ball(radius, SPACING).at(middle),
    ];
    let liquid =
        Liquid::new(gpu, settings.clone(), &fill, &solids).expect("the device can hold it");
    let mut tank = Tank { liquid };
    tank.pass(gpu, 2.0);
    settings.liquids[0] = thin;
    tank.liquid.set_settings(settings).expect("valid settings");
    tank.pass(gpu, 0.5);

    // The water that the ball pushes away stands higher.
    let volume = fill.len() as f32 * cube(SPACING);
    let mut height = deep;
    for _ in 0..20 {
        let under = (height - middle.y + radius).clamp(0.0, 2.0 * radius);
        let pushed = std::f32::consts::PI * under * under * (radius - under / 3.0);
        height = (volume + pushed) / (wide * wide);
    }
    Filled {
        name: "water around a ball",
        places: tank.look(gpu),
        size,
        height,
        ball: Some((middle, radius)),
    }
}

/// A block of something, 24 grains wide and 12 high, with two between the nodes of its own grid.
fn grains(gpu: &GpuContext, name: &'static str, material: Material) -> Filled {
    let cell = 2.0 * SPACING;
    let materials = vec![material];
    let settings = MatterSettings::<D3> {
        lower: Vec3::ZERO,
        cell,
        cells: [12, 12, 12],
        walls: [Some([Contact::Slide { friction: 0.0 }; 2]); 3],
        gravity: Vec3::new(0.0, -9.81, 0.0),
        time_step: MatterSettings::<D3>::longest_time_step(&materials, cell),
        materials,
    };
    let mut start = Start::default();
    let upper = Vec3::new(12.0, 6.0, 12.0) * cell;
    let piece = Piece {
        material: 0,
        lower: Vec3::ZERO,
        upper,
        spacing: SPACING,
        velocity: Vec3::ZERO,
        jitter: 0.5,
    };
    start.fill(&piece, &mut Rng::new(1, 0), |_| true);
    let mut matter = Matter::new(gpu, &settings, &start).expect("the device can hold it");
    let steps = (0.7 / settings.time_step) as u32;
    for _ in 0..steps.div_ceil(50) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        matter.encode(gpu, &mut encoder, 50);
        gpu.queue.submit(Some(encoder.finish()));
    }
    let places = read_buffer(gpu, matter.positions(), matter.count() as usize);
    Filled {
        name,
        places: places.expect("the positions can be read"),
        size: Vec3::splat(12.0 * cell),
        height: upper.y,
        ball: None,
    }
}
