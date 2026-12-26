//! What the tests share.

use ferron_gpu::GpuContext;
use ferron_photons::volume::optics::{FilmMap, Filter, FilterKind, Opening, Optic, StressMap};
use ferron_photons::volume::presets::facing;
use ferron_photons::volume::scene::{Colours, Eye, Lamp, Matter, Scene, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::tracer::{Joints, Method, TraceSettings, Tracer};
use ferron_view::spectrum::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, cie_1931_xyz};
use glam::Vec3;

pub fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

pub type Film = Vec<[f32; 3]>;

/// How to look at a scene.
#[derive(Clone, Copy)]
pub struct View {
    pub eye: Eye,
    pub size: [u32; 2],
    pub settings: TraceSettings,
    pub passes: u32,
    pub filter: Option<Filter>,
    pub opening: Option<Opening>,
    pub polarised: bool,
    /// Edge of the square parts in which `compare_ways` looks at the picture.
    pub part: usize,
}

impl View {
    /// A few pixels with rays that are nearly parallel, by the plain way.
    pub fn narrow(eye: Eye) -> Self {
        Self {
            eye: Eye {
                height: 0.004,
                ..eye
            },
            size: [16, 16],
            settings: plain(),
            passes: 32,
            filter: None,
            opening: None,
            polarised: false,
            part: 16,
        }
    }

    /// A picture of a scene, by the plain way.
    pub fn wide(eye: Eye, side: u32, passes: u32) -> Self {
        Self {
            eye,
            size: [side; 2],
            passes,
            ..Self::narrow(eye)
        }
    }

    pub fn through(self, angle: f32) -> Self {
        let filter = Some(Filter {
            angle,
            kind: FilterKind::Line,
        });
        Self { filter, ..self }
    }

    pub fn round(self, kind: FilterKind) -> Self {
        let filter = Some(Filter { angle: 0.0, kind });
        Self { filter, ..self }
    }
}

/// Mean X, Y and Z of each pixel after some passes.
pub fn trace(gpu: &GpuContext, scene: &Scene, view: &View) -> Film {
    trace_films(gpu, scene, view, &[])
}

/// The same with maps of films.
pub fn trace_films(gpu: &GpuContext, scene: &Scene, view: &View, films: &[FilmMap]) -> Film {
    run(gpu, &mut tracer(gpu, scene, view, films), view.passes)
}

fn tracer(gpu: &GpuContext, scene: &Scene, view: &View, films: &[FilmMap]) -> Tracer {
    let [width, height] = view.size;
    let mut tracer = Tracer::new(gpu, width, height, width * height).expect("fits the limits");
    tracer.set_scene(scene).expect("a scene that can be drawn");
    tracer.set_eye(view.eye);
    tracer.set_settings(view.settings);
    tracer.set_filter(view.filter);
    tracer.set_opening(view.opening);
    tracer.set_polarised(view.polarised);
    tracer.set_films(films);
    tracer
}

fn run(gpu: &GpuContext, tracer: &mut Tracer, passes: u32) -> Film {
    for _ in 0..passes {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
    }
    tracer.read(gpu).expect("reads the film")
}

/// Mean brightness of a film.
pub fn mean(film: &[[f32; 3]]) -> f64 {
    film.iter().map(|xyz| f64::from(xyz[1])).sum::<f64>() / film.len() as f64
}

/// Mean brightness of what a view sees.
pub fn seen(gpu: &GpuContext, scene: &Scene, view: &View) -> f64 {
    mean(&trace(gpu, scene, view))
}

pub fn plain() -> TraceSettings {
    TraceSettings {
        method: Method::Plain { aim: true },
        ..Default::default()
    }
}

pub fn joined(aim_eye: bool, connect: bool, merge: bool) -> TraceSettings {
    TraceSettings {
        method: Method::Joined(Joints {
            aim_eye,
            connect,
            merge,
        }),
        ..Default::default()
    }
}

pub fn lamp(colours: Colours, radiance: f32) -> Matter {
    Matter::Lamp(Lamp {
        colours,
        radiance,
        spread: 90.0,
    })
}

/// A sheet that faces somewhere.
pub fn sheet(half: f32, place: Vec3, toward: Vec3, matter: Matter) -> Thing {
    Thing::new(Shape::Sheet([half, half]), matter, place).turned(facing(toward))
}

/// A sheet across `z`, turned around it by an angle from `x` towards `y`.
pub fn turned_sheet(z: f32, angle: f32, optic: Optic) -> Thing {
    Thing::new(Shape::Sheet([1.0, 1.0]), Matter::Optic(optic), Vec3::Z * z)
        .turned(glam::Quat::from_rotation_z(angle))
}

pub fn square(x: f64) -> f64 {
    x * x
}

/// Mean over white light, as bright as the eye sees each wavelength.
pub fn over_white(value: impl Fn(f64) -> f64) -> f64 {
    xyz_of(value)[1]
}

/// X, Y and Z of light that is a part of light with the same strength at all wavelengths and a
/// brightness of one.
pub fn xyz_of(value: impl Fn(f64) -> f64) -> [f64; 3] {
    xyz_of_steps(4000, value)
}

/// The same in so many steps, for values that take long.
pub fn xyz_of_steps(steps: u32, mut value: impl FnMut(f64) -> f64) -> [f64; 3] {
    let (mut sum, mut all) = ([0.0; 3], 0.0);
    for step in 0..steps {
        let part = (f64::from(step) + 0.5) / f64::from(steps);
        let length = LAMBDA_MIN_NM + (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * part;
        let bright = cie_1931_xyz(length);
        let value = value(length);
        for i in 0..3 {
            sum[i] += bright[i] * value;
        }
        all += bright[1];
    }
    sum.map(|part| part / all)
}

/// Mean brightness of square parts of a film.
pub fn parts(film: &Film, width: usize, side: usize) -> Vec<f64> {
    let across = width / side;
    let mut sums = vec![0.0; across * (film.len() / width / side)];
    for (index, xyz) in film.iter().enumerate() {
        let (x, y) = (index % width, index / width);
        sums[y / side * across + x / side] += f64::from(xyz[1]) / (side * side) as f64;
    }
    sums
}

/// Check that all ways to join paths give the light that the plain way gives, in each part of the
/// picture. A few runs with other random numbers tell how far chance can move each.
pub fn compare_ways(gpu: &GpuContext, scene: &Scene, view: &View) {
    compare_ways_with(gpu, scene, view, &[]);
}

/// The same with maps of stress.
pub fn compare_ways_with(gpu: &GpuContext, scene: &Scene, view: &View, stresses: &[StressMap]) {
    const RUNS: usize = 5;
    // One tracer for all runs, because a new one has to build its shaders.
    let mut tracer = tracer(gpu, scene, view, &[]);
    tracer.set_stresses(stresses);
    let mut runs = |settings: TraceSettings| -> (Vec<f64>, Vec<f64>) {
        let films: Vec<Vec<f64>> = (0..RUNS as u32)
            .map(|seed| {
                let settings = TraceSettings {
                    seed,
                    bounces: view.settings.bounces,
                    radius: view.settings.radius,
                    ..settings
                };
                tracer.set_settings(settings);
                let film = run(gpu, &mut tracer, view.passes);
                parts(&film, view.size[0] as usize, view.part)
            })
            .collect();
        (0..films[0].len())
            .map(|part| {
                let mean = films.iter().map(|film| film[part]).sum::<f64>() / RUNS as f64;
                let squares: f64 = films.iter().map(|film| square(film[part] - mean)).sum();
                (mean, squares / ((RUNS - 1) * RUNS) as f64)
            })
            .unzip()
    };
    let (right, right_spread) = runs(plain());
    let whole: f64 = right.iter().sum();
    for (name, settings) in [
        ("aiming at the eye", joined(true, false, false)),
        ("and lines", joined(true, true, false)),
        ("meeting", joined(false, false, true)),
        ("all", joined(true, true, true)),
    ] {
        let (light, spread) = runs(settings);
        let off = light.iter().sum::<f64>() / whole - 1.0;
        let squares: f64 = (0..light.len())
            .map(|i| square(light[i] - right[i]) / (spread[i] + right_spread[i] + 1e-14))
            .sum();
        let spreads = libm::sqrt(squares / light.len() as f64);
        let chance = libm::sqrt(spread.iter().chain(&right_spread).sum::<f64>()) / whole;
        println!(
            "{name}: {:+.2}% light (chance explains {:.2}%), parts are off by {spreads:.2} times \
             their spread",
            100.0 * off,
            100.0 * chance,
        );
        assert!(off.abs() < 0.01, "{name}: {off}");
        assert!(spreads < 2.0, "{name}: {spreads}");
    }
}
