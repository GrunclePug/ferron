//! Light through smoke and from hot gas on a grid, against known answers.

use ferron_gpu::GpuContext;
use ferron_photons::volume::Tracer;
use ferron_photons::volume::presets::{facing, matte};
use ferron_photons::volume::scene::{
    Colours, Eye, Gas, Haze, Lamp, Matter, Scene, Sky, Thing, Toward,
};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::tracer::{Joints, Method, TraceSettings};
use ferron_view::spectrum::integrate_blackbody_xyz;
use glam::Vec3;
use wgpu::util::DeviceExt;

const AIR: f64 = 293.0;

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

const PLAIN: Method = Method::Plain { aim: true };
const ALL: Method = Method::Joined(Joints {
    aim_eye: true,
    connect: true,
    merge: true,
});

/// Smoke and heat of each cell, from the middle of the cell between -1 and 1.
fn cells(gpu: &GpuContext, count: [u32; 3], fill: impl Fn(Vec3) -> [f32; 2]) -> wgpu::Buffer {
    let mut all = Vec::new();
    for z in 0..count[2] {
        for y in 0..count[1] {
            for x in 0..count[0] {
                let at = |i: u32, n: u32| (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let [smoke, heat] =
                    fill(Vec3::new(at(x, count[0]), at(y, count[1]), at(z, count[2])));
                // The last two are for others to use.
                all.push([smoke, heat, 7.0, -3.0]);
            }
        }
    }
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gas"),
            contents: bytemuck::cast_slice(&all),
            usage: wgpu::BufferUsages::STORAGE,
        })
}

fn film(
    gpu: &GpuContext,
    scene: &Scene,
    eye: Eye,
    gas: Option<&wgpu::Buffer>,
    [size, passes, seed]: [u32; 3],
    method: Method,
) -> Vec<[f32; 3]> {
    let mut tracer = Tracer::new(gpu, size, size, size * size).expect("fits the limits");
    tracer.set_scene(scene).expect("a scene that can be drawn");
    tracer.set_eye(eye);
    tracer.set_settings(TraceSettings {
        method,
        seed,
        ..Default::default()
    });
    if let Some(gas) = gas {
        tracer.set_gas(gpu, gas);
    }
    for _ in 0..passes {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
    }
    tracer.read(gpu).expect("reads the film")
}

fn mean(film: &[[f32; 3]]) -> [f64; 3] {
    [0, 1, 2].map(|i| film.iter().map(|xyz| f64::from(xyz[i])).sum::<f64>() / film.len() as f64)
}

/// A block of gas, one metre long and turned about, so that rays cross the cells at a slant.
fn block(gas: Gas) -> Thing {
    Thing::new(
        Shape::block(Vec3::new(0.4, 0.3, 0.5)),
        Matter::Gas(gas),
        Vec3::ZERO,
    )
}

/// Looks along the longest side of the block, almost without perspective.
fn along() -> Eye {
    Eye::looking(Vec3::new(0.0, 0.0, 40.0), Vec3::ZERO, 0.004)
}

/// Even smoke lets `exp(-t)` through (Beer and Lambert), and sends `B (1 - exp(-t))` when it is
/// hot, for its thickness `t` and a black body `B` of its temperature.
#[test]
fn even_gas_dims_and_glows_by_its_thickness() {
    let gpu = gpu();
    let count = [9, 7, 21];
    let sky = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let bare = mean(&film(&gpu, &sky, along(), None, [8, 4, 0], PLAIN));
    for smoke in [0.2_f32, 1.0, 3.0] {
        let gas = Gas {
            cells: count,
            thickness: 0.7,
            white: 0.0,
            brightness: 2.0,
            by_mass: false,
        };
        let depth = f64::from(smoke * gas.thickness);
        let cold = cells(&gpu, count, |_| [smoke, 0.0]);
        let scene = Scene {
            things: vec![block(gas)],
            ..sky.clone()
        };
        let through =
            mean(&film(&gpu, &scene, along(), Some(&cold), [8, 4, 0], PLAIN))[1] / bare[1];
        let kelvin = 2100.0;
        let hot = cells(&gpu, count, |_| [smoke, (kelvin / AIR - 1.0) as f32]);
        let dark = Scene {
            sky: Sky::Even(0.0),
            ..scene
        };
        let sent = mean(&film(&gpu, &dark, along(), Some(&hot), [8, 4, 0], PLAIN));
        // A lamp with the spectrum of a black body, at the same wavelengths.
        let black = integrate_blackbody_xyz(kelvin)[1] / integrate_blackbody_xyz(1800.0)[1];
        let lamp = Scene {
            things: vec![
                Thing::new(
                    Shape::Sheet([5.0, 5.0]),
                    Matter::Lamp(Lamp {
                        colours: Colours::Glow(kelvin as f32),
                        radiance: gas.brightness * black as f32,
                        spread: 90.0,
                    }),
                    Vec3::ZERO,
                )
                .turned(facing(Vec3::Z)),
            ],
            sky: Sky::Even(0.0),
            ..Default::default()
        };
        let body = mean(&film(&gpu, &lamp, along(), None, [8, 4, 0], PLAIN));
        let let_through = libm::exp(-depth);
        println!(
            "t = {depth:.2}: lets {through:.5} through (Beer and Lambert {let_through:.5}), sends \
             {:.5} of a black body ({:.5})",
            sent[1] / body[1],
            1.0 - let_through
        );
        assert!((through - let_through).abs() < 1e-4, "{through}");
        for i in 0..3 {
            // The spectrum of a lamp is a table with 32 rows, which is off by up to 0.5% in the
            // blue. `thick_gas_is_a_black_body` compares with Planck's law itself.
            let part = sent[i] / body[i];
            assert!((part - (1.0 - let_through)).abs() < 6e-3, "{part}");
        }
    }
}

/// Smoke that is counted for each kilogram of air is thinner where the air is hot.
#[test]
fn smoke_can_be_counted_by_the_mass_of_the_air() {
    let gpu = gpu();
    let count = [6, 5, 8];
    let heat = |at: Vec3| 4.0 * (1.0 - at.length_squared() / 3.0);
    let [by_room, by_mass] = [false, true].map(|by_mass| {
        let gas = Gas {
            cells: count,
            thickness: 1.5,
            white: 0.4,
            brightness: 2.0,
            by_mass,
        };
        let scene = Scene {
            things: vec![block(gas)],
            sky: Sky::Even(0.3),
            ..Default::default()
        };
        let fill = |at: Vec3| {
            let hot = 1.0 + heat(at);
            [0.8 * if by_mass { hot } else { 1.0 }, heat(at)]
        };
        let cells = cells(&gpu, count, fill);
        mean(&film(&gpu, &scene, along(), Some(&cells), [8, 2, 0], PLAIN))
    });
    println!("{by_room:?} by room, {by_mass:?} by mass");
    for i in 0..3 {
        assert!((by_mass[i] / by_room[i] - 1.0).abs() < 1e-5);
    }
}

/// Thick gas looks like a black body of its temperature: as bright as Planck says, and of the same
/// colour.
#[test]
fn thick_gas_is_a_black_body() {
    let gpu = gpu();
    let count = [4, 4, 8];
    let gas = Gas {
        cells: count,
        thickness: 60.0,
        white: 0.0,
        brightness: 1.0,
        by_mass: false,
    };
    let scene = Scene {
        things: vec![block(gas)],
        sky: Sky::Even(0.0),
        ..Default::default()
    };
    let right = |kelvin: f64| {
        let unit = integrate_blackbody_xyz(1800.0)[1];
        integrate_blackbody_xyz(kelvin).map(|part| part / unit)
    };
    for kelvin in [1200.0, 1800.0, 3000.0, 6000.0] {
        let hot = cells(&gpu, count, |_| [1.0, (kelvin / AIR - 1.0) as f32]);
        // Enough passes for their wavelengths to cover the spectrum evenly.
        let sent = mean(&film(&gpu, &scene, along(), Some(&hot), [8, 256, 0], PLAIN));
        let right = right(kelvin);
        println!("{kelvin} K: XYZ {sent:.4?}, Planck {right:.4?}");
        for i in 0..3 {
            let off = (sent[i] - right[i]).abs() / right[1];
            assert!(off < 0.01, "{kelvin} K: {off}");
        }
    }
}

/// A flame in a room: hot in the middle, with smoke around it, and a lamp that shines through.
fn hearth() -> (Scene, Eye) {
    let wall = |towards: Vec3, colour| {
        Thing::new(
            Shape::Sheet([1.2, 1.2]),
            matte(colour),
            Vec3::new(0.0, 1.2, 0.0) - 1.2 * towards,
        )
        .turned(facing(towards))
    };
    let scene = Scene {
        things: vec![
            wall(Vec3::Y, [0.7; 3]),
            wall(Vec3::Z, [0.6, 0.6, 0.7]),
            wall(Vec3::X, [0.7, 0.3, 0.2]),
            Thing::new(
                Shape::Sheet([0.4, 0.4]),
                Matter::Lamp(Lamp {
                    colours: Colours::Glow(5772.0),
                    radiance: 3.0,
                    spread: 90.0,
                }),
                Vec3::new(0.0, 2.3, 0.0),
            )
            .turned(facing(Vec3::NEG_Y)),
            Thing::new(
                Shape::block(Vec3::new(0.5, 0.8, 0.5)),
                Matter::Gas(Gas {
                    cells: [10, 16, 10],
                    thickness: 6.0,
                    white: 0.6,
                    brightness: 6.0,
                    by_mass: false,
                }),
                Vec3::new(0.1, 0.85, 0.0),
            ),
        ],
        sky: Sky::Even(0.1),
        ..Default::default()
    };
    let eye = Eye::looking(Vec3::new(1.6, 1.4, 3.6), Vec3::new(0.0, 0.9, 0.0), 0.8);
    (scene, eye)
}

/// The cells don't have to be even for the ways to join paths to agree.
#[test]
fn every_way_gives_the_same_light_with_gas() {
    const RUNS: u32 = 4;
    let gpu = gpu();
    let (scene, eye) = hearth();
    let gas = cells(&gpu, [10, 16, 10], |at| {
        let far = at.x * at.x + at.z * at.z;
        let smoke = (1.0 - far).max(0.0) * (0.4 + 0.5 * at.y).max(0.0);
        let heat = 6.0 * (1.0 - 3.0 * far).max(0.0) * (0.5 - at.y).max(0.0);
        [smoke + 0.3 * heat.min(1.0), heat]
    });
    let runs = |method| {
        let light: Vec<f64> = (0..RUNS)
            .map(|seed| mean(&film(&gpu, &scene, eye, Some(&gas), [40, 24, seed], method))[1])
            .collect();
        let mean = light.iter().sum::<f64>() / f64::from(RUNS);
        let square: f64 = light.iter().map(|one| (one - mean) * (one - mean)).sum();
        (mean, (square / f64::from(RUNS * (RUNS - 1))).sqrt() / mean)
    };
    let (plain, plain_spread) = runs(PLAIN);
    let (all, all_spread) = runs(ALL);
    let off = all / plain - 1.0;
    println!(
        "all ways: {:+.2}% light, chance explains ±{:.2}%",
        100.0 * off,
        100.0 * libm::hypot(plain_spread, all_spread)
    );
    assert!(off.abs() < 0.01, "{off}");
}

/// A wall in the light of a small flame. Aiming at the flame changes no light on average, whether
/// the gas is thin or thick, and has few cells or blocks of many. It gets rid of most of the noise,
/// but not of that from light that scatters in the flame first.
#[test]
fn aiming_at_a_flame_only_takes_the_noise_away() {
    const RUNS: u32 = 4;
    let gpu = gpu();
    let (mut scene, _) = hearth();
    let eye = Eye::looking(Vec3::new(1.0, 1.4, 0.5), Vec3::new(1.0, 0.9, -1.2), 0.3);
    scene.sky = Sky::Even(0.0);
    scene.things.remove(3);
    let flame = |at: Vec3| {
        let far = at.x * at.x + at.z * at.z;
        let heat = 6.0 * (1.0 - 12.0 * far).max(0.0) * (0.2 - at.y).max(0.0);
        [heat.min(1.0) + 0.1, heat]
    };
    for (count, thickness, white, least) in [
        ([12, 18, 12], 3.0, 0.0, 10.0),
        ([40, 130, 40], 10.0, 0.2, 2.5),
    ] {
        let Matter::Gas(gas) = &mut scene.things[3].matter else {
            panic!("the gas is the last thing");
        };
        (gas.cells, gas.thickness, gas.white) = (count, thickness, white);
        gas.brightness = 100.0;
        scene.things[3].place.y = 1.4;
        let cells = cells(&gpu, count, flame);
        let runs = |method, passes| {
            let films: Vec<Vec<[f32; 3]>> = (0..RUNS)
                .map(|seed| film(&gpu, &scene, eye, Some(&cells), [16, passes, seed], method))
                .collect();
            let light: Vec<f64> = films.iter().map(|film| mean(film)[1]).collect();
            let whole = light.iter().sum::<f64>() / f64::from(RUNS);
            let square: f64 = light.iter().map(|one| (one - whole) * (one - whole)).sum();
            // How much a pixel changes from run to run.
            let pixels = films[0].len();
            let noise: f64 = (0..pixels)
                .map(|pixel| {
                    let all = films.iter().map(|film| f64::from(film[pixel][1]));
                    let middle = all.clone().sum::<f64>() / f64::from(RUNS);
                    all.map(|one| (one - middle) * (one - middle)).sum::<f64>()
                })
                .sum();
            (
                whole,
                (square / f64::from(RUNS * (RUNS - 1))).sqrt() / whole,
                (noise / (pixels as f64 * f64::from(RUNS - 1))).sqrt() / whole,
            )
        };
        let chance = Method::Plain { aim: false };
        let (right, right_spread, right_noise) = runs(chance, 256);
        for (name, method) in [("aimed", PLAIN), ("all ways", ALL)] {
            let (light, spread, noise) = runs(method, 64);
            let off = light / right - 1.0;
            let error = libm::hypot(right_spread, spread);
            // The noise falls with the root of the number of passes.
            let less = 2.0 * right_noise / noise;
            println!(
                "{count:?} {name}: {:+.2}% light, chance explains ±{:.2}%, noise 1/{less:.1}",
                100.0 * off,
                100.0 * error,
            );
            assert!(off.abs() < 3.0 * error, "{name}: {off}");
            assert!(error < 0.1, "{name}: too noisy to tell");
            assert!(less > least, "{name}: {less}");
        }
    }
}

/// Even gas that only scatters is the same as a cloud.
#[test]
fn even_smoke_is_a_cloud() {
    let gpu = gpu();
    let (mut scene, eye) = hearth();
    let gas = cells(&gpu, [10, 16, 10], |_| [0.5, 0.0]);
    let place = scene.things.len() - 1;
    let mut seen = |matter, method| {
        scene.things[place].matter = matter;
        mean(&film(&gpu, &scene, eye, Some(&gas), [40, 64, 3], method))[1]
    };
    let smoke = Matter::Gas(Gas {
        cells: [10, 16, 10],
        thickness: 4.0,
        white: 1.0,
        brightness: 0.0,
        by_mass: false,
    });
    let cloud = Matter::Cloud(Haze {
        scatter: 2.0,
        toward: Toward::Ahead(0.0),
    });
    let right = seen(cloud, PLAIN);
    for (name, method) in [("plain", PLAIN), ("all", ALL)] {
        let off = seen(smoke, method) / right - 1.0;
        println!("{name}: {:+.2}% of the light of a cloud", 100.0 * off);
        assert!(off.abs() < 0.008, "{name}: {off}");
    }
}
