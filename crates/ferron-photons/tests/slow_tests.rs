//! Light in slow motion: when it arrives, against the length of its way over the speed of light.

use ferron_gpu::{GpuContext, block_on, read_float_texture};
use ferron_photons::volume::clock::{Clock, LIGHT_SPEED, Moment, Pulse, Watch};
use ferron_photons::volume::presets::{PresetId, clear, facing, matte};
use ferron_photons::volume::scene::{
    Colours, Eye, Haze, Lamp, Mass, Matter, Scene, Sun, Thing, Toward,
};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::Glass;
use ferron_photons::volume::tracer::{Look, Method, TraceSettings};
use ferron_photons::volume::{Grids, LiveFilm, Pacer, SlowFilm};
use glam::Vec3;

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Seconds that light takes for some metres in a vacuum.
fn seconds(metres: f64) -> f64 {
    metres / LIGHT_SPEED
}

fn lamp(colours: Colours, radiance: f32) -> Matter {
    Matter::Lamp(Lamp {
        colours,
        radiance,
        spread: 90.0,
    })
}

/// How to look at a scene in slices.
struct View {
    eye: Eye,
    size: [u32; 2],
    settings: TraceSettings,
    clock: Clock,
    slices: u32,
    passes: u32,
}

impl View {
    fn new(eye: Eye, size: [u32; 2], clock: Clock, slices: u32, passes: u32) -> Self {
        Self {
            eye,
            size,
            settings: TraceSettings::default(),
            clock,
            slices,
            passes,
        }
    }

    fn film(&self, gpu: &GpuContext, scene: &Scene) -> SlowFilm {
        let paths = self.size[0] * self.size[1];
        let mut film = SlowFilm::new(gpu, self.size, paths, self.slices, Grids::None)
            .expect("fits the limits");
        film.set_clock(self.clock);
        let tracer = film.tracer();
        tracer.set_scene(scene).expect("a scene that can be drawn");
        tracer.set_eye(self.eye);
        tracer.set_settings(self.settings);
        for _ in 0..self.passes {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            film.tracer().encode(gpu, &mut encoder);
            gpu.queue.submit(Some(encoder.finish()));
        }
        film
    }
}

fn plain() -> TraceSettings {
    TraceSettings {
        method: Method::Plain { aim: true },
        ..TraceSettings::default()
    }
}

/// Every bit of light goes into one slice, so the slices of a pixel add up to the still picture.
#[test]
fn slices_add_up_to_the_still_picture() {
    let gpu = gpu();
    for (id, step) in [
        (PresetId::Prism, 20.0),
        (PresetId::Balls, 20.0),
        (PresetId::Pool, 20.0),
        (PresetId::Rainbow, 2000.0),
        (PresetId::Ring, 100.0),
        (PresetId::Room, 20.0),
    ] {
        let world = id.build();
        let step = seconds(step);
        for method in [Method::default(), Method::Plain { aim: true }] {
            let view = View {
                settings: TraceSettings {
                    method,
                    bounces: world.bounces,
                    radius: world.radius,
                    seed: 0,
                },
                ..View::new(
                    world.eye(),
                    [48, 32],
                    // Light of the sky comes to haze far away before it comes to the scene.
                    Clock {
                        start: -32.0 * step,
                        step,
                        white: 1.0 / world.exposure,
                        ..Clock::default()
                    },
                    64,
                    3,
                )
            };
            let film = view.film(&gpu, &world.scene);
            let slices = film.read(&gpu).expect("reads the slices");
            let still = film.film().read(&gpu).expect("reads the film");
            let (mut all, mut off, mut worst) = (0.0_f64, 0.0_f64, 0.0_f64);
            for (pixel, slices) in still.iter().zip(slices.chunks(view.slices as usize)) {
                for axis in 0..3 {
                    let sum: f64 = slices.iter().map(|xyz| f64::from(xyz[axis])).sum();
                    let wanted = f64::from(pixel[axis]);
                    all += wanted;
                    off += (sum - wanted).abs();
                    worst = worst.max((sum - wanted).abs() * f64::from(world.exposure));
                }
            }
            println!(
                "{}, {method:?}: off by {:.2e} of the light, {worst:.2e} of white at most",
                id.slug(),
                off / all
            );
            assert!(
                all > 0.0 && off / all < 1e-3,
                "{}: {off} of {all}",
                id.slug()
            );
        }
    }
}

/// The mean time of the light in each pixel, and the time of the first of it.
fn times(film: &SlowFilm, gpu: &GpuContext) -> Vec<Option<(f64, f64)>> {
    let clock = film.clock();
    let slices = film.read(gpu).expect("reads the slices");
    let when = |slice: usize| clock.start + (slice as f64 + 0.5) * clock.step;
    let pixels = slices.chunks(film.slices() as usize).map(|slices| {
        let bright = |xyz: &[f32; 3]| f64::from(xyz[0] + xyz[1] + xyz[2]);
        let sum: f64 = slices.iter().map(bright).sum();
        let first = slices.iter().position(|xyz| bright(xyz) > 1e-3 * sum)?;
        let mean = slices.iter().enumerate();
        let mean: f64 = mean.map(|(i, xyz)| when(i) * bright(xyz)).sum();
        Some((mean / sum, when(first)))
    });
    pixels.collect()
}

/// A flash over a table arrives at each place after the distance over the speed of light. The eye sees
/// it later by the way that is left.
#[test]
fn a_flash_takes_as_long_as_its_way() {
    let gpu = gpu();
    let place = Vec3::new(0.4, 1.0, -0.2);
    let radius = 0.004;
    let scene = Scene {
        things: vec![
            Thing::new(Shape::Sheet([3.0, 3.0]), matte([0.7; 3]), Vec3::ZERO)
                .turned(facing(Vec3::Y)),
            Thing::new(Shape::Ball(radius), lamp(Colours::Even, 1e4), place),
        ],
        ..Scene::default()
    };
    let eye = Eye::looking(Vec3::new(0.0, 2.0, 2.0), Vec3::ZERO, 0.3);
    let size = [32, 24];
    for watch in [Watch::There, Watch::Eye] {
        for (method, settings) in [("plain", plain()), ("joined", TraceSettings::default())] {
            let clock = Clock {
                watch,
                step: seconds(0.01),
                white: 100.0,
                ..Clock::default()
            };
            let view = View {
                settings,
                ..View::new(eye, size, clock, 800, 16)
            };
            let found = times(&view.film(&gpu, &scene), &gpu);
            let mut worst = 0.0_f64;
            for (pixel, found) in found.iter().enumerate() {
                let at = glam::Vec2::new(
                    (pixel % size[0] as usize) as f32 + 0.5,
                    (pixel / size[0] as usize) as f32 + 0.5,
                ) / glam::Vec2::new(size[0] as f32, size[1] as f32);
                let at = glam::Vec2::new(2.0 * at.x - 1.0, 1.0 - 2.0 * at.y);
                let along = eye.direction(at, size[0] as f32 / size[1] as f32);
                let from = eye.place.as_dvec3();
                let there = from - along * (from.y / along.y);
                let (Some((mean, _)), true) = (found, there.length() < 2.5) else {
                    continue;
                };
                let mut way = there.distance(place.as_dvec3()) - f64::from(radius);
                if watch == Watch::Eye {
                    way += there.distance(from);
                }
                worst = worst.max((mean * LIGHT_SPEED - way).abs());
            }
            println!("{watch:?}, {method}: off by {:.1} mm at most", 1e3 * worst);
            // Half a slice, and what a pixel covers.
            assert!(worst < 0.02, "{watch:?}, {method}: {worst} m");
        }
    }
}

/// A pulse goes through glass at the group velocity, so blue light falls behind red light.
#[test]
fn blue_falls_behind_red_in_glass() {
    let gpu = gpu();
    // Schott: N-BK7 has a group index of 1.5270 at 587.6 nm, and Malitson's silica 1.4671 at 800 nm.
    assert!((Glass::Silica.group_index(800.0) - 1.4671).abs() < 2e-4);
    let slope = |glass: Glass, nanometres: f64| {
        (glass.index(nanometres + 0.01) - glass.index(nanometres - 0.01)) / 0.02
    };
    for glass in Glass::ALL {
        for nanometres in [420.0, 550.0, 700.0] {
            let wanted = glass.index(nanometres) - nanometres * slope(glass, nanometres);
            let found = glass.group_index(nanometres);
            assert!(
                (found - wanted).abs() < 1e-6,
                "{glass:?}: {found} not {wanted}"
            );
        }
    }
    let long = 4.0;
    for (glass, nanometres) in [
        (Glass::Flint, 450.0),
        (Glass::Flint, 640.0),
        (Glass::Water, 550.0),
    ] {
        let scene = Scene {
            things: vec![
                Thing::new(
                    Shape::block(Vec3::new(0.5, 0.5, 0.5 * long)),
                    Matter::Glass {
                        glass,
                        tint: [1.0; 3],
                        depth: 1.0,
                        haze: Haze::NONE,
                    },
                    Vec3::ZERO,
                ),
                Thing::new(
                    Shape::Sheet([0.4, 0.4]),
                    lamp(Colours::Line(nanometres), 1.0),
                    Vec3::new(0.0, 0.0, -3.0),
                ),
            ],
            ..Scene::default()
        };
        let eye = Eye::looking(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 0.002);
        let clock = Clock {
            watch: Watch::Eye,
            start: seconds(6.0),
            step: seconds(0.005),
            white: 1.0,
        };
        let view = View::new(eye, [8, 8], clock, 1200, 64);
        let found = times(&view.film(&gpu, &scene), &gpu);
        // Light that goes back and forth in the glass comes after the last slice.
        let means = found.iter().flatten().map(|(mean, _)| *mean);
        let mean = means.sum::<f64>() / found.len() as f64 * LIGHT_SPEED;
        let wanted = 2.0 + f64::from(long) * glass.group_index(f64::from(nanometres));
        println!("{glass:?} at {nanometres} nm: {mean:.3} m, not {wanted:.3} m");
        assert!((mean - wanted).abs() < 0.02, "{mean} not {wanted}");
    }
}

/// Close to a mass, light takes longer: the delay that Shapiro found with radar echoes from Venus.
#[test]
fn light_is_late_near_a_mass() {
    let gpu = gpu();
    let (radius, off, far) = (0.004_f32, 1.0_f32, 10.0_f32);
    let found = [false, true].map(|with| {
        let scene = Scene {
            things: vec![
                Thing::new(
                    Shape::Ball(0.05),
                    lamp(Colours::Even, 1.0),
                    Vec3::new(off, 0.0, -far),
                ),
                // Something at the same places without the mass, so that the scene is as large.
                Thing::new(Shape::Ball(1e-3), matte([0.0; 3]), Vec3::ZERO),
            ],
            mass: with.then_some(Mass {
                place: Vec3::ZERO,
                radius,
            }),
            ..Scene::default()
        };
        // Bent light comes in under a slightly larger angle.
        let place = Vec3::new(off, 0.0, far);
        let eye = Eye::looking(place, Vec3::new(off, 0.0, -far), 0.02);
        let clock = Clock {
            watch: Watch::Eye,
            start: seconds(19.8),
            step: seconds(0.0005),
            white: 1.0,
        };
        let view = View {
            settings: TraceSettings {
                method: Method::Plain { aim: false },
                ..TraceSettings::default()
            },
            ..View::new(eye, [32, 32], clock, 1000, 1)
        };
        let times = times(&view.film(&gpu, &scene), &gpu);
        let first = times.iter().flatten().map(|(_, first)| *first);
        first.fold(f64::INFINITY, f64::min) * LIGHT_SPEED
    });
    let late = found[1] - found[0];
    // In the coordinates that the tracer uses: r_s ln((x + r)² / b²).
    let (b, x) = (f64::from(off), f64::from(far));
    let r = libm::hypot(b, x);
    let wanted = f64::from(radius) * 2.0 * libm::log((x + r) / b);
    println!("late by {:.2} mm, not {:.2} mm", 1e3 * late, 1e3 * wanted);
    assert!((late / wanted - 1.0).abs() < 0.04, "{late} not {wanted}");
}

/// Sunlight comes in flat waves.
#[test]
fn sunlight_arrives_in_flat_waves() {
    let gpu = gpu();
    let toward = Vec3::new(0.6, 0.8, 0.0);
    let scene = Scene {
        things: vec![
            Thing::new(Shape::Sheet([1.0, 1.0]), matte([0.7; 3]), Vec3::ZERO)
                .turned(facing(Vec3::Y)),
        ],
        sun: Some(Sun {
            toward,
            colours: Colours::Even,
            strength: 3.0,
            radius: 0.05,
        }),
        ..Scene::default()
    };
    let mut eye = Eye::looking(Vec3::new(0.0, 3.0, 0.0), Vec3::ZERO, 0.5);
    eye.up = Vec3::Z;
    let size = [32, 32];
    let clock = Clock {
        step: seconds(0.01),
        ..Clock::default()
    };
    for (method, settings) in [("plain", plain()), ("joined", TraceSettings::default())] {
        let view = View {
            settings,
            ..View::new(eye, size, clock, 600, 8)
        };
        let found = times(&view.film(&gpu, &scene), &gpu);
        let when = |x: usize| {
            let (mean, _) = found[16 * 32 + x].expect("the sheet fills the picture");
            mean * LIGHT_SPEED
        };
        let along = |x: usize| {
            let at = glam::Vec2::new((x as f32 + 0.5) / 16.0 - 1.0, 0.0);
            let along = eye.direction(at, 1.0);
            -3.0 * along.x / along.y
        };
        let (from, to) = (4, 27);
        let slope = (when(to) - when(from)) / (along(to) - along(from));
        println!("{method}: {slope:.4} m of way for each metre");
        assert!((slope + 0.6).abs() < 0.02, "{method}: {slope}");
    }
}

/// Light in each slice, summed over all pixels.
fn curve(film: &SlowFilm, gpu: &GpuContext) -> Vec<f64> {
    let mut sums = vec![0.0; film.slices() as usize];
    let slices = film.read(gpu).expect("reads the slices");
    for pixel in slices.chunks(sums.len()) {
        for (sum, xyz) in sums.iter_mut().zip(pixel) {
            *sum += f64::from(xyz[1]);
        }
    }
    sums
}

/// The fast way finds the same light in each slice as the plain one, also through glass and in haze.
#[test]
fn all_ways_agree_on_the_time() {
    let gpu = gpu();
    let hazy = {
        let mut scene = PresetId::Room.build().scene;
        scene.air = Haze {
            scatter: 0.15,
            toward: Toward::Ahead(0.4),
        };
        scene
    };
    let room = PresetId::Room.build();
    // Large lamps, so that the plain way finds the bright patterns under the glass.
    let glass = {
        let mut scene = PresetId::Room.build().scene;
        for thing in &mut scene.things {
            if let (Matter::Lamp(lamp), Shape::Sheet(half)) = (&mut thing.matter, &mut thing.shape)
            {
                lamp.radiance *= half[0] * half[1];
                *half = [1.0, 1.0];
            }
        }
        scene.things.push(Thing::new(
            Shape::Ball(0.4),
            clear(Glass::Flint),
            room.target - Vec3::Y * 0.2,
        ));
        scene
    };
    for (name, scene, preset, watch, passes) in [
        ("room", &room.scene, &room, Watch::There, 48),
        ("hazy room", &hazy, &room, Watch::Eye, 48),
        ("glass", &glass, &room, Watch::There, 48),
    ] {
        let extent = 6.0 * f64::from(preset.distance);
        let curves = [Method::default(), Method::Plain { aim: true }].map(|method| {
            let view = View {
                settings: TraceSettings {
                    method,
                    bounces: preset.bounces.min(8),
                    radius: preset.radius,
                    seed: 0,
                },
                ..View::new(
                    preset.eye(),
                    [48, 48],
                    Clock {
                        watch,
                        step: seconds(extent / 24.0),
                        white: 1.0 / preset.exposure,
                        ..Clock::default()
                    },
                    24,
                    passes,
                )
            };
            curve(&view.film(&gpu, scene), &gpu)
        });
        let all: f64 = curves[1].iter().sum();
        let off: f64 = curves[0]
            .iter()
            .zip(&curves[1])
            .map(|(a, b)| (a - b).abs())
            .sum();
        println!(
            "{name}: {:.2}% of the light in another slice",
            100.0 * off / all
        );
        for (slice, [a, b]) in curves[0]
            .iter()
            .zip(&curves[1])
            .map(|(a, b)| [100.0 * a / all, 100.0 * b / all])
            .enumerate()
        {
            println!("  {slice:2}: {a:7.3}% {b:7.3}%");
        }
        assert!(off / all < 0.04, "{name}: {off} of {all}");
    }
}

/// The means of a picture, as parts of white.
fn mean(gpu: &GpuContext, texture: &wgpu::Texture) -> f64 {
    let pixels = read_float_texture(gpu, texture).expect("reads it");
    pixels.iter().map(|p| f64::from(p[1])).sum::<f64>() / pixels.len() as f64
}

/// Pictures of one moment show the same light as the slices around it.
#[test]
fn a_picture_of_a_moment_is_the_slices_around_it() {
    let gpu = gpu();
    let world = PresetId::Room.build();
    let size = [48, 32];
    let look = Look {
        exposure: world.exposure,
        white: world.white,
        chosen: None,
    };
    let settings = TraceSettings {
        bounces: 8,
        radius: world.radius,
        ..TraceSettings::default()
    };
    let clock = Clock {
        step: seconds(0.1),
        ..Clock::default()
    };
    let view = View {
        settings,
        ..View::new(world.eye(), size, clock, 200, 96)
    };
    let slow = view.film(&gpu, &world.scene);
    let mut live = LiveFilm::of_moments(&gpu, size, 1 << 12, Grids::None).expect("fits");
    live.tracer().set_scene(&world.scene).expect("can be drawn");
    live.tracer().set_eye(world.eye());
    live.tracer().set_settings(settings);
    let mut pacer = Pacer::new(&gpu, 100.0);
    for (now, pulse) in [
        (4.0, Pulse::Flash(seconds(1.0))),
        (8.0, Pulse::Flash(seconds(1.0))),
        (6.0, Pulse::On),
    ] {
        let moment = Moment {
            now: seconds(now),
            pulse,
            still: 0.0,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        slow.encode_moment(&gpu, &mut encoder, &moment, &look);
        gpu.queue.submit(Some(encoder.finish()));
        let wanted = mean(&gpu, slow.light());
        live.set_moment(clock, moment);
        let pictures = 60;
        let mut sum = 0.0;
        for _ in 0..pictures {
            live.picture(&gpu, &mut pacer, &look).expect("a picture");
            sum += mean(&gpu, live.light()) / f64::from(pictures);
        }
        println!("{pulse:?} at {now} m: {sum:.5}, not {wanted:.5}");
        assert!((sum / wanted - 1.0).abs() < 0.06, "{sum} not {wanted}");
    }
}

/// The same numbers every time.
#[test]
fn slices_repeat() {
    let gpu = gpu();
    let world = PresetId::Balls.build();
    let clock = Clock {
        step: seconds(0.2),
        ..Clock::default()
    };
    let view = View::new(world.eye(), [48, 32], clock, 64, 2);
    let [first, second] = [(); 2].map(|()| {
        let film = view.film(&gpu, &world.scene);
        film.read(&gpu).expect("reads the slices")
    });
    assert!(first == second, "the slices differ");
}

/// A film in slow motion on a device with no more than the limits that it asks for, and none on one
/// with less.
#[test]
fn asks_for_the_limits_that_it_needs() {
    let own = gpu();
    let size = [64, 48];
    let make = |limits: wgpu::Limits| {
        let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .expect("lavapipe meets the limits");
        GpuContext::from_wgpu(own.instance.clone(), own.adapter.clone(), device, queue)
    };
    let small = make(wgpu::Limits::default());
    assert!(SlowFilm::new(&small, size, 1024, 32, Grids::None).is_err());
    assert!(LiveFilm::of_moments(&small, size, 1024, Grids::None).is_err());
    let slow = make(SlowFilm::required_limits(size, 1024, 32));
    let mut film = SlowFilm::new(&slow, size, 1024, 32, Grids::None).expect("enough");
    let world = PresetId::Room.build();
    film.tracer().set_scene(&world.scene).expect("can be drawn");
    film.tracer().set_eye(world.eye());
    let mut encoder = slow.device.create_command_encoder(&Default::default());
    film.tracer().encode(&slow, &mut encoder);
    film.encode_arrival(&slow, &mut encoder, &Look::default());
    slow.queue.submit(Some(encoder.finish()));
    assert!(mean(&slow, film.light()) > 0.0);
    let live = make(LiveFilm::required_limits_of_moments(size, 1024));
    assert!(LiveFilm::of_moments(&live, size, 1024, Grids::None).is_ok());
}
