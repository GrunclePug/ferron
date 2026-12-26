//! Light in 3D against known answers, and the fast way to follow it against the plain one.

use std::f64::consts::PI;

use ferron_gpu::GpuContext;
use ferron_photons::volume::drops::bow;
use ferron_photons::volume::presets::{PresetId, clear, facing, matte};
use ferron_photons::volume::scene::{
    Colours, Eye, Haze, LINE_WIDTH, Lamp, Mass, Matter, Scene, Sky, Sun, Thing, Toward,
};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::spectrum::{Glass, Metal};
use ferron_photons::volume::tracer::{Joints, Method, TraceSettings, Tracer};
use glam::{DVec3, Vec2, Vec3};

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

type Film = Vec<[f32; 3]>;

/// Mean X, Y and Z of each pixel after some passes.
fn trace(
    gpu: &GpuContext,
    scene: &Scene,
    eye: Eye,
    size: [u32; 2],
    settings: TraceSettings,
    passes: u32,
) -> Film {
    let paths = size[0] * size[1];
    let mut tracer = Tracer::new(gpu, size[0], size[1], paths).expect("fits the limits");
    tracer.set_scene(scene).expect("a scene that can be drawn");
    tracer.set_eye(eye);
    tracer.set_settings(settings);
    for _ in 0..passes {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
    }
    tracer.read(gpu).expect("reads the film")
}

/// Mean brightness of a film.
fn mean(film: &[[f32; 3]]) -> f64 {
    film.iter().map(|xyz| f64::from(xyz[1])).sum::<f64>() / film.len() as f64
}

/// What a few passes make of light with a brightness of one, because their wavelengths don't
/// cover the spectrum evenly yet.
fn one(gpu: &GpuContext, passes: u32) -> f64 {
    let sky = Scene {
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let eye = Eye::looking(Vec3::Z, Vec3::ZERO, 0.5);
    mean(&trace(gpu, &sky, eye, [8, 8], plain(), passes))
}

fn plain() -> TraceSettings {
    TraceSettings {
        method: Method::Plain { aim: true },
        ..Default::default()
    }
}

fn joined(aim_eye: bool, connect: bool, merge: bool) -> TraceSettings {
    TraceSettings {
        method: Method::Joined(Joints {
            aim_eye,
            connect,
            merge,
        }),
        ..Default::default()
    }
}

fn white(roughness: f32) -> Matter {
    Matter::Mirror {
        colour: [1.0; 3],
        roughness,
    }
}

fn lamp(colours: Colours, radiance: f32, spread: f32) -> Matter {
    Matter::Lamp(Lamp {
        colours,
        radiance,
        spread,
    })
}

fn haze(scatter: f32, toward: Toward) -> Matter {
    Matter::Cloud(Haze { scatter, toward })
}

/// A sheet that faces up at a height.
fn table(half: f32, height: f32, matter: Matter) -> Thing {
    Thing::new(
        Shape::Sheet([half, half]),
        matter,
        Vec3::new(0.0, height, 0.0),
    )
    .turned(facing(Vec3::Y))
}

/// Things that absorb nothing under a sky that is equally bright everywhere can't be seen: each
/// pixel is as bright as the sky, because the light that arrives leaves again (a white furnace).
#[test]
fn nothing_is_lost_or_made() {
    let gpu = gpu();
    let glass = clear(Glass::Flint);
    let block = Shape::block(Vec3::new(0.6, 0.5, 0.4));
    let water = Shape::Water {
        half: Vec3::new(0.8, 0.4, 0.8),
        waves: Shape::waves(0.8, 0.05, 0.8, 0.0),
    };
    let cases = [
        ("matte ball", Shape::Ball(0.8), matte([1.0; 3]), 0.01),
        ("mirror", block.clone(), white(0.0), 1e-4),
        ("slightly rough", Shape::Ball(0.8), white(0.3), 0.01),
        ("rough", Shape::Ball(0.8), white(0.6), 0.01),
        ("very rough", Shape::Ball(0.8), white(1.0), 0.015),
        ("glass ball", Shape::Ball(0.8), glass, 0.01),
        ("glass block", block, glass, 0.01),
        ("prism", Shape::bar(3, 0.8, 0.7), glass, 0.01),
        ("gem", Shape::brilliant(0.8), clear(Glass::Diamond), 0.015),
        ("lens", Shape::lens(0.7, 1.0, 1.0, 0.6), glass, 0.01),
        ("wine glass", Shape::wine_glass(1.6), glass, 0.01),
        ("water", water, clear(Glass::Water), 0.01),
        ("disco ball", Shape::Tiled(0.8, 16), white(0.0), 1e-4),
        (
            "haze",
            Shape::Ball(0.8),
            haze(2.0, Toward::Ahead(0.7)),
            0.01,
        ),
        ("drops", Shape::Ball(0.8), haze(2.0, Toward::Drops), 0.02),
    ];
    let eye = Eye::looking(Vec3::new(0.3, 0.9, 3.0), Vec3::ZERO, 0.6);
    let settings = TraceSettings {
        bounces: 200,
        ..plain()
    };
    let one = one(&gpu, 24);
    for (name, shape, matter, most) in cases {
        let scene = Scene {
            things: vec![Thing::new(shape, matter, Vec3::ZERO)],
            sky: Sky::Even(1.0),
            ..Default::default()
        };
        let film = trace(&gpu, &scene, eye, [48, 48], settings, 24);
        let mean = mean(&film) / one;
        println!("{name}: {mean:.5} of the light");
        assert!((mean - 1.0).abs() < most, "{name}: {mean}");
    }
}

/// The same in a closed box whose walls all send the same light, with paths from both ends. In
/// such an oven everything glows as brightly as the walls, whatever it is made of.
#[test]
fn an_oven_glows_evenly() {
    let gpu = gpu();
    let sides = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let mut things = vec![
        Thing::new(
            Shape::Ball(0.35),
            clear(Glass::Crown),
            Vec3::new(-0.45, 0.1, 0.0),
        ),
        Thing::new(
            Shape::Ball(0.3),
            haze(1.5, Toward::Ahead(0.4)),
            Vec3::new(0.0, -0.45, 0.3),
        ),
        Thing::new(Shape::Ball(0.3), white(0.4), Vec3::new(0.45, 0.3, -0.2)),
        Thing::new(
            Shape::Ball(0.25),
            matte([1.0; 3]),
            Vec3::new(0.5, -0.35, 0.0),
        ),
        Thing::new(Shape::Ball(0.2), white(0.0), Vec3::new(0.0, 0.55, 0.0)),
    ];
    things.extend(sides.map(|side| {
        Thing::new(
            Shape::Sheet([1.0, 1.0]),
            lamp(Colours::Even, 1.0, 90.0),
            -side,
        )
        .turned(facing(side))
    }));
    let scene = Scene {
        things,
        ..Default::default()
    };
    let eye = Eye::looking(Vec3::new(0.0, 0.0, 0.95), Vec3::ZERO, 1.4);
    let one = one(&gpu, 32);
    for (name, settings, most) in [
        ("plain", plain(), 0.002),
        ("eye and lines", joined(true, true, false), 0.004),
        // Where paths only meet nearly, the edges of things get a little of what is beside them.
        ("all", joined(true, true, true), 0.006),
    ] {
        let settings = TraceSettings {
            bounces: 60,
            ..settings
        };
        let film = trace(&gpu, &scene, eye, [64, 64], settings, 32);
        let mean = mean(&film) / one;
        println!("{name}: {mean:.5} of the light");
        assert!((mean - 1.0).abs() < most, "{name}: {mean}");
    }
}

/// A matte surface with the reflectance `r` under the irradiance `E` has the radiance `r E / π`.
/// A ball lamp gives `E = π L (radius / distance)² cos θ`, and the Sun what it is set to.
#[test]
fn a_matte_table_is_as_bright_as_lamberts_law_says() {
    let gpu = gpu();
    let part = 0.6;
    let place = Vec3::new(0.7, 1.5, -0.4);
    let (radius, radiance) = (0.2, 50.0);
    let ball = Scene {
        things: vec![
            table(3.0, 0.0, matte([part; 3])),
            Thing::new(
                Shape::Ball(radius),
                lamp(Colours::Even, radiance, 90.0),
                place,
            ),
        ],
        ..Default::default()
    };
    let toward = Vec3::new(0.3, 0.8, 0.2).normalize();
    let sun = Scene {
        things: vec![table(3.0, 0.0, matte([part; 3]))],
        sun: Some(Sun {
            toward,
            colours: Colours::Even,
            strength: 4.0,
            radius: 0.2666,
        }),
        ..Default::default()
    };
    let distance = place.length();
    let from_ball = f64::from(part * radiance * radius * radius * place.y)
        / f64::from(distance * distance * distance);
    let from_sun = f64::from(part * 4.0 * toward.y) / PI;
    // Look straight at the middle from close by, so all pixels are at the same place.
    let mut eye = Eye::looking(Vec3::new(0.0, 0.5, 0.0), Vec3::ZERO, 0.02);
    eye.up = Vec3::X;
    let passes = 64;
    let one = one(&gpu, passes);
    for (name, scene, wanted) in [("ball", &ball, from_ball), ("Sun", &sun, from_sun)] {
        for (method, settings) in [("plain", plain()), ("all", joined(true, true, true))] {
            let film = trace(&gpu, scene, eye, [32, 32], settings, passes);
            let radiance = mean(&film) / one;
            let off = radiance / wanted - 1.0;
            println!(
                "{name}, {method}: {radiance:.5}, off by {:.3}%",
                100.0 * off
            );
            assert!(
                off.abs() < 0.004,
                "{name}, {method}: {radiance} not {wanted}"
            );
        }
    }
}

/// Fresnel's formulas, from the angle in front of a surface: the reflected part.
fn fresnel(cosine: f64, front: f64, behind: f64) -> f64 {
    let sine = (1.0 - cosine * cosine).sqrt() * front / behind;
    if sine >= 1.0 {
        return 1.0;
    }
    let inner = (1.0 - sine * sine).sqrt();
    let across = (front * cosine - behind * inner) / (front * cosine + behind * inner);
    let along = (front * inner - behind * cosine) / (front * inner + behind * cosine);
    0.5 * (across * across + along * along)
}

/// Looking at a glass block that swallows what goes in, a sky with a radiance of one appears as
/// bright as the reflected part. Looking out of the glass, it appears `n² (1 - R)` bright below
/// the critical angle and black beyond it.
#[test]
fn glass_reflects_what_fresnel_says_and_all_beyond_the_critical_angle() {
    let gpu = gpu();
    let passes = 32;
    let one = one(&gpu, passes);
    let glass = Glass::Ideal;
    let index = glass.index(550.0);
    let block = |tint| Scene {
        things: vec![Thing::new(
            Shape::block(Vec3::new(50.0, 10.0, 50.0)),
            Matter::Glass {
                glass,
                tint: [tint; 3],
                depth: 0.1,
                haze: Haze::NONE,
            },
            Vec3::new(0.0, -10.0, 0.0),
        )],
        sky: Sky::Even(1.0),
        ..Default::default()
    };
    let black = Scene {
        // Black below the eye and beside it, so that light comes in only from above.
        things: [block(1.0).things, vec![table(60.0, -0.5, matte([0.0; 3]))]].concat(),
        ..block(1.0)
    };
    let mut worst: f64 = 0.0;
    for degrees in [2.0_f64, 20.0, 35.0, 41.0, 42.5, 55.0, 70.0, 85.0] {
        let (sin, cos) = libm::sincos(degrees.to_radians());
        let way = Vec3::new(sin as f32, -cos as f32, 0.0);
        let look = |place: Vec3, way: Vec3| Eye {
            place,
            ahead: way,
            up: Vec3::Z,
            height: 1e-3,
        };
        let film = trace(
            &gpu,
            &block(0.0),
            look(-0.1 * way, way),
            [64, 64],
            plain(),
            passes,
        );
        let wanted = fresnel(cos, 1.0, index);
        let seen = mean(&film) / one;
        let up = Vec3::new(way.x, -way.y, 0.0);
        let film = trace(&gpu, &black, look(-0.1 * up, up), [64, 64], plain(), passes);
        let wanted_inside = index * index * (1.0 - fresnel(cos, index, 1.0));
        let seen_inside = mean(&film) / one;
        println!(
            "{degrees:4}°: reflects {seen:.4} (Fresnel {wanted:.4}), \
             from inside {seen_inside:.4} ({wanted_inside:.4})"
        );
        worst = worst
            .max((seen - wanted).abs())
            .max((seen_inside - wanted_inside).abs() / 2.0);
    }
    assert!(worst < 0.006, "{worst}");
}

/// A thin beam of one colour goes into water at an angle and lights a spot on the floor, where
/// Snell's law puts it.
#[test]
fn a_beam_in_water_goes_where_snell_says() {
    let gpu = gpu();
    let depth = 1.0;
    for (degrees, line) in [(30.0_f64, 450.0), (55.0, 550.0), (75.0, 650.0)] {
        let (sin, cos) = libm::sincos(degrees.to_radians());
        let way = Vec3::new(0.6 * sin as f32, -cos as f32, 0.8 * sin as f32);
        let scene = Scene {
            things: vec![
                Thing::new(
                    Shape::block(Vec3::new(4.0, 1.0, 4.0)),
                    clear(Glass::Water),
                    Vec3::new(0.0, -1.0, 0.0),
                ),
                table(3.0, -depth as f32, matte([0.8; 3])),
                Thing::new(
                    Shape::Disc(0.01, 0.0),
                    lamp(Colours::Line(line), 1e6, 0.1),
                    -0.5 * way,
                )
                .turned(facing(way)),
            ],
            ..Default::default()
        };
        // From inside the water, straight down.
        let eye = Eye {
            place: Vec3::new(0.0, -0.01, 0.0),
            ahead: Vec3::NEG_Y,
            up: Vec3::NEG_Z,
            height: 2.0,
        };
        let size = 128;
        let film = trace(
            &gpu,
            &scene,
            eye,
            [size, size],
            joined(true, false, false),
            32,
        );
        let half = libm::tan(1.0) * (depth - 0.01);
        // The rest of the floor gets a little light from the spot.
        let brightest = film.iter().map(|xyz| xyz[1]).fold(0.0, f32::max);
        let mut sum = DVec3::ZERO;
        for (index, xyz) in film.iter().enumerate() {
            if xyz[1] < 0.1 * brightest {
                continue;
            }
            let at = |i: usize| ((i as f64 + 0.5) / f64::from(size) * 2.0 - 1.0) * half;
            let (x, z) = (at(index % size as usize), at(index / size as usize));
            sum += DVec3::new(x, z, 1.0) * f64::from(xyz[1]);
        }
        let place = sum.truncate() / sum.z;
        let inner = sin / Glass::Water.index(f64::from(line));
        let wanted = depth * inner / (1.0 - inner * inner).sqrt();
        println!(
            "{degrees}° at {line} nm: {:.4} m from the way in, Snell {wanted:.4} m",
            place.length()
        );
        assert!((place.length() - wanted).abs() < 0.004, "{place}");
        assert!((place.normalize() - glam::DVec2::new(0.6, 0.8)).length() < 0.01);
    }
}

/// Sunlight goes through a hole in a screen onto a ball of water behind it, and the light that
/// comes back draws a bow on the screen, as in the experiment of Descartes. Its edge is at the
/// angle of the ray that turns the least.
#[test]
fn a_drop_of_water_throws_a_bow_at_the_right_angle() {
    let gpu = gpu();
    let distance = 60.0_f32;
    for line in [450.0_f32, 650.0] {
        let scene = Scene {
            things: vec![
                Thing::new(Shape::Ball(0.5), clear(Glass::Water), Vec3::ZERO),
                Thing::new(
                    Shape::Disc(80.0, 0.6),
                    matte([0.9; 3]),
                    Vec3::new(0.0, 0.0, distance),
                )
                .turned(facing(Vec3::NEG_Z)),
            ],
            sun: Some(Sun {
                toward: Vec3::Z,
                colours: Colours::Line(line),
                strength: 1e4,
                radius: 0.05,
            }),
            ..Default::default()
        };
        let eye = Eye {
            place: Vec3::new(0.0, 2.0, 0.0),
            ahead: Vec3::Z,
            up: Vec3::Y,
            height: 1.7,
        };
        let size = 256_u32;
        let film = trace(
            &gpu,
            &scene,
            eye,
            [size, size],
            joined(true, false, false),
            48,
        );
        // Light over the angle at the drop between the way back to the Sun and the way out.
        let mut light = vec![(0.0, 0.0); 240];
        for (index, xyz) in film.iter().enumerate() {
            let at = |i: usize| (i as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let at = Vec2::new(at(index % size as usize), -at(index / size as usize));
            let way = eye.direction(at, 1.0);
            let place = eye.place.as_dvec3() + way * f64::from(distance) / way.z;
            let angle = libm::atan2(libm::hypot(place.x, place.y), place.z).to_degrees();
            if let Some(ring) = light.get_mut((angle * 5.0) as usize) {
                ring.0 += f64::from(xyz[1]);
                ring.1 += 1.0;
            }
        }
        let bright = |ring: usize| light[ring].0 / f64::max(light[ring].1, 1.0);
        let best = (150..230)
            .max_by(|a, b| bright(*a).total_cmp(&bright(*b)))
            .expect("rings");
        let seen = (best as f64 + 0.5) / 5.0;
        let wanted = bow(Glass::Water.index(f64::from(line)), 1).to_degrees();
        println!("{line} nm: brightest at {seen:.1}°, Descartes {wanted:.2}°");
        assert!((seen - wanted).abs() < 0.4, "{seen} not {wanted}");
        // Outside of the first bow it is dark.
        assert!(bright(best + 10) < 0.1 * bright(best));
    }
    // The lamp isn't narrower than this.
    const { assert!(LINE_WIDTH < 20.0) };
}

/// Haze lets `exp(-scatter × depth)` of the light through, and coloured glass its tint.
#[test]
fn haze_and_coloured_glass_dim_light_as_much_as_they_should() {
    let gpu = gpu();
    let passes = 64;
    let one = one(&gpu, passes);
    let eye = Eye::looking(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 0.02);
    let lit = |matter| Scene {
        things: vec![
            Thing::new(Shape::block(Vec3::new(1.0, 1.0, 0.75)), matter, Vec3::ZERO),
            Thing::new(
                Shape::Sheet([0.2, 0.2]),
                lamp(Colours::Even, 1.0, 5.0),
                Vec3::new(0.0, 0.0, -2.0),
            ),
        ],
        ..Default::default()
    };
    let through = |matter| {
        // A narrow beam, so that almost nothing scattered comes back into the eye.
        mean(&trace(&gpu, &lit(matter), eye, [64, 64], plain(), passes)) / one
    };
    let seen = through(haze(0.8, Toward::Ahead(0.0)));
    let wanted = libm::exp(-0.8 * 1.5);
    println!("haze lets {seen:.4} through, not scattered {wanted:.4}");
    assert!((seen - wanted).abs() < 0.004);

    let seen = through(Matter::Glass {
        glass: Glass::Ideal,
        tint: [0.5; 3],
        depth: 0.75,
        haze: Haze::NONE,
    });
    let reflected = fresnel(1.0, 1.0, 1.5);
    // Light also goes back and forth between the two sides.
    let wanted = (1.0 - reflected) * (1.0 - reflected) * 0.25
        / (1.0 - (reflected * 0.25) * (reflected * 0.25));
    println!("glass lets {seen:.4} through, not {wanted:.4}");
    assert!((seen - wanted).abs() < 0.003);
}

/// Mean brightness of square parts of a film.
fn parts(film: &Film, width: usize, side: usize) -> Vec<f64> {
    let columns = width / side;
    let mut sums = vec![0.0; columns * (film.len() / width / side)];
    for (index, xyz) in film.iter().enumerate() {
        let part = index / width / side * columns + index % width / side;
        sums[part] += f64::from(xyz[1]) / (side * side) as f64;
    }
    sums
}

/// A room with everything in it, and lamps large enough for the plain way to find.
fn mixed_room() -> (Scene, Eye) {
    let mut preset = PresetId::Room.build();
    let scene = &mut preset.scene;
    for thing in &mut scene.things {
        if let Matter::Lamp(lamp) = &mut thing.matter {
            thing.shape = Shape::Sheet([0.7, 0.7]);
            lamp.radiance = 4.0;
        }
    }
    scene.things.extend([
        Thing::new(
            Shape::Ball(0.25),
            Matter::Metal {
                metal: Metal::Gold,
                roughness: 0.3,
            },
            Vec3::new(0.3, 0.25, 1.0),
        ),
        Thing::new(
            Shape::Ball(0.35),
            haze(2.0, Toward::Ahead(0.5)),
            Vec3::new(-0.6, 1.9, 0.3),
        ),
        Thing::new(
            Shape::block(Vec3::new(0.3, 0.2, 0.25)),
            Matter::Glass {
                glass: Glass::Water,
                tint: [0.3, 0.7, 0.9],
                depth: 0.4,
                haze: Haze {
                    scatter: 1.0,
                    toward: Toward::Ahead(0.6),
                },
            },
            Vec3::new(-0.7, 0.2, 0.8),
        ),
    ]);
    (preset.scene.clone(), preset.eye())
}

/// All ways to join paths must give the light that the plain way gives. A few runs with other
/// random numbers tell how far chance can move each part of the picture.
#[test]
fn every_way_to_join_paths_gives_the_same_light() {
    const RUNS: usize = 5;
    let gpu = gpu();
    let (scene, eye) = mixed_room();
    let runs = |settings: TraceSettings| -> (Vec<f64>, Vec<f64>) {
        let films: Vec<Vec<f64>> = (0..RUNS as u32)
            .map(|seed| {
                let settings = TraceSettings { seed, ..settings };
                parts(&trace(&gpu, &scene, eye, [64, 64], settings, 32), 64, 16)
            })
            .collect();
        (0..films[0].len())
            .map(|part| {
                let mean = films.iter().map(|film| film[part]).sum::<f64>() / RUNS as f64;
                let square: f64 = films
                    .iter()
                    .map(|film| (film[part] - mean) * (film[part] - mean))
                    .sum();
                (mean, square / ((RUNS - 1) * RUNS) as f64)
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
        let square: f64 = (0..light.len())
            .map(|i| (light[i] - right[i]) * (light[i] - right[i]) / (spread[i] + right_spread[i]))
            .sum();
        let spreads = (square / light.len() as f64).sqrt();
        println!(
            "{name}: {:+.2}% light, parts are off by {spreads:.2} times their spread",
            100.0 * off
        );
        assert!(off.abs() < 0.008, "{name}: {off}");
        assert!(spreads < 2.0, "{name}: {spreads}");
    }
}

/// Four times the passes must halve the error, for the plain way and for the fast one.
#[test]
fn the_error_shrinks_with_the_root_of_the_passes() {
    let gpu = gpu();
    let (scene, eye) = mixed_room();
    for (name, settings) in [("plain", plain()), ("all", joined(true, true, true))] {
        // Two runs with the same passes differ by √2 times the error of one.
        let error = |passes: u32| {
            let films = [1, 2].map(|seed| {
                let settings = TraceSettings { seed, ..settings };
                trace(&gpu, &scene, eye, [96, 96], settings, passes)
            });
            let square: f64 = films[0]
                .iter()
                .zip(&films[1])
                .map(|(a, b)| f64::from(a[1] - b[1]) * f64::from(a[1] - b[1]))
                .sum();
            (0.5 * square / films[0].len() as f64).sqrt()
        };
        let errors = [4, 16, 64].map(error);
        let slope = libm::log2(errors[2] / errors[0]) / 4.0;
        println!("{name}: errors {errors:.4?} after 4, 16 and 64 passes, slope {slope:.3}");
        assert!((slope + 0.5).abs() < 0.12, "{name}: {slope}");
    }
}

/// Einstein's ring: a lamp right behind a mass looks like a ring with the radius
/// `√(2 r D₂ / (D₁ (D₁ + D₂)))`. The next term of the bending, `15π/16 (r/b)²`, makes it a
/// little larger.
#[test]
fn a_mass_bends_light_as_einstein_says() {
    let gpu = gpu();
    let (ahead, behind) = (10.0_f64, 14.0_f64);
    for radius in [0.0005_f64, 0.002, 0.008] {
        let scene = Scene {
            things: vec![Thing::new(
                Shape::Ball((0.002 * behind) as f32),
                lamp(Colours::Even, 1.0, 90.0),
                Vec3::new(0.0, 0.0, -behind as f32),
            )],
            mass: Some(Mass {
                place: Vec3::ZERO,
                radius: radius as f32,
            }),
            ..Default::default()
        };
        let simple = (2.0 * radius * behind / (ahead * (ahead + behind))).sqrt();
        // The bending angle a(b) must close the triangle: b/D₁ + b/D₂ = a(b), for small angles.
        let mut b = simple * ahead;
        for _ in 0..50 {
            let bent = 2.0 * radius / b + 15.0 * PI / 16.0 * (radius / b) * (radius / b);
            b = 0.5 * (b + bent / (1.0 / ahead + 1.0 / behind));
        }
        let better = b / ahead;
        let height = 3.0 * simple;
        let eye = Eye::looking(Vec3::new(0.0, 0.0, ahead as f32), Vec3::ZERO, height as f32);
        let size = 192_u32;
        let film = trace(&gpu, &scene, eye, [size, size], plain(), 8);
        let (mut sum, mut weight) = (0.0, 0.0);
        for (index, xyz) in film.iter().enumerate() {
            let at = |i: usize| (i as f64 + 0.5) / f64::from(size) * 2.0 - 1.0;
            let (x, y) = (at(index % size as usize), at(index / size as usize));
            let angle = libm::atan(libm::tan(0.5 * height) * libm::hypot(x, y));
            // Each ring has as many pixels as it is long.
            sum += f64::from(xyz[1]);
            weight += f64::from(xyz[1]) / angle;
        }
        let seen = sum / weight;
        println!(
            "r = {radius}: ring {:.3} mrad, Einstein {:.3}, with the next term {:.3}",
            1e3 * seen,
            1e3 * simple,
            1e3 * better
        );
        assert!((seen / better - 1.0).abs() < 0.004, "{seen} not {better}");
    }
}

/// The shader finds the same first thing as the exact functions in `f64`, in every scene.
#[test]
fn the_shader_meets_the_same_things_as_the_exact_functions() {
    let gpu = gpu();
    let size = [96_u32, 54];
    let aspect = size[0] as f32 / size[1] as f32;
    for id in PresetId::ALL {
        let mut preset = id.build();
        if preset.scene.mass.is_some() {
            continue;
        }
        // Paths can stop in fog.
        preset.scene.air = Haze::NONE;
        let clear = |thing: &Thing| !matches!(thing.matter, Matter::Cloud(_));
        preset.scene.things.retain(clear);
        let mut tracer = Tracer::new(&gpu, size[0], size[1], 64).expect("fits the limits");
        tracer.set_scene(&preset.scene).expect("can be drawn");
        tracer.set_eye(preset.eye());
        tracer.set_settings(plain());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(&gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        let things = tracer.read_things(&gpu).expect("reads the film");
        let (mut same, mut asked) = (0, 0);
        for (index, thing) in things.iter().enumerate() {
            let (x, y) = (index as u32 % size[0], index as u32 / size[0]);
            let meets = |dx: f32, dy: f32| {
                let at = Vec2::new(
                    (x as f32 + dx) / size[0] as f32 * 2.0 - 1.0,
                    1.0 - (y as f32 + dy) / size[1] as f32 * 2.0,
                );
                let way = preset.eye().direction(at, aspect);
                let met = preset.scene.pick(preset.eye().place.as_dvec3(), way);
                met.map(|met| met.thing)
            };
            // The ray is somewhere in the pixel, so ask only where its corners agree. Something thin can still
            // stand between them.
            let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
            let [first, others @ ..] = corners.map(|(dx, dy)| meets(dx, dy));
            if others.iter().all(|other| *other == first) {
                let mut inside =
                    (0..400).map(|at| ((at % 20) as f32 / 19.0, (at / 20) as f32 / 19.0));
                asked += 1;
                same +=
                    u32::from(*thing == first || inside.any(|(dx, dy)| meets(dx, dy) == *thing));
            }
        }
        println!("{}: {same} of {asked} pixels agree", id.slug());
        assert!(asked > 3000 && same == asked, "{}", id.slug());
    }
}

#[test]
fn the_same_seed_gives_the_same_picture() {
    let gpu = gpu();
    let (scene, eye) = mixed_room();
    for settings in [plain(), joined(true, true, true)] {
        let run = |seed| {
            let settings = TraceSettings { seed, ..settings };
            trace(&gpu, &scene, eye, [64, 64], settings, 6)
        };
        let first = run(3);
        assert!(first == run(3), "two runs differ");
        assert!(first != run(4), "the seed changes nothing");
    }
}

/// Another seed is other noise in the same picture. The stars are part of the scene, so they stay.
#[test]
fn another_seed_does_not_move_the_stars() {
    let gpu = gpu();
    let night = Scene {
        sky: Sky::Stars(0.05),
        ..Default::default()
    };
    let eye = Eye::looking(Vec3::Z, Vec3::ZERO, 0.15);
    let film = |seed, passes| {
        let settings = TraceSettings { seed, ..plain() };
        trace(&gpu, &night, eye, [64, 64], settings, passes)
    };
    // One bright star can make half of the noise, so this takes several pairs.
    let apart = |passes| {
        let square: f64 = (0..6)
            .map(|pair| {
                let (one, other) = (film(2 * pair + 1, passes), film(2 * pair + 2, passes));
                let light = mean(&one) * one.len() as f64;
                one.iter()
                    .zip(&other)
                    .map(|(a, b)| f64::from(a[1] - b[1]) * f64::from(a[1] - b[1]))
                    .sum::<f64>()
                    * one.len() as f64
                    / (light * light)
            })
            .sum();
        (square / 6.0).sqrt()
    };
    // Noise goes away with the root of the passes. Other stars would not.
    let (few, many) = (apart(16), apart(256));
    let slope = libm::log2(many / few) / 4.0;
    println!("two seeds differ by {few:.2} after 16 passes, {many:.2} after 256, slope {slope:.3}");
    assert!((slope + 0.5).abs() < 0.12, "{slope}");
}

/// A pass can be cut into pieces of any size, so that a slow graphics card isn't kept busy.
#[test]
fn the_size_of_the_pieces_does_not_change_the_picture() {
    let gpu = gpu();
    let (scene, eye) = mixed_room();
    for settings in [plain(), joined(true, true, true)] {
        let run = |paths| {
            let mut tracer = Tracer::new(&gpu, 60, 44, 1 << 12).expect("fits the limits");
            tracer.set_scene(&scene).expect("can be drawn");
            tracer.set_eye(eye);
            tracer.set_settings(settings);
            let mut pieces = 0;
            while tracer.passes() < 2 {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let slice = tracer.encode_slice(&gpu, &mut encoder, paths);
                gpu.queue.submit(Some(encoder.finish()));
                assert!(slice.paths <= paths.max(64), "{slice:?} for {paths} paths");
                assert_eq!(slice.whole, tracer.is_whole());
                pieces += 1;
            }
            (tracer.read(&gpu).expect("reads the film"), pieces)
        };
        let (whole, few) = run(u32::MAX);
        for paths in [1, 700, 1 << 11] {
            let (cut, many) = run(paths);
            assert!(
                many > few,
                "{many} pieces for {paths} paths, not more than {few}"
            );
            assert!(cut == whole, "pieces of {paths} paths change the picture");
        }
        println!("{few} pieces or many: the same picture");
    }
}

/// A film that was smaller for a while, with fewer paths from the lamps, shows what a new one
/// does.
#[test]
fn a_film_that_changed_its_size_forgets_the_old_picture() {
    let gpu = gpu();
    let (scene, eye) = mixed_room();
    let picture = |tracer: &mut Tracer| {
        for _ in 0..2 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            tracer.encode(&gpu, &mut encoder);
            gpu.queue.submit(Some(encoder.finish()));
        }
        tracer.read(&gpu).expect("reads the film")
    };
    let start = |[width, height, paths]: [u32; 3]| {
        let mut tracer = Tracer::new(&gpu, width, height, paths).expect("fits the limits");
        tracer.set_scene(&scene).expect("a scene that can be drawn");
        tracer.set_eye(eye);
        tracer
    };
    let sizes = [
        [64, 40, 4096],
        [24, 16, 700],
        [96, 48, 1024],
        [64, 40, 8192],
    ];
    let mut changing = start(sizes[0]);
    for size in sizes {
        let [width, height, paths] = size;
        changing
            .resize(&gpu, width, height, paths)
            .expect("fits the limits");
        let same = picture(&mut changing) == picture(&mut start(size));
        assert!(same, "{size:?}");
    }
}
