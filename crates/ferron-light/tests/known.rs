//! The exact tracer against formulas.

use std::f32::consts::PI;

use ferron_gpu::GpuContext;
use ferron_light::{
    Bands, Eye, Matter, Mesh, Metal, Picture, Pictures, Reference, Sky, Stage, Sun, Way, World,
    daylight,
};
use glam::{Affine3A, Quat, Vec2, Vec3};

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// The mean of a picture, and its largest and smallest band.
struct Seen {
    mean: Bands,
    pixels: Vec<Bands>,
}

fn look(world: &mut World, size: [u32; 2], eye: Eye, passes: u32) -> Seen {
    look_with(&gpu(), Way::Tree, world, size, eye, passes)
}

fn look_with(
    gpu: &GpuContext,
    way: Way,
    world: &mut World,
    size: [u32; 2],
    eye: Eye,
    passes: u32,
) -> Seen {
    let stage = Stage::new(gpu, world, way).expect("the world is fine");
    let mut picture = Reference::new(gpu, &stage, size, eye, 1).expect("it fits");
    picture.run(gpu, &stage, passes).expect("the device works");
    let pixels = picture.read(gpu).expect("the device works");
    let mut mean = Bands::NONE;
    for pixel in &pixels {
        mean += *pixel * (1.0 / pixels.len() as f32);
    }
    Seen { mean, pixels }
}

fn at(x: f32, y: f32, z: f32) -> Affine3A {
    Affine3A::from_translation(Vec3::new(x, y, z))
}

/// Something that reflects everything can't be seen under a sky that is the same everywhere.
#[test]
fn white_things_vanish_in_front_of_a_white_sky() {
    let sheet = Matter {
        thin: true,
        colour: Bands([0.6; 4]),
        through: Bands([0.4; 4]),
        ..Matter::matte(Bands::ALL)
    };
    let mirror = |rough| Matter {
        colour: Bands::ALL,
        ..Matter::metal(Metal::Silver, rough)
    };
    let cases = [
        ("matte", Matter::matte(Bands::ALL), 0.002),
        (
            "clay",
            Matter {
                grain: 1.0,
                ..Matter::matte(Bands::ALL)
            },
            0.01,
        ),
        ("mirror", mirror(0.0), 0.002),
        ("metal, rather smooth", mirror(0.2), 0.02),
        ("metal, rough", mirror(0.6), 0.03),
        ("metal, very rough", mirror(1.0), 0.03),
        ("paint, smooth", Matter::glossy(Bands::ALL, 0.0), 0.01),
        (
            "paint, rather smooth",
            Matter::glossy(Bands::ALL, 0.3),
            0.02,
        ),
        ("paint, rough", Matter::glossy(Bands::ALL, 0.9), 0.02),
        ("glass", Matter::glass(), 0.01),
        ("sheet", sheet, 0.005),
        (
            "pane",
            Matter {
                thin: true,
                ..Matter::glass()
            },
            0.002,
        ),
    ];
    std::thread::scope(|scope| {
        for (name, matter, off) in cases {
            scope.spawn(move || {
                let mut world = World::new();
                world
                    .add(Mesh::ball(1.0, 96), matter, Affine3A::IDENTITY)
                    .expect("a ball is fine");
                world.set_sky(Sky::even(Bands::ALL));
                let eye = Eye {
                    fov: 0.45,
                    ..Eye::towards(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
                };
                let seen = look(&mut world, [32, 32], eye, 128);
                println!("{name}: {:?}", seen.mean);
                for band in seen.mean.0 {
                    assert!((band - 1.0).abs() < off, "{name}: {:?}", seen.mean);
                }
            });
        }
    });
}

/// Rays from a very large triangle must not meet it again, although they know less well where it is.
/// Each time they do, grey ground gets darker.
fn grey_ground_is_grey(gpu: &GpuContext) {
    for (size, turn) in [(20.0, 0.0), (2_000.0, 0.0), (20_000.0, 0.4)] {
        let mut world = World::new();
        world
            .add(
                Mesh::floor(Vec2::splat(size), 1.0),
                Matter::matte(Bands([0.5; 4])),
                Affine3A::from_rotation_x(turn),
            )
            .expect("a floor is fine");
        world.set_sky(Sky::even(Bands::ALL));
        let eye = Eye::towards(Vec3::new(3.0, 1.7, 0.0), Vec3::new(2.0, 0.0, -1.0));
        for way in [Way::Tree, Way::best(gpu)] {
            let seen = look_with(gpu, way, &mut world, [32, 32], eye, 32);
            println!("{way:?}, {size} m, turned by {turn}: {:?}", seen.mean);
            for band in seen.mean.0 {
                assert!(
                    (band - 0.5).abs() < 0.001,
                    "{way:?}, {size} m: {:?}",
                    seen.mean
                );
            }
        }
    }
}

#[test]
fn grey_ground_is_grey_however_large_it_is() {
    if ferron_gpu::on_lavapipe_alone("grey_ground_is_grey_however_large_it_is") {
        let gpu = GpuContext::new_headless_with_rays().expect("lavapipe has ray queries");
        grey_ground_is_grey(&gpu);
    }
}

/// The hardware of a card is less exact than lavapipe.
#[test]
#[ignore = "needs a graphics card with ray tracing hardware: make card-test"]
fn grey_ground_is_grey_on_a_card() {
    let gpu = GpuContext::new_headless_with_rays().expect("the card has ray queries");
    println!("{}", gpu.adapter_info.name);
    grey_ground_is_grey(&gpu);
}

/// How brightly a lamp lights a floor under it, compared with the integral over its area.
#[test]
fn a_lamp_lights_a_floor_as_the_formula_says() {
    for beam in [0.0, 30.0] {
        let mut world = World::new();
        let half = 0.5;
        let warm = Bands::of_heat(2700.0);
        let lamp = Matter::beaming(warm, 1000.0, 4.0 * half * half, beam);
        world
            .add(
                Mesh::floor(Vec2::splat(20.0), 1.0),
                Matter::matte(Bands([0.5; 4])),
                Affine3A::IDENTITY,
            )
            .expect("a floor is fine");
        world
            .add(
                Mesh::floor(Vec2::splat(2.0 * half), 1.0),
                lamp,
                Affine3A::from_rotation_translation(
                    Quat::from_rotation_x(PI),
                    Vec3::new(0.0, 2.0, 0.0),
                ),
            )
            .expect("a lamp is fine");
        // The lamp is out of the picture, and the floor is seen from the side.
        for x in [0.0_f32, 1.5] {
            let eye = Eye {
                fov: 0.01,
                ..Eye::towards(Vec3::new(x, 1.0, 3.0), Vec3::new(x, 0.0, 0.0))
            };
            let seen = look(&mut world, [16, 16], eye, 512);
            // Light on the floor by adding up small parts of the lamp.
            let steps = 200;
            let mut sum = 0.0_f64;
            for i in 0..steps * steps {
                let part = |i: i32| (i as f32 + 0.5) / steps as f32 * 2.0 * half - half;
                let to = Vec3::new(part(i % steps) - x, 2.0, part(i / steps));
                let cosine = to.normalize().y;
                let luminance = 1000.0 * (beam + 2.0) / (2.0 * PI * 4.0 * half * half);
                let glow = luminance * libm::powf(cosine, beam);
                sum += f64::from(glow * cosine * cosine / to.length_squared());
            }
            let area = f64::from(4.0 * half * half) / f64::from(steps * steps);
            let want = (sum * area) as f32 * 0.5 / PI;
            let found = seen.mean.luminance();
            println!("beam {beam}, {x} m beside: {found} instead of {want} cd/m²");
            assert!(
                (found / want - 1.0).abs() < 0.01,
                "{found} instead of {want}"
            );
        }
    }
}

/// In a closed box whose walls all shine and reflect, every ray is as bright as the sum of a series.
#[test]
fn a_small_lamp_lights_what_is_close_to_it() {
    // Around a ball, light gets weaker with the square of the distance from its middle.
    let radius = 0.05;
    for far in [0.1, 0.4, 2.0] {
        let mut world = World::new();
        // Far from the origin of the world, where numbers are less exact.
        let floor = Affine3A::from_translation(Vec3::new(3.0, 2.7, -5.0));
        world
            .add(
                Mesh::block(Vec3::new(0.2, 0.02, 0.2), 1.0),
                Matter::matte(Bands([0.5; 4])),
                floor * Affine3A::from_translation(Vec3::new(0.0, -0.01, 0.0)),
            )
            .expect("a block is fine");
        let mesh = Mesh::ball(radius, 96);
        let area = mesh.area();
        world
            .add(
                mesh,
                Matter::lamp(Bands::ALL, 800.0, area),
                floor * Affine3A::from_translation(Vec3::new(0.0, far, 0.0)),
            )
            .expect("a ball is fine");
        let eye = Eye {
            fov: 0.002 / far,
            ..Eye::towards(
                Vec3::new(3.0 + far, 2.7 + 0.2 * far, -5.0),
                Vec3::new(3.0, 2.7, -5.0),
            )
        };
        let seen = look(&mut world, [16, 16], eye, 256);
        let right = 800.0 / (4.0 * PI * far * far) * 0.5 / PI;
        println!("{far} m: {:?} for {right}", seen.mean);
        for band in seen.mean.0 {
            assert!(
                (band / right - 1.0).abs() < 0.02,
                "{far} m: {band} for {right}"
            );
        }
    }
}

#[test]
fn light_adds_up_in_a_closed_box() {
    let mut world = World::new();
    let walls = Matter {
        glow: Bands([1.0, 2.0, 3.0, 4.0]),
        ..Matter::matte(Bands([0.8, 0.5, 0.2, 0.0]))
    };
    world
        .add(
            Mesh::block(Vec3::new(4.0, 3.0, 5.0), 1.0).inside_out(),
            walls,
            Affine3A::IDENTITY,
        )
        .expect("a box is fine");
    let eye = Eye::towards(Vec3::ZERO, Vec3::new(1.0, 0.2, 0.3));
    let seen = look(&mut world, [32, 32], eye, 256);
    println!("{:?}", seen.mean);
    for (found, want) in seen.mean.0.iter().zip([5.0, 4.0, 3.75, 4.0]) {
        assert!((found / want - 1.0).abs() < 0.01, "{:?}", seen.mean);
    }
}

/// The Sun and the sky give a white floor the light that they are said to have.
#[test]
fn the_sun_lights_a_floor() {
    let mut world = World::new();
    world
        .add(
            Mesh::floor(Vec2::splat(20.0), 1.0),
            Matter::matte(Bands([0.4; 4])),
            Affine3A::IDENTITY,
        )
        .expect("a floor is fine");
    let mut sky = Sky::even(Bands::of_light(daylight) * 5000.0);
    let sun = 80_000.0;
    sky.sun = Some(Sun {
        towards: Vec3::new(0.0, 0.8, 0.6),
        light: Bands::of_heat(5800.0) * sun,
        radius: 0.00465,
    });
    world.set_sky(sky);
    let eye = Eye {
        fov: 0.2,
        ..Eye::towards(Vec3::new(0.0, 3.0, 0.1), Vec3::ZERO)
    };
    let seen = look(&mut world, [16, 16], eye, 512);
    let want = (0.8 * sun + PI * 5000.0) * 0.4 / PI;
    let found = seen.mean.luminance();
    println!("{found} instead of {want} cd/m²");
    assert!((found / want - 1.0).abs() < 0.005);
}

/// Corners tint the material, evenly in between.
#[test]
fn corners_have_colours() {
    let mut world = World::new();
    let mut floor = Mesh::floor(Vec2::splat(2.0), 1.0);
    let colours = [[0.1, 0.4, 0.9, 1.0], [0.5, 0.2, 0.3, 0.0]].map(Bands);
    floor.colours = floor
        .points
        .iter()
        .map(|p| colours[usize::from(p.x > 0.0)])
        .collect();
    world
        .add(floor, Matter::matte(Bands([0.5; 4])), Affine3A::IDENTITY)
        .expect("a floor is fine");
    world.set_sky(Sky::even(Bands::ALL));
    for (x, share) in [(-0.95, 0.025), (0.0, 0.5), (0.5, 0.75)] {
        let eye = Eye {
            fov: 0.01,
            ..Eye::towards(Vec3::new(x, 3.0, 0.001), Vec3::new(x, 0.0, 0.0))
        };
        let seen = look(&mut world, [8, 8], eye, 64).mean;
        for band in 0..4 {
            let [a, b] = colours.map(|c| c.0[band]);
            let want = 0.5 * (a + (b - a) * share);
            println!("{x}, band {band}: {} instead of {want}", seen.0[band]);
            assert!((seen.0[band] - want).abs() < 0.004);
        }
    }
}

/// A black veil of which three tenths are there lets seven tenths of all light through: to the eye, and to a floor from
/// the Sun and the sky. A thing without a size, and one that is nowhere, change nothing.
#[test]
fn veils_are_partly_there() {
    let mut world = World::new();
    let picture = world
        .add_picture(Picture::from_fn([4, 4], |x, _| {
            [0, 0, 0, if x < 0.5 { 51 } else { 102 }]
        }))
        .expect("it is fine");
    let veil = Matter {
        sheer: Some(1.0),
        thin: true,
        pictures: Pictures {
            colour: Some(picture),
            ..Pictures::default()
        },
        ..Matter::matte(Bands::ALL)
    };
    let floor = Matter::matte(Bands([0.5; 4]));
    let size = Vec2::splat(200.0);
    world
        .add(Mesh::floor(size, 0.01), veil, at(0.0, 1.0, 0.0))
        .expect("a veil is fine");
    world
        .add(Mesh::floor(size, 1.0), floor, Affine3A::IDENTITY)
        .expect("a floor is fine");
    for place in [
        Affine3A::from_scale(Vec3::ZERO),
        Affine3A::from_translation(Vec3::splat(f32::NAN)),
    ] {
        world
            .add(Mesh::ball(50.0, 16), floor, place)
            .expect("a ball is fine");
    }
    let mut sky = Sky::even(Bands::ALL);
    sky.sun = Some(Sun {
        towards: Vec3::new(0.0, 0.8, 0.6),
        light: Bands([2.0; 4]),
        radius: 0.00465,
    });
    world.set_sky(sky);
    let eye = |to| Eye {
        fov: 0.1,
        ..Eye::towards(Vec3::new(0.0, 0.5, 0.0), to)
    };
    let up = look(&mut world, [32, 32], eye(Vec3::new(0.01, 1.0, -0.2)), 256)
        .mean
        .0[1];
    let down = look(&mut world, [32, 32], eye(Vec3::new(0.01, 0.0, 0.0)), 256)
        .mean
        .0[1];
    // Light that the floor sends up doesn't come back.
    let want = 0.7 * (PI + 0.8 * 2.0) * 0.5 / PI;
    println!("{up} instead of 0.7, {down} instead of {want}");
    assert!((up - 0.7).abs() < 0.005);
    assert!((down / want - 1.0).abs() < 0.01);
}

/// Light that goes straight through a block of coloured glass loses some at both sides and more
/// inside.
#[test]
fn coloured_glass_takes_light() {
    let mut world = World::new();
    let deep = Bands([2.0, 0.5, 0.1, 0.0]);
    let glass = Matter {
        deep,
        abbe: 0.0,
        bend: 1.5,
        ..Matter::glass()
    };
    world
        .add(
            Mesh::block(Vec3::new(4.0, 4.0, 0.5), 1.0),
            glass,
            at(0.0, 0.0, -2.0),
        )
        .expect("a block is fine");
    world.set_sky(Sky::even(Bands::ALL));
    // Only the way through: the sky in front is what a reflection shows.
    let eye = Eye {
        fov: 0.02,
        ..Eye::towards(Vec3::ZERO, Vec3::NEG_Z)
    };
    let seen = look(&mut world, [16, 16], eye, 400);
    let back = 0.04_f32;
    for (found, deep) in seen.mean.0.iter().zip(deep.0) {
        let inside = libm::expf(-deep * 0.5);
        // Back and forth between the two sides, as often as it happens.
        let through = (1.0 - back) * (1.0 - back) * inside / (1.0 - back * inside * back * inside);
        let mirrored = back
            + (1.0 - back) * (1.0 - back) * back * inside * inside
                / (1.0 - back * inside * back * inside);
        let want = through + mirrored;
        println!("{found} instead of {want}");
        assert!((found - want).abs() < 0.01);
    }
}

/// The ground below a metre of water under an even sky, from above the water and from inside it. The water
/// doesn't bend light, so that a formula says how much gets there and back.
#[test]
fn water_takes_light_on_its_way_to_the_ground_and_back() {
    let deep = Bands([2.0, 0.5, 0.1, 0.0]);
    let mut world = World::new();
    let water = Matter {
        deep,
        abbe: 0.0,
        bend: 1.0,
        ..Matter::water()
    };
    for (matter, thick, middle) in [
        (water, 2.0, -1.0),
        (Matter::matte(Bands([0.5; 4])), 0.2, -1.1),
    ] {
        world
            .add(
                Mesh::block(Vec3::new(400.0, thick, 400.0), 1.0),
                matter,
                at(0.0, middle, 0.0),
            )
            .expect("a block is fine");
    }
    world.set_sky(Sky::even(Bands::ALL));
    for (high, way) in [(1.0, 1.0), (-0.75, 0.25)] {
        let eye = Eye {
            fov: 0.02,
            ..Eye::towards(Vec3::Y * high, Vec3::new(0.0, -1.0, 0.001))
        };
        let seen = look(&mut world, [16, 16], eye, 400);
        for (found, deep) in seen.mean.0.iter().zip(deep.0) {
            // From all directions, each through its own length of water.
            let steps = 1000;
            let mut falls = 0.0;
            for i in 0..steps {
                let cosine = (i as f32 + 0.5) / steps as f32;
                falls += 2.0 * cosine * libm::expf(-deep / cosine) / steps as f32;
            }
            let want = 0.5 * falls * libm::expf(-deep * way);
            println!("{found} instead of {want}");
            assert!((found - want).abs() < 0.01 * want + 0.0005);
        }
    }
}

/// A mirror doubles a lamp, whether light finds it by chance or not.
#[test]
fn mirrors_show_what_is_behind_the_eye() {
    let mut world = World::new();
    world
        .add(
            Mesh::wall(Vec2::splat(4.0), 1.0),
            Matter {
                colour: Bands([0.9; 4]),
                ..Matter::metal(Metal::Silver, 0.0)
            },
            at(0.0, 0.0, -2.0),
        )
        .expect("a wall is fine");
    world
        .add(
            Mesh::wall(Vec2::splat(8.0), 1.0),
            Matter::glowing(Bands::ALL, 10.0),
            Affine3A::from_rotation_translation(
                Quat::from_rotation_y(PI),
                Vec3::new(0.0, 0.0, 3.0),
            ),
        )
        .expect("a lamp is fine");
    let eye = Eye {
        fov: 0.1,
        ..Eye::towards(Vec3::ZERO, Vec3::NEG_Z)
    };
    let seen = look(&mut world, [16, 16], eye, 4);
    println!("{:?}", seen.mean);
    assert!(seen.pixels.iter().all(|p| (p.0[1] - 9.0).abs() < 0.02));
}
