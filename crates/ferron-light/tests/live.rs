//! The live light compared with formulas and with the exact tracer.

use std::f64::consts::PI;

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::{Affine3A, Quat, Vec2, Vec3};
use ferron_light::{
    Bands, Effort, Eye, Haze, Live, Matter, Mesh, Metal, Reference, Sky, Stage, Thing, Way, World,
};

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Less work than for a game, for a processor that draws in place of a graphics card.
const EFFORT: Effort = Effort {
    photons: 1 << 16,
    coarse: 0.04,
    fine: 0.25,
    remember: 64,
    cells: 1 << 16,
    learned: 0.8,
};

/// The next picture: X, Y and Z of each pixel.
fn next(gpu: &GpuContext, live: &mut Live, stage: &Stage, eye: Eye) -> Vec<[f32; 4]> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let number = live.frames() as f32;
    let jitter = [number * 0.754_877_7, number * 0.569_840_3].map(|v| v - libm::floorf(v));
    live.encode(gpu, &mut encoder, stage, eye, jitter, 0.01)
        .expect("the stage is the same");
    gpu.queue.submit(Some(encoder.finish()));
    read_float_texture(gpu, live.light()).expect("the device works")
}

fn mean(light: &[[f32; 4]]) -> f64 {
    light.iter().map(|p| f64::from(p[1])).sum::<f64>() / light.len() as f64
}

/// In a closed box whose walls all shine and reflect, every ray is as bright as the sum of a series. That is also so
/// where its lower half is full of something that neither takes light nor bends it.
#[test]
fn light_adds_up_in_a_closed_box() {
    std::thread::scope(|scope| {
        for (part, is_wet) in [(0.2_f32, false), (0.5, false), (0.8, false), (0.5, true)] {
            scope.spawn(move || {
                let mut world = World::new();
                let walls = Matter {
                    glow: Bands::ALL,
                    ..Matter::matte(Bands([part; 4]))
                };
                world
                    .add(
                        Mesh::block(Vec3::new(4.0, 3.0, 5.0), 1.0).inside_out(),
                        walls,
                        Affine3A::IDENTITY,
                    )
                    .expect("a box is fine");
                if is_wet {
                    let water = Matter {
                        bend: 1.0,
                        deep: Bands::NONE,
                        ..Matter::water()
                    };
                    let half = Mesh::block(Vec3::new(4.2, 1.6, 5.2), 1.0);
                    let low = Affine3A::from_translation(Vec3::NEG_Y);
                    world.add(half, water, low).expect("it is fine");
                }
                let gpu = gpu();
                let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
                let mut live = Live::new(&gpu, &stage, [48, 48], EFFORT).expect("it fits");
                let up = if is_wet { -0.9 } else { 0.2 };
                let eye = Eye::towards(Vec3::ZERO, Vec3::new(1.0, up, 0.3));
                let mut sum = 0.0;
                for picture in 0..40 {
                    let light = next(&gpu, &mut live, &stage, eye);
                    if picture >= 16 {
                        sum += mean(&light) / 24.0;
                    }
                }
                let found = sum / f64::from(Bands::ALL.luminance());
                let want = f64::from(1.0 / (1.0 - part));
                println!("{part}, wet: {is_wet}: {found} instead of {want}");
                assert!((found / want - 1.0).abs() < 0.01, "{found} for {want}");
            });
        }
    });
}

/// The ground below a metre of water that doesn't bend light, under an even sky: from above the water, and
/// from inside it.
#[test]
fn water_takes_light_on_its_way_to_the_ground_and_back() {
    const DEEP: f64 = 0.5;
    let water = Matter {
        deep: Bands([DEEP as f32; 4]),
        abbe: 0.0,
        bend: 1.0,
        ..Matter::water()
    };
    let ground = Matter::matte(Bands([0.5; 4]));
    let mut world = World::new();
    for (matter, thick, middle) in [(water, 2.0, -1.0), (ground, 0.2, -1.1)] {
        let place = Affine3A::from_translation(Vec3::Y * middle);
        world
            .add(
                Mesh::block(Vec3::new(400.0, thick, 400.0), 1.0),
                matter,
                place,
            )
            .expect("a block is fine");
    }
    world.set_sky(Sky::even(Bands::ALL));
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    // From all directions, each through its own length of water.
    let steps = 1000;
    let falls: f64 = (0..steps)
        .map(|i| (f64::from(i) + 0.5) / f64::from(steps))
        .map(|cosine| 2.0 * cosine * libm::exp(-DEEP / cosine) / f64::from(steps))
        .sum();
    for (high, way) in [(1.0, 1.0), (-0.75, 0.25)] {
        let mut live = Live::new(&gpu, &stage, [48, 48], EFFORT).expect("it fits");
        let eye = Eye {
            fov: 0.1,
            ..Eye::towards(Vec3::Y * high, Vec3::new(0.0, -1.0, 0.001))
        };
        let mut sum = 0.0;
        for picture in 0..40 {
            let light = next(&gpu, &mut live, &stage, eye);
            if picture >= 16 {
                sum += mean(&light) / 24.0;
            }
        }
        let found = sum / f64::from(Bands::ALL.luminance());
        let want = 0.5 * falls * libm::exp(-DEEP * way);
        println!("{found} instead of {want}");
        assert!((found / want - 1.0).abs() < 0.01, "{found} for {want}");
    }
}

#[path = "../examples/compare/rooms.rs"]
#[expect(dead_code, reason = "the example needs more rooms than the tests")]
mod rooms;
use rooms::small as room;

const SIZE: [u32; 2] = [64, 48];
const TILE: usize = 8;

/// The mean luminance of squares of pixels. A glint that is smaller than a pixel is as bright as it happens
/// to hit the pixel, so no pixel counts for more than this.
fn tiles(light: &[f64]) -> Vec<f64> {
    const MOST: f64 = 200.0;
    let width = SIZE[0] as usize;
    (0..light.len() / (TILE * TILE))
        .map(|tile| {
            let (x, y) = (tile % (width / TILE) * TILE, tile / (width / TILE) * TILE);
            let sum: f64 = (0..TILE * TILE)
                .map(|i| light[(y + i / TILE) * width + x + i % TILE].min(MOST))
                .sum();
            sum / (TILE * TILE) as f64
        })
        .collect()
}

/// The exact light in the room, a number for each tile. The tracer needs so many passes for it that a
/// graphics card has to make it: `FERRON_BLESS=1 cargo test --release -p ferron-light --test live room`.
fn exact_room() -> Vec<f64> {
    const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/room.txt");
    if std::env::var_os("FERRON_BLESS").is_some() {
        let (mut world, _, eye) = room();
        let gpu = GpuContext::new_headless(false).expect("there is a graphics card");
        let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
        let mut exact = Reference::new(&gpu, &stage, SIZE, eye, 1).expect("it fits");
        for _ in 0..200 {
            exact.run(&gpu, &stage, 512).expect("the device works");
        }
        let exact = exact.read(&gpu).expect("the device works");
        let exact: Vec<f64> = exact.iter().map(|l| f64::from(l.luminance())).collect();
        let lines: Vec<String> = tiles(&exact).iter().map(|v| format!("{v:.4}\n")).collect();
        std::fs::write(FILE, lines.concat()).expect("the folder is there");
    }
    std::fs::read_to_string(FILE)
        .expect("the file is in the repository")
        .lines()
        .map(|line| line.parse().expect("each line is a number"))
        .collect()
}

/// Every kind of surface and lamp in one picture, against the exact tracer.
#[test]
fn a_room_gets_the_light_that_it_should() {
    let exact = exact_room();
    let (mut world, _, eye) = room();
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, SIZE, EFFORT).expect("it fits");
    let mut found = vec![0.0_f64; (SIZE[0] * SIZE[1]) as usize];
    for picture in 0..160 {
        let light = next(&gpu, &mut live, &stage, eye);
        if picture >= 64 {
            for (sum, light) in found.iter_mut().zip(&light) {
                *sum += f64::from(light[1]) / 96.0;
            }
        }
    }
    let found = tiles(&found);
    let whole = found.iter().sum::<f64>() / exact.iter().sum::<f64>();
    println!("whole: {whole}");
    for (one, other) in found.chunks(8).zip(exact.chunks(8)) {
        let off = one.iter().zip(other).map(|(a, b)| 100.0 * (a / b - 1.0));
        println!("{}", off.map(|v| format!("{v:7.1}")).collect::<String>());
    }
    let off: Vec<f64> = found
        .iter()
        .zip(&exact)
        .map(|(found, exact)| (found / exact - 1.0).abs())
        .collect();
    let mean = off.iter().sum::<f64>() / off.len() as f64;
    let worst = off.iter().copied().fold(0.0, f64::max);
    println!("tiles are off by {mean} on average, and by {worst} at most");
    assert!((whole - 1.0).abs() < 0.02, "{whole} of the right light");
    // Cells are half a tile wide here, so the edges of shadows and bright spots get blurred.
    assert!(mean < 0.05 && worst < 0.2, "{mean} and {worst}");
}

/// A lamp in the middle of a paper ball, next to a dark wall. Its light goes from side to side until it gets through,
/// so the ball is equally bright everywhere, and lights a place as if it were one point in its middle. Few rays from
/// the wall find it, and each brings much more than white.
#[test]
fn a_paper_lamp_sends_all_its_light_to_the_wall() {
    const RADIUS: f64 = 0.05;
    const AWAY: f64 = 0.07;
    const LUMENS: f64 = 1e6;
    const PARTS: [f64; 3] = [0.3, 0.4, 0.05]; // that paper sends back and lets through, and that the wall sends back
    let bands = |part: f64| Bands([part as f32; 4]);
    let paper = Matter {
        thin: true,
        through: bands(PARTS[1]),
        bend: 1.0,
        ..Matter::matte(bands(PARTS[0]))
    };
    let wall = Matter {
        bend: 1.0,
        ..Matter::matte(bands(PARTS[2]))
    };
    let bulb = Mesh::ball(0.004, 12);
    let lamp = Matter {
        bend: 1.0,
        ..Matter::lamp(Bands::ALL, LUMENS as f32, bulb.area())
    };
    let mut world = World::new();
    let middle = Affine3A::from_translation(Vec3::Z * AWAY as f32);
    for (mesh, matter, place) in [
        (Mesh::wall(Vec2::splat(4.0), 1.0), wall, Affine3A::IDENTITY),
        (Mesh::ball(RADIUS as f32, 64), paper, middle),
        (bulb, lamp, middle),
    ] {
        world.add(mesh, matter, place).expect("it is fine");
    }
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let all = LUMENS * PARTS[1] / (1.0 - PARTS[0]);
    // Cells of a few millimetres, and such that rays go one step further because the ball is so close.
    for coarse in [0.02, 0.2] {
        let effort = Effort {
            coarse,
            photons: 1 << 13,
            ..EFFORT
        };
        let mut live = Live::new(&gpu, &stage, [48, 48], effort).expect("it fits");
        let aside = 0.12;
        let eye = Eye {
            fov: 0.03,
            ..Eye::towards(Vec3::new(0.4, 0.0, 0.3), Vec3::X * aside as f32)
        };
        let mut found = 0.0;
        for picture in 0..128 {
            let light = next(&gpu, &mut live, &stage, eye);
            if picture >= 32 {
                found += mean(&light) / 96.0;
            }
        }
        let far = libm::sqrt(AWAY * AWAY + aside * aside);
        let lux = all / (4.0 * PI * far * far) * AWAY / far;
        let want = lux * PARTS[2] / PI * f64::from(Bands::ALL.luminance());
        println!("{coarse}: {found} instead of {want}");
        assert!((found / want - 1.0).abs() < 0.03, "{found} for {want}");
    }
}

/// The same lamp, but further away from a wall of which the eye sees as much as a guide covers. It is in another direction
/// from each place there. If guides only know directions, few rays find it, and the light is noisy.
#[test]
fn rays_find_a_small_bright_thing_from_everywhere() {
    let bands = |part: f32| Bands([part; 4]);
    let paper = Matter {
        thin: true,
        through: bands(0.4),
        bend: 1.0,
        ..Matter::matte(bands(0.3))
    };
    let bulb = Mesh::ball(0.01, 12);
    let lamp = Matter {
        bend: 1.0,
        ..Matter::lamp(Bands::ALL, 1000.0, bulb.area())
    };
    let wall = Matter {
        bend: 1.0,
        ..Matter::matte(bands(0.5))
    };
    let mut world = World::new();
    let middle = Affine3A::from_translation(Vec3::Z);
    for (mesh, matter, place) in [
        (Mesh::wall(Vec2::splat(4.0), 1.0), wall, Affine3A::IDENTITY),
        (Mesh::ball(0.05, 32), paper, middle),
        (bulb, lamp, middle),
    ] {
        world.add(mesh, matter, place).expect("it is fine");
    }
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, [32, 32], EFFORT).expect("it fits");
    let eye = Eye {
        fov: 0.6,
        ..Eye::towards(Vec3::new(0.5, 0.0, 1.5), Vec3::X * 0.3)
    };
    let mut sums = vec![[0.0_f64; 2]; 32 * 32];
    for picture in 0..96 {
        let light = next(&gpu, &mut live, &stage, eye);
        if picture >= 48 {
            for (sum, light) in sums.iter_mut().zip(&light) {
                let light = f64::from(light[1]);
                *sum = [sum[0] + light / 48.0, sum[1] + light * light / 48.0];
            }
        }
    }
    let whole = sums.iter().map(|[mean, _]| mean).sum::<f64>() / sums.len() as f64;
    let noise = sums
        .iter()
        .map(|[mean, square]| square - mean * mean)
        .sum::<f64>()
        / sums.len() as f64;
    let noise = noise.sqrt() / whole;
    println!("light {whole}, noise {noise}");
    assert!(noise < 8.0, "{noise}");
}

/// A plate behind a lamp is hundreds of times as bright as the painted wall that it lights, which doesn't see the lamp
/// itself. Few rays leave the wall by its shine, so each stands for many. If only those counted what the shine shows of
/// the plate, a pixel would be a white dot now and then.
#[test]
fn shine_shows_a_bright_plate_without_dots() {
    let place = |x: f32, y: f32, z: f32| Affine3A::from_translation(Vec3::new(x, y, z));
    let paint = Matter::glossy(Bands([0.5; 4]), 0.25);
    let white = Matter::matte(Bands([0.8; 4]));
    let bulb = Mesh::ball(0.005, 12);
    let lamp = Matter::lamp(Bands::ALL, 1000.0, bulb.area());
    let mut world = World::new();
    for (mesh, matter, place) in [
        (Mesh::wall(Vec2::splat(4.0), 1.0), paint, Affine3A::IDENTITY),
        (
            Mesh::block(Vec3::new(0.1, 0.1, 0.01), 1.0),
            white,
            place(0.0, 0.0, 1.005),
        ),
        (bulb, lamp, place(0.0, 0.0, 0.95)),
        // Between the lamp and what the eye sees of the wall.
        (
            Mesh::block(Vec3::new(0.04, 0.04, 0.002), 1.0),
            white,
            place(0.0, 0.0, 0.93),
        ),
    ] {
        world.add(mesh, matter, place).expect("it is fine");
    }
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let few = Effort {
        photons: 1 << 13,
        ..EFFORT
    };
    let mut live = Live::new(&gpu, &stage, [32, 32], few).expect("it fits");
    let eye = Eye {
        fov: 0.15,
        ..Eye::towards(Vec3::new(1.7, 0.0, 0.3), Vec3::X * 0.7)
    };
    let mut lights = vec![];
    for picture in 0..160 {
        let light = next(&gpu, &mut live, &stage, eye);
        if picture >= 64 {
            lights.extend(light.iter().map(|p| f64::from(p[1])));
        }
    }
    let whole = lights.iter().sum::<f64>() / lights.len() as f64;
    let squares = lights.iter().map(|v| (v / whole - 1.0) * (v / whole - 1.0));
    let noise = (squares.sum::<f64>() / lights.len() as f64).sqrt();
    println!("light {whole}, noise {noise}");
    // 7.4 to 9.2 when a direction only counted by the chance of the part that chose it.
    assert!(noise < 6.0, "{noise}");
}

/// A pane sends a twelfth of the light back. Each pixel has to show the lamp in it in each picture, and not in one of
/// twelve as bright as the lamp itself.
#[test]
fn a_pane_shows_a_lamp_in_every_picture() {
    const SIDE: usize = 32;
    let place = |z: f32| Affine3A::from_translation(Vec3::Z * z);
    let pane = Matter {
        thin: true,
        ..Matter::glass()
    };
    let ball = Mesh::ball(0.3, 32);
    let lamp = Matter {
        bend: 1.0,
        ..Matter::lamp(Bands::ALL, 1000.0, ball.area())
    };
    let bright = 1000.0 / (PI * f64::from(ball.area())) * f64::from(Bands::ALL.luminance());
    let mut world = World::new();
    for (mesh, matter, place) in [
        (Mesh::wall(Vec2::splat(4.0), 1.0), pane, place(0.0)),
        (
            Mesh::wall(Vec2::splat(4.0), 1.0),
            Matter::matte(Bands::NONE),
            place(-1.0),
        ),
        (ball, lamp, place(3.0)),
    ] {
        world.add(mesh, matter, place).expect("it is fine");
    }
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, [SIDE as u32; 2], EFFORT).expect("it fits");
    // It is 4.5 m away in the pane, and so wide that it fills the picture.
    let eye = Eye {
        fov: 0.05,
        ..Eye::towards(Vec3::Z * 1.5, Vec3::ZERO)
    };
    let once = (1.517_f64 - 1.0) / (1.517 + 1.0);
    let once = once * once;
    let want = bright * 2.0 * once / (1.0 + once);
    for _ in 0..4 {
        for pixel in next(&gpu, &mut live, &stage, eye) {
            let found = f64::from(pixel[1]);
            assert!((found / want - 1.0).abs() < 0.02, "{found} for {want}");
        }
    }
}

/// A candle in a thick glass is there in every picture. Something that denoises has to know that none of its light is noise,
/// or it takes the small bright flame for some.
#[test]
fn a_lamp_behind_thick_glass_is_no_noise() {
    let ball = Mesh::ball(0.3, 32);
    let lamp = Matter::lamp(Bands::ALL, 1000.0, ball.area());
    let block = Mesh::block(Vec3::new(4.0, 4.0, 0.05), 1.0);
    let place = |z: f32| Affine3A::from_translation(Vec3::Z * z);
    let mut world = World::new();
    world.add(ball, lamp, place(0.0)).expect("it is fine");
    let glass = world.add(block, Matter::glass(), place(1.0));
    glass.expect("it is fine");
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, [32; 2], EFFORT).expect("it fits");
    // It fills the picture.
    let eye = Eye {
        fov: 0.05,
        ..Eye::towards(Vec3::Z * 3.0, Vec3::ZERO)
    };
    let pixels = (0..8).flat_map(|_| next(&gpu, &mut live, &stage, eye));
    // One look in twelve goes back from the glass, and may call itself noise.
    let lit = pixels.filter(|p| p[1] > 1.0).collect::<Vec<_>>();
    let noise = lit.iter().filter(|p| p[3] > 0.01).count();
    println!(
        "{} pixels with light, {noise} of them maybe noise",
        lit.len()
    );
    assert!(lit.len() > 7000, "{}", lit.len());
    assert!(noise * 20 < lit.len(), "{noise} of {}", lit.len());
}

/// What a pane mirrors is all that one sees in a dark window. If only one look in twelve went back from it, one pixel in
/// twelve would show all of the light.
#[test]
fn a_dark_window_shows_what_is_before_it() {
    const SIDE: usize = 32;
    // Enough for the light of the wall to count in the picture.
    const LUMENS: f32 = 100_000.0;
    let place = |x: f32, z: f32| Affine3A::from_translation(Vec3::new(x, 0.0, z));
    let pane = Matter {
        thin: true,
        ..Matter::glass()
    };
    let bulb = Mesh::ball(0.02, 16);
    let lamp = Matter {
        bend: 1.0,
        ..Matter::lamp(Bands::ALL, LUMENS, bulb.area())
    };
    let black = Matter::matte(Bands::NONE);
    let grey = Matter::matte(Bands([0.2; 4]));
    // The front of a wall is towards `z`.
    let behind = place(0.0, 3.0) * Affine3A::from_rotation_y(std::f32::consts::PI);
    let mut world = World::new();
    for (mesh, matter, place) in [
        (Mesh::wall(Vec2::splat(4.0), 1.0), pane, place(0.0, 0.0)),
        (Mesh::wall(Vec2::splat(4.0), 1.0), black, place(0.0, -1.0)),
        (Mesh::wall(Vec2::splat(4.0), 1.0), grey, behind),
        (bulb, lamp, place(1.5, 2.5)),
    ] {
        world.add(mesh, matter, place).expect("it is fine");
    }
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, [SIDE as u32; 2], EFFORT).expect("it fits");
    let eye = Eye {
        fov: 0.05,
        ..Eye::towards(Vec3::Z * 1.5, Vec3::ZERO)
    };
    let mut lights = vec![];
    for picture in 0..96 {
        let light = next(&gpu, &mut live, &stage, eye);
        if picture >= 32 {
            lights.extend(light.iter().map(|p| f64::from(p[1])));
        }
    }
    let once = (1.517_f64 - 1.0) / (1.517 + 1.0);
    let once = once * once;
    let back = 2.0 * once / (1.0 + once);
    // The lamp, and its image in the pane.
    let lux = [(0.5_f64, 1.0), (5.5, back)].map(|(z, part)| {
        let far = (1.5 * 1.5 + z * z).sqrt();
        f64::from(LUMENS) * part / (4.0 * PI) * z / (far * far * far)
    });
    let want = (lux[0] + lux[1]) * 0.2 / PI * back * f64::from(Bands::ALL.luminance());
    let whole = lights.iter().sum::<f64>() / lights.len() as f64;
    let squares = lights.iter().map(|v| (v / whole - 1.0) * (v / whole - 1.0));
    let noise = (squares.sum::<f64>() / lights.len() as f64).sqrt();
    println!("light {whole} for {want}, noise {noise}");
    assert!((whole / want - 1.0).abs() < 0.03, "{whole} for {want}");
    // 4 by chance alone.
    assert!(noise < 1.5, "{noise}");
}

/// A floor in the light of a white plate behind a thick block of glass. The glass parts the colours, but over a floor that is
/// lit from everywhere on the plate they add up to white again. No pixel may get only one of them from its ray.
#[test]
fn a_floor_before_thick_glass_has_no_coloured_pixels() {
    let gpu = gpu();
    let mut world = World::new();
    let plate = Mesh::block(Vec3::new(3.0, 2.0, 0.1), 1.0);
    let glow = Matter::lamp(Bands::ALL, 3000.0, plate.area());
    for (mesh, matter, at) in [
        (
            Mesh::block(Vec3::new(8.0, 0.2, 8.0), 1.0),
            Matter::matte(Bands([0.8; 4])),
            Vec3::new(0.0, -0.1, 0.0),
        ),
        (plate, glow, Vec3::new(0.0, 1.0, -2.0)),
        (
            Mesh::block(Vec3::new(3.4, 2.0, 0.5), 1.0),
            Matter::glass(),
            Vec3::new(0.0, 1.001, -1.4),
        ),
    ] {
        world
            .add(mesh, matter, Affine3A::from_translation(at))
            .expect("the shape is fine");
    }
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, [40, 40], EFFORT).expect("it fits");
    let eye = Eye {
        fov: 0.5,
        ..Eye::towards(Vec3::new(0.0, 1.5, 2.5), Vec3::new(0.0, -1.0, -1.8))
    };
    let mut all = [0.0; 3];
    let mut kept = Vec::new();
    for picture in 0..32 {
        let light = next(&gpu, &mut live, &stage, eye);
        if picture >= 16 {
            for pixel in &light {
                for (sum, value) in all.iter_mut().zip(pixel) {
                    *sum += f64::from(*value);
                }
            }
            kept.extend(light);
        }
    }
    let usual = all[1] / kept.len() as f64;
    let coloured = kept.iter().map(|pixel| {
        let [x, y, z] = [0, 1, 2].map(|i| f64::from(pixel[i]) * all[1] / all[i]);
        (x.max(y).max(z) - x.min(y).min(z)) / usual
    });
    let squares: f64 = coloured.clone().map(|part| part * part).sum();
    let colours = (squares / kept.len() as f64).sqrt();
    let most = coloured.fold(0.0, f64::max);
    println!("colours differ by {colours} of the light, at most by {most}, light {usual}");
    assert!(colours < 0.05 && most < 1.0, "{colours} and {most}");
}

/// Two rooms on one floor, under one ceiling, with a thin wall between them that goes right through the
/// cells. The lamp is in one of them, so the other one is dark.
#[test]
fn light_stays_on_its_side_of_a_wall() {
    let mut world = World::new();
    let house = Affine3A::from_rotation_translation(
        Quat::from_rotation_y(0.4) * Quat::from_rotation_x(0.2),
        Vec3::new(3.0, 1.0, -2.0),
    );
    let half = Matter::matte(Bands([0.5; 4]));
    let shining = Matter {
        glow: Bands::ALL,
        ..Matter::matte(Bands::NONE)
    };
    let across = Affine3A::from_rotation_translation(Quat::from_rotation_y(0.3), Vec3::X * 0.13);
    let lamp = Affine3A::from_translation(Vec3::new(1.5, 0.9, 0.0));
    for (mesh, matter, place) in [
        (
            Mesh::block(Vec3::new(4.0, 2.5, 4.0), 1.0).inside_out(),
            half,
            Affine3A::IDENTITY,
        ),
        (Mesh::block(Vec3::new(0.02, 2.6, 6.0), 1.0), half, across),
        (Mesh::block(Vec3::splat(0.5), 1.0), shining, lamp),
    ] {
        world.add(mesh, matter, house * place).expect("it is fine");
    }
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    // At the line where the wall meets the floor, from both sides.
    let [bright, dark] = [1.0_f32, -1.0].map(|side| {
        // Cells of about half a metre.
        let effort = Effort {
            coarse: 0.2,
            photons: 1 << 14,
            ..EFFORT
        };
        let mut live = Live::new(&gpu, &stage, [32, 32], effort).expect("it fits");
        let eye = Eye::towards(
            house.transform_point3(Vec3::new(1.7 * side, 0.6, 0.9)),
            house.transform_point3(Vec3::new(0.2 * side, -1.2, 0.0)),
        );
        let light: Vec<f64> = (0..24)
            .map(|_| mean(&next(&gpu, &mut live, &stage, eye)))
            .collect();
        light[8..].iter().sum::<f64>() / 16.0
    });
    println!("{bright} on one side and {dark} on the other");
    assert!(bright > 0.02, "{bright}");
    // From 0.0015 to 0.003, depending on where the photons fall.
    assert!(dark < 0.004 * bright, "{dark} next to {bright}");
}

/// What changes is seen at once, and light that it left on the walls doesn't stay.
#[test]
fn light_follows_what_changes() {
    let (mut world, lamp, eye) = room();
    world.set_sky(Sky::even(Bands::NONE));
    let gpu = gpu();
    let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, SIZE, EFFORT).expect("it fits");
    let mut several = |stage: &Stage, count: u32| {
        let pictures: Vec<f64> = (0..count)
            .map(|_| mean(&next(&gpu, &mut live, stage, eye)))
            .collect();
        pictures.iter().sum::<f64>() / f64::from(count)
    };
    several(&stage, 40);
    let lit = several(&stage, 24);
    let change = |stage: &mut Stage, world: &mut World| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        stage
            .update(&gpu, &mut encoder, world)
            .expect("the device works");
        gpu.queue.submit(Some(encoder.finish()));
    };

    // Turn the lamp down to a tenth.
    let id = world.thing(lamp).expect("it is there").matter;
    let bright = *world.matter(id);
    let dim = Matter {
        glow: bright.glow * 0.1,
        ..bright
    };
    world.set_matter(id, dim);
    change(&mut stage, &mut world);
    let first = several(&stage, 1);
    let after = several(&stage, 8);
    println!("{lit} to {first}, then {after}");
    assert!(first < 0.45 * lit, "{first} is still there of {lit}");
    assert!((after / lit - 0.1).abs() < 0.02, "{after} for {lit}");

    // Turn it up again.
    world.set_matter(id, bright);
    change(&mut stage, &mut world);
    several(&stage, 4);
    let after = several(&stage, 16);
    println!("back to {after}");
    assert!((after / lit - 1.0).abs() < 0.05, "{after} for {lit}");

    // A box around the lamp. Nobody says that this changes the light.
    let shade = world
        .add_mesh(Mesh::block(Vec3::splat(0.5), 1.0))
        .expect("a block is fine");
    let paint = world.add_matter(Matter::matte(Bands([0.5; 4])));
    world.add_thing(Thing {
        mesh: shade,
        matter: paint,
        place: Affine3A::from_rotation_translation(
            Quat::from_rotation_y(0.3),
            world
                .thing(lamp)
                .expect("it is there")
                .place
                .translation
                .into(),
        ),
    });
    change(&mut stage, &mut world);
    several(&stage, 30);
    let after = several(&stage, 4);
    println!("{after} in a box");
    assert!(after < 0.01 * lit, "{after} of {lit} stays without a lamp");
}

/// One lamp gets a hundred times as bright, while another one lights most of the room. In a single picture, some places get
/// only photons of the first one, and those don't say how much more light there is in all. After that, the other one goes
/// down to a tenth.
#[test]
fn a_lamp_does_not_change_what_another_one_lights() {
    let mut world = World::new();
    let paint = Matter::matte(Bands([0.6; 4]));
    let walls = Mesh::block(Vec3::new(5.0, 2.6, 4.0), 1.0).inside_out();
    world
        .add(walls, paint, Affine3A::IDENTITY)
        .expect("it is fine");
    let bulb = Mesh::ball(0.03, 12);
    let area = bulb.area();
    let glow = |lumens: f32| Matter::lamp(Bands::ALL, lumens, area);
    let [main, other] = [
        (1_000.0, Vec3::new(1.9, 0.6, -1.6)),
        (1.0, Vec3::new(-2.0, -0.9, 1.5)),
    ]
    .map(|(lumens, at)| {
        world
            .add(bulb.clone(), glow(lumens), Affine3A::from_translation(at))
            .expect("it is fine")
    });
    let gpu = gpu();
    let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let effort = Effort {
        photons: 1 << 10,
        coarse: 0.1,
        ..EFFORT
    };
    let mut live = Live::new(&gpu, &stage, SIZE, effort).expect("it fits");
    let eye = Eye::towards(Vec3::new(-0.5, 0.2, 1.0), Vec3::new(1.2, -0.2, -2.0));
    // The stage counts for how long a lamp has been the same.
    let mut several = |world: &mut World, count: usize| {
        let mut sum = vec![0.0; (SIZE[0] * SIZE[1]) as usize];
        for _ in 0..count {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            stage
                .update(&gpu, &mut encoder, world)
                .expect("the device works");
            gpu.queue.submit(Some(encoder.finish()));
            for (all, pixel) in sum.iter_mut().zip(next(&gpu, &mut live, &stage, eye)) {
                *all += f64::from(pixel[1]) / count as f64;
            }
        }
        tiles(&sum)
    };
    several(&mut world, 80);
    for (lamp, lumens, most_off) in [(other, 100.0, 0.15), (main, 100.0, 0.3)] {
        let id = world.thing(lamp).expect("it is there").matter;
        world.set_matter(id, glow(lumens));
        let first = several(&mut world, 8);
        several(&mut world, 60);
        let want = several(&mut world, 60);
        let whole = first.iter().sum::<f64>() / want.iter().sum::<f64>();
        let off: Vec<f64> = first.iter().zip(&want).map(|(a, b)| a / b - 1.0).collect();
        let [least, most] = [f64::min, f64::max].map(|which| off.iter().copied().fold(0.0, which));
        println!("{whole:.3} of the light, pieces off by {least:+.3} to {most:+.3}");
        assert!(whole > 0.95 && whole < 1.0 + most_off, "{whole}");
        assert!(
            least > -most_off && most < 2.0 * most_off,
            "{least} to {most}"
        );
    }
}

/// The bright spot under a glass ball goes along when the ball moves, and is as bright as at rest.
#[test]
fn light_through_glass_that_moves_is_there_at_once() {
    let mut world = World::new();
    let place = |x: f32, y: f32| Affine3A::from_translation(Vec3::new(x, y, 0.0));
    let floor = Mesh::block(Vec3::new(4.0, 0.1, 4.0), 1.0);
    world
        .add(floor, Matter::matte(Bands([0.5; 4])), place(0.0, -0.05))
        .expect("a block is fine");
    let bulb = Mesh::ball(0.03, 16);
    let light = Matter::lamp(Bands::ALL, 800.0, bulb.area());
    world
        .add(bulb, light, place(0.0, 2.0))
        .expect("a ball is fine");
    let ball = world
        .add(Mesh::ball(0.1, 48), Matter::glass(), place(0.0, 0.2))
        .expect("a ball is fine");
    let gpu = gpu();
    let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let effort = Effort {
        photons: 1 << 15,
        ..EFFORT
    };
    let mut live = Live::new(&gpu, &stage, SIZE, effort).expect("it fits");
    // Eight by eight pixels in the middle, which are 5 cm wide, on average over the last pictures.
    let mut spot = |world: &mut World, stage: &mut Stage, x: &dyn Fn(u32) -> f32, count: u32| {
        let mut sum = 0.0;
        for picture in 0..count {
            let x = x(picture);
            world.move_thing(ball, place(x, 0.2));
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            stage
                .update(&gpu, &mut encoder, world)
                .expect("the device works");
            gpu.queue.submit(Some(encoder.finish()));
            // It goes along, and looks at the floor under the ball from the side, where the line from the lamp
            // through the ball ends.
            let below = Vec3::new(x / 0.9, 0.0, 0.0);
            let eye = Eye {
                fov: 0.35,
                ..Eye::towards(below + Vec3::new(0.0, 0.3, 0.9), below)
            };
            let film = next(&gpu, &mut live, stage, eye);
            if picture + 8 >= count {
                let width = SIZE[0] as usize;
                let middle = (SIZE[1] as usize / 2 - 4) * width + width / 2 - 4;
                sum += (0..64)
                    .map(|i| f64::from(film[middle + i / 8 * width + i % 8][1]))
                    .sum::<f64>()
                    / 512.0;
            }
        }
        sum
    };
    let rest = spot(&mut world, &mut stage, &|_| 0.0, 60);
    let moving = spot(&mut world, &mut stage, &|i| 0.01 * (i as f32 - 39.0), 40);
    println!("{moving} while it moves, {rest} at rest");
    assert!((moving / rest - 1.0).abs() < 0.1, "{moving} for {rest}");
}

/// A room whose lamp only lights what the eye sees by way of the ceiling and the walls.
fn plain_room() -> World {
    let mut world = World::new();
    let place = |x: f32, y: f32, z: f32| Affine3A::from_translation(Vec3::new(x, y, z));
    let half = Matter::matte(Bands([0.6; 4]));
    let bulb = Mesh::ball(0.05, 12);
    let lamp = Matter::lamp(Bands::ALL, 800.0, bulb.area());
    for (mesh, matter, place) in [
        (
            Mesh::block(Vec3::new(4.0, 2.5, 5.0), 1.0).inside_out(),
            half,
            place(0.0, 1.25, 0.0),
        ),
        // The lamp is behind this for all that the eye sees.
        (
            Mesh::block(Vec3::new(1.2, 0.1, 1.2), 1.0),
            half,
            place(-0.8, 1.9, -0.8),
        ),
        (
            Mesh::block(Vec3::new(0.6, 0.8, 0.6), 1.0),
            half,
            place(-1.0, 0.4, -1.4),
        ),
        (
            Mesh::block(Vec3::new(0.4, 1.2, 0.4), 1.0),
            half,
            place(0.2, 0.6, -1.8),
        ),
        (bulb, lamp, place(-0.8, 2.1, -0.8)),
    ] {
        world.add(mesh, matter, place).expect("it is fine");
    }
    world
}

/// How far a part of the picture gets away from what it is on average around that time, while the eye goes through a room.
/// The parts are 16 pixels wide, and each result is a share of the light of the whole picture: the largest one, and the mean of
/// all squares, without its root taken.
fn blinks(world: &mut World, effort: Effort) -> [f64; 2] {
    const SIZE: [u32; 2] = [128, 96];
    const PICTURES: usize = 160;
    const AROUND: usize = 6;
    let gpu = gpu();
    let stage = Stage::new(&gpu, world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, SIZE, effort).expect("it fits");
    let mut parts: Vec<Vec<f64>> = vec![];
    let mut whole = 0.0;
    for picture in 0..PICTURES {
        let gone = picture as f32 / PICTURES as f32;
        let at = Vec3::new(0.9, 1.4, 0.9 - 1.1 * gone);
        let eye = Eye::towards(at, at + Vec3::new(-0.6 - 0.3 * gone, -0.2, -1.0));
        let light = next(&gpu, &mut live, &stage, eye);
        whole += mean(&light) / PICTURES as f64;
        let [across, down] = SIZE.map(|v| v / 16);
        let mut now = vec![0.0; (across * down) as usize];
        for (i, pixel) in light.iter().enumerate() {
            let (x, y) = (i as u32 % SIZE[0] / 16, i as u32 / SIZE[0] / 16);
            now[(y * across + x) as usize] += f64::from(pixel[1]) / 256.0;
        }
        parts.push(now);
    }
    let mut largest: f64 = 0.0;
    let mut squares = vec![];
    for i in 16 + AROUND..PICTURES - AROUND {
        for part in 0..parts[i].len() {
            let around = &parts[i - AROUND..=i + AROUND];
            let usual = around.iter().map(|all| all[part]).sum::<f64>() / around.len() as f64;
            let off = (parts[i][part] - usual) / whole;
            largest = largest.max(off.abs());
            squares.push(off * off);
        }
    }
    [largest, squares.iter().sum::<f64>() / squares.len() as f64]
}

/// Smaller cells take the place of larger ones all the time while the eye comes closer. If each began with nothing, a few
/// rays and photons would say how bright it is, and fog would blink.
#[test]
fn fog_does_not_blink_while_the_eye_moves() {
    let few = Effort {
        photons: 1 << 10,
        ..EFFORT
    };
    let mut world = plain_room();
    world.set_haze(Some(Haze::fog(12.0)));
    let [largest, squares] = blinks(&mut world, few);
    println!("{largest}, {squares}");
    // 4.9 and 0.0136 when each cell began with nothing, and a heavy photon counted as much as any.
    assert!(largest < 2.5, "{largest}");
    assert!(squares < 0.008, "{squares}");
}

/// The same after a jump, in clear air. Parts of the first picture have to be about as bright as they are later.
#[test]
fn new_cells_know_what_others_knew() {
    const SIDE: usize = 128;
    const PART: usize = 32;
    let mut world = plain_room();
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let few = Effort {
        photons: 1 << 8,
        ..EFFORT
    };
    let mut live = Live::new(&gpu, &stage, [SIDE as u32; 2], few).expect("it fits");
    let to = Vec3::new(0.5, 0.0, -1.0);
    let far = Vec3::new(0.9, 2.0, 1.6);
    let mut parts = |eye: Eye, pictures: u32| {
        let mut sums = [0.0; (SIDE / PART) * (SIDE / PART)];
        for _ in 0..pictures {
            for (i, pixel) in next(&gpu, &mut live, &stage, eye).iter().enumerate() {
                let (x, y) = (i % SIDE / PART, i / SIDE / PART);
                sums[y * (SIDE / PART) + x] += f64::from(pixel[1]) / f64::from(pictures);
            }
        }
        sums
    };
    let mut squares = 0.0;
    let mut share = 1.0;
    for jump in 0..5 {
        let eye = Eye::towards(to + share * (far - to), to);
        let first = parts(eye, 1);
        parts(eye, 48);
        let usual = parts(eye, 48);
        // At first, it knows nothing at all.
        if jump > 0 {
            for (first, usual) in first.iter().zip(usual) {
                let off = first / usual - 1.0;
                squares += off * off / (4 * SIDE / PART * SIDE / PART) as f64;
            }
        }
        share *= 0.7;
    }
    let off = squares.sqrt();
    println!("parts of the first picture are off by {off}");
    // 0.097 when each cell began with nothing.
    assert!(off < 0.06, "{off}");
}

/// Threads and tables on the graphics card do things in any order. That mustn't change the picture.
#[test]
fn every_run_is_the_same() {
    all_runs_are_the_same(|_| {});
}

/// Fog has cells in the air, too.
#[test]
fn every_run_in_fog_is_the_same() {
    all_runs_are_the_same(|world| world.set_haze(Some(Haze::fog(12.0))));
}

/// More than a guide can know, so some have to stay out.
#[test]
fn every_run_with_many_lamps_is_the_same() {
    all_runs_are_the_same(many_lamps);
}

/// Each part of the picture has a list of lamps then, too.
#[test]
fn every_run_with_many_lamps_in_fog_is_the_same() {
    all_runs_are_the_same(|world| {
        many_lamps(world);
        world.set_haze(Some(Haze::fog(12.0)));
    });
}

fn many_lamps(world: &mut World) {
    let bulb = Mesh::ball(0.02, 8);
    let light = Matter::lamp(Bands::ALL, 20.0, bulb.area());
    for i in 0..100_u8 {
        let [x, z] = [i % 10, i / 10].map(|v| 0.2 * (f32::from(v) - 4.5));
        let place = Affine3A::from_translation(Vec3::new(x, 1.8, z));
        world
            .add(bulb.clone(), light, place)
            .expect("a ball is fine");
    }
}

fn all_runs_are_the_same(change: impl Fn(&mut World)) {
    let run = || {
        let (mut world, _, eye) = room();
        change(&mut world);
        let gpu = gpu();
        let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
        let mut live = Live::new(&gpu, &stage, [48, 32], EFFORT).expect("it fits");
        (0..40)
            .map(|_| next(&gpu, &mut live, &stage, eye))
            .collect::<Vec<_>>()
    };
    let (one, other) = (run(), run());
    for (i, (a, b)) in one.iter().zip(&other).enumerate() {
        let off = a.iter().zip(b).filter(|(a, b)| a != b).count();
        assert_eq!(off, 0, "pixels that differ in picture {i}");
    }
}

/// What a denoiser gets to know about a picture that is full of a metal mirror is the wall in it, everywhere.
fn denoisers_see_what_is_in_a_mirror(gpu: &GpuContext) {
    let mut world = World::new();
    world.set_sky(Sky::even(Bands::ALL));
    let wall = Matter::matte(Bands([0.4; 4]));
    let mirror = Matter::metal(Metal::Silver, 0.0);
    for (size, matter, z) in [
        (Vec3::new(4.0, 4.0, 0.2), mirror, -1.0),
        (Vec3::new(40.0, 40.0, 0.2), wall, 2.0),
    ] {
        let there = Affine3A::from_translation(Vec3::new(0.0, 0.0, z));
        world
            .add(Mesh::block(size, 1.0), matter, there)
            .expect("a block is fine");
    }
    let stage = Stage::new(gpu, &mut world, Way::Tree).expect("it fits");
    let mut live = Live::new(gpu, &stage, [256; 2], EFFORT).expect("it fits");
    let eye = Eye {
        fov: 1.4,
        ..Eye::towards(Vec3::ZERO, Vec3::new(0.2, 0.1, -1.0))
    };
    for _ in 0..3 {
        next(gpu, &mut live, &stage, eye);
    }
    let seen = read_float_texture(gpu, live.diffuse()).expect("the device works");
    let [least, most] = [f32::min, f32::max].map(|pick| {
        seen.iter()
            .map(|pixel| pixel[1])
            .reduce(pick)
            .expect("there are pixels")
    });
    println!("from {least} to {most}");
    assert!(least > 0.35 && most < 0.41, "from {least} to {most}");
}

#[test]
fn a_denoiser_sees_what_is_in_a_mirror() {
    denoisers_see_what_is_in_a_mirror(&gpu());
}

/// Cards round in other ways than processors.
#[test]
#[ignore = "needs a graphics card with ray tracing hardware: make card-test"]
fn a_denoiser_sees_what_is_in_a_mirror_on_a_card() {
    let gpu = GpuContext::new_headless_with_rays(false).expect("the card has ray queries");
    denoisers_see_what_is_in_a_mirror(&gpu);
}
