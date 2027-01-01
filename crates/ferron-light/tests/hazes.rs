//! Light in haze, against formulas.

use std::f64::consts::PI;

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::{
    Bands, Effort, Eye, Haze, Live, Matter, Mesh, Reference, Sky, Stage, Sun, Way, World,
};
use glam::{Affine3A, Vec2, Vec3};

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// The mean of a small picture.
fn look(world: &mut World, eye: Eye, most: u32, passes: u32) -> Bands {
    let gpu = gpu();
    let stage = Stage::new(&gpu, world, Way::Tree).expect("the world is fine");
    let mut picture = Reference::new(&gpu, &stage, [16, 16], eye, 1).expect("it fits");
    picture.set_most(most);
    picture.run(&gpu, &stage, passes).expect("the device works");
    let pixels = picture.read(&gpu).expect("the device works");
    let mut mean = Bands::NONE;
    for pixel in &pixels {
        mean += *pixel * (1.0 / pixels.len() as f32);
    }
    mean
}

fn small_ball(world: &mut World, matter: Matter, at: Vec3) {
    world
        .add(Mesh::ball(0.1, 48), matter, Affine3A::from_translation(at))
        .expect("a ball is fine");
}

fn floor(world: &mut World, height: f32, matter: Matter) {
    world
        .add(
            Mesh::floor(Vec2::splat(2000.0), 1.0),
            matter,
            Affine3A::from_translation(Vec3::new(0.0, height, 0.0)),
        )
        .expect("a floor is fine");
}

/// Haze that swallows nothing can't be seen under a sky that is the same everywhere, whatever it does.
#[test]
fn white_haze_vanishes_under_a_white_sky() {
    std::thread::scope(|scope| {
        for drops in [0.03, 0.4, 3.0, 30.0] {
            scope.spawn(move || {
                let mut world = World::new();
                world.set_sky(Sky::even(Bands::ALL));
                small_ball(
                    &mut world,
                    Matter::matte(Bands::ALL),
                    Vec3::new(0.0, 1.0, 0.0),
                );
                floor(&mut world, 0.0, Matter::matte(Bands::ALL));
                world.set_haze(Some(Haze {
                    sends: Bands([0.2, 0.25, 0.3, 0.4]),
                    drops,
                    ..Haze::fog(10.0).up_to(2.0, 1.0)
                }));
                let eye = Eye {
                    fov: 0.4,
                    ..Eye::towards(Vec3::new(0.0, 1.2, 1.0), Vec3::new(0.0, 1.0, 0.0))
                };
                let seen = look(&mut world, eye, 10_000, 256);
                println!("{drops} µm: {seen:?}");
                for band in seen.0 {
                    assert!((band - 1.0).abs() < 0.01, "{drops} µm: {seen:?}");
                }
            });
        }
    });
}

/// What one can just see at `sight` metres, how haze gets thinner with the height, and where it ends.
#[test]
fn haze_takes_light_away_as_it_should() {
    let fog = Haze {
        // It only swallows light, so that nothing else comes from it.
        sends: Bands::NONE,
        takes: Haze::fog(40.0).sends,
        ..Haze::fog(40.0)
    };
    // A bright ball, seen along these ways.
    let level = [Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, -40.0)];
    let up = [Vec3::new(0.0, -10.0, 0.0), Vec3::new(20.0, 50.0, 0.0)];
    let down = [Vec3::new(5.0, 90.0, 0.0), Vec3::new(20.0, 10.0, 3.0)];
    let above = [Vec3::new(0.0, 30.0, 0.0), Vec3::new(30.0, 30.0001, 0.0)];
    let [low, high] = [Some(-4.0), Some(12.0)];
    for (name, [from, to], bottom) in [
        ("level", level, None),
        ("up", up, None),
        ("down", down, None),
        ("above", above, None),
        ("level over a ground", level, low),
        ("under the ground", level, high),
        ("up through the ground", up, low),
        ("up through a high ground", up, high),
        ("down to the ground", [down[1], up[0]], low),
        ("above a high ground", above, high),
    ] {
        let mut world = World::new();
        small_ball(&mut world, Matter::lamp(Bands::ALL, PI as f32, 1.0), to);
        world.set_haze(Some(Haze {
            bottom,
            ..fog.up_to(5.0, 15.0)
        }));
        let far = from.distance(to) - 0.1;
        let eye = Eye {
            fov: 0.05 / far,
            ..Eye::towards(from, to)
        };
        let seen = look(&mut world, eye, 8, 4);
        // Add up the haze on the way.
        let steps = 100_000;
        let depth: f64 = (0..steps)
            .map(|i| {
                let part = (f64::from(i) + 0.5) / f64::from(steps);
                let height = f64::from(from.y) + part * f64::from((to - from).normalize().y * far);
                if bottom.is_some_and(|bottom| height < f64::from(bottom)) {
                    return 0.0;
                }
                libm::exp(-(height - 5.0).max(0.0) / 15.0) * f64::from(far) / f64::from(steps)
            })
            .sum();
        let want = libm::pow(0.05, depth / 40.0);
        println!("{name}: {seen:?} for {want}");
        for band in seen.0 {
            assert!(
                (f64::from(band) / want - 1.0).abs() < 0.003,
                "{name}: {seen:?} for {want}"
            );
        }
    }
}

/// The glow of thin haze around a small lamp: the integral over the way of the eye.
#[test]
fn haze_glows_around_a_lamp() {
    for drops in [0.02, 1.0, 12.0] {
        let mut world = World::new();
        let lamp = Vec3::new(0.0, 1.0, 0.0);
        let mesh = Mesh::ball(0.01, 48);
        let area = mesh.area();
        world
            .add(
                mesh,
                Matter::lamp(Bands::ALL, 1000.0, area),
                Affine3A::from_translation(lamp),
            )
            .expect("a ball is fine");
        let part = 0.05;
        world.set_haze(Some(Haze {
            sends: Bands([part; 4]),
            takes: Bands::NONE,
            drops,
            top: 1e4,
            fade: 1.0,
            bottom: None,
        }));
        // Something black behind it.
        floor(&mut world, -1.0, Matter::matte(Bands::NONE));
        let beside = 0.5;
        let eye = Eye {
            fov: 0.02,
            ..Eye::towards(Vec3::new(beside, 4.0, 0.0), Vec3::new(beside, 0.0, 0.0))
        };
        // Only light that the haze has turned once.
        let seen = look(&mut world, eye, 1, 1024);
        // The sum over the way of 1000 lm / 4π / r² times what the haze sends to the eye.
        let steps = 100_000;
        let step = 5.0 / f64::from(steps);
        let sum: f64 = (0..steps)
            .map(|i| {
                let far = (f64::from(i) + 0.5) * step;
                let along = far - 3.0;
                let r = libm::sqrt(along * along + f64::from(beside * beside));
                // Light goes from the lamp to the place, and then back to the eye.
                let cosine = -along / r;
                let left = libm::exp(-f64::from(part) * (far + r));
                1000.0 / (4.0 * PI) / (r * r)
                    * left
                    * sends(f64::from(drops), cosine)
                    * f64::from(part)
                    * step
            })
            .sum();
        println!("{drops} µm: {seen:?} for {sum}");
        for band in seen.0 {
            assert!(
                (f64::from(band) / sum - 1.0).abs() < 0.03,
                "{drops} µm: {seen:?} for {sum}"
            );
        }
    }
}

/// The formula of Jendersie and d'Eon (2023) once more, on its own.
fn sends(d: f64, cosine: f64) -> f64 {
    let l = libm::log(d);
    let [first, second, alpha, part] = if d <= 0.1 {
        [
            13.8 * d * d,
            1.1456 * d * libm::sin(9.29044 * d),
            250.0,
            0.252977 - 312.983 * libm::pow(d, 4.3),
        ]
    } else if d < 1.5 {
        let inner = (l - 0.238604) * (l + 1.00667) / (0.507522 - 0.15677 * l);
        [
            0.862 - 0.143 * l * l,
            0.379685 * libm::cos(1.19692 * libm::cos(inner) + 1.37932 * l + 0.0625835) + 0.344213,
            250.0,
            0.146209 * libm::cos(3.38707 * l + 2.11193) + 0.316072 + 0.0778917 * l,
        ]
    } else {
        [
            libm::exp(-0.0990567 / (d - 1.67154)),
            libm::exp(-2.20679 / (d + 3.91029) - 0.428934),
            libm::exp(3.62489 - 8.29288 / (d + 5.52825)),
            libm::exp(-0.599085 / (d - 0.641583) - 0.665888),
        ]
    };
    let lobe = |g: f64, alpha: f64| {
        let a = 1.0 + g * g - 2.0 * g * cosine;
        (1.0 - g * g) / (4.0 * PI * a * libm::sqrt(a)) * (1.0 + alpha * cosine * cosine)
            / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0)
    };
    (1.0 - part) * lobe(first, 0.0) + part * lobe(second, alpha)
}

/// Less work than for a game, for a processor that draws in place of a graphics card.
const EFFORT: Effort = Effort {
    photons: 1 << 15,
    coarse: 0.04,
    fine: 0.25,
    remember: 64,
    cells: 1 << 16,
    learned: 0.8,
};

/// The mean of a picture by photons while a game runs, once they know where to go, and of an exact one with so
/// many points on each side. Of the first, that many frames count, after 32 more.
fn both(
    gpu: &GpuContext,
    world: &mut World,
    eye: Eye,
    [side, frames]: [u32; 2],
    exact: [u32; 2],
) -> [[f32; 3]; 2] {
    let stage = Stage::new(gpu, world, Way::Tree).expect("the world is fine");
    let mut live = Live::new(gpu, &stage, [side; 2], EFFORT).expect("it fits");
    let [wide, passes] = exact;
    let mut picture = Reference::new(gpu, &stage, [wide; 2], eye, 1).expect("it fits");
    picture.run(gpu, &stage, passes).expect("the device works");
    let mut exact = [0.0_f64; 3];
    for pixel in picture.read(gpu).expect("the device works") {
        let [x, y, z] = pixel.to_xyz();
        for (sum, v) in exact.iter_mut().zip([x / 0.95047, y, z / 1.08883]) {
            *sum += f64::from(v) / f64::from(wide * wide);
        }
    }
    // As an eye does that has got used to it, or `Live` takes bright fog for a lamp.
    let exposure = (0.18 / exact[1]) as f32;
    // In 64 bits, because 16 million small numbers get lost in a sum of 32.
    let mut sum = [0.0_f64; 3];
    for frame in 0..32 + frames {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let jitter = [0.754_877_7, 0.569_840_3].map(|v| v * frame as f32);
        let jitter = jitter.map(|v| v - libm::floorf(v));
        live.encode(gpu, &mut encoder, &stage, eye, jitter, exposure)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if frame >= 32 {
            for pixel in read_float_texture(gpu, live.light()).expect("the device works") {
                for i in 0..3 {
                    sum[i] += f64::from(pixel[i]) / f64::from(side * side * frames);
                }
            }
        }
    }
    [sum, exact].map(|all| all.map(|v| v as f32))
}

/// A game goes on without haze until the shaders for it are ready, and then it is there.
#[test]
fn a_game_does_not_wait_for_haze() {
    let gpu = gpu();
    let mut world = World::new();
    world.set_sky(Sky::even(Bands::ALL));
    small_ball(
        &mut world,
        Matter::matte(Bands::ALL),
        Vec3::new(-2.0, 0.0, 0.0),
    );
    let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let mut live = Live::new(&gpu, &stage, [16, 16], EFFORT).expect("it fits");
    live.set_waits(false);
    let mut picture = |world: &mut World| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        stage
            .update(&gpu, &mut encoder, world)
            .expect("the world is fine");
        let eye = Eye::towards(Vec3::ZERO, Vec3::X);
        live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], 1.0)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        let light = read_float_texture(&gpu, live.light()).expect("the device works");
        (light[0][1], live.is_making())
    };
    let (clear, making) = picture(&mut world);
    assert!(!making && clear > 0.5, "{clear}");
    world.set_haze(Some(Haze {
        sends: Bands::NONE,
        takes: Bands([1.0; 4]),
        ..Haze::fog(1.0)
    }));
    let (first, making) = picture(&mut world);
    assert!(making && first == clear, "{first} for {clear}");
    let mut pictures = 1;
    let last = loop {
        std::thread::sleep(std::time::Duration::from_millis(20));
        pictures += 1;
        match picture(&mut world) {
            (seen, true) => assert!(seen == clear, "{seen} for {clear}"),
            (seen, false) => break seen,
        }
    };
    println!("{pictures} pictures: {last}");
    assert!(last < 0.01 * clear, "{last}");
}

/// The same white haze for photons.
#[test]
fn photons_know_that_white_haze_vanishes() {
    let gpu = gpu();
    let mut world = World::new();
    world.set_sky(Sky::even(Bands::ALL));
    small_ball(
        &mut world,
        Matter::matte(Bands::ALL),
        Vec3::new(0.0, 1.0, 0.0),
    );
    floor(&mut world, 0.0, Matter::matte(Bands::ALL));
    world.set_haze(Some(Haze {
        sends: Bands([0.2, 0.25, 0.3, 0.4]),
        drops: 4.0,
        ..Haze::fog(10.0).up_to(2.0, 1.0)
    }));
    let eye = Eye {
        fov: 1.2,
        ..Eye::towards(Vec3::new(0.0, 1.2, 1.0), Vec3::new(0.0, 1.0, 0.0))
    };
    let [seen, _] = both(&gpu, &mut world, eye, [32, 512], [48, 1]);
    // What this light looks like.
    let [x, y, z] = Bands::ALL.to_xyz();
    let white = [x / 0.95047, y, z / 1.08883];
    println!("{seen:?} for {white:?}");
    for (seen, white) in seen.iter().zip(white) {
        assert!((seen / white - 1.0).abs() < 0.02, "{seen} for {white}");
    }
}

/// Fog under a sky, over a floor that ends. Below there is more fog, which is much darker, or the ground of the land
/// after two metres. Something three kilometres away makes the world so large that fog is a thin layer of it.
#[test]
fn photons_light_fog_from_above_and_below() {
    let gpu = gpu();
    let mut world = World::new();
    let grey = Matter::matte(Bands([0.4; 4]));
    world
        .add(Mesh::floor(Vec2::splat(4.0), 1.0), grey, Affine3A::IDENTITY)
        .expect("a floor is fine");
    let eye = Eye {
        fov: 0.4,
        ..Eye::towards(Vec3::new(1.7, 1.5, 1.9), Vec3::new(-2.0, 1.5, 0.2))
    };
    for (drops, bottom, far) in [
        (0.5, None, false),
        (15.0, None, false),
        (15.0, Some(-2.0), false),
        (15.0, Some(-2.0), true),
    ] {
        let below = if bottom.is_some() { 300.0 } else { 1000.0 };
        world.set_sky(Sky::from_fn(16, |towards| {
            Bands([if towards.y < 0.0 { below } else { 1000.0 }; 4])
        }));
        if far {
            small_ball(&mut world, grey, Vec3::new(3000.0, 0.0, 0.0));
        }
        world.set_haze(Some(Haze {
            bottom,
            takes: Bands([0.004, 0.005, 0.006, 0.008]),
            drops,
            ..Haze::fog(60.0).up_to(20.0, 20.0)
        }));
        let [seen, exact] = both(&gpu, &mut world, eye, [48, 48], [48, 512]);
        println!("{drops} µm, {bottom:?}, {far}: {seen:?} for {exact:?}");
        for (seen, exact) in seen.iter().zip(exact) {
            assert!(
                (seen / exact - 1.0).abs() < 0.05,
                "{drops} µm, {bottom:?}, {far}: {seen} for {exact}"
            );
        }
    }
}

/// A room full of haze with a lamp, or a window that the Sun or the sky shines through.
fn hazy_room(name: &str) -> World {
    let mut world = World::new();
    let wall = Matter::matte(Bands([0.6; 4]));
    let mut block = |size: Vec3, at: Vec3| {
        world
            .add(Mesh::block(size, 1.0), wall, Affine3A::from_translation(at))
            .expect("a block is fine");
    };
    // Floor, ceiling and three walls, and one with a hole of one metre.
    block(Vec3::new(4.0, 0.2, 5.0), Vec3::new(0.0, -0.1, 0.0));
    block(Vec3::new(4.0, 0.2, 5.0), Vec3::new(0.0, 3.1, 0.0));
    block(Vec3::new(4.0, 3.4, 0.2), Vec3::new(0.0, 1.5, 2.6));
    block(Vec3::new(4.0, 3.4, 0.2), Vec3::new(0.0, 1.5, -2.6));
    block(Vec3::new(0.2, 3.4, 5.0), Vec3::new(2.1, 1.5, 0.0));
    block(Vec3::new(0.2, 1.2, 5.0), Vec3::new(-2.1, 0.4, 0.0));
    block(Vec3::new(0.2, 1.2, 5.0), Vec3::new(-2.1, 2.6, 0.0));
    block(Vec3::new(0.2, 1.0, 2.0), Vec3::new(-2.1, 1.5, 1.5));
    block(Vec3::new(0.2, 1.0, 2.0), Vec3::new(-2.1, 1.5, -1.5));
    match name {
        "lamp" => {
            let mesh = Mesh::ball(0.1, 24);
            let lamp = Matter::lamp(Bands::of_heat(2700.0), 800.0, mesh.area());
            world
                .add(
                    mesh,
                    lamp,
                    Affine3A::from_translation(Vec3::new(0.5, 2.0, -0.5)),
                )
                .expect("a ball is fine");
        }
        "sun" => {
            let mut sky = Sky::even(Bands::NONE);
            sky.sun = Some(Sun {
                towards: Vec3::new(-1.0, 0.7, 0.1),
                light: Bands([5000.0; 4]),
                radius: 0.01,
            });
            world.set_sky(sky);
        }
        _ => world.set_sky(Sky::even(Bands([1000.0; 4]))),
    }
    world.set_haze(Some(Haze {
        takes: Bands([0.02, 0.01, 0.01, 0.004]),
        ..Haze::fog(15.0)
    }));
    world
}

fn photons_light_a_hazy_room(gpu: &GpuContext, name: &str, live: [u32; 2], exact: [u32; 2]) {
    let eye = Eye::towards(Vec3::new(0.8, 1.6, 2.3), Vec3::new(-0.3, 1.2, -1.0));
    let [seen, exact] = both(gpu, &mut hazy_room(name), eye, live, exact);
    println!("{name}: {seen:?} for {exact:?}");
    for (seen, exact) in seen.iter().zip(exact) {
        assert!(
            (seen / exact - 1.0).abs() < 0.07,
            "{name}: {seen} for {exact}"
        );
    }
}

#[test]
fn photons_light_haze_around_a_lamp() {
    photons_light_a_hazy_room(&gpu(), "lamp", [48, 48], [48, 512]);
}

/// Someone who stands still in a foggy room sees the same light for as long as they like. Boards go through many cells in
/// the air, and how large a part of each is free has to stay right.
#[test]
fn fog_stays_as_bright_as_it_was() {
    let gpu = gpu();
    let mut world = hazy_room("lamp");
    let board = Mesh::block(Vec3::new(0.03, 2.6, 0.4), 1.0);
    for i in 0..12 {
        let at = Vec3::new(0.3 * i as f32 - 1.7, 1.3, 0.3);
        world
            .add(
                board.clone(),
                Matter::matte(Bands([0.6; 4])),
                Affine3A::from_translation(at),
            )
            .expect("a block is fine");
    }
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let effort = Effort {
        photons: 1 << 13,
        coarse: 0.16,
        ..EFFORT
    };
    const SIDE: u32 = 16;
    let mut live = Live::new(&gpu, &stage, [SIDE; 2], effort).expect("it fits");
    let eye = Eye::towards(Vec3::new(0.8, 1.6, 2.3), Vec3::new(-0.3, 1.2, -1.0));
    // The mean light of some pictures, once so many others are gone.
    let mut picture = 0;
    let mut light_after = |others: u32| {
        let mut sum = 0.0;
        for i in 0..others + 256 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let jitter = [0.754_877_7, 0.569_840_3].map(|v| v * picture as f32);
            let jitter = jitter.map(|v| v - libm::floorf(v));
            live.encode(&gpu, &mut encoder, &stage, eye, jitter, 0.01)
                .expect("the stage is the same");
            gpu.queue.submit(Some(encoder.finish()));
            picture += 1;
            if i >= others {
                for pixel in read_float_texture(&gpu, live.light()).expect("the device works") {
                    sum += f64::from(pixel[1]) / f64::from(256 * SIDE * SIDE);
                }
            }
        }
        sum
    };
    let first = light_after(64);
    let last = light_after(1500);
    println!("{first} and then {last}");
    assert!((last / first - 1.0).abs() < 0.1, "{first} and then {last}");
}

/// Large drops send most of the light of the Sun ahead, and some of it only a few degrees aside. A pixel that finds such
/// light by a lucky ray must not be a bright dot. New cells in the air can still have about 30 times the usual light, but
/// what comes from the Sun had 260 times as much.
#[test]
fn the_sun_makes_no_bright_dots_in_fog() {
    let gpu = gpu();
    let mut world = World::new();
    let grey = Matter::matte(Bands([0.3; 4]));
    floor(&mut world, 0.0, grey);
    let mut sky = Sky::even(Bands([1000.0; 4]));
    // Just outside of the picture.
    sky.sun = Some(Sun {
        towards: Vec3::new(0.0, 0.55, -1.0),
        light: Bands([50_000.0; 4]),
        radius: 0.005,
    });
    world.set_sky(sky);
    world.set_haze(Some(Haze::fog(200.0)));
    let eye = Eye {
        fov: 0.5,
        ..Eye::towards(Vec3::new(0.0, 1.7, 0.0), Vec3::new(0.0, 1.8, -1.0))
    };
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let mut live = Live::new(&gpu, &stage, [48; 2], EFFORT).expect("it fits");
    let mut most: f32 = 0.0;
    for frame in 0..128 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], 0.0001)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if frame >= 32 {
            let seen = read_float_texture(&gpu, live.light()).expect("the device works");
            let mut light: Vec<f32> = seen.iter().map(|pixel| pixel[1]).collect();
            light.sort_by(f32::total_cmp);
            most = most.max(light[light.len() - 1] / light[light.len() / 2]);
        }
    }
    println!("the brightest pixel has {most} times the light of a usual one");
    assert!(most < 60.0, "{most}");
}

/// The light of many small pictures, what it should be, how far pixels are from it, and what the brightest one has. The last
/// two are over the light.
fn noise_in_fog(mut world: World, eye: Eye) -> [f64; 4] {
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let mut live = Live::new(&gpu, &stage, [48; 2], EFFORT).expect("it fits");
    let mut sum = 0.0;
    let mut squares = 0.0;
    let mut most: f32 = 0.0;
    for frame in 0..160 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], 0.01)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if frame >= 32 {
            for pixel in read_float_texture(&gpu, live.light()).expect("the device works") {
                sum += f64::from(pixel[1]) / f64::from(128 * 48 * 48);
                squares += f64::from(pixel[1] * pixel[1]) / f64::from(128 * 48 * 48);
                most = most.max(pixel[1]);
            }
        }
    }
    let mut picture = Reference::new(&gpu, &stage, [48; 2], eye, 1).expect("it fits");
    picture.run(&gpu, &stage, 400).expect("the device works");
    let exact = picture.read(&gpu).expect("the device works");
    let exact = exact.iter().map(|p| f64::from(p.to_xyz()[1])).sum::<f64>() / exact.len() as f64;
    let noise = (squares / (sum * sum) - 1.0).sqrt();
    [sum, exact, noise, f64::from(most) / sum]
}

/// A small lamp right beside what a pixel sees lights the fog there more than all others do. But most places on the way of
/// the pixel's ray are closer to those. Chosen by one of these places, the small one would come once in thousands of
/// pictures, and then as a flash.
#[test]
fn a_lamp_beside_the_view_does_not_flash_in_fog() {
    let mut world = World::new();
    floor(&mut world, -2.0, Matter::matte(Bands([0.1; 4])));
    let small = Mesh::ball(0.02, 12);
    let large = Mesh::ball(0.2, 12);
    let dim = Matter::lamp(Bands::ALL, 60.0, small.area());
    let bright = Matter::lamp(Bands::ALL, 2000.0, large.area());
    let mut lamp = |mesh: &Mesh, matter, at| {
        world
            .add(mesh.clone(), matter, Affine3A::from_translation(at))
            .expect("a ball is fine");
    };
    lamp(&small, dim, Vec3::new(0.35, 0.0, -3.0));
    for i in 0..8_u8 {
        let far = -8.0 - 4.0 * f32::from(i);
        lamp(&large, bright, Vec3::new(4.0, 1.0, far));
        lamp(&large, bright, Vec3::new(-4.0, 1.0, far));
    }
    world.set_haze(Some(Haze::fog(60.0)));
    let eye = Eye {
        fov: 0.2,
        ..Eye::towards(Vec3::ZERO, -Vec3::Z)
    };
    let [sum, exact, noise, most] = noise_in_fog(world, eye);
    println!("light {sum} for {exact}, noise {noise}, the brightest pixel {most}");
    assert!((sum / exact - 1.0).abs() < 0.05, "{sum} for {exact}");
    // 8.5 and 3300 when a place on the way chose the lamp.
    assert!(noise < 2.0, "{noise}");
    assert!(most < 200.0, "{most}");
}

/// The eye looks at a dark wall, and right behind that is a long tube, which also shines on the fog beside the way of the
/// eye. As a guess, it is by far the brightest lamp there. But it brings hardly any light, and rays have to go to the lamp
/// that does.
#[test]
fn a_tube_behind_a_wall_takes_no_rays_from_the_fog() {
    let ball = Mesh::ball(0.02, 12);
    let tube = Mesh::block(Vec3::new(0.02, 5.0, 0.02), 1.0);
    let lamp = Matter::lamp(Bands::ALL, 500.0, ball.area());
    let neon = Matter::lamp(Bands::ALL, 3000.0, tube.area());
    let all = [
        (ball, lamp, Vec3::new(0.6, 0.0, -2.0)),
        (
            Mesh::block(Vec3::new(3.0, 3.0, 0.4), 1.0),
            Matter::matte(Bands::NONE),
            Vec3::new(0.0, 0.0, -6.0),
        ),
        (tube, neon, Vec3::new(0.0, 0.5, -8.0)),
    ];
    let eye = Eye {
        fov: 0.2,
        ..Eye::towards(Vec3::ZERO, -Vec3::Z)
    };
    let [without, with] = [2, 3].map(|count| {
        let mut world = World::new();
        for (mesh, matter, at) in &all[..count] {
            world
                .add(mesh.clone(), *matter, Affine3A::from_translation(*at))
                .expect("the shape is fine");
        }
        world.set_haze(Some(Haze::fog(60.0)));
        noise_in_fog(world, eye)
    });
    println!(
        "light, exact light, noise and brightest pixel: {without:?} without the tube, {with:?} with it"
    );
    for [sum, exact, ..] in [without, with] {
        assert!((sum / exact - 1.0).abs() < 0.1, "{sum} for {exact}");
    }
    assert!(with[2] < 2.0 * without[2], "{} and {}", with[2], without[2]);
}

/// A dark hall in fog with a coloured window at its end, 20 m away, and fog in bright light behind that.
fn dark_hall() -> World {
    let mut world = World::new();
    let black = Matter::matte(Bands::NONE);
    let place = |x: f32, y: f32| Affine3A::from_translation(Vec3::new(x, y, -10.0));
    let pane = Matter {
        colour: Bands([0.2; 4]),
        thin: true,
        ..Matter::glass()
    };
    let window = Affine3A::from_translation(Vec3::new(0.0, 0.0, -20.0));
    for (mesh, matter, place) in [
        (
            Mesh::block(Vec3::new(4.0, 0.5, 20.0), 1.0),
            black,
            place(0.0, 1.25),
        ),
        (
            Mesh::block(Vec3::new(4.0, 0.5, 20.0), 1.0),
            black,
            place(0.0, -1.25),
        ),
        (
            Mesh::block(Vec3::new(0.5, 3.0, 20.0), 1.0),
            black,
            place(1.25, 0.0),
        ),
        (
            Mesh::block(Vec3::new(0.5, 3.0, 20.0), 1.0),
            black,
            place(-1.25, 0.0),
        ),
        (Mesh::wall(Vec2::splat(2.0), 1.0), black, Affine3A::IDENTITY),
        (Mesh::wall(Vec2::splat(2.0), 1.0), pane, window),
    ] {
        world.add(mesh, matter, place).expect("it is fine");
    }
    world.set_sky(Sky::even(Bands([1000.0; 4])));
    world.set_haze(Some(Haze::fog(40.0)));
    world
}

const DOWN_THE_HALL: Eye = Eye {
    fov: 0.05,
    at: Vec3::NEG_Z,
    ahead: Vec3::NEG_Z,
    up: Vec3::Y,
};

/// The light of each pixel in the next picture.
fn next(gpu: &GpuContext, live: &mut Live, stage: &Stage, eye: Eye) -> Vec<f64> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    live.encode(gpu, &mut encoder, stage, eye, [0.5; 2], 0.01)
        .expect("the stage is the same");
    gpu.queue.submit(Some(encoder.finish()));
    let seen = read_float_texture(gpu, live.light()).expect("the device works");
    seen.iter().map(|pixel| f64::from(pixel[1])).collect()
}

/// The mean of the light, and how far pixels are off from that on average, as a part of it.
fn mean_and_noise(lights: &[f64]) -> [f64; 2] {
    let whole = lights.iter().sum::<f64>() / lights.len() as f64;
    let squares = lights.iter().map(|v| (v / whole - 1.0) * (v / whole - 1.0));
    [whole, (squares.sum::<f64>() / lights.len() as f64).sqrt()]
}

/// Fog behind the coloured window of a dark hall is much brighter than the fog in front of it. A pixel looks at one of
/// both, and that has to be the one that brings the light.
#[test]
fn fog_shines_through_the_window_of_a_dark_hall() {
    let gpu = gpu();
    let mut world = dark_hall();
    let eye = DOWN_THE_HALL;
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let mut live = Live::new(&gpu, &stage, [32; 2], EFFORT).expect("it fits");
    let mut lights = vec![];
    for frame in 0..160 {
        let light = next(&gpu, &mut live, &stage, eye);
        if frame >= 64 {
            lights.extend(light);
        }
    }
    let mut picture = Reference::new(&gpu, &stage, [32; 2], eye, 1).expect("it fits");
    picture.run(&gpu, &stage, 1000).expect("the device works");
    let exact = picture.read(&gpu).expect("the device works");
    let exact = exact.iter().map(|p| f64::from(p.to_xyz()[1])).sum::<f64>() / exact.len() as f64;
    let [whole, noise] = mean_and_noise(&lights);
    println!("light {whole} for {exact}, noise {noise}");
    // Cells are as wide as a tenth of the window here, so it isn't exact.
    assert!((whole / exact - 1.0).abs() < 0.1, "{whole} for {exact}");
    // 1.74 when both counted the same.
    assert!(noise < 1.0, "{noise}");
}

/// While the eye comes closer, smaller cells take the place of larger ones in the fog behind the window. In the first
/// picture, none of them were there yet, and the fog seemed to be dark. So hardly any pixel looked at it, and the window was
/// black for a picture.
#[test]
fn a_window_does_not_go_out_while_the_eye_moves() {
    let gpu = gpu();
    let mut world = dark_hall();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let mut live = Live::new(&gpu, &stage, [32; 2], EFFORT).expect("it fits");
    let mut worst = 0.0_f64;
    for frame in 0..256_u16 {
        let walked = 0.08 * f32::from(frame.saturating_sub(64));
        let eye = Eye {
            at: Vec3::NEG_Z * (1.0 + walked),
            ..DOWN_THE_HALL
        };
        let light = next(&gpu, &mut live, &stage, eye);
        if frame >= 64 {
            let [whole, noise] = mean_and_noise(&light);
            if noise > worst {
                println!("after {walked} m: light {whole}, noise {noise}");
            }
            worst = worst.max(noise);
        }
    }
    assert!(worst < 1.5, "{worst}");
}

/// Outside of a dark hall, the Sun shines on fog. Rays of cells in the hall that fog turned outside to look right past the
/// Sun found 45 times as much as others there, and their cells glowed for a hundred pictures. So the fog in the hall looked
/// different in every run.
#[test]
#[ignore = "needs a graphics card with ray tracing hardware: make card-test"]
fn fog_in_a_hall_does_not_glow_by_chance_on_a_card() {
    // Sets of four runs say anything from 0.044 to 0.064.
    const RUNS: u32 = 16;
    const SIDE: u32 = 64;
    let gpu = GpuContext::new_headless_with_rays(false).expect("the card has ray queries");
    let mut world = World::new();
    let grey = Matter::matte(Bands([0.3; 4]));
    for (size, at) in [
        ([5.0, 0.5, 20.0], [0.0, -0.25, 0.0]),
        ([5.0, 0.5, 20.0], [0.0, 4.25, 0.0]),
        ([0.5, 5.0, 20.0], [2.25, 2.0, 0.0]),
        ([0.5, 5.0, 20.0], [-2.25, 2.0, 0.0]),
        ([5.0, 5.0, 0.5], [0.0, 2.0, 10.0]),
    ] {
        let wall = Mesh::block(size.into(), 1.0);
        world
            .add(wall, grey, Affine3A::from_translation(at.into()))
            .expect("a block is fine");
    }
    let mut sky = Sky::even(Bands([1000.0; 4]));
    sky.sun = Some(Sun {
        towards: Vec3::new(0.5, 0.8, 0.3),
        light: Bands([80_000.0; 4]),
        radius: 0.005,
    });
    world.set_sky(sky);
    world.set_haze(Some(Haze::fog(40.0)));
    let eye = Eye {
        fov: 0.9,
        ..Eye::towards(Vec3::new(0.0, 1.7, -4.0), Vec3::new(0.3, 1.7, 9.0))
    };
    let stage = Stage::new(&gpu, &mut world, Way::Hardware).expect("the world is fine");
    let effort = Effort {
        photons: 1 << 17,
        coarse: 0.05,
        fine: 0.25,
        remember: 64,
        cells: 1 << 19,
        learned: 0.8,
    };
    // Of blocks of 4x4 pixels.
    let count = (SIDE * SIDE / 16) as usize;
    let runs: Vec<Vec<f64>> = (0..RUNS)
        .map(|seed| {
            let mut live = Live::new(&gpu, &stage, [SIDE; 2], effort).expect("it fits");
            live.set_seed(seed);
            let mut blocks = vec![0.0; count];
            for frame in 0..264 {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], 0.01)
                    .expect("the stage is the same");
                gpu.queue.submit(Some(encoder.finish()));
                if frame >= 200 {
                    let seen = read_float_texture(&gpu, live.light()).expect("the device works");
                    for (i, pixel) in (0..).zip(&seen) {
                        let block = i / (4 * SIDE) * SIDE / 4 + i % SIDE / 4;
                        blocks[block as usize] += f64::from(pixel[1]) / 1024.0;
                    }
                }
            }
            blocks
        })
        .collect();
    let mut squares = 0.0;
    let mut most: f64 = 0.0;
    for i in 0..count {
        let mean = runs.iter().map(|run| run[i]).sum::<f64>() / f64::from(RUNS);
        for run in &runs {
            let off = run[i] / mean - 1.0;
            squares += off * off / ((RUNS as usize - 1) * count) as f64;
            most = most.max(off);
        }
    }
    let mut picture = Reference::new(&gpu, &stage, [SIDE; 2], eye, 1).expect("it fits");
    picture.run(&gpu, &stage, 4000).expect("the device works");
    let exact = picture.read(&gpu).expect("the device works");
    let exact = exact.iter().map(|p| f64::from(p.to_xyz()[1])).sum::<f64>() / exact.len() as f64;
    let light = runs.iter().flatten().sum::<f64>() / (RUNS as usize * count) as f64;
    let noise = squares.sqrt();
    println!("light {light:.1} for {exact:.1}, runs differ by {noise:.3}, at most {most:.3}");
    assert!((light / exact - 1.0).abs() < 0.06, "{light} for {exact}");
    // 0.052, and 0.064 when all rays count fully.
    assert!(noise < 0.06, "{noise}");
}

/// Few of the exact paths find the window, so that this takes hundreds of millions of them.
#[test]
#[ignore = "needs a graphics card with ray tracing hardware: make card-test"]
fn photons_light_haze_through_a_window_on_a_card() {
    let gpu = GpuContext::new_headless_with_rays(false).expect("the card has ray queries");
    for name in ["lamp", "sun", "sky"] {
        photons_light_a_hazy_room(&gpu, name, [200, 400], [256, 8000]);
    }
}

/// Fog of 60 m in the open, seen a few degrees beside what shines through it.
#[test]
#[ignore = "needs a graphics card with ray tracing hardware: make card-test"]
fn light_in_open_fog_is_right_on_a_card() {
    let gpu = GpuContext::new_headless_with_rays(false).expect("the card has ray queries");
    let eye = |up: f32, ahead: f32| Eye {
        fov: 0.12,
        ..Eye::towards(Vec3::new(0.0, 1.7, 0.0), Vec3::new(0.0, 1.7 + up, -ahead))
    };
    let mut low_sun = Sky::even(Bands::NONE);
    low_sun.sun = Some(Sun {
        towards: Vec3::new(0.0, 0.18, -1.0),
        light: Bands([50_000.0; 4]),
        radius: 0.005,
    });
    for (name, eye, sky) in [
        // Drops turn its light more than once on this way.
        ("a lamp 40 m away", eye(0.08, 1.0), Sky::even(Bands::NONE)),
        // It comes through more fog the lower it comes from.
        ("beside a low Sun", eye(0.08, 1.0), low_sun.clone()),
        ("the same behind glass", eye(0.08, 1.0), low_sun.clone()),
        ("away from it", eye(0.5, -1.0), low_sun),
        // It ends sharply at the ground.
        (
            "a sky over dark ground",
            eye(0.05, 1.0),
            Sky::from_fn(64, |towards| {
                Bands([if towards.y < 0.0 { 100.0 } else { 1000.0 }; 4])
            }),
        ),
    ] {
        let mut world = World::new();
        world.set_sky(sky);
        floor(&mut world, 0.0, Matter::matte(Bands([0.1; 4])));
        if name.contains("lamp") {
            let mesh = Mesh::ball(0.2, 24);
            let light = Matter::lamp(Bands::of_heat(2700.0), 8000.0, mesh.area());
            let at = Affine3A::from_translation(Vec3::new(0.0, 1.7, -40.0));
            world.add(mesh, light, at).expect("a ball is fine");
        }
        if name.contains("glass") {
            let pane = Mesh::block(Vec3::new(4.0, 3.0, 0.01), 1.0);
            let at = Affine3A::from_translation(Vec3::new(0.0, 1.5, -8.0));
            world
                .add(pane, Matter::glass(), at)
                .expect("a block is fine");
        }
        world.set_haze(Some(Haze::fog(60.0).down_to(0.0)));
        let [seen, exact] = both(&gpu, &mut world, eye, [96, 4000], [96, 2000]);
        println!("{name}: {:.3} ({seen:?} for {exact:?})", seen[1] / exact[1]);
        for (seen, exact) in seen.iter().zip(exact) {
            assert!(
                (seen / exact - 1.0).abs() < 0.06,
                "{name}: {seen} for {exact}"
            );
        }
    }
}

/// Thick fog mostly shows light that it has turned many times. Mistakes in it must not come back to it larger, or each
/// run would be as bright as chance has it.
#[test]
#[ignore = "needs a graphics card with ray tracing hardware: make card-test"]
fn thick_fog_is_as_bright_in_every_run_on_a_card() {
    let gpu = GpuContext::new_headless_with_rays(false).expect("the card has ray queries");
    let mut world = World::new();
    world.set_sky(Sky::even(Bands([1000.0; 4])));
    let grey = Matter::matte(Bands([0.4; 4]));
    floor(&mut world, 0.0, grey);
    small_ball(&mut world, grey, Vec3::new(0.0, 0.5, 0.0));
    world.set_haze(Some(Haze {
        takes: Bands([0.004; 4]),
        ..Haze::fog(15.0)
    }));
    let eye = Eye {
        fov: 0.7,
        ..Eye::towards(Vec3::new(0.3, 1.2, 1.8), Vec3::new(0.2, 0.4, 0.0))
    };
    let stage = Stage::new(&gpu, &mut world, Way::Hardware).expect("the world is fine");
    let light: Vec<f64> = (0..8)
        .map(|seed| {
            let mut live = Live::new(&gpu, &stage, [480, 300], Effort::default()).expect("it fits");
            live.set_seed(seed);
            let mut sum = 0.0;
            for frame in 0..250 {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let jitter = [0.754_877_7, 0.569_840_3].map(|v| v * frame as f32);
                let jitter = jitter.map(|v| v - libm::floorf(v));
                live.encode(&gpu, &mut encoder, &stage, eye, jitter, 0.01)
                    .expect("the stage is the same");
                gpu.queue.submit(Some(encoder.finish()));
                if frame >= 150 && frame % 4 == 0 {
                    let seen = read_float_texture(&gpu, live.light()).expect("the device works");
                    sum += seen.iter().map(|pixel| f64::from(pixel[1])).sum::<f64>();
                }
            }
            sum
        })
        .collect();
    let mean = light.iter().sum::<f64>() / light.len() as f64;
    println!("{:.3?}", light.iter().map(|v| v / mean).collect::<Vec<_>>());
    for seen in light {
        assert!((seen / mean - 1.0).abs() < 0.03, "{seen} for {mean}");
    }
}
