//! Light of the sky and the Sun while they change, and through thin clouds.

use std::sync::Arc;

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::{
    Air, AirKind, Bands, Clouds, Effort, Eye, Haze, Live, Matter, Mesh, Moment, Reference, Sky,
    Stage, Sun, Way, World,
};
use glam::{Affine3A, Vec2, Vec3};

const SIZE: [u32; 2] = [64, 48];
const EFFORT: Effort = Effort {
    photons: 1 << 14,
    coarse: 0.04,
    fine: 0.25,
    remember: 64,
    cells: 1 << 16,
    learned: 0.8,
};

/// Pictures from one sky to the other, unless a cloud is faster.
const LONG: u32 = 120;

/// The Sun comes out of a cloud, and the west gets brighter.
fn ends() -> [Arc<Sky>; 2] {
    [(6_000.0, 0.0), (60_000.0, 500.0)].map(|(sun, west)| {
        let mut sky = Sky::from_fn(16, |along| {
            let light = 900.0 + 400.0 * along.y + west * (-along.x).max(0.0);
            Bands([0.8, 0.9, 1.0, 1.2]) * light
        });
        sky.sun = Some(Sun {
            towards: Vec3::new(0.5, 0.8, 0.3),
            light: Bands([1.1, 1.0, 1.0, 0.8]) * sun,
            radius: 0.005,
        });
        Arc::new(sky)
    })
}

/// Some pictures. `shares` says for each how far the sky is on its way from one to the other, and whether it counts.
/// Returns the light in each block of 16x16 pixels, over all pictures that count.
fn play(
    gpu: &GpuContext,
    way: Way,
    make: fn() -> (World, Eye),
    ends: &[Arc<Sky>; 2],
    shares: &[(f32, bool)],
) -> Vec<f64> {
    let (mut world, eye) = make();
    world.set_sky_between(&ends[0], &ends[1], shares[0].0);
    let mut stage = Stage::new(gpu, &mut world, way).expect("the world is fine");
    let mut live = Live::new(gpu, &stage, SIZE, EFFORT).expect("it fits");
    let mut blocks = vec![0.0; (SIZE[0] * SIZE[1] / 256) as usize];
    for (frame, (share, counts)) in shares.iter().enumerate() {
        world.set_sky_between(&ends[0], &ends[1], *share);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        stage
            .update(gpu, &mut encoder, &mut world)
            .expect("there is enough room");
        let jitter = [0.754_877_7, 0.569_840_3].map(|v| v * frame as f32);
        let jitter = jitter.map(|v| v - libm::floorf(v));
        live.encode(gpu, &mut encoder, &stage, eye, jitter, 0.001)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if *counts {
            let seen = read_float_texture(gpu, live.light()).expect("the device works");
            for (i, pixel) in (0..).zip(&seen) {
                let (x, y) = (i % SIZE[0] / 16, i / SIZE[0] / 16);
                blocks[(y * SIZE[0] / 16 + x) as usize] += f64::from(pixel[1]);
            }
        }
    }
    let count = shares.iter().filter(|(_, counts)| *counts).count() as f64;
    blocks.iter().map(|sum| sum / (256.0 * count)).collect()
}

/// A yard in fog, with a wall that keeps the Sun away from a part of it.
fn yard() -> (World, Eye) {
    let mut world = World::new();
    let mut add = |mesh, light: f32, at| {
        let matter = Matter::matte(Bands([light; 4]));
        world
            .add(mesh, matter, Affine3A::from_translation(at))
            .expect("it is fine");
    };
    add(Mesh::floor(Vec2::splat(20.0), 1.0), 0.4, Vec3::ZERO);
    let wall = Mesh::block(Vec3::new(0.3, 3.0, 8.0), 1.0);
    add(wall, 0.6, Vec3::new(2.0, 1.5, 0.0));
    world.set_haze(Some(Haze::fog(20.0)));
    let eye = Eye::towards(Vec3::new(-2.0, 1.6, 5.0), Vec3::new(1.0, 1.2, 0.0));
    (world, eye)
}

/// A room with a hole in its roof. The eye looks at a corner where the Sun never shines.
fn room() -> (World, Eye) {
    let mut world = World::new();
    for (size, at) in [
        ([5.0, 0.2, 5.0], [0.0, -0.1, 0.0]),
        ([5.0, 2.6, 0.2], [0.0, 1.3, -2.5]),
        ([5.0, 2.6, 0.2], [0.0, 1.3, 2.5]),
        ([0.2, 2.6, 5.0], [-2.5, 1.3, 0.0]),
        ([0.2, 2.6, 5.0], [2.5, 1.3, 0.0]),
        ([5.0, 0.2, 2.0], [0.0, 2.7, -1.5]),
        ([5.0, 0.2, 2.0], [0.0, 2.7, 1.5]),
        ([2.0, 0.2, 1.0], [-1.5, 2.7, 0.0]),
        ([2.0, 0.2, 1.0], [1.5, 2.7, 0.0]),
    ] {
        let mesh = Mesh::block(size.into(), 1.0);
        let matter = Matter::matte(Bands([0.6; 4]));
        world
            .add(mesh, matter, Affine3A::from_translation(at.into()))
            .expect("it is fine");
    }
    let eye = Eye::towards(Vec3::new(-1.0, 1.4, 1.5), Vec3::new(1.5, 1.8, -2.0));
    (world, eye)
}

/// The Sun gets ten times as bright within so many pictures, or as dark again. A picture in between, or the first ones after
/// that, have to look as if the sky had always been like that. `from` and `share` say where the sky begins, and which
/// picture it is. The last numbers are pictures to wait, and to look at.
fn keeps_up(
    gpu: &GpuContext,
    way: Way,
    make: fn() -> (World, Eye),
    long: u32,
    [from, share]: [f32; 2],
    [wait, count]: [usize; 2],
) {
    let mut moving = vec![(from, false); wait];
    for i in 1..=long {
        let part = i as f32 / long as f32;
        let now = if from == 0.0 { part } else { 1.0 - part };
        let off = (now - share) * (1.0 - 2.0 * from);
        if off < 0.0501 {
            // After a jump, a picture still shows what cells knew before it.
            moving.push((now, off > -0.0501 && long == LONG));
        }
    }
    if long < LONG {
        moving.extend([(share, true); 12]);
    }
    let mut still = vec![(share, false); wait];
    still.extend(vec![(share, true); count]);
    let ends = ends();
    let [seen, want] = [&moving, &still].map(|shares| play(gpu, way, make, &ends, shares));
    let whole = seen.iter().sum::<f64>() / want.iter().sum::<f64>();
    let mut off: Vec<f64> = (seen.iter().zip(&want)).map(|(a, b)| a / b - 1.0).collect();
    off.sort_by(f64::total_cmp);
    let [least, most] = [off[0], off[off.len() - 1]];
    println!("from {from} at {share}: {whole:.3}, blocks {least:+.3} to {most:+.3}");
    assert!((whole - 1.0).abs() < 0.06, "light is late: {whole}");
    assert!(least > -0.2 && most < 0.2);
}

#[test]
fn light_keeps_up_with_the_sky() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    keeps_up(&gpu, Way::Tree, yard, LONG, [0.0, 0.5], [60, 40]);
    keeps_up(&gpu, Way::Tree, room, LONG, [1.0, 0.1], [60, 40]);
    // In a single picture.
    keeps_up(&gpu, Way::Tree, room, 1, [0.0, 1.0], [60, 40]);
}

#[test]
#[ignore = "needs a graphics card with ray tracing hardware: make card-test"]
fn light_keeps_up_with_the_sky_on_a_card() {
    let gpu = GpuContext::new_headless_with_rays(false).expect("the card has ray queries");
    for make in [yard, room] {
        for from in [[0.0, 0.5], [0.0, 0.9], [1.0, 0.5], [1.0, 0.1]] {
            keeps_up(&gpu, Way::Hardware, make, LONG, from, [120, 120]);
        }
    }
    // In a single picture. Fog is 10% off for a second then.
    for from in [[0.0, 1.0], [1.0, 0.0]] {
        keeps_up(&gpu, Way::Hardware, room, 1, from, [120, 120]);
    }
}

/// Two walls and a ground in the light of the Sun behind a thin cloud, which sends half of it on by a degree or two.
fn behind_a_cloud(haze: Option<Haze>) -> (World, Eye) {
    let air = Air::new(AirKind::default());
    let clouds = Clouds {
        cover: 1.0,
        depth: 1.5,
        ..Clouds::default()
    };
    let mut world = World::new();
    world.set_sky(air.sky_with(&Moment::sun_at(0.6, 1.0), 0.0, Some(&clouds)));
    world.set_haze(haze);
    let sun = world.sky().sun.expect("it is day").towards;
    // The Sun is behind the eye, and one wall stands in the light of the other.
    let flat = Vec3::new(sun.x, 0.0, sun.z).normalize();
    let mut add = |mesh, light: f32, place| {
        let matter = Matter::matte(Bands([light; 4]));
        world.add(mesh, matter, place).expect("it is fine");
    };
    let turned = Affine3A::from_rotation_y(libm::atan2f(flat.x, flat.z));
    add(Mesh::floor(Vec2::splat(30.0), 1.0), 0.3, Affine3A::IDENTITY);
    let wall = Mesh::block(Vec3::new(6.0, 4.0, 0.2), 1.0);
    let at = Affine3A::from_translation(Vec3::new(0.0, 2.0, -3.0));
    add(wall, 0.6, turned * at);
    let post = Mesh::block(Vec3::new(0.5, 2.5, 0.5), 1.0);
    let at = Affine3A::from_translation(Vec3::new(-0.8, 1.25, 0.0));
    add(post, 0.6, turned * at);
    let eye = Eye::towards(6.0 * flat + Vec3::Y * 1.6, Vec3::Y * 1.2);
    (world, eye)
}

/// The sky next to the Sun is thousands of times as bright as elsewhere then. Light is as exact paths say, and no pixel
/// is a bright dot because one of its rays found that place.
fn thin_clouds_make_no_dots(
    gpu: &GpuContext,
    way: Way,
    haze: Option<Haze>,
    pictures: usize,
    passes: u32,
) {
    let (mut world, eye) = behind_a_cloud(haze);
    let mut stage = Stage::new(gpu, &mut world, way).expect("the world is fine");
    let mut exact = Reference::new(gpu, &stage, SIZE, eye, 1).expect("it fits");
    exact.run(gpu, &stage, passes).expect("the device works");
    let exact: Vec<f64> = (exact.read(gpu).expect("the device works").iter())
        .map(|pixel| f64::from(pixel.luminance()))
        .collect();
    let mut live = Live::new(gpu, &stage, SIZE, EFFORT).expect("it fits");
    let mut sums = vec![0.0; exact.len()];
    let mut dots = 0;
    for frame in 0..60 + pictures {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        stage
            .update(gpu, &mut encoder, &mut world)
            .expect("there is enough room");
        let jitter = [0.754_877_7, 0.569_840_3].map(|v| v * frame as f32);
        let jitter = jitter.map(|v| v - libm::floorf(v));
        live.encode(gpu, &mut encoder, &stage, eye, jitter, 0.001)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if frame >= 60 {
            let seen = read_float_texture(gpu, live.light()).expect("the device works");
            for ((sum, seen), want) in sums.iter_mut().zip(&seen).zip(&exact) {
                *sum += f64::from(seen[1]) / pictures as f64;
                dots += u32::from(f64::from(seen[1]) > 8.0 * want);
            }
        }
    }
    let blocks = |light: &[f64]| {
        let mut blocks = vec![0.0; (SIZE[0] * SIZE[1] / 256) as usize];
        for (i, light) in (0..).zip(light) {
            let (x, y) = (i % SIZE[0] / 16, i / SIZE[0] / 16);
            blocks[(y * SIZE[0] / 16 + x) as usize] += light / 256.0;
        }
        blocks
    };
    let whole = sums.iter().sum::<f64>() / exact.iter().sum::<f64>();
    let mut off: Vec<f64> = (blocks(&sums).iter().zip(blocks(&exact)))
        .map(|(a, b)| a / b - 1.0)
        .collect();
    off.sort_by(f64::total_cmp);
    let [least, most] = [off[0], off[off.len() - 1]];
    println!(
        "{whole:.3} of the exact light, blocks {least:+.3} to {most:+.3}, {:.2} dots in a picture",
        f64::from(dots) / pictures as f64
    );
    assert!((whole - 1.0).abs() < 0.05 && least > -0.12 && most < 0.12);
    assert!(f64::from(dots) < 0.5 * pictures as f64);
}

#[test]
fn light_through_thin_clouds_is_right() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    thin_clouds_make_no_dots(&gpu, Way::Tree, None, 60, 64);
}

#[test]
#[ignore = "needs a graphics card with ray tracing hardware: make card-test"]
fn light_through_thin_clouds_is_right_on_a_card() {
    let gpu = GpuContext::new_headless_with_rays(false).expect("the card has ray queries");
    thin_clouds_make_no_dots(&gpu, Way::Hardware, None, 400, 1024);
    thin_clouds_make_no_dots(&gpu, Way::Hardware, Some(Haze::fog(60.0)), 400, 1024);
}
