//! Light in smoke with a shape, against formulas and against the exact tracer.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::{Affine3A, Quat, Vec3};
use ferron_light::{
    Bands, Cells, Effort, Eye, Haze, Live, Matter, Mesh, Reference, Sky, Smoke, Stage, Way, World,
};

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

const EFFORT: Effort = Effort {
    photons: 1 << 15,
    coarse: 0.04,
    fine: 0.25,
    remember: 64,
    cells: 1 << 16,
    learned: 0.8,
};

/// The mean luminance of a picture by photons while a game runs.
fn live(gpu: &GpuContext, stage: &Stage, eye: Eye, side: u32, frames: u32) -> f64 {
    let mut live = Live::new(gpu, stage, [side; 2], EFFORT).expect("it fits");
    let mut sum = 0.0;
    for frame in 0..32 + frames {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let jitter = [0.754_877_7, 0.569_840_3].map(|v| v * frame as f32);
        let jitter = jitter.map(|v| v - libm::floorf(v));
        live.encode(gpu, &mut encoder, stage, eye, jitter, 0.01)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if frame >= 32 {
            for pixel in read_float_texture(gpu, live.light()).expect("the device works") {
                sum += f64::from(pixel[1]);
            }
        }
    }
    sum / f64::from(side * side * frames)
}

/// The same by the exact tracer.
fn exact(gpu: &GpuContext, stage: &Stage, eye: Eye, side: u32, passes: u32) -> f64 {
    let mut picture = Reference::new(gpu, stage, [side; 2], eye, 1).expect("it fits");
    picture.run(gpu, stage, passes).expect("the device works");
    let pixels = picture.read(gpu).expect("the device works");
    let sum: f64 = pixels.iter().map(|p| f64::from(p.luminance())).sum();
    sum / pixels.len() as f64
}

/// What `World` needs to have something in it, far behind the eye.
fn nearly_empty() -> World {
    let mut world = World::new();
    world
        .add(
            Mesh::ball(0.1, 8),
            Matter::matte(Bands::ALL),
            Affine3A::from_translation(Vec3::new(-20.0, 0.0, 0.0)),
        )
        .expect("a ball is fine");
    world
}

/// Lumps that a grid with 24 cells shows well.
fn lumps(at: Vec3) -> f32 {
    let wave = |v: f32, turn: f32| 0.5 + 0.5 * libm::sinf(9.0 * v + turn);
    3.0 * wave(at.x, 0.0) * wave(at.y, 1.0) * wave(at.z, 2.0)
}

fn lumpy(kind: Haze, cells: [u32; 3], place: Affine3A) -> Smoke {
    let much: Vec<f32> = (0..cells[2])
        .flat_map(|z| (0..cells[1]).flat_map(move |y| (0..cells[0]).map(move |x| [x, y, z])))
        .map(|at| {
            let part = |i: usize| (at[i] as f32 + 0.5) / cells[i] as f32;
            lumps(Vec3::new(part(0), part(1), part(2)))
        })
        .collect();
    Smoke {
        place,
        ..Smoke::new(kind, Vec3::ZERO, 1.0, cells, much)
    }
}

/// How much of the sky is left behind black smoke in a box that is turned, against a sum over the way.
#[test]
fn smoke_takes_light_away_as_its_cells_say() {
    let gpu = gpu();
    let mut world = nearly_empty();
    world.set_sky(Sky::even(Bands::ALL));
    let kind = Haze {
        sends: Bands::NONE,
        takes: Bands([0.8; 4]),
        ..Haze::fog(10.0)
    };
    let place = Affine3A::from_scale_rotation_translation(
        Vec3::new(2.0, 1.5, 1.0),
        Quat::from_rotation_y(0.5) * Quat::from_rotation_x(0.3),
        Vec3::new(2.0, -0.7, -0.6),
    );
    world.set_smoke(Some(lumpy(kind, [48, 40, 32], place)));
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let middle = place.transform_point3(Vec3::splat(0.5));
    let white = f64::from(Bands::ALL.luminance());
    for (name, from, to) in [
        ("through the middle", Vec3::ZERO, middle),
        ("from the inside", middle, Vec3::new(9.0, 3.0, 1.0)),
        ("past it", Vec3::ZERO, Vec3::new(0.0, 1.0, 0.2)),
    ] {
        let eye = Eye {
            fov: 1e-3,
            ..Eye::towards(from, to)
        };
        let steps = 20_000;
        let along = (to - from).normalize();
        let depth: f64 = (0..steps)
            .map(|i| from + along * (10.0 * (i as f32 + 0.5) / steps as f32))
            .map(|at| place.inverse().transform_point3(at))
            .filter(|at| at.cmpge(Vec3::ZERO).all() && at.cmple(Vec3::ONE).all())
            .map(|at| f64::from(lumps(at)) * 10.0 / f64::from(steps))
            .sum();
        let want = libm::exp(-0.8 * depth);
        let seen = [
            exact(&gpu, &stage, eye, 8, 4) / white,
            live(&gpu, &stage, eye, 8, 4) / white,
        ];
        println!("{name}: {seen:?} for {want}");
        for seen in seen {
            assert!(
                (seen / want - 1.0).abs() < 0.01,
                "{name}: {seen} for {want}"
            );
        }
    }
}

/// White smoke of any shape can't be seen under a sky that is the same everywhere.
#[test]
fn white_smoke_vanishes_under_a_white_sky() {
    let gpu = gpu();
    let mut world = nearly_empty();
    world.set_sky(Sky::even(Bands::ALL));
    let kind = Haze {
        sends: Bands([1.5; 4]),
        drops: 2.0,
        ..Haze::fog(10.0)
    };
    let place = Affine3A::from_scale_rotation_translation(
        Vec3::splat(2.0),
        Quat::from_rotation_y(0.4),
        Vec3::new(2.0, -1.0, -1.0),
    );
    world.set_smoke(Some(lumpy(kind, [24; 3], place)));
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let eye = Eye {
        fov: 0.6,
        ..Eye::towards(Vec3::ZERO, place.transform_point3(Vec3::splat(0.5)))
    };
    let white = f64::from(Bands::ALL.luminance());
    let seen = exact(&gpu, &stage, eye, 16, 64) / white;
    let played = live(&gpu, &stage, eye, 32, 64) / white;
    println!("{seen} and {played}");
    assert!((seen - 1.0).abs() < 0.005, "{seen}");
    assert!((played - 1.0).abs() < 0.03, "{played}");
}

/// A room with a lamp in it, and a cloud of smoke next to that.
#[test]
fn photons_light_smoke_as_the_exact_tracer_does() {
    let gpu = gpu();
    let mut world = World::new();
    world
        .add(
            Mesh::block(Vec3::new(4.0, 2.5, 4.0), 1.0).inside_out(),
            Matter::matte(Bands([0.6; 4])),
            Affine3A::from_translation(Vec3::Y * 1.25),
        )
        .expect("a room is fine");
    let mesh = Mesh::ball(0.12, 24);
    let lamp = Matter::lamp(Bands::of_heat(2700.0), 800.0, mesh.area());
    world
        .add(
            mesh,
            lamp,
            Affine3A::from_translation(Vec3::new(0.9, 1.8, 0.4)),
        )
        .expect("a ball is fine");
    let kind = Haze {
        sends: Bands([1.2; 4]),
        takes: Bands([0.1; 4]),
        drops: 0.5,
        ..Haze::fog(10.0)
    };
    let place = Affine3A::from_scale_rotation_translation(
        Vec3::new(1.5, 1.8, 1.5),
        Quat::IDENTITY,
        Vec3::new(-1.0, 0.1, -0.8),
    );
    world.set_smoke(Some(lumpy(kind, [24; 3], place)));
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let eye = Eye {
        fov: 0.9,
        ..Eye::towards(Vec3::new(1.6, 1.4, 1.7), Vec3::new(-0.3, 1.0, 0.0))
    };
    let want = exact(&gpu, &stage, eye, 48, 128);
    let seen = live(&gpu, &stage, eye, 48, 64);
    println!("{seen} for {want}, {}", seen / want);
    assert!((seen / want - 1.0).abs() < 0.05, "{seen} for {want}");
}

/// The same in fog, which is made of something else.
#[test]
fn smoke_and_fog_can_be_at_the_same_place() {
    let gpu = gpu();
    let mut world = World::new();
    world
        .add(
            Mesh::block(Vec3::new(4.0, 2.5, 4.0), 1.0).inside_out(),
            Matter::matte(Bands([0.6; 4])),
            Affine3A::from_translation(Vec3::Y * 1.25),
        )
        .expect("a room is fine");
    let mesh = Mesh::ball(0.12, 24);
    let lamp = Matter::lamp(Bands::of_heat(2700.0), 800.0, mesh.area());
    let at = Affine3A::from_translation(Vec3::new(0.9, 1.8, 0.4));
    world.add(mesh, lamp, at).expect("a ball is fine");
    world.set_haze(Some(Haze::fog(8.0)));
    let place = Affine3A::from_scale_rotation_translation(
        Vec3::new(1.5, 1.8, 1.5),
        Quat::from_rotation_y(0.2),
        Vec3::new(-1.0, 0.1, -0.8),
    );
    // Dark and a little brown.
    let kind = Haze {
        sends: Bands([0.2, 0.3, 0.5, 0.5]),
        takes: Bands([1.2, 1.1, 0.9, 0.9]),
        drops: 0.3,
        ..Haze::fog(10.0)
    };
    world.set_smoke(Some(lumpy(kind, [24; 3], place)));
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let eye = Eye {
        fov: 0.9,
        ..Eye::towards(Vec3::new(1.6, 1.4, 1.7), Vec3::new(-0.3, 1.0, 0.0))
    };
    let want = exact(&gpu, &stage, eye, 48, 128);
    // A ray that fog turns right beside the lamp brings much, so the mean of 64 pictures is off by up to 11% by chance.
    let seen = live(&gpu, &stage, eye, 48, 256);
    println!("{seen} for {want}, {}", seen / want);
    assert!((seen / want - 1.0).abs() < 0.06, "{seen} for {want}");
}

/// Smoke from a buffer on the graphics card, such as that of a simulation, is the same smoke.
#[test]
fn smoke_can_come_from_a_buffer() {
    let gpu = gpu();
    let mut world = nearly_empty();
    world.set_sky(Sky::even(Bands::ALL));
    let kind = Haze {
        sends: Bands::NONE,
        takes: Bands([1.0; 4]),
        ..Haze::fog(10.0)
    };
    let place = Affine3A::from_translation(Vec3::new(2.0, -0.5, -0.5));
    let smoke = lumpy(kind, [12, 10, 8], place);
    let eye = Eye {
        fov: 0.3,
        ..Eye::towards(Vec3::ZERO, Vec3::X)
    };
    world.set_smoke(Some(smoke.clone()));
    let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let want = exact(&gpu, &stage, eye, 16, 2);

    let cells: Vec<[f32; 4]> = smoke.much.iter().map(|v| [*v, 300.0, 1.0, 2.0]).collect();
    world.set_smoke(Some(Smoke {
        much: vec![],
        ..smoke
    }));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    stage
        .update(&gpu, &mut encoder, &mut world)
        .expect("the world is fine");
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size_of_val(cells.as_slice()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.record_write(&mut encoder, &buffer, &cells);
    stage
        .pour_smoke(&gpu, &mut encoder, &buffer, Cells::cold(4))
        .expect("there is smoke");
    gpu.queue.submit(Some(encoder.finish()));
    let seen = exact(&gpu, &stage, eye, 16, 2);
    assert_eq!(seen, want);
    assert!(want < 0.9 * f64::from(Bands::ALL.luminance()), "{want}");

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    assert!(
        stage
            .pour_smoke(&gpu, &mut encoder, &buffer, Cells::cold(5))
            .is_err(),
        "the buffer is too small for that"
    );
}
