//! Smoke that is hot enough to shine, against formulas and against the exact tracer.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::{Affine3A, Quat, Vec2, Vec3};
use ferron_light::{
    Bands, Cells, Effort, Eye, Haze, Live, Matter, Mesh, Reference, Sky, Smoke, Stage, Way, World,
};
use ferron_view::spectrum::integrate_blackbody_xyz;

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
    brightest: 8.0,
};

/// The luminance of a black body in cd/m².
fn black(kelvins: f64) -> f64 {
    683.002 * integrate_blackbody_xyz(kelvins)[1]
}

/// The mean of a picture by photons while a game runs. `exposure` times it is about 1.
fn live(
    gpu: &GpuContext,
    stage: &Stage,
    eye: Eye,
    side: u32,
    frames: u32,
    exposure: f32,
) -> [f64; 3] {
    let mut live = Live::new(gpu, stage, [side; 2], EFFORT).expect("it fits");
    let mut sum = [0.0; 3];
    for frame in 0..32 + frames {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let jitter = [0.754_877_7, 0.569_840_3].map(|v| v * frame as f32);
        let jitter = jitter.map(|v| v - libm::floorf(v));
        live.encode(gpu, &mut encoder, stage, eye, jitter, exposure)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if frame >= 32 {
            for pixel in read_float_texture(gpu, live.light()).expect("the device works") {
                for i in 0..3 {
                    sum[i] += f64::from(pixel[i]);
                }
            }
        }
    }
    sum.map(|v| v / f64::from(side * side * frames))
}

/// The same by the exact tracer.
fn exact(gpu: &GpuContext, stage: &Stage, eye: Eye, side: u32, passes: u32) -> [f64; 3] {
    let mut picture = Reference::new(gpu, stage, [side; 2], eye, 1).expect("it fits");
    picture.set_most(1000);
    picture.run(gpu, stage, passes).expect("the device works");
    let pixels = picture.read(gpu).expect("the device works");
    let mut sum = [0.0; 3];
    for pixel in &pixels {
        let [x, y, z] = pixel.to_xyz();
        for (sum, part) in sum.iter_mut().zip([x / 0.95047, y, z / 1.08883]) {
            *sum += f64::from(part);
        }
    }
    sum.map(|v| v / pixels.len() as f64)
}

/// Black smoke that takes so much light on a metre.
fn soot(takes: f32) -> Haze {
    Haze {
        sends: Bands::NONE,
        takes: Bands([takes; 4]),
        ..Haze::fog(10.0)
    }
}

/// Smoke that is the same everywhere in a box.
fn even(kind: Haze, place: Affine3A, kelvins: f32) -> Smoke {
    Smoke {
        place,
        heat: vec![kelvins; 8 * 8 * 8],
        ..Smoke::new(kind, Vec3::ZERO, 1.0, [8; 3], vec![1.0; 8 * 8 * 8])
    }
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

/// A box that is a metre thick, seen from close by.
#[test]
fn hot_smoke_shines_by_its_heat_and_depth() {
    let gpu = gpu();
    for (kelvins, takes) in [(1200.0, 0.02), (1900.0, 1.0), (1900.0, 40.0), (3500.0, 1.0)] {
        let mut world = nearly_empty();
        let place = Affine3A::from_translation(Vec3::new(1.0, -0.5, -0.5));
        world.set_smoke(Some(even(soot(takes), place, kelvins)));
        let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
        let eye = Eye {
            fov: 0.05,
            ..Eye::towards(Vec3::ZERO, Vec3::X)
        };
        let bright = black(f64::from(kelvins)) * -libm::expm1(-f64::from(takes));
        let seen = integrate_blackbody_xyz(f64::from(kelvins));
        let want = [seen[0] / 0.95047, seen[1], seen[2] / 1.08883].map(|v| v / seen[1] * bright);
        for (name, found) in [
            ("exact", exact(&gpu, &stage, eye, 8, 2)),
            ("live", live(&gpu, &stage, eye, 8, 2, (1.0 / bright) as f32)),
        ] {
            println!("{kelvins} K, {takes}: {name} {found:?} for {want:?}");
            for i in 0..3 {
                assert!(
                    (found[i] - want[i]).abs() < 0.01 * want[i] + 0.002 * bright,
                    "{kelvins} K, {takes}: {name} has {found:?} for {want:?}"
                );
            }
        }
    }
}

/// How much light falls on a matte sheet next to a thin fire.
#[test]
fn fire_lights_what_is_around_it() {
    let gpu = gpu();
    let mut world = World::new();
    let grey = Matter::matte(Bands([0.5; 4]));
    world
        .add(Mesh::floor(Vec2::splat(0.1), 1.0), grey, Affine3A::IDENTITY)
        .expect("a sheet is fine");
    // Beside the sheet, half a metre up, and turned.
    let middle = Vec3::new(0.2, 0.5, 0.1);
    let (turn, sides) = (Quat::from_rotation_z(0.4), Vec3::new(0.3, 0.4, 0.2));
    let place =
        Affine3A::from_scale_rotation_translation(sides, turn, middle - turn * (0.5 * sides));
    world.set_smoke(Some(even(soot(0.1), place, 1800.0)));
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    // The sum over the fire, without the 1% that it takes back.
    let mut lux = 0.0;
    let count = 40;
    for i in 0..count * count * count {
        let at = Vec3::new(
            (i % count) as f32 + 0.5,
            (i / count % count) as f32 + 0.5,
            (i / (count * count)) as f32 + 0.5,
        ) / count as f32;
        let to = place.transform_point3(at);
        lux += f64::from(to.normalize().y / to.length_squared());
    }
    let volume = f64::from(sides.element_product());
    lux *= black(1800.0) * 0.1 * volume / f64::from(count * count * count);
    let want = 0.5 * lux / std::f64::consts::PI;
    let eye = Eye {
        fov: 0.02,
        ..Eye::towards(Vec3::new(-1.0, 1.0, 0.0), Vec3::ZERO)
    };
    let found = [
        exact(&gpu, &stage, eye, 16, 64)[1],
        live(&gpu, &stage, eye, 16, 64, (1.0 / want) as f32)[1],
    ];
    println!("{found:?} for {want} cd/m²");
    for found in found {
        assert!((found / want - 0.99).abs() < 0.015, "{found} for {want}");
    }
}

/// Lumps that a grid with 24 cells shows well.
fn lumps(at: Vec3, turn: f32) -> f32 {
    let wave = |v: f32, turn: f32| 0.5 + 0.5 * libm::sinf(9.0 * v + turn);
    wave(at.x, turn) * wave(at.y, 1.0 + 2.0 * turn) * wave(at.z, 2.0 - turn)
}

fn flames(kind: Haze, cells: [u32; 3], place: Affine3A) -> Smoke {
    let places: Vec<Vec3> = (0..cells[2])
        .flat_map(|z| (0..cells[1]).flat_map(move |y| (0..cells[0]).map(move |x| [x, y, z])))
        .map(|at| {
            Vec3::from_array(std::array::from_fn(|i| {
                (at[i] as f32 + 0.5) / cells[i] as f32
            }))
        })
        .collect();
    let much = places.iter().map(|at| 3.0 * lumps(*at, 0.0)).collect();
    Smoke {
        place,
        heat: places
            .iter()
            .map(|at| 900.0 + 1200.0 * lumps(*at, 1.0) * (1.0 - at.y))
            .collect(),
        ..Smoke::new(kind, Vec3::ZERO, 1.0, cells, much)
    }
}

/// A fire with thick grey smoke in a room with coloured walls and a mirror.
#[test]
fn photons_bring_the_light_of_a_fire_around() {
    let gpu = gpu();
    let mut world = World::new();
    let paint = |colour| Matter::matte(Bands::of_colour(colour));
    let wall = |world: &mut World, matter: Matter, turn: Quat, at: Vec3| {
        world
            .add(
                Mesh::floor(Vec2::splat(4.0), 1.0),
                matter,
                Affine3A::from_rotation_translation(turn, at),
            )
            .expect("a wall is fine");
    };
    let quarter = std::f32::consts::FRAC_PI_2;
    let white = paint([0.7; 3]);
    let red = paint([0.7, 0.2, 0.1]);
    wall(&mut world, white, Quat::IDENTITY, Vec3::ZERO);
    wall(
        &mut world,
        white,
        Quat::from_rotation_x(2.0 * quarter),
        Vec3::Y * 2.5,
    );
    wall(
        &mut world,
        red,
        Quat::from_rotation_z(-quarter),
        Vec3::X * -2.0,
    );
    wall(
        &mut world,
        white,
        Quat::from_rotation_z(quarter),
        Vec3::X * 2.0,
    );
    wall(
        &mut world,
        white,
        Quat::from_rotation_x(quarter),
        Vec3::Z * -2.0,
    );
    wall(
        &mut world,
        white,
        Quat::from_rotation_x(-quarter),
        Vec3::Z * 2.0,
    );
    let kind = Haze {
        sends: Bands([0.8; 4]),
        takes: Bands([0.8; 4]),
        drops: 0.5,
        ..Haze::fog(10.0)
    };
    let place = Affine3A::from_scale_rotation_translation(
        Vec3::new(1.0, 1.6, 1.0),
        Quat::from_rotation_y(0.3),
        Vec3::new(-1.2, 0.05, -0.8),
    );
    world.set_smoke(Some(flames(kind, [24; 3], place)));
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let fire = Eye {
        fov: 0.9,
        ..Eye::towards(Vec3::new(1.6, 1.4, 1.7), Vec3::new(-0.5, 0.8, -0.2))
    };
    // Only what it lights.
    let floor = Eye {
        fov: 0.9,
        ..Eye::towards(Vec3::new(0.0, 1.4, 0.5), Vec3::new(1.8, 0.3, 1.8))
    };
    for (name, eye) in [("fire", fire), ("floor", floor)] {
        let want = exact(&gpu, &stage, eye, 48, 256);
        let seen = live(&gpu, &stage, eye, 48, 64, (0.5 / want[1]) as f32);
        println!("{name}: {seen:?} for {want:?}, {}", seen[1] / want[1]);
        assert!(
            (0..3).all(|i| (seen[i] - want[i]).abs() < 0.04 * want[i] + 0.01 * want[1]),
            "{name}: {seen:?} for {want:?}"
        );
    }
}

/// The cells of a simulation on the graphics card, with smoke for each kilogram of air and heat over a cold room.
#[test]
fn fire_can_come_from_a_buffer() {
    let gpu = gpu();
    let mut world = nearly_empty();
    world.set_sky(Sky::even(Bands::NONE));
    let place = Affine3A::from_translation(Vec3::new(1.0, -0.5, -0.5));
    let smoke = flames(soot(1.0), [12, 10, 8], place);
    let eye = Eye {
        fov: 0.5,
        ..Eye::towards(Vec3::ZERO, Vec3::X)
    };
    world.set_smoke(Some(smoke.clone()));
    let mut stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let want = exact(&gpu, &stage, eye, 16, 2);

    let cells: Vec<[f32; 4]> = smoke
        .much
        .iter()
        .zip(&smoke.heat)
        .map(|(much, heat)| [much * heat / 290.0, 7.0, heat / 290.0 - 1.0, 5.0])
        .collect();
    world.set_smoke(Some(Smoke {
        much: vec![],
        heat: vec![],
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
    let of = Cells {
        heat: Some(2),
        kelvins: [290.0; 2],
        by_mass: true,
        ..Cells::cold(4)
    };
    stage
        .pour_smoke(&gpu, &mut encoder, &buffer, of)
        .expect("there is smoke");
    gpu.queue.submit(Some(encoder.finish()));
    let seen = exact(&gpu, &stage, eye, 16, 2);
    println!("{seen:?} for {want:?}");
    assert!(want[1] > 1.0);
    assert!((0..3).all(|i| (seen[i] / want[i] - 1.0).abs() < 1e-3));

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let wrong = Cells {
        heat: Some(4),
        ..of
    };
    assert!(
        stage
            .pour_smoke(&gpu, &mut encoder, &buffer, wrong)
            .is_err(),
        "a cell has only four numbers"
    );
}
