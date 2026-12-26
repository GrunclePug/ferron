//! The live light compared with formulas and with the exact tracer.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::{Affine3A, Quat, Vec3};
use ferron_light::{
    Bands, Effort, Eye, Live, Matter, Mesh, Metal, Reference, Sky, Stage, Sun, Thing, Way, World,
};

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Less work than for a game, for a processor that draws in place of a graphics card.
const EFFORT: Effort = Effort {
    photons: 1 << 14,
    coarse: 0.06,
    fine: 2.5,
    remember: 64,
    cells: 1 << 14,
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

/// In a closed box whose walls all shine and reflect, every ray is as bright as the sum of a series.
#[test]
fn light_adds_up_in_a_closed_box() {
    std::thread::scope(|scope| {
        for part in [0.2_f32, 0.5, 0.8] {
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
                let gpu = gpu();
                let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
                let mut live = Live::new(&gpu, &stage, [48, 48], EFFORT).expect("it fits");
                let eye = Eye::towards(Vec3::ZERO, Vec3::new(1.0, 0.2, 0.3));
                let mut sum = 0.0;
                for picture in 0..40 {
                    let light = next(&gpu, &mut live, &stage, eye);
                    if picture >= 16 {
                        sum += mean(&light) / 24.0;
                    }
                }
                let found = sum / f64::from(Bands::ALL.luminance());
                let want = f64::from(1.0 / (1.0 - part));
                println!("{part}: {found} instead of {want}");
                assert!((found / want - 1.0).abs() < 0.01, "{found} for {want}");
            });
        }
    });
}

#[path = "../examples/compare/rooms.rs"]
mod rooms;
use rooms::small as room;

/// Every kind of surface and lamp in one picture, against the exact tracer.
#[test]
fn a_room_gets_the_light_that_it_should() {
    const SIZE: [u32; 2] = [64, 48];
    const TILE: usize = 8;
    let (mut world, _, eye) = room();
    let gpu = gpu();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
    let mut exact = Reference::new(&gpu, &stage, SIZE, eye, 1).expect("it fits");
    exact.run(&gpu, &stage, 1024).expect("the device works");
    let exact = exact.read(&gpu).expect("the device works");
    let exact: Vec<f64> = exact.iter().map(|l| f64::from(l.luminance())).collect();

    let mut live = Live::new(&gpu, &stage, SIZE, EFFORT).expect("it fits");
    let mut found = vec![0.0_f64; exact.len()];
    for picture in 0..160 {
        let light = next(&gpu, &mut live, &stage, eye);
        if picture >= 32 {
            for (sum, light) in found.iter_mut().zip(&light) {
                *sum += f64::from(light[1]) / 128.0;
            }
        }
    }
    let whole = found.iter().sum::<f64>() / exact.iter().sum::<f64>();
    println!("whole: {whole}");
    assert!((whole - 1.0).abs() < 0.015, "{whole} of the right light");
    let width = SIZE[0] as usize;
    let mut worst = 0.0_f64;
    for tile in 0..exact.len() / (TILE * TILE) {
        let (x, y) = (tile % (width / TILE) * TILE, tile / (width / TILE) * TILE);
        let sum = |light: &[f64]| -> f64 {
            (0..TILE * TILE)
                .map(|i| light[(y + i / TILE) * width + x + i % TILE])
                .sum()
        };
        let off = sum(&found) / sum(&exact) - 1.0;
        worst = if off.abs() > worst.abs() { off } else { worst };
        assert!(off.abs() < 0.12, "{off} at {x}, {y}");
    }
    println!("worst: {worst}");
}

/// What changes is seen at once, and light that it left on the walls doesn't stay.
#[test]
fn light_follows_what_changes() {
    const SIZE: [u32; 2] = [64, 48];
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

/// Threads and tables on the graphics card do things in any order. That mustn't change the picture.
#[test]
fn every_run_is_the_same() {
    let run = || {
        let (mut world, _, eye) = room();
        let gpu = gpu();
        let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("it fits");
        let mut live = Live::new(&gpu, &stage, [48, 32], EFFORT).expect("it fits");
        (0..12)
            .map(|_| next(&gpu, &mut live, &stage, eye))
            .collect::<Vec<_>>()
    };
    let (one, other) = (run(), run());
    for (i, (a, b)) in one.iter().zip(&other).enumerate() {
        let off = a.iter().zip(b).filter(|(a, b)| a != b).count();
        assert_eq!(off, 0, "pixels that differ in picture {i}");
    }
}
