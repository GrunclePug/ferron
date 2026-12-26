//! Light that goes a short way under a surface, as in skin and marble.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::{Bands, Effort, Eye, Live, Matter, Mesh, Reference, Sky, Stage, Way, World};
use glam::{Affine3A, Vec3};

const COLOUR: Bands = Bands([0.2, 0.5, 0.8, 0.95]);
const UNDER: Bands = Bands([0.0005, 0.001, 0.0004, 0.0007]);

/// Little work, for a processor that draws in place of a graphics card.
const EFFORT: Effort = Effort {
    photons: 1 << 14,
    coarse: 0.04,
    fine: 0.25,
    remember: 64,
    cells: 1 << 14,
    learned: 0.8,
    brightest: 8.0,
};

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Something under a sky that is the same everywhere, and an eye 10 cm before the middle of its front.
fn alone(mesh: Mesh, front: f32, matter: Matter) -> (World, Eye) {
    let mut world = World::new();
    world
        .add(mesh, matter, Affine3A::IDENTITY)
        .expect("the shape is fine");
    world.set_sky(Sky::even(Bands::ALL));
    let eye = Eye {
        fov: 0.1,
        ..Eye::towards(Vec3::new(0.02, 0.01, front + 0.1), Vec3::Z * front)
    };
    (world, eye)
}

fn exact(gpu: &GpuContext, stage: &Stage, eye: Eye, passes: u32) -> Bands {
    let mut picture = Reference::new(gpu, stage, [24, 24], eye, 1).expect("it fits");
    picture.run(gpu, stage, passes).expect("the device works");
    let pixels = picture.read(gpu).expect("the device works");
    let mut mean = Bands::NONE;
    for pixel in &pixels {
        mean += *pixel * (1.0 / pixels.len() as f32);
    }
    mean
}

/// Far away from its edges, a block has the colour of its material, however far light goes under its surface. A white
/// ball can't be seen before a white sky, because all light comes out again.
#[test]
fn no_light_gets_lost() {
    let gpu = gpu();
    let block = Mesh::block(Vec3::splat(0.2), 1.0);
    let ball = Mesh::ball(0.01, 48);
    // White is 0.995 here, or light would never stop.
    for (mesh, front, colour, passes) in [
        (block, 0.1, COLOUR, 256),
        (ball, 0.01, Bands([0.995; 4]), 64),
    ] {
        let matter = Matter {
            under: UNDER,
            ..Matter::matte(colour)
        };
        let (mut world, eye) = alone(mesh, front, matter);
        let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
        let mean = exact(&gpu, &stage, eye, passes);
        println!("{mean:?}");
        for (band, want) in mean.0.iter().zip(colour.0) {
            assert!((band - want).abs() < 0.01, "{mean:?}");
        }
    }
}

/// The live picture takes a shorter way through a thin sheet, and gets as much light through it and back, also with
/// shine and varnish above.
#[test]
fn the_live_picture_agrees() {
    let gpu = gpu();
    let matter = Matter {
        under: UNDER,
        varnish: 1.0,
        ..Matter::glossy(COLOUR, 0.4)
    };
    let mesh = Mesh::block(Vec3::new(0.2, 0.2, 0.002), 1.0);
    let (mut world, eye) = alone(mesh, 0.001, matter);
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the world is fine");
    let want = exact(&gpu, &stage, eye, 128);
    let mut live = Live::new(&gpu, &stage, [32, 32], EFFORT).expect("it fits");
    let mut mean = 0.0;
    for i in 0..16 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], 0.01)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if i >= 4 {
            let light = read_float_texture(&gpu, live.light()).expect("the device works");
            mean += light.iter().map(|pixel| pixel[1]).sum::<f32>() / (12.0 * light.len() as f32);
        }
    }
    println!("{mean}, and exactly {}", want.luminance());
    assert!((mean / want.luminance() - 1.0).abs() < 0.015);
}
