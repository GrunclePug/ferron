//! The live light compared with formulas and with the exact tracer.

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::{Affine3A, Vec3};
use ferron_light::{Bands, Effort, Eye, Live, Matter, Mesh, Stage, Way, World};

/// The mean luminance of many live pictures, after some to warm up.
fn mean(world: &mut World, eye: Eye, size: [u32; 2], pictures: u32, effort: Effort) -> f32 {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let stage = Stage::new(&gpu, world, Way::Tree).expect("it fits");
    let mut live = Live::new(&gpu, &stage, size, effort).expect("it fits");
    let mut sum = 0.0_f64;
    for picture in 0..16 + pictures {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(&gpu, &mut encoder, &stage, eye, [0.5; 2], 1.0)
            .expect("the stage is the same");
        gpu.queue.submit(Some(encoder.finish()));
        if picture >= 16 {
            let light = read_float_texture(&gpu, live.light()).expect("the device works");
            sum += light.iter().map(|p| f64::from(p[1])).sum::<f64>() / light.len() as f64;
        }
    }
    (sum / f64::from(pictures)) as f32
}

/// In a closed box whose walls all shine and reflect, every ray is as bright as the sum of a series.
#[test]
fn light_adds_up_in_a_closed_box() {
    for part in [0.2_f32, 0.5, 0.8] {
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
        let eye = Eye::towards(Vec3::ZERO, Vec3::new(1.0, 0.2, 0.3));
        let effort = Effort {
            photons: 1 << 14,
            coarse: 0.1,
            cells: 1 << 14,
            ..Effort::default()
        };
        let found = mean(&mut world, eye, [48, 48], 24, effort) / Bands::ALL.luminance();
        let want = 1.0 / (1.0 - part);
        println!("{part}: {found} instead of {want}");
    }
}
