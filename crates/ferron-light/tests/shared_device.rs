//! Running on a device that another program created.

use ferron_gpu::{GpuContext, block_on, read_float_texture};
use ferron_light::glam::{Affine3A, Vec3};
use ferron_light::{Bands, Effort, Eye, Live, Matter, Mesh, Reference, Stage, Way, World};

const SIZE: [u32; 2] = [64, 40];
const EFFORT: Effort = Effort {
    photons: 1 << 12,
    coarse: 0.1,
    fine: 2.0,
    remember: 32,
    cells: 1 << 13,
    learned: 0.8,
    brightest: 8.0,
};

/// A device with the published limits and no optional features.
fn host_gpu() -> GpuContext {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: Live::required_limits(SIZE, &EFFORT),
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    GpuContext::from_wgpu(own.instance, own.adapter, device, queue)
}

fn lit_room() -> World {
    let mut world = World::new();
    let mut put = |mesh, matter, at: Vec3| {
        world
            .add(mesh, matter, Affine3A::from_translation(at))
            .expect("the shapes are fine")
    };
    put(
        Mesh::block(Vec3::new(4.0, 3.0, 4.0), 1.0).inside_out(),
        Matter::matte(Bands([0.6; 4])),
        Vec3::ZERO,
    );
    put(
        Mesh::ball(0.4, 16),
        Matter::glass(),
        Vec3::new(0.3, -0.8, 0.0),
    );
    let lamp = Mesh::ball(0.2, 12);
    let area = lamp.area();
    put(
        lamp,
        Matter::lamp(Bands::of_heat(3000.0), 800.0, area),
        Vec3::new(-0.8, 0.8, -0.4),
    );
    world
}

/// Three pictures from different places. With `together`, all go into one submission, as in a program
/// that records everything before it submits.
fn third_picture(gpu: &GpuContext, together: bool) -> Vec<[f32; 4]> {
    let mut world = lit_room();
    let stage = Stage::new(gpu, &mut world, Way::Tree).expect("the device meets the limits");
    let mut live = Live::new(gpu, &stage, SIZE, EFFORT).expect("the device meets the limits");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for step in 0..3_u8 {
        let eye = Eye::towards(Vec3::new(0.2 * f32::from(step), 0.0, 1.8), Vec3::ZERO);
        live.encode(gpu, &mut encoder, &stage, eye, [0.5; 2], 0.01)
            .expect("the stage is the same");
        if !together {
            let next = gpu.device.create_command_encoder(&Default::default());
            gpu.queue
                .submit(Some(std::mem::replace(&mut encoder, next).finish()));
        }
    }
    gpu.queue.submit(Some(encoder.finish()));
    read_float_texture(gpu, live.light()).expect("the device works")
}

#[test]
fn it_works_on_the_device_of_another_program() {
    let gpu = host_gpu();
    let one = third_picture(&gpu, false);
    let other = third_picture(&gpu, true);
    assert!(one.iter().any(|p| p[1] > 0.0), "the picture is black");
    assert!(one == other, "one submission gives another picture");
}

#[test]
fn a_device_with_too_low_limits_is_refused() {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(
        own.adapter
            .request_device(&wgpu::DeviceDescriptor::default()),
    )
    .expect("every device has the defaults");
    let gpu = GpuContext::from_wgpu(own.instance, own.adapter, device, queue);
    assert!(Stage::new(&gpu, &mut lit_room(), Way::Tree).is_err());
}

#[test]
fn the_exact_tracer_needs_no_more_than_it_says() {
    let gpu = host_gpu();
    let mut world = lit_room();
    let stage = Stage::new(&gpu, &mut world, Way::Tree).expect("the device meets the limits");
    let eye = Eye::towards(Vec3::new(0.0, 0.0, 1.8), Vec3::ZERO);
    let mut exact = Reference::new(&gpu, &stage, SIZE, eye, 1).expect("the device meets them");
    exact.run(&gpu, &stage, 4).expect("the device works");
    assert!(
        exact
            .read(&gpu)
            .expect("the device works")
            .iter()
            .any(|l| l.luminance() > 0.0)
    );
}
