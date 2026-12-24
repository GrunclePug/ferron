//! Running on a device that another program created.

use ferron_core::Rng;
use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};
use ferron_materials::{
    Contact, D3, Material, Matter, MatterError, MatterSettings, Obstacle, Piece, Shape, Start,
    required_limits,
};

fn end_state(gpu: &GpuContext, settings: &MatterSettings<D3>, start: &Start<D3>) -> Vec<f32> {
    let mut matter = Matter::new(gpu, settings, start).expect("the device is enough");
    let ball = Shape::Ball { radius: 0.2 };
    let ball = Obstacle::resting(ball, [0.5, 0.1, 0.5].into(), Contact::Stick);
    matter.set_obstacles(&[ball]).expect("a ball makes sense");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    matter.encode(gpu, &mut encoder, 30);
    gpu.queue.submit(Some(encoder.finish()));
    read_buffer(gpu, matter.positions(), start.len() * 3).expect("read the positions")
}

#[test]
fn runs_on_a_device_with_only_the_published_limits() {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let request = |limits| {
        block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .expect("lavapipe meets the limits")
    };
    let wrap = |(device, queue)| {
        GpuContext::from_wgpu(own.instance.clone(), own.adapter.clone(), device, queue)
    };
    let materials = vec![Material::SAND];
    let settings = MatterSettings::<D3> {
        lower: [0.0; 3].into(),
        cell: 0.05,
        cells: [20; 3],
        walls: [Some([Contact::Stick; 2]); 3],
        gravity: [0.0, -9.81, 0.0].into(),
        time_step: MatterSettings::<D3>::longest_time_step(&materials, 0.05),
        materials,
    };
    let mut start = Start::default();
    let block = Piece {
        material: 0,
        lower: [0.25; 3].into(),
        upper: [0.75; 3].into(),
        spacing: 0.025,
        velocity: [0.0; 3].into(),
        jitter: 0.5,
    };
    start.fill(&block, &mut Rng::new(6, 0), |_| true);

    let count = start.len() as u32;
    let host = wrap(request(required_limits(&settings, count)));
    assert!(host.device.features().is_empty());
    assert!(
        end_state(&host, &settings, &start) == end_state(&own, &settings, &start),
        "the device matters"
    );

    // Less than that is an error.
    let small = wrap(request(wgpu::Limits::downlevel_defaults()));
    assert!(matches!(
        Matter::new(&small, &settings, &start),
        Err(MatterError::Gpu(GpuError::Unsupported(_)))
    ));
}
