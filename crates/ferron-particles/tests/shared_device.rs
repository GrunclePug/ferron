//! Running on a device that another program created.

use ferron_core::Rng;
use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};
use ferron_particles::{
    Attraction, D3, GridError, GridSettings, ParticleError, ParticleLife, ParticleLifeSettings,
    Start,
};

const COUNT: u32 = 2000;

fn end_state(gpu: &GpuContext, settings: &ParticleLifeSettings<D3>, start: &Start<D3>) -> Vec<f32> {
    let life = ParticleLife::new(gpu, settings.clone(), start).expect("the device is enough");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    life.encode(gpu, &mut encoder, 10);
    gpu.queue.submit(Some(encoder.finish()));
    read_buffer(gpu, life.positions(), COUNT as usize * 3).expect("read the positions")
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
    let host = wrap(request(ParticleLife::<D3>::required_limits(COUNT)));
    assert!(host.device.features().is_empty());

    let mut rng = Rng::new(6, 0);
    let settings = ParticleLifeSettings::<D3> {
        grid: GridSettings {
            lower: [0.0; 3].into(),
            size: [6.0; 3].into(),
            wrap: [true, true, false],
            radius: 1.0,
        },
        core: 0.3,
        attraction: Attraction::random(4, &mut rng),
        strength: 10.0,
        half_life: 0.04,
        time_step: 0.02,
    };
    let start = Start::scattered(&settings, COUNT, &mut rng);
    assert!(
        end_state(&host, &settings, &start) == end_state(&own, &settings, &start),
        "the device matters"
    );

    // Less than that is an error.
    let small = wrap(request(wgpu::Limits::downlevel_defaults()));
    assert!(matches!(
        ParticleLife::new(&small, settings, &start),
        Err(ParticleError::Grid(GridError::Gpu(GpuError::Unsupported(
            _
        ))))
    ));
}
