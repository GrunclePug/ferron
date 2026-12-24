//! Running on a device that another program created.

use ferron_fluids::D3;
use ferron_fluids::liquid::{
    Fill, GridError, Liquid, LiquidError, LiquidSettings, Solid, Substance, required_limits,
};
use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};

const SPACING: f32 = 0.02;

fn end_state(
    gpu: &GpuContext,
    settings: &LiquidSettings<D3>,
    fill: &Fill<D3>,
    tank: &Solid<D3>,
) -> Vec<f32> {
    let mut liquid = Liquid::new(gpu, settings.clone(), fill, std::slice::from_ref(tank))
        .expect("the device is enough");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    liquid.encode(gpu, &mut encoder, 10);
    gpu.queue.submit(Some(encoder.finish()));
    read_buffer(gpu, liquid.positions(), fill.len() * 3).expect("read the positions")
}

#[test]
fn liquids_run_on_a_device_with_only_the_published_limits() {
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

    let (corner, size) = ([0.0; 3].into(), [0.4, 0.3, 0.2].into());
    let settings = LiquidSettings::<D3>::new(
        corner,
        size,
        SPACING,
        vec![Substance::WATER, Substance::HONEY],
    );
    let mut fill = Fill::default();
    fill.block(SPACING, corner, [0.1, 0.2, 0.2].into(), 0);
    fill.block(SPACING, [0.3, 0.0, 0.0].into(), [0.1, 0.2, 0.2].into(), 1);
    let tank = Solid::tank(corner, size, SPACING);

    let limits = required_limits::<D3>(fill.len() as u32, tank.samples.len() as u32);
    let host = wrap(request(limits));
    assert!(host.device.features().is_empty());
    assert!(
        end_state(&host, &settings, &fill, &tank) == end_state(&own, &settings, &fill, &tank),
        "the device matters"
    );

    // Less than that is an error.
    let small = wrap(request(wgpu::Limits::downlevel_defaults()));
    assert!(matches!(
        Liquid::new(&small, settings, &fill, &[tank]),
        Err(LiquidError::Grid(GridError::Gpu(GpuError::Unsupported(_))))
    ));
}
