//! Running on a device that another program created.

use ferron_blackhole::gpu_tracer::{BlackHolePipeline, FrameView, RenderSettings, required_limits};
use ferron_blackhole::kerr::{Camera, KerrParams};
use ferron_gpu::{GpuContext, GpuError, block_on, read_rgba8_texture};

const SIZE: (u32, u32) = (64, 40);
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// A device with the published limits and no optional features.
fn host_gpu() -> GpuContext {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: required_limits(SIZE.0, SIZE.1),
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    GpuContext::from_wgpu(own.instance, own.adapter, device, queue)
}

/// Draw two views, one with the disk and one without, into a picture each. With `together`,
/// both go into one submission, as in a host that records everything before it submits.
fn two_pictures(gpu: &GpuContext, together: bool) -> [Vec<u8>; 2] {
    let mut pipeline =
        BlackHolePipeline::new(gpu, SIZE.0, SIZE.1, FORMAT).expect("the device meets the limits");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let targets = [(0.9, true), (-0.5, false)].map(|(spin, disk_enabled)| {
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("host-target"),
            size: wgpu::Extent3d {
                width: SIZE.0,
                height: SIZE.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = FrameView {
            camera: &Camera::default(),
            params: &KerrParams::new(spin, 16.0, 1000.0),
            settings: &RenderSettings {
                disk_enabled,
                ..RenderSettings::default()
            },
            display_aspect: f64::from(SIZE.0) / f64::from(SIZE.1),
        };
        let texture_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        pipeline.encode_frame(gpu, &mut encoder, &texture_view, view, false);
        if !together {
            let next = gpu.device.create_command_encoder(&Default::default());
            gpu.queue
                .submit(Some(std::mem::replace(&mut encoder, next).finish()));
        }
        target
    });
    gpu.queue.submit(Some(encoder.finish()));
    targets.map(|t| read_rgba8_texture(gpu, &t, SIZE.0, SIZE.1).expect("read the picture"))
}

#[test]
fn draws_on_a_device_with_only_the_published_limits() {
    let gpu = host_gpu();
    assert!(gpu.device.features().is_empty());

    let apart = two_pictures(&gpu, false);
    assert!(apart[0] != apart[1], "the two views look the same");
    let together = two_pictures(&gpu, true);
    assert!(apart == together, "views in one submission mix settings");
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    assert!(apart == two_pictures(&own, false), "the device matters");

    // More than the host asked for is an error.
    let too_wide = gpu.device.limits().max_texture_dimension_2d + 1;
    assert!(matches!(
        BlackHolePipeline::new(&gpu, too_wide, 1, FORMAT),
        Err(GpuError::Unsupported(_))
    ));
}
