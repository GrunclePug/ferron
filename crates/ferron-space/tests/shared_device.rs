//! Running on a device that another program created.

use ferron_gpu::{GpuContext, block_on};
use ferron_space::volume::presets::presets;
use ferron_space::volume::{Almanac, Moment, Picture, View};

const SIZE: [u32; 2] = [96, 60];

#[test]
fn the_solar_system_in_3d_needs_only_the_published_limits() {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: Picture::required_limits(SIZE[0], SIZE[1]),
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    let host = GpuContext::from_wgpu(own.instance, own.adapter, device, queue);
    assert!(host.device.features().is_empty());

    let take = |gpu: &GpuContext, together: bool| {
        let mut picture = Picture::new(gpu, SIZE[0], SIZE[1]).expect("the device meets the limits");
        let mut almanac = Almanac::new();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for preset in presets()
            .iter()
            .filter(|preset| ["shadow", "redmoon"].contains(&preset.slug))
        {
            almanac
                .go_to(Moment::from(preset.date))
                .expect("no collision");
            let camera = preset.stand.camera(&almanac, preset.gaze, preset.field);
            picture.show(&View::new(&almanac, camera), &preset.look);
            while picture.samples() < 2 {
                picture.encode(gpu, &mut encoder, 2000);
                if !together {
                    let next = gpu.device.create_command_encoder(&Default::default());
                    gpu.queue
                        .submit(Some(std::mem::replace(&mut encoder, next).finish()));
                }
            }
            picture.encode_picture(gpu, &mut encoder);
        }
        gpu.queue.submit(Some(encoder.finish()));
        picture.read(gpu).expect("reads the film")
    };
    let apart = take(&host, false);
    assert!(
        apart == take(&host, true),
        "pieces in one submission mix settings"
    );
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    assert!(apart == take(&own, false), "the device matters");

    // More than the host asked for is an error, and the picture stays usable.
    let wide = host.device.limits().max_texture_dimension_2d;
    assert!(Picture::new(&host, wide, wide).is_err());
    let mut picture = Picture::new(&host, SIZE[0], SIZE[1]).expect("the device meets the limits");
    assert!(picture.resize(&host, wide, wide).is_err());
    assert_eq!(picture.size(), SIZE);
}
