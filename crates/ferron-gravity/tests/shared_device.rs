//! Running on a device that another program created.

use ferron_core::Rng;
use ferron_gpu::{GpuContext, GpuError, block_on};
use ferron_gravity::starts::plummer;
use ferron_gravity::{Body, D3, ManyBodies, ManyError, ManySettings, Method, required_limits};

const COUNT: usize = 4000;

const SETTINGS: ManySettings = ManySettings {
    gravity: 1.0,
    softening: 0.02,
    time_step: 0.02,
    method: Method::Multipoles {
        order: 5,
        opening: 0.8,
    },
};

fn end_state(gpu: &GpuContext, bodies: &[Body<D3>]) -> Vec<Body<D3>> {
    let mut many = ManyBodies::new(gpu, SETTINGS, bodies).expect("the device is enough");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    many.encode(gpu, &mut encoder, 5);
    gpu.queue.submit(Some(encoder.finish()));
    assert_eq!(many.make_room(gpu).expect("there is enough room"), 5);
    many.read_back(gpu).expect("read the bodies")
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
    let host = wrap(request(required_limits::<D3>(COUNT as u32, 5)));
    assert!(host.device.features().is_empty());

    let bodies = plummer(COUNT, 1.0, 1.0, 1.0, &mut Rng::new(1, 0));
    assert!(
        end_state(&host, &bodies) == end_state(&own, &bodies),
        "the device matters"
    );

    // Less than that is an error.
    let small = wrap(request(wgpu::Limits::downlevel_defaults()));
    assert!(matches!(
        ManyBodies::new(&small, SETTINGS, &bodies),
        Err(ManyError::Gpu(GpuError::Unsupported(_)))
    ));
}
