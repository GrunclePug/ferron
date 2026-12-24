//! Smoke on a device that another program created.

use ferron_fluids::smoke::{
    Border, Fire, Form, Shape, Smoke, SmokeError, SmokeSettings, Solid, required_limits, turned,
};
use ferron_fluids::{D3, Dim};
use ferron_gpu::{GpuContext, GpuError, block_on};

fn end_state(gpu: &GpuContext, settings: &SmokeSettings<D3>) -> Vec<(<D3 as Dim>::Vec, f32)> {
    let start = |at: <D3 as Dim>::Vec| (D3::vec(|axis| 0.01 * at[axis]), [0.1, 0.5, 0.05]);
    let mut smoke = Smoke::new(gpu, settings.clone(), 1, start).expect("the device is enough");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    smoke.set_solids(gpu, &mut encoder, |at| Solid {
        distance: at[0] - 0.4,
        body: 0,
    });
    smoke.set_shapes(
        gpu,
        &mut encoder,
        &[Shape {
            form: Form::Ball { radius: 0.3 },
            place: D3::vec(|_| 0.7),
            turn: turned(0.0),
            body: 0,
        }],
    );
    smoke.encode(&mut encoder, 10);
    gpu.queue.submit(Some(encoder.finish()));
    smoke.read_flow(gpu).expect("read the flow")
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
    let mut settings = SmokeSettings::<D3>::new([20, 16, 12], 0.1, 0.05);
    settings.sides[1] = [Border::Open; 2];
    settings.outside_push = true;
    settings.thin = true;
    settings.fire = Some(Fire {
        ignition: 0.2,
        speed: 5.0,
        air: 4.0,
        heat: 3.0,
        smoke: 0.4,
    });
    let host = wrap(request(required_limits(&settings)));
    assert!(host.device.features().is_empty());
    assert!(
        end_state(&host, &settings) == end_state(&own, &settings),
        "the device matters"
    );

    // Less than that is an error.
    let small = wrap(request(wgpu::Limits::downlevel_defaults()));
    assert!(matches!(
        Smoke::new(&small, settings, 0, |_| (D3::vec(|_| 0.0), [0.0; 3])),
        Err(SmokeError::Gpu(GpuError::Unsupported(_)))
    ));
}
