//! Airflow on a device that another program created.

use ferron_core::glam::{Mat3, Vec3};
use ferron_fluids::air::{
    Air, AirError, AirSettings, Form, Free, Motion, Shape, Side, Solid, Storage, required_limits,
    turned,
};
use ferron_fluids::{D3, Dim};
use ferron_gpu::{GpuContext, GpuError, block_on};

fn end_state(gpu: &GpuContext, settings: &AirSettings<D3>) -> Vec<(<D3 as Dim>::Vec, f32)> {
    let start = |at: <D3 as Dim>::Vec| (D3::vec(|axis| 0.01 * at[axis]), 0.0);
    let mut air = Air::new(gpu, settings.clone(), 2, start).expect("the device is enough");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    air.set_solids(gpu, &mut encoder, |at| Solid {
        distance: at[0] - 0.4,
        body: 0,
    });
    let ball = |radius: f32, place: f32, body: u32| Shape {
        form: Form::Ball { radius },
        place: D3::vec(|_| place),
        turn: turned(0.0),
        body,
    };
    let mut balls = vec![ball(0.3, 0.7, 0)];
    // What needs the most buffers: a push from outside, and a body that the air moves.
    if settings.outside_push {
        let light = Free {
            inverse_mass: D3::vec(|_| 300.0),
            inverse_inertia: Mat3::IDENTITY * 1e4,
            pull: D3::vec(|_| 0.0),
            twist: Vec3::ZERO,
        };
        let motion = Motion {
            velocity: D3::vec(|_| 0.0),
            centre: D3::vec(|_| 0.6),
            spin: [0.0; 3],
        };
        air.set_free(gpu, &mut encoder, &[None, Some(light)]);
        air.set_motions(gpu, &mut encoder, &[motion; 2]);
        balls = vec![ball(0.25, 0.6, 1)];
    }
    air.set_shapes(gpu, &mut encoder, &balls);
    air.encode(&mut encoder, 10);
    gpu.queue.submit(Some(encoder.finish()));
    air.read_flow(gpu).expect("read the flow")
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
    let mut settings = AirSettings::<D3>::new([20, 16, 12], 0.1, 0.05, 0.01);
    settings.storage = Storage::Half;
    settings.sides[0] = [Side::Open; 2];
    for outside_push in [false, true] {
        settings.outside_push = outside_push;
        let host = wrap(request(required_limits(&settings)));
        assert!(host.device.features().is_empty());
        assert!(
            end_state(&host, &settings) == end_state(&own, &settings),
            "the device matters"
        );
    }

    // Less than that is an error.
    let small = wrap(request(wgpu::Limits::downlevel_defaults()));
    assert!(matches!(
        Air::new(&small, settings, 0, |_| (D3::vec(|_| 0.0), 0.0)),
        Err(AirError::Gpu(GpuError::Unsupported(_)))
    ));
}
