//! Cloth in the air on a device that another program created.

#![cfg(feature = "cloth")]

use ferron_core::glam::Vec2;
use ferron_core::{D2, D3, Dim};
use ferron_coupling::{SailError, Sails, sail_limits};
use ferron_fluids::air::{self, Air, AirSettings};
use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};
use ferron_grid::GridSettings;
use ferron_particles::{self as particles, Particles, Springs, Start};

const CELLS: u32 = 16;

fn settings<D: Dim>() -> AirSettings<D> {
    let mut settings = AirSettings::new(D::per_axis(|_| CELLS), 1.0, 1.0, 0.05);
    settings.outside_push = true;
    settings
}

fn rules<D: Dim>() -> Springs<D> {
    Springs {
        grid: GridSettings {
            lower: D::vec(|_| 0.0),
            size: D::vec(|_| CELLS as f32),
            wrap: D::per_axis(|_| false),
            radius: 0.5,
        },
        stiffness: 1.0,
        contact: 0.0,
        damping: 0.0,
        stretch: f32::INFINITY,
        gravity: D::vec(|_| 1e-4),
        half_life: f32::INFINITY,
        pull: None,
        time_step: 0.5,
    }
}

fn cloth<D: Dim>() -> Start<D> {
    let grid = rules::<D>().grid;
    Start::packed(&grid, 0.5, |p| ((p[0] - 8.0).abs() < 0.3).then_some(0)).tied(&grid, 0.6, 0.1)
}

fn end_state<D: Dim>(gpu: &GpuContext) -> Vec<D::Vec> {
    let start = cloth::<D>();
    let count = start.positions.len();
    let mut cloth = Particles::new(gpu, rules(), &start).expect("the device is enough");
    let still = |_| (D::vec(|_| 0.0), 0.0);
    let mut air = Air::<D>::new(gpu, settings(), 0, still).expect("the device is enough");
    let mut sails = Sails::new(gpu, &cloth, &[], &air).expect("the device is enough");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    sails
        .encode(gpu, &mut encoder, &mut cloth, &mut air, 10)
        .expect("they fit");
    gpu.queue.submit(Some(encoder.finish()));
    read_buffer(gpu, cloth.positions(), count).expect("read the cloth")
}

#[test]
fn runs_on_a_device_with_only_the_published_limits() {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let wrap = |limits| {
        let request = own.adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        });
        let (device, queue) = block_on(request).expect("lavapipe meets the limits");
        GpuContext::from_wgpu(own.instance.clone(), own.adapter.clone(), device, queue)
    };
    fn limits<D: Dim>() -> wgpu::Limits {
        let start = cloth::<D>();
        let (count, bonds) = (start.positions.len(), start.bonds.len());
        particles::required_limits::<D>(count as u32, bonds as u32)
            .or_better_values_from(&air::required_limits(&settings::<D>()))
    }
    let host = wrap(limits::<D2>().or_better_values_from(&sail_limits()));
    assert!(end_state::<D2>(&host) == end_state::<D2>(&own));
    let host = wrap(limits::<D3>().or_better_values_from(&sail_limits()));
    assert!(end_state::<D3>(&host) == end_state::<D3>(&own));

    // Less than that is an error.
    let mut less = limits::<D2>().or_better_values_from(&sail_limits());
    less.max_storage_buffers_per_shader_stage = 6;
    let small = wrap(less);
    let still = |_| (Vec2::ZERO, 0.0);
    let air = Air::<D2>::new(&own, settings(), 0, still).expect("the device is enough");
    let cloth = Particles::new(&own, rules::<D2>(), &cloth()).expect("the device is enough");
    assert!(matches!(
        Sails::new(&small, &cloth, &[], &air),
        Err(SailError::Gpu(GpuError::Unsupported(_)))
    ));
}
