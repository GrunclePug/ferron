//! What the tests share.

use ferron_core::Dim;
use ferron_gpu::GpuContext;
use ferron_materials::{Contact, Material, Matter, MatterSettings};

pub fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Take `steps` steps and wait for them.
pub fn run<D: Dim>(gpu: &GpuContext, matter: &mut Matter<D>, steps: u32) {
    let mut left = steps;
    while left > 0 {
        let now = left.min(200);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        matter.encode(gpu, &mut encoder, now);
        gpu.queue.submit(Some(encoder.finish()));
        left -= now;
    }
    gpu.wait_idle().expect("the device works");
}

/// A box with its lowest corner at 0, slippery walls, no gravity, and the longest steps.
pub fn quiet<D: Dim>(cell: f32, cells: [u32; 3], materials: Vec<Material>) -> MatterSettings<D> {
    MatterSettings {
        lower: D::vec(|_| 0.0),
        cell,
        cells: D::per_axis(|axis| cells[axis]),
        walls: D::per_axis(|_| Some([Contact::SLIPPERY; 2])),
        gravity: D::vec(|_| 0.0),
        time_step: MatterSettings::<D>::longest_time_step(&materials, cell),
        materials,
    }
}
