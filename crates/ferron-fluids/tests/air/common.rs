use ferron_fluids::Dim;
use ferron_fluids::air::{Air, AirSettings, Collision, Side, Storage};
use ferron_gpu::GpuContext;

pub fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// A box that wraps around, with cells and steps of size 1 and still air of density 1.
pub fn endless<D: Dim>(cells: D::PerAxis<u32>, viscosity: f32) -> AirSettings<D> {
    AirSettings {
        cells,
        cell_size: 1.0,
        time_step: 1.0,
        viscosity,
        density: 1.0,
        push: D::vec(|_| 0.0),
        sides: D::per_axis(|_| [Side::Wrap; 2]),
        fans: Vec::new(),
        collision: Collision::Cumulants,
        storage: Storage::Full,
        small_eddies: 0.0,
        calm_cells: 0.0,
        settle_time: 0.0,
    }
}

pub fn run<D: Dim>(gpu: &GpuContext, air: &mut Air<D>, steps: u32) {
    // A long recording would keep lavapipe busy for too long at once.
    let mut left = steps;
    while left > 0 {
        let now = left.min(500);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        air.encode(&mut encoder, now);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the device works");
        left -= now;
    }
}
