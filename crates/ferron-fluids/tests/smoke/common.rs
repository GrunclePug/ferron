use ferron_fluids::Dim;
use ferron_fluids::smoke::Smoke;
use ferron_gpu::GpuContext;

pub fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

pub fn run<D: Dim>(gpu: &GpuContext, smoke: &mut Smoke<D>, steps: u32) {
    // A long recording would keep lavapipe busy for too long at once.
    let mut left = steps;
    while left > 0 {
        let now = left.min(50);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        smoke.encode(&mut encoder, now);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the device works");
        left -= now;
    }
}
