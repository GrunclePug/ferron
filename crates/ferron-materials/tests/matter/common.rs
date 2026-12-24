//! What the tests share.

use ferron_gpu::GpuContext;

pub fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}
