//! Cuts the work of a [`Tracer`] into pieces that take a set time.

use ferron_gpu::{GpuContext, GpuError, Pace};

use super::tracer::{Slice, Tracer};

/// Paths in the first piece, before anything is known about the speed.
const FIRST: u32 = 2048;
/// Paths in every piece on a device without time stamps.
const BLIND: u32 = 8192;

/// Records as many paths at a time as the graphics card follows in a set time, see [`Pace`].
pub struct Pacer {
    /// Paths from the lamps, and from the eye.
    pace: Pace,
}

impl Pacer {
    /// Aim for pieces that take this many milliseconds. 10 keeps a desktop smooth.
    pub fn new(gpu: &GpuContext, milliseconds: f64) -> Self {
        Self {
            pace: Pace::new(gpu, milliseconds, 2, FIRST, BLIND),
        }
    }

    /// Go back to small pieces, because the next ones may take longer: for another scene, for
    /// example.
    pub fn slow_down(&mut self) {
        self.pace.slow_down();
    }

    /// Longest piece so far in milliseconds, or 0 on a device without time stamps.
    pub fn longest(&self) -> f64 {
        self.pace.longest()
    }

    /// Record the next piece. Submit the commands before the next call.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        tracer: &mut Tracer,
    ) -> Slice {
        self.pace.start(encoder);
        let paths = self.pace.size(usize::from(tracer.is_at_eye()));
        let slice = tracer.encode_slice(gpu, encoder, paths);
        self.pace
            .stop(encoder, usize::from(slice.from_eye), slice.paths);
        slice
    }

    /// Wait for the piece that was just submitted, and return how long it took.
    pub(super) fn wait(&mut self, gpu: &GpuContext) -> Result<f64, GpuError> {
        self.pace.wait(gpu)
    }

    /// Follow light for one whole pass, and wait for each piece. Returns the time that they took
    /// together, in milliseconds.
    ///
    /// # Errors
    ///
    /// If the GPU can't be waited for or read.
    pub fn pass(&mut self, gpu: &GpuContext, tracer: &mut Tracer) -> Result<f64, GpuError> {
        let mut total = 0.0;
        loop {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let slice = self.encode(gpu, &mut encoder, tracer);
            gpu.queue.submit(Some(encoder.finish()));
            total += self.pace.wait(gpu)?;
            if slice.whole {
                return Ok(total);
            }
        }
    }
}
