//! GPU timestamp queries around compute and render passes.

use crate::readback::read_mapped;
use crate::{GpuContext, GpuError};

/// Optional GPU timestamp query helper recording up to 3 pass pairs (6 timestamps).
pub struct GpuTimers {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    slots: u32,
    period_ns: f32,
}

impl GpuTimers {
    /// Number of timestamp slots (3 passes x start/end).
    pub const SLOTS: u32 = 6;

    /// Allocate timestamp resources if supported by `gpu`.
    pub fn new(gpu: &GpuContext) -> Option<Self> {
        Self::with_passes(gpu, Self::SLOTS / 2)
    }

    /// The same for another number of passes.
    pub fn with_passes(gpu: &GpuContext, passes: u32) -> Option<Self> {
        if !gpu.has_timestamps {
            return None;
        }
        let slots = 2 * passes;
        let query_set = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("pass-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: slots,
        });
        let size = u64::from(slots) * 8;
        let resolve_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp-resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Some(Self {
            query_set,
            resolve_buf,
            readback_buf,
            slots,
            period_ns: gpu.timestamp_period_ns,
        })
    }

    /// Compute-pass timestamp writes for a pass.
    pub fn compute_writes(&self, pass_idx: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(pass_idx * 2),
            end_of_pass_write_index: Some(pass_idx * 2 + 1),
        }
    }

    /// Render-pass timestamp writes for a pass.
    pub fn render_writes(&self, pass_idx: u32) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(pass_idx * 2),
            end_of_pass_write_index: Some(pass_idx * 2 + 1),
        }
    }

    /// Resolve all recorded timestamps into the staging buffer.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder, count: u32) {
        let c = count.min(self.slots);
        encoder.resolve_query_set(&self.query_set, 0..c, &self.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(
            &self.resolve_buf,
            0,
            &self.readback_buf,
            0,
            u64::from(c) * 8,
        );
    }

    /// The time stamps that [`GpuTimers::resolve`] has recorded, to copy with a [`Later`](crate::Later).
    pub fn stamps(&self) -> &wgpu::Buffer {
        &self.resolve_buf
    }

    /// Milliseconds of each pass from its time stamps.
    pub fn passes_ms(&self, stamps: &[u64]) -> Vec<f64> {
        let (passes, _) = stamps.as_chunks();
        passes
            .iter()
            .map(|[from, to]| to.saturating_sub(*from) as f64 * f64::from(self.period_ns) * 1e-6)
            .collect()
    }

    /// Synchronously read back pass durations in milliseconds after queue submission.
    pub fn read_pass_ms(&self, gpu: &GpuContext, num_passes: usize) -> Result<Vec<f64>, GpuError> {
        let raw: Vec<u64> = read_mapped(gpu, &self.readback_buf)?;
        let mut out = Vec::with_capacity(num_passes);
        for i in 0..num_passes {
            let dt = raw[i * 2 + 1].saturating_sub(raw[i * 2]);
            out.push((dt as f64) * f64::from(self.period_ns) * 1e-6);
        }
        Ok(out)
    }
}
