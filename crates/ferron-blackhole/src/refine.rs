//! More rays for the pixels that need them.

use ferron_gpu::GpuContext;

/// Passes that look again with 16 rays where a pixel differs from those around it, and with 64 on
/// the edge of a shadow, for any shader that ends with `shaders/refine.wgsl`.
pub(crate) struct Refine {
    pick: wgpu::ComputePipeline,
    looks: [wgpu::ComputePipeline; 2],
}

/// What they work with, which depends on the size of the picture.
pub(crate) struct Room {
    size: [u32; 2],
    /// The finished picture, as `vec4<f32>`.
    pub light: wgpu::Buffer,
    /// How many pixels get 16 rays and how many get 64, and which.
    list: wgpu::Buffer,
    /// A dispatch for each kind.
    wanted: wgpu::Buffer,
}

impl Room {
    pub fn new(gpu: &GpuContext, size: [u32; 2]) -> Self {
        let count = size[0] * size[1];
        Self {
            size,
            light: gpu.storage_buffer("fine-light", 4 * count),
            list: gpu.storage_buffer("fine-list", count + 2),
            wanted: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fine-wanted"),
                size: 24,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }
}

/// What the shader before this one worked with.
pub(crate) struct First<'a> {
    pub settings: &'a wgpu::Buffer,
    /// What one ray for each pixel saw.
    pub light: &'a wgpu::Buffer,
    pub tables: &'a wgpu::Buffer,
}

impl Refine {
    pub fn new(gpu: &GpuContext, source: &str) -> Self {
        Self {
            pick: gpu.compute_pipeline(source, "pick"),
            looks: ["refine", "refine_edge"].map(|entry| gpu.compute_pipeline(source, entry)),
        }
    }

    /// Record all passes. `gas` makes the bind group 1 for a pipeline that has one.
    pub fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        first: &First<'_>,
        room: &Room,
        gas: impl Fn(&wgpu::ComputePipeline) -> Option<wgpu::BindGroup>,
        writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        gpu.record_write(encoder, &room.wanted, &[0_u32, 0, 1, 0, 0, 1]);
        encoder.clear_buffer(&room.list, 0, Some(8));
        let group = gpu.bind_group(
            &self.pick,
            &[
                (0, first.settings),
                (2, first.light),
                (4, &room.light),
                (5, &room.list),
                (6, &room.wanted),
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fine-pick"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pick);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(room.size[0].div_ceil(8), room.size[1].div_ceil(8), 1);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fine-look"),
            timestamp_writes: writes,
        });
        for (pipeline, at) in self.looks.iter().zip([0, 12]) {
            let group = gpu.bind_group(
                pipeline,
                &[
                    (0, first.settings),
                    (1, first.tables),
                    (4, &room.light),
                    (5, &room.list),
                ],
            );
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            if let Some(gas) = &gas(pipeline) {
                pass.set_bind_group(1, gas, &[]);
            }
            pass.dispatch_workgroups_indirect(&room.wanted, at);
        }
    }
}
