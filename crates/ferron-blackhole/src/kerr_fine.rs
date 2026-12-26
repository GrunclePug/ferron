//! More rays for the edges of the thin disk and of the shadow in front of it.

use ferron_gpu::GpuContext;

/// Passes that look again at the pixels of [`crate::gpu_tracer`] that end in something else than
/// those around them.
pub(crate) struct KerrFine {
    pick: wgpu::ComputePipeline,
    looks: [wgpu::ComputePipeline; 2],
}

/// What they work with.
pub(crate) struct Room<'a> {
    pub trace_uniforms: &'a wgpu::Buffer,
    pub shade_uniforms: &'a wgpu::Buffer,
    pub ray_hits: &'a wgpu::Buffer,
    pub disk_lut: &'a wgpu::Buffer,
    pub blackbody_lut: &'a wgpu::Buffer,
    pub hdr: &'a wgpu::TextureView,
}

/// What depends on the size of the picture.
pub(crate) struct FineGroups {
    size: [u32; 2],
    /// How many pixels get 16 rays and how many get 64, and which.
    list: wgpu::Buffer,
    /// A dispatch for each kind.
    wanted: wgpu::Buffer,
    pick: wgpu::BindGroup,
    looks: [wgpu::BindGroup; 2],
}

fn whole((binding, buffer): (u32, &wgpu::Buffer)) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl KerrFine {
    pub fn new(gpu: &GpuContext) -> Self {
        let source = concat!(
            include_str!("shaders/kerr_hit.wgsl"),
            include_str!("shaders/kerr_rays.wgsl"),
            include_str!("shaders/kerr_light.wgsl"),
            include_str!("shaders/kerr_fine.wgsl"),
        );
        Self {
            pick: gpu.compute_pipeline(source, "pick"),
            looks: ["refine", "refine_edge"].map(|entry| gpu.compute_pipeline(source, entry)),
        }
    }

    pub fn groups(&self, gpu: &GpuContext, size: [u32; 2], room: &Room<'_>) -> FineGroups {
        let list = gpu.storage_buffer("kerr-fine-list", size[0] * size[1] + 2);
        let wanted = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerr-fine-wanted"),
            size: 24,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pick = [
            (1, room.ray_hits),
            (6, room.shade_uniforms),
            (7, &list),
            (8, &wanted),
        ];
        let look = [
            (0, room.trace_uniforms),
            (3, room.disk_lut),
            (4, room.blackbody_lut),
            (6, room.shade_uniforms),
            (7, &list),
        ];
        FineGroups {
            size,
            pick: gpu.bind_group(&self.pick, &pick),
            looks: self.looks.each_ref().map(|pipeline| {
                let mut entries = look.map(whole).to_vec();
                entries.push(wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(room.hdr),
                });
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("kerr-fine-bg"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            }),
            list,
            wanted,
        }
    }

    /// Record what has to happen before the pass.
    pub fn prepare(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        groups: &FineGroups,
    ) {
        gpu.record_write(encoder, &groups.wanted, &[0_u32, 0, 1, 0, 0, 1]);
        encoder.clear_buffer(&groups.list, 0, Some(8));
    }

    /// Look again, in the pass that wrote the light of all pixels.
    pub fn draw(&self, pass: &mut wgpu::ComputePass<'_>, groups: &FineGroups) {
        pass.set_pipeline(&self.pick);
        pass.set_bind_group(0, &groups.pick, &[]);
        pass.dispatch_workgroups(groups.size[0].div_ceil(8), groups.size[1].div_ceil(8), 1);
        for ((pipeline, group), at) in self.looks.iter().zip(&groups.looks).zip([0, 12]) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups_indirect(&groups.wanted, at);
        }
    }
}
