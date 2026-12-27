//! Functions in shaders, ready to run.

use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

/// A function in a shader with its buffers.
pub(crate) struct Stage {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    /// Work groups along each axis.
    groups: [u32; 3],
}

/// The same before the driver has seen it.
pub(crate) struct Draft {
    pub source: String,
    pub entry: &'static str,
    /// Binding numbers.
    pub bindings: Vec<u32>,
    pub groups: [u32; 3],
}

impl Stage {
    /// Many at once, because drivers take their time. `buffers` has one for each binding number.
    pub(crate) fn all(
        gpu: &GpuContext,
        drafts: Vec<Draft>,
        buffers: &[&wgpu::Buffer],
    ) -> impl Iterator<Item = Self> + use<> {
        let mut shaders = vec![];
        let mut rest = vec![];
        for draft in drafts {
            shaders.push((draft.source, draft.entry));
            rest.push((draft.bindings, draft.groups));
        }
        let pipelines = gpu.compute_pipelines(&shaders);
        let stages: Vec<_> = pipelines
            .into_iter()
            .zip(rest)
            .map(|(pipeline, (bindings, groups))| {
                let bound: Vec<_> = bindings
                    .iter()
                    .map(|binding| (*binding, buffers[*binding as usize]))
                    .collect();
                Self {
                    group: gpu.bind_group(&pipeline, &bound),
                    pipeline,
                    groups,
                }
            })
            .collect();
        stages.into_iter()
    }

    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        let [x, y, z] = self.groups;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(x, y, z);
    }
}

pub(crate) fn compute_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &str,
) -> wgpu::ComputePass<'a> {
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    })
}

pub(crate) fn filled(gpu: &GpuContext, label: &str, contents: &[u8]) -> wgpu::Buffer {
    let contents = if contents.is_empty() {
        &[0; 16]
    } else {
        contents
    };
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
}

pub(crate) fn uniform_buffer(gpu: &GpuContext, label: &str, contents: &[u8]) -> wgpu::Buffer {
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
}
