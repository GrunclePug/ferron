//! Short ways to describe what shaders use.

use std::borrow::Cow;

use ferron_gpu::GpuContext;

/// What a binding is.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Uniform,
    /// A buffer that the shader reads.
    Read,
    /// A buffer that the shader reads and writes.
    Write,
}

/// A bind group layout for compute shaders. Bindings count from 0.
pub(crate) fn layout(gpu: &GpuContext, label: &str, kinds: &[Kind]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..)
        .zip(kinds)
        .map(|(binding, kind)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match kind {
                    Kind::Uniform => wgpu::BufferBindingType::Uniform,
                    Kind::Read => wgpu::BufferBindingType::Storage { read_only: true },
                    Kind::Write => wgpu::BufferBindingType::Storage { read_only: false },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    gpu.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        })
}

pub(crate) fn module(gpu: &GpuContext, label: &str, source: String) -> wgpu::ShaderModule {
    gpu.device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
        })
}
