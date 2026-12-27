//! Short ways to describe what shaders use.

use std::borrow::Cow;

use ferron_gpu::GpuContext;

/// What a binding is.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Uniform,
    /// A buffer that the shader only reads.
    Read,
    /// One that it writes, too.
    Write,
    /// A picture that the shader writes.
    Picture(wgpu::TextureFormat),
}

/// A bind group layout for compute shaders. Each binding has its number.
pub(crate) fn layout(
    gpu: &GpuContext,
    label: &str,
    kinds: &[(u32, Kind)],
) -> wgpu::BindGroupLayout {
    let buffer = |ty| wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let entries: Vec<_> = kinds
        .iter()
        .map(|(binding, kind)| wgpu::BindGroupLayoutEntry {
            binding: *binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: match kind {
                Kind::Uniform => buffer(wgpu::BufferBindingType::Uniform),
                Kind::Read => buffer(wgpu::BufferBindingType::Storage { read_only: true }),
                Kind::Write => buffer(wgpu::BufferBindingType::Storage { read_only: false }),
                Kind::Picture(format) => wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: *format,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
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
