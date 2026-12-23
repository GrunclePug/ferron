//! Turning WGSL into pipelines, once for 2D and once for 3D.

use std::borrow::Cow;

use ferron_core::Dim;

use crate::GpuContext;

/// WGSL for random numbers without a shared generator. Put it in front of the shader.
///
/// * `random_at(key: vec2<u32>, counter: vec2<u32>) -> vec2<u32>`: the numbers that
///   [`ferron_core::random_at`] returns.
/// * `fraction(random: vec2<u32>) -> vec2<f32>`: the same numbers from 0 up to, but not
///   including, 1. All of them are multiples of 2^-24.
pub const RANDOM: &str = include_str!("shaders/random.wgsl");

/// Names that let one shader work in both dimensions. Put it in front of the shader:
///
/// * `Vec`, `IVec` and `UVec`: a vector of `f32`, `i32` or `u32` with one part for each axis.
/// * `DIM`: the number of axes.
/// * `NEIGHBOURS`: the number of grid cells that touch a cell, itself included.
///
/// Store vectors as `array<f32>` with `DIM` values each, because an array of `vec3` is padded.
/// Keep them out of uniform structs, whose layout would differ between 2D and 3D.
pub fn prelude<D: Dim>() -> String {
    let dim = D::AXES;
    let neighbours = 3_usize.pow(dim as u32);
    format!(
        "alias Vec = vec{dim}<f32>;\n\
         alias IVec = vec{dim}<i32>;\n\
         alias UVec = vec{dim}<u32>;\n\
         const DIM: u32 = {dim}u;\n\
         const NEIGHBOURS: u32 = {neighbours}u;\n"
    )
}

impl GpuContext {
    /// Create a compute pipeline from the function `entry` of `source`.
    ///
    /// Its bind groups follow from what `entry` uses, so make them with
    /// [`GpuContext::bind_group`].
    pub fn compute_pipeline(&self, source: &str, entry: &str) -> wgpu::ComputePipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
    }

    /// Bind buffers to group 0 of `pipeline`, each with its binding number.
    pub fn bind_group(
        &self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[(u32, &wgpu::Buffer)],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Create a buffer of `len` `u32` or `f32` values, all zero, that shaders can write.
    /// It can also be copied from, and cleared or copied to.
    pub fn storage_buffer(&self, label: &str, len: u32) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(len) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;

    #[test]
    fn names_follow_the_dimension() {
        assert_eq!(
            prelude::<D2>(),
            "alias Vec = vec2<f32>;\nalias IVec = vec2<i32>;\nalias UVec = vec2<u32>;\n\
             const DIM: u32 = 2u;\nconst NEIGHBOURS: u32 = 9u;\n"
        );
        assert!(prelude::<D3>().contains("const NEIGHBOURS: u32 = 27u;"));
    }
}
