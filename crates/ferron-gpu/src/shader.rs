//! Turning WGSL into pipelines, once for 2D and once for 3D.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use ferron_core::Dim;

use crate::{Doubts, GpuContext};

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
    /// Bring a shader to the device.
    ///
    /// `wgpu` puts checks into every shader. This leaves out two that cost much, if the shader itself shows that they
    /// could never find anything: see [`Doubts::about`]. The others stay.
    pub fn shader(&self, label: &str, source: &str) -> wgpu::ShaderModule {
        self.checked_shader(label, source, &Doubts::about(source))
    }

    /// The same, but only with the checks that `doubts` ask for. If they are about one function of the shader, no other
    /// may be started with it.
    #[expect(unsafe_code, reason = "wgpu can't know that a check is needless")]
    fn checked_shader(&self, label: &str, source: &str, doubts: &Doubts) -> wgpu::ShaderModule {
        for doubt in [&doubts.loops, &doubts.rays].into_iter().flatten() {
            log::debug!("{label} keeps a check: {doubt}");
        }
        let mut checks = wgpu::ShaderRuntimeChecks::checked();
        checks.force_loop_bounding = doubts.loops.is_some();
        checks.ray_query_initialization_tracking = doubts.rays.is_some();
        let shader = wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
        };
        // SAFETY: Without the count of rounds, no loop may run forever, and without the watch over rays, they have to
        // keep the rules of the hardware. A check is only left out if `Doubts` has shown just that: `shader` asks about
        // this whole text, and `compute_pipeline` about the one function that it starts, and nobody else gets to see
        // its module. All other checks are on.
        unsafe { self.device.create_shader_module_trusted(shader, checks) }
    }

    /// Create a compute pipeline from the function `entry` of `source`.
    ///
    /// Its bind groups follow from what `entry` uses, so make them with
    /// [`GpuContext::bind_group`].
    pub fn compute_pipeline(&self, source: &str, entry: &str) -> wgpu::ComputePipeline {
        // Sources often hold many functions, and a loop in another one doesn't matter here.
        let module = self.checked_shader(entry, source, &Doubts::about_entry(source, entry));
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

    /// The same for many shaders at once, each with its source and the function to start with.
    ///
    /// Drivers can take a tenth of a second for a large shader, but they translate several side by
    /// side. This uses as many threads as the processor has.
    pub fn compute_pipelines(&self, shaders: &[(String, &str)]) -> Vec<wgpu::ComputePipeline> {
        // The longest ones first, so that no thread is left alone with one of them at the end.
        let mut order: Vec<usize> = (0..shaders.len()).collect();
        order.sort_by_key(|index| Reverse(shaders[*index].0.len()));
        let next = AtomicUsize::new(0);
        let made: Vec<OnceLock<_>> = shaders.iter().map(|_| OnceLock::new()).collect();
        let threads = thread::available_parallelism().map_or(1, usize::from);
        thread::scope(|scope| {
            for _ in 0..threads.min(shaders.len()) {
                scope.spawn(|| {
                    while let Some(index) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let (source, entry) = &shaders[*index];
                        made[*index].get_or_init(|| self.compute_pipeline(source, entry));
                    }
                });
            }
        });
        made.into_iter()
            .map(|pipeline| pipeline.into_inner().expect("the threads made all of them"))
            .collect()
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

    /// Each pipeline belongs to its shader, however long that is.
    #[test]
    fn many_shaders_keep_their_order() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let shaders: Vec<_> = (0..12)
            .map(|number| {
                let source = format!(
                    "// {}\n@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n\
                     @compute @workgroup_size(1) fn write() {{ out[0] = {number}u; }}",
                    "-".repeat(number * 7 % 12),
                );
                (source, "write")
            })
            .collect();
        for (number, pipeline) in (0..).zip(gpu.compute_pipelines(&shaders)) {
            let out = gpu.storage_buffer("out", 1);
            let group = gpu.bind_group(&pipeline, &[(0, &out)]);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            drop(pass);
            gpu.queue.submit(Some(encoder.finish()));
            let found: Vec<u32> = crate::read_buffer(&gpu, &out, 1).expect("the device works");
            assert_eq!(found, [number]);
        }
    }
}
