//! Prefix sums on the GPU.

use crate::GpuContext;

/// Elements handled by one workgroup, `BLOCK` in the shader.
const BLOCK: u32 = 1024;

/// Replaces each element of a buffer of `u32` with the sum of all elements before it.
///
/// This is the two-pass version, which needs no promise from the GPU that waiting threads
/// make progress. Sums wrap around past `u32::MAX`.
pub struct PrefixSum {
    /// One for each level, from the buffer itself up to a level that fits in one block.
    levels: Vec<Level>,
    sum_blocks: wgpu::ComputePipeline,
    number_elements: wgpu::ComputePipeline,
}

struct Level {
    groups: u32,
    sum: wgpu::BindGroup,
    number: wgpu::BindGroup,
}

impl PrefixSum {
    /// Longest buffer that [`PrefixSum::new`] accepts.
    pub const MAX_LEN: u32 = BLOCK * 65_535;

    /// Prepare to sum the whole of `buffer`, which holds `len` values.
    ///
    /// # Panics
    ///
    /// If `len` is 0 or above [`PrefixSum::MAX_LEN`].
    pub fn new(gpu: &GpuContext, buffer: &wgpu::Buffer, len: u32) -> Self {
        let source = include_str!("shaders/prefix_sum.wgsl");
        let mut prefix_sum = Self {
            levels: Vec::new(),
            sum_blocks: gpu.compute_pipeline(source, "sum_blocks"),
            number_elements: gpu.compute_pipeline(source, "number_elements"),
        };
        prefix_sum.rebind(gpu, buffer, len);
        prefix_sum
    }

    /// Prepare to sum one more buffer, which is much faster than starting over.
    ///
    /// # Panics
    ///
    /// Like [`PrefixSum::new`].
    pub fn another(&self, gpu: &GpuContext, buffer: &wgpu::Buffer, len: u32) -> Self {
        let mut other = Self {
            levels: Vec::new(),
            sum_blocks: self.sum_blocks.clone(),
            number_elements: self.number_elements.clone(),
        };
        other.rebind(gpu, buffer, len);
        other
    }

    /// Switch to another buffer, which is much faster than starting over.
    ///
    /// # Panics
    ///
    /// Like [`PrefixSum::new`].
    pub fn rebind(&mut self, gpu: &GpuContext, buffer: &wgpu::Buffer, len: u32) {
        assert!(
            (1..=Self::MAX_LEN).contains(&len),
            "can't sum {len} elements"
        );
        self.levels.clear();
        let mut values = buffer.clone();
        let mut groups = len.div_ceil(BLOCK);
        loop {
            // The last level has one block, which starts from zero. Nothing writes its sum, so
            // the buffer keeps the zero it was created with.
            let blocks = gpu.storage_buffer("prefix-sum-blocks", groups);
            let buffers = [(0, &values), (1, &blocks)];
            self.levels.push(Level {
                groups,
                sum: gpu.bind_group(&self.sum_blocks, &buffers),
                number: gpu.bind_group(&self.number_elements, &buffers),
            });
            if groups == 1 {
                break;
            }
            values = blocks;
            groups = groups.div_ceil(BLOCK);
        }
    }

    /// Record the sum into `pass`.
    pub fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.sum_blocks);
        for level in &self.levels[..self.levels.len() - 1] {
            pass.set_bind_group(0, &level.sum, &[]);
            pass.dispatch_workgroups(level.groups, 1, 1);
        }
        pass.set_pipeline(&self.number_elements);
        for level in self.levels.iter().rev() {
            pass.set_bind_group(0, &level.number, &[]);
            pass.dispatch_workgroups(level.groups, 1, 1);
        }
    }
}
