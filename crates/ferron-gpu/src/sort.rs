//! Sorting by a small whole number on the GPU. Two versions, to find out which is faster.

use wgpu::util::DeviceExt as _;

use crate::{GpuContext, PrefixSum};

/// Threads in a workgroup, in both shaders.
const THREADS: u32 = 256;

/// Elements in a block of the radix sort, `BLOCK` in the shader.
const RADIX_BLOCK: u32 = 4096;

/// Stable counting sort.
pub struct CountingSort {
    keys: wgpu::Buffer,
    starts: wgpu::Buffer,
    order: wgpu::Buffer,
    groups: u32,
    prefix_sum: PrefixSum,
    stages: [(wgpu::ComputePipeline, wgpu::BindGroup); 3],
}

impl CountingSort {
    /// Prepare to sort `len` keys below `bound`.
    pub fn new(gpu: &GpuContext, len: u32, bound: u32) -> Self {
        let source = include_str!("shaders/counting_sort.wgsl");
        let keys = gpu.storage_buffer("sort-keys", len);
        let starts = gpu.storage_buffer("sort-starts", bound + 1);
        let slots = gpu.storage_buffer("sort-slots", len);
        let placed = gpu.storage_buffer("sort-placed", len);
        let order = gpu.storage_buffer("sort-order", len);
        let stage = |entry, buffers: &[(u32, &wgpu::Buffer)]| {
            let pipeline = gpu.compute_pipeline(source, entry);
            let group = gpu.bind_group(&pipeline, buffers);
            (pipeline, group)
        };
        Self {
            groups: len.div_ceil(THREADS),
            prefix_sum: PrefixSum::new(gpu, &starts, bound + 1),
            stages: [
                stage("count", &[(0, &keys), (1, &starts), (2, &slots)]),
                stage(
                    "place",
                    &[(0, &keys), (1, &starts), (2, &slots), (3, &placed)],
                ),
                stage(
                    "rank",
                    &[(0, &keys), (1, &starts), (3, &placed), (4, &order)],
                ),
            ],
            keys,
            starts,
            order,
        }
    }

    /// The keys to sort.
    pub fn keys(&self) -> &wgpu::Buffer {
        &self.keys
    }

    /// Where each key starts in the order, and the number of elements at the end.
    pub fn starts(&self) -> &wgpu::Buffer {
        &self.starts
    }

    /// The elements in order.
    pub fn order(&self) -> &wgpu::Buffer {
        &self.order
    }

    /// Record the sort.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.starts, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        for (number, (pipeline, group)) in self.stages.iter().enumerate() {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(self.groups, 1, 1);
            if number == 0 {
                self.prefix_sum.encode(&mut pass);
            }
        }
    }
}

/// Stable radix sort.
pub struct RadixSort {
    keys: wgpu::Buffer,
    starts: wgpu::Buffer,
    order: wgpu::Buffer,
    groups: u32,
    blocks: u32,
    key_sum: PrefixSum,
    count_keys: (wgpu::ComputePipeline, wgpu::BindGroup),
    count_digits: wgpu::ComputePipeline,
    move_elements: wgpu::ComputePipeline,
    digits: Vec<(wgpu::BindGroup, PrefixSum, wgpu::BindGroup)>,
}

impl RadixSort {
    /// Prepare to sort `len` keys below `bound`, `bits` bits at a time.
    pub fn new(gpu: &GpuContext, len: u32, bound: u32, bits: u32) -> Self {
        let source = format!(
            "const BITS: u32 = {bits}u;\n{}",
            include_str!("shaders/radix_sort.wgsl")
        );
        let blocks = len.div_ceil(RADIX_BLOCK);
        let passes = (32 - (bound - 1).leading_zeros()).div_ceil(bits).max(1);

        let keys = gpu.storage_buffer("sort-keys", len);
        let starts = gpu.storage_buffer("sort-starts", bound + 1);
        let places = gpu.storage_buffer("sort-places", blocks << bits);
        // The keys go in one buffer and then back and forth between two others, so that the
        // caller's stay as they were.
        let sorted: [_; 2] = std::array::from_fn(|_| {
            (
                gpu.storage_buffer("sort-keys-out", len),
                gpu.storage_buffer("sort-order", len),
            )
        });

        let count_keys = gpu.compute_pipeline(&source, "count_keys");
        let count_group = gpu.bind_group(&count_keys, &[(0, &keys), (1, &starts)]);
        let count_digits = gpu.compute_pipeline(&source, "count_digits");
        let move_elements = gpu.compute_pipeline(&source, "move_elements");

        let mut digits = Vec::new();
        for pass in 0..passes {
            let settings = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("sort-digit"),
                    contents: bytemuck::cast_slice(&[pass * bits, blocks, u32::from(pass == 0), 0]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let (keys_out, order_out) = &sorted[pass as usize % 2];
            let (sorted_keys, order_in) = &sorted[(pass as usize + 1) % 2];
            let keys_in = if pass == 0 { &keys } else { sorted_keys };
            digits.push((
                gpu.bind_group(&count_digits, &[(0, keys_in), (4, &places), (5, &settings)]),
                PrefixSum::new(gpu, &places, blocks << bits),
                gpu.bind_group(
                    &move_elements,
                    &[
                        (0, keys_in),
                        (1, order_in),
                        (2, keys_out),
                        (3, order_out),
                        (4, &places),
                        (5, &settings),
                    ],
                ),
            ));
        }
        let order = sorted[(passes as usize - 1) % 2].1.clone();
        Self {
            groups: len.div_ceil(THREADS),
            blocks,
            key_sum: PrefixSum::new(gpu, &starts, bound + 1),
            count_keys: (count_keys, count_group),
            count_digits,
            move_elements,
            digits,
            keys,
            starts,
            order,
        }
    }

    /// The keys to sort.
    pub fn keys(&self) -> &wgpu::Buffer {
        &self.keys
    }

    /// Where each key starts in the order, and the number of elements at the end.
    pub fn starts(&self) -> &wgpu::Buffer {
        &self.starts
    }

    /// The elements in order.
    pub fn order(&self) -> &wgpu::Buffer {
        &self.order
    }

    /// Record the sort.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.starts, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.count_keys.0);
        pass.set_bind_group(0, &self.count_keys.1, &[]);
        pass.dispatch_workgroups(self.groups, 1, 1);
        self.key_sum.encode(&mut pass);
        for (count, sum, place) in &self.digits {
            pass.set_pipeline(&self.count_digits);
            pass.set_bind_group(0, count, &[]);
            pass.dispatch_workgroups(self.blocks, 1, 1);
            sum.encode(&mut pass);
            pass.set_pipeline(&self.move_elements);
            pass.set_bind_group(0, place, &[]);
            pass.dispatch_workgroups(self.blocks, 1, 1);
        }
    }
}
