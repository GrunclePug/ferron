//! Sorting by a small whole number on the GPU.

use crate::{GpuContext, PrefixSum};

/// Threads in a workgroup of the shader.
const THREADS: u32 = 256;

/// Sorts elements by a key below some bound, such as the grid cell they are in.
///
/// The sort is stable: elements with the same key keep their order, so the result doesn't depend
/// on which thread comes first. Ordering the elements of one key takes time that grows with the
/// square of their number. Up to a few hundred for each key this beats a radix sort, and beyond
/// that it stays small next to a search through all pairs (`docs/benchmarks.md`).
pub struct CountingSort {
    count: wgpu::ComputePipeline,
    place: wgpu::ComputePipeline,
    rank: wgpu::ComputePipeline,
    prefix_sum: PrefixSum,
    buffers: Buffers,
}

/// What depends on the number of elements and keys.
struct Buffers {
    keys: wgpu::Buffer,
    starts: wgpu::Buffer,
    order: wgpu::Buffer,
    groups: u32,
    count: wgpu::BindGroup,
    place: wgpu::BindGroup,
    rank: wgpu::BindGroup,
}

impl CountingSort {
    /// Most elements that can be sorted.
    pub const MAX_LEN: u32 = THREADS * 65_535;

    /// Prepare to sort `len` elements with keys below `bound`.
    ///
    /// # Panics
    ///
    /// If `len` is 0 or above [`CountingSort::MAX_LEN`], or `bound` is 0 or not below
    /// [`PrefixSum::MAX_LEN`].
    pub fn new(gpu: &GpuContext, len: u32, bound: u32) -> Self {
        let source = include_str!("shaders/counting_sort.wgsl");
        let count = gpu.compute_pipeline(source, "count");
        let place = gpu.compute_pipeline(source, "place");
        let rank = gpu.compute_pipeline(source, "rank");
        let buffers = Buffers::new(gpu, [&count, &place, &rank], len, bound);
        Self {
            prefix_sum: PrefixSum::new(gpu, &buffers.starts, bound + 1),
            count,
            place,
            rank,
            buffers,
        }
    }

    /// Change the number of elements and keys, which is much faster than starting over. All
    /// buffers are new afterwards.
    ///
    /// # Panics
    ///
    /// Like [`CountingSort::new`].
    pub fn resize(&mut self, gpu: &GpuContext, len: u32, bound: u32) {
        self.buffers = Buffers::new(gpu, [&self.count, &self.place, &self.rank], len, bound);
        self.prefix_sum.rebind(gpu, &self.buffers.starts, bound + 1);
    }

    /// The key of each element. Fill this before the sort runs: keys at or above the bound give
    /// a meaningless order.
    pub fn keys(&self) -> &wgpu::Buffer {
        &self.buffers.keys
    }

    /// Where the elements with each key begin in the order, and after the last key the number of
    /// elements.
    pub fn starts(&self) -> &wgpu::Buffer {
        &self.buffers.starts
    }

    /// The numbers of the elements, sorted by key.
    pub fn order(&self) -> &wgpu::Buffer {
        &self.buffers.order
    }

    /// Record the sort.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let buffers = &self.buffers;
        encoder.clear_buffer(&buffers.starts, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("counting-sort"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.count);
        pass.set_bind_group(0, &buffers.count, &[]);
        pass.dispatch_workgroups(buffers.groups, 1, 1);
        self.prefix_sum.encode(&mut pass);
        for (pipeline, group) in [(&self.place, &buffers.place), (&self.rank, &buffers.rank)] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(buffers.groups, 1, 1);
        }
    }
}

impl Buffers {
    fn new(
        gpu: &GpuContext,
        [count, place, rank]: [&wgpu::ComputePipeline; 3],
        len: u32,
        bound: u32,
    ) -> Self {
        assert!(
            (1..=CountingSort::MAX_LEN).contains(&len),
            "can't sort {len} elements"
        );
        assert!(
            (1..PrefixSum::MAX_LEN).contains(&bound),
            "can't sort by {bound} keys"
        );
        let keys = gpu.storage_buffer("sort-keys", len);
        let starts = gpu.storage_buffer("sort-starts", bound + 1);
        let slots = gpu.storage_buffer("sort-slots", len);
        let placed = gpu.storage_buffer("sort-placed", len);
        let order = gpu.storage_buffer("sort-order", len);
        Self {
            groups: len.div_ceil(THREADS),
            count: gpu.bind_group(count, &[(0, &keys), (1, &starts), (2, &slots)]),
            place: gpu.bind_group(
                place,
                &[(0, &keys), (1, &starts), (2, &slots), (3, &placed)],
            ),
            rank: gpu.bind_group(rank, &[(0, &keys), (1, &starts), (3, &placed), (4, &order)]),
            keys,
            starts,
            order,
        }
    }
}
