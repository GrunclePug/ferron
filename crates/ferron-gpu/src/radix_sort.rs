//! Sorting by large whole numbers on the GPU.

use wgpu::util::DeviceExt as _;

use crate::{GpuContext, PrefixSum};

/// Bits that one round sorts by, `BITS` in the shader.
const BITS: u32 = 8;

/// Elements handled by one workgroup, `BLOCK` in the shader.
const BLOCK: u32 = 4096;

/// Sorts elements by a key of up to 64 bits, such as their place along a curve through space.
///
/// The sort is stable: elements with the same key keep their order, so the result doesn't depend
/// on which thread comes first. For small keys with few elements each,
/// [`CountingSort`](crate::CountingSort) is faster.
pub struct RadixSort {
    count_digits: wgpu::ComputePipeline,
    move_elements: wgpu::ComputePipeline,
    /// Of the places, which every round uses.
    sum: PrefixSum,
    bits: u32,
    buffers: Buffers,
}

/// What depends on the number of elements.
struct Buffers {
    keys: wgpu::Buffer,
    sorted_keys: wgpu::Buffer,
    order: wgpu::Buffer,
    /// Where each block puts its elements with each digit.
    places: wgpu::Buffer,
    blocks: u32,
    rounds: Vec<Round>,
}

struct Round {
    count: wgpu::BindGroup,
    place: wgpu::BindGroup,
}

impl RadixSort {
    /// Most elements that can be sorted.
    pub const MAX_LEN: u32 = BLOCK * 65_535;

    /// Prepare to sort `len` elements with keys below 2^`bits`. The time grows with every 8 bits.
    ///
    /// # Panics
    ///
    /// If `len` is 0 or above [`RadixSort::MAX_LEN`], or `bits` isn't between 1 and 64.
    pub fn new(gpu: &GpuContext, len: u32, bits: u32) -> Self {
        assert!((1..=64).contains(&bits), "can't sort by {bits} bits");
        let source = include_str!("shaders/radix_sort.wgsl");
        let count_digits = gpu.compute_pipeline(source, "count_digits");
        let move_elements = gpu.compute_pipeline(source, "move_elements");
        let buffers = Buffers::new(gpu, [&count_digits, &move_elements], len, bits);
        Self {
            sum: PrefixSum::new(gpu, &buffers.places, buffers.blocks << BITS),
            buffers,
            count_digits,
            move_elements,
            bits,
        }
    }

    /// Change the number of elements, which is much faster than starting over. All buffers are
    /// new afterwards.
    ///
    /// # Panics
    ///
    /// Like [`RadixSort::new`].
    pub fn resize(&mut self, gpu: &GpuContext, len: u32) {
        let pipelines = [&self.count_digits, &self.move_elements];
        self.buffers = Buffers::new(gpu, pipelines, len, self.bits);
        let Buffers { places, blocks, .. } = &self.buffers;
        self.sum.rebind(gpu, places, blocks << BITS);
    }

    /// The key of each element, as two `u32` with the lower half first. Fill this before the
    /// sort runs, which leaves it as it is.
    pub fn keys(&self) -> &wgpu::Buffer {
        &self.buffers.keys
    }

    /// The keys in order.
    pub fn sorted_keys(&self) -> &wgpu::Buffer {
        &self.buffers.sorted_keys
    }

    /// The numbers of the elements, sorted by key.
    pub fn order(&self) -> &wgpu::Buffer {
        &self.buffers.order
    }

    /// Record the sort into `pass`.
    pub fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        for round in &self.buffers.rounds {
            pass.set_pipeline(&self.count_digits);
            pass.set_bind_group(0, &round.count, &[]);
            pass.dispatch_workgroups(self.buffers.blocks, 1, 1);
            self.sum.encode(pass);
            pass.set_pipeline(&self.move_elements);
            pass.set_bind_group(0, &round.place, &[]);
            pass.dispatch_workgroups(self.buffers.blocks, 1, 1);
        }
    }
}

impl Buffers {
    fn new(
        gpu: &GpuContext,
        [count, place]: [&wgpu::ComputePipeline; 2],
        len: u32,
        bits: u32,
    ) -> Self {
        assert!(
            (1..=RadixSort::MAX_LEN).contains(&len),
            "can't sort {len} elements"
        );
        let blocks = len.div_ceil(BLOCK);
        let keys = gpu.storage_buffer("sort-keys", len * 2);
        let places = gpu.storage_buffer("sort-places", blocks << BITS);
        // From the caller's keys into the first of these, and then back and forth.
        let sorted: [_; 2] = std::array::from_fn(|_| {
            (
                gpu.storage_buffer("sort-keys-out", len * 2),
                gpu.storage_buffer("sort-order", len),
            )
        });
        let rounds = bits.div_ceil(BITS);
        let last = &sorted[(rounds as usize - 1) % 2];
        let (sorted_keys, order) = (last.0.clone(), last.1.clone());
        let rounds = (0..rounds)
            .map(|round| {
                let shift = round * BITS;
                let settings = [shift / 32, shift % 32, blocks, u32::from(round == 0)];
                let settings = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("sort-digit"),
                        contents: bytemuck::cast_slice(&settings),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let (keys_out, order_out) = &sorted[round as usize % 2];
                let (last_keys, order_in) = &sorted[(round as usize + 1) % 2];
                let keys_in = if round == 0 { &keys } else { last_keys };
                Round {
                    count: gpu.bind_group(count, &[(0, keys_in), (4, &places), (5, &settings)]),
                    place: gpu.bind_group(
                        place,
                        &[
                            (0, keys_in),
                            (1, order_in),
                            (2, keys_out),
                            (3, order_out),
                            (4, &places),
                            (5, &settings),
                        ],
                    ),
                }
            })
            .collect();
        Self {
            keys,
            sorted_keys,
            order,
            places,
            blocks,
            rounds,
        }
    }
}
