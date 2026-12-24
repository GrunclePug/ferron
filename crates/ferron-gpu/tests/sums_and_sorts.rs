//! Prefix sums and sorts against the same thing done on the CPU.

use ferron_core::Rng;
use ferron_gpu::{CountingSort, GpuContext, PrefixSum, RadixSort, read_buffer};

fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

#[test]
fn prefix_sums_match_the_cpu() {
    let gpu = lavapipe();
    let mut rng = Rng::new(1, 0);
    // Around the edges of one thread, one block and two levels of blocks.
    for len in [
        1_u32, 3, 4, 5, 1023, 1024, 1025, 70_000, 1_048_576, 1_050_000,
    ] {
        let input: Vec<u32> = (0..len).map(|_| rng.below(1000)).collect();
        let buffer = gpu.storage_buffer("values", len);
        gpu.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(&input));
        let sum = PrefixSum::new(&gpu, &buffer, len);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        sum.encode(&mut encoder.begin_compute_pass(&Default::default()));
        gpu.queue.submit(Some(encoder.finish()));

        let mut total = 0;
        let expected: Vec<u32> = input
            .iter()
            .map(|value| {
                total += value;
                total - value
            })
            .collect();
        let got: Vec<u32> = read_buffer(&gpu, &buffer, len as usize).expect("read the sums");
        assert!(got == expected, "{len} elements");
    }
}

/// Random keys below `bound`. `crowd` of 1 leaves them even, larger numbers favour low keys.
fn random_keys(rng: &mut Rng, len: u32, bound: u32, crowd: u32) -> Vec<u32> {
    (0..len)
        .map(|_| (0..crowd).map(|_| rng.below(bound)).min().unwrap_or(0))
        .collect()
}

#[test]
fn sorts_match_the_cpu() {
    let gpu = lavapipe();
    let mut rng = Rng::new(2, 0);
    let mut sort = CountingSort::new(&gpu, 10, 10);
    for (len, bound, crowd) in [
        (1, 1, 1),
        (255, 7, 1),
        (257, 1, 1),
        (5000, 1, 1),
        (5000, 65_537, 1),
        (40_000, 300, 1),
        (100_000, 1 << 17, 1),
        (100_000, 5000, 40),
    ] {
        let keys = random_keys(&mut rng, len, bound, crowd);
        // `sort_by_key` is stable.
        let mut order: Vec<u32> = (0..len).collect();
        order.sort_by_key(|i| keys[*i as usize]);
        let starts: Vec<u32> = (0..=bound)
            .map(|key| order.partition_point(|i| keys[*i as usize] < key) as u32)
            .collect();

        sort.resize(&gpu, len, bound);
        gpu.queue
            .write_buffer(sort.keys(), 0, bytemuck::cast_slice(&keys));
        // The second round has to clean up after the first.
        for _ in 0..2 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            sort.encode(&mut encoder);
            gpu.queue.submit(Some(encoder.finish()));
            let got: Vec<u32> =
                read_buffer(&gpu, sort.starts(), starts.len()).expect("read the starts");
            assert!(got == starts, "starts of {len} below {bound}");
            let got: Vec<u32> =
                read_buffer(&gpu, sort.order(), order.len()).expect("read the order");
            assert!(got == order, "order of {len} below {bound}");
        }
    }
}

#[test]
fn large_keys_sort_like_on_the_cpu() {
    let gpu = lavapipe();
    let mut rng = Rng::new(3, 0);
    for (len, bits) in [
        (1_u32, 1),
        (4095, 8),
        (4097, 9),
        (10_000, 40),
        (100_000, 63),
        (100_000, 64),
    ] {
        let mut sort = RadixSort::new(&gpu, 7, bits);
        sort.resize(&gpu, len);
        let mut keys: Vec<u64> = (0..len)
            .map(|_| (u64::from(rng.next_u32()) << 32 | u64::from(rng.next_u32())) >> (64 - bits))
            .collect();
        // Some keys are the same.
        for i in (1..keys.len()).step_by(3) {
            keys[i] = keys[i / 2];
        }
        let mut order: Vec<u32> = (0..len).collect();
        order.sort_by_key(|i| keys[*i as usize]);
        let sorted: Vec<u64> = order.iter().map(|i| keys[*i as usize]).collect();
        gpu.queue
            .write_buffer(sort.keys(), 0, bytemuck::cast_slice(&keys));
        for _ in 0..2 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            sort.encode(&mut encoder.begin_compute_pass(&Default::default()));
            gpu.queue.submit(Some(encoder.finish()));
            let got: Vec<u32> =
                read_buffer(&gpu, sort.order(), order.len()).expect("read the order");
            assert!(got == order, "order of {len} by {bits} bits");
            let got: Vec<u32> =
                read_buffer(&gpu, sort.sorted_keys(), 2 * order.len()).expect("read the keys");
            assert!(
                got == bytemuck::cast_slice::<u64, u32>(&sorted),
                "keys of {len} by {bits} bits"
            );
        }
    }
}
