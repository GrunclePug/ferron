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
        let mut starts = vec![0_u32; bound as usize + 1];
        for key in &keys {
            starts[*key as usize + 1] += 1;
        }
        for i in 0..bound as usize {
            starts[i + 1] += starts[i];
        }

        let check =
            |name: &str,
             encode: &dyn Fn(&mut wgpu::CommandEncoder),
             [key_buffer, start_buffer, order_buffer]: [&wgpu::Buffer; 3]| {
                gpu.queue
                    .write_buffer(key_buffer, 0, bytemuck::cast_slice(&keys));
                // The second round has to clean up after the first.
                for _ in 0..2 {
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    encode(&mut encoder);
                    gpu.queue.submit(Some(encoder.finish()));
                    let got: Vec<u32> = read_buffer(&gpu, start_buffer, bound as usize + 1)
                        .expect("read the starts");
                    assert!(got == starts, "{name}: starts of {len} below {bound}");
                    let got: Vec<u32> =
                        read_buffer(&gpu, order_buffer, len as usize).expect("read the order");
                    assert!(got == order, "{name}: order of {len} below {bound}");
                }
            };
        let sort = CountingSort::new(&gpu, len, bound);
        check(
            "counting",
            &|encoder| sort.encode(encoder),
            [sort.keys(), sort.starts(), sort.order()],
        );
        for bits in [4, 8] {
            let sort = RadixSort::new(&gpu, len, bound, bits);
            check(
                &format!("radix {bits}"),
                &|encoder| sort.encode(encoder),
                [sort.keys(), sort.starts(), sort.order()],
            );
        }
    }
}
