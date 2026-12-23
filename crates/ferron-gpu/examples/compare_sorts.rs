//! Time both sorts: `cargo run --release -p ferron-gpu --example compare_sorts [--software]`.

use std::time::Instant;

use ferron_core::Rng;
use ferron_gpu::{CountingSort, GpuContext, RadixSort};

const SAMPLES: usize = 9;

/// Median milliseconds for one sort.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time(gpu: &GpuContext, repeats: u32, encode: &dyn Fn(&mut wgpu::CommandEncoder)) -> f64 {
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for _ in 0..repeats {
                encode(&mut encoder);
            }
            let commands = encoder.finish();
            let start = Instant::now();
            gpu.queue.submit(Some(commands));
            gpu.wait_idle().expect("wait");
            start.elapsed().as_secs_f64() * 1000.0 / f64::from(repeats)
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

fn main() {
    let software = std::env::args().any(|a| a == "--software");
    let gpu = GpuContext::new_headless(software).expect("a GPU");
    println!("{} {}", gpu.adapter_info.name, gpu.adapter_info.driver_info);
    println!(
        "{:>8} {:>8} {:>9} {:>7} | counting radix4 radix8 ms",
        "elements", "keys", "per key", "input"
    );
    // The software driver is far slower, so it gets less to do.
    let (repeats, most_pairs) = if software {
        (2, 1_000_000_000)
    } else {
        (20, 20_000_000_000)
    };
    let sizes: &[u32] = if software {
        &[100_000]
    } else {
        &[100_000, 1_000_000]
    };
    for &len in sizes {
        for per_key in [1, 8, 64, 512, 4096, len] {
            // Only as many keys as it takes are used, but the grid has one cell for each 4
            // elements, as when particles clump together.
            let used = len.div_ceil(per_key);
            let bound = (len / 4).max(used);
            for sorted in [false, true] {
                let mut rng = Rng::new(3, 0);
                let mut keys: Vec<u32> = (0..len).map(|_| rng.below(used)).collect();
                if sorted {
                    // As after a step: most elements stay, a few move to a cell nearby.
                    keys.sort_unstable();
                    for key in &mut keys {
                        if rng.below(10) == 0 {
                            *key = (*key + 1).min(used - 1);
                        }
                    }
                }
                let write = |buffer: &wgpu::Buffer| {
                    gpu.queue
                        .write_buffer(buffer, 0, bytemuck::cast_slice(&keys));
                };
                let sort = CountingSort::new(&gpu, len, bound);
                write(sort.keys());
                let quadratic = u64::from(len) * u64::from(per_key);
                let counting = if quadratic > most_pairs {
                    f64::NAN
                } else {
                    time(&gpu, repeats, &|encoder| sort.encode(encoder))
                };
                let radix = [4, 8].map(|bits| {
                    let sort = RadixSort::new(&gpu, len, bound, bits);
                    write(sort.keys());
                    time(&gpu, repeats, &|encoder| sort.encode(encoder))
                });
                println!(
                    "{len:>8} {bound:>8} {per_key:>9} {:>7} | {counting:8.3} {:6.3} {:6.3}",
                    if sorted { "sorted" } else { "random" },
                    radix[0],
                    radix[1]
                );
            }
        }
    }
}
