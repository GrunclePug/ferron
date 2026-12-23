//! How long a step takes with one thread and with more, and on the GPU. `make bodies-bench` runs it.

mod dim2;
mod dim3;

use ferron_gpu::GpuContext;

/// As many as the studio takes.
const THREADS: usize = 8;

fn main() -> Result<(), ferron_gpu::GpuError> {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads: Vec<usize> = [1, 4, 8, 16, 32]
        .into_iter()
        .filter(|n| *n <= all)
        .collect();
    print!("| Scene |  | Things |");
    threads.iter().for_each(|n| match n {
        1 => print!(" 1 thread (ms) |"),
        _ => print!(" {n} threads (ms) |"),
    });
    println!("\n| --- | --- | --- |{}", " --- |".repeat(threads.len()));
    dim2::measure_all(&threads);
    dim3::measure_all(&threads);

    let software = std::env::args().any(|arg| arg == "--software");
    let gpu = GpuContext::new_headless(software)?;
    let threads = all.min(THREADS);
    println!("\n{}\n", gpu.adapter_info.name);
    println!("| Scene |  | Things | {threads} threads (ms) | GPU (ms) |");
    println!("| --- | --- | --- | --- | --- |");
    dim2::compare(&gpu, threads);
    dim3::compare(&gpu, threads);
    Ok(())
}
