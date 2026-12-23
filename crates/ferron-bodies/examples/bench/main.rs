//! How long a step takes with one thread and with more. `make bodies-bench` runs it.

mod dim2;
mod dim3;

fn main() {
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
}
