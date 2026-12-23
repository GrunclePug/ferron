//! How long building a grid takes next to searching it:
//! `cargo run --release -p ferron-grid --example build_and_search [--software]`.

use std::time::Instant;

use ferron_core::Rng;
use ferron_gpu::{GpuContext, RadixSort, prelude};
use ferron_grid::{D2, D3, Dim, Grid, GridSettings, WGSL};

const SAMPLES: usize = 7;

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

fn run<D: Dim>(gpu: &GpuContext, count: u32, per_cell: u32) {
    // Everything sits in a cube in the middle of a box with one cell for each 4 particles.
    let axes = D::AXES as f64;
    let side_of = |cells: f64| libm::round(libm::pow(cells, 1.0 / axes));
    let filled = side_of(f64::from(count) / f64::from(per_cell)).max(1.0);
    let side = side_of(f64::from(count) / 4.0).max(filled + 2.0);
    let settings = GridSettings::<D> {
        lower: D::vec(|_| 0.0),
        size: D::vec(|_| side as f32 * 1.001),
        wrap: D::per_axis(|_| true),
        radius: 1.0,
    };
    let corner = ((side - filled) / 2.0).floor();
    let mut rng = Rng::new(5, 0);
    let mut positions: Vec<D::Vec> = (0..count)
        .map(|_| D::vec(|_| ((corner + f64::from(rng.next_f32()) * filled) * 1.0009) as f32))
        .collect();
    // In order, as after the step before.
    positions.sort_by(|a, b| {
        (0..D::AXES)
            .rev()
            .map(|axis| a[axis].floor().total_cmp(&b[axis].floor()))
            .find(|order| order.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let floats = count * D::AXES as u32;
    let buffer = gpu.storage_buffer("positions", floats);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&positions));
    let grid = Grid::<D>::new(gpu, &settings, count).expect("a grid");
    let build = time(gpu, 20, &|encoder| grid.encode(gpu, encoder, &buffer));

    let keys: Vec<u32> = ferron_gpu::read_buffer(gpu, grid.keys(), count as usize).expect("keys");
    let cells = side as u32;
    let radix = RadixSort::new(gpu, count, cells.pow(D::AXES as u32), 8);
    gpu.queue
        .write_buffer(radix.keys(), 0, bytemuck::cast_slice(&keys));
    let radix_time = time(gpu, 20, &|encoder| radix.encode(encoder));

    let source = [
        &prelude::<D>(),
        "const RADIUS: f32 = 1.0;\n",
        WGSL,
        include_str!("../tests/neighbours.wgsl"),
    ]
    .concat();
    let sorted = gpu.storage_buffer("sorted", floats);
    let found = gpu.storage_buffer("found", count * 2);
    let rearrange = gpu.compute_pipeline(&source, "rearrange");
    let search = gpu.compute_pipeline(&source, "search");
    let rearrange_group =
        gpu.bind_group(&rearrange, &[(1, &buffer), (3, grid.order()), (4, &sorted)]);
    let search_group = gpu.bind_group(
        &search,
        &[
            (0, grid.params()),
            (2, grid.starts()),
            (3, grid.order()),
            (4, &sorted),
            (5, &found),
        ],
    );
    let search_time = time(gpu, 1, &|encoder| {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (pipeline, group) in [(&rearrange, &rearrange_group), (&search, &search_group)] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(count.div_ceil(256), 1, 1);
        }
    });
    println!(
        "{}D {count:>8} {:>7.0} | {build:7.3} {radix_time:7.3} {search_time:8.3} | {:5.1}%",
        D::AXES,
        f64::from(count) / libm::pow(filled, axes),
        (build - radix_time) / (radix_time + search_time) * 100.0
    );
}

fn main() {
    let software = std::env::args().any(|a| a == "--software");
    let gpu = GpuContext::new_headless(software).expect("a GPU");
    println!("{} {}", gpu.adapter_info.name, gpu.adapter_info.driver_info);
    println!(
        "     count per cell | assign+counting, radix, search ms | counting's cost against radix"
    );
    let (count, most) = if software {
        (100_000, 64)
    } else {
        (1_000_000, 1024)
    };
    for per_cell in [2, 8, 32, 128, 512, 1024] {
        if per_cell <= most {
            run::<D2>(&gpu, count, per_cell);
            run::<D3>(&gpu, count, per_cell);
        }
    }
    if !software {
        run::<D2>(&gpu, 100_000, 100_000);
        run::<D3>(&gpu, 100_000, 100_000);
    }
}
