//! How long it takes to build a grid, next to searching it for neighbours. `make bench` runs it.
//! `--software` measures lavapipe instead of the graphics card.

use std::cmp::Ordering;
use std::time::Instant;

use ferron_core::Rng;
use ferron_gpu::{GpuContext, prelude};
use ferron_grid::{D2, D3, Dim, Grid, GridSettings, WGSL};

const SAMPLES: usize = 9;

/// Median milliseconds from submitting the work until it is done, for one of `repeats`.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time(gpu: &GpuContext, repeats: u32, encode: impl Fn(&mut wgpu::CommandEncoder)) -> f64 {
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for _ in 0..repeats {
                encode(&mut encoder);
            }
            let commands = encoder.finish();
            let start = Instant::now();
            gpu.queue.submit(Some(commands));
            gpu.wait_idle().expect("the GPU finishes");
            start.elapsed().as_secs_f64() * 1000.0 / f64::from(repeats)
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

/// Measure `count` particles crowded together until there are `per_cell` in each cell they fill.
/// The box has one cell for each 4 particles, so the more crowded they are, the more cells are
/// empty.
fn measure<D: Dim>(gpu: &GpuContext, count: u32, per_cell: u32) {
    let side_of = |cells: f64| libm::round(libm::pow(cells, 1.0 / D::AXES as f64));
    let filled = side_of(f64::from(count) / f64::from(per_cell)).max(1.0);
    let side = side_of(f64::from(count) / 4.0).max(filled + 2.0);
    // Slightly wider than `side` radii, which leaves the grid its margin for rounding.
    let cell = 1.001;
    let settings = GridSettings::<D> {
        lower: D::vec(|_| 0.0),
        size: D::vec(|_| (side * cell) as f32),
        wrap: D::per_axis(|_| true),
        radius: 1.0,
    };
    let corner = libm::floor((side - filled) / 2.0);
    let mut rng = Rng::new(5, 0);
    let mut positions: Vec<D::Vec> = (0..count)
        .map(|_| D::vec(|_| ((corner + f64::from(rng.next_f32()) * filled * 0.9999) * cell) as f32))
        .collect();
    // Sorted by cell, as a simulation leaves them after the step before.
    let cell_of = |p: &D::Vec, axis| (f64::from(p[axis]) / cell) as u32;
    positions.sort_by(|a, b| {
        (0..D::AXES)
            .rev()
            .map(|axis| cell_of(a, axis).cmp(&cell_of(b, axis)))
            .find(|order| order.is_ne())
            .unwrap_or(Ordering::Equal)
    });

    let floats = count * D::AXES as u32;
    let buffer = gpu.storage_buffer("positions", floats);
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&positions));
    let grid = Grid::<D>::new(gpu, &settings, count).expect("the device can hold the grid");
    let build = time(gpu, 20, |encoder| grid.encode(gpu, encoder, &buffer));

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
    let search = time(gpu, 1, |encoder| {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (pipeline, group) in [(&rearrange, &rearrange_group), (&search, &search_group)] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(count.div_ceil(256), 1, 1);
        }
    });
    println!(
        "| {}D | {count} | {:.0} | {build:.3} | {search:.3} |",
        D::AXES,
        f64::from(count) / libm::pow(filled, D::AXES as f64)
    );
}

fn main() {
    let software = std::env::args().any(|argument| argument == "--software");
    let gpu = GpuContext::new_headless(software).expect("a Vulkan device");
    println!(
        "Adapter: {}, driver {} {}",
        gpu.adapter_info.name, gpu.adapter_info.driver, gpu.adapter_info.driver_info
    );
    println!("|  | Particles | In each cell | Build (ms) | Search (ms) |");
    println!("| --- | --- | --- | --- | --- |");
    let (count, crowds, all): (_, &[u32], _) = if software {
        (100_000, &[2, 8, 32], 10_000)
    } else {
        (1_000_000, &[2, 8, 32, 128, 1000], 100_000)
    };
    for per_cell in crowds {
        measure::<D2>(&gpu, count, *per_cell);
        measure::<D3>(&gpu, count, *per_cell);
    }
    // Everything in one cell.
    measure::<D2>(&gpu, all, all);
    measure::<D3>(&gpu, all, all);
}
