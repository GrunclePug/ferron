//! How long steps of magnetised gas take. `make plasma-bench` runs it.
//! `--software` measures lavapipe instead of the graphics card, with a sixteenth of the cells. Its
//! parts: flat hole choices.

use std::f64::consts::{PI, TAU};

use ferron_gpu::{GpuContext, Pace};
use ferron_plasma::known::Torus;
use ferron_plasma::{
    Corners, Edge, Hole, Method, Plasma, Settings, Slopes, Solver, Start, State, Steps,
};

/// How long the graphics card says that a step takes: the shortest of 15 times, because other programs
/// only ever add time.
fn time(gpu: &GpuContext, plasma: &mut Plasma, name: &str) {
    let cells: f64 = plasma
        .cells()
        .iter()
        .map(|cells| f64::from(*cells))
        .product();
    let mut pace = Pace::new(gpu, 1e9, 1, 1, 1);
    let step = (0..15)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            plasma.encode(gpu, &mut encoder, 2);
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle().expect("the device works");
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            pace.start(&mut encoder);
            plasma.encode(gpu, &mut encoder, 10);
            pace.stop(&mut encoder, 0, 1);
            gpu.queue.submit(Some(encoder.finish()));
            pace.wait(gpu).expect("the device works") / 10.0
        })
        .fold(f64::INFINITY, f64::min);
    println!(
        "  {name}: {step:.3} ms for a step, {:.0} million cells in a second",
        cells / step / 1e3
    );
}

fn vortices([x, y, z]: [f64; 3]) -> State {
    State {
        density: 1.0,
        pressure: 0.6,
        speed: [
            -0.5 * libm::sin(TAU * y),
            0.5 * libm::sin(TAU * x),
            0.2 * libm::sin(TAU * z),
        ],
        field: [0.0; 3],
    }
}

fn twisted([x, y, _]: [f64; 3]) -> [f64; 3] {
    [
        0.0,
        0.0,
        0.05 * libm::cos(2.0 * TAU * x) + 0.1 * libm::cos(TAU * y),
    ]
}

fn flat(gpu: &GpuContext, less: u32) {
    println!("Turning gas in flat space:");
    let start = Start::new(&vortices).potential(&twisted);
    for cells in [
        [512 / less, 512 / less, 1],
        [1024 / less, 1024 / less, 1],
        [128 / less, 128, 128 / less],
    ] {
        for fast in [false, true] {
            for method in [
                Method {
                    solver: Solver::Simple,
                    ..Method::default()
                },
                Method::default(),
                Method {
                    slopes: Slopes::Curved,
                    steps: Steps::Three,
                    ..Method::default()
                },
            ] {
                let spacing = 1.0 / f64::from(cells[0]);
                let mut settings = if fast {
                    Settings::fast(cells, spacing)
                } else {
                    Settings::slow(cells, spacing)
                };
                settings.method = method;
                let mut plasma = Plasma::new(gpu, settings, &start).expect("the device can do it");
                time(
                    gpu,
                    &mut plasma,
                    &format!("{cells:?}, fast {fast}, {method:?}"),
                );
            }
        }
    }
}

fn hole(gpu: &GpuContext, less: u32) {
    println!("A ring around a hole:");
    let torus = Torus::COMPARED;
    let gas = |[r, theta, _]: [f64; 3]| torus.at(r, theta).unwrap_or_default();
    let ring = |[r, theta, _]: [f64; 3]| {
        let density = torus.at(r, theta).map_or(0.0, |q| q.density);
        [0.0, 0.0, 0.1 * (density - 0.2).max(0.0)]
    };
    let start = Start::new(&gas).potential(&ring);
    for cells in [[512 / less, 512 / less, 1], [128 / less, 96, 128 / less]] {
        for method in [
            Method {
                solver: Solver::Simple,
                ..Method::default()
            },
            Method::default(),
            Method {
                slopes: Slopes::Curved,
                steps: Steps::Three,
                ..Method::default()
            },
        ] {
            let mut settings = Settings::hole(Hole {
                cells,
                spin: torus.spin,
                inner: 1.2,
                outer: 200.0,
                squeeze: 0.5,
                beyond: Edge::Open,
            });
            settings.method = method;
            let mut plasma = Plasma::new(gpu, settings, &start).expect("the device can do it");
            time(gpu, &mut plasma, &format!("{cells:?}, {method:?}"));
        }
    }
}

/// The vortices of Orszag and Tang at the time 0.5 on a grid of `n` by `n` cells: density in each
/// cell, and how many milliseconds the graphics card took.
fn swirl(gpu: &GpuContext, n: u32, method: Method) -> (Vec<f64>, f64) {
    let gas = |[x, y, _]: [f64; 3]| State {
        density: 25.0 / (36.0 * PI),
        pressure: 5.0 / (12.0 * PI),
        speed: [-libm::sin(TAU * y), libm::sin(TAU * x), 0.0],
        ..State::default()
    };
    let strong = 1.0 / libm::sqrt(4.0 * PI) / TAU;
    let twist = |[x, y, _]: [f64; 3]| {
        let up = 0.5 * libm::cos(2.0 * TAU * x) + libm::cos(TAU * y);
        [0.0, 0.0, strong * up]
    };
    let mut settings = Settings::slow([n, n, 1], 1.0 / f64::from(n));
    settings.method = method;
    let start = Start::new(&gas).potential(&twist);
    let mut plasma = Plasma::new(gpu, settings, &start).expect("the device can do it");
    plasma.stop_at(0.5);
    let mut pace = Pace::new(gpu, 1e9, 1, 1, 1);
    let mut time = 0.0;
    while plasma.read_progress(gpu).expect("the device works").time < 0.5 * (1.0 - 1e-6) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pace.start(&mut encoder);
        plasma.encode(gpu, &mut encoder, 20);
        pace.stop(&mut encoder, 0, 1);
        gpu.queue.submit(Some(encoder.finish()));
        time += pace.wait(gpu).expect("the device works");
    }
    let found = plasma.read_gas(gpu).expect("the device works");
    (found.iter().map(|q| q.density.into()).collect(), time)
}

/// How wrong each method is after a time, and how long it takes to get there.
fn choices(gpu: &GpuContext, less: u32) {
    let most = 1024 / less;
    println!("Vortices against {most} by {most} cells:");
    let linear = Method::default();
    let curved = Method {
        slopes: Slopes::Curved,
        steps: Steps::Three,
        ..linear
    };
    let (fine, _) = swirl(gpu, most, curved);
    let simple = Solver::Simple;
    for method in [
        Method::SIMPLE,
        Method {
            solver: simple,
            corners: Corners::Mean,
            ..linear
        },
        Method {
            solver: simple,
            ..linear
        },
        Method {
            corners: Corners::Mean,
            ..linear
        },
        linear,
        Method {
            steps: Steps::Two,
            ..linear
        },
        Method {
            solver: simple,
            ..curved
        },
        curved,
    ] {
        for n in [most / 16, most / 8, most / 4] {
            let (found, time) = swirl(gpu, n, method);
            let some = most / n;
            let mut sum = 0.0;
            for (cell, exact) in found.iter().zip(means(&fine, most, some)) {
                sum += libm::fabs(cell - exact);
            }
            let off = sum / found.len() as f64 / (25.0 / (36.0 * PI));
            println!("  {n} cells, {method:?}: off by {off:.4} in {time:.1} ms");
        }
    }
}

/// Means over blocks of `some` by `some` cells.
fn means(fine: &[f64], most: u32, some: u32) -> impl Iterator<Item = f64> {
    let blocks = (0..most / some).flat_map(move |j| (0..most / some).map(move |i| [i, j]));
    blocks.map(move |[i, j]| {
        let mut sum = 0.0;
        for y in 0..some {
            for x in 0..some {
                sum += fine[((j * some + y) * most + i * some + x) as usize];
            }
        }
        sum / f64::from(some * some)
    })
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let software = arguments.iter().any(|argument| argument == "--software");
    let gpu = GpuContext::new_headless(software).expect("there is a device");
    println!("{}", gpu.adapter_info.name);
    let less = if software { 4 } else { 1 };
    let named = arguments.iter().any(|argument| !argument.starts_with('-'));
    let wanted = |name: &str| !named || arguments.iter().any(|argument| argument == name);
    if wanted("flat") {
        flat(&gpu, less);
    }
    if wanted("hole") {
        hole(&gpu, less);
    }
    if wanted("choices") {
        choices(&gpu, less);
    }
}
