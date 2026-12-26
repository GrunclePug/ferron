//! How long steps of magnetised gas take. `make plasma-bench` runs it.
//! `--software` measures lavapipe instead of the graphics card, with a sixteenth of the cells. Its
//! parts: flat hole.

use std::f64::consts::TAU;

use ferron_gpu::{GpuContext, Pace};
use ferron_plasma::known::Torus;
use ferron_plasma::{Edge, Hole, Method, Plasma, Settings, Slopes, Solver, Start, State, Steps};

/// Median nanoseconds that the graphics card says a cell takes for a step.
fn time(gpu: &GpuContext, plasma: &mut Plasma, name: &str) {
    let cells: f64 = plasma
        .cells()
        .iter()
        .map(|cells| f64::from(*cells))
        .product();
    let mut pace = Pace::new(gpu, 1e9, 1, 1, 1);
    let mut times: Vec<f64> = (0..7)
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
        .collect();
    times.sort_by(f64::total_cmp);
    let step = times[3];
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
    for cells in [[1024 / less, 1024 / less, 1], [128 / less, 128, 128 / less]] {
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
}
