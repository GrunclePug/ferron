//! How well smoke keeps its swirls and how long it takes, for each way to move the air.
//! `make smoke-bench` runs all of it, and `ARGS=swirls`, for example, only one part.
//! `--software` measures lavapipe instead of the graphics card.

use std::f64::consts::TAU;
use std::time::Instant;

use ferron_core::Rng;
use ferron_fluids::smoke::{Border, Smoke, SmokeSettings, Split, Transport};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::{GpuContext, GpuTimers};

const KINDS: [(Transport, Split); 6] = [
    (Transport::Simple, Split::After),
    (Transport::Corrected, Split::After),
    (Transport::Corrected, Split::Reflect),
    (Transport::Corrected, Split::Halves),
    (Transport::Lines, Split::After),
    (Transport::Lines, Split::Halves),
];

fn run<D: Dim>(gpu: &GpuContext, smoke: &mut Smoke<D>, steps: u32) {
    let mut left = steps;
    while left > 0 {
        let now = left.min(20);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        smoke.encode(&mut encoder, now);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the GPU finishes");
        left -= now;
    }
}

/// Milliseconds on the GPU for a step.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time<D: Dim>(gpu: &GpuContext, smoke: &mut Smoke<D>) -> f64 {
    let timers = GpuTimers::new(gpu);
    let steps = 5;
    let mut samples: Vec<f64> = (0..9)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            smoke.encode_timed(
                &mut encoder,
                steps,
                timers.as_ref().map(|t| t.compute_writes(0)),
            );
            if let Some(timers) = &timers {
                timers.resolve(&mut encoder, 2);
            }
            let commands = encoder.finish();
            let start = Instant::now();
            gpu.queue.submit(Some(commands));
            gpu.wait_idle().expect("the GPU finishes");
            let whole = start.elapsed().as_secs_f64() * 1000.0;
            timers.as_ref().map_or(whole, |timers| {
                timers.read_pass_ms(gpu, 1).expect("the GPU has timers")[0]
            }) / f64::from(steps)
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[4]
}

/// Eddies of all sizes down to a fifth of the box, in a box that wraps. The mean square of the
/// speed is 1, and so is the size of the box.
fn swirls<D: Dim>(
    gpu: &GpuContext,
    cells: u32,
    steps_for_cell: f32,
    (transport, split): (Transport, Split),
    rounds: u32,
) -> Smoke<D> {
    let size = 1.0 / cells as f32;
    let mut settings = SmokeSettings::<D>::new(D::per_axis(|_| cells), size, size / steps_for_cell);
    settings.sides = D::per_axis(|_| [Border::Wrap; 2]);
    settings.transport = transport;
    settings.split = split;
    settings.pressure_rounds = rounds;
    settings.stuff_rounds = 1;
    let mut rng = Rng::new(7, 0);
    let mut waves = Vec::new();
    while waves.len() < 20 {
        let k: [f64; 3] = [(); 3].map(|()| f64::from(rng.below(9)) - 4.0);
        let k = D::dvec(|axis| k[axis]);
        let long = D::dot(k, k);
        if !(1.0..=17.0).contains(&long) {
            continue;
        }
        // Across the wave, so that it doesn't press air together.
        let any: [f64; 3] = [(); 3].map(|()| f64::from(rng.next_f32()) - 0.5);
        let any = D::dvec(|axis| any[axis]);
        let across = any - k * (D::dot(any, k) / long);
        waves.push((
            k,
            across * (1.0 / D::dot(across, across).sqrt()),
            TAU * f64::from(rng.next_f32()),
        ));
    }
    let start = |at: D::Vec| {
        let place = D::dvec(|axis| f64::from(at[axis]));
        let mut sum = D::dvec(|_| 0.0);
        for (k, across, turn) in &waves {
            sum += *across * (libm::cos(TAU * D::dot(*k, place) + turn) / 10.0_f64.sqrt());
        }
        (D::vec(|axis| sum[axis] as f32), [0.0; 3])
    };
    Smoke::new(gpu, settings, start).expect("the settings are fine")
}

/// Velocities on a grid of `cells`, each the mean of the cells in it.
fn coarse<D: Dim>(gpu: &GpuContext, smoke: &Smoke<D>, cells: u32) -> Vec<D::DVec> {
    let fine = smoke.settings().cells[0];
    let ratio = fine / cells;
    let count = cells.pow(D::AXES as u32) as usize;
    let mut out = vec![D::dvec(|_| 0.0); count];
    let share = 1.0 / f64::from(ratio.pow(D::AXES as u32));
    for (cell, (u, _)) in smoke
        .read_flow(gpu)
        .expect("the device works")
        .iter()
        .enumerate()
    {
        let (mut rest, mut to, mut stride) = (cell as u32, 0, 1);
        for _ in 0..D::AXES {
            to += rest % fine / ratio * stride;
            rest /= fine;
            stride *= cells;
        }
        out[to as usize] += D::dvec(|axis| f64::from(u[axis])) * share;
    }
    out
}

fn energy<D: Dim>(speeds: &[D::DVec]) -> f64 {
    speeds.iter().map(|u| D::dot(*u, *u)).sum::<f64>() / speeds.len() as f64
}

/// How far `a` is from `b`, as a part of `b`.
fn off<D: Dim>(a: &[D::DVec], b: &[D::DVec]) -> f64 {
    let between: Vec<_> = a.iter().zip(b).map(|(a, b)| *a - *b).collect();
    (energy::<D>(&between) / energy::<D>(b)).sqrt()
}

/// Every method against a finer grid at the time `end`.
fn compare<D: Dim>(gpu: &GpuContext, fine: u32, grids: &[u32], end: f32) {
    let mut right = swirls::<D>(gpu, fine, 2.0, (Transport::Corrected, Split::Halves), 4);
    run(gpu, &mut right, (2.0 * fine as f32 * end) as u32);
    println!("\n{}D, against {fine} cells along each axis", D::AXES);
    println!("cells  steps for a cell  method                       off  energy  ms for a step");
    for n in grids {
        let right = coarse(gpu, &right, *n);
        println!("{n:5}  {:48} {:7.4}", "the finer grid", energy::<D>(&right));
        for per in [1.0, 2.0] {
            for kind in KINDS {
                let mut own = swirls::<D>(gpu, *n, per, kind, 4);
                run(gpu, &mut own, (per * *n as f32 * end) as u32);
                let found = coarse(gpu, &own, *n);
                println!(
                    "{n:5}  {per:16}  {:22} {:9.4} {:7.4}  {:.3}",
                    format!("{:?}, {:?}", kind.0, kind.1),
                    off::<D>(&found, &right),
                    energy::<D>(&found),
                    time(gpu, &mut own)
                );
            }
        }
    }
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let has = |name: &str| words.iter().any(|word| word == name);
    let all = !words.iter().any(|word| !word.starts_with("--"));
    let gpu = GpuContext::new_headless(has("--software")).expect("there is a GPU");
    println!(
        "{} ({})",
        gpu.adapter_info.name, gpu.adapter_info.driver_info
    );
    if all || has("swirls") {
        compare::<D2>(&gpu, 1024, &[128, 256], 0.5);
        compare::<D3>(&gpu, 160, &[40, 80], 0.25);
    }
}
