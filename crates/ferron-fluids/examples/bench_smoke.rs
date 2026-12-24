//! How well smoke keeps its swirls and how long it takes, for each way to move the air.
//! `make smoke-bench` runs all of it, and `ARGS=swirls`, for example, only one part.
//! `--software` measures lavapipe instead of the graphics card.

use std::f64::consts::TAU;
use std::time::Instant;

use ferron_core::Rng;
use ferron_fluids::smoke::{Border, Form, Shape, Smoke, SmokeSettings, Source, Transport, turned};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::{GpuContext, GpuTimers};

const KINDS: [Transport; 3] = [Transport::Simple, Transport::Corrected, Transport::Halves];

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
    // A card that had nothing to do is slow at first.
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < 0.7 {
        run(gpu, smoke, 20);
    }
    let timers = GpuTimers::new(gpu);
    let steps = 20;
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
    transport: Transport,
    rounds: u32,
) -> Smoke<D> {
    let size = 1.0 / cells as f32;
    let mut settings = SmokeSettings::<D>::new(D::per_axis(|_| cells), size, size / steps_for_cell);
    settings.sides = D::per_axis(|_| [Border::Wrap; 2]);
    settings.transport = transport;
    settings.pressure_rounds = rounds;
    settings.stuff_rounds = libm::ceilf(2.0 / steps_for_cell) as u32;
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
        // A ball of smoke in the middle, with a soft edge.
        let away = place - D::dvec(|_| 0.5);
        let away = (D::dot(away, away).sqrt() / 0.4).min(1.0);
        let smoke = 0.5 + 0.5 * libm::cos(0.5 * TAU * away);
        (D::vec(|axis| sum[axis] as f32), [smoke as f32, 0.0, 0.0])
    };
    Smoke::new(gpu, settings, 0, start).expect("the settings are fine")
}

/// Velocities and smoke on a grid of `cells`, each the mean of the cells in it.
fn coarse<D: Dim>(gpu: &GpuContext, smoke: &Smoke<D>, cells: u32) -> [Vec<D::DVec>; 2] {
    let fine = smoke.settings().cells[0];
    let ratio = fine / cells;
    let count = cells.pow(D::AXES as u32) as usize;
    let mean = |values: Vec<D::DVec>| {
        let mut out = vec![D::dvec(|_| 0.0); count];
        let share = 1.0 / f64::from(ratio.pow(D::AXES as u32));
        for (cell, value) in values.into_iter().enumerate() {
            let (mut rest, mut to, mut stride) = (cell as u32, 0, 1);
            for _ in 0..D::AXES {
                to += rest % fine / ratio * stride;
                rest /= fine;
                stride *= cells;
            }
            out[to as usize] += value * share;
        }
        out
    };
    let flow = smoke.read_flow(gpu).expect("the device works");
    let stuff = smoke.read_stuff(gpu).expect("the device works");
    [
        mean(
            (flow.iter())
                .map(|(u, _)| D::dvec(|axis| f64::from(u[axis])))
                .collect(),
        ),
        mean(
            (stuff.iter())
                .map(|cell| D::dvec(|axis| if axis == 0 { f64::from(cell[0]) } else { 0.0 }))
                .collect(),
        ),
    ]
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
    let mut right = swirls::<D>(gpu, fine, 2.0, Transport::Halves, 4);
    run(gpu, &mut right, (2.0 * fine as f32 * end) as u32);
    println!("\n{}D, against {fine} cells along each axis:\n", D::AXES);
    println!(
        "| Cells | Steps for a cell | Method | Off by | Energy | Smoke off by | Milliseconds for a step |"
    );
    println!("|--:|--:|---|--:|--:|--:|--:|");
    for n in grids {
        let [right, smoke] = coarse(gpu, &right, *n);
        println!(
            "| {n} | | The finer one | | {:.4} | | |",
            energy::<D>(&right)
        );
        for per in [0.25, 0.5, 1.0, 2.0] {
            for kind in KINDS {
                let mut own = swirls::<D>(gpu, *n, per, kind, 4);
                run(gpu, &mut own, (per * *n as f32 * end) as u32);
                let [found, own_smoke] = coarse(gpu, &own, *n);
                println!(
                    "| {n} | {per} | {kind:?} | {:.4} | {:.4} | {:.4} | {:.2} |",
                    off::<D>(&found, &right),
                    energy::<D>(&found),
                    off::<D>(&own_smoke, &smoke),
                    time(gpu, &mut own)
                );
            }
        }
    }
}

/// Every method in both boxes.
fn swirl_tables(gpu: &GpuContext) {
    compare::<D2>(gpu, 1024, &[128, 256], 0.5);
    compare::<D3>(gpu, 240, &[40, 80], 0.25);
}

/// Eddies that stay the same: in 2D those of Taylor and Green, in 3D those of Arnold, Beltrami and
/// Childress. The box and the highest speed along an axis are 1.
fn eddies<D: Dim>(at: D::DVec) -> D::DVec {
    let (sin, cos) = (
        |axis: usize| libm::sin(TAU * at[axis]),
        |axis: usize| libm::cos(TAU * at[axis]),
    );
    D::dvec(|axis| {
        if D::AXES == 2 {
            [sin(0) * cos(1), -cos(0) * sin(1)][axis]
        } else {
            0.5 * (sin((axis + 2) % 3) + cos((axis + 1) % 3))
        }
    })
}

/// How far smoke is from where the air took it, for blobs with a soft edge and with a sharp one.
fn moving_table(gpu: &GpuContext) {
    fn row<D: Dim>(gpu: &GpuContext, cells: u32, steps_for_cell: f32) {
        let end = 0.5;
        let size = 1.0 / cells as f32;
        let mut settings =
            SmokeSettings::<D>::new(D::per_axis(|_| cells), size, size / steps_for_cell);
        settings.sides = D::per_axis(|_| [Border::Wrap; 2]);
        settings.stuff_rounds *= libm::ceilf(1.0 / steps_for_cell) as u32;
        let blobs = |at: D::DVec| {
            let away = D::dvec(|axis| {
                let away = at[axis] - 0.4;
                away - libm::round(away)
            });
            let away = D::dot(away, away).sqrt() / 0.25;
            [
                if away < 1.0 {
                    0.5 + 0.5 * libm::cos(0.5 * TAU * away)
                } else {
                    0.0
                },
                if away < 0.7 { 1.0 } else { 0.0 },
            ]
        };
        let start = |at: D::Vec| {
            let at = D::dvec(|axis| f64::from(at[axis]));
            let (u, [soft, sharp]) = (eddies::<D>(at), blobs(at));
            (
                D::vec(|axis| u[axis] as f32),
                [soft as f32, 0.0, sharp as f32],
            )
        };
        let mut smoke = Smoke::new(gpu, settings, 0, start).expect("the settings are fine");
        let steps = (steps_for_cell * cells as f32 * end) as u32;
        run(gpu, &mut smoke, steps);
        let mut sums = [[0.0; 2]; 2];
        for (cell, found) in smoke
            .read_stuff(gpu)
            .expect("the device works")
            .iter()
            .enumerate()
        {
            let mut rest = cell as u32;
            let mut at = D::dvec(|_| 0.0);
            for axis in 0..D::AXES {
                at[axis] = (f64::from(rest % cells) + 0.5) / f64::from(cells);
                rest /= cells;
            }
            // Back to where this air was at the start (Runge and Kutta).
            let time = -f64::from(end) / 100.0;
            for _ in 0..100 {
                let a = eddies::<D>(at);
                let b = eddies::<D>(at + a * (0.5 * time));
                let c = eddies::<D>(at + b * (0.5 * time));
                let d = eddies::<D>(at + c * time);
                at += (a + (b + c) * 2.0 + d) * (time / 6.0);
            }
            for (blob, wanted) in blobs(at).into_iter().enumerate() {
                let away = f64::from(found[2 * blob]) - wanted;
                sums[blob][0] += away * away;
                sums[blob][1] += wanted * wanted;
            }
        }
        let [soft, sharp] = sums.map(|[off, all]| (off / all).sqrt());
        let each = time(gpu, &mut smoke);
        println!(
            "| {}D | {cells} | {steps_for_cell} | {soft:.4} | {sharp:.4} | {each:.2} | {:.0} |",
            D::AXES,
            each * f64::from(steps)
        );
    }
    println!("\nSmoke in eddies that stay the same:\n");
    println!(
        "| Box | Cells | Steps for a cell | Soft edge off by | Sharp edge off by | Milliseconds for a step | For all |"
    );
    println!("|---|--:|--:|--:|--:|--:|--:|");
    for steps_for_cell in [2.0, 1.0, 0.5] {
        for cells in [128, 256] {
            row::<D2>(gpu, cells, steps_for_cell);
        }
        for cells in [64, 128] {
            row::<D3>(gpu, cells, steps_for_cell);
        }
    }
}

/// Milliseconds for a step with smoke that rises, as in the scenes.
fn speed_table(gpu: &GpuContext) {
    fn step<D: Dim>(gpu: &GpuContext, cells: u32, thin: bool) -> f64 {
        let mut settings = SmokeSettings::<D>::new(D::per_axis(|_| cells), 1.0, 0.5);
        settings.sides = D::per_axis(|axis| {
            let wall = Border::Wall {
                heat: None,
                sticky: false,
            };
            [wall, if axis == 1 { Border::Open } else { wall }]
        });
        settings.gravity = D::vec(|axis| if axis == 1 { -0.1 } else { 0.0 });
        settings.thin = thin;
        let start = |at: D::Vec| {
            let warm = if at[1] < 0.2 * cells as f32 { 1.0 } else { 0.0 };
            (D::vec(|_| 0.0), [warm, warm, 0.0])
        };
        let mut smoke = Smoke::new(gpu, settings, 0, start).expect("it fits");
        run(gpu, &mut smoke, 10);
        time(gpu, &mut smoke)
    }
    println!("\nMilliseconds for a step:\n");
    println!("| Cells | Usual | Thin where it is hot |");
    println!("|---|--:|--:|");
    for n in [256, 512, 1024] {
        let [usual, thin] = [false, true].map(|thin| step::<D2>(gpu, n, thin));
        println!("| {n} x {n} | {usual:.2} | {thin:.2} |");
    }
    for n in [64, 128, 192] {
        let [usual, thin] = [false, true].map(|thin| step::<D3>(gpu, n, thin));
        println!("| {n} x {n} x {n} | {usual:.2} | {thin:.2} |");
    }
}

/// How much air each round leaves unaccounted for.
fn pressure_table(gpu: &GpuContext) {
    fn row<D: Dim>(gpu: &GpuContext, cells: u32, ball: bool) {
        print!(
            "| {}D, {cells} cells{} ",
            D::AXES,
            if ball { ", a ball" } else { "" }
        );
        for rounds in [1, 2, 4, 8] {
            let mut settings = SmokeSettings::<D>::new(D::per_axis(|_| cells), 1.0, 0.5);
            settings.pressure_rounds = rounds;
            settings.sides = D::per_axis(|_| [Border::Open; 2]);
            let still = |_| (D::vec(|_| 0.0), [0.0; 3]);
            let mut smoke = Smoke::new(gpu, settings, 1, still).expect("it fits");
            // One push out of nothing is all the pressure has to deal with.
            let mut settings = smoke.settings().clone();
            settings.sources = vec![Source {
                centre: D::vec(|_| 0.3 * cells as f32),
                radius: 0.1 * cells as f32,
                smoke: 0.0,
                heat: 0.0,
                fuel: 0.0,
                push: D::vec(|_| 2.0),
            }];
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            if ball {
                smoke.set_shapes(
                    gpu,
                    &mut encoder,
                    &[Shape {
                        form: Form::Ball {
                            radius: 0.2 * cells as f32,
                        },
                        place: D::vec(|_| 0.5 * cells as f32 + 0.3),
                        turn: turned(0.0),
                        body: 0,
                    }],
                );
            }
            smoke
                .change(gpu, &mut encoder, settings)
                .expect("the settings are fine");
            smoke.encode(&mut encoder, 1);
            gpu.queue.submit(Some(encoder.finish()));
            let leaks = smoke.read_leaks(gpu).expect("the device works");
            let most = leaks
                .iter()
                .fold(0.0_f32, |most, leak| most.max(leak.abs()));
            print!("| {most:.1e} ");
        }
        println!("|");
    }
    println!("\nThe most air that is missing in a cell after a push that gives a speed of 1:\n");
    println!("| Box | 1 round | 2 | 4 | 8 |");
    println!("|---|--:|--:|--:|--:|");
    for ball in [false, true] {
        for cells in [128, 512] {
            row::<D2>(gpu, cells, ball);
        }
        for cells in [64, 128] {
            row::<D3>(gpu, cells, ball);
        }
    }
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let has = |name: &str| words.iter().any(|word| word == name);
    let gpu = GpuContext::new_headless(has("--software")).expect("there is a GPU");
    println!(
        "{} ({})",
        gpu.adapter_info.name, gpu.adapter_info.driver_info
    );
    let parts = [
        ("swirls", swirl_tables as fn(&GpuContext)),
        ("moving", moving_table),
        ("speed", speed_table),
        ("pressure", pressure_table),
    ];
    let all = !parts.iter().any(|(name, _)| has(name));
    for (name, part) in parts {
        if all || has(name) {
            part(&gpu);
        }
    }
}
