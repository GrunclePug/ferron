//! How exact airflow is and how long it takes, for each kind of collision and storage.
//! `make air-bench` runs all of it, and `ARGS=waves`, for example, only one part.
//! `--software` measures lavapipe instead of the graphics card.

use std::f64::consts::TAU;
use std::time::Instant;

use ferron_fluids::air::{Air, AirSettings, Collision, Form, Shape, Side, Solid, Storage, turned};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::{GpuContext, GpuTimers};

const KINDS: [Collision; 6] = [
    Collision::OneRate,
    Collision::TwoRates,
    Collision::CentralMoments,
    Collision::Regularized,
    Collision::Cumulants,
    Collision::Sharp,
];

/// A box that wraps around, with cells and steps of size 1 and still air of density 1.
fn endless<D: Dim>(cells: D::PerAxis<u32>, viscosity: f64) -> AirSettings<D> {
    AirSettings::new(cells, 1.0, 1.0, viscosity as f32)
}

fn run<D: Dim>(gpu: &GpuContext, air: &mut Air<D>, steps: u32) {
    let mut left = steps;
    while left > 0 {
        let now = left.min(200);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        air.encode(&mut encoder, now);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the GPU finishes");
        left -= now;
    }
}

/// Velocity and pressure of a flow that keeps its shape, where the place counts from 0 to 2 pi,
/// for a mean square speed of 1.
fn steady_shape<D: Dim>(place: D::DVec) -> (D::DVec, f64) {
    let s = |axis: usize| libm::sin(place[axis]);
    let c = |axis: usize| libm::cos(place[axis]);
    if D::AXES == 2 {
        let speed = std::f64::consts::SQRT_2;
        let velocity = [speed * s(0) * c(1), -speed * c(0) * s(1)];
        let pressure = 0.5 * (libm::cos(2.0 * place[0]) + libm::cos(2.0 * place[1]));
        (D::dvec(|axis| velocity[axis]), pressure)
    } else {
        let size = 1.0 / 3.0_f64.sqrt();
        let velocity = D::dvec(|axis| [s(2) + c(1), s(0) + c(2), s(1) + c(0)][axis] * size);
        (velocity, 0.5 - 0.5 * D::dot(velocity, velocity))
    }
}

/// How wrong the velocity is when half of it is left, and how much more of it is gone than
/// should be, both as a part of what is left. `wind` carries all of it along.
fn waves<D: Dim>(
    gpu: &GpuContext,
    cells: u32,
    viscosity: f64,
    speed: f64,
    wind: f64,
    collision: Collision,
    storage: Storage,
) -> (f64, f64) {
    let mut settings = endless::<D>(D::per_axis(|_| cells), viscosity);
    settings.collision = collision;
    settings.storage = storage;
    let k = TAU / f64::from(cells);
    let start = |at: D::Vec| {
        let (velocity, pressure) = steady_shape::<D>(D::dvec(|axis| k * f64::from(at[axis])));
        (
            D::vec(|axis| (wind + speed * velocity[axis]) as f32),
            (speed * speed * pressure) as f32,
        )
    };
    let mut air = Air::new(gpu, settings, 0, start).expect("the settings are fine");
    let fading = viscosity * k * k * if D::AXES == 2 { 2.0 } else { 1.0 };
    let steps = libm::round(std::f64::consts::LN_2 / fading) as u32;
    run(gpu, &mut air, steps);
    let left = speed * libm::exp(-fading * f64::from(steps));
    let (mut wrong, mut all, mut along) = (0.0, 0.0, 0.0);
    let found = air.read_flow(gpu).expect("the device works");
    for (cell, (velocity, _)) in found.iter().enumerate() {
        let mut rest = cell as u32;
        let place = D::dvec(|_| {
            let at = rest % cells;
            rest /= cells;
            k * (f64::from(at) + 0.5 - wind * f64::from(steps))
        });
        let right = steady_shape::<D>(place).0 * left;
        let found = D::dvec(|axis| f64::from(velocity[axis]) - wind);
        wrong += D::dot(found - right, found - right);
        along += D::dot(found, right);
        all += D::dot(right, right);
    }
    ((wrong / all).sqrt(), 1.0 - along / all)
}

fn wave_tables(gpu: &GpuContext) {
    println!("\nEddies that keep their shape, error of the velocity at half of the speed:\n");
    println!("| Collisions | Storage | Box | Wind | Viscosity | 16 cells | 32 cells | 64 cells |");
    println!("|---|---|---|--:|--:|--:|--:|--:|");
    let row = |deep: bool, wind: f64, viscosity: f64, kind: Collision, storage: Storage| {
        print!(
            "| {kind:?} | {storage:?} | {}D | {wind} | {viscosity} ",
            2 + u8::from(deep)
        );
        for cells in [16, 32, 64] {
            // Finer grids have slower eddies, so that sound counts as much faster.
            let speed = 0.4 / f64::from(cells);
            let (error, _) = if deep {
                waves::<D3>(gpu, cells, viscosity, speed, wind, kind, storage)
            } else {
                waves::<D2>(gpu, cells, viscosity, speed, wind, kind, storage)
            };
            print!("| {error:.1e} ");
        }
        println!("|");
    };
    for (deep, viscosity) in [(false, 0.002), (true, 0.02)] {
        for wind in [0.0, 0.1] {
            for kind in KINDS {
                if deep || kind != Collision::Sharp {
                    row(deep, wind, viscosity, kind, Storage::Full);
                }
            }
            row(deep, wind, viscosity, Collision::Cumulants, Storage::Half);
        }
    }
}

/// Milliseconds on the GPU for what `record` puts between the timestamps.
fn median(
    gpu: &GpuContext,
    mut record: impl FnMut(&mut wgpu::CommandEncoder, Option<wgpu::ComputePassTimestampWrites<'_>>),
) -> f64 {
    let timers = GpuTimers::new(gpu).expect("the GPU has timers");
    let mut samples: Vec<f64> = (0..9)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            record(&mut encoder, Some(timers.compute_writes(0)));
            timers.resolve(&mut encoder, 2);
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle().expect("the GPU finishes");
            timers.read_pass_ms(gpu, 1).expect("the GPU has timers")[0]
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[4]
}

/// Milliseconds from sending what `record` records until it is done.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn whole(gpu: &GpuContext, mut record: impl FnMut(&mut wgpu::CommandEncoder)) -> f64 {
    let mut samples: Vec<f64> = (0..15)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            record(&mut encoder);
            let commands = encoder.finish();
            let start = Instant::now();
            gpu.queue.submit(Some(commands));
            gpu.wait_idle().expect("the GPU finishes");
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[7]
}

/// Millions of cells that take a step in a second.
fn speed<D: Dim>(gpu: &GpuContext, cells: u32, collision: Collision, storage: Storage) -> f64 {
    let mut settings = endless::<D>(D::per_axis(|_| cells), 0.01);
    settings.collision = collision;
    settings.storage = storage;
    let mut air = Air::new(gpu, settings, 0, |_| (D::vec(|_| 0.01), 0.0)).expect("it fits");
    let steps = 50;
    let ms = median(gpu, |encoder, writes| {
        air.encode_timed(encoder, steps, writes)
    });
    let count = (0..D::AXES).map(|_| f64::from(cells)).product::<f64>();
    count * f64::from(steps) / ms / 1000.0
}

fn speed_table(gpu: &GpuContext) {
    println!("\nMillions of cells that take a step in a second:\n");
    println!("| Collisions | Storage | 2D, 2048 x 2048 | 3D, 192 x 192 x 192 |");
    println!("|---|---|--:|--:|");
    for storage in [Storage::Full, Storage::Half] {
        for kind in KINDS {
            let flat = speed::<D2>(gpu, 2048, kind, storage);
            let deep = speed::<D3>(gpu, 192, kind, storage);
            println!("| {kind:?} | {storage:?} | {flat:.0} | {deep:.0} |");
        }
    }
}

/// The energy of eddies that break up into smaller ones, at a Reynolds number of 1600, at every
/// half unit of time. The energy at the start is 1/8.
fn rough(gpu: &GpuContext, cells: u32, kind: Collision, storage: Storage, eddies: f32) -> Vec<f64> {
    let speed = 0.1 / 3.0_f64.sqrt();
    let k = TAU / f64::from(cells);
    let mut settings = endless::<D3>([cells; 3], speed / k / 1600.0);
    settings.collision = kind;
    settings.storage = storage;
    settings.small_eddies = eddies;
    let start = |at: <D3 as Dim>::Vec| {
        let [x, y, z] = [0, 1, 2].map(|axis| k * f64::from(at[axis]));
        let (s, c) = (libm::sin, libm::cos);
        let velocity = [s(x) * c(y) * c(z), -c(x) * s(y) * c(z), 0.0];
        let pressure = (c(2.0 * x) + c(2.0 * y)) * (c(2.0 * z) + 2.0) / 16.0;
        (
            D3::vec(|axis| (speed * velocity[axis]) as f32),
            (speed * speed * pressure) as f32,
        )
    };
    let mut air = Air::new(gpu, settings, 0, start).expect("the settings are fine");
    let mut done = 0;
    (0..=20)
        .map(|half| {
            let until = libm::round(0.5 * f64::from(half) / k / speed) as u32;
            run(gpu, &mut air, until - done);
            done = until;
            let flow = air.read_flow(gpu).expect("the device works");
            let sum: f64 = flow
                .iter()
                .map(|(u, _)| {
                    (0..3)
                        .map(|a| f64::from(u[a]) * f64::from(u[a]))
                        .sum::<f64>()
                })
                .sum();
            0.5 * sum / flow.len() as f64 / speed / speed
        })
        .collect()
}

/// Drag and lift of a cylinder in a channel, after Schäfer and Turek (1996). It has `n` cells
/// across. The fastest wind takes `lattice` cells in a step.
#[expect(clippy::too_many_arguments, reason = "each of them is measured")]
fn channel(
    gpu: &GpuContext,
    n: u32,
    kind: Collision,
    storage: Storage,
    most: f64,
    lattice: f64,
    time: f64,
    settle: f32,
) -> Vec<(f64, f64, f64)> {
    let size = 0.1 / f64::from(n);
    let step = lattice * size / most;
    let still = Side::Wall {
        velocity: D2::vec(|_| 0.0),
    };
    let settings = AirSettings::<D2> {
        cells: [22 * n + 1, 41 * n / 10],
        cell_size: size as f32,
        time_step: step as f32,
        viscosity: 0.001,
        density: 1.0,
        push: D2::vec(|_| 0.0),
        sides: [
            [
                Side::Wind {
                    velocity: D2::vec(|axis| [most as f32, 0.0][axis]),
                    duct: true,
                },
                Side::Open,
            ],
            [still, still],
        ],
        fans: Vec::new(),
        collision: kind,
        storage,
        small_eddies: 0.0,
        settle_time: settle,
        outside_push: false,
    };
    let start = |at: <D2 as Dim>::Vec| {
        let across = at[1] / 0.41;
        let speed = 4.0 * most as f32 * across * (1.0 - across);
        (D2::vec(|axis| [speed, 0.0][axis]), 0.0)
    };
    let mut air = Air::new(gpu, settings, 1, start).expect("the settings are fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let centre = [0.2 + 0.5 * size as f32, 0.2];
    air.set_solids(gpu, &mut encoder, |at| Solid {
        distance: libm::hypotf(at[0] - centre[0], at[1] - centre[1]) - 0.05,
        body: 0,
    });
    gpu.queue.submit(Some(encoder.finish()));
    let steps = libm::round(time / step) as u32;
    let every = if time > 20.0 { steps / 10 } else { 20 };
    let mean = 2.0 / 3.0 * most;
    let unit = 2.0 / (mean * mean * 0.1);
    (0..steps / every)
        .map(|i| {
            run(gpu, &mut air, every);
            let force = air.read_forces(gpu).expect("the device works")[0].force;
            (
                f64::from((i + 1) * every) * step,
                force[0] * unit,
                force[1] * unit,
            )
        })
        .collect()
}

/// Mean and half of the way from the lowest to the highest drag, the same for lift, and how often
/// the lift goes up and down in a unit of time.
fn shedding(series: &[(f64, f64, f64)], from: f64) -> [f64; 5] {
    let late: Vec<_> = series.iter().filter(|(time, ..)| *time >= from).collect();
    let ends = |value: &dyn Fn(&(f64, f64, f64)) -> f64| {
        let least = late.iter().map(|v| value(v)).fold(f64::INFINITY, f64::min);
        let most = late
            .iter()
            .map(|v| value(v))
            .fold(f64::NEG_INFINITY, f64::max);
        (0.5 * (least + most), 0.5 * (most - least))
    };
    let (drag, drag_swing) = ends(&|v| v.1);
    let (lift, lift_swing) = ends(&|v| v.2);
    // When the lift goes up through its middle.
    let mut ups = Vec::new();
    for pair in late.windows(2) {
        let (a, b) = (pair[0].2 - lift, pair[1].2 - lift);
        if a < 0.0 && b >= 0.0 {
            ups.push(pair[0].0 - a / (b - a) * (pair[1].0 - pair[0].0));
        }
    }
    let often = match ups[..] {
        [first, .., last] => (ups.len() - 1) as f64 / (last - first),
        _ => 0.0,
    };
    [drag, drag_swing, lift, lift_swing, often]
}

/// How much of a sound or an eddy comes back from the sides. The same is done in a box four times
/// as wide, whose sides are too far away to matter, and this is the mean square difference of the
/// pressure and of the velocity, as a part of the ones at the start.
fn echo(gpu: &GpuContext, sound: bool, inlet: bool, settle: f32, steps: u32) -> [f64; 2] {
    let wind = 0.05;
    let cells = 128;
    let run_box = |wide: u32| {
        let mut settings = endless::<D2>([cells * wide; 2], 0.002);
        let blow = Side::Wind {
            velocity: D2::vec(|axis| [wind, 0.0][axis]),
            duct: false,
        };
        settings.sides = [
            [if inlet { blow } else { Side::Open }, Side::Open],
            [Side::Open; 2],
        ];
        settings.settle_time = settle;
        let middle = (cells * wide) as f32 * 0.5;
        let start = |at: <D2 as Dim>::Vec| {
            let (x, y) = (at[0] - middle, at[1] - middle);
            let bell = libm::expf(-(x * x + y * y) / 64.0);
            if sound {
                (D2::vec(|axis| [wind, 0.0][axis]), 1e-3 * bell)
            } else {
                // The pressure keeps the eddy together.
                let turn = 0.02 / 8.0 * bell.sqrt();
                (
                    D2::vec(|axis| [wind - y * turn, x * turn][axis]),
                    -0.5 * 0.02 * 0.02 * bell,
                )
            }
        };
        let mut air = Air::new(gpu, settings, 0, start).expect("the settings are fine");
        let first = air.read_flow(gpu).expect("the device works");
        run(gpu, &mut air, steps);
        let cut = |flow: Vec<(<D2 as Dim>::Vec, f32)>| -> Vec<[f64; 3]> {
            let low = cells * (wide - 1) / 2;
            flow.iter()
                .enumerate()
                .filter(|(i, _)| {
                    let (x, y) = (*i as u32 % (cells * wide), *i as u32 / (cells * wide));
                    x >= low && x < low + cells && y >= low && y < low + cells
                })
                .map(|(_, (u, p))| {
                    [
                        f64::from(u[0]) - f64::from(wind),
                        f64::from(u[1]),
                        f64::from(*p),
                    ]
                })
                .collect()
        };
        (
            cut(first),
            cut(air.read_flow(gpu).expect("the device works")),
        )
    };
    let (first, own) = run_box(1);
    let (_, right) = run_box(4);
    let sum =
        |flow: &[[f64; 3]], part: &dyn Fn(&[f64; 3]) -> f64| -> f64 { flow.iter().map(part).sum() };
    let off: Vec<[f64; 3]> = own
        .iter()
        .zip(&right)
        .map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]])
        .collect();
    let speed =
        |v: &[f64; 3]| v[0] * v[0] + v[1] * v[1] + if sound { 3.0 * v[2] * v[2] } else { 0.0 };
    let pressure = |v: &[f64; 3]| v[2] * v[2];
    [
        (sum(&off, &speed) / sum(&first, &speed)).sqrt(),
        (sum(&off, &pressure) / sum(&first, &pressure)).sqrt(),
    ]
}

/// A cylinder or a ball in open wind.
#[derive(Clone, Copy)]
struct Blow<D: Dim> {
    /// Cells across the body, and how many bodies long, high and deep the box is.
    cells: u32,
    size: [u32; 3],
    reynolds: f64,
    /// Cells that the wind takes in a step.
    lattice: f64,
    collision: Collision,
    storage: Storage,
    round: Side<D>,
    settle: f32,
    /// How long to wait and how long to measure. The time that the wind takes to cross the body
    /// counts as 1.
    times: [f64; 2],
}

/// Drag and lift, as parts of the push of the wind on the area of the body.
fn blow<D: Dim>(gpu: &GpuContext, plan: Blow<D>) -> Vec<(f64, f64, f64)> {
    let size = 1.0 / f64::from(plan.cells);
    let step = plan.lattice * size;
    let along = |axis: usize| if axis == 0 { 1.0 } else { 0.0 };
    let wind = Side::Wind {
        velocity: D::vec(along),
        duct: false,
    };
    let settings = AirSettings::<D> {
        cells: D::per_axis(|axis| plan.cells * plan.size[axis]),
        cell_size: size as f32,
        time_step: step as f32,
        viscosity: (1.0 / plan.reynolds) as f32,
        density: 1.0,
        push: D::vec(|_| 0.0),
        sides: D::per_axis(|axis| {
            if axis == 0 {
                [wind, Side::Open]
            } else {
                [plan.round; 2]
            }
        }),
        fans: Vec::new(),
        collision: plan.collision,
        storage: plan.storage,
        small_eddies: 0.0,
        settle_time: plan.settle,
        outside_push: false,
    };
    let centre = D::vec(|axis| plan.size[axis] as f32 * if axis == 0 { 0.3 } else { 0.5 });
    let square = |v: D::Vec| (0..D::AXES).map(|axis| v[axis] * v[axis]).sum::<f32>();
    let start = |at: D::Vec| {
        // A little eddy behind the body gets things going.
        let away = at - centre - D::vec(|axis| [1.0, 0.5, 0.2][axis]);
        let turn = 0.3 * libm::expf(-square(away) * 2.0);
        let speed = [1.0 - away[1] * turn, away[0] * turn, 0.0];
        (D::vec(|axis| speed[axis]), 0.0)
    };
    let mut air = Air::new(gpu, settings, 1, start).expect("the settings are fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    air.set_solids(gpu, &mut encoder, |at| Solid {
        distance: square(at - centre).sqrt() - 0.5,
        body: 0,
    });
    gpu.queue.submit(Some(encoder.finish()));
    let early = libm::round(plan.times[0] / step) as u32;
    run(gpu, &mut air, early);
    let every = 40;
    let area = if D::AXES == 2 {
        1.0
    } else {
        std::f64::consts::FRAC_PI_4
    };
    (0..libm::round(plan.times[1] / step) as u32 / every)
        .map(|i| {
            run(gpu, &mut air, every);
            let force = air.read_forces(gpu).expect("the device works")[0].force * (2.0 / area);
            (
                f64::from(early + (i + 1) * every) * step,
                force[0],
                force[1],
            )
        })
        .collect()
}

/// Speed across the middle of a square box whose lid moves, for a Reynolds number of 100 and
/// 1000 (Ghia, Ghia and Shin 1982, table 1).
const GHIA: [[f64; 3]; 15] = [
    [0.9766, 0.84123, 0.65928],
    [0.9688, 0.78871, 0.57492],
    [0.9609, 0.73722, 0.51117],
    [0.9531, 0.68717, 0.46604],
    [0.8516, 0.23151, 0.33304],
    [0.7344, 0.00332, 0.18719],
    [0.6172, -0.13641, 0.05702],
    [0.5000, -0.20581, -0.06080],
    [0.4531, -0.21090, -0.10648],
    [0.2813, -0.15662, -0.27805],
    [0.1719, -0.10150, -0.38289],
    [0.1016, -0.06434, -0.29730],
    [0.0703, -0.04775, -0.22220],
    [0.0625, -0.04192, -0.20196],
    [0.0547, -0.03717, -0.18109],
];

/// The largest error of the speed across the middle, as a part of the speed of the lid.
fn cavity(
    gpu: &GpuContext,
    cells: u32,
    reynolds: f64,
    lid: f32,
    kind: Collision,
    storage: Storage,
) -> f64 {
    let column = if reynolds < 500.0 { 1 } else { 2 };
    let mut settings = endless::<D2>([cells; 2], f64::from(lid) * f64::from(cells) / reynolds);
    settings.collision = kind;
    settings.storage = storage;
    let wall = |speed: f32| Side::Wall {
        velocity: D2::vec(|axis| [speed, 0.0][axis]),
    };
    settings.sides = [[wall(0.0); 2], [wall(0.0), wall(lid)]];
    let still = |_| (D2::vec(|_| 0.0), 0.0);
    let mut air = Air::new(gpu, settings, 0, still).expect("the settings are fine");
    let time = if reynolds < 500.0 { 25.0 } else { 80.0 };
    run(gpu, &mut air, (time * cells as f32 / lid) as u32);
    let flow = air.read_flow(gpu).expect("the device works");
    let at = |row: u32| {
        let cell = (row * cells + cells / 2) as usize;
        f64::from(flow[cell - 1].0[0] + flow[cell].0[0]) / 2.0 / f64::from(lid)
    };
    GHIA.iter()
        .map(|row| {
            let place = row[0] * f64::from(cells) - 0.5;
            let low = (place as u32).min(cells - 2);
            let part = place - f64::from(low);
            (at(low) * (1.0 - part) + at(low + 1) * part - row[column]).abs()
        })
        .fold(0.0, f64::max)
}

fn breakup_table(gpu: &GpuContext) {
    println!("\nEddies that break up (Taylor and Green, Reynolds number 1600). The largest");
    println!(
        "difference of the energy from a run with 256 cells, as a part of the start, and when"
    );
    println!("the energy falls fastest and how fast:\n");
    println!("| Collisions | Storage | Cells | Off by | At | Loss |");
    println!("|---|---|--:|--:|--:|--:|");
    let mut right: Vec<f64> = Vec::new();
    let mut row = |cells: u32, kind: Collision, storage: Storage, eddies: f32| {
        let energy = rough(gpu, cells, kind, storage, eddies);
        let loss: Vec<f64> = energy
            .windows(2)
            .map(|pair| 2.0 * (pair[0] - pair[1]))
            .collect();
        let (at, most) =
            loss.iter().enumerate().fold(
                (0, 0.0),
                |a, (i, loss)| if *loss > a.1 { (i, *loss) } else { a },
            );
        if right.is_empty() {
            right.clone_from(&energy);
        }
        let off = energy
            .iter()
            .zip(&right)
            .map(|(a, b)| (a - b).abs() / energy[0])
            .fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b) });
        let name = if eddies > 0.0 {
            format!("{kind:?}, small eddies {eddies}")
        } else {
            format!("{kind:?}")
        };
        println!(
            "| {name} | {storage:?} | {cells} | {off:.4} | {:.2} | {most:.4} |",
            0.5 * at as f64 + 0.25
        );
    };
    row(256, Collision::Sharp, Storage::Half, 0.0);
    for kind in [Collision::OneRate, Collision::Cumulants, Collision::Sharp] {
        row(128, kind, Storage::Full, 0.0);
    }
    row(128, Collision::Sharp, Storage::Half, 0.0);
    for kind in KINDS {
        row(64, kind, Storage::Full, 0.0);
    }
    row(64, Collision::Cumulants, Storage::Full, 0.1);
}

fn channel_tables(gpu: &GpuContext) {
    println!("\nA cylinder in a channel (Schäfer and Turek 1996). The wind takes up to 0.05 cells");
    println!("in a step.\n\nReynolds number 20, published: drag 5.5795, lift 0.0106.\n");
    println!("| Cells across | Drag | Lift |");
    println!("|--:|--:|--:|");
    for n in [10, 20, 40] {
        let series = channel(
            gpu,
            n,
            Collision::Cumulants,
            Storage::Full,
            0.3,
            0.05,
            30.0,
            0.0,
        );
        let (_, drag, lift) = series[series.len() - 1];
        println!("| {n} | {drag:.4} | {lift:.4} |");
    }
    println!(
        "\nReynolds number 100, published: drag 3.1884, lift 1.0033 up and down, 3.0189 times"
    );
    println!("in a unit of time.\n");
    println!("| Cells across | Storage | Drag | Lift up and down | Times |");
    println!("|--:|---|--:|--:|--:|");
    for (n, storage) in [
        (10, Storage::Full),
        (20, Storage::Full),
        (20, Storage::Half),
        (40, Storage::Half),
    ] {
        let series = channel(gpu, n, Collision::Cumulants, storage, 1.5, 0.05, 12.0, 0.0);
        let [drag, _, _, lift, often] = shedding(&series, 8.0);
        println!("| {n} | {storage:?} | {drag:.4} | {lift:.4} | {often:.4} |");
    }
}

fn wind_table(gpu: &GpuContext) {
    println!("\nOpen wind, Reynolds number 100. The box is 40 diameters long and 30 wide for the");
    println!("cylinder, 16 and 10 for the ball.\n");
    println!("| Body | Collisions | Cells across | Drag | Lift up and down | Strouhal number |");
    println!("|---|---|--:|--:|--:|--:|");
    let plan = Blow::<D2> {
        cells: 20,
        size: [40, 30, 1],
        reynolds: 100.0,
        lattice: 0.05,
        collision: Collision::Cumulants,
        storage: Storage::Half,
        round: Side::Slip,
        settle: 20.0,
        times: [120.0, 60.0],
    };
    let [drag, _, _, lift, often] = shedding(&blow(gpu, plan), 0.0);
    println!("| Cylinder | Cumulants | 20 | {drag:.3} | {lift:.3} | {often:.4} |");
    for cells in [10, 16] {
        for collision in [Collision::Cumulants, Collision::Sharp] {
            let plan = Blow::<D3> {
                cells,
                size: [16, 10, 10],
                reynolds: 100.0,
                lattice: 0.08,
                collision,
                storage: Storage::Half,
                round: Side::Slip,
                settle: 10.0,
                times: [30.0, 5.0],
            };
            let [drag, ..] = shedding(&blow(gpu, plan), 0.0);
            println!("| Ball | {collision:?} | {cells} | {drag:.3} | | |");
        }
    }
}

fn side_table(gpu: &GpuContext) {
    println!("\nWhat comes back from the sides of a box, as a part of what was there:\n");
    println!("| Low x | Settle time | Sound | Eddy, half out | Eddy, gone |");
    println!("|---|--:|--:|--:|--:|");
    for inlet in [false, true] {
        for settle in [0.0, 100.0, 1000.0] {
            let sound = echo(gpu, true, inlet, settle, 260)[0];
            let half = echo(gpu, false, inlet, settle, 1300)[0];
            let gone = echo(gpu, false, inlet, settle, 2600)[0];
            let name = if inlet { "Wind" } else { "Open" };
            println!("| {name} | {settle} | {sound:.3} | {half:.3} | {gone:.3} |");
        }
    }
}

fn cavity_table(gpu: &GpuContext) {
    println!(
        "\nA box with a lid that moves. The largest error of the speed across the middle, as a"
    );
    println!("part of the speed of the lid (Ghia, Ghia and Shin 1982):\n");
    println!("| Reynolds number | 64 cells | 128 cells | 256 cells |");
    println!("|--:|--:|--:|--:|");
    for reynolds in [100.0, 1000.0] {
        print!("| {reynolds} ");
        for cells in [64, 128, 256] {
            let off = cavity(
                gpu,
                cells,
                reynolds,
                0.1,
                Collision::Cumulants,
                Storage::Full,
            );
            print!("| {off:.4} ");
        }
        println!("|");
    }
}

/// Milliseconds on the GPU for steps with a push for every cell, and for moving a few shapes.
fn body_table(gpu: &GpuContext) {
    println!("\n192 x 192 x 192 cells, half storage, milliseconds:\n");
    println!("| What | Time |");
    println!("|---|--:|");
    let mut settings = endless::<D3>([192; 3], 0.01);
    settings.storage = Storage::Half;
    for outside in [false, true] {
        settings.outside_push = outside;
        let mut air =
            Air::new(gpu, settings.clone(), 8, |_| (D3::vec(|_| 0.01), 0.0)).expect("it fits");
        let ms = median(gpu, |encoder, writes| air.encode_timed(encoder, 20, writes)) / 20.0;
        let name = if outside {
            "A step with a push for every cell"
        } else {
            "A step"
        };
        println!("| {name} | {ms:.2} |");
        if outside {
            continue;
        }
        for count in [1, 8, 64] {
            let mut shift = 0.0;
            let ms = whole(gpu, |encoder| {
                shift += 0.3;
                let shapes: Vec<_> = (0..count)
                    .map(|i| Shape {
                        form: Form::Block {
                            half: D3::vec(|axis| [12.0, 5.0, 8.0][axis]),
                            round: 1.0,
                        },
                        place: D3::vec(|axis| {
                            shift + 24.0 + 48.0 * [i % 4, i / 4 % 4, i / 16][axis] as f32
                        }),
                        turn: turned(0.1 * shift),
                        body: i % 8,
                    })
                    .collect();
                air.set_shapes(gpu, encoder, &shapes);
            });
            println!("| Moving {count} blocks | {ms:.2} |");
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
        ("waves", wave_tables as fn(&GpuContext)),
        ("speed", speed_table),
        ("breakup", breakup_table),
        ("channel", channel_tables),
        ("wind", wind_table),
        ("sides", side_table),
        ("cavity", cavity_table),
        ("bodies", body_table),
    ];
    let all = !parts.iter().any(|(name, _)| has(name));
    for (name, part) in parts {
        if all || has(name) {
            part(&gpu);
        }
    }
}
