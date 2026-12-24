//! How long a step of a liquid takes, and how still water stands with each way to find the pressure.
//! `make liquids-bench` runs it. `--software` measures lavapipe instead of the graphics card, and
//! `--speed` or `--rest` only one of the two.

use std::time::Instant;

use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, Pressure, Solid, Substance};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::{GpuContext, read_buffer};

const SAMPLES: usize = 9;
const STEPS: u32 = 10;

fn run<D: Dim>(gpu: &GpuContext, liquid: &mut Liquid<D>, steps: u32) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    liquid.encode(gpu, &mut encoder, steps);
    gpu.queue.submit(Some(encoder.finish()));
}

/// Median milliseconds for one step, from recording the work until it is done. The card has work all
/// the time, or it would slow down to save power.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time<D: Dim>(gpu: &GpuContext, liquid: &mut Liquid<D>) -> f64 {
    for _ in 0..3 {
        run(gpu, liquid, STEPS);
    }
    let mut last = gpu.queue.submit([]);
    let mut samples = vec![];
    let mut start = Instant::now();
    for _ in 0..=SAMPLES {
        run(gpu, liquid, STEPS);
        let next = gpu.queue.submit([]);
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(last),
                timeout: None,
            })
            .expect("the GPU finishes");
        last = next;
        samples.push(start.elapsed().as_secs_f64() * 1000.0 / f64::from(STEPS));
        start = Instant::now();
    }
    gpu.wait_idle().expect("the GPU finishes");
    // The first one only waited for what came before.
    samples.remove(0);
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

/// Let go of a block of water that fills a quarter of a tank and is half as high.
fn dam<D: Dim>(gpu: &GpuContext, count: u32, water: Substance, name: &str) {
    // The tank is a square or a cube with a side of 1.
    let filled = 0.25;
    let spacing = libm::pow(filled / f64::from(count), 1.0 / D::AXES as f64) as f32;
    let corner = D::vec(|_| 0.0);
    let size = D::vec(|_| 1.0);
    let mut settings = LiquidSettings::<D>::new(corner, size, spacing, vec![water]);
    if water.tension == 0.0 {
        settings.time_step *= 1.5;
    }
    let time_step = settings.time_step;
    let mut fill = Fill::<D>::default();
    fill.block(spacing, corner, D::vec(|axis| [0.5, 0.5, 1.0][axis]), 0);
    let tank = Solid::tank(corner, size, spacing);
    let mut liquid = Liquid::new(gpu, settings, &fill, &[tank]).expect("the device can hold it");
    let first = time(gpu, &mut liquid);
    // Until it has reached the other side, and in larger tanks also come back.
    let until = ((1.0 / time_step) as u32).min(800);
    for _ in 0..until.div_ceil(STEPS) {
        run(gpu, &mut liquid, STEPS);
    }
    let later = time(gpu, &mut liquid);
    let effort = liquid.read_effort(gpu).expect("the effort can be read");
    println!(
        "| {name}, {}D | {} | {:.2} | {first:.2} | {later:.2} | {} + {} + {} | {:.1} |",
        D::AXES,
        fill.len(),
        time_step * 1000.0,
        effort.pressure_rounds,
        effort.shift_rounds,
        effort.viscosity_rounds,
        later / f64::from(time_step * 1000.0),
    );
}

/// Let water stand for a second, and see how far it sinks and how much it moves.
fn stand(gpu: &GpuContext, pressure: Pressure) {
    let spacing = 0.02;
    let corner = [0.0; 3].into();
    let mut settings = LiquidSettings::<D3>::new(
        corner,
        [0.6, 0.6, 0.6].into(),
        spacing,
        vec![Substance {
            tension: 0.0,
            ..Substance::WATER
        }],
    );
    settings.pressure = pressure;
    let steps = (1.0 / settings.time_step) as u32;
    let mut fill = Fill::<D3>::default();
    fill.block(spacing, corner, [0.6, 0.4, 0.6].into(), 0);
    let tank = Solid::tank(corner, settings.size, spacing);
    let mut liquid = Liquid::new(gpu, settings, &fill, &[tank]).expect("the device can hold it");
    for _ in 0..steps.div_ceil(STEPS) {
        run(gpu, &mut liquid, STEPS);
    }
    let read = |buffer| -> Vec<f32> {
        read_buffer(gpu, buffer, fill.len() * 3).expect("the buffer can be read")
    };
    let count = fill.len() as f64;
    let heights = read(liquid.positions());
    let height: f64 = heights
        .iter()
        .skip(1)
        .step_by(3)
        .map(|y| f64::from(*y))
        .sum();
    let sunk = (0.4 - 2.0 * height / count) / f64::from(spacing);
    let speeds = read(liquid.velocities());
    let squares: f64 = speeds.iter().map(|v| f64::from(v * v)).sum();
    let took = time(gpu, &mut liquid);
    let name = match pressure {
        Pressure::DivergenceFree { tolerance, .. } => format!("Divergence-free, {tolerance:.0e}"),
        Pressure::PositionBased { rounds } => format!("Position-based, {rounds} rounds"),
    };
    println!(
        "| {name} | {sunk:.2} | {:.3} | {took:.2} |",
        libm::sqrt(squares / count)
    );
}

fn main() {
    let asked = |flag: &str| std::env::args().any(|argument| argument == flag);
    let software = asked("--software");
    let gpu = GpuContext::new_headless(software).expect("a Vulkan device");
    println!(
        "Adapter: {}, driver {} {}",
        gpu.adapter_info.name, gpu.adapter_info.driver, gpu.adapter_info.driver_info
    );
    if !asked("--rest") {
        speed(&gpu, software);
    }
    if !asked("--speed") {
        rest(&gpu);
    }
}

fn speed(gpu: &GpuContext, software: bool) {
    println!(
        "|  | Particles | Time step (ms) | First steps take (ms) | Later (ms) | Rounds: pressure + shifts + viscosity | Seconds for one |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- |");
    let counts: &[u32] = if software {
        &[10_000]
    } else {
        &[10_000, 100_000, 300_000, 1_000_000]
    };
    let water = Substance {
        tension: 0.0,
        ..Substance::WATER
    };
    for count in counts {
        if *count < 1_000_000 {
            dam::<D2>(gpu, *count, water, "Water");
        }
        dam::<D3>(gpu, *count, water, "Water");
    }
    let honey = Substance {
        tension: 0.0,
        ..Substance::HONEY
    };
    dam::<D3>(gpu, counts[counts.len().min(2) - 1], honey, "Honey");
    dam::<D3>(gpu, 10_000, Substance::WATER, "Water with tension");
}

fn rest(gpu: &GpuContext) {
    println!("| Pressure | Sunk (particles) | Speed at rest (m/s) | Step (ms) |");
    println!("| --- | --- | --- | --- |");
    for tolerance in [1e-3, 1e-4, 1e-5] {
        let most = 100;
        stand(gpu, Pressure::DivergenceFree { tolerance, most });
    }
    for rounds in [3, 10, 30] {
        stand(gpu, Pressure::PositionBased { rounds });
    }
}
