//! How long a step of matter takes. `make materials-bench` runs it, and `--software` measures
//! lavapipe instead of the graphics card.

use std::time::Instant;

use ferron_core::{D2, D3, Dim, Rng};
use ferron_gpu::GpuContext;
use ferron_materials::{Contact, Material, Matter, MatterSettings, Piece, Start};

const SAMPLES: usize = 9;
const STEPS: u32 = 10;

/// A block of matter on the floor of a box that has room for it to flow. Returns the time of a
/// step in milliseconds and the longest step in milliseconds.
#[expect(clippy::disallowed_methods, reason = "this measures time")]
fn measure<D: Dim>(gpu: &GpuContext, material: Material, count: u32) -> (f64, f32) {
    let each = if D::AXES == 2 { 4.0 } else { 8.0 };
    let side = libm::pow(f64::from(count) / each, 1.0 / D::AXES as f64).round() as u32;
    let cell = 0.01;
    let materials = vec![material];
    let settings = MatterSettings::<D> {
        lower: D::vec(|_| 0.0),
        cell,
        cells: D::per_axis(|axis| if axis == 1 { side + side / 4 } else { 2 * side }),
        walls: D::per_axis(|_| Some([Contact::Slide { friction: 0.5 }; 2])),
        gravity: D::vec(|axis| if axis == 1 { -9.8 } else { 0.0 }),
        time_step: MatterSettings::<D>::longest_time_step(&materials, cell),
        materials,
    };
    let wide = side as f32 * cell;
    let lower = D::vec(|axis| if axis == 1 { 0.0 } else { 0.5 * wide });
    let mut start = Start::default();
    let piece = Piece {
        material: 0,
        lower,
        upper: D::vec(|axis| lower[axis] + wide),
        spacing: 0.5 * cell,
        velocity: D::vec(|_| 0.0),
        jitter: 0.5,
    };
    start.fill(&piece, &mut Rng::new(1, 0), |_| true);
    let mut matter = Matter::new(gpu, &settings, &start).expect("the device is enough");
    let mut run = |steps: u32| {
        let begin = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        matter.encode(gpu, &mut encoder, steps);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle().expect("the device works");
        begin.elapsed().as_secs_f64() * 1.0e3 / f64::from(steps)
    };
    // Let it start to move.
    for _ in 0..5 {
        run(40);
    }
    let mut times: Vec<f64> = (0..SAMPLES).map(|_| run(STEPS)).collect();
    times.sort_by(f64::total_cmp);
    (times[SAMPLES / 2], settings.time_step * 1.0e3)
}

fn main() {
    let software = std::env::args().any(|argument| argument == "--software");
    let gpu = GpuContext::new_headless(software).expect("a Vulkan device");
    println!(
        "Adapter: {}, driver {} {}\n",
        gpu.adapter_info.name, gpu.adapter_info.driver, gpu.adapter_info.driver_info
    );
    let counts: &[u32] = if software {
        &[10_000, 50_000]
    } else {
        &[100_000, 300_000, 1_000_000]
    };
    println!("Milliseconds for each step:\n");
    println!("| Material | Particles | 2D | 3D | Simulated time in a step |");
    println!("| --- | --- | --- | --- | --- |");
    for (name, material) in [
        ("jelly", Material::JELLY),
        ("sand", Material::SAND),
        ("snow", Material::SNOW),
        ("mud", Material::MUD),
        ("water", Material::WATER),
    ] {
        for count in counts {
            let (plane, step) = measure::<D2>(&gpu, material, *count);
            let (space, _) = measure::<D3>(&gpu, material, *count);
            println!("| {name} | {count} | {plane:.3} | {space:.3} | {step:.3} |");
        }
    }
}
