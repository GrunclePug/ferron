//! How long a step takes for each kind of particles. `make particles-bench` runs it.
//! `--software` measures lavapipe instead of the graphics card.

use std::f32::consts::SQRT_2;
use std::time::Instant;

use ferron_core::Rng;
use ferron_gpu::GpuContext;
use ferron_particles::{
    Attraction, D2, D3, Dim, Flock, GridSettings, Lenia, Noise, ParticleLife, Particles, Rules,
    Springs, Start, Vicsek,
};

const SAMPLES: usize = 9;
const STEPS: u32 = 10;

/// Median milliseconds for one step, from submitting the work until it is done.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time<R: Rules>(gpu: &GpuContext, particles: &mut Particles<R>) -> f64 {
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            particles.encode(gpu, &mut encoder, STEPS);
            let commands = encoder.finish();
            let start = Instant::now();
            gpu.queue.submit(Some(commands));
            gpu.wait_idle().expect("the GPU finishes");
            start.elapsed().as_secs_f64() * 1000.0 / f64::from(STEPS)
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

/// Measure particles that start out evenly, and again when they have formed clusters.
fn measure<R: Rules>(gpu: &GpuContext, name: &str, rules: R, start: &Start<R::Dim>) {
    let mut particles = Particles::new(gpu, rules, start).expect("the device can hold them");
    let even = time(gpu, &mut particles);
    for _ in 0..30 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        particles.encode(gpu, &mut encoder, STEPS);
        gpu.queue.submit(Some(encoder.finish()));
    }
    println!(
        "| {name} | {}D | {} | {even:.3} | {:.3} |",
        R::Dim::AXES,
        particles.count(),
        time(gpu, &mut particles)
    );
}

/// A box that wraps around, for `count` particles with `density` in each unit of space.
fn box_of<D: Dim>(count: u32, density: f32, radius: f32) -> GridSettings<D> {
    let side = libm::pow(f64::from(count) / f64::from(density), 1.0 / D::AXES as f64) as f32;
    GridSettings {
        lower: D::vec(|_| 0.0),
        size: D::vec(|_| side),
        wrap: D::per_axis(|_| true),
        radius,
    }
}

/// All kinds. Particles that push or follow each other have 8 of them for each square or cube as
/// wide as the radius. Particle Lenia has as many as in the article that introduced it, and springs
/// are packed tightly and tied to all that they touch.
fn measure_all<D: Dim>(gpu: &GpuContext, count: u32) {
    let mut rng = Rng::new(1, 0);
    let grid = box_of::<D>(count, 8.0, 1.0);
    let attraction = Attraction::random(6, &mut rng);
    let start = Start::scattered(&grid, count, 6, &mut rng);
    measure(
        gpu,
        "Particle life",
        ParticleLife {
            grid,
            core: 0.3,
            attraction,
            strength: 10.0,
            half_life: 0.04,
            time_step: 0.01,
        },
        &start,
    );
    let start = Start::scattered(&grid, count, 1, &mut rng).moving(3.0, &mut rng);
    measure(
        gpu,
        "Flock",
        Flock {
            grid,
            space: 0.4,
            separation: 10.0,
            alignment: 3.0,
            cohesion: 3.0,
            limit: 30.0,
            speed: 3.0,
            half_life: 0.2,
            view: 4.7,
            time_step: 0.01,
        },
        &start,
    );
    measure(
        gpu,
        "Vicsek",
        Vicsek {
            grid,
            speed: 0.1,
            noise: Noise::Angular(0.2),
            seed: 1,
        },
        &start,
    );

    let [ring, width, density, tolerance, filled] = if D::AXES == 2 {
        [4.0, 1.0, 0.6, 0.15, 0.45]
    } else {
        [4.3, 1.1, 0.23, 0.06, 0.1]
    };
    let grid = box_of::<D>(count, filled, ring + 4.0 * width);
    let start = Start::scattered(&grid, count, 1, &mut rng);
    measure(
        gpu,
        "Lenia",
        Lenia {
            grid,
            ring,
            width,
            density,
            tolerance,
            repulsion: 1.0,
            time_step: 0.1,
        },
        &start,
    );

    // Room for a few more, because the pattern doesn't fit the box exactly.
    let tightest = if D::AXES == 2 { 1.1547 } else { SQRT_2 };
    let grid = box_of::<D>(count + count / 20, tightest, 0.95);
    let mut left = count;
    let start = Start::packed(&grid, 1.0, |_| {
        left = left.checked_sub(1)?;
        Some(0)
    })
    .tied(&grid, 1.1, 100.0)
    .moving(1.0, &mut rng);
    measure(
        gpu,
        "Springs",
        Springs {
            grid,
            stiffness: 1.0,
            contact: 100.0,
            damping: 0.1,
            stretch: 0.2,
            gravity: D::vec(|_| 0.0),
            half_life: f32::INFINITY,
            pull: None,
            time_step: 0.01,
        },
        &start,
    );
}

fn main() {
    let software = std::env::args().any(|argument| argument == "--software");
    let gpu = GpuContext::new_headless(software).expect("a Vulkan device");
    println!(
        "Adapter: {}, driver {} {}",
        gpu.adapter_info.name, gpu.adapter_info.driver, gpu.adapter_info.driver_info
    );
    println!("|  |  | Particles | Step at the start (ms) | Step after 390 steps (ms) |");
    println!("| --- | --- | --- | --- | --- |");
    let counts: &[u32] = if software {
        &[10_000]
    } else {
        &[10_000, 100_000, 1_000_000]
    };
    for count in counts {
        measure_all::<D2>(&gpu, *count);
        measure_all::<D3>(&gpu, *count);
    }
}
