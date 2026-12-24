//! How long a step with many bodies takes on the GPU, and how exact it is. `make gravity-bench`
//! runs it, on lavapipe with `ARGS=--software`.

use std::f64::consts::TAU;
use std::time::Instant;

use ferron_core::Rng;
use ferron_gpu::{GpuContext, read_buffer};
use ferron_gravity::{Body, D2, D3, Dim, ManyBodies, ManySettings, Method};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// How bodies are spread out.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// The same everywhere in a ball.
    Even,
    /// Many in the middle, and fewer and fewer further out.
    Normal,
    /// As in an elliptical galaxy (Hernquist 1990): ever more towards the middle.
    Steep,
}

fn spread<D: Dim>(shape: Shape, count: usize) -> Vec<Body<D>> {
    let mut rng = Rng::new(1, 0);
    let mut random = move || f64::from(rng.next_f32());
    (0..count)
        .map(|_| {
            let mut normal =
                || (-2.0 * libm::log(1.0 - random())).sqrt() * libm::cos(TAU * random());
            let place = D::dvec(|_| normal());
            let length = D::dot(place, place).sqrt();
            let far = match shape {
                Shape::Even => 2.0 * libm::pow(random(), 1.0 / D::AXES as f64),
                Shape::Normal => length,
                Shape::Steep => {
                    let root = (0.99 * random()).sqrt();
                    root / (1.0 - root)
                }
            };
            Body {
                mass: 1.0 / count as f64,
                place: place * (far / length),
                velocity: D::dvec(|_| 0.0),
            }
        })
        .collect()
}

fn many<D: Dim>(gpu: &GpuContext, method: Method, bodies: &[Body<D>]) -> Result<ManyBodies<D>> {
    let settings = ManySettings {
        gravity: 1.0,
        softening: 0.01,
        time_step: 1e-6,
        method,
    };
    Ok(ManyBodies::new(gpu, settings, bodies)?)
}

/// The median time for a step.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn milliseconds<D: Dim>(gpu: &GpuContext, many: &ManyBodies<D>) -> Result<f64> {
    let mut times = Vec::new();
    // The first times are for warming up.
    for round in 0..9 {
        let start = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        many.encode(gpu, &mut encoder, 3);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        if round > 1 {
            times.push(start.elapsed().as_secs_f64() * 1000.0 / 3.0);
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

fn accelerations<D: Dim>(gpu: &GpuContext, many: &ManyBodies<D>) -> Result<Vec<[f32; 4]>> {
    Ok(read_buffer(
        gpu,
        many.accelerations(),
        many.count() as usize,
    )?)
}

/// The errors of the accelerations by their size, from small to large.
fn errors(got: &[[f32; 4]], right: &[[f32; 4]]) -> Vec<f32> {
    let length = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let mut errors: Vec<f32> = got
        .iter()
        .zip(right)
        .map(|(a, b)| length([a[0] - b[0], a[1] - b[1], a[2] - b[2]]) / length([b[0], b[1], b[2]]))
        .collect();
    errors.sort_by(f32::total_cmp);
    errors
}

fn exactness<D: Dim>(gpu: &GpuContext, count: usize) -> Result<()> {
    let bodies = spread::<D>(Shape::Normal, count);
    let reference = many(gpu, Method::EachPair, &bodies)?;
    let right = accelerations(gpu, &reference)?;
    println!(
        "\n{:?}, {count} bodies, error of the force:",
        D::vec(|_| 0.0)
    );
    println!("  method               ms     median      90%      99%");
    println!("  each pair       {:7.2}", milliseconds(gpu, &reference)?);
    for order in 2..=6 {
        for opening in [0.5, 0.6, 0.7, 0.8] {
            let many = many(gpu, Method::Multipoles { order, opening }, &bodies)?;
            let errors = errors(&accelerations(gpu, &many)?, &right);
            let part = |part: usize| errors[(errors.len() - 1) * part / 100];
            println!(
                "  order {order}, {opening:.1}    {:7.2}    {:.1e}  {:.1e}  {:.1e}",
                milliseconds(gpu, &many)?,
                part(50),
                part(90),
                part(99)
            );
        }
    }
    Ok(())
}

fn speed<D: Dim>(gpu: &GpuContext, shapes: &[Shape], counts: &[usize]) -> Result<()> {
    println!("\nms for a step in {:?}:", D::vec(|_| 0.0));
    println!("  shape         bodies   each pair     order 3     order 4     order 5");
    for &shape in shapes {
        for &count in counts {
            let bodies = spread::<D>(shape, count);
            let mut line = format!("  {:<8} {count:>11}", format!("{shape:?}"));
            let each_pair = (count <= 100_000).then_some(Method::EachPair);
            let multipoles = [3, 4, 5].map(|order| {
                Some(Method::Multipoles {
                    order,
                    opening: 0.8,
                })
            });
            for method in [&[each_pair], &multipoles[..]].concat() {
                match method {
                    Some(method) => {
                        let time = milliseconds(gpu, &many(gpu, method, &bodies)?)?;
                        line += &format!("  {time:10.2}");
                    }
                    None => line += "           -",
                }
            }
            println!("{line}");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let software = std::env::args().any(|arg| arg == "--software");
    let gpu = GpuContext::new_headless(software)?;
    println!(
        "{} ({})",
        gpu.adapter_info.name, gpu.adapter_info.driver_info
    );
    let shapes = [Shape::Even, Shape::Normal, Shape::Steep];
    if software {
        exactness::<D3>(&gpu, 8192)?;
        speed::<D2>(&gpu, &shapes[1..2], &[10_000, 100_000])?;
        return speed::<D3>(&gpu, &shapes[1..2], &[10_000, 100_000]);
    }
    exactness::<D2>(&gpu, 131_072)?;
    exactness::<D3>(&gpu, 131_072)?;
    speed::<D2>(&gpu, &shapes, &[10_000, 100_000, 1_000_000, 4_000_000])?;
    speed::<D3>(&gpu, &shapes, &[10_000, 100_000, 1_000_000, 4_000_000])
}
