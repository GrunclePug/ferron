//! Many bodies on the GPU against sums on the CPU and known answers.

use ferron_core::Rng;
use ferron_gpu::{GpuContext, read_buffer};
use ferron_gravity::{Body, D2, D3, Dim, ManyBodies, ManySettings, Method};

fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Bodies that crowd around a few places, with masses that differ by a factor of 100.
fn crowd<D: Dim>(count: usize, seed: u64) -> Vec<Body<D>> {
    let mut rng = Rng::new(seed, 0);
    let mut random = move || f64::from(rng.next_f32());
    let middles: Vec<D::DVec> = (0..5).map(|_| D::dvec(|_| 4.0 * random())).collect();
    (0..count)
        .map(|i| {
            // Close to the middle there are many more than far from it.
            let far = 0.01 / (1.001 - random());
            Body {
                mass: libm::pow(10.0, 2.0 * random()) / count as f64,
                place: middles[i % 5] + D::dvec(|_| (random() - 0.5) * far),
                velocity: D::dvec(|_| 0.0),
            }
        })
        .collect()
}

const SETTINGS: ManySettings = ManySettings {
    gravity: 1.0,
    softening: 0.001,
    time_step: 0.01,
    method: Method::EachPair,
};

fn accelerations<D: Dim>(gpu: &GpuContext, method: Method, bodies: &[Body<D>]) -> Vec<[f64; 4]> {
    let settings = ManySettings { method, ..SETTINGS };
    let many = ManyBodies::new(gpu, settings, bodies).expect("fine settings");
    let all: Vec<[f32; 4]> =
        read_buffer(gpu, many.accelerations(), bodies.len()).expect("read the accelerations");
    all.into_iter().map(|a| a.map(f64::from)).collect()
}

/// The same with `f64` on the CPU, from the places rounded to `f32`.
fn on_cpu<D: Dim>(bodies: &[Body<D>]) -> Vec<[f64; 4]> {
    let place = |body: &Body<D>| D::dvec(|axis| f64::from(body.place[axis] as f32));
    bodies
        .iter()
        .enumerate()
        .map(|(i, body)| {
            let mut sum = [0.0; 4];
            for (j, other) in bodies.iter().enumerate() {
                if i != j {
                    let away = place(other) - place(body);
                    let near = 1.0 / (D::dot(away, away) + 1e-6).sqrt();
                    let mass = f64::from(other.mass as f32);
                    for axis in 0..D::AXES {
                        sum[axis] += mass * away[axis] * near * near * near;
                    }
                    sum[3] += mass * near;
                }
            }
            sum
        })
        .collect()
}

/// The relative errors of the accelerations, from small to large, and of the potentials.
fn errors(got: &[[f64; 4]], right: &[[f64; 4]]) -> [Vec<f64>; 2] {
    let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let force = got
        .iter()
        .zip(right)
        .map(|(a, b)| length([a[0] - b[0], a[1] - b[1], a[2] - b[2]]) / length([b[0], b[1], b[2]]));
    let potential = got
        .iter()
        .zip(right)
        .map(|(a, b)| (a[3] / b[3] - 1.0).abs());
    let mut all = [force.collect::<Vec<_>>(), potential.collect()];
    for errors in &mut all {
        errors.sort_by(f64::total_cmp);
    }
    all
}

fn forces_match<D: Dim>(limits: [f64; 6]) {
    let gpu = lavapipe();
    let bodies = crowd::<D>(5000, 1);
    let right = on_cpu(&bodies);
    let part = |errors: &[f64], part: f64| errors[(part * (errors.len() - 1) as f64) as usize];

    let [force, potential] = errors(&accelerations(&gpu, Method::EachPair, &bodies), &right);
    println!(
        "each pair: median {:.1e}, worst {:.1e}, potential {:.1e}",
        part(&force, 0.5),
        part(&force, 1.0),
        part(&potential, 1.0)
    );
    assert!(part(&force, 1.0) < 3e-4 && part(&potential, 1.0) < 1e-5);

    for order in 1..=6 {
        let method = Method::Multipoles {
            order,
            opening: 0.8,
        };
        let [force, potential] = errors(&accelerations(&gpu, method, &bodies), &right);
        println!(
            "order {order}: median {:.1e}, 90% {:.1e}, 99% {:.1e}, worst {:.1e}, potential {:.1e}",
            part(&force, 0.5),
            part(&force, 0.9),
            part(&force, 0.99),
            part(&force, 1.0),
            part(&potential, 0.9),
        );
        assert!(part(&force, 0.9) < limits[order as usize - 1]);
    }
}

#[test]
fn forces_match_in_2d() {
    forces_match::<D2>([0.45, 0.17, 0.08, 0.035, 0.019, 0.011]);
}

#[test]
fn forces_match_in_3d() {
    forces_match::<D3>([0.2, 0.072, 0.029, 0.013, 0.0062, 0.0033]);
}
