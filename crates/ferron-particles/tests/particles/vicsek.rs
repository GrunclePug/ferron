//! The Vicsek model.

use std::f64::consts::{PI, TAU};

use ferron_core::{Rng, random_at};
use ferron_particles::{D2, D3, Dim, GridSettings, Noise, ParticleError, Particles, Start, Vicsek};

use crate::common::{
    State, advance, differences, drift, largest, lavapipe, length, offset, order, read, run, state,
};

/// A random direction around `axis`, as in the shader. The third part is 0 in 2D.
fn around(axes: usize, a: [f64; 3], share: f64, random: [f64; 2]) -> [f64; 3] {
    if axes == 2 {
        let (sin, cos) = libm::sincos(TAU * share * (random[0] - 0.5));
        return [cos * a[0] - sin * a[1], cos * a[1] + sin * a[0], 0.0];
    }
    let depth = 2.0 * share * random[0];
    let (sin, cos) = libm::sincos(TAU * random[1]);
    let side = if a[2] >= 0.0 { 1.0 } else { -1.0 };
    let s = -1.0 / (side + a[2]);
    let t = a[0] * a[1] * s;
    let u = [1.0 + side * a[0] * a[0] * s, side * t, -side * a[0]];
    let v = [t, side + a[1] * a[1] * s, -a[1]];
    let out = (depth * (2.0 - depth)).sqrt();
    std::array::from_fn(|i| (1.0 - depth) * a[i] + out * (cos * u[i] + sin * v[i]))
}

/// The same steps in `f64`, looking at every pair.
fn reference<D: Dim>(rules: &Vicsek<D>, start: &Start<D>, steps: u32) -> State<D> {
    let radius = f64::from(rules.grid.radius);
    let amount = f64::from(rules.noise.amount());
    let mut now = state(start);
    for step in 0..steps {
        let before = now.clone();
        for (i, (p, v)) in now.iter_mut().enumerate() {
            let mut sum = [0.0; 3];
            let mut neighbours = 0.0;
            for (q, w) in &before {
                if length::<D>(&offset(&rules.grid, p, q)) < radius {
                    for axis in 0..D::AXES {
                        sum[axis] += w[axis] / length::<D>(w);
                    }
                    neighbours += 1.0;
                }
            }
            let random = random_at([rules.seed, i as u32], [step, 0])
                .map(|x| f64::from(x >> 8) / 16_777_216.0);
            if let Noise::Vectorial(_) = rules.noise {
                let anywhere = around(D::AXES, [1.0, 0.0, 0.0], 1.0, random);
                for axis in 0..D::AXES {
                    sum[axis] += anywhere[axis] * amount * neighbours;
                }
            }
            let total = sum.iter().map(|x| x * x).sum::<f64>().sqrt();
            let mut direction = sum.map(|x| x / total);
            if let Noise::Angular(_) = rules.noise {
                direction = around(D::AXES, direction, amount, random);
            }
            *v = D::per_axis(|axis| direction[axis] * f64::from(rules.speed) * radius);
        }
        for particle in &mut now {
            drift(&rules.grid, particle, 1.0);
        }
    }
    now
}

/// A box of `side` radii.
fn rules<D: Dim>(side: f32, noise: Noise) -> Vicsek<D> {
    Vicsek {
        grid: GridSettings {
            lower: D::vec(|_| -1.0),
            size: D::vec(|_| side),
            wrap: D::per_axis(|_| true),
            radius: 1.0,
        },
        speed: 0.5,
        noise,
        seed: 5,
    }
}

fn start<D: Dim>(rules: &Vicsek<D>, count: u32) -> Start<D> {
    let mut rng = Rng::new(3, 0);
    Start::scattered(&rules.grid, count, 1, &mut rng).moving(1.0, &mut rng)
}

fn matches_the_reference<D: Dim>(count: u32, side: f32) {
    let gpu = lavapipe();
    for wrap in [true, false] {
        for noise in [Noise::Angular(0.2), Noise::Vectorial(0.4)] {
            let mut rules = rules::<D>(side, noise);
            rules.grid.wrap = D::per_axis(|_| wrap);
            let start = start(&rules, count);
            let steps = 12;
            let expected = reference(&rules, &start, steps);
            let got = run(&gpu, &rules, &start, steps, 4);
            let moved = largest(&differences(&rules.grid, &expected, &state(&start)));
            let error = largest(&differences(&rules.grid, &expected, &got));
            println!(
                "{}D wrap {wrap} {noise:?}: moved up to {moved:.3}, off by {error:.1e}",
                D::AXES
            );
            assert!(moved > 1.0, "nothing happens");
            assert!(error < 1e-3, "off by {error}");
        }
    }
}

#[test]
fn matches_the_reference_in_2d() {
    matches_the_reference::<D2>(400, 12.0);
}

#[test]
fn matches_the_reference_in_3d() {
    matches_the_reference::<D3>(500, 7.0);
}

/// The order over `steps` steps after `warm_up` steps, read every 20 steps. Starts with all
/// particles moving the same way if `aligned`.
fn mean_order<D: Dim>(
    rules: &Vicsek<D>,
    count: u32,
    aligned: bool,
    warm_up: u32,
    steps: u32,
) -> f64 {
    let gpu = lavapipe();
    let mut start = start(rules, count);
    if aligned {
        start.velocities = vec![start.velocities[0]; count as usize];
    }
    let mut particles = Particles::new(&gpu, rules.clone(), &start).expect("valid rules");
    advance(&gpu, &mut particles, warm_up);
    let samples = steps / 20;
    let mut sum = 0.0;
    for _ in 0..samples {
        advance(&gpu, &mut particles, 20);
        sum += order::<D>(&read(&gpu, &particles, &start));
    }
    sum / f64::from(samples)
}

/// If everybody sees everybody, the mean direction is the same for all, and the order is the mean
/// cosine of the angle that noise turns them by.
#[test]
fn a_crowd_in_one_place_has_the_order_that_noise_leaves() {
    for noise in [0.1, 0.35, 0.6] {
        let amount = Noise::Angular(noise);
        let noise = f64::from(noise);
        // They hardly move, because walls would turn them around.
        let speed = 1e-6;
        let mut flat = Vicsek {
            speed,
            ..rules::<D2>(0.5, amount)
        };
        flat.grid.wrap = [false; 2];
        let mut deep = Vicsek {
            speed,
            ..rules::<D3>(0.5, amount)
        };
        deep.grid.wrap = [false; 3];
        for (axes, got, expected) in [
            // The mean of cos(x) for x from -pi * noise to pi * noise.
            (
                2,
                mean_order(&flat, 2000, true, 20, 400),
                libm::sin(PI * noise) / (PI * noise),
            ),
            // On a cap of a sphere, all heights are equally likely.
            (3, mean_order(&deep, 2000, true, 20, 400), 1.0 - noise),
        ] {
            println!("{axes}D noise {noise:.2}: order {got:.4}, expected {expected:.4}");
            assert!((got - expected).abs() < 0.01, "{got}, not {expected}");
        }
    }
}

/// The order that Chaté et al. 2008 measured at a speed of 0.5, read off figures 1, 2 and 4.
/// The noise is below or above the transition.
#[test]
fn the_order_is_what_others_measured() {
    // Particles, in boxes of 64 x 64 and 16 x 16 x 16 radii.
    let (flat, deep) = (8192, 2048);
    let measure_flat = |noise| mean_order(&rules::<D2>(64.0, noise), flat, true, 1000, 3000);
    let measure_deep = |noise| mean_order(&rules::<D3>(16.0, noise), deep, true, 1000, 3000);
    let cases = [
        ("2D angular 0.40", 0.55),
        ("2D angular 0.55", 0.045),
        ("2D vectorial 0.40", 0.91),
        ("3D vectorial 0.40", 0.85),
        ("3D vectorial 0.65", 0.065),
    ];
    let measured = std::thread::scope(|s| {
        [
            s.spawn(|| measure_flat(Noise::Angular(0.4))),
            s.spawn(|| measure_flat(Noise::Angular(0.55))),
            s.spawn(|| measure_flat(Noise::Vectorial(0.4))),
            s.spawn(|| measure_deep(Noise::Vectorial(0.4))),
            s.spawn(|| measure_deep(Noise::Vectorial(0.65))),
        ]
        .map(|run| run.join().expect("a run finishes"))
    });
    for ((name, published), got) in cases.into_iter().zip(measured) {
        println!("{name}: order {got:.3}, published {published}");
        // The paper averaged over many more steps.
        assert!((got - published).abs() < 0.03, "{name}: {got}");
    }
}

/// Noise so strong that nobody follows leaves the order of random directions.
#[test]
fn full_noise_is_no_order() {
    let count = 5000;
    // The mean length of a sum of random directions, for many of them.
    let n = f64::from(count);
    let flat = mean_order(
        &rules::<D2>(50.0, Noise::Angular(1.0)),
        count,
        true,
        1,
        2000,
    );
    let deep = mean_order(
        &rules::<D3>(20.0, Noise::Angular(1.0)),
        count,
        true,
        1,
        2000,
    );
    for (got, expected) in [
        (flat, (PI / 4.0 / n).sqrt()),
        (deep, (8.0 / 3.0 / PI / n).sqrt()),
    ] {
        println!("order {got:.5}, expected {expected:.5}");
        assert!((got / expected - 1.0).abs() < 0.15, "{got}, not {expected}");
    }
}

#[test]
fn seeds_differ_and_runs_do_not() {
    let gpu = lavapipe();
    let rules = rules::<D2>(20.0, Noise::Vectorial(0.5));
    let start = start(&rules, 3000);
    let first = run(&gpu, &rules, &start, 24, 24);
    for at_once in [24, 6, 1] {
        assert!(
            run(&gpu, &rules, &start, 24, at_once) == first,
            "{at_once} at once"
        );
    }
    let other = Vicsek { seed: 6, ..rules };
    assert!(run(&gpu, &other, &start, 24, 24) != first);
}

#[test]
fn impossible_settings_are_refused() {
    let gpu = lavapipe();
    let good = rules::<D2>(8.0, Noise::Angular(0.1));
    let start = start(&good, 10);
    for (expected, bad) in [
        (
            "noise",
            Vicsek {
                noise: Noise::Vectorial(1.5),
                ..good.clone()
            },
        ),
        (
            "noise",
            Vicsek {
                noise: Noise::Angular(f32::NAN),
                ..good.clone()
            },
        ),
        ("speed", Vicsek { speed: 0.0, ..good }),
    ] {
        match Particles::new(&gpu, bad, &start) {
            Err(ParticleError::Setting { name, .. }) => assert_eq!(name, expected),
            other => panic!("{expected}: {:?}", other.err()),
        }
    }
}
