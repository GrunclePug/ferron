//! Particle Lenia.

use ferron_core::Rng;
use ferron_particles::{D2, D3, Dim, GridSettings, Lenia, ParticleError, Particles, Start};

use crate::common::{State, differences, drift, largest, lavapipe, length, offset, run, state};

/// The first world in the article for 2D, and the one with the gliders for 3D, in a box of `side`
/// units.
fn rules<D: Dim>(side: f32) -> Lenia<D> {
    let flat = D::AXES == 2;
    let (ring, width) = if flat { (4.0, 1.0) } else { (4.3, 1.1) };
    Lenia {
        grid: GridSettings {
            lower: D::vec(|_| -1.0),
            // Half a meter for each unit.
            size: D::vec(|_| side * 0.5),
            wrap: D::per_axis(|_| true),
            radius: 0.5 * (ring + 4.0 * width),
        },
        ring,
        width,
        density: if flat { 0.6 } else { 0.23 },
        tolerance: if flat { 0.15 } else { 0.06 },
        repulsion: 1.0,
        time_step: 0.1,
    }
}

/// How much a neighbour on the ring counts, by adding up thin shells.
fn weight<D: Dim>(rules: &Lenia<D>) -> f64 {
    let (ring, width) = (f64::from(rules.ring), f64::from(rules.width));
    let thin = 1e-3;
    let sum: f64 = (0..20_000)
        .map(|i| (f64::from(i) + 0.5) * thin)
        .map(|r| {
            let around = if D::AXES == 2 { 2.0 * r } else { 4.0 * r * r };
            around * std::f64::consts::PI * libm::exp(-libm::pow((r - ring) / width, 2.0)) * thin
        })
        .sum();
    1.0 / sum
}

/// The energy of particle `i` if it were `shift` units from where it is.
fn energy<D: Dim>(
    rules: &Lenia<D>,
    weight: f64,
    all: &State<D>,
    i: usize,
    shift: &D::PerAxis<f64>,
) -> f64 {
    let unit = f64::from(rules.unit());
    let (mut density, mut push) = (0.0, 0.0);
    for (j, (q, _)) in all.iter().enumerate() {
        // It always is where it is for itself.
        let r = if i == j {
            0.0
        } else {
            let way = offset(&rules.grid, &all[i].0, q);
            length::<D>(&D::per_axis(|axis| way[axis] / unit - shift[axis]))
        };
        let away = (r - f64::from(rules.ring)) / f64::from(rules.width);
        density += weight * libm::exp(-away * away);
        if i != j {
            push += f64::from(rules.repulsion) / 2.0 * libm::pow((1.0 - r).max(0.0), 2.0);
        }
    }
    let off = (density - f64::from(rules.density)) / f64::from(rules.tolerance);
    push - libm::exp(-off * off)
}

/// The same steps in `f64`, looking at every pair, with the slope of the energy found by trying
/// out how it changes.
fn reference<D: Dim>(rules: &Lenia<D>, start: &Start<D>, steps: u32) -> State<D> {
    let weight = weight(rules);
    let tiny = 1e-5;
    let mut now = state(start);
    for _ in 0..steps {
        let before = now.clone();
        for (i, particle) in now.iter_mut().enumerate() {
            let at = |axis, way| {
                let shift = D::per_axis(|other| if other == axis { way } else { 0.0 });
                energy(rules, weight, &before, i, &shift)
            };
            particle.1 = D::per_axis(|axis| {
                (at(axis, -tiny) - at(axis, tiny)) / (2.0 * tiny) * f64::from(rules.unit())
            });
            drift(&rules.grid, particle, f64::from(rules.time_step));
        }
    }
    now
}

/// `count` particles start in a corner of the box that is `patch` units wide.
fn matches_the_reference<D: Dim>(count: u32, side: f32, patch: f32) {
    let gpu = lavapipe();
    let mut rng = Rng::new(4, 0);
    for wrap in [true, false] {
        let mut rules = rules::<D>(side);
        rules.grid.wrap = D::per_axis(|_| wrap);
        let corner = GridSettings {
            size: D::vec(|_| patch * rules.unit()),
            ..rules.grid
        };
        let start = Start::scattered(&corner, count, 1, &mut rng);
        let steps = 40;
        let expected = reference(&rules, &start, steps);
        let got = run(&gpu, &rules, &start, steps, 8);
        let moved = largest(&differences(&rules.grid, &expected, &state(&start)));
        let error = largest(&differences(&rules.grid, &expected, &got));
        println!(
            "{}D wrap {wrap}: moved up to {moved:.3}, off by {error:.1e}",
            D::AXES
        );
        assert!(moved > 0.5, "nothing happens");
        assert!(error < 1e-4, "off by {error}");
    }
}

#[test]
fn matches_the_reference_in_2d() {
    matches_the_reference::<D2>(300, 25.0, 25.0);
}

#[test]
fn matches_the_reference_in_3d() {
    matches_the_reference::<D3>(300, 28.0, 11.0);
}

/// Two particles that are too close drift apart until they no longer are. Each step takes the
/// same share of what is missing.
#[test]
fn a_pair_parts_as_calculated() {
    let gpu = lavapipe();
    let mut rules = rules::<D2>(60.0);
    // Two alone are so far from the density they want that they don't care.
    rules.density = 3.0;
    let unit = rules.unit();
    let start = Start::<D2> {
        positions: vec![[2.0, 2.0].into(), [2.0 + 0.2 * unit, 2.0].into()],
        velocities: vec![[0.0; 2].into(); 2],
        species: vec![0; 2],
        ..Start::default()
    };
    for steps in [1, 5, 20] {
        let got = run(&gpu, &rules, &start, steps, steps);
        let apart = (got[1].0[0] - got[0].0[0]) / f64::from(unit);
        let share = 2.0 * f64::from(rules.repulsion) * f64::from(rules.time_step);
        let expected = 1.0 - 0.8 * libm::pow(1.0 - share, f64::from(steps));
        println!("after {steps} steps: {apart:.6}, expected {expected:.6}");
        assert!((apart - expected).abs() < 1e-5, "{apart}, not {expected}");
    }
}

#[test]
fn smaller_time_steps_converge() {
    let gpu = lavapipe();
    let rules = rules::<D2>(25.0);
    let start = Start::scattered(&rules.grid, 300, 1, &mut Rng::new(9, 0));
    let after = |steps: u32| {
        let rules = Lenia {
            time_step: 2.0 / steps as f32,
            ..rules.clone()
        };
        run(&gpu, &rules, &start, steps, steps)
    };
    let best = after(2560);
    let errors: Vec<f64> = [20, 40, 80]
        .into_iter()
        .map(|steps| {
            let off = differences(&rules.grid, &after(steps), &best);
            off.iter().sum::<f64>() / off.len() as f64
        })
        .collect();
    println!("errors {errors:.5?}");
    for pair in errors.windows(2) {
        let order = libm::log2(pair[0] / pair[1]);
        assert!((0.8..1.3).contains(&order), "order {order:.2}");
    }
}

/// The article's first world. Its particles gather into one shape, where they feel about the
/// density they want.
#[test]
fn scattered_particles_become_a_creature() {
    let gpu = lavapipe();
    let rules = rules::<D2>(60.0);
    let weight = weight(&rules);
    // 200 particles in a square of 12 units, in the middle of a box where they are alone.
    let patch = GridSettings {
        lower: D2::vec(|_| 11.0),
        size: D2::vec(|_| 6.0),
        ..rules.grid
    };
    let start = Start::scattered(&patch, 200, 1, &mut Rng::new(20, 0));
    let end = run(&gpu, &rules, &start, 5000, 500);
    let [before, after] = [state(&start), end].map(|all| {
        (0..all.len())
            .map(|i| energy(&rules, weight, &all, i, &[0.0; 2]))
            .sum::<f64>()
            / all.len() as f64
    });
    println!("mean energy {before:.3}, then {after:.3}");
    assert!(before > -0.3 && after < -0.7, "{before}, then {after}");
}

#[test]
fn runs_do_not_differ() {
    let gpu = lavapipe();
    let rules = rules::<D3>(28.0);
    let start = Start::scattered(&rules.grid, 2000, 1, &mut Rng::new(1, 0));
    let first = run(&gpu, &rules, &start, 24, 24);
    for at_once in [24, 6, 1] {
        assert!(
            run(&gpu, &rules, &start, 24, at_once) == first,
            "{at_once} at once"
        );
    }
}

#[test]
fn impossible_settings_are_refused() {
    let gpu = lavapipe();
    let good = rules::<D2>(30.0);
    let start = Start::scattered(&good.grid, 10, 1, &mut Rng::new(1, 0));
    let bad = |change: fn(&mut Lenia<D2>)| {
        let mut rules = good.clone();
        change(&mut rules);
        rules
    };
    for (expected, rules) in [
        ("ring", bad(|r| r.ring = -1.0)),
        ("ring", bad(|r| (r.ring, r.width) = (0.5, 0.1))),
        ("width", bad(|r| r.width = 0.0)),
        ("density", bad(|r| r.density = f32::NAN)),
        ("tolerance", bad(|r| r.tolerance = 0.0)),
        ("repulsion", bad(|r| r.repulsion = -1.0)),
        ("time_step", bad(|r| r.time_step = f32::INFINITY)),
    ] {
        match Particles::new(&gpu, rules, &start) {
            Err(ParticleError::Setting { name, .. }) => assert_eq!(name, expected),
            other => panic!("{expected}: {:?}", other.err()),
        }
    }
}
