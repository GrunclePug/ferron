//! Boids.

use std::f32::consts::{PI, TAU};

use ferron_core::Rng;
use ferron_particles::{D2, D3, Dim, Flock, GridSettings, ParticleError, Particles, Start};

use crate::common::{
    State, differences, drift, largest, lavapipe, length, offset, order, run, state,
};

/// The same steps in `f64`, looking at every pair.
fn reference<D: Dim>(rules: &Flock<D>, start: &Start<D>, steps: u32) -> State<D> {
    let wide = f64::from;
    let radius = wide(rules.grid.radius);
    let space = wide(rules.space) * radius;
    let dt = wide(rules.time_step);
    let mut now = state(start);
    for _ in 0..steps {
        for particle in &mut now {
            drift(&rules.grid, particle, dt / 2.0);
        }
        let before = now.clone();
        for (i, (p, v)) in now.iter_mut().enumerate() {
            let own = *v;
            let mut change = D::per_axis(|_| 0.0);
            let mut pull = D::per_axis(|_| 0.0);
            let mut friends = 0.0;
            for (j, (q, w)) in before.iter().enumerate() {
                let d = offset(&rules.grid, p, q);
                let distance = length::<D>(&d);
                if i == j || distance >= radius {
                    continue;
                }
                if distance < space {
                    let push = wide(rules.separation) * radius * (space / distance - 1.0);
                    for axis in 0..D::AXES {
                        change[axis] -= d[axis] / distance * push;
                    }
                }
                let ahead: f64 = (0..D::AXES).map(|axis| d[axis] * own[axis]).sum();
                let angle = libm::acos((ahead / distance / length::<D>(&own)).clamp(-1.0, 1.0));
                if start.species[i] == start.species[j] && angle <= wide(rules.view) / 2.0 {
                    for axis in 0..D::AXES {
                        pull[axis] += d[axis] * wide(rules.cohesion)
                            + (w[axis] - own[axis]) * wide(rules.alignment);
                    }
                    friends += 1.0;
                }
            }
            if friends > 0.0 {
                for axis in 0..D::AXES {
                    change[axis] += pull[axis] / friends;
                }
            }
            let least = f64::min(
                1.0,
                wide(rules.limit) * radius / length::<D>(&change).max(1e-300),
            );
            for axis in 0..D::AXES {
                v[axis] += change[axis] * least * dt;
            }
            let speed = length::<D>(v);
            let wanted = wide(rules.speed) * radius;
            let left = libm::exp2(-dt / wide(rules.half_life));
            for axis in 0..D::AXES {
                v[axis] *= (wanted + (speed - wanted) * left) / speed;
            }
        }
        for particle in &mut now {
            drift(&rules.grid, particle, dt / 2.0);
        }
    }
    now
}

fn rules<D: Dim>(side: f32, wrap: bool) -> Flock<D> {
    Flock {
        grid: GridSettings {
            lower: D::vec(|_| 1.0),
            size: D::vec(|_| side * 0.5),
            wrap: D::per_axis(|_| wrap),
            radius: 0.5,
        },
        space: 0.4,
        separation: 4.0,
        alignment: 3.0,
        cohesion: 2.0,
        limit: 20.0,
        speed: 3.0,
        half_life: 0.2,
        view: 1.5 * PI,
        time_step: 0.02,
    }
}

fn start<D: Dim>(rules: &Flock<D>, count: u32, rng: &mut Rng) -> Start<D> {
    let speed = rules.speed * rules.grid.radius;
    Start::scattered(&rules.grid, count, 2, rng).moving(speed, rng)
}

fn matches_the_reference<D: Dim>(count: u32, side: f32) {
    let gpu = lavapipe();
    let mut rng = Rng::new(21, 0);
    for (wrap, view) in [(false, 1.5 * PI), (true, 1.5 * PI), (true, TAU)] {
        let rules = Flock {
            view,
            ..rules::<D>(side, wrap)
        };
        let start = start(&rules, count, &mut rng);
        let steps = 20;
        let expected = reference(&rules, &start, steps);
        let got = run(&gpu, &rules, &start, steps, steps);
        let moved = largest(&differences(&rules.grid, &expected, &state(&start)));
        // A particle at the edge of the view may be seen in one version and not in the other.
        let mut errors = differences(&rules.grid, &expected, &got);
        errors.sort_by(f64::total_cmp);
        let typical = errors[errors.len() * 9 / 10];
        println!(
            "{}D wrap {wrap} view {view}: moved {moved:.3}, off by {typical:.1e}, at most {:.1e}",
            D::AXES,
            largest(&errors)
        );
        assert!(moved > 0.4, "nothing happens");
        assert!(typical < 1e-5 && largest(&errors) < 1e-2, "{errors:?}");
    }
}

#[test]
fn matches_the_reference_in_2d() {
    matches_the_reference::<D2>(400, 8.0);
}

#[test]
fn matches_the_reference_in_3d() {
    matches_the_reference::<D3>(500, 5.0);
}

/// Alone, a particle only changes its speed.
#[test]
fn a_loner_reaches_its_speed() {
    let gpu = lavapipe();
    let rules = rules::<D3>(20.0, true);
    let start = Start {
        positions: vec![[5.0; 3].into()],
        velocities: vec![[0.6, 0.0, 0.8].into()],
        species: vec![0],
        ..Start::default()
    };
    // Half the way from 1 to 1.5 in one half-life.
    let (_, v) = run(&gpu, &rules, &start, 10, 10)[0];
    for (got, expected) in v.into_iter().zip([0.75, 0.0, 1.0]) {
        assert!((got - expected).abs() < 1e-5, "{v:?}");
    }
}

/// Two particles that match each other's velocity lose the difference exponentially.
#[test]
fn a_pair_agrees_on_a_velocity() {
    let gpu = lavapipe();
    let mut rules = Flock {
        separation: 0.0,
        cohesion: 0.0,
        alignment: 2.0,
        // Never.
        half_life: 1e9,
        view: TAU,
        time_step: 0.0005,
        ..rules::<D2>(40.0, true)
    };
    let start = Start::<D2> {
        positions: vec![[5.0, 5.0].into(), [5.0, 5.2].into()],
        velocities: vec![[1.0, 0.1].into(), [1.0, -0.1].into()],
        species: vec![0, 0],
        ..Start::default()
    };
    let apart = |rules: &Flock<D2>| {
        let state = run(&gpu, rules, &start, 1000, 100);
        state[0].1[1] - state[1].1[1]
    };
    // Both change, so the difference of 0.2 shrinks at twice the rate.
    let expected = 0.2 * libm::exp(-2.0 * 2.0 * 0.5);
    let got = apart(&rules);
    assert!((got - expected).abs() < 1e-3 * 0.2, "{got}, not {expected}");
    // Other species are strangers.
    let strangers = Start {
        species: vec![0, 1],
        ..start.clone()
    };
    rules.alignment = 100.0;
    let state = run(&gpu, &rules, &strangers, 100, 100);
    assert!((state[0].1[1] - state[1].1[1] - 0.2).abs() < 1e-5);
}

/// Halving the time step should leave about half of the error.
#[test]
fn errors_shrink_with_the_time_step() {
    let gpu = lavapipe();
    let mut rng = Rng::new(22, 0);
    let mut rules = Flock {
        view: TAU,
        ..rules::<D2>(8.0, true)
    };
    let start = start(&rules, 100, &mut rng);
    let seconds = 0.32;
    rules.time_step = seconds / 4096.0;
    let exact = reference(&rules, &start, 4096);
    let errors = [16, 32, 64, 128].map(|steps| {
        rules.time_step = seconds / steps as f32;
        let state = run(&gpu, &rules, &start, steps, steps);
        let errors = differences(&rules.grid, &state, &exact);
        errors.iter().sum::<f64>() / errors.len() as f64
    });
    println!("errors: {errors:?}");
    let total = errors[0] / errors[3];
    assert!((6.0..12.0).contains(&total), "three halvings: {errors:?}");
}

#[test]
fn a_crowd_becomes_a_flock() {
    let gpu = lavapipe();
    let mut rng = Rng::new(23, 0);
    let rules = rules::<D3>(6.0, true);
    let start = Start {
        species: vec![0; 1000],
        ..start(&rules, 1000, &mut rng)
    };
    let before = order::<D3>(&state(&start));
    let after = order::<D3>(&run(&gpu, &rules, &start, 1000, 100));
    println!("order {before:.3}, then {after:.3}");
    assert!(before < 0.1 && after > 0.95, "{before}, then {after}");
}

#[test]
fn impossible_settings_are_refused() {
    let gpu = lavapipe();
    let good = rules::<D2>(8.0, true);
    let start = start(&good, 10, &mut Rng::new(24, 0));
    for (expected, bad) in [
        (
            "space",
            Flock {
                space: 1.1,
                ..good.clone()
            },
        ),
        (
            "view",
            Flock {
                view: -0.1,
                ..good.clone()
            },
        ),
        (
            "cohesion",
            Flock {
                cohesion: -1.0,
                ..good.clone()
            },
        ),
        (
            "limit",
            Flock {
                limit: f32::NAN,
                ..good.clone()
            },
        ),
        (
            "half_life",
            Flock {
                half_life: 0.0,
                ..good.clone()
            },
        ),
        (
            "time_step",
            Flock {
                time_step: f32::INFINITY,
                ..good.clone()
            },
        ),
    ] {
        match Particles::new(&gpu, bad, &start) {
            Err(ParticleError::Setting { name, .. }) => assert_eq!(name, expected),
            other => panic!("{expected}: {:?}", other.err()),
        }
    }
}
