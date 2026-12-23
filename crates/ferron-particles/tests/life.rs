//! Particle life against a slow version on the CPU, and against what can be worked out by hand.

use ferron_core::Rng;
use ferron_gpu::{GpuContext, read_buffer};
use ferron_particles::{
    Attraction, D2, D3, Dim, GridSettings, ParticleError, ParticleLife, ParticleLifeSettings, Start,
};

fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Position and velocity of each particle, by its number at the start.
type State<D> = Vec<(<D as Dim>::PerAxis<f64>, <D as Dim>::PerAxis<f64>)>;

/// Run steps on the GPU, `at_once` in each submission.
fn run<D: Dim>(
    gpu: &GpuContext,
    settings: &ParticleLifeSettings<D>,
    start: &Start<D>,
    steps: u32,
    at_once: u32,
) -> State<D> {
    let life = ParticleLife::new(gpu, settings.clone(), start).expect("valid settings");
    for _ in 0..steps / at_once {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        life.encode(gpu, &mut encoder, at_once);
        gpu.queue.submit(Some(encoder.finish()));
    }
    read(gpu, &life, start)
}

fn read<D: Dim>(gpu: &GpuContext, life: &ParticleLife<D>, start: &Start<D>) -> State<D> {
    let count = life.count() as usize;
    let positions: Vec<D::Vec> = read_buffer(gpu, life.positions(), count).expect("positions");
    let velocities: Vec<D::Vec> = read_buffer(gpu, life.velocities(), count).expect("velocities");
    let labels: Vec<u32> = read_buffer(gpu, life.labels(), count).expect("labels");
    let mut state = vec![None; count];
    for ((p, v), label) in positions.iter().zip(&velocities).zip(&labels) {
        let number = (label >> 8) as usize;
        assert_eq!(label & 0xff, start.species[number], "a species changed");
        let of = |v: &D::Vec| D::per_axis(|axis| f64::from(v[axis]));
        assert_eq!(state[number].replace((of(p), of(v))), None, "seen twice");
    }
    state
        .into_iter()
        .map(|s| s.expect("each seen once"))
        .collect()
}

/// The way from `a` to the nearest copy of `b` along one axis.
fn offset<D: Dim>(settings: &ParticleLifeSettings<D>, axis: usize, a: f64, b: f64) -> f64 {
    let size = f64::from(settings.grid.size[axis]);
    let d = b - a;
    if settings.grid.wrap[axis] {
        d - (d / size).round() * size
    } else {
        d
    }
}

/// The same steps in `f64`, looking at every pair.
fn reference<D: Dim>(settings: &ParticleLifeSettings<D>, start: &Start<D>, steps: u32) -> State<D> {
    let half = f64::from(settings.time_step) / 2.0;
    let rate = std::f64::consts::LN_2 / f64::from(settings.half_life);
    let (radius, core) = (f64::from(settings.grid.radius), f64::from(settings.core));
    let half_drift = |(p, v): &mut (D::PerAxis<f64>, D::PerAxis<f64>)| {
        for axis in 0..D::AXES {
            let lower = f64::from(settings.grid.lower[axis]);
            let size = f64::from(settings.grid.size[axis]);
            p[axis] += v[axis] * (1.0 - libm::exp(-rate * half)) / rate;
            v[axis] *= libm::exp(-rate * half);
            if settings.grid.wrap[axis] {
                p[axis] = lower + (p[axis] - lower).rem_euclid(size);
            } else if p[axis] < lower {
                p[axis] = 2.0 * lower - p[axis];
                v[axis] = -v[axis];
            } else if p[axis] > lower + size {
                p[axis] = 2.0 * (lower + size) - p[axis];
                v[axis] = -v[axis];
            }
        }
    };

    let wide = |v: &D::Vec| D::per_axis(|axis| f64::from(v[axis]));
    let mut state: State<D> = start
        .positions
        .iter()
        .zip(&start.velocities)
        .map(|(p, v)| (wide(p), wide(v)))
        .collect();
    for _ in 0..steps {
        state.iter_mut().for_each(half_drift);
        let positions: Vec<_> = state.iter().map(|(p, _)| *p).collect();
        for (i, (p, v)) in state.iter_mut().enumerate() {
            for (j, other) in positions.iter().enumerate() {
                let d = D::per_axis(|axis| offset(settings, axis, p[axis], other[axis]));
                let distance = (0..D::AXES)
                    .map(|axis| d[axis] * d[axis])
                    .sum::<f64>()
                    .sqrt();
                let r = distance / radius;
                if i == j || r >= 1.0 {
                    continue;
                }
                let attraction = settings.attraction.get(start.species[i], start.species[j]);
                let pull = if r < core {
                    r / core - 1.0
                } else {
                    f64::from(attraction) * (1.0 - (2.0 * r - 1.0 - core).abs() / (1.0 - core))
                };
                let kick = pull * f64::from(settings.strength) * radius * 2.0 * half;
                for axis in 0..D::AXES {
                    v[axis] += d[axis] / distance * kick;
                }
            }
        }
        state.iter_mut().for_each(half_drift);
    }
    state
}

/// The largest distance between the positions of a particle in two states.
fn difference<D: Dim>(settings: &ParticleLifeSettings<D>, a: &State<D>, b: &State<D>) -> f64 {
    a.iter()
        .zip(b)
        .map(|((p, _), (q, _))| {
            (0..D::AXES)
                .map(|axis| offset(settings, axis, p[axis], q[axis]).powi_exact())
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0, f64::max)
}

/// Squares without the platform's `powi`.
trait Square {
    fn powi_exact(self) -> f64;
}

impl Square for f64 {
    fn powi_exact(self) -> f64 {
        self * self
    }
}

/// Five species in a box of `side` radii.
fn settings<D: Dim>(side: f32, wrap: bool, rng: &mut Rng) -> ParticleLifeSettings<D> {
    ParticleLifeSettings {
        grid: GridSettings {
            lower: D::vec(|_| -3.0),
            size: D::vec(|_| side * 2.0),
            wrap: D::per_axis(|_| wrap),
            radius: 2.0,
        },
        core: 0.3,
        attraction: Attraction::random(5, rng),
        strength: 10.0,
        half_life: 0.05,
        time_step: 0.01,
    }
}

fn matches_the_reference<D: Dim>(count: u32, side: f32) {
    let gpu = lavapipe();
    let mut rng = Rng::new(8, 0);
    for wrap in [false, true] {
        let settings = settings::<D>(side, wrap, &mut rng);
        let mut start = Start::scattered(&settings, count, &mut rng);
        for v in &mut start.velocities {
            *v = D::vec(|_| rng.next_f32() * 20.0 - 10.0);
        }
        let steps = 30;
        let expected = reference(&settings, &start, steps);
        let got = run(&gpu, &settings, &start, steps, steps);
        let moved = difference(&settings, &expected, &reference(&settings, &start, 0));
        let error = difference(&settings, &expected, &got);
        println!(
            "{}D wrap {wrap}: moved up to {moved:.3}, off by {error:.2e}",
            D::AXES
        );
        assert!(moved > 1.0, "nothing happens");
        assert!(error < 2e-4, "off by {error}");
    }
}

#[test]
fn matches_the_reference_in_2d() {
    matches_the_reference::<D2>(600, 6.0);
}

#[test]
fn matches_the_reference_in_3d() {
    matches_the_reference::<D3>(600, 4.0);
}

/// Settings for a few particles in a large box without friction to speak of or species.
fn simple(attraction: Attraction) -> ParticleLifeSettings<D3> {
    ParticleLifeSettings {
        grid: GridSettings {
            lower: [0.0; 3].into(),
            size: [100.0; 3].into(),
            wrap: [true; 3],
            radius: 2.0,
        },
        core: 0.25,
        attraction,
        strength: 5.0,
        half_life: 0.2,
        time_step: 0.02,
    }
}

#[test]
fn friction_does_not_depend_on_the_time_step() {
    let gpu = lavapipe();
    let start = Start::<D3> {
        positions: vec![[1.0, 50.0, 50.0].into()],
        velocities: vec![[10.0, -5.0, 2.0].into()],
        species: vec![0],
    };
    // After three half-lives an eighth of the speed is left.
    let seconds = 0.6;
    let way = 0.2 / std::f64::consts::LN_2 * (1.0 - 0.125);
    for steps in [1, 5, 60] {
        let settings = ParticleLifeSettings {
            time_step: seconds / steps as f32,
            ..simple(Attraction::none(1))
        };
        let (p, v) = run(&gpu, &settings, &start, steps, steps)[0];
        for (axis, (x, speed)) in [(1.0, 10.0), (50.0, -5.0), (50.0, 2.0)]
            .into_iter()
            .enumerate()
        {
            assert!((v[axis] - speed / 8.0).abs() < 1e-5, "{steps} steps: {v:?}");
            assert!(
                (p[axis] - x - speed * way).abs() < 1e-4,
                "{steps} steps: {p:?}"
            );
        }
    }
    // Without friction nothing slows down.
    let settings = ParticleLifeSettings {
        half_life: f32::INFINITY,
        ..simple(Attraction::none(1))
    };
    let (p, v) = run(&gpu, &settings, &start, 50, 50)[0];
    assert_eq!(v, [10.0, -5.0, 2.0]);
    assert!((p[0] - 11.0).abs() < 1e-4, "{p:?}");
}

#[test]
fn a_pair_settles_at_the_edge_of_the_core() {
    let gpu = lavapipe();
    let mut attraction = Attraction::none(1);
    attraction.set(0, 0, 1.0);
    let settings = simple(attraction);
    // Across the edge of the box.
    let start = Start::<D3> {
        positions: vec![[99.8, 0.1, 50.0].into(), [0.9, 99.6, 50.5].into()],
        velocities: vec![[0.0; 3].into(); 2],
        species: vec![0, 0],
    };
    let state = run(&gpu, &settings, &start, 1000, 100);
    let d = [0, 1, 2].map(|axis| offset(&settings, axis, state[0].0[axis], state[1].0[axis]));
    let distance = d.iter().map(|d| d * d).sum::<f64>().sqrt();
    let core = f64::from(settings.core * settings.grid.radius);
    assert!(
        (distance - core).abs() < 1e-4,
        "{distance} apart, not {core}"
    );
}

/// One particle is drawn to another that is pushed away by it just as strongly. They keep their
/// distance and run in one direction, at the speed where friction balances the force.
#[test]
fn a_chase_reaches_the_speed_set_by_friction() {
    let gpu = lavapipe();
    let mut attraction = Attraction::none(2);
    attraction.set(0, 1, 0.8);
    attraction.set(1, 0, -0.8);
    let settings = simple(attraction);
    // Halfway between the core and the radius, where the pull is strongest.
    let apart = settings.grid.radius * (1.0 + settings.core) / 2.0;
    let start = Start::<D3> {
        positions: vec![[10.0, 20.0, 30.0].into(), [10.0 + apart, 20.0, 30.0].into()],
        velocities: vec![[0.0; 3].into(); 2],
        species: vec![0, 1],
    };
    let warm_up = 200;
    let steps = 50;
    let before = run(&gpu, &settings, &start, warm_up, warm_up);
    let after = run(&gpu, &settings, &start, warm_up + steps, warm_up + steps);
    let seconds = f64::from(settings.time_step) * f64::from(steps);
    let speed = f64::from(0.8 * settings.strength * settings.grid.radius)
        * f64::from(settings.half_life)
        / std::f64::consts::LN_2;
    for i in 0..2 {
        let measured = (after[i].0[0] - before[i].0[0]) / seconds;
        assert!(
            (measured - speed).abs() < 1e-3 * speed,
            "{measured}, not {speed}"
        );
    }
}

/// Halving the time step should leave about a quarter of the error.
#[test]
fn errors_shrink_with_the_square_of_the_time_step() {
    let gpu = lavapipe();
    let mut rng = Rng::new(31, 0);
    let mut settings = settings::<D2>(8.0, true, &mut rng);
    settings.half_life = 0.3;
    let start = Start::scattered(&settings, 120, &mut rng);
    let seconds = 0.24;
    settings.time_step = seconds / 2048.0;
    let exact = reference(&settings, &start, 2048);
    let mut errors = Vec::new();
    for steps in [6, 12, 24, 48] {
        settings.time_step = seconds / steps as f32;
        let state = run(&gpu, &settings, &start, steps, steps);
        // The mean over all particles, because the forces have corners, and the worst particle
        // depends on who crosses one when.
        let mean = state
            .iter()
            .zip(&exact)
            .map(|(a, b)| difference::<D2>(&settings, &vec![*a], &vec![*b]))
            .sum::<f64>()
            / state.len() as f64;
        errors.push(mean);
    }
    println!("errors: {errors:?}");
    let total = errors[0] / errors[3];
    assert!((45.0..90.0).contains(&total), "three halvings: {errors:?}");
}

#[test]
fn two_runs_give_the_same_bytes() {
    let gpu = lavapipe();
    let mut rng = Rng::new(12, 0);
    let settings = settings::<D2>(10.0, true, &mut rng);
    let start = Start::scattered(&settings, 5000, &mut rng);
    let first = run(&gpu, &settings, &start, 24, 24);
    // Also when the steps are submitted in parts.
    for at_once in [24, 6, 1] {
        assert!(
            run(&gpu, &settings, &start, 24, at_once) == first,
            "{at_once} at once"
        );
    }
}

#[test]
fn new_settings_apply_from_the_next_step() {
    let gpu = lavapipe();
    let mut rng = Rng::new(13, 0);
    let before = settings::<D2>(8.0, true, &mut rng);
    let mut after = before.clone();
    after.grid.radius = 1.1;
    after.attraction = Attraction::random(5, &mut rng);
    let start = Start::scattered(&before, 400, &mut rng);

    // Both in one submission.
    let mut life = ParticleLife::new(&gpu, before.clone(), &start).expect("valid settings");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    life.encode(&gpu, &mut encoder, 10);
    life.set_settings(&gpu, after.clone())
        .expect("valid settings");
    life.encode(&gpu, &mut encoder, 10);
    gpu.queue.submit(Some(encoder.finish()));
    let got = read(&gpu, &life, &start);

    let halfway = reference(&before, &start, 10);
    let narrow = |v: &[f64; 2]| v.map(|x| x as f32).into();
    let halfway = Start::<D2> {
        positions: halfway.iter().map(|(p, _)| narrow(p)).collect(),
        velocities: halfway.iter().map(|(_, v)| narrow(v)).collect(),
        species: start.species.clone(),
    };
    let expected = reference(&after, &halfway, 10);
    let error = difference(&after, &expected, &got);
    assert!(error < 2e-4, "off by {error}");
}

#[test]
fn impossible_settings_are_refused() {
    let gpu = lavapipe();
    let good = simple(Attraction::none(2));
    let start = Start::<D3> {
        positions: vec![[1.0; 3].into(); 2],
        velocities: vec![[0.0; 3].into(); 2],
        species: vec![0, 1],
    };
    let mut life = ParticleLife::new(&gpu, good.clone(), &start).expect("valid settings");
    let mut nan = Attraction::none(2);
    nan.set(0, 1, f32::NAN);
    for (name, bad) in [
        (
            "core",
            ParticleLifeSettings {
                core: 0.0,
                ..good.clone()
            },
        ),
        (
            "core",
            ParticleLifeSettings {
                core: 1.0,
                ..good.clone()
            },
        ),
        (
            "strength",
            ParticleLifeSettings {
                strength: f32::NAN,
                ..good.clone()
            },
        ),
        (
            "half_life",
            ParticleLifeSettings {
                half_life: 0.0,
                ..good.clone()
            },
        ),
        (
            "time_step",
            ParticleLifeSettings {
                time_step: f32::INFINITY,
                ..good.clone()
            },
        ),
        (
            "attraction",
            ParticleLifeSettings {
                attraction: nan,
                ..good.clone()
            },
        ),
    ] {
        match life.set_settings(&gpu, bad) {
            Err(ParticleError::Setting { name: found, .. }) => assert_eq!(found, name),
            other => panic!("{name}: {other:?}"),
        }
    }
    let one = simple(Attraction::none(1));
    assert!(matches!(
        life.set_settings(&gpu, one),
        Err(ParticleError::Species {
            found: 1,
            species: 1
        })
    ));
    assert_eq!(life.settings(), &good);

    let uneven = Start {
        species: vec![0],
        ..start
    };
    assert!(matches!(
        ParticleLife::new(&gpu, good, &uneven),
        Err(ParticleError::Lengths { species: 1, .. })
    ));
}
