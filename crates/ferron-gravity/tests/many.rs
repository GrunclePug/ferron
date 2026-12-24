//! Many bodies on the GPU against sums on the CPU and known answers.

use std::f64::consts::{PI, TAU};

use ferron_core::Rng;
use ferron_gpu::{GpuContext, read_buffer};
use ferron_gravity::starts::{ball, plummer};
use ferron_gravity::{
    Body, D2, D3, Dim, Elements, ManyBodies, ManyError, ManySettings, Method, required_limits,
};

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

/// Do some steps, with as much room as they need. Returns in how many goes.
fn run<D: Dim>(gpu: &GpuContext, many: &mut ManyBodies<D>, mut steps: u32) -> u32 {
    let mut goes = 0;
    while steps > 0 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        many.encode(gpu, &mut encoder, steps);
        gpu.queue.submit(Some(encoder.finish()));
        steps -= many.make_room(gpu).expect("make room");
        goes += 1;
    }
    goes
}

/// What pulls on one body pulls on another as much, also between groups.
#[test]
fn momentum_is_kept() {
    let gpu = lavapipe();
    let bodies = crowd::<D3>(5000, 2);
    for order in [1, 3, 5] {
        let method = Method::Multipoles {
            order,
            opening: 0.8,
        };
        let (mut sum, mut all) = ([0.0; 3], 0.0);
        for (body, force) in bodies.iter().zip(accelerations(&gpu, method, &bodies)) {
            for axis in 0..3 {
                sum[axis] += body.mass * force[axis];
                all += (body.mass * force[axis]).abs();
            }
        }
        let off = sum.iter().map(|part| part.abs()).sum::<f64>() / all;
        println!("order {order}: {off:.1e}");
        assert!(off < 1e-6);
    }
}

/// A light body goes round a heavy one just as Kepler said, more exactly with shorter steps.
#[test]
fn two_bodies_go_round() {
    fn off<D: Dim>(gpu: &GpuContext, method: Method, steps: u32) -> f64 {
        let ellipse = Elements {
            semi_major: 1.0,
            eccentricity: 0.3,
            ..Default::default()
        };
        // Both around their common middle.
        let light = ellipse.body::<D>(1.0);
        let bodies = [(0.9, 0.1), (0.1, -0.9)].map(|(mass, arm)| Body::<D> {
            mass,
            place: light.place * -arm,
            velocity: light.velocity * -arm,
        });
        let settings = ManySettings {
            gravity: 1.0,
            softening: 0.0,
            time_step: (TAU / f64::from(steps)) as f32,
            method,
        };
        let mut many = ManyBodies::new(gpu, settings, &bodies).expect("fine settings");
        run(gpu, &mut many, steps);
        let end = many.read_back(gpu).expect("read the bodies");
        let away = end[1].place - bodies[1].place;
        D::dot(away, away).sqrt()
    }
    let gpu = lavapipe();
    for method in [Method::EachPair, Method::default()] {
        for off in [off::<D2>, off::<D3>] {
            let (coarse, fine) = (off(&gpu, method, 100), off(&gpu, method, 200));
            println!("{method:?}: {coarse:.1e}, {fine:.1e}");
            assert!(coarse < 0.05);
            assert!((3.7..4.3).contains(&(coarse / fine)));
        }
    }
}

/// An even ball falls together evenly: `t √(2 G M / r³) = x + sin(x) cos(x)` when it has shrunk
/// to `cos(x)²` of its size.
#[test]
fn a_ball_falls_together() {
    let gpu = lavapipe();
    let bodies = ball::<D3>(8000, 1.0, 1.0, &mut Rng::new(3, 0));
    let radius = |bodies: &[Body<D3>]| {
        let mut far: Vec<f64> = bodies.iter().map(|b| b.place.length()).collect();
        far.sort_by(f64::total_cmp);
        far[far.len() / 2]
    };
    let x = PI / 3.0;
    let time = (x + libm::sin(x) * libm::cos(x)) / 2.0_f64.sqrt();
    let settings = ManySettings {
        softening: 0.01,
        time_step: (time / 60.0) as f32,
        method: Method::default(),
        ..SETTINGS
    };
    let mut many = ManyBodies::new(&gpu, settings, &bodies).expect("fine settings");
    run(&gpu, &mut many, 60);
    let shrunk = radius(&many.read_back(&gpu).expect("read the bodies")) / radius(&bodies);
    println!("{shrunk}");
    assert!((shrunk - 0.25).abs() < 0.01, "{shrunk}");
}

/// A cluster in balance keeps its shape and its energy.
#[test]
fn a_cluster_stays_as_it_is() {
    let gpu = lavapipe();
    let bodies = plummer(8000, 1.0, 1.0, 1.0, &mut Rng::new(4, 0));
    let within = |bodies: &[Body<D3>], far: f64| {
        let inside = bodies.iter().filter(|b| b.place.length() < far);
        inside.count() as f64 / bodies.len() as f64
    };
    let settings = ManySettings {
        softening: 0.02,
        time_step: 0.02,
        method: Method::default(),
        ..SETTINGS
    };
    let mut many = ManyBodies::new(&gpu, settings, &bodies).expect("fine settings");
    let before = many.totals(&gpu).expect("read the bodies");
    // -3π/64 G M²/a
    assert!((before.energy() / (-3.0 * PI / 64.0) - 1.0).abs() < 0.03);
    run(&gpu, &mut many, 200);
    let after = many.totals(&gpu).expect("read the bodies");
    println!("{before:?}\n{after:?}");
    assert!((after.energy() / before.energy() - 1.0).abs() < 1e-3);
    for axis in 0..3 {
        assert!((after.momentum[axis] - before.momentum[axis]).abs() < 1e-5);
        assert!((after.angular_momentum[axis] - before.angular_momentum[axis]).abs() < 1e-4);
    }
    let end = many.read_back(&gpu).expect("read the bodies");
    for far in [0.5, 1.0, 2.0] {
        let (before, after) = (within(&bodies, far), within(&end, far));
        println!("{far}: {before} {after}");
        assert!((before - after).abs() < 0.02);
    }
}

/// Bodies that are spread out at first and then crowd together need more room on the way. That
/// must not change what they do.
#[test]
fn there_is_always_enough_room() {
    let gpu = lavapipe();
    let mut bodies = crowd::<D3>(6000, 5);
    let mut rng = Rng::new(5, 1);
    for body in &mut bodies {
        // They come from all over the place, and are there after a time of 1.
        let start = D3::dvec(|_| 6.0 * f64::from(rng.next_f32()));
        body.velocity = body.place - start;
        body.place = start;
    }
    let settings = ManySettings {
        gravity: 0.0,
        time_step: 0.05,
        method: Method::Multipoles {
            order: 1,
            opening: 0.8,
        },
        ..SETTINGS
    };
    let start = || ManyBodies::new(&gpu, settings, &bodies).expect("fine settings");
    let mut many = start();
    let goes = run(&gpu, &mut many, 20);
    println!("{goes} goes");
    assert!(goes > 1, "there was enough room from the start");
    let mut again = start();
    for _ in 0..20 {
        run(&gpu, &mut again, 1);
    }
    let end = many.read_back(&gpu).expect("read the bodies");
    assert!(
        end == again.read_back(&gpu).expect("read the bodies"),
        "how many steps are recorded at once matters"
    );
    for (body, start) in end.iter().zip(&bodies) {
        assert!((body.place - start.place - start.velocity).length() < 1e-5);
    }
}

#[test]
fn the_same_start_gives_the_same_bytes() {
    let gpu = lavapipe();
    let bodies = crowd::<D2>(5000, 6);
    let settings = ManySettings {
        method: Method::default(),
        ..SETTINGS
    };
    let end = || {
        let mut many = ManyBodies::new(&gpu, settings, &bodies).expect("fine settings");
        run(&gpu, &mut many, 5);
        many.read_back(&gpu).expect("read the bodies")
    };
    assert!(end() == end(), "two runs differ");
}

/// Hardly any bodies, and bodies on top of each other.
#[test]
fn strange_starts_work() {
    let gpu = lavapipe();
    let still = |x: f64, mass: f64| Body::<D3> {
        mass,
        place: D3::dvec(|_| x),
        ..Default::default()
    };
    for (name, bodies) in [
        ("alone", vec![still(3.0, 1.0)]),
        ("all in one place", vec![still(3.0, 1.0); 300]),
        ("without mass", vec![still(1.0, 0.0), still(2.0, 0.0)]),
        (
            "two places",
            (0..500).map(|i| still(f64::from(i % 2), 1.0)).collect(),
        ),
        (
            "very far apart",
            (0..500)
                .map(|i| still(libm::pow(10.0, f64::from(i % 40) * 0.4 - 8.0), 1.0))
                .collect(),
        ),
    ] {
        for method in [Method::EachPair, Method::default()] {
            for softening in [0.0, 0.1] {
                let settings = ManySettings {
                    method,
                    softening,
                    ..SETTINGS
                };
                let mut many = ManyBodies::new(&gpu, settings, &bodies).expect("fine settings");
                run(&gpu, &mut many, 2);
                for body in many.read_back(&gpu).expect("read the bodies") {
                    assert!(body.place.is_finite(), "{name} with {settings:?}");
                }
                if name != "two places" && name != "very far apart" {
                    let end = many.read_back(&gpu).expect("read the bodies");
                    assert_eq!(end[0].place, bodies[0].place, "{name}");
                }
            }
        }
    }
}

#[test]
fn settings_can_change() {
    let gpu = lavapipe();
    let bodies = crowd::<D3>(2000, 7);
    let mut many = ManyBodies::new(&gpu, SETTINGS, &bodies).expect("fine settings");
    for settings in [
        ManySettings {
            method: Method::default(),
            ..SETTINGS
        },
        ManySettings {
            gravity: 2.0,
            softening: 0.1,
            method: Method::Multipoles {
                order: 2,
                opening: 0.5,
            },
            ..SETTINGS
        },
        SETTINGS,
    ] {
        many.set_settings(&gpu, settings).expect("fine settings");
        let fresh = ManyBodies::new(&gpu, settings, &bodies).expect("fine settings");
        let forces = |many: &ManyBodies<D3>| -> Vec<[f32; 4]> {
            read_buffer(&gpu, many.accelerations(), 2000).expect("read the accelerations")
        };
        assert!(forces(&many) == forces(&fresh), "{settings:?}");
    }
}

#[test]
fn nonsense_is_an_error() {
    let gpu = lavapipe();
    let fine = Body::<D2> {
        mass: 1.0,
        ..Default::default()
    };
    let error = |settings, bodies: &[Body<D2>]| {
        ManyBodies::new(&gpu, settings, bodies)
            .err()
            .expect("that makes no sense")
    };
    assert!(matches!(error(SETTINGS, &[]), ManyError::Count(0)));
    let negative = Body { mass: -1.0, ..fine };
    let nowhere = Body {
        place: D2::dvec(|_| f64::NAN),
        ..fine
    };
    for bad in [negative, nowhere] {
        assert!(matches!(error(SETTINGS, &[fine, bad]), ManyError::Body(1)));
    }
    let method = |order, opening| Method::Multipoles { order, opening };
    for settings in [
        ManySettings {
            softening: -1.0,
            ..SETTINGS
        },
        ManySettings {
            time_step: f32::INFINITY,
            ..SETTINGS
        },
        ManySettings {
            method: method(0, 0.5),
            ..SETTINGS
        },
        ManySettings {
            method: method(7, 0.5),
            ..SETTINGS
        },
        ManySettings {
            method: method(4, 1.0),
            ..SETTINGS
        },
    ] {
        assert!(matches!(
            error(settings, &[fine]),
            ManyError::Setting { .. }
        ));
    }
    // This many need more than what every device has.
    assert!(
        required_limits::<D3>(4_000_000, 6).max_storage_buffer_binding_size
            > wgpu::Limits::default().max_storage_buffer_binding_size
    );
}
