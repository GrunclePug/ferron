//! The world around the physics: repeating a run, the hand, and what is refused.

use ferron_core::{D2, D3, Dim, Rng};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_materials::glam::Vec3;
use ferron_materials::{
    Contact, Hand, Law, Material, Matter, MatterError, MatterSettings, Obstacle, Piece, Shape,
    Start, Tool,
};

use crate::common::gpu;
use crate::experiments::{filled, mean, piece, quiet, read, run};

fn mixed<D: Dim>() -> (MatterSettings<D>, Start<D>) {
    let cell = 0.05;
    let materials = vec![Material::SAND, Material::JELLY, Material::WATER];
    let mut settings = quiet::<D>(cell, [24, 24, 16], materials);
    settings.gravity = D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 });
    let mut start = Start::default();
    for material in 0..3 {
        let left = 0.1 + 0.35 * material as f32;
        let part = Piece {
            material,
            jitter: 1.0,
            ..piece::<D>([left, 0.3, 0.2], [left + 0.3, 0.8, 0.6], cell)
        };
        start.fill(&part, &mut Rng::new(7, 0), |_| true);
    }
    (settings, start)
}

/// Every byte of what a run leaves behind.
fn bytes<D: Dim>(gpu: &GpuContext, pieces: &[u32]) -> Vec<u32> {
    let (settings, start) = mixed::<D>();
    let mut matter = Matter::new(gpu, &settings, &start).expect("it makes sense");
    let ball = Obstacle::resting(
        Shape::Ball { radius: 0.15 },
        D::vec(|axis| [0.6, 0.15, 0.4][axis]),
        Contact::Slide { friction: 0.3 },
    );
    matter.set_obstacles(&[ball]).expect("it makes sense");
    for steps in pieces {
        run(gpu, &mut matter, *steps);
    }
    let count = matter.count() as usize;
    let mut all = vec![];
    for (buffer, words) in [
        (matter.positions(), D::AXES),
        (matter.velocities(), D::AXES),
        (matter.labels(), 1),
    ] {
        all.extend(read_buffer::<u32>(gpu, buffer, count * words).expect("read it"));
    }
    let push = matter.read_pushes(gpu).expect("read the pushes").obstacles[0];
    all.extend(push.force.to_array().map(f32::to_bits));
    all
}

#[test]
fn a_run_repeats_to_the_last_byte() {
    let gpu = gpu();
    assert!(bytes::<D2>(&gpu, &[150]) == bytes::<D2>(&gpu, &[150]));
    assert!(bytes::<D3>(&gpu, &[60]) == bytes::<D3>(&gpu, &[60]));
    // It doesn't matter how the steps are divided, as long as the last piece is the same.
    assert!(
        bytes::<D2>(&gpu, &[150]) == bytes::<D2>(&gpu, &[37, 113]) || {
            let (a, b) = (bytes::<D2>(&gpu, &[150]), bytes::<D2>(&gpu, &[37, 113]));
            a[..a.len() - 3] == b[..b.len() - 3]
        }
    );
}

#[test]
fn all_particles_keep_their_number_and_material() {
    let gpu = gpu();
    let (settings, start) = mixed::<D3>();
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    run(&gpu, &mut matter, 50);
    let mut labels: Vec<u32> =
        read_buffer(&gpu, matter.labels(), start.len()).expect("read the labels");
    labels.sort_unstable();
    for (number, label) in labels.into_iter().enumerate() {
        assert_eq!(label >> 8, number as u32);
        assert_eq!(label & 0xff, start.materials[number]);
    }
    let grains = read(&gpu, &matter);
    for (grain, volume) in grains.iter().zip(&start.volumes) {
        assert_eq!(grain.volume, f64::from(*volume));
    }
}

#[test]
fn a_state_can_be_written_back() {
    let gpu = gpu();
    let (settings, start) = mixed::<D3>();
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    run(&gpu, &mut matter, 30);
    let saved = read(&gpu, &matter);
    matter.write(&gpu, &saved);
    assert!(read(&gpu, &matter) == saved);
}

#[test]
fn a_hand_takes_matter_along() {
    let gpu = gpu();
    let cell = 0.05;
    let settings = quiet::<D3>(cell, [24, 24, 24], vec![Material::JELLY]);
    let start = filled(&piece::<D3>([0.4; 3], [0.8; 3], cell), |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    // It looks along z, so it holds everything behind each other.
    matter.set_hand(Some(Hand {
        at: [0.6, 0.6, 0.0].into(),
        along: Vec3::Z,
        velocity: [0.5, 0.0, 0.0].into(),
        reach: 0.5,
        tool: Tool::Grab(200.0),
    }));
    run(&gpu, &mut matter, (0.1 / settings.time_step) as u32);
    let speed = mean(&read(&gpu, &matter), |g| g.velocity.x);
    println!("held jelly moves at {speed:.3} m/s, and the hand at 0.5");
    assert!((speed - 0.5).abs() < 0.05);
    matter.set_hand(None);
    run(&gpu, &mut matter, 10);
    assert!(mean(&read(&gpu, &matter), |g| g.velocity.x) > 0.4);
}

#[test]
fn cut_jelly_falls_apart_and_whole_jelly_holds() {
    let gpu = gpu();
    let cell = 0.025;
    let mut settings = quiet::<D2>(cell, [40, 40, 1], vec![Material::JELLY]);
    settings.gravity.y = -9.81;
    // A bar that hangs from the ceiling.
    settings.walls[1] = Some([Contact::SLIPPERY, Contact::Stick]);
    let bar = piece::<D2>([0.4, 0.6, 0.0], [0.6, 1.0, 0.0], cell);
    let start = filled(&bar, |_| true);
    let lowest = |cut: bool| {
        let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
        if cut {
            for i in 0..10 {
                matter.set_hand(Some(Hand {
                    at: [0.4 + 0.02 * i as f32, 0.8].into(),
                    along: Vec3::ZERO,
                    velocity: [0.0; 2].into(),
                    reach: 0.04,
                    tool: Tool::Cut,
                }));
                run(&gpu, &mut matter, 5);
            }
            matter.set_hand(None);
        }
        run(&gpu, &mut matter, (0.4 / settings.time_step) as u32);
        let grains = read(&gpu, &matter);
        grains.iter().map(|g| g.place.y).fold(1.0, f64::min)
    };
    let (whole, cut) = (lowest(false), lowest(true));
    println!("after 0.4 s the lowest end is at {whole:.3} m, and at {cut:.3} m if it was cut");
    assert!(whole > 0.4 && cut < 0.15);
}

#[test]
fn stretched_jelly_breaks_at_its_limit() {
    let gpu = gpu();
    let cell = 0.025;
    let bar = piece::<D2>([0.4, 0.4, 0.0], [0.6, 0.6, 0.0], cell);
    let start = filled(&bar, |_| true);
    let broken = |stretch: f64| {
        let material = Material {
            density: 1000.0,
            law: Law::Elastic {
                stiffness: 5.0e4,
                squeeze: 0.3,
                breaks_at: 1.3,
            },
        };
        let settings = quiet::<D2>(cell, [40, 40, 1], vec![material]);
        let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
        let mut grains = read(&gpu, &matter);
        for grain in &mut grains {
            grain.strain.x_axis.x = stretch * stretch - 1.0;
        }
        matter.write(&gpu, &grains);
        run(&gpu, &mut matter, 1);
        // The ends are already on their way back.
        let mut grains = read(&gpu, &matter);
        grains.retain(|g| (g.place.x - 0.5).abs() < 0.05 && (g.place.y - 0.5).abs() < 0.05);
        mean(&grains, |g| g.memory)
    };
    let (below, above) = (broken(1.25), broken(1.35));
    assert!(below == 0.0 && above >= 1.0, "{below} {above}");
}

/// Matter that falls, splashes up and comes together again fills as much room as before.
///
/// Returns the height of a flat layer with its centre of mass that high up.
fn splash<D: Dim>(name: &str, material: Material, broken: bool, seconds: f32) -> f64 {
    let gpu = gpu();
    let cell = 0.025;
    let mut settings = quiet::<D>(cell, [16, 32, 8], vec![material]);
    settings.gravity = D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 });
    let start = filled(&piece::<D>([0.0, 0.2, 0.0], [0.2, 0.4, 0.2], cell), |_| {
        true
    });
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    if broken {
        let mut grains = read(&gpu, &matter);
        for grain in &mut grains {
            grain.memory = 1.0;
        }
        matter.write(&gpu, &grains);
    }
    run(&gpu, &mut matter, (seconds / settings.time_step) as u32);
    let grains = read(&gpu, &matter);
    let height = 2.0 * mean(&grains, |g| g.place.y);
    let speed = libm::sqrt(mean(&grains, |g| g.velocity.length_squared()));
    println!(
        "{}D {name}: {height:.4} m high, still at {speed:.1e} m/s",
        D::AXES
    );
    height
}

#[test]
fn what_splashed_up_takes_no_more_room_than_before() {
    let sand = Material {
        density: 1600.0,
        law: Law::Sand {
            stiffness: 4.0e5,
            squeeze: 0.3,
            friction: 0.2,
            cohesion: 0.0,
        },
    };
    let rubber = Material {
        density: 1000.0,
        law: Law::Elastic {
            stiffness: 1.0e5,
            squeeze: 0.35,
            breaks_at: 1.5,
        },
    };
    // Thick enough to come to rest after a while.
    let water = Material {
        density: 1000.0,
        law: Law::Liquid {
            stiffness: 1.0e5,
            viscosity: 1.0,
        },
    };
    // As much of each as a layer of 0.1 m. Water gets flat once its waves are gone, and the others
    // stay a bit heaped up.
    for (name, material, broken, seconds, highest) in [
        ("water", water, false, 5.0, 0.105),
        ("slippery sand", sand, false, 2.5, 0.12),
        ("broken jelly", rubber, true, 2.5, 0.13),
    ] {
        for height in [
            splash::<D2>(name, material, broken, seconds),
            splash::<D3>(name, material, broken, seconds),
        ] {
            assert!((0.097..highest).contains(&height), "{name}: {height}");
        }
    }
}

#[test]
fn nonsense_is_refused() {
    let gpu = gpu();
    let (settings, start) = mixed::<D2>();
    let refused = |settings: &MatterSettings<D2>, start: &Start<D2>| {
        Matter::new(&gpu, settings, start)
            .err()
            .expect("this makes no sense")
            .to_string()
    };
    let mut bad = settings.clone();
    bad.time_step *= 1.01;
    assert!(refused(&bad, &start).starts_with("a time step of"));
    let mut bad = settings.clone();
    bad.materials[1].density = -1.0;
    assert!(refused(&bad, &start).starts_with("material 1: the density is -1"));
    let mut bad = settings.clone();
    bad.walls[0] = None;
    bad.cells[0] = 25;
    assert!(refused(&bad, &start).contains("a multiple of 8"));
    let mut bad = settings.clone();
    bad.cells = [100_000; 2];
    assert!(refused(&bad, &start).contains("cells, but there have to be"));
    let mut bad = settings.clone();
    bad.materials.clear();
    assert!(refused(&bad, &start).starts_with("0 materials"));
    let mut bad = start.clone();
    bad.volumes.pop();
    assert!(matches!(
        Matter::new(&gpu, &settings, &bad),
        Err(MatterError::Lengths { .. })
    ));
    assert!(refused(&settings, &Start::default()).starts_with("0 positions"));
    for spoil in [
        |s: &mut Start<D2>| s.positions[3].x = 99.0,
        |s: &mut Start<D2>| s.velocities[3].y = f32::NAN,
        |s: &mut Start<D2>| s.volumes[3] = 0.0,
        |s: &mut Start<D2>| s.materials[3] = 3,
    ] {
        let mut bad = start.clone();
        spoil(&mut bad);
        assert_eq!(refused(&settings, &bad), "particle 3 makes no sense");
    }

    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let ball =
        |radius| Obstacle::<D2>::resting(Shape::Ball { radius }, [0.5; 2].into(), Contact::Stick);
    assert!(matches!(
        matter.set_obstacles(&[ball(0.1), ball(0.0)]),
        Err(MatterError::Obstacle(1))
    ));
    assert!(matches!(
        matter.set_obstacles(&[ball(0.1); 17]),
        Err(MatterError::Obstacles(17))
    ));
    let mut other = settings.clone();
    other.cells[0] += 1;
    assert!(matches!(matter.set_settings(&other), Err(MatterError::Box)));
    let mut other = settings.clone();
    other.gravity.y = 1.0;
    matter.set_settings(&other).expect("gravity can change");
    run(&gpu, &mut matter, 20);
    assert!(mean(&read(&gpu, &matter), |g| g.velocity.y) > 0.0);
}
