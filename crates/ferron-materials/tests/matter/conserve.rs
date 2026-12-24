//! What can't get lost.

use ferron_core::{D2, D3, Dim};
use ferron_materials::glam::DVec3;
use ferron_materials::{Contact, Material, Matter, Piece, Start};

use crate::common::gpu;
use crate::experiments::{filled, piece, quiet, read, run, totals};

/// Two pieces of all materials hit each other off the middle, far from the walls.
fn collision<D: Dim>() {
    let gpu = gpu();
    let cell = 0.05;
    let materials = vec![
        Material::JELLY,
        Material::SAND,
        Material::SNOW,
        Material::MUD,
        Material::WATER,
    ];
    let settings = quiet::<D>(cell, [40, 32, 24], materials.clone());
    let mut start = Start::<D>::default();
    for (material, lower, speed) in [
        (0, [0.4, 0.5, 0.4], 2.0),
        (3, [0.4, 0.8, 0.4], 2.0),
        (1, [1.2, 0.7, 0.45], -1.0),
        (2, [1.2, 0.95, 0.45], -1.0),
        (4, [1.2, 0.55, 0.45], -1.0),
    ] {
        let half = Piece {
            material,
            velocity: D::vec(|axis| [speed, 0.0, 0.1 * speed][axis]),
            ..piece::<D>(lower, lower.map(|x| x + 0.3), cell)
        };
        start.fill(&half, &mut ferron_core::Rng::new(1, 0), |place| {
            // The pieces of one side must not overlap.
            let top = [0.8, 0.95, 1.25, 1.1, 0.7][material as usize];
            place[1] < top
        });
    }
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let of = |matter: &Matter<D>| totals(cell, &materials, &read(&gpu, matter));
    let first = of(&matter);
    let steps = (0.25 / settings.time_step) as u32;
    run(&gpu, &mut matter, steps);
    let last = of(&matter);
    // Compared with all that moves, because the sum of both sides is much smaller.
    let moving = first.0 * 2.0;
    let momentum = (last.1 - first.1).length() / moving;
    let spin = (last.2 - first.2).length() / moving;
    println!(
        "{}D, {} particles, {steps} steps: mass {:+.1e}, momentum {momentum:.1e}, angular \
         momentum {spin:.1e}, energy of motion left {:.1}%",
        D::AXES,
        matter.count(),
        last.0 / first.0 - 1.0,
        100.0 * last.3 / first.3
    );
    assert_eq!(last.0, first.0);
    assert!(momentum < 2.0e-6 && spin < 2.0e-5);
    assert!(last.3 < first.3);
}

#[test]
fn nothing_gets_lost_in_a_collision_in_2d() {
    collision::<D2>();
}

#[test]
fn nothing_gets_lost_in_a_collision_in_3d() {
    collision::<D3>();
}

#[test]
fn spinning_jelly_keeps_its_energy() {
    let gpu = gpu();
    let cell = 0.05;
    let materials = vec![Material::JELLY];
    let settings = quiet::<D2>(cell, [24, 24, 1], materials.clone());
    let start = filled(&piece::<D2>([0.4; 3], [0.8; 3], cell), |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let mut grains = read(&gpu, &matter);
    let middle = DVec3::new(0.6, 0.6, 0.0);
    for grain in &mut grains {
        grain.velocity = DVec3::Z.cross(grain.place - middle);
        grain.rate.x_axis.y = 1.0;
        grain.rate.y_axis.x = -1.0;
    }
    matter.write(&gpu, &grains);
    let first = totals(cell, &materials, &grains);
    // Once around.
    run(
        &gpu,
        &mut matter,
        (std::f32::consts::TAU / settings.time_step) as u32,
    );
    let last = totals(cell, &materials, &read(&gpu, &matter));
    let (energy, spin) = (last.3 / first.3, last.2.z / first.2.z);
    println!(
        "8 cells wide: {:.2}% of its energy and {:.3}% of its spin left",
        energy * 100.0,
        spin * 100.0
    );
    assert!((0.995..1.001).contains(&energy) && (spin - 1.0).abs() < 1.0e-3);
}

#[test]
fn thrown_matter_falls_like_a_stone() {
    let gpu = gpu();
    let cell = 0.05;
    let mut settings = quiet::<D3>(cell, [32, 40, 16], vec![Material::JELLY]);
    settings.gravity.y = -9.81;
    settings.walls = [Some([Contact::Stick; 2]); 3];
    let mut ball = piece::<D3>([0.3, 0.5, 0.3], [0.6, 0.8, 0.6], cell);
    ball.velocity = [1.0, 3.0, 0.0].into();
    let start = filled(&ball, |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let middle = |matter: &Matter<D3>| {
        let grains = read(&gpu, matter);
        grains.iter().map(|g| g.place).sum::<DVec3>() / grains.len() as f64
    };
    let first = middle(&matter);
    let steps = (0.5 / settings.time_step) as u32;
    run(&gpu, &mut matter, steps);
    let (n, t) = (f64::from(steps), f64::from(settings.time_step));
    // The sum over the steps, which is a little more than the integral.
    let known = first + DVec3::new(n * t, 3.0 * n * t - 0.5 * 9.81 * t * t * n * (n + 1.0), 0.0);
    let off = (middle(&matter) - known).length();
    println!("off by {off:.1e} m after {steps} steps");
    assert!(off < 2.0e-5);
}
