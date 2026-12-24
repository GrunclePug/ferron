//! Bodies that matter moves.

use std::thread;

use ferron_core::{D2, D3, Dim};
use ferron_materials::glam::{DVec3, Mat3, Vec3};
use ferron_materials::{Body, Contact, Law, Material, Matter, MatterError, Moved, Obstacle, Shape};

use crate::common::gpu;
use crate::experiments::{filled, mean, piece, quiet, read, run, totals};

const WATER: Material = Material {
    density: 1000.0,
    law: Law::Liquid {
        stiffness: 1.0e5,
        viscosity: 1.0,
    },
};

/// A block that is made of one obstacle, and its mass.
fn block<D: Dim>(half: [f32; 3], centre: [f32; 3], density: f32) -> (Obstacle<D>, Body<D>, f32) {
    let shape = Shape::Block {
        half: D::vec(|axis| half[axis]),
    };
    let centre = D::vec(|axis| centre[axis]);
    let obstacle = Obstacle::resting(shape, centre, Contact::Slide { friction: 0.4 });
    let mut size = 2.0 * Vec3::from_array(half);
    let mut mass = density * size.x * size.y;
    if D::AXES == 2 {
        size.z = 0.0;
    } else {
        mass *= size.z;
    }
    let square = size * size;
    let across = Vec3::splat(square.element_sum()) - square;
    let body = Body {
        parts: 0..1,
        centre,
        velocity: D::vec(|_| 0.0),
        spin: Vec3::ZERO,
        inverse_mass: D::vec(|_| 1.0 / mass),
        inverse_inertia: Mat3::from_diagonal((across * mass / 12.0).recip()),
        pull: D::vec(|_| 0.0),
        twist: Vec3::ZERO,
    };
    (obstacle, body, mass)
}

fn long<D: Dim>(vector: D::Vec) -> DVec3 {
    DVec3::from_array(std::array::from_fn(|axis| match axis < D::AXES {
        true => vector[axis].into(),
        false => 0.0,
    }))
}

/// Momentum, and angular momentum about the origin.
fn swing<D: Dim>(moved: &Moved<D>, body: &Body<D>, mass: f32) -> [DVec3; 2] {
    let momentum = long::<D>(moved.velocity) * f64::from(mass);
    let lean = body.inverse_inertia;
    let inertia = Vec3::new(lean.x_axis.x, lean.y_axis.y, lean.z_axis.z).recip();
    let spin = (inertia * moved.spin).as_dvec3();
    [momentum, long::<D>(moved.centre).cross(momentum) + spin]
}

/// A block is thrown at a heap that floats in space, off the middle.
fn thrown<D: Dim>(material: Material, density: f32) {
    let gpu = gpu();
    let cell = 0.05;
    let settings = quiet::<D>(cell, [40, 32, 24], vec![material]);
    let heap = piece::<D>([0.9, 0.5, 0.4], [1.3, 1.0, 0.8], cell);
    let start = filled(&heap, |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let (obstacle, mut body, mass) = block::<D>([0.1, 0.15, 0.15], [0.7, 0.8, 0.65], density);
    body.velocity[0] = 2.0;
    matter
        .set_bodies(&gpu, &[obstacle], std::slice::from_ref(&body))
        .expect("it makes sense");
    let now = |matter: &Matter<D>| {
        let moved = matter.read_bodies(&gpu).expect("read the bodies")[0];
        let (all, momentum, spin, _) = totals(cell, &[material], &read(&gpu, matter));
        let [a, b] = swing(&moved, &body, mass);
        (all, [a + momentum, b + spin], moved)
    };
    let (all, first, _) = now(&matter);
    let (mut worst, mut speeds) = (0.0_f64, vec![]);
    let mut off = [0.0; 2];
    for _ in 0..10 {
        run(&gpu, &mut matter, (0.03 / settings.time_step) as u32);
        let (_, sums, moved) = now(&matter);
        off = [0, 1].map(|i| (sums[i] - first[i]).length() / first[0].length());
        worst = worst.max(off[0]).max(off[1]);
        speeds.push(moved.velocity[0]);
    }
    println!(
        "{}D, {:.4} of the mass of the {:?}: momentum off by {:.1e} and {:.1e}, {worst:.1e} on the \
         way, speeds {speeds:.2?}",
        D::AXES,
        f64::from(mass) / all,
        material.law,
        off[0],
        off[1],
    );
    // On the way, what the grid didn't foresee waits for the next step.
    assert!(off[0] < 5.0e-4 && off[1] < 5.0e-4 && worst < 0.02);
    // It never gets thrown back faster than something elastic would do that.
    assert!(speeds.iter().all(|speed| speed.abs() <= 2.0));
}

#[test]
fn no_momentum_gets_lost_between_bodies_and_matter() {
    thread::scope(|scope| {
        for density in [1.0, 100.0, 10_000.0] {
            scope.spawn(move || thrown::<D2>(Material::SAND, density));
            scope.spawn(move || thrown::<D3>(Material::SAND, density));
        }
        for density in [10.0, 1000.0] {
            scope.spawn(move || thrown::<D2>(Material::JELLY, density));
            scope.spawn(move || thrown::<D3>(Material::JELLY, density));
        }
    });
}

/// Water around a block that is as deep in it as Archimedes says.
fn floats<D: Dim>(density: f32) {
    let gpu = gpu();
    let cell = 0.025;
    let mut settings = quiet::<D>(cell, [32, 24, 16], vec![WATER]);
    settings.gravity = D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 });
    let (half, deep) = ([0.2, 0.1, 0.1], 0.4);
    let centre = [0.4, deep + 0.1 - 0.2 * density / 1000.0, 0.2];
    let (obstacle, mut body, mass) = block::<D>(half, centre, density);
    body.pull[1] = -9.81;
    let start = filled(&piece::<D>([0.0; 3], [0.8, deep, 0.4], cell), |place| {
        obstacle.surface(place).1 > 0.0
    });
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let mut grains = read(&gpu, &matter);
    for grain in &mut grains {
        grain.memory = -1000.0 * 9.81 * (f64::from(deep) - grain.place.y) / 1.0e5;
    }
    matter.write(&gpu, &grains);
    matter
        .set_bodies(&gpu, &[obstacle], &[body])
        .expect("it makes sense");
    let (mut lift, mut height) = (0.0, 0.0);
    let rounds = 40;
    for round in 0..2 * rounds {
        run(&gpu, &mut matter, (0.0125 / settings.time_step) as u32);
        let moved = matter.read_bodies(&gpu).expect("read the bodies")[0];
        if round >= rounds {
            lift += moved.push.force.y / (mass * 9.81) / rounds as f32;
            height += (moved.centre[1] - centre[1]) / rounds as f32;
        }
    }
    println!(
        "{}D, density {density}: lift {lift:.3} of the weight, {:+.1} mm from where it should be",
        D::AXES,
        1000.0 * height
    );
    assert!((lift - 1.0).abs() < 0.1 && height.abs() < 0.3 * cell);
}

#[test]
fn light_and_heavy_blocks_float_where_archimedes_says() {
    thread::scope(|scope| {
        for density in [50.0, 500.0] {
            scope.spawn(move || floats::<D2>(density));
            scope.spawn(move || floats::<D3>(density));
        }
    });
}

/// A block falls on sand, with this many steps recorded at once.
fn fallen(at_once: u32, steps: u32) -> (Vec<u64>, Moved<D2>) {
    let gpu = gpu();
    let cell = 0.05;
    let mut settings = quiet::<D2>(cell, [24, 24, 1], vec![Material::SAND]);
    settings.gravity.y = -9.81;
    let bed = piece::<D2>([0.0; 3], [1.2, 0.4, 0.0], cell);
    let start = filled(&bed, |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let (mut obstacle, mut body, _) = block::<D2>([0.15, 0.1, 0.0], [0.6, 0.52, 0.0], 300.0);
    obstacle.turn = ferron_materials::glam::Quat::from_rotation_z(0.2);
    body.velocity.y = -1.0;
    body.pull.y = -9.81;
    matter
        .set_bodies(&gpu, &[obstacle], &[body])
        .expect("it makes sense");
    for _ in 0..steps / at_once {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        matter.encode(&gpu, &mut encoder, at_once);
        gpu.queue.submit(Some(encoder.finish()));
    }
    let places = read(&gpu, &matter);
    let bits = places.iter().map(|grain| grain.place.y.to_bits()).collect();
    let moved = matter.read_bodies(&gpu).expect("read the bodies")[0];
    (bits, moved)
}

#[test]
fn it_does_not_matter_how_many_steps_are_recorded_at_once() {
    let [(all, body), (parts, same)] = [120, 7].map(|at_once| fallen(at_once, 840));
    println!("{body:?}");
    assert_eq!(all, parts);
    assert_eq!(
        (body.centre, body.velocity, body.spin, body.turned),
        (same.centre, same.velocity, same.spin, same.turned)
    );
    // It lies flat on the sand now.
    assert!((body.turned.z + 0.2).abs() < 0.05 && (body.centre.y - 0.5).abs() < 0.03);
}

#[test]
fn a_body_that_nothing_can_stop_is_like_an_obstacle() {
    let gpu = gpu();
    let cell = 0.05;
    let settings = quiet::<D2>(cell, [32, 24, 1], vec![Material::SAND]);
    let heap = piece::<D2>([0.6, 0.3, 0.0], [1.2, 0.8, 0.0], cell);
    let start = filled(&heap, |_| true);
    let (mut obstacle, mut body, _) = block::<D2>([0.1, 0.15, 0.0], [0.4, 0.5, 0.0], 1.0);
    obstacle.velocity.x = 1.0;
    obstacle.spin.z = 1.5;
    (body.velocity, body.spin) = (obstacle.velocity, obstacle.spin);
    body.inverse_mass = D2::vec(|_| 0.0);
    body.inverse_inertia = Mat3::ZERO;
    let [(told, first), (free, second)] = [false, true].map(|free| {
        let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
        let bodies = std::slice::from_ref(&body);
        let bodies = if free { bodies } else { &[] };
        matter
            .set_bodies(&gpu, &[obstacle], bodies)
            .expect("it makes sense");
        run(&gpu, &mut matter, (0.3 / settings.time_step) as u32);
        let push = match matter.read_bodies(&gpu).expect("read the bodies")[..] {
            [moved] => moved.push,
            _ => matter.read_pushes(&gpu).expect("read the pushes").obstacles[0],
        };
        (read(&gpu, &matter), push)
    });
    let mut pairs = told.iter().zip(&free);
    let off = pairs.clone().map(|(a, b)| a.place.distance(b.place));
    let off = off.fold(0.0, f64::max);
    println!("off by {off:.1e}, pushes {first:?} and {second:?}");
    assert!(pairs.all(|(a, b)| a.place.distance(b.place) < 0.1 * f64::from(cell)));
    assert!(mean(&told, |grain| grain.velocity.x) > 0.3);
    assert!(first.force.distance(second.force) < 0.02 * first.force.length());
}

#[test]
fn bodies_that_make_no_sense_are_refused() {
    let gpu = gpu();
    let settings = quiet::<D2>(0.05, [16, 16, 1], vec![Material::SAND]);
    let heap = piece::<D2>([0.2, 0.2, 0.0], [0.4, 0.4, 0.0], 0.05);
    let start = filled(&heap, |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    assert!(matter.read_bodies(&gpu).expect("read none").is_empty());
    let (obstacle, body, _) = block::<D2>([0.1; 3], [0.6; 3], 1.0);
    let mut set = |change: &dyn Fn(&mut Body<D2>)| {
        let mut body = body.clone();
        change(&mut body);
        matter.set_bodies(&gpu, &[obstacle], &[body])
    };
    let bad = |result| matches!(result, Err(MatterError::Body(0)));
    assert!(bad(set(&|body| body.parts = 0..2)));
    assert!(bad(set(&|body| body.parts = 0..0)));
    assert!(bad(set(&|body| body.velocity.x = f32::NAN)));
    assert!(bad(set(&|body| body.inverse_mass.y = -1.0)));
    assert!(set(&|_| ()).is_ok());
}
