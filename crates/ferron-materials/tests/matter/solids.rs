//! Obstacles, walls, and the forces on them.

use ferron_core::{D2, D3, Dim};
use ferron_materials::glam::Vec3;
use ferron_materials::{Contact, Law, Material, Matter, Obstacle, Shape};

use crate::common::gpu;
use crate::experiments::{filled, mean, piece, quiet, read, run};

/// Water comes to rest in a box. The floor bears its weight and the sides its pressure.
fn water_at_rest<D: Dim>() {
    let gpu = gpu();
    let cell = 0.025;
    let water = Material {
        density: 1000.0,
        law: Law::Liquid {
            stiffness: 1.0e5,
            viscosity: 1.0,
        },
    };
    let mut settings = quiet::<D>(cell, [16, 16, 8], vec![water]);
    settings.gravity = D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 });
    let deep = 0.3_f32;
    let start = filled(&piece::<D>([0.0; 3], [0.4, deep, 0.2], cell), |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    // Pressed together as it is at rest, or it would bounce for a long time.
    let mut grains = read(&gpu, &matter);
    for grain in &mut grains {
        grain.memory = -1000.0 * 9.81 * (f64::from(deep) - grain.place.y) / 1.0e5;
    }
    matter.write(&gpu, &grains);
    run(&gpu, &mut matter, (1.0 / settings.time_step) as u32);
    let (mut floor, mut side) = (0.0, 0.0);
    for _ in 0..20 {
        run(&gpu, &mut matter, 20);
        let pushes = matter.read_pushes(&gpu).expect("read the pushes");
        floor -= f64::from(pushes.walls[1][0].y) / 20.0;
        side += f64::from(pushes.walls[0][1].x) / 20.0;
    }
    let grains = read(&gpu, &matter);
    let depth = if D::AXES == 3 { 0.2 } else { 1.0 };
    let weight = 1000.0 * 9.81 * 0.4 * 0.3 * depth;
    let against = 0.5 * 1000.0 * 9.81 * 0.3 * 0.3 * depth;
    let speed = libm::sqrt(mean(&grains, |g| g.velocity.length_squared()));
    let height = 2.0 * mean(&grains, |g| g.place.y);
    // A pressure wave is 10 m/s fast, so a little shimmer is a small part of the pressure.
    // How far the water is pressed together by its own weight.
    let sinks = 9.81 * 1000.0 * 0.3 * 0.3 / 3.0 / 1.0e5 * 2.0;
    println!(
        "{}D: floor {:.4} of the weight, side {:.4} of the pressure, {:.4} of the depth, still \
         moving at {speed:.1e} m/s",
        D::AXES,
        floor / weight,
        side / against,
        height / (0.3 - sinks)
    );
    assert!((floor / weight - 1.0).abs() < 0.01);
    assert!((side / against - 1.0).abs() < 0.1);
    assert!((height / (0.3 - sinks) - 1.0).abs() < 0.03 && speed < 0.05);
}

#[test]
fn water_presses_with_its_weight_in_2d() {
    water_at_rest::<D2>();
}

#[test]
fn water_presses_with_its_weight_in_3d() {
    water_at_rest::<D3>();
}

#[test]
fn an_obstacle_feels_the_weight_and_the_torque() {
    let gpu = gpu();
    let cell = 0.025;
    let jelly = Material::JELLY;
    let mut settings = quiet::<D3>(cell, [32, 24, 16], vec![jelly]);
    settings.gravity.y = -9.81;
    // A block of jelly on one end of a table.
    let block = piece::<D3>([0.5, 0.25, 0.1], [0.7, 0.4, 0.3], cell);
    let start = filled(&block, |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let table = Obstacle::resting(
        Shape::Block {
            half: [0.35, 0.05, 0.2].into(),
        },
        [0.4, 0.2, 0.2].into(),
        Contact::Slide { friction: 0.5 },
    );
    matter.set_obstacles(&[table]).expect("it makes sense");
    run(&gpu, &mut matter, (0.5 / settings.time_step) as u32);
    let mut force = Vec3::ZERO;
    let mut torque = Vec3::ZERO;
    let rounds = 40;
    for _ in 0..rounds {
        run(&gpu, &mut matter, (0.02 / settings.time_step) as u32);
        let push = matter.read_pushes(&gpu).expect("read the pushes").obstacles[0];
        force += push.force / rounds as f32;
        torque += push.torque / rounds as f32;
    }
    let weight = 1000.0 * 9.81 * 0.2 * 0.15 * 0.2;
    println!("force {force}, torque {torque}, weight {weight}");
    assert!((force.y / -weight - 1.0).abs() < 0.02);
    assert!(force.x.abs() < 0.02 * weight && force.z.abs() < 0.02 * weight);
    // Its middle is 0.2 m beside that of the table.
    assert!((torque.z / (-0.2 * weight) - 1.0).abs() < 0.03);
}

#[test]
fn a_moving_wall_pushes_matter_along() {
    let gpu = gpu();
    let cell = 0.025;
    let settings = quiet::<D2>(cell, [40, 16, 1], vec![Material::SAND]);
    let heap = piece::<D2>([0.3, 0.05, 0.0], [0.5, 0.25, 0.0], cell);
    let start = filled(&heap, |_| true);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let mut blade = Obstacle::<D2>::resting(
        Shape::Block {
            half: [0.05, 0.2].into(),
        },
        [0.2, 0.2].into(),
        Contact::SLIPPERY,
    );
    blade.velocity.x = 0.5;
    matter.set_obstacles(&[blade]).expect("it makes sense");
    run(&gpu, &mut matter, (0.6 / settings.time_step) as u32);
    let side = matter.obstacles()[0].place.x + 0.05;
    assert!((side - 0.55).abs() < 1.0e-3);
    let grains = read(&gpu, &matter);
    let last = grains
        .iter()
        .map(|g| g.place.x)
        .fold(f64::INFINITY, f64::min);
    let speed = mean(&grains, |g| g.velocity.x);
    println!("the blade is at {side:.3}, the last grain at {last:.3}, sand at {speed:.3} m/s");
    assert!(last > f64::from(side) - 0.5 * f64::from(cell));
    assert!((speed - 0.5).abs() < 0.03);
}

#[test]
fn sand_runs_through_an_hourglass_and_none_gets_out() {
    let gpu = gpu();
    let cell = 0.0125;
    let mut settings = quiet::<D2>(cell, [48, 80, 1], vec![Material::SAND]);
    settings.gravity.y = -9.81;
    let glass = Obstacle::resting(
        Shape::Hourglass {
            radius: 0.2,
            neck: 0.035,
            half_height: 0.4,
            slope: 1.2,
            wall: 0.05,
        },
        [0.3, 0.5].into(),
        Contact::Slide { friction: 0.2 },
    );
    let sand = piece::<D2>([0.1, 0.65, 0.0], [0.5, 0.85, 0.0], cell);
    let start = filled(&sand, |place| glass.surface(place).1 > 0.0);
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    matter.set_obstacles(&[glass]).expect("it makes sense");
    let below = |matter: &Matter<D2>| {
        let grains = read(&gpu, matter);
        let deepest = grains
            .iter()
            .map(|g| f64::from(glass.surface([g.place.x as f32, g.place.y as f32].into()).1))
            .fold(0.0, f64::min);
        assert!(
            deepest > -f64::from(cell),
            "a grain is {deepest} deep in the glass"
        );
        mean(&grains, |g| f64::from(u8::from(g.place.y < 0.5)))
    };
    let mut parts = vec![];
    for _ in 0..4 {
        run(&gpu, &mut matter, (0.25 / settings.time_step) as u32);
        parts.push(below(&matter));
    }
    println!("below the neck after every quarter of a second: {parts:.3?}");
    assert!(parts[0] > 0.01 && parts[3] > 0.3);
    // It runs steadily, however much is still above.
    let [first, second] = [parts[2] - parts[1], parts[3] - parts[2]];
    assert!((first / second - 1.0).abs() < 0.35);
}
