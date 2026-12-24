//! Obstacles, walls, and the forces on them.

use std::collections::BTreeMap;

use ferron_core::{D2, D3, Dim};
use ferron_materials::glam::{Quat, Vec3};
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

/// Every grain adds up its own volume. What goes wrong there would let the water sink, and its
/// grains pile up at the lowest place of the wall.
#[test]
fn water_in_a_tilted_bucket_keeps_its_room() {
    let gpu = gpu();
    let cell = 0.025;
    let mut settings = quiet::<D3>(cell, [24, 24, 24], vec![Material::WATER]);
    settings.gravity.y = -9.81;
    let middle = Vec3::splat(0.3);
    let turn = Quat::from_rotation_z(0.5);
    let shape = Shape::Cup {
        radius: 0.23,
        half_height: 0.23,
        wall: 0.05,
    };
    let bucket = Obstacle {
        turn,
        ..Obstacle::resting(shape, middle, Contact::SLIPPERY)
    };
    let within = |at: Vec3, gap: f32| {
        let at = turn.inverse() * (at - middle);
        libm::hypotf(at.x, at.z) < 0.18 - gap && at.y > gap - 0.18
    };
    let lump = piece::<D3>([0.0; 3], [0.6, 0.32, 0.6], cell);
    let start = filled(&lump, |at| within(at, 0.01));

    // How high the middle of as much water is if it lies still: the lowest places of the bucket.
    let mut fine = lump;
    (fine.spacing, fine.upper.y) = (0.006, 0.42);
    let mut heights: Vec<f32> = filled(&fine, |at| within(at, 0.0))
        .positions
        .iter()
        .map(|at| at.y)
        .collect();
    heights.sort_by(f32::total_cmp);
    let volume: f32 = start.volumes.iter().sum();
    heights.truncate((volume / (fine.spacing * fine.spacing * fine.spacing)) as usize);
    let still = f64::from(heights.iter().sum::<f32>()) / heights.len() as f64;
    let lowest = f64::from(heights[0]);

    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    matter.set_obstacles(&[bucket]).expect("it makes sense");
    run(&gpu, &mut matter, (3.0 / settings.time_step) as u32);
    let grains = read(&gpu, &matter);
    let mut cells = BTreeMap::new();
    for grain in &grains {
        let at = (grain.place / f64::from(cell)).floor().as_ivec3();
        *cells.entry(at.to_array()).or_insert(0) += 1;
    }
    let fullest = cells.into_values().max().expect("there are some");
    let speed = libm::sqrt(mean(&grains, |g| g.velocity.length_squared()));
    let share = (mean(&grains, |g| g.place.y) - lowest) / (still - lowest);
    println!(
        "{} grains: {share:.4} as high as they should be, still at {speed:.3} m/s, and {fullest} \
         in the fullest cell",
        start.len()
    );
    assert!((share - 1.0).abs() < 0.03 && speed < 0.06 && fullest < 30);
}

/// Something solid that is held under water is pushed up with the weight of the water in its place.
fn held_under_water<D: Dim>(shape: Shape<D>, volume: f32) -> f32 {
    let gpu = gpu();
    let cell = 0.025;
    let mut settings = quiet::<D>(cell, [24, 24, 24], vec![Material::WATER]);
    settings.gravity = D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 });
    // Somewhere between the nodes.
    let middle = Vec3::new(0.306, 0.236, 0.313);
    let obstacle = Obstacle::resting(shape, D::vec(|axis| middle[axis]), Contact::SLIPPERY);
    let deep = 0.45;
    let start = filled(&piece::<D>([0.0; 3], [0.6, deep, 0.6], cell), |at| {
        obstacle.surface(at).1 > 0.0
    });
    let mut matter = Matter::new(&gpu, &settings, &start).expect("it makes sense");
    let mut grains = read(&gpu, &matter);
    for grain in &mut grains {
        grain.memory = -1000.0 * 9.81 * (f64::from(deep) - grain.place.y) / 1.0e5;
    }
    matter.write(&gpu, &grains);
    matter.set_obstacles(&[obstacle]).expect("it makes sense");
    run(&gpu, &mut matter, (0.5 / settings.time_step) as u32);
    run(&gpu, &mut matter, (1.0 / settings.time_step) as u32);
    let push = matter.read_pushes(&gpu).expect("read the pushes").obstacles[0];
    let share = push.force.y / (1000.0 * 9.81 * volume);
    println!(
        "{}D {shape:?}: {share:.3} of the weight of the water, {:.3} sideways",
        D::AXES,
        push.force.x / push.force.y
    );
    share
}

#[test]
fn what_is_under_water_is_pushed_up_as_archimedes_says() {
    use std::f32::consts::PI;
    let radius = 0.1;
    for share in [
        held_under_water::<D2>(Shape::Ball { radius }, PI * 0.01),
        held_under_water::<D2>(
            Shape::Block {
                half: [0.1; 2].into(),
            },
            0.04,
        ),
        held_under_water::<D3>(Shape::Ball { radius }, PI * 0.004 / 3.0),
    ] {
        assert!((share - 1.0).abs() < 0.1);
    }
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

/// How far above the surface of a bed of sand a block is that the sand bears, in cells. The grains
/// are this part of a cell apart, which also decides where between the nodes the surface is.
fn lies_on_sand<D: Dim>(apart: f32) -> f32 {
    let gpu = gpu();
    let cell = 0.025;
    let mut settings = quiet::<D>(cell, [20, 14, 12], vec![Material::SAND]);
    settings.gravity = D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 });
    let mut lump = piece::<D>([0.0; 3], [0.5, 0.21, 0.3], cell);
    lump.spacing = apart * cell;
    let bed = filled(&lump, |_| true);
    let mut matter = Matter::new(&gpu, &settings, &bed).expect("it makes sense");
    run(&gpu, &mut matter, (0.2 / settings.time_step) as u32);
    let surface = 2.0 * mean(&read(&gpu, &matter), |g| g.place.y) as f32;

    // A block as heavy as water comes down slowly until the sand bears its weight.
    let half = [0.1, 0.05, 0.1];
    let mut block = Obstacle::<D>::resting(
        Shape::Block {
            half: D::vec(|axis| half[axis]),
        },
        D::vec(|axis| [0.25, surface + half[1] + 1.3 * cell, 0.15][axis]),
        Contact::Slide { friction: 0.5 },
    );
    block.velocity = D::vec(|axis| if axis == 1 { -0.05 } else { 0.0 });
    matter.set_obstacles(&[block]).expect("it makes sense");
    let volume: f32 = half[..D::AXES].iter().map(|half| 2.0 * half).product();
    loop {
        run(&gpu, &mut matter, (0.01 / settings.time_step) as u32);
        let above = (matter.obstacles()[0].place[1] - half[1] - surface) / cell;
        let push = matter.read_pushes(&gpu).expect("read the pushes").obstacles[0];
        if push.force.y > 1000.0 * 9.81 * volume || above < -2.0 {
            println!(
                "{}D: borne {above:.2} cells above a bed that is {:.2} cells high",
                D::AXES,
                surface / cell
            );
            return above;
        }
    }
}

#[test]
fn a_block_lies_on_sand_and_not_above_it() {
    // Sand bears it once it covers the last node that grains reach. If nodes felt it from as far
    // away as in water, these would all be above 1.2.
    for above in [
        lies_on_sand::<D2>(0.5),
        lies_on_sand::<D2>(0.49),
        lies_on_sand::<D2>(0.48),
        lies_on_sand::<D3>(0.5),
    ] {
        assert!((0.0..0.75).contains(&above), "{above}");
    }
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
