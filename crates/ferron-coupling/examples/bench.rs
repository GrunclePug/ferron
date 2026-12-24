//! How exact it is when bodies float and fly, and how long it takes.
//! `make coupling-bench` runs all of it, and `ARGS=balloons`, for example, only one part.
//! `--software` measures lavapipe instead of the graphics card.

use std::f32::consts::{FRAC_PI_3, PI};
use std::time::Instant;

use ferron_core::glam::Vec2;
use ferron_core::{D2, D3, Dim};
use ferron_coupling::{Sails, dim2, dim3};
use ferron_fluids::air::{Air, AirSettings, Side};
use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, Solid, Substance};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_grid::GridSettings;
use ferron_particles::{Bond, Particles, Springs, Start};

/// Milliseconds for each of `steps` calls. The first few don't count.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn time(steps: u32, mut step: impl FnMut()) -> f32 {
    for _ in 0..20 {
        step();
    }
    let start = Instant::now();
    for _ in 0..steps {
        step();
    }
    start.elapsed().as_secs_f32() * 1000.0 / steps as f32
}

/// A square metre of water 0.4 m deep, with a block of 24 cm by 12 cm in it, 240 steps a second.
struct Pool {
    world: dim2::bodies::rapier::prelude::PhysicsWorld,
    liquid: Liquid<D2>,
    floats: dim2::Floats,
    body: dim2::bodies::rapier::prelude::RigidBodyHandle,
    /// Where the middle of the block should be, says Archimedes.
    right: f32,
}

const BLOCK: Vec2 = Vec2::new(0.24, 0.12);

fn pool(gpu: &GpuContext, density: f32, spacing: f32, viscosity: f32) -> Pool {
    use dim2::bodies::rapier::prelude::*;
    use ferron_core::glam::Vec2;
    let (corner, size) = (Vec2::ZERO, Vec2::splat(1.0));
    let thick = Substance {
        viscosity,
        ..Substance::WATER
    };
    let mut settings = LiquidSettings::<D2>::new(corner, size, spacing, vec![thick]);
    let time = 1.0 / 240.0;
    let parts = libm::ceilf(time / settings.good_time_step(2.0));
    settings.time_step = time / parts;
    let place = Vec2::new(0.5, 0.4);
    let mut fill = Fill::default();
    // Half a spacing of room for the block.
    let room = (BLOCK + spacing) / 2.0;
    fill.shape(spacing, corner, Vec2::new(1.0, 0.4), |p: Vec2| {
        (p - place).abs().cmpgt(room).any().then_some(0)
    });
    let solids = [
        Solid::open_tank(corner, size, spacing),
        Solid::block(BLOCK, spacing).at(place),
    ];
    let liquid = Liquid::new(gpu, settings, &fill, &solids).expect("valid settings");
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = time;
    let (body, _) = world.insert(
        RigidBodyBuilder::dynamic().translation(Vector::new(place.x, place.y)),
        ColliderBuilder::cuboid(BLOCK.x / 2.0, BLOCK.y / 2.0).density(density),
    );
    let mut floats = dim2::Floats::new();
    floats.add(body, 1);
    let sunk = density / 1000.0 * BLOCK.y;
    let surface = fill.len() as f32 * spacing * spacing + BLOCK.x * sunk;
    Pool {
        world,
        liquid,
        floats,
        body,
        right: surface - sunk + BLOCK.y / 2.0,
    }
}

impl Pool {
    fn step(&mut self, gpu: &GpuContext) {
        self.floats
            .step(gpu, &mut self.world, &mut self.liquid)
            .expect("the step works");
    }
}

/// Where a block floats, on average over the last quarter of 3 s, and what it costs.
fn floating(gpu: &GpuContext) {
    println!("\nA block of 24 cm by 12 cm in 0.4 m of liquid, 2D, 1 cm between particles");
    println!("density  viscosity   height   Archimedes   ms a step   without the block");
    for (density, viscosity) in [
        (900.0, 0.001),
        (500.0, 0.001),
        (100.0, 0.001),
        (10.0, 0.001),
        (500.0, 1.0),
        (50.0, 1.0),
        (50.0, 100.0),
    ] {
        let mut pool = pool(gpu, density, 0.01, viscosity);
        let mut sum = 0.0;
        for i in 0..720 {
            pool.step(gpu);
            if i >= 540 {
                sum += pool.world.bodies[pool.body].translation().y;
            }
        }
        let with = time(60, || pool.step(gpu));
        pool.liquid
            .set_free(1, None)
            .expect("there is such a solid");
        let steps =
            libm::roundf(pool.world.integration_parameters.dt / pool.liquid.settings().time_step);
        let without = time(60, || {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            pool.liquid.encode(gpu, &mut encoder, steps as u32);
            gpu.queue.submit(Some(encoder.finish()));
            pool.liquid.read_loads(gpu).expect("the device works");
        });
        println!(
            "{density:>7} {viscosity:>10} {:>8.4} {:>12.4} {with:>11.2} {without:>19.2}",
            sum / 180.0,
            pool.right,
        );
    }
}

/// Still air in a box that wraps around, with cells and steps of size 1.
fn still<D: Dim>(gpu: &GpuContext, cells: u32) -> Air<D> {
    let mut settings = AirSettings::<D>::new(D::per_axis(|_| cells), 1.0, 1.0, 5e-4);
    settings.density = 1.0;
    Air::new(gpu, settings, 1, |_| (D::vec(|_| 0.0), 0.0)).expect("valid settings")
}

/// How fast a ball gets faster that is `ratio` times as dense as the air, in parts of what is
/// right for air that can't be squeezed and doesn't stick. It moves by a tenth of its radius.
fn balloon<D: Dim>(gpu: &GpuContext, radius: f32, ratio: f32) -> f32 {
    let cells = radius as u32 * if D::AXES == 2 { 12 } else { 7 };
    let mut air = still::<D>(gpu, cells);
    let middle = cells as f32 / 2.0 + 0.3;
    let along = if D::AXES == 2 { 1.0 } else { 0.5 };
    let right = |gravity: f32| gravity * (1.0 - ratio) / (ratio + along);
    // Sound crosses the ball often enough, and at the end it goes 0.05 cells a step.
    let steps = 4.0 * radius;
    let gravity = 0.05 / steps / right(1.0);
    let mut way = 0.0;
    let mut speeds = vec![];
    if D::AXES == 2 {
        use dim2::bodies::rapier::prelude::*;
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::new(0.0, -gravity);
        world.integration_parameters.dt = 1.0;
        let start = RigidBodyBuilder::dynamic().translation(Vector::splat(middle));
        let (body, _) = world.insert(start, ColliderBuilder::ball(radius).density(ratio));
        let mut flights = dim2::Flights::new();
        flights.add(&world, body).expect("a ball is fine");
        let air = (&mut air as &mut dyn std::any::Any)
            .downcast_mut()
            .expect("this is 2D");
        while speeds.len() < steps as usize {
            flights.step(gpu, &mut world, air).expect("the step works");
            speeds.push(world.bodies[body].linvel().y);
            way += speeds[speeds.len() - 1];
        }
    } else {
        use dim3::bodies::rapier::prelude::*;
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::new(0.0, -gravity, 0.0);
        world.integration_parameters.dt = 1.0;
        let start = RigidBodyBuilder::dynamic().translation(Vector::splat(middle));
        let (body, _) = world.insert(start, ColliderBuilder::ball(radius).density(ratio));
        let mut flights = dim3::Flights::new();
        flights.add(&world, body).expect("a ball is fine");
        let air = (&mut air as &mut dyn std::any::Any)
            .downcast_mut()
            .expect("this is 3D");
        while speeds.len() < steps as usize {
            flights.step(gpu, &mut world, air).expect("the step works");
            speeds.push(world.bodies[body].linvel().y);
            way += speeds[speeds.len() - 1];
        }
    }
    assert!(way < radius / 4.0);
    let half = speeds.len() / 2;
    let rate = (speeds[speeds.len() - 1] - speeds[half - 1]) / (speeds.len() - half) as f32;
    rate / right(gravity)
}

/// Balloons get faster as they should, the closer the finer the cells are.
fn balloons(gpu: &GpuContext) {
    println!("\nHow much faster a balloon gets, in parts of what is right without viscosity");
    println!("      density / air    8 cells   16 cells   32 cells to the middle");
    for ratio in [0.01, 0.1, 0.5] {
        print!("2D {ratio:>15}");
        for radius in [8.0, 16.0, 32.0] {
            print!(" {:>10.3}", balloon::<D2>(gpu, radius, ratio));
        }
        println!();
    }
    println!("                       6 cells   12 cells   24 cells to the middle");
    for ratio in [0.01, 0.1, 0.5] {
        print!("3D {ratio:>15}");
        for radius in [6.0, 12.0, 24.0] {
            print!(" {:>10.3}", balloon::<D3>(gpu, radius, ratio));
        }
        println!();
    }
}

/// Throw a box into still air, and look at how smoothly it slows down.
fn thrown(gpu: &GpuContext) {
    use dim2::bodies::rapier::prelude::*;
    println!("\nA box of 16 by 9 cells thrown into still air at 0.05 cells a step, 2D");
    println!("density / air    speed left    sum of all changes of speed / what was lost");
    for ratio in [0.001, 0.01, 0.1, 1.0, 10.0] {
        let mut air = still::<D2>(gpu, 96);
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::ZERO;
        world.integration_parameters.dt = 1.0;
        let start = RigidBodyBuilder::dynamic()
            .translation(Vector::new(30.0, 48.3))
            .linvel(Vector::new(0.05, 0.0))
            .angvel(0.002);
        let shape = ColliderBuilder::round_cuboid(6.0, 2.5, 2.0).density(ratio);
        let (body, _) = world.insert(start, shape);
        let mut flights = dim2::Flights::new();
        flights.add(&world, body).expect("a box is fine");
        let mut speeds = vec![0.05];
        for _ in 0..400 {
            flights
                .step(gpu, &mut world, &mut air)
                .expect("the step works");
            speeds.push(world.bodies[body].linvel().x);
        }
        let changes: f32 = speeds.windows(2).map(|p| (p[1] - p[0]).abs()).sum();
        println!(
            "{ratio:>13} {:>13.4} {:>46.3}",
            speeds[400] / 0.05,
            changes / (0.05 - speeds[400])
        );
    }
}

/// What it costs that the air finds the speed of a ball, for 20 steps in one go, and what it costs
/// to wait for the push after each step, as Rapier has to.
fn cost(gpu: &GpuContext) {
    use ferron_core::glam::{Mat3, Vec3};
    use ferron_fluids::air::{Form, Free, Motion, Shape};
    fn check<D: Dim>(gpu: &GpuContext, cells: u32) {
        let mut air = still::<D>(gpu, cells);
        let (middle, radius) = (cells as f32 / 2.0, cells as f32 / 8.0);
        let mut ms = [0.0; 2];
        for (free, ms) in [false, true].into_iter().zip(&mut ms) {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let volume = if D::AXES == 2 {
                PI * radius * radius
            } else {
                4.0 * FRAC_PI_3 * radius * radius * radius
            };
            let light = Free {
                inverse_mass: D::vec(|_| 10.0 / volume),
                inverse_inertia: Mat3::IDENTITY * (25.0 / volume / radius / radius),
                pull: D::vec(|_| 0.0),
                twist: Vec3::ZERO,
            };
            air.set_free(gpu, &mut encoder, &[free.then_some(light)]);
            let motion = Motion {
                velocity: D::vec(|_| 0.01),
                centre: D::vec(|_| middle),
                spin: [0.0; 3],
            };
            air.set_motions(gpu, &mut encoder, &[motion]);
            let ball = Shape {
                form: Form::Ball { radius },
                place: motion.centre,
                turn: [0.0, 0.0, 0.0, 1.0],
                body: 0,
            };
            air.set_shapes(gpu, &mut encoder, &[ball]);
            gpu.queue.submit(Some(encoder.finish()));
            *ms = time(100, || {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                air.encode(&mut encoder, 20);
                gpu.queue.submit(Some(encoder.finish()));
                gpu.wait_idle().expect("the GPU finishes");
            }) / 20.0;
        }
        let waiting = time(500, || {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            air.encode(&mut encoder, 1);
            gpu.queue.submit(Some(encoder.finish()));
            air.read_forces(gpu).expect("the GPU finishes");
        });
        println!(
            "{}D {cells:>5} {:>18.3} {:>18.3} {waiting:>22.3}",
            D::AXES,
            ms[0],
            ms[1]
        );
    }
    println!(
        "\nMilliseconds for a step of the air with a ball in it, an eighth of the box in radius"
    );
    println!("  cells an axis    program moves it    air moves it    and we read the push");
    check::<D2>(gpu, 256);
    check::<D2>(gpu, 1024);
    check::<D3>(gpu, 64);
    check::<D3>(gpu, 128);
}

/// A ball falls on dry grains in a beaker, `cells` cells wide. Returns how deep its lowest point is
/// under the surface in the end. `grains` are their bulk density, angle of repose and friction.
fn crater(gpu: &GpuContext, ball: [f32; 2], drop: f32, grains: [f32; 3], cells: f32) -> f32 {
    use dim3::bodies::rapier::prelude::*;
    use ferron_materials::{Contact, Law, Material, Matter, MatterSettings, Piece, Start};
    let ([size, density], [bulk, slope, friction]) = (ball, grains);
    let cell = size / cells;
    let materials = vec![Material {
        density: bulk,
        law: Law::Sand {
            stiffness: 4.0e5,
            squeeze: 0.3,
            friction,
            cohesion: 0.0,
        },
    }];
    // Five balls wide and three deep.
    let blocks = |sizes: f32| (sizes * cells / 4.0).ceil() as u32 * 4;
    let count = [blocks(5.0), blocks(5.5), blocks(5.0)];
    let deep = (3.0 * cells).round() * cell;
    let time = 1.0 / 2000.0;
    let longest = MatterSettings::<D3>::longest_time_step(&materials, cell);
    let settings = MatterSettings::<D3> {
        lower: [0.0; 3].into(),
        cell,
        cells: count,
        walls: [Some(
            [Contact::Slide {
                friction: libm::tanf(slope),
            }; 2],
        ); 3],
        gravity: [0.0, -9.81, 0.0].into(),
        time_step: time / (time / longest).ceil(),
        materials,
    };
    let across = [count[0] as f32 * cell, deep, count[2] as f32 * cell];
    let piece = Piece {
        material: 0,
        lower: [0.0; 3].into(),
        upper: across.into(),
        spacing: 0.5 * cell,
        velocity: [0.0; 3].into(),
        jitter: 0.5,
    };
    let mut start = Start::default();
    start.fill(&piece, &mut ferron_core::Rng::new(1, 0), |_| true);
    let mut sand = Matter::<D3>::new(gpu, &settings, &start).expect("valid settings");
    // The grains settle first.
    for _ in 0..20 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        sand.encode(gpu, &mut encoder, 100);
        gpu.queue.submit(Some(encoder.finish()));
    }
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = time;
    let above = deep + 0.5 * size;
    let speed = libm::sqrtf(2.0 * 9.81 * drop);
    let start = RigidBodyBuilder::dynamic()
        .translation(Vector::new(0.5 * across[0], above, 0.5 * across[2]))
        .linvel(Vector::new(0.0, -speed, 0.0));
    let shape = ColliderBuilder::ball(0.5 * size)
        .density(density)
        .friction(0.3);
    let (ball, _) = world.insert(start, shape);
    let mut treads = dim3::Treads::new();
    treads.add(&world, ball).expect("a ball is fine");
    for _ in 0..250 {
        treads
            .step(gpu, &mut world, &mut sand)
            .expect("the step works");
    }
    above - world.bodies[ball].translation().y
}

/// Balls that fall on glass beads and on sand, as Uehara, Ambroso, Ojha and Durian dropped them.
fn craters(gpu: &GpuContext) {
    println!(
        "\nHow deep a ball ends in grains, in mm, and what experiments say. The friction is the one"
    );
    println!(
        "that rests on the measured slope, and in the last column but one it is the slope itself"
    );
    println!(
        "grains   ball (cm)  density   fell (cm)   8 cells   12 cells   16 cells   16, slope   measured"
    );
    // Their bulk densities and angles of repose.
    let beads = [1510.0, 24.0_f32.to_radians()];
    let sand = [1590.0, 38.0_f32.to_radians()];
    for (name, grains, size, density, drop) in [
        ("beads", beads, 0.0254, 260.0, 0.3),
        ("beads", beads, 0.0254, 1100.0, 0.03),
        ("beads", beads, 0.0254, 1100.0, 0.1),
        ("beads", beads, 0.0254, 1100.0, 0.3),
        ("beads", beads, 0.0254, 1100.0, 1.0),
        ("beads", beads, 0.0382, 1200.0, 0.3),
        ("beads", beads, 0.0127, 3900.0, 0.1),
        ("sand", sand, 0.0254, 1100.0, 0.1),
        ("sand", sand, 0.0254, 1100.0, 1.0),
    ] {
        let [bulk, slope] = grains;
        // Such grains rest on slopes up to the one whose tangent is the sine of their friction.
        let friction = libm::asinf(libm::tanf(slope));
        let depths = [
            (8.0, friction),
            (12.0, friction),
            (16.0, friction),
            (16.0, slope),
        ]
        .map(|(cells, friction)| {
            let grains = [bulk, slope, friction];
            crater(gpu, [size, density], drop, grains, cells)
        });
        // The whole way that it falls counts, so the depth is on both sides.
        let factor =
            0.14 * libm::sqrtf(density / bulk) / libm::tanf(slope) * libm::powf(size, 2.0 / 3.0);
        let mut depth = 0.0;
        for _ in 0..50 {
            depth = factor * libm::cbrtf(drop + depth);
        }
        println!(
            "{name:<7} {:>9.2} {density:>9} {:>11.0} {:>9.1} {:>10.1} {:>10.1} {:>11.1} {:>10.1}",
            100.0 * size,
            100.0 * drop,
            1000.0 * depths[0],
            1000.0 * depths[1],
            1000.0 * depths[2],
            1000.0 * depths[3],
            1000.0 * depth,
        );
    }
}

/// How often and how far the free end of a flag goes up and down.
struct Swing {
    low: f32,
    high: f32,
    period: f32,
}

impl Swing {
    /// From how high it was every `apart`, in the last third of the time.
    fn of(heights: &[f32], apart: f32) -> Self {
        let late = &heights[heights.len() * 2 / 3..];
        let ups: Vec<f32> = late
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0] < 0.0 && pair[1] >= 0.0)
            .map(|(i, pair)| i as f32 - pair[0] / (pair[1] - pair[0]))
            .collect();
        let swings = ups.len().saturating_sub(1).max(1) as f32;
        let long = ups.last().unwrap_or(&0.0) - ups.first().unwrap_or(&0.0);
        Self {
            low: late.iter().copied().fold(0.0, f32::min),
            high: late.iter().copied().fold(0.0, f32::max),
            period: long / swings * apart,
        }
    }
}

/// What a flag is made of, by the density and the speed of the air and its own length.
struct Flag {
    mass: f32,
    gravity: f32,
    bending: f32,
    stretching: f32,
}

/// How the end of a flag swings, in lengths of the flag and the time that the wind needs for one.
/// It has `cells` cells from end to end, and is a square in 3D. The wind blows for `times` of
/// those times.
fn flag<D: Dim>(gpu: &GpuContext, made: &Flag, cells: u32, room: [u32; 3], times: f32) -> Swing {
    let (length, speed) = (cells as f32, 0.04);
    let wind = D::vec(|axis| if axis == 0 { speed } else { 0.0 });
    // The Reynolds number is 200.
    let viscosity = speed * length / 200.0;
    let size = D::per_axis(|axis| room[axis] * cells);
    let mut settings = AirSettings::<D>::new(size, 1.0, 1.0, viscosity);
    settings.sides = D::per_axis(|axis| match axis {
        0 => [
            Side::Wind {
                velocity: wind,
                duct: false,
            },
            Side::Open,
        ],
        1 => [Side::Slip; 2],
        _ => [Side::Wrap; 2],
    });
    settings.outside_push = true;
    let mut air = Air::new(gpu, settings, 0, |_| (wind, 0.0)).expect("valid settings");

    let spacing = 0.5;
    let parts = 2 * cells;
    let rows = if D::AXES == 2 { 0 } else { parts };
    let number = |along: u32, row: u32| row * (parts + 1) + along;
    let middle = room[1] as f32 / 2.0 * length + 0.2;
    let across = (room[2] as f32 - 1.0) / 2.0 * length;
    let (up, ahead) = libm::sincosf(0.1 * PI);
    let mut start = Start::<D>::default();
    // Air in a cell weighs 1. An edge has half of what is around it.
    let part = made.mass * length * libm::powf(spacing, D::AXES as f32 - 1.0);
    for row in 0..=rows {
        for along in 0..=parts {
            let way = along as f32 * spacing;
            let place = [
                2.0 * length + way * ahead,
                middle + way * up,
                across + row as f32 * spacing,
            ];
            start.positions.push(D::vec(|axis| place[axis]));
            start.velocities.push(D::vec(|_| 0.0));
            start.species.push(0);
            let end = if along == parts { 0.5 } else { 1.0 };
            let side = if rows > 0 && (row == 0 || row == rows) {
                0.5
            } else {
                1.0
            };
            start.masses.push(match along {
                0 => f32::INFINITY,
                _ => part * end * side,
            });
        }
    }
    let stiffness =
        made.stretching * speed * speed * length * if rows == 0 { 1.0 / spacing } else { 1.0 };
    let mut tie = |a: (u32, u32), b: (u32, u32), stiffness: f32, long: f32| {
        if a.0.max(b.0) <= parts && a.1.max(b.1) <= rows {
            start.bonds.push(Bond {
                ends: [number(a.0, a.1), number(b.0, b.1)],
                length: long * spacing,
                stiffness,
            });
        }
    };
    for row in 0..=rows {
        for along in 0..=parts {
            tie((along, row), (along + 1, row), stiffness, 1.0);
            tie((along, row), (along, row + 1), stiffness, 1.0);
            let slant = std::f32::consts::SQRT_2;
            tie((along, row), (along + 1, row + 1), 0.3 * stiffness, slant);
            tie((along + 1, row), (along, row + 1), 0.3 * stiffness, slant);
        }
    }
    let width = if rows == 0 { 1.0 } else { spacing };
    let bending = made.bending * speed * speed * length * length * length * width;
    for row in 0..=rows {
        let line: Vec<u32> = (0..=parts).map(|along| number(along, row)).collect();
        start = start.stiffened(&line, spacing, bending);
    }
    if rows > 0 {
        for along in 0..=parts {
            let line: Vec<u32> = (0..=rows).map(|row| number(along, row)).collect();
            start = start.stiffened(&line, spacing, bending);
        }
    }

    let mut rules = Springs::<D> {
        grid: GridSettings {
            lower: D::vec(|_| 0.0),
            size: D::vec(|axis| size[axis] as f32),
            wrap: D::per_axis(|_| false),
            radius: length / 4.0,
        },
        stiffness: 1.0,
        contact: 0.0,
        damping: 0.0,
        stretch: f32::INFINITY,
        gravity: D::vec(|axis| match axis {
            0 => made.gravity * speed * speed / length,
            _ => 0.0,
        }),
        half_life: f32::INFINITY,
        pull: None,
        time_step: 1.0,
    };
    rules.time_step = 1.0 / libm::ceilf(1.5 / rules.longest_time_step(&start));
    let mut cloth = Particles::new(gpu, rules, &start).expect("the flag is fine");
    let mut sails = Sails::new(gpu, &cloth, &start.masses, &air).expect("they fit");

    let every = 40;
    let unit = length / speed;
    let count = start.positions.len();
    let mut heights = vec![];
    for _ in 0..(times * unit) as u32 / every {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        sails
            .encode(gpu, &mut encoder, &mut cloth, &mut air, every)
            .expect("they fit");
        gpu.queue.submit(Some(encoder.finish()));
        let places: Vec<D::Vec> =
            read_buffer(gpu, cloth.positions(), count).expect("the device works");
        let labels: Vec<u32> = read_buffer(gpu, cloth.labels(), count).expect("the device works");
        let end = labels
            .iter()
            .position(|label| label >> 8 == number(parts, rows / 2));
        heights.push((places[end.expect("it is there")][1] - middle) / length);
    }
    Swing::of(&heights, every as f32 / unit)
}

/// Flags in the wind: one that hangs and is as wide as one likes, after Huang, Shin and Sung (2007),
/// and a square one without gravity, after Huang and Sung (2010).
fn flags(gpu: &GpuContext) {
    println!("\nHow a flag swings at a Reynolds number of 200, by its length and the wind");
    println!("cells from end to end    lowest    highest    period");
    let show = |cells: u32, swing: Swing| {
        let Swing { low, high, period } = swing;
        println!("{cells:>21} {low:>9.3} {high:>10.3} {period:>9.3}");
    };
    let hanging = Flag {
        mass: 1.5,
        gravity: 0.5,
        bending: 0.0015,
        stretching: 500.0,
    };
    for cells in [20, 40, 80] {
        show(cells, flag::<D2>(gpu, &hanging, cells, [9, 6, 1], 45.0));
    }
    println!(
        "{:>21} {:>9} {:>10} {:>9}",
        "published", "-0.38", "0.38", "3.1-3.2"
    );
    let square = Flag {
        mass: 1.0,
        gravity: 0.0,
        bending: 0.0001,
        stretching: 100.0,
    };
    for cells in [16, 24, 32] {
        show(cells, flag::<D3>(gpu, &square, cells, [6, 4, 2], 30.0));
    }
    println!(
        "{:>21} {:>9} {:>10} {:>9}",
        "published", "-0.39", "0.39", "3.8"
    );
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let has = |name: &str| words.iter().any(|word| word == name);
    let all = !words.iter().any(|word| !word.starts_with("--"));
    let gpu = GpuContext::new_headless(has("--software")).expect("there is a GPU");
    println!(
        "{} ({})",
        gpu.adapter_info.name, gpu.adapter_info.driver_info
    );
    if all || has("floating") {
        floating(&gpu);
    }
    if all || has("balloons") {
        balloons(&gpu);
    }
    if all || has("thrown") {
        thrown(&gpu);
    }
    if all || has("craters") {
        craters(&gpu);
    }
    if all || has("flags") {
        flags(&gpu);
    }
    if all || has("cost") {
        cost(&gpu);
    }
}
