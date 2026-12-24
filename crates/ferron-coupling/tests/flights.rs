//! Bodies in the air: balloons that rise, and what the air gets from things that fly through it.

#![cfg(all(feature = "dim2", feature = "dim3", feature = "air"))]

use ferron_core::{D2, D3, Dim};
use ferron_coupling::{dim2, dim3};
use ferron_fluids::air::{Air, AirSettings, Side};
use ferron_gpu::{GpuContext, read_buffer};

const CELL: f32 = 0.01;
const TIME_STEP: f32 = 5e-4;
const DENSITY: f32 = 1.2;

fn device() -> GpuContext {
    let hardware = std::env::var_os("FERRON_HARDWARE").is_some();
    GpuContext::new_headless(!hardware).expect("there is such a device")
}

/// A box of still air that wraps around, with room for four bodies.
fn still<D: Dim>(gpu: &GpuContext, cells: u32) -> Air<D> {
    let viscosity = 5e-4 * CELL * CELL / TIME_STEP;
    let mut settings = AirSettings::<D>::new(D::per_axis(|_| cells), CELL, TIME_STEP, viscosity);
    settings.density = DENSITY;
    settings.sides = D::per_axis(|_| [Side::Wrap; 2]);
    Air::new(gpu, settings, 4, |_| (D::vec(|_| 0.0), 0.0)).expect("valid settings")
}

/// All of the momentum in the air, for a depth of 1 in 2D.
fn momentum<D: Dim>(gpu: &GpuContext, air: &Air<D>) -> D::DVec {
    let flow = air.read_flow(gpu).expect("the device works");
    let solids: Vec<u32> = read_buffer(gpu, air.solids(), flow.len()).expect("the device works");
    let cell = (0..D::AXES).fold(f64::from(DENSITY), |all, _| all * f64::from(CELL));
    let speed = f64::from(CELL / TIME_STEP);
    let sound = speed * speed / 3.0;
    let mut sum = D::dvec(|_| 0.0);
    for ((velocity, pressure), solid) in flow.iter().zip(&solids) {
        if *solid as i16 > 0 {
            let denser = 1.0 + f64::from(*pressure) / f64::from(DENSITY) / sound;
            sum += D::dvec(|axis| f64::from(velocity[axis]) * denser * cell);
        }
    }
    sum
}

/// A ball that is lighter than air can't rise faster than the air makes room for it. That is
/// like an additional mass: half of the air in its place, or in 2D all of it.
fn expected(ratio: f32, along: f32) -> f32 {
    9.81 * (1.0 - ratio) / (ratio + along)
}

/// How much of that a balloon reaches. Air that sticks to it makes it slower, by more the coarser
/// the cells are. `make coupling-bench ARGS=balloons` shows how that goes away with finer ones.
fn check_balloon(axes: usize, ratio: f32, speeds: &[f32], along: f32) {
    let half = speeds.len() / 2;
    let time = (speeds.len() - half) as f32 * TIME_STEP;
    let rate = (speeds[speeds.len() - 1] - speeds[half - 1]) / time;
    let part = rate / expected(ratio, along);
    println!("{axes}D, {ratio} as dense as air: gets faster by {rate:.2} m/s², {part:.2} of ideal");
    assert!((0.6..1.0).contains(&part));
    // It hardly ever gets slower, or shakes. Cells that get covered or free push it a little.
    let top = speeds[speeds.len() - 1];
    assert!(speeds.windows(2).all(|pair| pair[1] > pair[0] - 0.08 * top));
}

#[test]
fn a_balloon_rises_on_a_plane() {
    use dim2::bodies::rapier::prelude::*;
    let gpu = device();
    for ratio in [0.02, 0.5] {
        let mut air = still::<D2>(&gpu, 64);
        let mut world = PhysicsWorld::new();
        world.integration_parameters.dt = TIME_STEP;
        let start = RigidBodyBuilder::dynamic().translation(Vector::new(0.323, 0.3));
        let ball = ColliderBuilder::ball(0.08).density(DENSITY * ratio);
        let (body, _) = world.insert(start, ball);
        let mut flights = dim2::Flights::new();
        flights.add(&world, body).expect("a ball is fine");
        let mut speeds = vec![];
        for _ in 0..120 {
            flights
                .step(&gpu, &mut world, &mut air)
                .expect("the step works");
            speeds.push(world.bodies[body].linvel().y);
        }
        check_balloon(2, ratio, &speeds, 1.0);
    }
}

#[test]
fn a_balloon_rises_in_space() {
    use dim3::bodies::rapier::prelude::*;
    let gpu = device();
    let mut air = still::<D3>(&gpu, 28);
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = TIME_STEP;
    let start = RigidBodyBuilder::dynamic().translation(Vector::new(0.14, 0.12, 0.141));
    let ball = ColliderBuilder::ball(0.06).density(DENSITY * 0.1);
    let (body, _) = world.insert(start, ball);
    let mut flights = dim3::Flights::new();
    flights.add(&world, body).expect("a ball is fine");
    let mut speeds = vec![];
    for _ in 0..40 {
        flights
            .step(&gpu, &mut world, &mut air)
            .expect("the step works");
        speeds.push(world.bodies[body].linvel().y);
    }
    check_balloon(3, 0.1, &speeds, 0.5);
}

/// Bodies that hit each other in the air. One is made of several parts, one is very light, and one
/// is turned by the program.
#[test]
fn bumps_keep_the_momentum() {
    use dim2::bodies::Totals;
    use dim2::bodies::rapier::prelude::*;
    let gpu = device();
    let mut air = still::<D2>(&gpu, 72);
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    world.integration_parameters.dt = TIME_STEP;
    let mut flights = dim2::Flights::new();
    let (bar, _) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.2, 0.36))
            .linvel(Vector::new(1.0, 0.0)),
        ColliderBuilder::cuboid(0.06, 0.03).density(5.0 * DENSITY),
    );
    let rod = SharedShape::capsule_y(0.04, 0.02);
    let ends = [
        (Pose::from_translation(Vector::new(0.0, 0.05)), rod.clone()),
        (
            Pose::new(Vector::new(0.03, -0.03), 1.2),
            SharedShape::round_cuboid(0.03, 0.015, 0.005),
        ),
    ];
    let (light, _) = world.insert(
        RigidBodyBuilder::dynamic().translation(Vector::new(0.36, 0.38)),
        ColliderBuilder::compound(ends.to_vec()).density(0.05 * DENSITY),
    );
    let (ball, _) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.55, 0.36))
            .linvel(Vector::new(-0.8, 0.1)),
        ColliderBuilder::ball(0.05).density(2.0 * DENSITY),
    );
    for (number, body) in [bar, light, ball].into_iter().enumerate() {
        assert_eq!(
            flights.add(&world, body).expect("the shapes are fine"),
            number
        );
    }
    let before = Totals::of(&world).momentum;
    let mut touched = 0;
    for _ in 0..400 {
        flights
            .step(&gpu, &mut world, &mut air)
            .expect("the step works");
        touched += usize::from(
            world
                .narrow_phase
                .contact_pairs()
                .any(|pair| pair.has_any_active_contact()),
        );
    }
    let bodies = Totals::of(&world).momentum;
    let air = momentum(&gpu, &air);
    let off = [
        f64::from(bodies.x - before.x) + air.x,
        f64::from(bodies.y - before.y) + air.y,
    ];
    let size = f64::from(before.length());
    println!(
        "the bodies had {before:?} and have {bodies:?}, the air has {air:?}: off by {:.1e} and \
         {:.1e} of all, {touched} steps with a bump",
        off[0] / size,
        off[1] / size
    );
    assert!(touched > 0);
    // Some is always on its way between air and bodies, more so while they squeeze air.
    assert!(off.iter().all(|off| off.abs() < 0.004 * size));
}

/// The air has to know that the ceiling holds the balloon. Otherwise it would let it go up a little
/// in every step.
#[test]
fn a_balloon_stays_under_the_ceiling() {
    use dim2::bodies::rapier::prelude::*;
    let gpu = device();
    let mut air = still::<D2>(&gpu, 48);
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = 2.0 * TIME_STEP;
    world.insert(
        RigidBodyBuilder::fixed().translation(Vector::new(0.24, 0.4)),
        ColliderBuilder::cuboid(0.3, 0.02),
    );
    let (body, _) = world.insert(
        RigidBodyBuilder::dynamic().translation(Vector::new(0.24, 0.32)),
        ColliderBuilder::cuboid(0.08, 0.06).density(0.1 * DENSITY),
    );
    let mut flights = dim2::Flights::new();
    flights.add(&world, body).expect("a box is fine");
    let mut fastest = 0.0_f32;
    for i in 0..150 {
        flights
            .step(&gpu, &mut world, &mut air)
            .expect("the step works");
        if i >= 100 {
            fastest = fastest.max(world.bodies[body].linvel().length());
        }
    }
    let load = flights.loads()[0];
    let lift = 0.9 * DENSITY * 9.81 * 0.16 * 0.12;
    println!(
        "moves with up to {fastest:.1e} m/s, the air pushes with {:.3} of the lift",
        load.force.y / lift
    );
    assert!(fastest < 2e-3);
    assert!(load.force.y.abs() < 0.02 * lift);
}

#[test]
fn what_the_air_cannot_take_is_an_error() {
    use dim2::bodies::rapier::prelude::*;
    use dim2::{FlightError, Flights};
    let gpu = device();
    let mut air = still::<D2>(&gpu, 16);
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = 1.5 * TIME_STEP;
    let mut flights = Flights::new();
    let bare = world.bodies.insert(RigidBodyBuilder::dynamic());
    let corners = [
        Vector::new(0.0, 0.0),
        Vector::new(0.1, 0.0),
        Vector::new(0.0, 0.1),
    ];
    let (triangle, _) = world.insert(
        RigidBodyBuilder::dynamic(),
        ColliderBuilder::triangle(corners[0], corners[1], corners[2]),
    );
    let (ball, _) = world.insert(RigidBodyBuilder::dynamic(), ColliderBuilder::ball(0.03));
    let none = flights.add(&world, bare);
    assert!(matches!(none, Err(FlightError::NoShape)));
    let strange = flights.add(&world, triangle);
    assert!(matches!(strange, Err(FlightError::Shape(_))));
    assert_eq!(flights.bodies().count(), 0);
    flights.add(&world, ball).expect("a ball is fine");
    let uneven = flights.step(&gpu, &mut world, &mut air);
    assert!(matches!(uneven, Err(FlightError::TimeStep { .. })));
    world.integration_parameters.dt = TIME_STEP;
    world.remove_body(ball);
    let gone = flights.step(&gpu, &mut world, &mut air);
    assert!(matches!(gone, Err(FlightError::Body(0))));
}
