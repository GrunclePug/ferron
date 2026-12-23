use super::*;

const G: f64 = 9.81;

/// An empty world with steps that are `finer` times shorter than usual, as Rapier takes its
/// small steps.
fn world(gravity: Vector, finer: usize) -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.gravity = gravity;
    world.integration_parameters.num_solver_iterations *= finer;
    world
}

/// Gravity for a floor that leans by `angle`. The floor stays level and gravity leans instead.
fn slope(angle: f64) -> Vector {
    at(
        (G * libm::sin(angle)) as f32,
        (-G * libm::cos(angle)) as f32,
    )
}

/// Rubs and bounces as much as the rougher and bouncier of what touches, if both are the same.
fn surface(collider: ColliderBuilder, friction: f64, bounce: f64) -> ColliderBuilder {
    collider
        .friction(friction as f32)
        .restitution(bounce as f32)
}

/// Add something that moves and never sleeps.
fn put(
    world: &mut PhysicsWorld,
    body: RigidBodyBuilder,
    collider: ColliderBuilder,
) -> RigidBodyHandle {
    world.insert(body.can_sleep(false), collider).0
}

fn run(world: &mut PhysicsWorld, seconds: f64) {
    for _ in 0..(seconds / f64::from(world.integration_parameters.dt)).round() as u32 {
        step(world);
    }
}

/// How fast something speeds up along x, once it has settled.
fn speeding_up(world: &mut PhysicsWorld, body: RigidBodyHandle) -> f64 {
    run(world, 1.0);
    let first = world.bodies[body].linvel().x;
    run(world, 2.0);
    f64::from(world.bodies[body].linvel().x - first) / 2.0
}

/// The arithmetic-geometric mean, for elliptic integrals.
pub fn agm(mut a: f64, mut b: f64) -> f64 {
    for _ in 0..8 {
        (a, b) = (f64::midpoint(a, b), (a * b).sqrt());
    }
    a
}

/// Small steps of a length h make things fall g t h / 2 too far, and nothing else is off.
#[test]
fn things_fall_as_far_as_they_should() {
    for finer in [1, 8] {
        let mut world = world(at(0.0, -9.81), finer);
        let body = RigidBodyBuilder::dynamic().linvel(at(3.0, 4.0));
        let body = put(&mut world, body, cuboid(0.5));
        run(&mut world, 1.0);
        let small = 1.0 / (240.0 * finer as f64);
        let expected = at(3.0, (4.0 - G / 2.0 * (1.0 + small)) as f32);
        let off = (world.bodies[body].translation() - expected).length();
        println!("{finer} times finer: off by {off:.1e}");
        assert!(off < 1e-4);
    }
}

/// With the angle a of the slope and the friction f, a box speeds up by g (sin a - f cos a), or
/// stays where it is.
#[test]
fn boxes_slide_down_slopes_that_are_steep_enough() {
    for (angle, friction) in [(0.3, 0.32), (0.3, 0.3), (0.3, 0.2), (0.6, 0.4), (0.6, 0.0)] {
        let mut world = world(slope(angle), 1);
        world.insert_collider(surface(floor(), friction, 0.0), None);
        let body = RigidBodyBuilder::dynamic().translation(at(0.0, 0.5));
        let body = put(&mut world, body, surface(cuboid(0.5), friction, 0.0));
        let got = speeding_up(&mut world, body);
        let (sin, cos) = libm::sincos(angle);
        let expected = (G * (sin - friction * cos)).max(0.0);
        println!("slope {angle}, friction {friction}: {got:.5}, expected {expected:.5}");
        assert!((got - expected).abs() < 1e-3);
        if expected == 0.0 {
            assert!(world.bodies[body].translation().x < 1e-3, "it creeps");
        }
    }
}

/// A ball that rolls has to start spinning as well, so it speeds up less than a box that slides.
#[test]
fn balls_roll_down_slopes() {
    for angle in [0.1, 0.4] {
        let mut world = world(slope(angle), 1);
        world.insert_collider(surface(floor(), 1.0, 0.0), None);
        let ball = surface(ColliderBuilder::ball(0.5), 1.0, 0.0);
        let body = RigidBodyBuilder::dynamic().translation(at(0.0, 0.5));
        let body = put(&mut world, body, ball);
        let got = speeding_up(&mut world, body);
        let expected = G * libm::sin(angle) / (1.0 + ROUND);
        println!("slope {angle}: {got:.5}, expected {expected:.5}");
        assert!((got / expected - 1.0).abs() < 0.005);
        let body = &world.bodies[body];
        let slips = body.linvel().x + speed_of_spin(body) * 0.5;
        assert!(slips.abs() < 0.002 * body.linvel().x, "slips by {slips}");
    }
}

/// The speed of a ball after a bounce, as a part of what it was, and the lowest it got.
fn bounce(bounciness: f64, finer: u8) -> [f32; 2] {
    let mut world = world(at(0.0, -9.81), 1);
    // Rapier bounces things at the end of a whole step, however many small ones it has.
    world.integration_parameters.dt /= f32::from(finer);
    world.insert_collider(surface(floor(), 0.0, bounciness), None);
    let ball = surface(ColliderBuilder::ball(0.5), 0.0, bounciness);
    let body = put(
        &mut world,
        RigidBodyBuilder::dynamic().translation(at(0.0, 2.5)),
        ball,
    );
    let (mut fastest, mut lowest) = (0.0, f32::MAX);
    while world.bodies[body].linvel().y <= 0.0 {
        fastest = f32::max(fastest, -world.bodies[body].linvel().y);
        step(&mut world);
        lowest = lowest.min(world.bodies[body].translation().y);
    }
    [world.bodies[body].linvel().y / fastest, lowest]
}

/// A ball comes back with the speed it had times its bounciness.
#[test]
fn balls_bounce_as_much_as_they_should() {
    for bounciness in [0.5, 0.8, 1.0] {
        for finer in [1, 8] {
            let [back, lowest] = bounce(bounciness, finer);
            println!("{finer} times finer: comes back x{back}, lowest at {lowest}");
            assert!((f64::from(back) - bounciness).abs() < 1e-5);
            assert!((lowest - 0.5).abs() < 1e-4, "it sinks in");
        }
    }
}

/// Two balls that hit each other head on, which has a formula for every bounciness.
#[test]
fn balls_trade_speed_when_they_hit() {
    for (masses, bounciness) in [
        ([1.0, 1.0], 1.0),
        ([1.0, 3.0], 1.0),
        ([3.0, 1.0], 0.5),
        ([1.0, 1.0], 0.0),
    ] {
        let mut world = world(Vector::ZERO, 1);
        let mut ball = |mass: f32, x, speed| {
            let body = RigidBodyBuilder::dynamic()
                .translation(at(x, 0.0))
                .linvel(at(speed, 0.0));
            let ball = ColliderBuilder::ball(0.4).mass(mass);
            put(&mut world, body, surface(ball, 0.0, bounciness))
        };
        let [a, b] = masses;
        let balls = [ball(a, -1.0, 2.0), ball(b, 1.0, -1.0)];
        run(&mut world, 2.0);
        let got = balls.map(|ball| world.bodies[ball].linvel().x);
        let together = (a * 2.0 - b) / (a + b);
        let apart = bounciness as f32 * 3.0 / (a + b);
        let expected = [together - apart * b, together + apart * a];
        println!("masses {masses:?}, bounciness {bounciness}: {got:?}, expected {expected:?}");
        assert!((0..2).all(|i| (got[i] - expected[i]).abs() < 1e-5));
    }
}

/// A ball on a hinge that starts at an angle. Returns the time of a swing and the energy above
/// the lowest point that is left after half a minute, both as a part of what they should be.
fn swing(angle: f64, multibody: bool, finer: usize) -> [f64; 2] {
    let mut world = world(at(0.0, -9.81), finer);
    let (sin, cos) = libm::sincos(angle);
    let start = at(sin as f32, -cos as f32);
    let hook = world.insert_body(RigidBodyBuilder::fixed());
    let ball = ColliderBuilder::ball(0.1).mass(1.0);
    let ball = put(
        &mut world,
        RigidBodyBuilder::dynamic().translation(start),
        ball,
    );
    let joint = hinge().local_anchor2(-start);
    if multibody {
        let joint = world
            .insert_multibody_joint(hook, ball, joint)
            .expect("no loop");
        let (body, _) = world.multibody_joints.get_mut(joint).expect("just added");
        // Rapier slows down multibodies unless told not to.
        body.damping_mut().fill(0.0);
    } else {
        world.insert_impulse_joint(hook, ball, joint);
    }
    let energy = |world: &PhysicsWorld| Totals::of(world).energy() + 9.81;
    let before = energy(&world);
    // When it passes the lowest point to the left.
    let mut passes = vec![];
    let mut last = start.x;
    for i in 0..1800 {
        step(&mut world);
        let x = world.bodies[ball].translation().x;
        if last > 0.0 && x <= 0.0 {
            passes.push((f64::from(i) + f64::from(last / (last - x))) / 60.0);
        }
        last = x;
    }
    let period = (passes[passes.len() - 1] - passes[0]) / (passes.len() - 1) as f64;
    let length = (1.0 + ROUND * 0.01) / G;
    let expected = std::f64::consts::TAU * length.sqrt() / agm(1.0, libm::cos(angle / 2.0));
    [period / expected, f64::from(energy(&world) / before)]
}

/// In a multibody the ball can't leave its circle, so it keeps time however wide it swings.
#[test]
fn pendulums_in_a_multibody_keep_time() {
    for angle in [0.1, 1.5, 2.8] {
        let [period, energy] = swing(angle, true, 1);
        println!("from {angle}: period x{period:.6}, energy x{energy:.3}");
        assert!((period - 1.0).abs() < 1e-4);
        assert!((energy - 1.0).abs() < 0.05);
    }
}

/// Other joints pull the ball back to its circle in each small step, which costs energy. How
/// much is in proportion to the length of the steps.
#[test]
fn pendulums_on_a_joint_lose_less_with_shorter_steps() {
    let lost = [1, 4, 16].map(|finer| {
        let [_, energy] = swing(1.5, false, finer);
        -libm::log(energy)
    });
    println!("lost {lost:.3?} with steps 1, 4 and 16 times finer");
    assert!(lost[0] < 0.6 && lost[1] < lost[0] / 3.0 && lost[2] < lost[1] / 3.0);
}

/// Contacts give a little, but the boxes come to rest where they are.
#[test]
fn stacks_stay_up() {
    let mut world = world(at(0.0, -9.81), 1);
    world.insert_collider(floor(), None);
    let boxes: Vec<_> = (0..20)
        .map(|i| {
            let body = RigidBodyBuilder::dynamic().translation(at(0.0, 0.5 + i as f32));
            put(&mut world, body, cuboid(0.5))
        })
        .collect();
    run(&mut world, 60.0);
    let top = world.bodies[boxes[19]].translation();
    let speed = boxes
        .iter()
        .map(|b| world.bodies[*b].linvel().length())
        .fold(0.0, f32::max);
    println!("the top of 20 boxes is at {top}, and they move at up to {speed:.1e}");
    assert!((top - at(0.0, 19.5)).length() < 0.2);
    assert!(speed < 1e-3);
}

/// Two crowds run into each other, where nothing else pushes or pulls.
#[test]
fn crashes_keep_momentum() {
    for (friction, bounciness) in [(0.0, 1.0), (0.5, 0.3)] {
        let mut world = world(Vector::ZERO, 1);
        for i in 0..100_u8 {
            let (x, y) = (f32::from(i % 10), f32::from(i / 10));
            let speed = if x < 5.0 { 2.0 } else { -2.0 };
            let body = RigidBodyBuilder::dynamic()
                .translation(at(x * 1.2, y * 1.1 + 0.1 * x))
                .linvel(at(speed, 0.3))
                .angvel(spinning(0.5));
            let shape = if i % 3 == 0 {
                cuboid(0.5)
            } else {
                ColliderBuilder::ball(0.5)
            };
            put(&mut world, body, surface(shape, friction, bounciness));
        }
        let before = Totals::of(&world);
        run(&mut world, 5.0);
        let after = Totals::of(&world);
        let pushed = (after.momentum - before.momentum).length() / before.mass;
        let turned =
            size(after.angular_momentum - before.angular_momentum) / size(before.angular_momentum);
        let energy = after.kinetic_energy / before.kinetic_energy;
        println!(
            "friction {friction}, bounciness {bounciness}: speed off by {pushed:.1e}, angular \
             momentum by {turned:.1e}, energy x{energy:.3}"
        );
        assert!(pushed < 1e-5 && turned < 0.03);
        assert!(energy < 1.0);
    }
}

/// Soft bodies fall as far as rigid ones, and have the energy and momentum that go with it.
#[test]
fn soft_bodies_count_as_well() {
    let mut world = world(at(0.0, -9.81), 1);
    world.insert_soft_body(jelly(at(0.0, 5.0)).mass(3.0));
    let body = RigidBodyBuilder::dynamic().translation(at(4.0, 5.0));
    let body = put(&mut world, body, cuboid(0.5).mass(2.0));
    let before = Totals::of(&world);
    assert!((before.mass - 5.0).abs() < 1e-5, "{}", before.mass);
    run(&mut world, 0.5);
    let after = Totals::of(&world);
    let (_, soft) = world.soft_bodies().next().expect("just added");
    let fell = [
        5.0 - soft.center_of_mass().y,
        5.0 - world.bodies[body].translation().y,
    ];
    println!("fell {fell:?}, {after:?}");
    assert!((fell[0] - fell[1]).abs() < 1e-3);
    assert!((after.momentum.y / (-9.81 * 0.5 * 5.0) - 1.0).abs() < 1e-3);
    // They fall 1 cm too far, as above.
    assert!((after.energy() / before.energy() - 1.0).abs() < 3e-3);
}

/// Things of all shapes that fall on each other, some of them on joints.
pub fn pile() -> PhysicsWorld {
    let mut world = world(at(0.0, -9.81), 1);
    world.insert_collider(floor(), None);
    let mut last = None;
    for i in 0..200_u8 {
        let (x, y) = (f32::from(i % 10), f32::from(i / 10));
        let body = RigidBodyBuilder::dynamic()
            .translation(at(x * 1.1 + 0.3 * (y % 2.0), 1.0 + y * 1.2))
            .angvel(spinning(x - 5.0));
        let shape = match i % 3 {
            0 => cuboid(0.4),
            1 => ColliderBuilder::ball(0.45),
            _ => ColliderBuilder::capsule_y(0.25, 0.25),
        };
        let (body, _) = world.insert(body, shape);
        match last {
            Some(last) if i % 10 > 6 => {
                let joint = hinge()
                    .local_anchor1(at(0.55, 0.0))
                    .local_anchor2(at(-0.55, 0.0));
                world.insert_impulse_joint(last, body, joint);
            }
            _ => {}
        }
        last = Some(body);
    }
    world
}

/// A number that changes if any bit of where things are and how they move does.
fn digest(world: &PhysicsWorld) -> u64 {
    let mut digest = 0xcbf2_9ce4_8422_2325;
    for (_, body) in world.bodies.iter() {
        for value in numbers(body) {
            digest = (digest ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3);
        }
    }
    digest
}

/// The same bits on every machine, and with any number of threads.
#[test]
fn piles_fall_the_same_everywhere() {
    let counts: &[usize] = if cfg!(feature = "parallel") {
        &[1, 2, 7]
    } else {
        &[1]
    };
    for &threads in counts {
        let mut world = pile();
        #[cfg(feature = "parallel")]
        world.configure_thread_pool(threads).expect("start threads");
        run(&mut world, 5.0);
        let digest = digest(&world);
        println!("{threads} threads: {digest:#018x}");
        assert_eq!(digest, PILE, "{threads} threads");
    }
}
