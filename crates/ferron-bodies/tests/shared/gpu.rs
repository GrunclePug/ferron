use std::sync::{Arc, LazyLock};

use ferron_gpu::{GpuContext, block_on, wgpu};

use super::*;

const G: f64 = 9.81;

/// Lavapipe, for all tests together.
pub static GPU: LazyLock<GpuContext> =
    LazyLock::new(|| GpuContext::new_headless(true).expect("lavapipe is installed"));

/// Built once for all tests on [`GPU`].
pub static PROGRAMS: LazyLock<Arc<Programs>> = LazyLock::new(|| programs(&GPU));

fn programs(gpu: &GpuContext) -> Arc<Programs> {
    Arc::new(Programs::new(gpu).expect("the shaders compile"))
}

fn put(
    world: &mut PhysicsWorld,
    body: RigidBodyBuilder,
    collider: ColliderBuilder,
) -> RigidBodyHandle {
    world.insert(body, collider).0
}

/// Let a world run on the GPU and take the bodies back.
fn run(world: &mut PhysicsWorld, steps: u32) {
    run_on(&GPU, &PROGRAMS, world, steps);
}

fn run_on(gpu: &GpuContext, programs: &Arc<Programs>, world: &mut PhysicsWorld, steps: u32) {
    let room = Room::for_pile(world);
    let bodies = GpuBodies::new(gpu, programs, world, room);
    let mut bodies = bodies.expect("the GPU can do all of it");
    for _ in 0..steps {
        bodies.step(gpu).expect("submit a step");
    }
    bodies.read_back(gpu, world).expect("there is enough room");
}

/// The same laws as for Rapier in `scenes.rs`: things fall by g t² / 2, boxes slide down with
/// g (sin a - f cos a), and balls roll down with g sin a / (1 + I).
#[test]
fn things_fall_slide_and_roll_as_they_should() {
    let angle = 0.3;
    let (sin, cos) = libm::sincos(angle);
    let mut world = PhysicsWorld::new();
    world.gravity = at((G * sin) as f32, (-G * cos) as f32);
    let rough = [0.32, 0.3, 0.2, 0.0];
    let mut on_slope = |height: f32, friction: f64, shape: ColliderBuilder| {
        let friction = friction as f32;
        let slab = slab().friction(friction);
        let below = at(0.0, height) + slab.position.translation;
        world.insert_collider(slab.translation(below), None);
        let body = RigidBodyBuilder::dynamic().translation(at(-50.0, height + 0.5));
        put(&mut world, body, shape.friction(friction))
    };
    let boxes: Vec<_> = (0_u8..)
        .zip(rough)
        .map(|(i, friction)| on_slope(30.0 * f32::from(i), friction, cuboid(0.5)))
        .collect();
    let ball = on_slope(-30.0, 1.0, ColliderBuilder::ball(0.5));
    let start = at(-50.0, 200.0);
    let body = RigidBodyBuilder::dynamic().translation(start);
    let falling = put(&mut world, body.linvel(at(3.0, 4.0)), cuboid(0.5));

    run(&mut world, 60);
    // Small steps of a length h make things fall g t h / 2 too far.
    let fell = world.gravity * (0.5 * (1.0 + 1.0 / 240.0));
    let off = (world.bodies[falling].translation() - start - at(3.0, 4.0) - fell).length();
    println!("fell to the wrong place by {off:.1e}");
    assert!(off < 1e-3);

    let speed =
        |world: &PhysicsWorld, body: RigidBodyHandle| f64::from(world.bodies[body].linvel().x);
    let all: Vec<_> = boxes.iter().copied().chain([ball]).collect();
    let before: Vec<_> = all.iter().map(|body| speed(&world, *body)).collect();
    run(&mut world, 60);
    let rolls = G * sin / (1.0 + ROUND);
    let slides = rough.map(|friction| (G * (sin - friction * cos)).max(0.0));
    for (i, expected) in slides.into_iter().chain([rolls]).enumerate() {
        let got = speed(&world, all[i]) - before[i];
        println!("number {i} speeds up by {got:.5}, expected {expected:.5}");
        assert!((got - expected).abs() < 5e-3);
    }
}

/// Things that hit each other in many ways, where nothing pushes them from outside.
#[test]
fn crashes_keep_momentum_and_lose_energy() {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    for i in 0..100_u8 {
        let (x, y) = (f32::from(i % 10), f32::from(i / 10));
        let speed = if x < 5.0 { 2.0 } else { -2.0 };
        let body = RigidBodyBuilder::dynamic()
            .translation(at(x * 1.2, y * 1.1 + 0.1 * x))
            .linvel(at(speed, 0.3));
        let shape = if i % 3 == 0 {
            cuboid(0.5)
        } else {
            ColliderBuilder::ball(0.5)
        };
        put(&mut world, body, shape);
    }
    let before = Totals::of(&world);
    run(&mut world, 120);
    let after = Totals::of(&world);
    let pushed = (after.momentum - before.momentum).length() / before.mass;
    let energy = after.kinetic_energy / before.kinetic_energy;
    println!("speed off by {pushed:.1e}, energy x{energy:.3}");
    assert!(pushed < 1e-4);
    assert!(energy < 0.9);
}

/// A pile with a floor, compounds, joints, holes in the numbering, and bodies without a shape.
fn pile() -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    let gone = world.insert_body(RigidBodyBuilder::fixed());
    world.insert_collider(slab(), None);
    let mut last = None;
    for i in 0..200_u8 {
        let (x, y) = (f32::from(i % 10), f32::from(i / 10));
        let body = RigidBodyBuilder::dynamic()
            .translation(at(x * 1.3 + 0.3 * (y % 2.0), 1.0 + y * 1.2))
            .user_data(1);
        let part = |x| (Pose::from_translation(at(x, 0.0)), SharedShape::ball(0.25));
        let shape = match i % 4 {
            0 => cuboid(0.4),
            1 => ColliderBuilder::ball(0.45),
            2 => ColliderBuilder::compound(vec![part(-0.2), part(0.2)]),
            _ => ColliderBuilder::capsule_y(0.25, 0.25),
        };
        let body = put(&mut world, body, shape);
        if let Some(last) = last
            && i % 10 > 7
        {
            let joint = hinge()
                .local_anchor1(at(0.65, 0.0))
                .local_anchor2(at(-0.65, 0.0));
            world.insert_impulse_joint(last, body, joint);
        }
        last = Some(body);
    }
    // A pendulum that hangs from nothing.
    let hook = world.insert_body(RigidBodyBuilder::fixed().translation(at(-5.0, 9.0)));
    let body = RigidBodyBuilder::dynamic().translation(at(-6.0, 9.0));
    let ball = put(&mut world, body, ColliderBuilder::ball(0.2));
    world.insert_impulse_joint(hook, ball, hinge().local_anchor2(at(1.0, 0.0)));
    world.remove_body(gone);
    world
}

/// Where all bodies are and how they move, and the mean height of those in the pile.
fn state(world: &PhysicsWorld) -> (Vec<u32>, f32) {
    let bodies: Vec<_> = world.bodies.iter().map(|(_, body)| body).collect();
    let heights: Vec<_> = bodies
        .iter()
        .filter(|body| body.user_data == 1)
        .map(|body| body.translation().y)
        .collect();
    let numbers = bodies.iter().flat_map(|body| {
        let place = body.translation().to_array();
        place.into_iter().chain(body.linvel().to_array())
    });
    (
        numbers.map(f32::to_bits).collect(),
        heights.iter().sum::<f32>() / heights.len() as f32,
    )
}

/// A pile falls the same way on the GPU as with Rapier, until chance takes over, and on the GPU to
/// the same bits every time.
#[test]
fn piles_fall_like_those_of_rapier() {
    let mut worlds = [pile(), pile()];
    for world in &mut worlds {
        run(world, 60);
    }
    let mut expected = pile();
    for _ in 0..60 {
        expected.step();
    }
    let [(_, first), (_, expected)] = [&worlds[0], &expected].map(state);
    println!("mean height {first}, with Rapier {expected}");
    assert!((first / expected - 1.0).abs() < 0.01);

    let [first, second] = worlds.map(|mut world| {
        run(&mut world, 60);
        for (_, body) in world.bodies.iter() {
            assert!(
                body.translation().y > 0.1 || body.is_fixed(),
                "fell through"
            );
        }
        let (_, ball) = world.bodies.iter().last().expect("not empty");
        let length = (ball.translation() - at(-5.0, 9.0)).length();
        assert!((length - 1.0).abs() < 1e-3, "the joint is {length} long");
        state(&world)
    });
    assert!(first == second, "it went another way");
}

/// What Nexus would leave out is an error, and so is too little room.
#[test]
fn what_does_not_work_is_an_error() {
    let refused = |change: &dyn Fn(&mut PhysicsWorld, RigidBodyHandle)| {
        let mut world = PhysicsWorld::new();
        let body = put(&mut world, RigidBodyBuilder::dynamic(), cuboid(0.5));
        change(&mut world, body);
        match GpuBodies::new(&GPU, &PROGRAMS, &world, Room::for_pile(&world)) {
            Err(GpuBodiesError::Unsupported(what)) => what,
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("it was accepted"),
        }
    };
    let damped = refused(&|world, body| world.bodies[body].set_linear_damping(0.1));
    assert_eq!(damped, "bodies with damping");
    let bouncy = refused(&|world, _| {
        world.insert_collider(ColliderBuilder::ball(1.0).restitution(0.5), None);
    });
    assert_eq!(bouncy, "colliders that bounce");
    let round = refused(&|world, body| {
        let round = SharedShape::round_convex_hull(&corners(), 0.1).expect("not flat");
        let part = (Pose::IDENTITY, round);
        world.insert_collider(ColliderBuilder::compound(vec![part]), Some(body));
    });
    assert!(round.starts_with("a shape like RoundConvexPoly"), "{round}");
    let line = refused(&|world, _| {
        let ends = vec![at(0.0, 0.0), at(1.0, 0.0)];
        world.insert_collider(ColliderBuilder::polyline(ends, None), None);
    });
    assert_eq!(line, "a shape like Polyline");
    let apart = refused(&|world, body| {
        let other = world.insert_body(RigidBodyBuilder::fixed());
        world.insert_impulse_joint(other, body, hinge().contacts_enabled(false));
    });
    assert_eq!(apart, "joints between bodies that don't touch each other");
    let multibody = refused(&|world, body| {
        let other = world.insert_body(RigidBodyBuilder::fixed());
        world.insert_multibody_joint(other, body, hinge());
    });
    assert_eq!(multibody, "multibodies");
}

/// A plate that carries far more things than there are groups of contacts. It is softer than with
/// Rapier, but holds all of them.
#[test]
fn one_body_can_carry_many() {
    let loaded = |finish: &dyn Fn(&mut PhysicsWorld)| {
        let mut world = PhysicsWorld::new();
        world.insert_collider(slab(), None);
        let below = RigidBodyBuilder::dynamic().translation(at(0.0, 0.5));
        put(&mut world, below, plate(60.0));
        let carried: Vec<_> = (0_u8..90)
            .map(|i| {
                let place = at(f32::from(i) * 1.2 - 53.4, 1.5);
                let body = RigidBodyBuilder::dynamic().translation(place);
                put(&mut world, body, cuboid(0.5))
            })
            .collect();
        finish(&mut world);
        let heights = carried
            .iter()
            .map(|body| world.bodies[*body].translation().y);
        heights.map(|y| (y - 1.5).abs()).fold(0.0, f32::max)
    };
    let off = loaded(&|world| run(world, 60));
    let rapier = loaded(&|world| (0..60).for_each(|_| world.step()));
    println!("things on a plate are off by {off:.4}, with Rapier {rapier:.4}");
    assert!(off < 0.05);
}

#[test]
fn a_world_can_go_on_with_more_room() {
    let mut world = pile();
    let room = Room { pairs: 16 };
    let mut bodies = GpuBodies::new(&GPU, &PROGRAMS, &world, room).expect("it fits");
    let before = state(&world);
    for _ in 0..30 {
        bodies.step(&GPU).expect("submit a step");
    }
    let result = bodies.read_back(&GPU, &mut world);
    let Err(GpuBodiesError::TooManyPairs { found, room: 16 }) = result else {
        panic!("{result:?}");
    };
    assert!(found > 16, "{found}");
    assert!(before == state(&world), "the world has to stay as it was");

    let room = Room::for_pile(&world);
    let mut bodies = GpuBodies::new(&GPU, &PROGRAMS, &world, room).expect("it fits");
    for _ in 0..29 {
        bodies.step(&GPU).expect("submit a step");
    }
    // Older than the last step, although it is read after that.
    let snapshot = bodies.snapshot(&GPU);
    bodies.step(&GPU).expect("submit a step");
    snapshot.read(&GPU, &mut world).expect("enough room");
    let mut other = pile();
    run(&mut other, 29);
    assert!(state(&other) == state(&world));
}

/// On a device that another program created, with nothing more than `required_limits`.
#[test]
fn runs_on_a_device_with_only_the_published_limits() {
    let request = |limits| {
        let (device, queue) = block_on(GPU.adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .expect("lavapipe meets the limits");
        GpuContext::from_wgpu(GPU.instance.clone(), GPU.adapter.clone(), device, queue)
    };
    let mut worlds = [pile(), pile()];
    let host = request(required_limits(Room::for_pile(&worlds[0])));
    run_on(&host, &programs(&host), &mut worlds[0], 5);
    run(&mut worlds[1], 5);
    let [own, theirs] = [&worlds[0], &worlds[1]].map(state);
    assert!(own == theirs, "the device matters");

    // Less than that is an error.
    let small = request(wgpu::Limits::downlevel_defaults());
    let room = Room::for_pile(&worlds[0]);
    let result = GpuBodies::new(&small, &PROGRAMS, &worlds[0], room);
    assert!(matches!(result, Err(GpuBodiesError::Gpu(_))));
}
