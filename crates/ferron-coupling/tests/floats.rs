//! Bodies in a liquid: rafts with loads, and things that bump into each other.

#![cfg(all(feature = "dim2", feature = "dim3", feature = "liquids"))]

use ferron_core::{D2, D3, Dim};
use ferron_coupling::{dim2, dim3};
use ferron_fluids::liquid::{Fill, Liquid, LiquidSettings, Solid, Substance};
use ferron_gpu::{GpuContext, read_buffer};

const WATER: Substance = Substance {
    density: 1000.0,
    viscosity: 0.001,
    tension: 0.0,
};

const SPACING: f32 = 0.02;

fn device() -> GpuContext {
    let hardware = std::env::var_os("FERRON_HARDWARE").is_some();
    GpuContext::new_headless(!hardware).expect("there is such a device")
}

/// A tank that is 0.4 wide and full of water up to `depth`, without what is in the solid.
fn pool<D: Dim>(gpu: &GpuContext, depth: f32, solid: D::Vec, middle: D::Vec) -> (Liquid<D>, f32) {
    let corner = D::vec(|_| 0.0);
    let size = D::vec(|axis| if axis == 1 { 0.8 } else { 0.4 });
    let mut settings = LiquidSettings::<D>::new(corner, size, SPACING, vec![WATER]);
    settings.time_step = settings.good_time_step(2.0);
    let mut fill = Fill::<D>::default();
    let full = D::vec(|axis| if axis == 1 { depth } else { 0.4 });
    fill.shape(SPACING, corner, full, |place| {
        let inside = (0..D::AXES).all(|a| (place[a] - middle[a]).abs() < solid[a] / 2.0);
        (!inside).then_some(0)
    });
    let solids = [
        Solid::open_tank(corner, size, SPACING),
        Solid::block(solid, SPACING).at(middle),
    ];
    let volume = fill.len() as f32 * libm::powf(SPACING, D::AXES as f32);
    let liquid = Liquid::new(gpu, settings, &fill, &solids).expect("valid settings");
    (liquid, volume / libm::powf(0.4, (D::AXES - 1) as f32))
}

/// How far a raft with a block on it is above the place where Archimedes says it floats, and how
/// far the block has moved on it, as parts of the height of the raft.
fn report(name: &str, off: &[f32], slid: f32) {
    let half = off.len() / 2;
    let mean = off[half..].iter().sum::<f32>() / (off.len() - half) as f32;
    let most = off.iter().fold(0.0_f32, |most, off| most.max(off.abs()));
    println!(
        "{name}: {mean:+.3} above Archimedes' place, at most {most:.3} off, the load slid {slid:.3}"
    );
    assert!(mean.abs() < 0.12, "{mean}");
    assert!(most < 0.6, "{most}");
    assert!(slid < 0.2, "{slid}");
}

/// The raft is four times lighter than its load, which the liquid knows nothing about.
#[test]
fn a_raft_carries_its_load_on_a_plane() {
    use dim2::bodies::rapier::prelude::*;
    use ferron_core::glam::Vec2;
    let gpu = device();
    let (wide, high) = (0.24, 0.12);
    // Together they are a third as heavy as the water that would fill the raft.
    let mass = [wide * high * 60.0, wide * high * 240.0];
    let draught = (mass[0] + mass[1]) / 1000.0 / wide;
    let start = 0.2 + draught * wide / 0.4 - draught + high / 2.0;
    let (mut liquid, level) = pool::<D2>(&gpu, 0.2, Vec2::new(wide, high), Vec2::new(0.2, start));
    let rest = level + draught * wide / 0.4 - draught + high / 2.0;

    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = liquid.settings().time_step;
    let at = |y| RigidBodyBuilder::dynamic().translation(Vector::new(0.2, y));
    let (raft, _) = world.insert(
        at(start),
        ColliderBuilder::cuboid(wide / 2.0, high / 2.0).mass(mass[0]),
    );
    let (load, _) = world.insert(
        at(start + high / 2.0 + 0.04),
        ColliderBuilder::cuboid(0.04, 0.04).mass(mass[1]),
    );
    let mut floats = dim2::Floats::new();
    floats.add(raft, 1);
    let mut off = vec![];
    for _ in 0..(1.2 / world.integration_parameters.dt) as usize {
        floats
            .step(&gpu, &mut world, &mut liquid)
            .expect("the step works");
        off.push((world.bodies[raft].translation().y - rest) / high);
    }
    let places = [raft, load].map(|body| world.bodies[body].translation().x);
    report("2D", &off, (places[0] - places[1]).abs() / high);
}

#[test]
fn a_raft_carries_its_load_in_space() {
    use dim3::bodies::rapier::prelude::*;
    use ferron_core::glam::Vec3;
    let gpu = device();
    let (wide, high) = (0.24, 0.12);
    let mass = [wide * high * wide * 60.0, wide * high * wide * 240.0];
    let draught = (mass[0] + mass[1]) / 1000.0 / (wide * wide);
    let rises = draught * wide * wide / 0.16;
    let start = 0.16 + rises - draught + high / 2.0;
    let size = Vec3::new(wide, high, wide);
    let (mut liquid, level) = pool::<D3>(&gpu, 0.16, size, Vec3::new(0.2, start, 0.2));
    let rest = level + rises - draught + high / 2.0;

    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = liquid.settings().time_step;
    let at = |y| RigidBodyBuilder::dynamic().translation(Vector::new(0.2, y, 0.2));
    let (raft, _) = world.insert(
        at(start),
        ColliderBuilder::cuboid(wide / 2.0, high / 2.0, wide / 2.0).mass(mass[0]),
    );
    let (load, _) = world.insert(
        at(start + high / 2.0 + 0.04),
        ColliderBuilder::cuboid(0.04, 0.04, 0.04).mass(mass[1]),
    );
    let mut floats = dim3::Floats::new();
    floats.add(raft, 1);
    let mut off = vec![];
    for _ in 0..(0.8 / world.integration_parameters.dt) as usize {
        floats
            .step(&gpu, &mut world, &mut liquid)
            .expect("the step works");
        off.push((world.bodies[raft].translation().y - rest) / high);
    }
    let places = [raft, load].map(|body| world.bodies[body].translation());
    let slid = (places[0] - places[1]).with_y(0.0).length();
    report("3D", &off, slid / high);
}

/// Without gravity and walls, a ball hits a block that is stuck in a lump of water. All of them
/// together keep their momentum.
#[test]
fn bumps_keep_the_momentum() {
    use dim3::bodies::Totals;
    use dim3::bodies::rapier::prelude::*;
    use ferron_core::glam::Vec3;
    let gpu = device();
    let (corner, size) = (Vec3::ZERO, Vec3::splat(0.6));
    let mut settings = LiquidSettings::<D3>::new(corner, size, SPACING, vec![WATER]);
    settings.gravity = Vec3::ZERO;
    settings.time_step = settings.good_time_step(3.0);
    let block = Vec3::new(0.12, 0.08, 0.12);
    let middle = Vec3::new(0.3, 0.3, 0.3);
    let mut fill = Fill::<D3>::default();
    let lump = Vec3::new(0.2, 0.12, 0.2);
    fill.shape(
        SPACING,
        middle - lump / 2.0 - Vec3::Y * 0.02,
        lump,
        |place| {
            let away = (place - middle).abs() - block / 2.0;
            (away.max_element() > 0.0).then_some(0)
        },
    );
    let solids = [Solid::block(block, SPACING).at(middle)];
    let mut liquid = Liquid::new(&gpu, settings, &fill, &solids).expect("valid settings");
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    world.integration_parameters.dt = liquid.settings().time_step;
    let at = |y| RigidBodyBuilder::dynamic().translation(Vector::new(0.32, y, 0.3));
    let half = block / 2.0;
    let raft = RigidBodyBuilder::dynamic().translation(Vector::new(0.3, 0.3, 0.3));
    let (raft, _) = world.insert(
        raft,
        ColliderBuilder::cuboid(half.x, half.y, half.z).density(200.0),
    );
    let ball = at(0.44).linvel(Vector::new(0.3, -3.0, 0.0));
    let (ball, _) = world.insert(ball, ColliderBuilder::ball(0.03).density(8000.0));
    let mut floats = dim3::Floats::new();
    floats.add(raft, 0);

    let particle = 1000.0 * SPACING * SPACING * SPACING;
    let sum = |world: &PhysicsWorld, liquid: &Liquid<D3>| -> [Vec3; 2] {
        let count = liquid.count() as usize;
        let speeds: Vec<Vec3> =
            read_buffer(&gpu, liquid.velocities(), count).expect("the speeds can be read");
        let wet = speeds.iter().sum::<Vec3>() * particle;
        [wet, Vec3::from_array(Totals::of(world).momentum.to_array())]
    };
    let before = sum(&world, &liquid);
    for _ in 0..80 {
        floats
            .step(&gpu, &mut world, &mut liquid)
            .expect("the step works");
    }
    let after = sum(&world, &liquid);
    let off = (after[0] + after[1] - before[0] - before[1]) / before[1].length();
    println!(
        "the bodies had {:?} and have {:?}, the water has {:?}: off by {off:?}",
        before[1], after[1], after[0]
    );
    assert!(world.bodies[ball].linvel().y > -2.5, "it hits the block");
    assert!(
        after[0].length() > 0.05 * before[1].length(),
        "the water gets some of it"
    );
    assert!(off.length() < 1e-4, "{off}");
}

/// The liquid's idea of where a free body is stays the same as that of the bodies.
#[test]
fn a_body_moves_as_the_liquid_thinks() {
    use dim2::bodies::rapier::prelude::*;
    use ferron_core::glam::Vec2;
    let gpu = device();
    let size = Vec2::new(0.2, 0.1);
    let (mut liquid, _) = pool::<D2>(&gpu, 0.2, size, Vec2::new(0.2, 0.3));
    let mut world = PhysicsWorld::new();
    let part = liquid.settings().time_step;
    world.integration_parameters.dt = 3.0 * part;
    let start = RigidBodyBuilder::dynamic()
        .translation(Vector::new(0.2, 0.3))
        .angvel(1.0);
    let (body, _) = world.insert(start, ColliderBuilder::cuboid(0.1, 0.05).density(300.0));
    let mut floats = dim2::Floats::new();
    assert_eq!(floats.add(body, 1), 0);
    let mut most = [0.0_f32; 2];
    for _ in 0..60 {
        floats
            .step(&gpu, &mut world, &mut liquid)
            .expect("the step works");
        let motion = liquid.read_motions(&gpu).expect("the motions can be read")[1];
        let place = world.bodies[body].translation();
        let speed = world.bodies[body].linvel();
        most[0] = most[0].max(motion.place.distance(Vec2::new(place.x, place.y)));
        most[1] = most[1].max(motion.velocity.distance(Vec2::new(speed.x, speed.y)));
    }
    println!("apart by {:.1e} m and {:.1e} m/s at most", most[0], most[1]);
    assert!(most[0] < 1e-3 && most[1] < 0.02, "{most:?}");
    assert!(floats.loads()[0].force.y > 0.0);

    world.integration_parameters.dt = 2.5 * part;
    let error = floats.step(&gpu, &mut world, &mut liquid);
    assert!(matches!(error, Err(dim2::FloatError::TimeStep { .. })));
    world.integration_parameters.dt = part;
    world.remove_body(body);
    let error = floats.step(&gpu, &mut world, &mut liquid);
    assert!(matches!(error, Err(dim2::FloatError::Body(0))));
}
