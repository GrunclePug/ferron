//! Bodies in sand and other matter.

#![cfg(all(feature = "dim2", feature = "dim3", feature = "materials"))]

use ferron_core::glam::DVec3;
use ferron_core::{D2, D3, Dim, Rng};
use ferron_coupling::{dim2, dim3};
use ferron_gpu::GpuContext;
use ferron_materials::{Contact, Material, Matter, MatterSettings, Piece, Start};

fn device() -> GpuContext {
    let hardware = std::env::var_os("FERRON_HARDWARE").is_some();
    GpuContext::new_headless(!hardware).expect("there is such a device")
}

/// A box with a piece of matter in it, and as many of its steps as fit into one of the bodies.
fn bed<D: Dim>(
    gpu: &GpuContext,
    material: Material,
    cells: [u32; 3],
    piece: [[f32; 3]; 2],
    gravity: f32,
    time: f32,
) -> Matter<D> {
    const CELL: f32 = 0.04;
    let materials = vec![material];
    let longest = MatterSettings::<D>::longest_time_step(&materials, CELL);
    let settings = MatterSettings::<D> {
        lower: D::vec(|_| 0.0),
        cell: CELL,
        cells: D::per_axis(|axis| cells[axis]),
        walls: D::per_axis(|_| Some([Contact::SLIPPERY; 2])),
        gravity: D::vec(|axis| if axis == 1 { gravity } else { 0.0 }),
        time_step: time / (time / longest).ceil(),
        materials,
    };
    let mut start = Start::default();
    let piece = Piece {
        material: 0,
        lower: D::vec(|axis| piece[0][axis]),
        upper: D::vec(|axis| piece[1][axis]),
        spacing: 0.5 * CELL,
        velocity: D::vec(|_| 0.0),
        jitter: 0.0,
    };
    start.fill(&piece, &mut Rng::new(1, 0), |_| true);
    Matter::new(gpu, &settings, &start).expect("the settings make sense")
}

/// The momentum of all matter.
fn momentum<D: Dim>(gpu: &GpuContext, matter: &Matter<D>) -> DVec3 {
    let grains = matter.read(gpu).expect("the device works");
    let density = |i: usize| f64::from(matter.settings().materials[i].density);
    grains
        .iter()
        .map(|grain| grain.velocity * grain.volume * density(grain.material))
        .sum()
}

/// A compound flies into a heap in space and a light ball into both.
#[test]
fn bumps_in_sand_keep_the_momentum_on_a_plane() {
    use dim2::bodies::Totals;
    use dim2::bodies::rapier::prelude::*;
    let gpu = device();
    let time = 0.005;
    let heap = [[0.7, 0.4, 0.0], [1.1, 0.9, 0.0]];
    let mut sand = bed::<D2>(&gpu, Material::SAND, [40, 32, 1], heap, 0.0, time);
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    world.integration_parameters.dt = time;
    let ends = [
        (
            Pose::from_translation(Vector::new(0.0, 0.1)),
            SharedShape::capsule_y(0.08, 0.05),
        ),
        (
            Pose::new(Vector::new(0.05, -0.08), 1.2),
            SharedShape::round_cuboid(0.09, 0.04, 0.01),
        ),
    ];
    let (bar, _) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.45, 0.62))
            .linvel(Vector::new(2.0, 0.0)),
        ColliderBuilder::compound(ends.to_vec()).density(500.0),
    );
    let (ball, _) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.2, 0.66))
            .linvel(Vector::new(4.0, 0.0)),
        ColliderBuilder::ball(0.08).density(20.0),
    );
    let mut treads = dim2::Treads::new();
    for (number, body) in [bar, ball].into_iter().enumerate() {
        assert_eq!(treads.add(&world, body).expect("it is fine"), number);
    }
    let before = Totals::of(&world).momentum;
    let mut touched = 0;
    for _ in 0..80 {
        treads
            .step(&gpu, &mut world, &mut sand)
            .expect("the step works");
        let mut pairs = world.narrow_phase.contact_pairs();
        touched += usize::from(pairs.any(|pair| pair.has_any_active_contact()));
    }
    let after = Totals::of(&world).momentum;
    let sand = momentum(&gpu, &sand);
    let off = DVec3::new(
        (after.x - before.x).into(),
        (after.y - before.y).into(),
        0.0,
    ) + sand;
    let off = off.length() / f64::from(before.length());
    println!(
        "the bodies had {before:?} and have {after:?}, the sand has {sand:.2}: off by {off:.1e}, \
         {touched} steps with a bump"
    );
    assert!(touched > 0 && sand.x > 0.1 * f64::from(before.x));
    assert!(off < 1.0e-4);
}

/// A heavy block on a light one that stands on jelly. The jelly has to bear both.
#[test]
fn a_light_block_can_carry_a_heavy_one() {
    use dim3::bodies::rapier::prelude::*;
    let gpu = device();
    let time = 1.0 / 120.0;
    let block = [[0.0; 3], [0.64, 0.24, 0.64]];
    let jelly = Material::JELLY;
    let mut jelly = bed::<D3>(&gpu, jelly, [16, 24, 16], block, -9.81, time);
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = time;
    let mut add = |height: f32, density: f32| {
        world.insert(
            RigidBodyBuilder::dynamic().translation(Vector::new(0.32, height, 0.32)),
            ColliderBuilder::cuboid(0.12, 0.06, 0.12).density(density),
        )
    };
    let (light, _) = add(0.31, 100.0);
    let (heavy, _) = add(0.431, 400.0);
    let mut treads = dim3::Treads::new();
    for body in [light, heavy] {
        treads.add(&world, body).expect("a block is fine");
    }
    let weight = world.bodies[light].mass() + world.bodies[heavy].mass();
    let (mut push, mut apart) = (0.0, 0.0_f32);
    let mut heights = vec![];
    for i in 0..180 {
        treads
            .step(&gpu, &mut world, &mut jelly)
            .expect("the step works");
        let [low, high] = [light, heavy].map(|body| world.bodies[body].translation().y);
        heights.push(low);
        apart = apart.max((high - low - 0.12).abs());
        if i >= 60 {
            push += treads.loads()[0].force.y / 120.0;
        }
    }
    let part = push / (weight * 9.81);
    let steps: Vec<_> = heights.iter().step_by(12).collect();
    println!("the jelly bears {part:.3} of the weight, {apart:.4} m apart, heights {steps:.3?}");
    assert!((part - 1.0).abs() < 0.05);
    assert!(apart < 0.01);
    assert_eq!(treads.loads()[1], dim3::Load::default());
}

/// How deep a ball falls into sand, for a step of this length.
fn crater(time: f32, density: f32) -> [f32; 2] {
    use dim2::bodies::rapier::prelude::*;
    let gpu = device();
    let block = [[0.0; 3], [1.2, 0.48, 0.0]];
    let mut sand = bed::<D2>(&gpu, Material::SAND, [30, 32, 1], block, -9.81, time);
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = time;
    let (ball, _) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.61, 0.65))
            .linvel(Vector::new(0.0, -4.0)),
        ColliderBuilder::ball(0.12).density(density),
    );
    let mut treads = dim2::Treads::new();
    treads.add(&world, ball).expect("a ball is fine");
    let mut deepest = f32::INFINITY;
    for _ in 0..(0.6 / time).round() as u32 {
        treads
            .step(&gpu, &mut world, &mut sand)
            .expect("the step works");
        deepest = deepest.min(world.bodies[ball].translation().y);
    }
    [deepest, world.bodies[ball].translation().y].map(|height| 0.6 - height)
}

#[test]
fn long_steps_dig_the_same_holes() {
    // The heavier one is deep inside, and the lighter one hardly leaves a mark.
    std::thread::scope(|scope| {
        for density in [100.0, 2500.0] {
            scope.spawn(move || {
                let depths =
                    [1.0 / 60.0, 1.0 / 120.0, 1.0 / 480.0].map(|time| crater(time, density));
                println!("density {density}: the deepest and the last depth are {depths:.4?}");
                let off = |a: f32, b: f32| (a - b).abs() / 0.12;
                assert!(depths.iter().all(|d| off(d[0], depths[2][0]) < 0.06));
                assert!(depths.iter().all(|d| off(d[1], depths[2][1]) < 0.06));
            });
        }
    });
}

/// Bodies that don't move, or move as the program says, feel matter too.
#[test]
fn a_table_bears_what_is_on_it() {
    use dim2::bodies::rapier::prelude::*;
    let gpu = device();
    let time = 0.005;
    let block = [[0.4, 0.4, 0.0], [0.6, 0.6, 0.0]];
    let mut jelly = bed::<D2>(&gpu, Material::JELLY, [32, 24, 1], block, -9.81, time);
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = time;
    let lift = RigidBodyBuilder::kinematic_velocity_based()
        .translation(Vector::new(0.7, 0.3))
        .linvel(Vector::new(0.0, 0.05));
    let top = ColliderBuilder::cuboid(0.45, 0.05).translation(Vector::new(0.0, 0.05));
    let (table, _) = world.insert(lift, top);
    let mut treads = dim2::Treads::new();
    treads.add(&world, table).expect("a table is fine");
    let mut mean = [0.0; 2];
    for i in 0..300 {
        treads
            .step(&gpu, &mut world, &mut jelly)
            .expect("the step works");
        if i >= 100 {
            let load = treads.loads()[0];
            mean[0] += load.force.y / 200.0;
            mean[1] += load.torque / 200.0;
        }
    }
    let weight = 1000.0 * 9.81 * 0.2 * 0.2;
    let height = world.bodies[table].translation().y;
    println!("a table at {height:.3} m feels {mean:?}, and {weight} N are on it");
    assert!((height - 0.375).abs() < 1.0e-4);
    assert!((mean[0] / -weight - 1.0).abs() < 0.03);
    // The jelly is 0.2 m to the left.
    assert!((mean[1] / (0.2 * weight) - 1.0).abs() < 0.03);
}

#[test]
fn what_matter_cannot_take_is_an_error() {
    use dim2::bodies::rapier::prelude::*;
    use dim2::{TreadError, Treads};
    let gpu = device();
    let time = 0.005;
    let block = [[0.4, 0.4, 0.0], [0.6, 0.6, 0.0]];
    let mut sand = bed::<D2>(&gpu, Material::SAND, [24, 24, 1], block, 0.0, time);
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = 1.03 * time;
    let mut treads = Treads::new();
    let bare = world.bodies.insert(RigidBodyBuilder::dynamic());
    let line = ColliderBuilder::segment(Vector::ZERO, Vector::new(0.1, 0.0));
    let (line, _) = world.insert(RigidBodyBuilder::dynamic(), line);
    let (ball, _) = world.insert(RigidBodyBuilder::dynamic(), ColliderBuilder::ball(0.1));
    let none = treads.add(&world, bare);
    assert!(matches!(none, Err(TreadError::NoShape)));
    let strange = treads.add(&world, line);
    assert!(matches!(strange, Err(TreadError::Shape(_))));
    // Nothing is in the matter yet, which is fine.
    world.integration_parameters.dt = time;
    treads
        .step(&gpu, &mut world, &mut sand)
        .expect("the step works");
    treads.add(&world, ball).expect("a ball is fine");
    world.integration_parameters.dt = 1.03 * time;
    let uneven = treads.step(&gpu, &mut world, &mut sand);
    assert!(matches!(uneven, Err(TreadError::TimeStep { .. })));
    world.integration_parameters.dt = time;
    world.remove_body(ball);
    let gone = treads.step(&gpu, &mut world, &mut sand);
    assert!(matches!(gone, Err(TreadError::Body(0))));
}
