//! Bodies on the GPU in 3D. The scenes in `shared` run in 2D as well.

#![cfg(feature = "dim3-gpu")]

use ferron_bodies::dim3::Totals;
use ferron_bodies::dim3::gpu::{GpuBodies, GpuBodiesError, Programs, Room, required_limits};
use ferron_bodies::dim3::rapier::prelude::*;

#[path = "shared/gpu.rs"]
mod shared;
use shared::{GPU, PROGRAMS};

/// The moment of inertia of a ball, divided by its mass and the square of its radius.
const ROUND: f64 = 2.0 / 5.0;

/// A point in the plane of the scene.
fn at(x: f32, y: f32) -> Vector {
    Vector::new(x, y, 0.0)
}

fn cuboid(half: f32) -> ColliderBuilder {
    ColliderBuilder::cuboid(half, half, half)
}

/// A plate that is 1 high.
fn plate(half: f32) -> ColliderBuilder {
    ColliderBuilder::cuboid(half, 0.5, half)
}

/// A slab with its top at a height of 0.
fn slab() -> ColliderBuilder {
    ColliderBuilder::cuboid(100.0, 5.0, 100.0).translation(at(0.0, -5.0))
}

/// A hinge in the plane of the scene.
fn hinge() -> RevoluteJointBuilder {
    RevoluteJointBuilder::new(Vector::Z)
}

/// The corners of something that isn't flat.
fn corners() -> [Vector; 4] {
    [Vector::ZERO, Vector::X, Vector::Y, Vector::Z]
}

/// Nexus leaves out that a body which isn't round changes its axis while it spins. The steps
/// around it put that back, as well as the ones for Rapier do.
#[test]
fn free_bodies_spin_as_with_rapier() {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    for i in 0..20_u8 {
        let along = f32::from(i) * 10.0;
        let body = RigidBodyBuilder::dynamic()
            .translation(at(along, 0.0))
            .rotation(Vector::new(0.1, 0.2, 0.3) * f32::from(i))
            .angvel(Vector::new(0.05, 1.0, 0.3) * f32::from(i));
        let shape = ColliderBuilder::cuboid(0.1, 0.3, 0.5);
        world.insert(body.can_sleep(false), shape);
    }
    let before = Totals::of(&world);
    let mut expected = PhysicsWorld::new();
    expected.gravity = Vector::ZERO;
    expected.bodies = world.bodies.clone();
    expected.colliders = world.colliders.clone();
    let mut bodies =
        GpuBodies::new(&GPU, &PROGRAMS, &world, Room::for_pile(&world)).expect("accepted");
    for _ in 0..120 {
        bodies.step(&GPU).expect("submit a step");
        ferron_bodies::dim3::step(&mut expected);
    }
    bodies.read_back(&GPU, &mut world).expect("enough room");
    let after = Totals::of(&world);
    let energy = after.kinetic_energy / before.kinetic_energy - 1.0;
    let turned = (after.angular_momentum - before.angular_momentum).length();
    let momentum = turned / before.angular_momentum.length();
    let pairs = world.bodies.iter().zip(expected.bodies.iter());
    let off = pairs
        .map(|((_, a), (_, b))| a.rotation().angle_between(*b.rotation()))
        .fold(0.0, f32::max);
    println!("energy off by {energy:.1e}, angular momentum by {momentum:.1e}, angle by {off:.1e}");
    assert!(energy.abs() < 1e-4 && momentum < 1e-4);
    assert!(off < 5e-3);
}
