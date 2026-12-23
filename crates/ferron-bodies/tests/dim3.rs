//! How well bodies follow the laws of motion in 3D. The scenes in `shared` run in 2D as well.

#![cfg(feature = "dim3")]

use ferron_bodies::dim3::rapier::prelude::*;
use ferron_bodies::dim3::{Totals, step};

#[path = "shared/scenes.rs"]
mod shared;

/// The moment of inertia of a ball, divided by its mass and the square of its radius.
const ROUND: f64 = 2.0 / 5.0;

/// A point in the plane of the scene.
fn at(x: f32, y: f32) -> Vector {
    Vector::new(x, y, 0.0)
}

/// Turning in the plane of the scene.
fn spinning(speed: f32) -> AngVector {
    Vector::new(0.0, 0.0, speed)
}

fn speed_of_spin(body: &RigidBody) -> f32 {
    body.angvel().z
}

fn cuboid(half: f32) -> ColliderBuilder {
    ColliderBuilder::cuboid(half, half, half)
}

/// A flat floor at a height of 0.
fn floor() -> ColliderBuilder {
    ColliderBuilder::cuboid(1000.0, 10.0, 1000.0).translation(at(0.0, -10.0))
}

fn jelly(middle: Vector) -> SoftBodyBuilder {
    SoftBodyBuilder::cuboid(middle, Vector::splat(0.5), 4, 4, 4)
}

/// A hinge in the plane of the scene.
fn hinge() -> RevoluteJointBuilder {
    RevoluteJointBuilder::new(Vector::Z)
}

/// The state of the scene in `shared::pile` after five seconds, on every machine.
const PILE: u64 = 0x2da0_6d3c_4733_931b;

/// A body that nothing acts on.
fn free(half: Vector, spin: Vector) -> (PhysicsWorld, RigidBodyHandle) {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    let (body, _) = world.insert(
        RigidBodyBuilder::dynamic().angvel(spin).can_sleep(false),
        ColliderBuilder::cuboid(half.x, half.y, half.z),
    );
    (world, body)
}

/// How far the energy is from what it was, and the angular momentum, as a part of what they were.
fn lost(before: &Totals, after: &Totals) -> [f32; 2] {
    let turned = after.angular_momentum - before.angular_momentum;
    [
        (after.energy() / before.energy() - 1.0).abs(),
        turned.length() / before.angular_momentum.length(),
    ]
}

/// The axis of a symmetric top goes around the angular momentum at a rate of L / I, where I is
/// the moment of inertia around the short axes.
#[test]
fn a_free_top_wobbles_as_calculated() {
    let half = Vector::new(0.1, 0.4, 0.1);
    for speed in [1.0, 4.0, 20.0] {
        let (mut world, body) = free(half, Vector::new(0.5, 2.0, 0.0) * speed);
        let before = Totals::of(&world);
        let own = world.bodies[body].mass_properties().local_mprops;
        let expected = before.angular_momentum.length() / own.principal_inertia().x;
        let axis = before.angular_momentum.normalize();
        // The part of the top's axis that goes around.
        let side = |world: &PhysicsWorld| {
            let top = *world.bodies[body].rotation() * Vector::Y;
            top - axis * top.dot(axis)
        };
        let first = side(&world).normalize();
        let second = axis.cross(first);
        let (mut angle, mut last) = (0.0, 0.0);
        for _ in 0..600 {
            step(&mut world);
            let now = side(&world);
            let now = libm::atan2f(now.dot(second), now.dot(first));
            angle += (now - last).rem_euclid(std::f32::consts::TAU);
            last = now;
        }
        let rate = angle / (600.0 * world.integration_parameters.dt);
        let [energy, momentum] = lost(&before, &Totals::of(&world));
        println!(
            "speed {speed}: goes around at {rate:.5}, expected {expected:.5}, energy off by \
             {energy:.1e}, angular momentum by {momentum:.1e}"
        );
        assert!((rate / expected - 1.0).abs() < 1e-4);
        assert!(energy < 1e-4 && momentum < 1e-4);
    }
}

/// A body that spins around its middle axis turns over again and again. Euler's equations say
/// when, with an elliptic integral.
#[test]
fn a_racket_turns_over_on_time() {
    let (mut world, body) = free(Vector::new(0.1, 0.3, 0.5), Vector::new(0.05, 5.0, 0.0));
    let before = Totals::of(&world);
    let own = world.bodies[body].mass_properties().local_mprops;
    let mut inertia = own.principal_inertia().to_array().map(f64::from);
    inertia.sort_by(f64::total_cmp);
    let [mut a, b, mut c] = inertia;
    let twice = 2.0 * f64::from(before.kinetic_energy);
    let squared = f64::from(before.angular_momentum.length_squared());
    if squared < twice * b {
        (a, c) = (c, a);
    }
    let rate = ((c - b) * (squared - twice * a) / (a * b * c)).sqrt();
    let modulus = (b - a) * (twice * c - squared) / ((c - b) * (squared - twice * a));
    let expected = std::f64::consts::PI / shared::agm(1.0, (1.0 - modulus).sqrt()) / rate;

    let dt = f64::from(world.integration_parameters.dt);
    let mut turns = vec![];
    let along = |world: &PhysicsWorld| {
        let body = &world.bodies[body];
        f64::from((body.rotation().inverse() * body.angvel()).y)
    };
    let mut last = along(&world);
    for i in 1..=3600 {
        step(&mut world);
        let now = along(&world);
        if last * now < 0.0 {
            turns.push((f64::from(i) - now / (now - last)) * dt);
        }
        last = now;
    }
    let period = (turns[turns.len() - 1] - turns[0]) / (turns.len() - 1) as f64;
    let [energy, momentum] = lost(&before, &Totals::of(&world));
    println!(
        "{} turns, one each {period:.5} s, expected {expected:.5}, energy off by {energy:.1e}, \
         angular momentum by {momentum:.1e}",
        turns.len()
    );
    assert!((period / expected - 1.0).abs() < 1e-3);
    assert!(energy < 1e-4 && momentum < 1e-4);
}

/// A spinning top that stands at an angle goes around instead of falling. At just the right
/// rate it also stays at the same height.
#[test]
fn a_spinning_top_goes_around() {
    for (finer, close) in [(1.0, 0.02), (4.0, 0.006)] {
        let [rate, off] = steady_top(finer);
        println!("{finer} times finer: goes around x{rate:.4}, height off by up to {off:.1e}");
        assert!((rate - 1.0).abs() < close);
        assert!(off < 2e-3);
    }
}

/// The rate of the top as a part of what it should be, and how much it moves up and down.
fn steady_top(finer: f32) -> [f32; 2] {
    let (tilt, arm, spin) = (0.5, 0.5, 40.0);
    let (sin, cos) = libm::sincosf(tilt);
    let lean = Rotation::from_rotation_z(-tilt);
    let axis = Vector::new(sin, cos, 0.0);
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt /= finer;
    let foot = world.insert_body(RigidBodyBuilder::fixed());
    let body = RigidBodyBuilder::dynamic().pose(Pose::from_parts(axis * arm, lean));
    let disc = ColliderBuilder::cylinder(0.05, 0.5).mass(1.0);
    let (top, _) = world.insert(body.can_sleep(false), disc);
    let joint = SphericalJointBuilder::new().local_anchor2(Vector::Y * -arm);
    world.insert_impulse_joint(foot, top, joint);

    // Gravity turns the angular momentum around the vertical axis at this rate.
    let own = world.bodies[top].mass_properties().local_mprops;
    let inertia = own.principal_inertia();
    let a = (inertia.x + arm * arm) * cos;
    let b = inertia.y * spin;
    let expected = (b - (b * b - 4.0 * a * 9.81 * arm).sqrt()) / (2.0 * a);
    let spin = axis * spin + (Vector::Y - axis * cos) * expected;
    world.bodies[top].set_angvel(spin, true);
    world.bodies[top].set_linvel(spin.cross(axis * arm), true);

    let (mut angle, mut last, mut off) = (0.0, 0.0, 0.0_f32);
    for _ in 0..(600.0 * finer) as u32 {
        step(&mut world);
        let at = world.bodies[top].translation();
        off = off.max((at.y - arm * cos).abs());
        let now = libm::atan2f(-at.z, at.x);
        angle += (now - last + 0.5).rem_euclid(std::f32::consts::TAU) - 0.5;
        last = now;
    }
    [angle / 10.0 / expected, off]
}

fn size(spin: AngVector) -> f32 {
    spin.length()
}

/// Where a body is and how it moves.
fn numbers(body: &RigidBody) -> [f32; 13] {
    let (at, turn) = (body.translation().to_array(), body.rotation().to_array());
    let (speed, spin) = (body.linvel().to_array(), body.angvel().to_array());
    let mut numbers = [0.0; 13];
    let all = at.into_iter().chain(turn).chain(speed).chain(spin);
    numbers.iter_mut().zip(all).for_each(|(a, b)| *a = b);
    numbers
}
