//! The scenes in space.

pub use ferron_bodies::dim3::{Totals, gpu, rapier, step};

use std::f32::consts::TAU;

use ferron_core::Rng;
use ferron_core::glam::Vec3;
use ferron_view::camera::Camera;
use ferron_view::palette;
use ferron_view::solids::Mesh;

use super::{HIDDEN, Look, Preset, WHEEL, scene};
use crate::studio::simulation::Scene;
use crate::studio::view::{Hand, View};
use rapier::prelude::*;

#[expect(
    clippy::duplicate_mod,
    reason = "the same code for the vectors of 2D and of 3D"
)]
#[path = "shared.rs"]
mod shared;

pub use shared::{Stage, paint};

const AXES: (&[JointAxis], &[JointAxis]) = (
    &[JointAxis::LinX, JointAxis::LinY, JointAxis::LinZ],
    &[JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ],
);

pub const SCENES: &[Scene] = &[
    scene("pyramid-3d", "Pyramid 3D", "Pyramid", "3D"),
    scene("pile-3d", "Pile 3D", "Pile", "3D"),
    scene("bridge-3d", "Bridge 3D", "Bridge", "3D"),
    scene("soft-3d", "Soft 3D", "Soft Bodies", "3D"),
    scene("wrecking-3d", "Wrecking Ball", "Wrecking Ball", "3D"),
    scene("ragdolls-3d", "Ragdolls", "Ragdolls", "3D"),
    scene("spin-3d", "Free Spin", "Free Spin", "3D"),
];

pub const PRESETS: &[Preset<Stage>] = &[
    Preset {
        build: pyramid,
        view: || orbit([0.0, 1.9, 0.0], 12.0, 0.6, 0.28, true),
        count: 385,
        most: 10_000,
        most_on_gpu: 50_000,
        growth: 1.0 / 3.0,
        floor: Some(0.0),
        reach: 9.0,
        ..Preset::PLAIN
    },
    Preset {
        build: pile,
        view: || orbit([0.0, 1.0, 0.0], 17.0, 0.6, 0.4, true),
        count: 500,
        most: 10_000,
        most_on_gpu: 50_000,
        growth: 1.0 / 3.0,
        floor: Some(0.0),
        reach: 11.0,
        ..Preset::PLAIN
    },
    Preset {
        build: bridge,
        view: || orbit([0.0, 2.2, 0.0], 16.0, 0.5, 0.3, true),
        count: 60,
        most: 1000,
        floor: Some(0.0),
        reach: 11.0,
        ..Preset::PLAIN
    },
    Preset {
        build: soft,
        view: || orbit([0.0, 1.6, 0.0], 11.0, 0.6, 0.35, true),
        count: 24,
        most: 200,
        floor: Some(0.0),
        reach: 8.0,
        ..Preset::PLAIN
    },
    Preset {
        build: wrecking,
        view: || orbit([0.0, 2.8, 0.0], 17.0, 0.75, 0.22, true),
        count: 300,
        most: 5000,
        things: "Bricks",
        floor: Some(0.0),
        reach: 12.0,
        ..Preset::PLAIN
    },
    Preset {
        build: ragdolls,
        view: || orbit([0.0, 1.0, -0.4], 14.0, 5.6, 0.35, true),
        count: 24,
        most: 400,
        things: "Dolls",
        floor: Some(0.0),
        reach: 11.0,
        ..Preset::PLAIN
    },
    Preset {
        build: spin,
        view: || orbit([0.0, 0.0, 0.0], 12.0, 0.35, 0.3, false),
        count: 12,
        most: 400,
        gravity: 0.0,
        reach: 8.0,
        ..Preset::PLAIN
    },
];

fn orbit(target: [f32; 3], distance: f32, azimuth: f32, elevation: f32, floor: bool) -> View {
    let camera = Camera::Orbit {
        target: Vec3::from_array(target),
        distance,
        azimuth,
        elevation,
        fov: 0.7,
    };
    let view = View::new(camera, 1.0..=200.0);
    if floor { view.above_floor() } else { view }
}

fn wide(v: Vector) -> Vec3 {
    Vec3::from_array(v.to_array())
}

fn narrow(v: Vec3) -> Vector {
    Vector::from_array(v.to_array())
}

fn quaternion(turn: Rotation) -> [f32; 4] {
    turn.to_array()
}

/// The meshes that fit things of every size, in the order of [`form`].
fn meshes() -> Vec<Mesh> {
    vec![
        Mesh::ball(),
        Mesh::cuboid(),
        Mesh::capsule(),
        Mesh::cylinder(),
        Mesh::cone(),
    ]
}

fn form(shape: &SharedShape) -> Option<usize> {
    match shape.as_typed_shape() {
        TypedShape::Ball(_) => Some(0),
        TypedShape::Cuboid(_) => Some(1),
        TypedShape::Capsule(_) => Some(2),
        TypedShape::Cylinder(_) => Some(3),
        TypedShape::Cone(_) => Some(4),
        _ => None,
    }
}

/// The mesh for any other shape.
fn mesh(shape: &SharedShape) -> Mesh {
    match shape.as_typed_shape() {
        TypedShape::ConvexPolyhedron(stone) => {
            let (corners, triangles) = stone.to_trimesh();
            let corners: Vec<_> = corners.iter().map(|p| p.to_array()).collect();
            Mesh::faceted(&corners, &triangles)
        }
        _ => Mesh::default(),
    }
}

/// How to draw a shape, or each part of one.
fn look(shape: &SharedShape, own: Pose, looks: &mut Vec<(SharedShape, Look<Pose>)>) {
    let mut place = own;
    let (half, radius) = match shape.as_typed_shape() {
        TypedShape::Compound(all) => {
            for (part, shape) in all.shapes() {
                look(shape, own * *part, looks);
            }
            return;
        }
        TypedShape::Ball(ball) => ([0.0; 3], ball.radius),
        TypedShape::Cuboid(cuboid) => {
            let radius = (cuboid.half_extents.min_element() * 0.15).min(0.03);
            (cuboid.half_extents.map(|x| x - radius).to_array(), radius)
        }
        TypedShape::Capsule(capsule) => {
            let segment = capsule.segment;
            let along = segment.b - segment.a;
            // The mesh goes along y.
            let turn = Rotation::from_rotation_arc(Vector::Y, along.normalize_or(Vector::Y));
            place = own * Pose::from_parts(segment.a.midpoint(segment.b), turn);
            ([0.0, along.length() / 2.0, 0.0], capsule.radius)
        }
        TypedShape::Cylinder(it) => ([it.radius, it.half_height, it.radius], 0.0),
        TypedShape::Cone(it) => ([it.radius, it.half_height, it.radius], 0.0),
        _ => ([1.0; 3], 0.0),
    };
    let look = Look {
        own: place,
        half,
        radius,
        border: 0.0,
    };
    looks.push((shape.clone(), look));
}

/// What a soft body looks like with its particles in some places.
fn skin(body: &SoftBody, places: &[Vector]) -> Mesh {
    let corners: Vec<_> = places.iter().map(|p| p.to_array()).collect();
    Mesh::smooth(&corners, body.boundary())
}

/// What a hand is on, and where.
fn pick(world: &PhysicsWorld, hand: Hand) -> Option<(ColliderHandle, Vector)> {
    let ray = Ray::new(narrow(hand.at), narrow(hand.along));
    let movable = |_: ColliderHandle, collider: &Collider| {
        let parent = collider.parent().map(|parent| &world.bodies[parent]);
        parent.is_some_and(|body| body.is_dynamic() || collider.deformable_mesh_ref().is_some())
    };
    let filter = QueryFilter::default().predicate(&movable);
    let (collider, far) = world.cast_ray(&ray, 1000.0, true, filter)?;
    Some((collider, ray.point_at(far)))
}

/// The top of it is at a height of 0. The studio draws its own.
fn floor(world: &mut PhysicsWorld) {
    let floor = ColliderBuilder::cuboid(1000.0, 50.0, 1000.0)
        .translation(Vector::new(0.0, -50.0, 0.0))
        .user_data(HIDDEN);
    world.insert_collider(floor, None);
}

/// A colour of the wheel for a number from 0 to 1.
fn wheel(part: f32) -> u128 {
    let colours = palette::wheel::<WHEEL>();
    paint(colours[(part * WHEEL as f32) as usize % WHEEL])
}

/// A direction in which nothing is special.
fn any_turn(rng: &mut Rng) -> Rotation {
    // Shoemake's method.
    let [a, b, c] = [(); 3].map(|()| rng.next_f32());
    let [near, far] = [libm::sqrtf(1.0 - a), libm::sqrtf(a)];
    let ((sin_b, cos_b), (sin_c, cos_c)) = (libm::sincosf(b * TAU), libm::sincosf(c * TAU));
    Rotation::from_xyzw(near * sin_b, near * cos_b, far * sin_c, far * cos_c)
}

/// Boxes in square layers, each one smaller than the one below.
fn pyramid(world: &mut PhysicsWorld, count: u32, _rng: &mut Rng) {
    const SIDE: f32 = 0.5;
    floor(world);
    let mut side = 1;
    while side * (side + 1) * (2 * side + 1) / 6 < count {
        side += 1;
    }
    let (mut left, mut height, all) = (count, 0.0, side as f32);
    while left > 0 {
        let some = (side * side).min(left);
        for i in 0..some {
            let along = |i: u32| (i as f32 - (side - 1) as f32 / 2.0) * SIDE * 1.02;
            let place = Vector::new(along(i % side), height + SIDE / 2.0, along(i / side));
            let body = RigidBodyBuilder::dynamic()
                .translation(place)
                .user_data(wheel(side as f32 / all * 0.8));
            let half = SIDE / 2.0;
            world.insert(body, ColliderBuilder::cuboid(half, half, half));
        }
        left -= some;
        side -= 1;
        height += SIDE;
    }
}

/// Something with a size of about 1, scaled. `kind` is any number.
fn thing(kind: u32, size: f32, stones: &[SharedShape]) -> ColliderBuilder {
    match kind % 8 {
        0 => ColliderBuilder::cuboid(0.4 * size, 0.4 * size, 0.4 * size),
        1 => ColliderBuilder::ball(0.45 * size),
        2 => ColliderBuilder::capsule_y(0.3 * size, 0.25 * size),
        3 => ColliderBuilder::cylinder(0.35 * size, 0.4 * size),
        4 => ColliderBuilder::cone(0.45 * size, 0.45 * size),
        5 => ColliderBuilder::cuboid(0.65 * size, 0.15 * size, 0.35 * size),
        6 => {
            // Three crossed bars.
            let bar = |along: Vector| {
                let end = along * 0.4 * size;
                (Pose::IDENTITY, SharedShape::capsule(-end, end, 0.13 * size))
            };
            ColliderBuilder::compound(vec![bar(Vector::X), bar(Vector::Y), bar(Vector::Z)])
        }
        _ => ColliderBuilder::new(stones[(kind / 8) as usize % stones.len()].clone()),
    }
}

/// Lumps with flat sides.
fn stones(size: f32, rng: &mut Rng) -> Vec<SharedShape> {
    (0..6)
        .filter_map(|_| {
            let points: Vec<_> = (0..14)
                .map(|_| any_turn(rng) * Vector::X * (0.4 + 0.15 * rng.next_f32()) * size)
                .collect();
            SharedShape::convex_hull(&points)
        })
        .collect()
}

/// Drop `count` things in a column with a square base.
fn drop_all(world: &mut PhysicsWorld, count: u32, across: u32, low: f32, rng: &mut Rng) {
    const APART: f32 = 0.85;
    let stones = stones(0.7, rng);
    for i in 0..count {
        let [column, line, layer] = [i % across, i / across % across, i / across / across];
        let mut along = |i: u32| {
            let off = 0.3 * (rng.next_f32() - 0.5);
            (i as f32 + off - (across - 1) as f32 / 2.0) * APART
        };
        let place = Vector::new(along(column), low + layer as f32 * APART, along(line));
        let body = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(place, any_turn(rng)))
            .user_data(wheel(rng.next_f32()));
        world.insert(body, thing(rng.below(48), 0.7, &stones));
    }
}

/// All kinds of things that fall in a heap.
fn pile(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    floor(world);
    let across = libm::ceilf(libm::cbrtf(count as f32) * 0.75).max(1.0);
    drop_all(world, count, across as u32, 0.6, rng);
}

/// Planks on ropes between two blocks, and things that fall on them.
fn bridge(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    const PLANKS: u16 = 20;
    const LONG: f32 = 0.5;
    const HIGH: f32 = 3.0;
    floor(world);
    let half = f32::from(PLANKS) * LONG / 2.0;
    let [left, right] = [-1.0, 1.0].map(|side| {
        let block = Vector::new(side * (half + 1.0), HIGH / 2.0, 0.0);
        let block = RigidBodyBuilder::fixed().translation(block);
        world
            .insert(block, ColliderBuilder::cuboid(1.0, HIGH / 2.0, 1.4))
            .0
    });
    let hold = |world: &mut PhysicsWorld, (last, end): (_, Vector), next, start: Vector| {
        for z in [-1.0, 1.0] {
            let joint = SphericalJointBuilder::new()
                .local_anchor1(end + Vector::Z * z)
                .local_anchor2(start + Vector::Z * z)
                .contacts_enabled(false);
            world.insert_impulse_joint(last, next, joint);
        }
    };
    let mut last = (left, Vector::new(1.0, HIGH / 2.0 - 0.08, 0.0));
    for i in 0..PLANKS {
        let x = (f32::from(i) + 0.5) * LONG - half;
        let plank = RigidBodyBuilder::dynamic()
            .translation(Vector::new(x, HIGH - 0.08, 0.0))
            .user_data(paint([0.36, 0.2, 0.09]));
        let shape = ColliderBuilder::cuboid(LONG / 2.0 - 0.02, 0.08, 1.2).density(2.0);
        let (plank, _) = world.insert(plank, shape);
        hold(world, last, plank, Vector::new(-LONG / 2.0, 0.0, 0.0));
        last = (plank, Vector::new(LONG / 2.0, 0.0, 0.0));
    }
    hold(
        world,
        last,
        right,
        Vector::new(-1.0, HIGH / 2.0 - 0.08, 0.0),
    );
    let stones = stones(0.7, rng);
    for i in 0..count {
        let [x, z] = [1.3 * half, 1.2].map(|wide| (rng.next_f32() - 0.5) * wide);
        let place = Vector::new(x, HIGH + 1.0 + i as f32 * 0.15, z);
        let body = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(place, any_turn(rng)))
            .user_data(wheel(rng.next_f32()));
        world.insert(body, thing(rng.below(48), 0.7, &stones));
    }
}

/// A cloth that is held at its corners, with jelly, balloons and boxes that fall on it.
fn soft(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    const SIDE: usize = 21;
    const WIDE: f32 = 5.0;
    const HIGH: f32 = 2.4;
    floor(world);
    let apart = WIDE / (SIDE - 1) as f32;
    let start = Vector::new(-WIDE / 2.0, HIGH, -WIDE / 2.0);
    let corners = [0, SIDE - 1, SIDE * (SIDE - 1), SIDE * SIDE - 1];
    let [du, dv] = [Vector::X, Vector::Z].map(|axis| axis * apart);
    let cloth = SoftBodyBuilder::cloth(start, du, dv, SIDE, SIDE)
        .mass(4.0)
        .pinned_particles(corners.map(|i| i as u32))
        .user_data(paint([0.5, 0.52, 0.6]));
    world.insert_soft_body(cloth);
    for [x, z] in [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]] {
        let post = Vector::new(x * (WIDE / 2.0 + 0.1), HIGH / 2.0, z * (WIDE / 2.0 + 0.1));
        world.insert_collider(
            ColliderBuilder::cylinder(HIGH / 2.0, 0.07).translation(post),
            None,
        );
    }
    for i in 0..count {
        let [column, line, layer] = [i % 3, i / 3 % 3, i / 9];
        let mut along = |i: u32| (i as f32 - 1.0 + 0.2 * (rng.next_f32() - 0.5)) * 1.2;
        let place = Vector::new(along(column), HIGH + 0.8 + layer as f32 * 1.2, along(line));
        let colour = wheel(rng.next_f32());
        let half = Vector::splat(0.35);
        match (i + layer) % 3 {
            0 => {
                let jelly = SoftBodyBuilder::cuboid(place, half, 4, 4, 4)
                    .mass(0.7)
                    .softness(SpringCoefficients::new(6.0, 0.6))
                    .user_data(colour);
                world.insert_soft_body(jelly);
            }
            1 => {
                // Its resistance to bending would depend on the C library. A thin skin has little.
                let balloon = SoftBodyBuilder::sphere(place, 0.42, 2)
                    .dihedrals(vec![])
                    .mass(0.4)
                    .user_data(colour);
                world.insert_soft_body(balloon);
            }
            _ => {
                let body = RigidBodyBuilder::dynamic()
                    .pose(Pose::from_parts(place, any_turn(rng)))
                    .user_data(colour);
                world.insert(body, ColliderBuilder::cuboid(half.x, half.y, half.z));
            }
        }
    }
}

/// A wall, and a heavy ball on a chain that swings into it.
fn wrecking(world: &mut PhysicsWorld, count: u32, _rng: &mut Rng) {
    const BRICK: Vector = Vector::new(0.25, 0.125, 0.125);
    const LINKS: u16 = 12;
    const LINK: f32 = 0.5;
    floor(world);
    let across = (libm::sqrtf(count as f32 * 0.8) as u32).max(1);
    for i in 0..count {
        let (column, row) = (i % across, i / across);
        // A little less than half a brick, or those at the ends would tip over.
        let shift = if row % 2 == 0 { 0.0 } else { 0.8 * BRICK.x };
        let x = (column as f32 - across as f32 / 2.0) * BRICK.x * 2.01 + shift;
        let place = Vector::new(x, (row as f32 * 2.0 + 1.0) * BRICK.y, 0.0);
        let colour = [0.42, 0.13, 0.07].map(|c| c * (0.8 + 0.1 * (i * 7 % 5) as f32));
        let brick = RigidBodyBuilder::dynamic()
            .translation(place)
            .user_data(paint(colour));
        world.insert(brick, ColliderBuilder::cuboid(BRICK.x, BRICK.y, BRICK.z));
    }
    // The ball starts to the side, and hits the wall when it is lowest.
    let hook = Vector::new(0.0, f32::from(LINKS) * LINK + 2.0, 1.0);
    let (sin, cos) = libm::sincosf(1.1);
    let along = Vector::new(0.0, -cos, sin);
    let turn = Rotation::from_rotation_arc(Vector::Y, -along);
    // A multibody starts with all of its joints straight, so what it hangs from is turned as well.
    let mut last = world.insert_body(RigidBodyBuilder::fixed().pose(Pose::from_parts(hook, turn)));
    let mut end = Vector::ZERO;
    let mut hang = |world: &mut PhysicsWorld, collider: ColliderBuilder, from: f32, half: f32| {
        let middle = hook + along * (from + half);
        let body = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(middle, turn))
            .can_sleep(false)
            .user_data(paint([0.2, 0.21, 0.24]));
        let (body, _) = world.insert(body, collider);
        let joint = SphericalJointBuilder::new()
            .local_anchor1(end)
            .local_anchor2(Vector::Y * half)
            .contacts_enabled(false);
        // Joints of a multibody can't come apart, however heavy the ball is.
        world.insert_multibody_joint(last, body, joint);
        (last, end) = (body, Vector::Y * -half);
    };
    for i in 0..LINKS {
        let link = ColliderBuilder::capsule_y(LINK / 2.0 - 0.07, 0.07).density(4.0);
        hang(world, link, f32::from(i) * LINK, LINK / 2.0);
    }
    let ball = ColliderBuilder::ball(0.6).density(8.0);
    hang(world, ball, f32::from(LINKS) * LINK, 0.6);
}

/// Dolls that fall down some stairs.
fn ragdolls(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    const STAIRS: u16 = 8;
    floor(world);
    for i in 0..STAIRS {
        let high = f32::from(STAIRS - i) * 0.3;
        let place = Vector::new(0.0, high / 2.0, (f32::from(i) - 6.0) * 0.6);
        let stair = ColliderBuilder::cuboid(3.0, high / 2.0, 0.3).translation(place);
        world.insert_collider(stair, None);
    }
    for i in 0..count {
        let [column, layer] = [i % 4, i / 4];
        let place = Vector::new(
            (column as f32 - 1.5) * 1.4 + 0.3 * (rng.next_f32() - 0.5),
            4.0 + layer as f32 * 1.6,
            -3.2 + 0.6 * rng.next_f32(),
        );
        doll(
            world,
            Pose::from_parts(place, any_turn(rng)),
            wheel(rng.next_f32()),
        );
    }
}

/// A person of capsules, with joints that only bend as far as they should, more or less.
fn doll(world: &mut PhysicsWorld, place: Pose, colour: u128) {
    let mut part = |from: [f32; 3], to: [f32; 3], radius: f32, skin: bool| {
        let [a, b] = [from, to].map(Vector::from_array);
        let middle = a.midpoint(b);
        let body = RigidBodyBuilder::dynamic()
            .pose(place * Pose::from_translation(middle))
            .angular_damping(0.4)
            .user_data(if skin {
                paint([0.72, 0.5, 0.36])
            } else {
                colour
            });
        let shape = ColliderBuilder::capsule_from_endpoints(a - middle, b - middle, radius);
        (world.insert(body, shape).0, middle)
    };
    let chest = part([-0.08, 0.3, 0.0], [0.08, 0.3, 0.0], 0.15, false);
    let hips = part([-0.07, 0.0, 0.0], [0.07, 0.0, 0.0], 0.13, false);
    let head = part([0.0, 0.62, 0.0], [0.0, 0.66, 0.0], 0.12, true);
    let mut joints = vec![
        (hips, chest, [0.0, 0.14, 0.0], 0.4),
        (chest, head, [0.0, 0.48, 0.0], 0.5),
    ];
    for side in [-1.0, 1.0] {
        let x = |x: f32| x * side;
        let upper = part([x(0.28), 0.36, 0.0], [x(0.5), 0.36, 0.0], 0.065, false);
        let lower = part([x(0.6), 0.36, 0.0], [x(0.84), 0.36, 0.0], 0.055, true);
        let thigh = part([x(0.1), -0.18, 0.0], [x(0.1), -0.45, 0.0], 0.085, false);
        let shin = part([x(0.1), -0.58, 0.0], [x(0.1), -0.9, 0.0], 0.065, true);
        joints.extend([
            (chest, upper, [x(0.24), 0.36, 0.0], 1.3),
            (upper, lower, [x(0.55), 0.36, 0.0], 1.0),
            (hips, thigh, [x(0.1), -0.12, 0.0], 0.9),
            (thigh, shin, [x(0.1), -0.51, 0.0], 0.8),
        ]);
    }
    for ((a, a_at), (b, b_at), at, most) in joints {
        let at = Vector::from_array(at);
        let mut joint = SphericalJointBuilder::new()
            .local_anchor1(at - a_at)
            .local_anchor2(at - b_at)
            .contacts_enabled(false);
        for axis in AXES.1 {
            joint = joint.limits(*axis, [-most, most]);
        }
        world.insert_impulse_joint(a, b, joint);
    }
}

/// Things that nothing touches, which turn over again and again when they spin around the
/// middle one of their axes.
fn spin(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    const APART: f32 = 1.9;
    let across = libm::ceilf(libm::sqrtf(count as f32 * 1.4)) as u32;
    let rows = count.div_ceil(across);
    for i in 0..count {
        let along = |i: u32, all: u32| (i as f32 - (all - 1) as f32 / 2.0) * APART;
        let place = Vector::new(along(i % across, across), -along(i / across, rows), 0.0);
        let bar = |from: [f32; 3], to: [f32; 3], radius: f32| {
            let [from, to] = [from, to].map(Vector::from_array);
            (Pose::IDENTITY, SharedShape::capsule(from, to, radius))
        };
        let shape = match i % 4 {
            // The handle that a cosmonaut unscrewed.
            0 => ColliderBuilder::compound(vec![
                bar([0.0, -0.55, 0.0], [0.0, 0.55, 0.0], 0.09),
                bar([0.1, 0.0, 0.0], [0.45, 0.0, 0.0], 0.09),
            ]),
            1 => ColliderBuilder::cuboid(0.35, 0.6, 0.06),
            2 => ColliderBuilder::cylinder(0.06, 0.55),
            _ => ColliderBuilder::cuboid(0.12, 0.6, 0.2),
        };
        // The middle one of the three, except for the disc, which wobbles.
        let axis = [Vector::X, Vector::X, Vector::new(0.3, 1.0, 0.0), Vector::Z][i as usize % 4];
        let mut off = || 0.04 * (rng.next_f32() - 0.5);
        let spin = axis * 6.0 + Vector::new(off(), off(), off());
        let body = RigidBodyBuilder::dynamic()
            .translation(place)
            .angvel(spin)
            .can_sleep(false)
            .user_data(wheel(i as f32 / count as f32));
        world.insert(body, shape);
    }
}
