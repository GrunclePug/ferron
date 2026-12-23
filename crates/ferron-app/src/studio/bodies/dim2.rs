//! The scenes on a plane.

pub use ferron_bodies::dim2::{Totals, gpu, rapier, step};

use std::f32::consts::{PI, TAU};

use ferron_core::Rng;
use ferron_core::glam::{Vec2, Vec3};
use ferron_view::camera::Camera;
use ferron_view::palette;
use ferron_view::solids::Mesh;

use super::{Look, Preset, WHEEL, scene};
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

const AXES: (&[JointAxis], &[JointAxis]) =
    (&[JointAxis::LinX, JointAxis::LinY], &[JointAxis::AngX]);

pub const SCENES: &[Scene] = &[
    scene("pyramid-2d", "Pyramid 2D", "Pyramid", "2D"),
    scene("pile-2d", "Pile 2D", "Pile", "2D"),
    scene("bridge-2d", "Bridge 2D", "Bridge", "2D"),
    scene("soft-2d", "Soft 2D", "Soft Bodies", "2D"),
    scene("cradle-2d", "Cradle", "Newton's Cradle", "2D"),
    scene("pendulums-2d", "Pendulums", "Double Pendulums", "2D"),
];

pub const PRESETS: &[Preset<Stage>] = &[
    Preset {
        build: pyramid,
        view: || flat([0.0, 5.3], 13.0),
        count: 210,
        most: 5000,
        most_on_gpu: 50_000,
        growth: 1.0 / 2.0,
        ..Preset::PLAIN
    },
    Preset {
        build: pile,
        view: || flat([0.0, 8.0], 19.0),
        count: 400,
        most: 5000,
        most_on_gpu: 50_000,
        growth: 1.0 / 2.0,
        ..Preset::PLAIN
    },
    Preset {
        build: bridge,
        view: || flat([0.0, 2.0], 15.0),
        count: 60,
        most: 1000,
        ..Preset::PLAIN
    },
    Preset {
        build: soft,
        view: || flat([0.0, 5.0], 12.5),
        count: 24,
        most: 300,
        ..Preset::PLAIN
    },
    Preset {
        build: cradle,
        view: || flat([0.0, 3.4], 9.0),
        count: 5,
        most: 12,
        things: "Balls",
        friction: 0.0,
        bounciness: 1.0,
        steps: 32,
        ..Preset::PLAIN
    },
    Preset {
        build: pendulums,
        view: || flat([0.0, 0.0], 9.0),
        count: 60,
        most: 500,
        things: "Pendulums",
        steps: 16,
        ..Preset::PLAIN
    },
];

fn flat(centre: [f32; 2], height: f32) -> View {
    let camera = Camera::Flat {
        centre: Vec2::from_array(centre),
        height,
    };
    View::new(camera, 1.0..=200.0)
}

fn wide(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, 0.0)
}

fn narrow(v: Vec3) -> Vector {
    Vector::new(v.x, v.y)
}

fn quaternion(turn: Rotation) -> [f32; 4] {
    let (sin, cos) = libm::sincosf(turn.angle() / 2.0);
    [0.0, 0.0, sin, cos]
}

/// The meshes that fit things of every size, in the order of [`form`].
fn meshes() -> Vec<Mesh> {
    vec![Mesh::disc(), Mesh::rectangle(), Mesh::stadium()]
}

fn form(shape: &SharedShape) -> Option<usize> {
    match shape.as_typed_shape() {
        TypedShape::Ball(_) => Some(0),
        TypedShape::Cuboid(_) => Some(1),
        TypedShape::Capsule(_) => Some(2),
        _ => None,
    }
}

/// The mesh for any other shape.
fn mesh(shape: &SharedShape) -> Mesh {
    match shape.as_typed_shape() {
        TypedShape::ConvexPolygon(polygon) => {
            let corners: Vec<_> = polygon.points().iter().map(|p| p.to_array()).collect();
            Mesh::polygon(&corners)
        }
        _ => Mesh::default(),
    }
}

/// How to draw a shape, or each part of one.
fn look(shape: &SharedShape, own: Pose, looks: &mut Vec<(SharedShape, Look<Pose>)>) {
    let look = match shape.as_typed_shape() {
        TypedShape::Compound(all) => {
            for (part, shape) in all.shapes() {
                look(shape, own * *part, looks);
            }
            return;
        }
        TypedShape::Ball(ball) => Look {
            own,
            half: [0.0; 3],
            radius: ball.radius,
            border: border(ball.radius),
        },
        TypedShape::Cuboid(cuboid) => {
            let least = cuboid.half_extents.min_element();
            let radius = (least * 0.2).min(0.06);
            let half = cuboid.half_extents;
            Look {
                own,
                half: [half.x - radius, half.y - radius, 0.0],
                radius,
                border: border(least),
            }
        }
        TypedShape::Capsule(capsule) => {
            let segment = capsule.segment;
            let along = segment.b - segment.a;
            // The mesh goes along y.
            let turn = libm::atan2f(-along.x, along.y);
            Look {
                own: own * Pose::new(segment.a.midpoint(segment.b), turn),
                half: [0.0, along.length() / 2.0, 0.0],
                radius: capsule.radius,
                border: border(capsule.radius),
            }
        }
        _ => Look {
            own,
            half: [1.0; 3],
            radius: 0.0,
            border: border(shape.compute_local_aabb().half_extents().min_element()),
        },
    };
    looks.push((shape.clone(), look));
}

fn border(size: f32) -> f32 {
    (size * 0.14).clamp(0.012, 0.05)
}

/// What a soft body looks like with its particles in some places.
fn skin(body: &SoftBody, places: &[Vector]) -> Mesh {
    let corners: Vec<_> = places.iter().map(|p| p.to_array()).collect();
    let cells: Vec<_> = body.cells().iter().map(|cell| cell.vertices).collect();
    if cells.is_empty() {
        // Only an outline.
        return Mesh::polygon(&corners);
    }
    Mesh::sheet(&corners, &cells, body.boundary())
}

/// What a hand is on, and where.
fn pick(world: &PhysicsWorld, hand: Hand) -> Option<(ColliderHandle, Vector)> {
    let at = narrow(hand.at);
    let movable = |_: ColliderHandle, collider: &Collider| {
        let parent = collider.parent().map(|parent| &world.bodies[parent]);
        parent.is_some_and(|body| body.is_dynamic() || collider.deformable_mesh_ref().is_some())
    };
    let filter = QueryFilter::default().predicate(&movable);
    let (collider, _) = world.project_point(at, 0.15, true, filter)?;
    let shape = &world.colliders[collider];
    // What the pointer is next to is held by its edge.
    let place = shape.shape().project_point(shape.position(), at, true);
    Some((collider, place.point))
}

/// The top of it is at a height of 0.
fn floor(world: &mut PhysicsWorld) {
    let floor = ColliderBuilder::cuboid(1000.0, 50.0).translation(Vector::new(0.0, -50.0));
    world.insert_collider(floor, None);
}

/// A colour of the wheel for a number from 0 to 1.
fn wheel(part: f32) -> u128 {
    let colours = palette::wheel::<WHEEL>();
    paint(colours[(part * WHEEL as f32) as usize % WHEEL])
}

/// Boxes in rows, each one shorter than the one below.
fn pyramid(world: &mut PhysicsWorld, count: u32, _rng: &mut Rng) {
    const SIDE: f32 = 0.5;
    floor(world);
    let mut row = 1;
    while row * (row + 1) / 2 < count {
        row += 1;
    }
    let (mut left, mut height, all) = (count, 0.0, row as f32);
    while left > 0 {
        let some = row.min(left);
        for i in 0..some {
            let x = (i as f32 - (row - 1) as f32 / 2.0) * SIDE * 1.02;
            let body = RigidBodyBuilder::dynamic()
                .translation(Vector::new(x, height + SIDE / 2.0))
                .user_data(wheel(row as f32 / all * 0.8));
            world.insert(body, ColliderBuilder::cuboid(SIDE / 2.0, SIDE / 2.0));
        }
        left -= some;
        row -= 1;
        height += SIDE;
    }
}

/// Something with a size of about 1, scaled. `kind` is any number.
fn thing(kind: u32, size: f32, stones: &[SharedShape]) -> ColliderBuilder {
    match kind % 6 {
        0 => ColliderBuilder::cuboid(0.4 * size, 0.4 * size),
        1 => ColliderBuilder::ball(0.42 * size),
        2 => ColliderBuilder::capsule_y(0.3 * size, 0.24 * size),
        3 => ColliderBuilder::cuboid(0.6 * size, 0.2 * size),
        4 => {
            // The letter L.
            let part = |x, y, half_x, half_y| {
                (
                    Pose::from_translation(Vector::new(x, y) * size),
                    SharedShape::cuboid(half_x * size, half_y * size),
                )
            };
            ColliderBuilder::compound(vec![
                part(0.0, 0.0, 0.17, 0.5),
                part(0.34, -0.33, 0.17, 0.17),
            ])
        }
        _ => ColliderBuilder::new(stones[(kind / 6) as usize % stones.len()].clone()),
    }
}

/// Corners at random on a circle, in the right order.
fn stones(size: f32, rng: &mut Rng) -> Vec<SharedShape> {
    (3..9)
        .filter_map(|corners| {
            let points: Vec<_> = (0..corners)
                .map(|i| {
                    let angle = (i as f32 + 0.6 * rng.next_f32()) / corners as f32 * TAU;
                    let (sin, cos) = libm::sincosf(angle);
                    Vector::new(cos, sin) * 0.5 * size
                })
                .collect();
            SharedShape::convex_hull(&points)
        })
        .collect()
}

/// All kinds of things that fall between two walls.
fn pile(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    floor(world);
    let across = libm::ceilf(libm::sqrtf(count as f32) * 1.1).max(4.0);
    let half = across * 0.75 / 2.0;
    for side in [-1.0, 1.0] {
        let wall = ColliderBuilder::cuboid(0.15, half * 0.8)
            .translation(Vector::new(side * (half + 0.15), half * 0.8));
        world.insert_collider(wall, None);
    }
    let stones = stones(0.7, rng);
    for i in 0..count {
        let (column, row) = (i % across as u32, i / across as u32);
        let place = Vector::new(
            (column as f32 + 0.5 + 0.2 * (rng.next_f32() - 0.5)) * 0.75 - half,
            0.6 + row as f32 * 0.8,
        );
        let body = RigidBodyBuilder::dynamic()
            .translation(place)
            .rotation(rng.next_f32() * TAU)
            .user_data(wheel(rng.next_f32()));
        world.insert(body, thing(rng.below(36), 0.7, &stones));
    }
}

/// Planks on hinges between two cliffs, and things that fall on them.
fn bridge(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    const PLANKS: u16 = 24;
    const LONG: f32 = 0.5;
    let half = f32::from(PLANKS) * LONG / 2.0;
    let ground = ColliderBuilder::cuboid(half, 1.0).translation(Vector::new(0.0, -13.0));
    world.insert_collider(ground, None);
    let [left, right] = [-1.0, 1.0].map(|side| {
        let cliff = RigidBodyBuilder::fixed().translation(Vector::new(side * (half + 6.0), -6.0));
        world.insert(cliff, ColliderBuilder::cuboid(6.0, 6.0)).0
    });
    let hold = |world: &mut PhysicsWorld, last, next, at| {
        let (last, end) = last;
        let hinge = RevoluteJointBuilder::new()
            .local_anchor1(end)
            .local_anchor2(at)
            .contacts_enabled(false);
        world.insert_impulse_joint(last, next, hinge);
    };
    let mut last = (left, Vector::new(6.0, 5.9));
    for i in 0..PLANKS {
        let x = (f32::from(i) + 0.5) * LONG - half;
        let plank = RigidBodyBuilder::dynamic()
            .translation(Vector::new(x, -0.1))
            .user_data(paint([0.36, 0.2, 0.09]));
        let shape = ColliderBuilder::cuboid(LONG / 2.0 - 0.02, 0.1).density(3.0);
        let (plank, _) = world.insert(plank, shape);
        hold(world, last, plank, Vector::new(-LONG / 2.0, 0.0));
        last = (plank, Vector::new(LONG / 2.0, 0.0));
    }
    hold(world, last, right, Vector::new(-6.0, 5.9));
    let stones = stones(0.7, rng);
    for i in 0..count {
        let place = Vector::new(
            (rng.next_f32() - 0.5) * 1.4 * half,
            2.0 + i as f32 * 0.12 + 0.5 * rng.next_f32(),
        );
        let body = RigidBodyBuilder::dynamic()
            .translation(place)
            .rotation(rng.next_f32() * TAU)
            .user_data(wheel(rng.next_f32()));
        world.insert(body, thing(rng.below(36), 0.7, &stones));
    }
}

/// Jelly, tyres and boxes.
fn soft(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    floor(world);
    let across = libm::ceilf(libm::sqrtf(count as f32) * 1.1).max(4.0);
    for side in [-1.0, 1.0] {
        let wall = ColliderBuilder::cuboid(0.15, across * 0.6)
            .translation(Vector::new(side * (across * 0.65 + 0.15), across * 0.6));
        world.insert_collider(wall, None);
    }
    for i in 0..count {
        let (column, row) = (i % across as u32, i / across as u32);
        let place = Vector::new(
            (column as f32 + 0.5 + 0.2 * (rng.next_f32() - 0.5) - across / 2.0) * 1.3,
            0.8 + row as f32 * 1.4,
        );
        let colour = wheel(rng.next_f32());
        match (i + row) % 3 {
            0 => {
                let jelly = SoftBodyBuilder::grid(place, Vector::new(0.5, 0.5), 6, 6)
                    .mass(1.0)
                    .softness(SpringCoefficients::new(15.0, 0.5))
                    .user_data(colour);
                world.insert_soft_body(jelly);
            }
            1 => {
                let tyre = SoftBodyBuilder::disk(place, 0.5, 28)
                    .mass(0.6)
                    .user_data(colour);
                world.insert_soft_body(tyre);
            }
            _ => {
                let body = RigidBodyBuilder::dynamic()
                    .translation(place)
                    .rotation(rng.next_f32() * TAU)
                    .user_data(colour);
                world.insert(body, ColliderBuilder::cuboid(0.4, 0.4));
            }
        }
    }
}

/// A ball on a rod without mass, which hangs from `last`. Nothing touches it unless `touches`.
fn hang(
    world: &mut PhysicsWorld,
    last: (RigidBodyHandle, Vector),
    at: Vector,
    radius: f32,
    touches: bool,
    [colour, rod_colour]: [u128; 2],
) -> RigidBodyHandle {
    let (above, hook) = last;
    let from = world.bodies[above].position().transform_point(hook);
    let body = RigidBodyBuilder::dynamic()
        .translation(at)
        .can_sleep(false)
        .user_data(colour);
    let mut ball = ColliderBuilder::ball(radius).mass(1.0);
    let rod = ColliderBuilder::capsule_from_endpoints(from - at, Vector::ZERO, 0.03)
        .density(0.0)
        .collision_groups(InteractionGroups::none())
        .user_data(rod_colour);
    if !touches {
        ball = ball.collision_groups(InteractionGroups::none());
    }
    let ball = world.insert(body, ball).0;
    world.insert_collider(rod, Some(ball));
    let joint = RevoluteJointBuilder::new()
        .local_anchor1(hook)
        .local_anchor2(from - at);
    if let Some(joint) = world.insert_multibody_joint(above, ball, joint)
        && let Some((body, _)) = world.multibody_joints.get_mut(joint)
    {
        // Rapier slows down multibodies unless told not to.
        body.damping_mut().fill(0.0);
    }
    ball
}

/// Balls that swing into each other and hand on their speed.
fn cradle(world: &mut PhysicsWorld, count: u32, _rng: &mut Rng) {
    const LONG: f32 = 5.0;
    const RADIUS: f32 = 0.4;
    // Far enough from each other that every step only has one hit. Rapier can't tell how several
    // at the same time share their speed.
    const APART: f32 = 2.0 * RADIUS + 0.006;
    let high = 6.5;
    let first = -(count as f32 - 1.0) / 2.0 * APART;
    let beam = ColliderBuilder::cuboid(-first + 0.6, 0.12)
        .translation(Vector::new(0.0, high))
        .collision_groups(InteractionGroups::none());
    world.insert_collider(beam, None);
    let raised = (count / 3).max(1);
    for i in 0..count {
        let hook = Vector::new(first + i as f32 * APART, high);
        let stand = world.insert_body(RigidBodyBuilder::fixed().translation(hook));
        let angle = if i < raised && count > 1 { -0.9 } else { 0.0 };
        let (sin, cos) = libm::sincosf(angle);
        let at = hook + Vector::new(sin, -cos) * LONG;
        let colours = [wheel(i as f32 / count as f32), paint([0.3, 0.33, 0.4])];
        hang(world, (stand, Vector::ZERO), at, RADIUS, true, colours);
    }
}

/// Double pendulums that start almost the same way, and don't stay together for long.
fn pendulums(world: &mut PhysicsWorld, count: u32, rng: &mut Rng) {
    let start = 0.55 * PI + 0.4 * PI * rng.next_f32();
    for i in 0..count {
        // Each has its own. Everything that hangs from the same body is one multibody, and the
        // work for that grows with the cube of its size.
        let hook = world.insert_body(RigidBodyBuilder::fixed());
        let part = i as f32 / count as f32;
        let (sin, cos) = libm::sincosf(start + 0.01 * part);
        let along = Vector::new(sin, -cos) * 1.8;
        let colours = [wheel(part); 2];
        let upper = hang(world, (hook, Vector::ZERO), along, 0.12, false, colours);
        hang(
            world,
            (upper, Vector::ZERO),
            along * 2.0,
            0.12,
            false,
            colours,
        );
    }
}
