//! Scenes with bodies in space.

use ferron_bodies::dim3::rapier;
use ferron_core::D3 as D;
use ferron_core::glam::Vec3;
use ferron_coupling::dim3::{Flights, Floats, Treads};
use ferron_view::camera::{Camera, Picture};
use ferron_view::liquid::LiquidRenderer;
use ferron_view::matter::MatterRenderer;
use ferron_view::smoke::{SmokeGrid, SmokeLook, SmokeRenderer, SmokeStyle, Thing};
use ferron_view::solids::Mesh;

use super::{BACKGROUND, Brushes};
use crate::studio::simulation::Target;
use crate::studio::view::Hand;
use rapier::prelude::*;

#[expect(
    clippy::duplicate_mod,
    reason = "the same code for the vectors of 2D and of 3D"
)]
#[path = "shared.rs"]
mod shared;

pub use shared::{BARGE, CARDS, FLOATING, barge, buggy, cards, floating};

fn wide(v: Vector) -> Vec3 {
    Vec3::from_array(v.to_array())
}

fn narrow(v: Vec3) -> Vector {
    Vector::from_array(v.to_array())
}

fn quaternion(turn: Rotation) -> [f32; 4] {
    turn.to_array()
}

fn pose(at: Vec3, turn: f32) -> Pose {
    Pose::new(narrow(at), Vector::Z * turn)
}

/// How fast a body turns around z.
fn spin(body: &RigidBody) -> f32 {
    body.angvel().z
}

/// A box, or a ball if it has no size.
fn form(half: Vec3, radius: f32) -> ColliderBuilder {
    if radius > 0.0 {
        ColliderBuilder::ball(radius)
    } else {
        ColliderBuilder::cuboid(half.x, half.y, half.z)
    }
}

/// The meshes of balls and boxes.
fn meshes() -> [Mesh; 2] {
    [Mesh::ball(), Mesh::cuboid()]
}

fn axle() -> RevoluteJointBuilder {
    RevoluteJointBuilder::new(Vector::Z)
}

/// What a hand is on, and where.
fn pick(world: &PhysicsWorld, hand: Hand) -> Option<(ColliderHandle, Vector)> {
    let ray = Ray::new(narrow(hand.at), narrow(hand.along));
    let movable = |_: ColliderHandle, collider: &Collider| {
        let parent = collider.parent().map(|parent| &world.bodies[parent]);
        parent.is_some_and(RigidBody::is_dynamic)
    };
    let filter = QueryFilter::default().predicate(&movable);
    let (collider, far) = world.cast_ray(&ray, 1000.0, true, filter)?;
    Some((collider, ray.point_at(far)))
}

fn liquid_brush<'a>(brushes: &'a mut Brushes, target: &Target<'_>) -> &'a mut LiquidRenderer<D> {
    let (gpu, format) = (target.gpu, target.format);
    brushes
        .deep_liquid
        .get_or_insert_with(|| LiquidRenderer::new(gpu, format))
}

fn matter_brush<'a>(brushes: &'a mut Brushes, target: &Target<'_>) -> &'a mut MatterRenderer<D> {
    let (gpu, format) = (target.gpu, target.format);
    brushes
        .deep_matter
        .get_or_insert_with(|| MatterRenderer::new(gpu, format))
}

fn draw_air(
    stage: &shared::Flying,
    brushes: &mut Brushes,
    target: &mut Target<'_>,
    picture: Picture<'_>,
    camera: &Camera,
) {
    let (gpu, format) = (target.gpu, target.format);
    let settings = stage.air.settings();
    let things: Vec<Thing> = stage
        .solids()
        .iter()
        .map(|solid| Thing {
            place: solid.position,
            round: solid.radius,
            half: solid.half,
            _pad: 0.0,
            turn: solid.rotation,
            colour: solid.colour,
            _pad2: 0.0,
        })
        .collect();
    brushes
        .smoke
        .get_or_insert_with(|| SmokeRenderer::new(gpu, format))
        .encode(
            gpu,
            target.encoder,
            picture,
            camera,
            SmokeGrid {
                cells: settings.cells,
                cell_size: settings.cell_size,
                values: stage.air.flow(),
            },
            &SmokeStyle {
                look: SmokeLook::Eddies {
                    weakest: 16.0,
                    fastest: 2.5,
                    thickness: 12.0,
                },
                background: BACKGROUND,
                sun: (Vec3::new(-0.35, 0.9, 0.45), 1.5),
                sky: [0.42, 0.46, 0.55],
                floor: Some([0.0, 0.25]),
                edges: 0.12,
                exposure: 1.0,
            },
            &things,
        );
}
