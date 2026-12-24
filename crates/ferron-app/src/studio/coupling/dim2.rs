//! Scenes with bodies on a plane.

use ferron_bodies::dim2::rapier;
use ferron_core::D2 as D;
use ferron_core::glam::{Vec2, Vec3};
use ferron_coupling::dim2::{Flights, Floats, Treads};
use ferron_view::camera::{Camera, Picture};
use ferron_view::flow::{FlowGrid, FlowLook, FlowRenderer, FlowStyle};
use ferron_view::liquid::LiquidRenderer;
use ferron_view::matter::MatterRenderer;
use ferron_view::solids::{Mesh, Solid};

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

pub use shared::{BARGE, CARDS, DUNES, FLOATING, barge, buggy, cards, floating};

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

fn pose(at: Vec3, turn: f32) -> Pose {
    Pose::new(narrow(at), turn)
}

/// How fast a body turns around z.
fn spin(body: &RigidBody) -> f32 {
    body.angvel()
}

/// A box, or a disc if it has no size.
fn form(half: Vec3, radius: f32) -> ColliderBuilder {
    if radius > 0.0 {
        ColliderBuilder::ball(radius)
    } else {
        ColliderBuilder::cuboid(half.x, half.y)
    }
}

/// The meshes of discs and boxes.
fn meshes() -> [Mesh; 2] {
    [Mesh::disc(), Mesh::rectangle()]
}

fn axle() -> RevoluteJointBuilder {
    RevoluteJointBuilder::new()
}

/// What a hand is on, and where.
fn pick(world: &PhysicsWorld, hand: Hand) -> Option<(ColliderHandle, Vector)> {
    let at = narrow(hand.at);
    let movable = |_: ColliderHandle, collider: &Collider| {
        let parent = collider.parent().map(|parent| &world.bodies[parent]);
        parent.is_some_and(RigidBody::is_dynamic)
    };
    let filter = QueryFilter::default().predicate(&movable);
    let (collider, _) = world.project_point(at, 0.03, true, filter)?;
    let shape = &world.colliders[collider];
    // What the pointer is next to is held by its edge.
    let place = shape.shape().project_point(shape.position(), at, true);
    Some((collider, place.point))
}

fn liquid_brush<'a>(brushes: &'a mut Brushes, target: &Target<'_>) -> &'a mut LiquidRenderer<D> {
    let (gpu, format) = (target.gpu, target.format);
    brushes
        .flat_liquid
        .get_or_insert_with(|| LiquidRenderer::new(gpu, format))
}

fn matter_brush<'a>(brushes: &'a mut Brushes, target: &Target<'_>) -> &'a mut MatterRenderer<D> {
    let (gpu, format) = (target.gpu, target.format);
    brushes
        .flat_matter
        .get_or_insert_with(|| MatterRenderer::new(gpu, format))
}

/// The distance from every cell to the closest box or line with round ends, as far as it matters
/// for a picture. The cells come along x first.
pub fn distances(cells: [u32; 2], cell: f32, solids: &[Solid]) -> Vec<f32> {
    let near = 4.5 * cell;
    let [across, up] = cells;
    let mut distances = vec![near; (across * up) as usize];
    for solid in solids {
        let middle = Vec2::new(solid.position[0], solid.position[1]);
        let half = Vec2::new(solid.half[0], solid.half[1]);
        let reach = Vec2::splat(half.length() + solid.radius + near);
        let [low, high] = [middle - reach, middle + reach].map(|at| (at / cell).max(Vec2::ZERO));
        // The direction of its own x axis: the double angle of half of the turn.
        let [_, _, sin, cos] = solid.rotation;
        let along = Vec2::new(cos * cos - sin * sin, -2.0 * sin * cos);
        for y in low.y as u32..(high.y as u32 + 1).min(up) {
            for x in low.x as u32..(high.x as u32 + 1).min(across) {
                let at = (Vec2::new(x as f32, y as f32) + 0.5) * cell - middle;
                let out = along.rotate(at).abs() - half;
                let outside = out.max(Vec2::ZERO).length();
                let distance = outside + out.max_element().min(0.0) - solid.radius;
                let old = &mut distances[(y * across + x) as usize];
                *old = old.min(distance);
            }
        }
    }
    distances
}

fn draw_air(
    stage: &shared::Flying,
    brushes: &mut Brushes,
    target: &mut Target<'_>,
    picture: Picture<'_>,
    camera: &Camera,
) {
    let settings = stage.air.settings();
    let (cells, cell) = (settings.cells, settings.cell_size);
    let around = distances(cells, cell, &stage.solids());
    draw_flow(
        brushes,
        target,
        picture,
        camera,
        (cells, cell, stage.air.flow()),
        &around,
        FlowLook::Speed { most: 1.6 },
        // About 45 pixels in a third of a second.
        (stage.steps as f32 * 0.004) % 1.0,
    );
}

/// Draw air with streaks, and solid things in it.
#[expect(clippy::too_many_arguments, reason = "each says something else")]
pub fn draw_flow(
    brushes: &mut Brushes,
    target: &mut Target<'_>,
    picture: Picture<'_>,
    camera: &Camera,
    (cells, cell_size, flow): ([u32; 2], f32, &wgpu::Buffer),
    around: &[f32],
    look: FlowLook,
    phase: f32,
) {
    let (gpu, format) = (target.gpu, target.format);
    let buffer = gpu.storage_buffer("coupling-distances", around.len() as u32);
    gpu.record_write(target.encoder, &buffer, around);
    brushes
        .flow
        .get_or_insert_with(|| FlowRenderer::new(gpu, format))
        .encode(
            gpu,
            target.encoder,
            picture,
            camera,
            FlowGrid {
                cells,
                cell_size,
                flow: Some(flow),
                stuff: None,
                distances: Some(&buffer),
                dust: None,
            },
            &FlowStyle {
                look,
                streaks: 0.75,
                phase,
                background: BACKGROUND,
                solid: [0.8, 0.72, 0.55],
                dust: ([1.0; 3], 0.08),
            },
        );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_to_a_turned_box() {
        let (sin, cos) = libm::sincosf(std::f32::consts::FRAC_PI_8);
        let solid = Solid {
            position: [1.0, 1.0, 0.0],
            radius: 0.0,
            // An eighth of a turn.
            rotation: [0.0, 0.0, sin, cos],
            half: [0.5, 0.1, 0.0],
            border: 0.0,
            colour: [1.0; 3],
            _pad: 0.0,
        };
        let found = distances([20, 20], 0.1, &[solid]);
        let at = |x: usize, y: usize| found[y * 20 + x];
        // Up to the right along the box, and across it.
        assert!((at(12, 12) + 0.1).abs() < 1e-3, "{}", at(12, 12));
        let across = libm::sqrtf(2.0) * 0.25 - 0.1;
        assert!((at(7, 12) - across).abs() < 1e-3, "{}", at(7, 12));
        // Far away it stops at four and a half cells.
        assert!((at(0, 19) - 0.45).abs() < 1e-6, "{}", at(0, 19));
    }
}
