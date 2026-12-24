//! The simple shapes that the colliders of a body are made of.

use super::bodies::rapier::parry::shape::{Shape, TypedShape};
use super::bodies::rapier::prelude::*;
use super::from_y;

/// What a [`Part`] looks like.
#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    Ball {
        radius: f32,
    },
    /// `half` is half of its size, with its edges, which can be `round`.
    Block {
        half: Vector,
        #[cfg(feature = "air")]
        round: f32,
    },
    /// Round ends around a line along the second axis, which goes `half` in both directions.
    Rod {
        half: f32,
        radius: f32,
    },
}

/// A shape as seen from its body.
#[derive(Clone, Copy, Debug)]
pub(super) struct Part {
    pub kind: Kind,
    pub place: Pose,
    /// The number of its body.
    pub body: usize,
}

/// Find the balls, boxes and capsules that a collider is made of. Fails with the name of a shape
/// that is something else.
pub(super) fn take_apart(
    solid: &dyn Shape,
    place: Pose,
    body: usize,
    parts: &mut Vec<Part>,
) -> Result<(), String> {
    let (kind, place) = match solid.as_typed_shape() {
        TypedShape::Ball(ball) => (
            Kind::Ball {
                radius: ball.radius,
            },
            place,
        ),
        TypedShape::Cuboid(block) => (
            Kind::Block {
                half: block.half_extents,
                #[cfg(feature = "air")]
                round: 0.0,
            },
            place,
        ),
        TypedShape::RoundCuboid(block) => (
            Kind::Block {
                half: block.inner_shape.half_extents + Vector::splat(block.border_radius),
                #[cfg(feature = "air")]
                round: block.border_radius,
            },
            place,
        ),
        TypedShape::Capsule(rod) => {
            let (a, b) = (rod.segment.a, rod.segment.b);
            let way = b - a;
            let kind = Kind::Rod {
                half: way.length() / 2.0,
                radius: rod.radius,
            };
            (kind, place * Pose::from_parts((a + b) / 2.0, from_y(way)))
        }
        TypedShape::Compound(all) => {
            for (own, solid) in all.shapes() {
                take_apart(&**solid, place * *own, body, parts)?;
            }
            return Ok(());
        }
        _ => return Err(format!("{:?}", solid.shape_type())),
    };
    parts.push(Part { kind, place, body });
    Ok(())
}
