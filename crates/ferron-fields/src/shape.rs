//! Shapes to fill with a material.

use ferron_core::Dim;

/// A set of points, in 2D or 3D.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape<D: Dim> {
    /// A disc or a ball.
    Ball {
        /// Its middle.
        centre: D::Vec,
        /// How far it reaches.
        radius: f32,
    },
    /// A rectangle or a box along the axes.
    Block {
        /// The corner with the smallest coordinates.
        lower: D::Vec,
        /// The one with the largest.
        upper: D::Vec,
    },
    /// Everything within some distance of a line, cut off flat at its ends: a turned rectangle in
    /// 2D, and a cylinder in 3D.
    Rod {
        /// One end of the line.
        from: D::Vec,
        /// The other end.
        to: D::Vec,
        /// Half the width.
        radius: f32,
    },
    /// Everything on one side of a line or a plane.
    Half {
        /// A point on its surface.
        at: D::Vec,
        /// Points out of it. Any length.
        normal: D::Vec,
    },
    /// A bowl whose cross section is a parabola. Waves that come in along its axis meet in the
    /// focus.
    Dish {
        /// The deepest point of its inner side.
        bottom: D::Vec,
        /// Points out of the bowl along its axis. Any length.
        towards: D::Vec,
        /// How far the focus is from the bottom.
        focus: f32,
        /// How far the rim is from the axis.
        radius: f32,
        /// How thick it is, along the axis.
        thickness: f32,
    },
    /// A lens that is flat where waves come in and a hyperbola where they leave. If they are in step
    /// at the flat side, they are again in the focus, even far from the axis.
    Lens {
        /// Where the axis leaves it.
        tip: D::Vec,
        /// Points out of the round side along the axis. Any length.
        towards: D::Vec,
        /// How far the focus is from the tip.
        focus: f32,
        /// How many times as fast waves are outside: the index of refraction for light. More
        /// than 1.
        index: f32,
        /// How far the edge is from the axis.
        radius: f32,
        /// How thick it is on the axis. If that is too little for the radius, the lens ends where
        /// it gets thin.
        thickness: f32,
    },
    /// What is in all of them.
    All(Vec<Shape<D>>),
    /// What is in at least one of them.
    Any(Vec<Shape<D>>),
    /// What is not in it.
    Not(Box<Shape<D>>),
}

fn dot<D: Dim>(a: D::Vec, b: D::Vec) -> f32 {
    (0..D::AXES).map(|axis| a[axis] * b[axis]).sum()
}

impl<D: Dim> Shape<D> {
    /// Whether `place` is in it.
    pub fn contains(&self, place: D::Vec) -> bool {
        match self {
            Self::Ball { centre, radius } => {
                let away = place - *centre;
                dot::<D>(away, away) <= radius * radius
            }
            Self::Block { lower, upper } => {
                (0..D::AXES).all(|a| lower[a] <= place[a] && place[a] <= upper[a])
            }
            Self::Rod { from, to, radius } => {
                let (line, away) = (*to - *from, place - *from);
                let (length, along) = (dot::<D>(line, line), dot::<D>(line, away));
                let aside = dot::<D>(away, away) - along * along / length;
                (0.0..=length).contains(&along) && aside <= radius * radius
            }
            Self::Half { at, normal } => dot::<D>(place - *at, *normal) <= 0.0,
            Self::Dish {
                bottom,
                towards,
                focus,
                radius,
                thickness,
            } => {
                let away = place - *bottom;
                let along = dot::<D>(away, *towards) / dot::<D>(*towards, *towards).sqrt();
                let aside = dot::<D>(away, away) - along * along;
                let inner = aside / (4.0 * focus);
                aside <= radius * radius && (inner - thickness..=inner).contains(&along)
            }
            Self::Lens {
                tip,
                towards,
                focus,
                index,
                radius,
                thickness,
            } => {
                let axis = *towards * (1.0 / dot::<D>(*towards, *towards).sqrt());
                let along = dot::<D>(place - *tip, axis);
                let aside = place - *tip - axis * along;
                let left = place - *tip - axis * *focus;
                // The way that light takes through the glass and on to the focus.
                let way = index * along + dot::<D>(left, left).sqrt();
                -thickness <= along && dot::<D>(aside, aside) <= radius * radius && way <= *focus
            }
            Self::All(shapes) => shapes.iter().all(|shape| shape.contains(place)),
            Self::Any(shapes) => shapes.iter().any(|shape| shape.contains(place)),
            Self::Not(shape) => !shape.contains(place),
        }
    }

    /// The lower and upper end of the part of `axis` that it can be in.
    pub(crate) fn reach(&self, axis: usize) -> [f32; 2] {
        const ALL: [f32; 2] = [f32::NEG_INFINITY, f32::INFINITY];
        let of = |shapes: &[Self], pick: [fn(f32, f32) -> f32; 2]| {
            let reaches = shapes.iter().map(|shape| shape.reach(axis));
            reaches.reduce(|a, b| [pick[0](a[0], b[0]), pick[1](a[1], b[1])])
        };
        match self {
            Self::Ball { centre, radius } => [centre[axis] - radius, centre[axis] + radius],
            Self::Block { lower, upper } => [lower[axis], upper[axis]],
            Self::Rod { from, to, radius } => [
                from[axis].min(to[axis]) - radius,
                from[axis].max(to[axis]) + radius,
            ],
            Self::Dish {
                bottom,
                focus,
                radius,
                thickness,
                ..
            } => {
                let deep = radius * radius / (4.0 * focus) + thickness;
                [bottom[axis] - radius - deep, bottom[axis] + radius + deep]
            }
            Self::Lens {
                tip,
                radius,
                thickness,
                ..
            } => {
                let far = radius + thickness;
                [tip[axis] - far, tip[axis] + far]
            }
            Self::All(shapes) => of(shapes, [f32::max, f32::min]).unwrap_or(ALL),
            Self::Any(shapes) => of(shapes, [f32::min, f32::max]).unwrap_or([0.0; 2]),
            Self::Half { .. } | Self::Not(_) => ALL,
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::D2;
    use ferron_core::glam::Vec2;

    use super::*;

    #[test]
    fn shapes_contain_what_they_should() {
        let [zero, up] = [Vec2::ZERO, Vec2::Y];
        let ball = Shape::<D2>::Ball {
            centre: up,
            radius: 1.0,
        };
        let block = Shape::Block {
            lower: zero,
            upper: Vec2::new(2.0, 1.0),
        };
        let rod = Shape::Rod {
            from: zero,
            to: Vec2::new(3.0, 3.0),
            radius: 0.5,
        };
        let half = Shape::Half {
            at: up,
            normal: Vec2::new(0.0, 3.0),
        };
        let dish = Shape::Dish {
            bottom: zero,
            towards: Vec2::new(0.0, 2.0),
            focus: 1.0,
            radius: 2.0,
            thickness: 0.5,
        };
        // 1.5 from the axis, the round side is 0.408 behind the tip: 1.5 * 0.408 is as much as
        // hypot(1.5, 5.408) - 5.
        let lens = Shape::Lens {
            tip: Vec2::new(3.0, 0.0),
            towards: Vec2::new(2.0, 0.0),
            focus: 5.0,
            index: 1.5,
            radius: 2.0,
            thickness: 3.0,
        };
        for (shape, inside, outside) in [
            (&lens, [2.99, 0.0], [3.01, 0.0]),
            (&lens, [2.58, 1.5], [2.6, 1.5]),
            (&lens, [0.01, 1.9], [-0.01, 0.0]),
            (&lens, [0.01, -1.9], [0.01, 2.1]),
            (&ball, [0.6, 1.6], [0.8, 1.8]),
            (&block, [1.9, 0.1], [2.1, 0.1]),
            (&rod, [1.8, 1.2], [1.0, 0.1]),
            (&rod, [0.1, 0.1], [-0.1, -0.1]),
            (&half, [5.0, 0.9], [5.0, 1.1]),
            // The parabola is 0.25 high at 1.
            (&dish, [1.0, 0.2], [1.0, 0.3]),
            (&dish, [1.9, 0.5], [1.0, -0.3]),
            (
                &Shape::All(vec![ball.clone(), block.clone()]),
                [0.5, 0.9],
                [0.5, 1.1],
            ),
            (
                &Shape::Any(vec![ball.clone(), block.clone()]),
                [0.5, 1.1],
                [1.5, 1.1],
            ),
            (&Shape::Not(Box::new(block.clone())), [3.0, 0.5], [1.0, 0.5]),
        ] {
            assert!(shape.contains(inside.into()), "{shape:?} {inside:?}");
            assert!(!shape.contains(outside.into()), "{shape:?} {outside:?}");
            for (axis, place) in inside.iter().enumerate() {
                let [from, to] = shape.reach(axis);
                assert!((from..=to).contains(place), "{shape:?} {axis}");
            }
        }
    }
}
