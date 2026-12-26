//! Where which matter is: bodies with simple shapes, one inside or over the other.

use crate::dice::{Vec3, along, cross, dot, length, unit};
use crate::{Matter, RadiationError};

/// Shapes that a straight line crosses only once. In 2D they are cut at z = 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Shape {
    /// Everything with x² + y² + z² up to 1.
    Ball,
    /// Everything with x, y and z from -1 to 1.
    Block,
    /// Everything with x² + y² up to 1, and z from -1 to 1.
    Tube,
}

/// A shape with a size and a place, full of one kind of matter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub shape: Shape,
    /// Which of [`Space::matters`].
    pub matter: usize,
    /// How much larger than the plain shape it is along each of its axes \[m\].
    size: Vec3,
    /// Its axes, as directions in space.
    axes: [Vec3; 3],
    at: Vec3,
}

impl Body {
    /// A body around the origin. `size` has its three half lengths \[m\].
    pub fn new(shape: Shape, matter: usize, size: Vec3) -> Self {
        Self {
            shape,
            matter,
            size,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            at: [0.0; 3],
        }
    }

    pub fn ball(matter: usize, radius: f64) -> Self {
        Self::new(Shape::Ball, matter, [radius; 3])
    }

    /// A tube along z.
    pub fn tube(matter: usize, radius: f64, half_length: f64) -> Self {
        Self::new(Shape::Tube, matter, [radius, radius, half_length])
    }

    pub fn block(matter: usize, half: Vec3) -> Self {
        Self::new(Shape::Block, matter, half)
    }

    pub fn at(mut self, at: Vec3) -> Self {
        self.at = at;
        self
    }

    /// Point its own z axis somewhere, by the shortest turn.
    pub fn pointed(mut self, along: Vec3) -> Self {
        let z = unit(along);
        let x = if z[0].abs() < 0.9 {
            unit(cross(z, cross([1.0, 0.0, 0.0], z)))
        } else {
            unit(cross([0.0, 1.0, 0.0], z))
        };
        self.axes = [x, cross(z, x), z];
        self
    }

    /// Point its own x and y axes somewhere. They have to be square to each other.
    pub fn facing(mut self, x: Vec3, y: Vec3) -> Self {
        let (x, y) = (unit(x), unit(y));
        self.axes = [x, y, cross(x, y)];
        self
    }

    /// Turn it around the z axis of space \[rad\].
    pub fn spun(mut self, angle: f64) -> Self {
        let (sin, cos) = libm::sincos(angle);
        let spin = |v: Vec3| [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos, v[2]];
        self.axes = self.axes.map(spin);
        self.at = spin(self.at);
        self
    }

    pub fn center(&self) -> Vec3 {
        self.at
    }

    pub fn size(&self) -> Vec3 {
        self.size
    }

    pub fn axes(&self) -> [Vec3; 3] {
        self.axes
    }

    /// No place in it is further from its middle \[m\].
    pub fn reach(&self) -> f64 {
        let [x, y, z] = self.size;
        match self.shape {
            Shape::Ball => x.max(y).max(z),
            Shape::Block => length(self.size),
            Shape::Tube => libm::hypot(x.max(y), z),
        }
    }

    /// Rows of the matrix from space to the plain shape.
    pub fn to_shape(&self) -> [[f64; 4]; 3] {
        std::array::from_fn(|i| {
            let row = self.axes[i].map(|v| v / self.size[i]);
            [row[0], row[1], row[2], -dot(row, self.at)]
        })
    }

    fn inside_shape(&self, point: Vec3) -> Vec3 {
        let from = along(point, self.at, -1.0);
        std::array::from_fn(|i| dot(self.axes[i], from) / self.size[i])
    }

    pub fn contains(&self, point: Vec3) -> bool {
        let [x, y, z] = self.inside_shape(point);
        match self.shape {
            Shape::Ball => x * x + y * y + z * z <= 1.0,
            Shape::Block => x.abs() <= 1.0 && y.abs() <= 1.0 && z.abs() <= 1.0,
            Shape::Tube => x * x + y * y <= 1.0 && z.abs() <= 1.0,
        }
    }

    /// Where a line goes in and out, in lengths of `direction`.
    pub fn crossed(&self, start: Vec3, direction: Vec3) -> Option<[f64; 2]> {
        let from = self.inside_shape(start);
        let go: Vec3 = std::array::from_fn(|i| dot(self.axes[i], direction) / self.size[i]);
        let round = |parts: usize| {
            let a: f64 = go[..parts].iter().map(|v| v * v).sum();
            let c: f64 = from[..parts].iter().map(|v| v * v).sum::<f64>() - 1.0;
            if a < 1e-300 {
                return (c <= 0.0).then_some([f64::NEG_INFINITY, f64::INFINITY]);
            }
            let b: f64 = (0..parts).map(|i| from[i] * go[i]).sum::<f64>() / a;
            let d = b * b - c / a;
            (d > 0.0).then(|| [-b - d.sqrt(), -b + d.sqrt()])
        };
        let between = |axis: usize| {
            if go[axis].abs() < 1e-300 {
                return (from[axis].abs() <= 1.0).then_some([f64::NEG_INFINITY, f64::INFINITY]);
            }
            let (a, b) = (
                (-1.0 - from[axis]) / go[axis],
                (1.0 - from[axis]) / go[axis],
            );
            Some([a.min(b), a.max(b)])
        };
        let both = |a: [f64; 2], b: [f64; 2]| {
            let span = [a[0].max(b[0]), a[1].min(b[1])];
            (span[0] < span[1]).then_some(span)
        };
        match self.shape {
            Shape::Ball => round(3),
            Shape::Block => both(both(between(0)?, between(1)?)?, between(2)?),
            Shape::Tube => both(round(2)?, between(2)?),
        }
    }

    fn fine(&self) -> bool {
        self.size.iter().all(|v| *v > 0.0 && v.is_finite()) && self.at.iter().all(|v| v.is_finite())
    }
}

/// Everything there is for particles to fly through.
#[derive(Clone, Debug)]
pub struct Space {
    pub matters: Vec<Matter>,
    /// Where two bodies overlap, the later one counts. The first holds all others: what leaves it is
    /// gone.
    pub bodies: Vec<Body>,
    /// A magnetic field that is the same everywhere \[T\].
    pub field: Vec3,
    /// Whether everything stays in the plane z = 0. Angles, lengths and losses are those of 3D, but
    /// each turn goes to one of two sides.
    pub flat: bool,
}

impl Space {
    /// # Errors
    ///
    /// If there is no body, one has no size, or one is made of something that isn't there.
    pub fn new(matters: Vec<Matter>, bodies: Vec<Body>) -> Result<Self, RadiationError> {
        if bodies.is_empty() {
            return Err(RadiationError::Space(
                "a space needs a body around everything",
            ));
        }
        if bodies.iter().any(|body| body.matter >= matters.len()) {
            return Err(RadiationError::Space(
                "a body is made of matter that isn't there",
            ));
        }
        if !bodies.iter().all(Body::fine) {
            return Err(RadiationError::Space("a body has no size, or no place"));
        }
        Ok(Self {
            matters,
            bodies,
            field: [0.0; 3],
            flat: false,
        })
    }

    pub fn flat(mut self) -> Self {
        self.flat = true;
        self
    }

    /// \[T\]
    pub fn with_field(mut self, field: Vec3) -> Self {
        self.field = field;
        self
    }

    /// The body that counts at a point.
    pub fn body_at(&self, point: Vec3) -> Option<usize> {
        if !self.bodies[0].contains(point) {
            return None;
        }
        self.bodies.iter().rposition(|body| body.contains(point))
    }

    /// How far it is to where another body begins to count \[m\], for a point in `body`.
    pub fn border(&self, body: usize, point: Vec3, direction: Vec3) -> f64 {
        let out = |body: &Body| match body.crossed(point, direction) {
            Some([_, out]) => out.max(0.0),
            // Rounding put the point just outside.
            None => 0.0,
        };
        let mut nearest = out(&self.bodies[body]).min(out(&self.bodies[0]));
        for later in &self.bodies[body + 1..] {
            if let Some([enter, leave]) = later.crossed(point, direction)
                && enter < nearest
                && leave > 0.0
            {
                nearest = enter.max(0.0);
            }
        }
        nearest
    }

    /// How much of each kind of matter is on a line between two distances \[m\].
    pub fn thickness(&self, start: Vec3, direction: Vec3, [near, far]: [f64; 2]) -> Vec<f64> {
        let spans: Vec<Option<[f64; 2]>> = self
            .bodies
            .iter()
            .map(|body| body.crossed(start, direction))
            .collect();
        let mut places = vec![near, far];
        places.extend(
            spans
                .iter()
                .flatten()
                .flatten()
                .filter(|t| **t > near && **t < far),
        );
        places.sort_by(f64::total_cmp);
        let mut sums = vec![0.0; self.matters.len()];
        for pair in places.windows(2) {
            let middle = 0.5 * (pair[0] + pair[1]);
            let counts =
                |span: &Option<[f64; 2]>| span.is_some_and(|[a, b]| a <= middle && middle <= b);
            if counts(&spans[0])
                && let Some(body) = spans.iter().rposition(counts)
            {
                sums[self.bodies[body].matter] += pair[1] - pair[0];
            }
        }
        sums
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dice::{Dice, length};

    /// Lines go in and out where points change from outside to inside.
    #[test]
    fn lines_cross_shapes_where_points_say() {
        let mut dice = Dice::new(1, 1);
        for i in 0..300 {
            let shape = [Shape::Ball, Shape::Block, Shape::Tube][i % 3];
            let body = Body::new(shape, 0, [0.5 + dice.roll(), 0.3 + dice.roll(), 0.7])
                .pointed(dice.direction(false))
                .at(dice.direction(false).map(|v| 0.5 * v))
                .spun(dice.roll());
            let start = dice.direction(false).map(|v| 2.5 * v);
            let direction = dice.direction(false);
            let seen: Vec<f64> = (0..5000)
                .map(|i| f64::from(i) * 1e-3)
                .filter(|t| body.contains(along(start, direction, *t)))
                .collect();
            match body.crossed(start, direction) {
                Some([a, b]) if b > 0.01 && b - a > 0.002 => {
                    assert!((seen[0] - a).abs() < 2e-3, "{i}");
                    assert!((seen[seen.len() - 1] - b).abs() < 2e-3, "{i}");
                }
                _ => assert!(seen.len() < 5, "{i}: {}", seen.len()),
            }
        }
    }

    #[test]
    fn later_bodies_count() {
        let water = || Matter::water();
        let space = Space::new(
            vec![water(), water(), water()],
            vec![
                Body::block(0, [2.0; 3]),
                Body::ball(1, 1.0),
                Body::tube(2, 0.5, 5.0),
            ],
        )
        .unwrap();
        assert_eq!(space.body_at([1.5, 0.0, 0.0]), Some(0));
        assert_eq!(space.body_at([0.7, 0.0, 0.0]), Some(1));
        assert_eq!(space.body_at([0.2, 0.0, 0.0]), Some(2));
        assert_eq!(space.body_at([0.0, 0.0, 3.0]), None);
        let x = [1.0, 0.0, 0.0];
        assert!((space.border(0, [-1.5, 0.0, 0.0], x) - 0.5).abs() < 1e-12);
        assert!((space.border(1, [-0.7, 0.0, 0.0], x) - 0.2).abs() < 1e-12);
        assert!((space.border(2, [0.0; 3], x) - 0.5).abs() < 1e-12);
        assert!((space.border(2, [0.0; 3], [0.0, 0.0, 1.0]) - 2.0).abs() < 1e-12);
        let sums = space.thickness([-9.0, 0.0, 0.0], x, [0.0, 100.0]);
        assert!((sums[0] - 2.0).abs() < 1e-12 && (sums[1] - 1.0).abs() < 1e-12);
        assert!((sums[2] - 1.0).abs() < 1e-12);
        assert!((length(x) - 1.0).abs() < 1e-12);
    }
}
