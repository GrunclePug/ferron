//! Where a person can walk: simple boxes and slopes.

use glam::{Affine3A, Vec2, Vec3};

/// How tall people are, in metres.
pub const TALL: f32 = 1.7;
/// How high their eyes are.
pub const EYES: f32 = 1.6;
/// How high a step one can take without a slope.
const STEP: f32 = 0.36;
/// Half the width of a person.
const WIDE: f32 = 0.24;

/// A box that can be turned around the vertical axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    /// Its middle.
    pub middle: Vec3,
    /// Half its size.
    pub half: Vec3,
    /// Its own direction of `x`, as seen from above: `x` and `z`.
    pub along: Vec2,
}

impl Solid {
    /// One that isn't turned.
    pub fn new(middle: Vec3, size: Vec3) -> Self {
        Self {
            middle,
            half: size / 2.0,
            along: Vec2::X,
        }
    }

    /// Between two corners.
    pub fn between(low: Vec3, high: Vec3) -> Self {
        Self::new((low + high) / 2.0, high - low)
    }

    /// Move it to a place, where its middle is at `middle`.
    pub(super) fn put(&mut self, place: Affine3A, middle: Vec3) {
        self.middle = place.transform_point3(middle);
        let x = Vec3::from(place.matrix3.x_axis);
        self.along = Vec2::new(x.x, x.z).normalize_or(Vec2::X);
    }

    /// A point as seen from the middle of the box, from above.
    fn seen(&self, p: Vec3) -> Vec2 {
        let d = Vec2::new(p.x - self.middle.x, p.z - self.middle.z);
        Vec2::new(d.dot(self.along), d.dot(self.along.perp()))
    }
}

/// A slope between two heights, such as stairs. Seen from above it is a rectangle along the axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slope {
    /// The corner with the lowest `x` and `z`.
    pub low: Vec2,
    /// The other corner.
    pub high: Vec2,
    /// Height at the lowest `x` or `z`, and at the highest.
    pub heights: [f32; 2],
    /// Whether it climbs along `x`. Otherwise it climbs along `z`.
    pub along_x: bool,
}

impl Slope {
    fn height(&self, p: Vec3) -> Option<f32> {
        let q = Vec2::new(p.x, p.z);
        if q.cmplt(self.low).any() || q.cmpgt(self.high).any() {
            return None;
        }
        let part = (q - self.low) / (self.high - self.low);
        let t = if self.along_x { part.x } else { part.y };
        Some(self.heights[0] + (self.heights[1] - self.heights[0]) * t)
    }
}

/// Where a person can walk.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Walk {
    /// Boxes to stand on, or that are in the way.
    pub solids: Vec<Solid>,
    /// Stairs.
    pub slopes: Vec<Slope>,
}

impl Walk {
    /// The highest ground below a person whose feet are at `p`, that they can step on.
    pub fn ground(&self, p: Vec3) -> Option<f32> {
        let most = p.y + STEP;
        let boxes = self
            .solids
            .iter()
            .filter(|solid| {
                let q = solid.seen(p).abs();
                q.x < solid.half.x && q.y < solid.half.z
            })
            .map(|solid| solid.middle.y + solid.half.y);
        let slopes = self.slopes.iter().filter_map(|slope| slope.height(p));
        boxes
            .chain(slopes)
            .filter(|y| *y <= most)
            .max_by(f32::total_cmp)
    }

    /// Where the feet of a person are who stands at `from` and walks by `by` along `x` and `z`. They
    /// slide along walls, climb stairs, and fall to the ground at once.
    pub fn step(&self, from: Vec3, by: Vec2) -> Vec3 {
        let mut at = from;
        // Short steps, so that nobody gets through a door.
        let count = libm::ceilf(by.length() / 0.1).max(1.0);
        for _ in 0..count as u32 {
            let mut next = at + Vec3::new(by.x, 0.0, by.y) / count;
            for _ in 0..3 {
                for solid in &self.solids {
                    let (low, high) =
                        (solid.middle.y - solid.half.y, solid.middle.y + solid.half.y);
                    if high <= next.y + STEP || low >= next.y + TALL {
                        continue;
                    }
                    let q = solid.seen(next);
                    let half = Vec2::new(solid.half.x, solid.half.z);
                    let near = q.clamp(-half, half);
                    let away = q - near;
                    let far = away.length();
                    let out = if far >= WIDE {
                        continue;
                    } else if far > 1e-5 {
                        away * ((WIDE - far) / far)
                    } else {
                        // Inside: out through the nearest side.
                        let left = half - q.abs();
                        if left.x < left.y {
                            Vec2::new((left.x + WIDE).copysign(q.x), 0.0)
                        } else {
                            Vec2::new(0.0, (left.y + WIDE).copysign(q.y))
                        }
                    };
                    let out = solid.along * out.x + solid.along.perp() * out.y;
                    next += Vec3::new(out.x, 0.0, out.y);
                }
            }
            match self.ground(next) {
                Some(y) => at = Vec3::new(next.x, y, next.z),
                // There is nothing to stand on.
                None => return at,
            }
        }
        at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn people_stop_at_walls_and_climb_stairs() {
        let walk = Walk {
            solids: vec![
                Solid::between(Vec3::new(-5.0, -1.0, -5.0), Vec3::new(5.0, 0.0, 5.0)),
                Solid::between(Vec3::new(1.0, 0.0, -5.0), Vec3::new(1.2, 2.5, 1.0)),
                Solid::between(Vec3::new(-5.0, 1.8, -5.0), Vec3::new(5.0, 2.0, -3.0)),
            ],
            slopes: vec![Slope {
                low: Vec2::new(-1.0, -3.0),
                high: Vec2::new(0.0, 0.0),
                heights: [2.0, 0.0],
                along_x: false,
            }],
        };
        // Against the wall, and along it.
        let at = walk.step(Vec3::new(0.0, 0.0, 0.5), Vec2::new(3.0, 0.2));
        assert!((at.x - (1.0 - WIDE)).abs() < 1e-3 && at.z > 0.6, "{at}");
        // Up the stairs, and onto the floor above.
        let at = walk.step(Vec3::new(-0.5, 0.0, 0.5), Vec2::new(0.0, -4.5));
        assert!((at.y - 2.0).abs() < 1e-5, "{at}");
        // Beside them, it goes on below.
        let at = walk.step(Vec3::new(-3.0, 0.0, 0.5), Vec2::new(0.0, -4.5));
        assert_eq!(at.y, 0.0);
        // Nobody walks off the edge of the world.
        let at = walk.step(Vec3::new(-3.0, 0.0, 0.5), Vec2::new(-9.0, 0.0));
        assert!(at.x > -5.0, "{at}");
    }

    #[test]
    fn a_turned_box_is_in_the_way_where_it_is() {
        let mut door = Solid::new(Vec3::ZERO, Vec3::new(1.0, 2.0, 0.04));
        door.put(
            Affine3A::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec3::new(0.5, 1.0, 0.0),
        );
        // Turned to the left, it goes from the hinge towards -z.
        assert!(
            (door.middle - Vec3::new(0.0, 1.0, -0.5)).length() < 1e-5,
            "{door:?}"
        );
        let floor = Solid::between(Vec3::new(-5.0, -1.0, -5.0), Vec3::new(5.0, 0.0, 5.0));
        let walk = Walk {
            solids: vec![floor, door],
            slopes: vec![],
        };
        let at = walk.step(Vec3::new(-1.0, 0.0, -0.5), Vec2::new(2.0, 0.0));
        assert!(at.x < -0.2, "{at}");
        let at = walk.step(Vec3::new(-1.0, 0.0, 1.0), Vec2::new(2.0, 0.0));
        assert!((at.x - 1.0).abs() < 1e-5, "{at}");
    }
}
