//! Solid things that matter runs into.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::{DMat3, DQuat, DVec3, Quat, Vec3};

/// Most obstacles in one simulation.
pub const MAX_OBSTACLES: usize = 32;

/// What happens where matter touches a wall or an obstacle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Contact {
    /// Matter that touches it stays there.
    Stick,
    /// Matter can slide along it and leave it.
    Slide {
        /// Coulomb's coefficient: how much of the force that presses matter against the surface
        /// can hold it in place. 0 for something slippery.
        friction: f32,
    },
}

impl Contact {
    /// Perfectly slippery.
    pub const SLIPPERY: Self = Self::Slide { friction: 0.0 };

    /// The coefficient, or -1 for matter that sticks.
    pub(crate) fn record(self) -> f32 {
        match self {
            Self::Stick => -1.0,
            Self::Slide { friction } => friction,
        }
    }

    pub(crate) fn check(self) -> bool {
        match self {
            Self::Stick => true,
            Self::Slide { friction } => friction.is_finite() && friction >= 0.0,
        }
    }
}

/// The shape of an obstacle. Its axes turn with it, and "up" is its second axis.
///
/// Matter only notices parts that are at least about two cells thick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape<D: Dim> {
    /// Everything below a plane.
    Ground,
    /// A ball, or a disc in 2D.
    Ball {
        /// From its middle to its surface.
        radius: f32,
    },
    /// A box.
    Block {
        /// From its middle to its sides along each axis.
        half: D::Vec,
    },
    /// A rod with round ends along its second axis.
    Capsule {
        /// From its axis to its surface.
        radius: f32,
        /// From its middle to the middle of either round end.
        half_length: f32,
    },
    /// A round bucket that is open at the top.
    Cup {
        /// From its axis to its outside.
        radius: f32,
        /// Half its height, with the bottom.
        half_height: f32,
        /// How thick its sides and its bottom are.
        wall: f32,
    },
    /// Two round rooms with a narrow neck between them.
    Hourglass {
        /// The inner radius of the rooms at their widest.
        radius: f32,
        /// The inner radius of the neck.
        neck: f32,
        /// From the neck to the end of either room, inside.
        half_height: f32,
        /// How much wider the rooms get for each metre away from the neck.
        slope: f32,
        /// How thick the glass is where it is thinnest.
        wall: f32,
    },
}

/// Something solid that matter can't enter. It moves as it is told, whatever pushes against it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obstacle<D: Dim> {
    /// Its shape.
    pub shape: Shape<D>,
    /// Where its middle is.
    pub place: D::Vec,
    /// How it is turned. In 2D only turns in the plane make sense, which are about the third axis.
    pub turn: Quat,
    /// How fast it moves.
    pub velocity: D::Vec,
    /// How fast it turns, in radians per second about each axis. In 2D only the third counts.
    pub spin: Vec3,
    /// How its surface feels.
    pub contact: Contact,
}

/// What matter did to an obstacle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Push {
    /// The force on it, in newtons. In 2D, for one metre of depth.
    pub force: Vec3,
    /// The torque about its middle, in newton metres.
    pub torque: Vec3,
}

/// `Obstacle` in `matter.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Record {
    pub place: [f32; 3],
    /// Like [`Contact::record`].
    pub friction: f32,
    pub velocity: [f32; 3],
    pub kind: u32,
    pub spin: [f32; 3],
    pub slope: f32,
    pub size: [f32; 4],
    /// The axes of the obstacle.
    pub axes: [[f32; 4]; 3],
}

const _: () = assert!(size_of::<Record>() == 112);

impl Record {
    pub const GROUND: u32 = 0;
    pub const BALL: u32 = 1;
    pub const BLOCK: u32 = 2;
    pub const CAPSULE: u32 = 3;
    pub const CUP: u32 = 4;
    pub const HOURGLASS: u32 = 5;
}

/// The three coordinates of a vector, with a third one of 0 in 2D.
pub(crate) fn wide<D: Dim>(vec: D::Vec) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|axis| {
        if axis < D::AXES { vec[axis] } else { 0.0 }
    }))
}

impl<D: Dim> Obstacle<D> {
    /// Something that rests at `place`.
    pub fn resting(shape: Shape<D>, place: D::Vec, contact: Contact) -> Self {
        Self {
            shape,
            place,
            turn: Quat::IDENTITY,
            velocity: D::vec(|_| 0.0),
            spin: Vec3::ZERO,
            contact,
        }
    }

    /// Where it is `time` seconds later.
    pub fn after(&self, time: f64) -> Self {
        let turn = DQuat::from_scaled_axis(self.spin.as_dvec3() * time) * self.turn.as_dquat();
        Self {
            place: D::vec(|axis| {
                (f64::from(self.place[axis]) + f64::from(self.velocity[axis]) * time) as f32
            }),
            turn: turn.normalize().as_quat(),
            ..*self
        }
    }

    /// Whether it moves or turns.
    pub fn moves(&self) -> bool {
        wide::<D>(self.velocity) != Vec3::ZERO || self.spin != Vec3::ZERO
    }

    /// Whether all its numbers are finite and its sizes are above 0.
    pub(crate) fn check(&self) -> bool {
        let sizes: &[f32] = match &self.shape {
            Shape::Ground => &[],
            Shape::Ball { radius } => &[*radius],
            Shape::Block { half } => {
                &std::array::from_fn::<f32, 3, _>(
                    |axis| {
                        if axis < D::AXES { half[axis] } else { 1.0 }
                    },
                )
            }
            Shape::Capsule {
                radius,
                half_length,
            } => &[*radius, *half_length],
            Shape::Cup {
                radius,
                half_height,
                wall,
            } => &[*radius, *half_height, *wall, radius - wall],
            Shape::Hourglass {
                radius,
                neck,
                half_height,
                slope,
                wall,
            } => &[*radius, *neck, *half_height, *slope, *wall],
        };
        sizes.iter().all(|size| size.is_finite() && *size > 0.0)
            && wide::<D>(self.place).is_finite()
            && wide::<D>(self.velocity).is_finite()
            && self.spin.is_finite()
            && self.turn.is_finite()
            && self.turn.is_normalized()
            && self.contact.check()
    }

    pub(crate) fn record(&self) -> Record {
        let (kind, size, slope) = match self.shape {
            Shape::Ground => (Record::GROUND, [0.0; 4], 0.0),
            Shape::Ball { radius } => (Record::BALL, [radius, 0.0, 0.0, 0.0], 0.0),
            Shape::Block { half } => {
                // In 2D it never ends in the third direction.
                let half = Vec3::from_array(std::array::from_fn(|axis| {
                    if axis < D::AXES { half[axis] } else { 1.0e9 }
                }));
                (Record::BLOCK, half.extend(0.0).to_array(), 0.0)
            }
            Shape::Capsule {
                radius,
                half_length,
            } => (Record::CAPSULE, [radius, half_length, 0.0, 0.0], 0.0),
            Shape::Cup {
                radius,
                half_height,
                wall,
            } => (Record::CUP, [radius, half_height, wall, 0.0], 0.0),
            Shape::Hourglass {
                radius,
                neck,
                half_height,
                slope,
                wall,
            } => (Record::HOURGLASS, [radius, half_height, wall, neck], slope),
        };
        let spin = if D::AXES == 2 {
            Vec3::new(0.0, 0.0, self.spin.z)
        } else {
            self.spin
        };
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| (self.turn * axis).extend(0.0));
        Record {
            place: wide::<D>(self.place).to_array(),
            friction: self.contact.record(),
            velocity: wide::<D>(self.velocity).to_array(),
            kind,
            spin: spin.to_array(),
            slope,
            size,
            axes: axes.map(|axis| axis.to_array()),
        }
    }

    /// The direction out of the obstacle at some place, and how far the surface is away in that
    /// direction: below 0 inside. Outside of it the distance can be too short.
    pub fn surface(&self, place: D::Vec) -> (Vec3, f32) {
        let (normal, distance) = self.record().surface(wide::<D>(place).as_dvec3());
        (normal.as_vec3(), distance as f32)
    }
}

impl Record {
    /// [`Obstacle::surface`] with more digits. The same as `surface` in `matter.wgsl`.
    pub fn surface(&self, place: DVec3) -> (DVec3, f64) {
        let axes = DMat3::from_cols_array_2d(&self.axes.map(|axis| {
            let [x, y, z, _] = axis.map(f64::from);
            [x, y, z]
        }));
        let at = axes.transpose() * (place - Vec3::from_array(self.place).as_dvec3());
        let [a, b, c, d] = self.size.map(f64::from);
        // Round shapes: the direction away from the second axis, and how far that is.
        let round = DVec3::new(at.x, 0.0, at.z);
        let across = round.length();
        let out = if across > 0.0 {
            round / across
        } else {
            DVec3::X
        };
        let up = DVec3::Y * if at.y < 0.0 { -1.0 } else { 1.0 };
        let (normal, distance) = match self.kind {
            Self::GROUND => (DVec3::Y, at.y),
            Self::BALL => ball(at, a),
            Self::BLOCK => {
                let over = at.abs() - DVec3::new(a, b, c);
                let sign = |axis: DVec3| axis * if at.dot(axis) < 0.0 { -1.0 } else { 1.0 };
                let x = (sign(DVec3::X), over.x);
                let y = (sign(DVec3::Y), over.y);
                farther(farther(x, y), (sign(DVec3::Z), over.z))
            }
            Self::CAPSULE => ball(at - DVec3::Y * at.y.clamp(-b, b), a),
            Self::CUP => {
                let outside = farther((out, across - a), (up, at.y.abs() - b));
                let room = farther((out, across - (a - c)), (-DVec3::Y, c - b - at.y));
                farther(outside, (-room.0, -room.1))
            }
            _ => {
                let slope = f64::from(self.slope);
                let outside = farther((out, across - a - c), (up, at.y.abs() - b - c));
                let wide = libm::sqrt(d * d + slope * slope * at.y * at.y);
                let side = if wide < a {
                    let steep = slope * slope * at.y / wide;
                    let long = libm::sqrt(1.0 + steep * steep);
                    ((out - DVec3::Y * steep) / long, (across - wide) / long)
                } else {
                    (out, across - a)
                };
                let room = farther(side, (up, at.y.abs() - b));
                farther(outside, (-room.0, -room.1))
            }
        };
        (axes * normal, distance)
    }
}

/// The surface of what is inside both: the one that is farther away.
fn farther(a: (DVec3, f64), b: (DVec3, f64)) -> (DVec3, f64) {
    if b.1 > a.1 { b } else { a }
}

fn ball(at: DVec3, radius: f64) -> (DVec3, f64) {
    let far = at.length();
    let normal = if far > 0.0 { at / far } else { DVec3::Y };
    (normal, far - radius)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferron_core::{D2, D3};

    /// Walks from random places inside to the surface and looks whether it is there.
    fn surfaces_are_where_they_say<D: Dim>(shapes: &[Shape<D>]) {
        let mut rng = ferron_core::Rng::new(3, 0);
        for shape in shapes {
            let mut obstacle = Obstacle::<D>::resting(
                *shape,
                D::vec(|axis| axis as f32 * 0.3 - 0.1),
                Contact::Stick,
            );
            obstacle.turn = if D::AXES == 2 {
                Quat::from_rotation_z(0.7)
            } else {
                Quat::from_scaled_axis(Vec3::new(0.4, -0.8, 0.3))
            };
            assert!(obstacle.check());
            let record = obstacle.record();
            let mut inside = 0;
            for _ in 0..2000 {
                let place = DVec3::from_array(std::array::from_fn(|axis| {
                    let at = f64::from(rng.next_f32()) * 2.4 - 1.2;
                    if axis < D::AXES { at } else { 0.0 }
                }));
                let (normal, distance) = record.surface(place);
                assert!((normal.length() - 1.0).abs() < 1.0e-6);
                if distance < 0.0 {
                    inside += 1;
                    let left = record.surface(place - normal * distance).1;
                    // In the edge between the side and the bottom of a bucket it takes two steps.
                    let edge = matches!(shape, Shape::Cup { .. });
                    let most = if edge { 0.9 * distance } else { -1.0e-6 };
                    assert!(left > most, "{shape:?} at {place}: {left} left");
                }
            }
            assert!(inside > 10, "{shape:?} is only at {inside} places");
        }
    }

    #[test]
    fn surfaces_are_where_the_distance_says() {
        surfaces_are_where_they_say::<D2>(&[
            Shape::Ground,
            Shape::Ball { radius: 0.5 },
            Shape::Block {
                half: [0.3, 0.6].into(),
            },
            Shape::Capsule {
                radius: 0.2,
                half_length: 0.4,
            },
            Shape::Cup {
                radius: 0.6,
                half_height: 0.5,
                wall: 0.1,
            },
        ]);
        surfaces_are_where_they_say::<D3>(&[
            Shape::Ground,
            Shape::Ball { radius: 0.5 },
            Shape::Block {
                half: [0.3, 0.6, 0.4].into(),
            },
            Shape::Capsule {
                radius: 0.2,
                half_length: 0.4,
            },
            Shape::Cup {
                radius: 0.6,
                half_height: 0.5,
                wall: 0.1,
            },
        ]);
    }

    #[test]
    fn an_hourglass_is_open_where_sand_goes() {
        let glass = Obstacle::<D3>::resting(
            Shape::Hourglass {
                radius: 0.4,
                neck: 0.05,
                half_height: 0.8,
                slope: 1.0,
                wall: 0.05,
            },
            [0.0; 3].into(),
            Contact::SLIPPERY,
        );
        for (place, solid) in [
            ([0.0, 0.0, 0.0], false),
            ([0.04, 0.0, 0.0], false),
            ([0.06, 0.0, 0.0], true),
            ([0.3, 0.1, 0.0], true),
            ([0.0, 0.5, 0.39], false),
            ([0.0, 0.5, 0.42], true),
            ([0.0, 0.82, 0.0], true),
            ([0.0, 0.9, 0.0], false),
            ([0.5, 0.0, 0.0], false),
        ] {
            assert_eq!(glass.surface(place.into()).1 < 0.0, solid, "{place:?}");
        }
        // Below the neck the wall faces down and in.
        let (normal, _) = glass.surface([0.0, -0.2, 0.25].into());
        assert!(normal.y < -0.5 && normal.z < -0.5);
    }

    #[test]
    fn obstacles_move_and_turn() {
        let mut ball = Obstacle::<D2>::resting(Shape::Ground, [1.0, 2.0].into(), Contact::SLIPPERY);
        assert!(!ball.moves());
        ball.velocity = [2.0, 0.0].into();
        ball.spin = Vec3::Z;
        assert!(ball.moves());
        let later = ball.after(0.5);
        assert_eq!(later.place, [2.0, 2.0].into());
        assert!(
            (later.turn * Vec3::X)
                .abs_diff_eq(Vec3::new(libm::cosf(0.5), libm::sinf(0.5), 0.0), 1.0e-6)
        );
    }
}
