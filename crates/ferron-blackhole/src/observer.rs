//! Who looks at the black hole: at rest, in orbit, or on the way in, with a clock and directions
//! of their own.

use glam::{DVec3, DVec4};

use crate::rays::{Kerr, Place, Ray};

/// An observer somewhere around a black hole: where they are, how they move, and which ways are
/// ahead, up and to the right for them. All four are at right angles to each other and of length
/// one, measured with the metric there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observer {
    pub kerr: Kerr,
    pub place: Place,
    pub velocity: DVec4,
    pub right: DVec4,
    pub up: DVec4,
    pub ahead: DVec4,
}

/// How something moves around the hole.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Motion {
    /// Stays where it is, against the pull of the hole. There is no such thing inside the
    /// ergosphere, where space itself is dragged along.
    AtRest,
    /// Has no spin around the axis, but is dragged along by the hole. Stays at its radius.
    Dragged,
    /// Circles the hole in the plane of its equator, without an engine.
    Orbit,
    /// Falls freely in from far away, where it was at rest.
    Falling,
}

/// Something that can't move in the way it was asked to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MotionError {
    #[error("nothing can stay at rest this close to a spinning black hole")]
    Dragged,
    #[error("nothing can stay at its radius inside a black hole")]
    Inside,
    #[error("there is no orbit this close to the black hole")]
    NoOrbit,
}

impl Kerr {
    /// Length of a vector with its index up, squared. Negative for things slower than light.
    pub fn dot(self, place: &Place, a: DVec4, b: DVec4) -> f64 {
        (self.metric(place.radius, place.direction.z) * a).dot(b)
    }

    /// The four-velocity of something that goes around by `omega` for each unit of time far away,
    /// or `None` where nothing can.
    pub fn circling(self, place: &Place, omega: f64) -> Option<DVec4> {
        let along = DVec4::new(1.0, 0.0, 0.0, omega * place.width());
        let length = self.dot(place, along, along);
        (length < 0.0).then(|| along / libm::sqrt(-length))
    }

    /// The four-velocity for a way to move.
    pub fn velocity(self, place: &Place, motion: Motion) -> Result<DVec4, MotionError> {
        let (r, a) = (place.radius, self.spin);
        let outside = r > self.horizon();
        match motion {
            Motion::AtRest => self.circling(place, 0.0).ok_or(MotionError::Dragged),
            Motion::Dragged => {
                if !outside {
                    return Err(MotionError::Inside);
                }
                // The turn that leaves it without any spin around the axis.
                let wide = place.width();
                let square = r * r + a * a;
                let omega = 2.0 * a * r / (square * square - a * a * self.delta(r) * wide * wide);
                self.circling(place, omega).ok_or(MotionError::Inside)
            }
            Motion::Orbit => {
                if !outside {
                    return Err(MotionError::NoOrbit);
                }
                let omega = 1.0 / (r * libm::sqrt(r) + a);
                self.circling(place, omega).ok_or(MotionError::NoOrbit)
            }
            Motion::Falling => Ok(self.falling(place, 1.0, 0.0)),
        }
    }

    /// The four-velocity of something that falls in with this energy and spin around the axis, for
    /// each unit of its mass, and stays at its angle to the axis. That is a free fall in the plane
    /// of the equator, and along the axis without spin. With energy 1 and no spin it is one
    /// everywhere.
    pub fn falling(self, place: &Place, energy: f64, spin: f64) -> DVec4 {
        let (r, a) = (place.radius, self.spin);
        let wide = place.width();
        let sigma = self.sigma(r, place.direction.z);
        // Carter's constant, so that it doesn't move to or from the axis.
        let across = a * energy * wide - if spin == 0.0 { 0.0 } else { spin / wide };
        let part = across * across + a * a * (1.0 - wide * wide);
        let lead = energy * (r * r + a * a) - a * spin;
        let speed = libm::sqrt((lead * lead - self.delta(r) * (r * r + part)).max(0.0));
        // (lead - speed) / Δ without the loss of digits at the horizon.
        let inflow = (r * r + part) / (lead + speed);
        DVec4::new(
            lead + 2.0 * r * inflow - a * wide * across,
            -speed,
            0.0,
            a * wide * inflow - across,
        ) / sigma
    }
}

impl Observer {
    /// Someone at a place who looks towards the black hole, with its axis up.
    ///
    /// The middle of their view is light without spin around the axis for somebody who stays
    /// outside. Those who fall look along the light that falls in with them, which works inside of
    /// the horizon too.
    pub fn new(kerr: Kerr, place: Place, motion: Motion) -> Result<Self, MotionError> {
        let velocity = kerr.velocity(&place, motion)?;
        let ahead = if motion == Motion::Falling {
            DVec4::new(1.0, -1.0, 0.0, 0.0)
        } else {
            -(kerr.inverse_metric(place.radius, place.direction.z) * DVec4::Y)
        };
        Ok(Self::looking(kerr, place, velocity, ahead))
    }

    /// Someone who moves at `velocity` and looks `ahead`, as well as that can be done at right
    /// angles to their time.
    pub fn looking(kerr: Kerr, place: Place, velocity: DVec4, ahead: DVec4) -> Self {
        let mut frame = [velocity, ahead, -DVec4::Z, DVec4::W];
        for index in 1..4 {
            let mut vector = frame[index];
            for (earlier, sign) in frame[..index].iter().zip([-1.0, 1.0, 1.0]) {
                vector -= *earlier * (sign * kerr.dot(&place, vector, *earlier));
            }
            let length = kerr.dot(&place, vector, vector);
            frame[index] = vector / libm::sqrt(length);
        }
        Self {
            kerr,
            place,
            velocity,
            ahead: frame[1],
            up: frame[2],
            right: frame[3],
        }
    }

    /// Turn the head: `right` around their up, then `up` around their right. Angles in radians.
    pub fn turned(self, right: f64, up: f64) -> Self {
        let (sin, cos) = libm::sincos(right);
        let ahead = self.ahead * cos + self.right * sin;
        let side = self.right * cos - self.ahead * sin;
        let (sin, cos) = libm::sincos(up);
        Self {
            ahead: ahead * cos + self.up * sin,
            up: self.up * cos - ahead * sin,
            right: side,
            ..self
        }
    }

    /// The light that reaches them from the direction `(right, up, ahead)`.
    pub fn sees(&self, direction: DVec3) -> Ray {
        let to = direction.normalize();
        let from = self.right * to.x + self.up * to.y + self.ahead * to.z;
        let metric = self.kerr.metric(self.place.radius, self.place.direction.z);
        Ray::arriving(self.kerr, &self.place, metric * (self.velocity - from))
    }

    /// How far from straight ahead the shadow of the hole ends, in radians: to the right for a
    /// `turn` of 0, and up for one of a quarter circle. `dark` tells which light belongs to it, such
    /// as [`Ray::is_of_the_hole`]. Straight ahead has to be dark.
    pub fn edge(&self, turn: f64, dark: impl Fn(&Ray) -> bool) -> f64 {
        let (up, right) = libm::sincos(turn);
        let (mut inside, mut outside) = (0.0, std::f64::consts::PI);
        for _ in 0..40 {
            let middle = 0.5 * (inside + outside);
            let (sin, cos) = libm::sincos(middle);
            if dark(&self.sees(DVec3::new(sin * right, sin * up, cos))) {
                inside = middle;
            } else {
                outside = middle;
            }
        }
        0.5 * (inside + outside)
    }

    /// Where the shadow begins and ends to the left and right of straight ahead, as angles to the
    /// right. For somebody who moves to the side it isn't straight ahead: light seems to come from
    /// where they go. `None` if there is no shadow at that height.
    pub fn shadow(&self, dark: impl Fn(&Ray) -> bool) -> Option<[f64; 2]> {
        let at = |angle: f64| {
            let (sin, cos) = libm::sincos(angle);
            dark(&self.sees(DVec3::new(sin, 0.0, cos)))
        };
        // Further and further to both sides, in steps that can't miss it.
        let step = (2.0 / self.place.radius).min(0.05);
        let steps = (std::f64::consts::PI / step) as i32;
        let middle = (0..=steps)
            .flat_map(|index| [step, -step].map(|side| side * f64::from(index)))
            .find(|&angle| at(angle))?;
        let edge = |step: f64| {
            let (mut inside, mut outside) = (middle, middle + step);
            for _ in 0..2 * steps {
                if !at(outside) {
                    break;
                }
                (inside, outside) = (outside, outside + step);
            }
            for _ in 0..40 {
                let half = 0.5 * (inside + outside);
                if at(half) {
                    inside = half;
                } else {
                    outside = half;
                }
            }
            0.5 * (inside + outside)
        };
        Some([edge(-step), edge(step)])
    }
}

/// Somebody who falls into the hole freely, from rest far away, with a clock of their own. They
/// keep their angle to the axis.
///
/// The way goes on through the horizon without a jump, because the coordinates do. Behind the inner
/// horizon of a spinning hole the metric is still a solution, but no longer what is really there:
/// light that falls in late has endless energy there, and changes the hole (Poisson and Israel
/// 1990). So a way that means something ends above [`Kerr::inner_horizon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fall {
    pub kerr: Kerr,
    pub place: Place,
    /// Time on their own clock since the start, in units of the mass.
    pub clock: f64,
}

impl Fall {
    pub fn new(kerr: Kerr, place: Place) -> Self {
        Self {
            kerr,
            place,
            clock: 0.0,
        }
    }

    /// Let `own` pass on their clock, or less if they reach the radius `end` before.
    pub fn pass(&mut self, own: f64, end: f64) {
        let mut own = own.min(self.until(end));
        while own > 0.0 {
            // Falls get faster towards the middle, as the power 3/2 of the radius.
            let radius = self.place.radius;
            let step = own.min(0.02 * radius * libm::sqrt(radius));
            let rate = |shift: DVec3| {
                let root = libm::sqrt(radius) + shift.x;
                let place = Place {
                    radius: root * root,
                    ..self.place
                };
                let velocity = self.kerr.falling(&place, 1.0, 0.0);
                let around = if place.width() > 1e-9 {
                    velocity.w / place.width()
                } else {
                    0.0
                };
                DVec3::new(0.5 * velocity.y / root, velocity.x, around)
            };
            let one = rate(DVec3::ZERO);
            let two = rate(one * (0.5 * step));
            let three = rate(two * (0.5 * step));
            let four = rate(three * step);
            let along = (one + (two + three) * 2.0 + four) * (step / 6.0);
            let root = libm::sqrt(radius) + along.x;
            let direction = glam::DQuat::from_rotation_z(along.z) * self.place.direction;
            self.place = Place {
                time: self.place.time + along.y,
                radius: root * root,
                direction,
            };
            self.clock += step;
            own -= step;
        }
    }

    /// Time on their clock until they are at the radius `end`.
    pub fn until(&self, end: f64) -> f64 {
        let square = self.kerr.spin * self.kerr.spin;
        let up = square * self.place.direction.z * self.place.direction.z;
        // With the root of the radius nothing about it is steep. Simpson's rule.
        let [low, high] = [end, self.place.radius].map(|r| libm::sqrt(r.max(0.0)));
        if high <= low {
            return 0.0;
        }
        const PARTS: u32 = 64;
        let part = (high - low) / f64::from(PARTS);
        let sum: f64 = (0..=PARTS)
            .map(|index| {
                let root = low + part * f64::from(index);
                let r = root * root;
                let weight = match index {
                    0 | PARTS => 1.0,
                    _ if index % 2 == 1 => 4.0,
                    _ => 2.0,
                };
                let length = libm::sqrt(r * r + square);
                if length > 0.0 {
                    weight * (r * r + up) / length
                } else {
                    0.0
                }
            })
            .sum();
        std::f64::consts::SQRT_2 * sum * part / 3.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without spin the last way takes `2/3 √(r³/2)`: 4/3 from the horizon. Along the axis of a
    /// spinning hole the speed is `√(2r/(r²+a²))`.
    #[test]
    fn a_fall_takes_as_long_as_it_should() {
        let mut worst = 0.0_f64;
        for from in [2.0, 6.0, 30.0] {
            let place = Place::new(0.0, from, 1.2, 0.3);
            let mut fall = Fall::new(Kerr { spin: 0.0 }, place);
            let left = |r: f64| 2.0 / 3.0 * libm::sqrt(r * r * r / 2.0);
            let all = left(from) - left(0.05);
            worst = worst.max((fall.until(0.05) - all).abs());
            fall.pass(0.6 * all, 0.05);
            worst = worst.max((left(from) - left(fall.place.radius) - fall.clock).abs());
            fall.pass(100.0, 0.05);
            worst = worst.max((fall.place.radius - 0.05).abs());
            worst = worst.max((fall.clock - all).abs());
        }
        println!("without spin, times and places are off by {worst:.1e}");
        assert!(worst < 2e-6);

        let kerr = Kerr { spin: 0.9 };
        let end = 1.01 * kerr.inner_horizon();
        for theta in [0.0, 0.7, 1.5] {
            let start = Place::new(5.0, 8.0, theta, 0.0);
            let mut fall = Fall::new(kerr, start);
            let all = fall.until(end);
            for _ in 0..10 {
                fall.pass(0.1 * all, end);
            }
            let off = (fall.place.radius - end).abs();
            println!("at an angle of {theta}: {all:.4} to the inner horizon, off by {off:.1e}");
            assert!(off < 1e-6);
            // One long pass ends where ten short ones do.
            let mut once = Fall::new(kerr, start);
            once.pass(all, end);
            assert!((once.place.time - fall.place.time).abs() < 1e-6);
            assert!((once.place.direction - fall.place.direction).length() < 1e-6);
            // It is a line that light and matter can follow, with length one per unit of clock.
            let velocity = kerr.falling(&fall.place, 1.0, 0.0);
            assert!((kerr.dot(&fall.place, velocity, velocity) + 1.0).abs() < 1e-9);
        }
        let speed = |r: f64| -kerr.falling(&Place::new(0.0, r, 0.0, 0.0), 1.0, 0.0).y;
        for r in [0.7, 2.0, 9.0] {
            assert!((speed(r) - libm::sqrt(2.0 * r / (r * r + 0.81))).abs() < 1e-12);
        }
    }

    /// Nobody can hover inside the horizon, and all frames stay at right angles on the way in.
    #[test]
    fn frames_hold_through_the_horizon() {
        let kerr = Kerr { spin: 0.8 };
        let mut worst = 0.0_f64;
        for r in [12.0, 3.0, 1.61, 1.0, 0.45] {
            let place = Place::new(0.0, r, 1.1, 2.0);
            let someone = Observer::new(kerr, place, Motion::Falling)
                .unwrap()
                .turned(2.0, -0.7);
            let frame = [someone.velocity, someone.right, someone.up, someone.ahead];
            for (one, a) in frame.iter().enumerate() {
                for (two, b) in frame.iter().enumerate() {
                    let expected = match (one, two) {
                        (0, 0) => -1.0,
                        _ if one == two => 1.0,
                        _ => 0.0,
                    };
                    worst = worst.max((kerr.dot(&place, *a, *b) - expected).abs());
                }
            }
        }
        println!("frames are off by {worst:.1e}");
        assert!(worst < 1e-10);
        let inside = Place::new(0.0, 1.5, 1.1, 0.0);
        for motion in [Motion::AtRest, Motion::Dragged, Motion::Orbit] {
            assert!(Observer::new(kerr, inside, motion).is_err());
        }
    }
}
