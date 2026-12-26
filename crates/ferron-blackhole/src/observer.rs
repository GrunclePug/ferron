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
}
