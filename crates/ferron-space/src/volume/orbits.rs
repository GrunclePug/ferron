//! The ellipses that bodies follow, for drawing them.

use ferron_core::glam::DVec3;

use super::almanac::Place;
use super::bodies::BODIES;
use crate::solar::{BODY_EARTH, BODY_EUROPA, BODY_IO, BODY_JUPITER, BODY_MOON, BODY_SUN, PULLS};

/// The ellipse on which a body goes around another one, as long as nothing else pulls it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orbit {
    /// The body that it goes around.
    pub around: usize,
    /// Half of the long axis in km.
    pub size: f64,
    /// How far it is from a circle: 0 for one, 1 for a line.
    pub flatness: f64,
    /// How long one round takes, in seconds.
    pub period: f64,
    /// Towards the closest point, with the length of half the long axis.
    long: DVec3,
    /// Across that, with the length of half the short axis.
    short: DVec3,
    /// The angle on the circle around the ellipse at which the body is.
    now: f64,
}

/// The body that another one goes around.
pub fn parent(body: usize) -> Option<usize> {
    match body {
        BODY_SUN => None,
        BODY_MOON => Some(BODY_EARTH),
        BODY_IO | BODY_EUROPA => Some(BODY_JUPITER),
        _ => Some(BODY_SUN),
    }
}

impl Orbit {
    /// The orbit of a body. `None` for the Sun.
    pub fn of(places: &[Place; BODIES], body: usize) -> Option<Self> {
        let around = parent(body)?;
        let pull = PULLS[around] + PULLS[body];
        let away = places[body].at - places[around].at;
        let speed = places[body].velocity - places[around].velocity;
        let distance = away.length();
        let size = 1.0 / (2.0 / distance - speed.length_squared() / pull);
        let turn = away.cross(speed);
        let toward = speed.cross(turn) / pull - away / distance;
        let flatness = toward.length();
        if !(size > 0.0 && flatness < 1.0) {
            return None;
        }
        // On a circle, every point is as close as the others.
        let first = toward.normalize_or(away / distance);
        let short = size * libm::sqrt(1.0 - flatness * flatness);
        let second = turn.normalize().cross(first);
        Some(Self {
            around,
            size,
            flatness,
            period: std::f64::consts::TAU * libm::sqrt(size * size * size / pull),
            long: first * size,
            short: second * short,
            now: libm::atan2(away.dot(second) / short, away.dot(first) / size + flatness),
        })
    }

    /// Points on it, seen from the body in the middle. The body is on the middle one, and the
    /// points are closer to each other near it, so that the line is smooth from there too.
    pub fn points(&self, on_each_side: u32) -> impl Iterator<Item = DVec3> {
        let orbit = *self;
        let steps = f64::from(on_each_side.max(1));
        (0..=2 * on_each_side.max(1)).map(move |i| {
            let part = f64::from(i) / steps - 1.0;
            let angle = orbit.now + std::f64::consts::PI * part * part * part;
            let (sin, cos) = libm::sincos(angle);
            orbit.long * (cos - orbit.flatness) + orbit.short * sin
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solar::AU_KM;
    use crate::volume::Almanac;
    use crate::volume::bodies::NAMES;

    /// Against the lengths of the years and months in NASA's planetary fact sheets, in days, and
    /// the long axes in millions of km.
    #[test]
    fn orbits_are_as_large_as_they_are_known_to_be() {
        let known = [
            (1, 87.969, 57.909),
            (2, 224.701, 108.210),
            (3, 365.256, 149.598),
            (4, 27.3217, 0.3844),
            (5, 686.980, 227.956),
            (6, 4332.589, 778.479),
            (7, 1.769, 0.4218),
            (8, 3.551, 0.6711),
            (9, 10_759.22, 1432.041),
            (10, 30_685.4, 2867.043),
            (11, 60_189.0, 4514.953),
        ];
        let places = Almanac::new().places();
        assert!(Orbit::of(&places, BODY_SUN).is_none());
        for (body, days, size) in known {
            let orbit = Orbit::of(&places, body).expect("it goes around something");
            println!(
                "{}: {:.3} days (known {days}), {:.3} million km (known {size})",
                NAMES[body],
                orbit.period / 86_400.0,
                orbit.size / 1e6
            );
            // The others pull too, so the ellipse changes a little all the time.
            assert!((orbit.period / 86_400.0 / days - 1.0).abs() < 0.03);
            assert!((orbit.size / 1e6 / size - 1.0).abs() < 0.02);
            // The line goes through the body, and ends where it starts.
            let points: Vec<_> = orbit.points(100).collect();
            let away = places[body].at - places[orbit.around].at;
            assert!(points[100].distance(away) < 1e-9 * AU_KM);
            assert!(points[0].distance(points[200]) < 1e-9 * AU_KM);
        }
    }
}
