//! Moves the camera between the bodies and over the ground.

use ferron_core::glam::DVec3;
use ferron_space::solar::{AU_KM, BODY_EARTH, BODY_SUN};
use ferron_space::volume::almanac::seen_from;
use ferron_space::volume::bodies::{RADII, on_map, turn_of};
use ferron_space::volume::presets::{Gaze, Stand, distance_to_fill};
use ferron_space::volume::{Almanac, Camera};

/// How long a flight to another body takes, in seconds.
const FLIGHT: f64 = 3.0;
/// Angle from the top to the bottom of the picture at the end of a flight, in degrees.
const FIELD: f64 = 30.0;
/// How much of the picture a body fills then.
const FILLS: f64 = 0.55;

/// A flight to a body. The distance gets shorter by the same factor in every second, so it can
/// start at the other end of the solar system.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Flight {
    to: usize,
    /// Where it started and where it ends, from the body.
    start: DVec3,
    end: DVec3,
    /// Where the camera looked at first.
    ahead: DVec3,
    field: f64,
    /// How much of it is done, from 0 to 1.
    done: f64,
}

/// Where the camera is, and how it moves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pilot {
    pub stand: Stand,
    pub gaze: Gaze,
    /// The angle from the top to the bottom of the picture in degrees.
    pub field: f64,
    /// How far one looks to the right of and above what the gaze is on, in radians.
    aside: [f64; 2],
    flight: Option<Flight>,
}

fn smooth(part: f64) -> f64 {
    let part = part.clamp(0.0, 1.0);
    part * part * (3.0 - 2.0 * part)
}

/// Turn from one direction to another.
fn between(from: DVec3, to: DVec3, part: f64) -> DVec3 {
    let angle = from.angle_between(to);
    let across = (to - from * to.dot(from))
        .try_normalize()
        .unwrap_or_else(|| from.any_orthonormal_vector());
    let (sin, cos) = libm::sincos(angle * part);
    from * cos + across * sin
}

/// The longitude and latitude of a direction in degrees.
fn side_of(away: DVec3) -> [f64; 2] {
    let away = away.normalize();
    [
        libm::atan2(away.y, away.x).to_degrees(),
        libm::asin(away.z.clamp(-1.0, 1.0)).to_degrees(),
    ]
}

impl Pilot {
    pub fn new(stand: Stand, gaze: Gaze, field: f64) -> Self {
        Self {
            stand,
            gaze,
            field,
            aside: [0.0; 2],
            flight: None,
        }
    }

    /// Whether the camera is on the ground of something, or close above it.
    pub fn is_on_ground(&self) -> bool {
        matches!(self.stand, Stand::Ground { .. })
    }

    /// The body that the picture is about.
    pub fn subject(&self) -> usize {
        match (self.flight, self.gaze) {
            (Some(flight), _) => flight.to,
            (None, Gaze::Body(body)) => body,
            (None, Gaze::Horizon(_)) => self.stand.body(),
        }
    }

    pub fn is_flying(&self) -> bool {
        self.flight.is_some()
    }

    pub fn camera(&self, almanac: &Almanac) -> Camera {
        if let Some(flight) = self.flight {
            let part = smooth(flight.done);
            let (from, to) = (flight.start.length(), flight.end.length());
            let distance = from * libm::pow(to / from, part);
            let side = between(flight.start / from, flight.end / to, part);
            let away = side * distance;
            let ahead = between(flight.ahead, -side, smooth(3.0 * flight.done));
            let place = almanac.places()[flight.to].at + away;
            let field = flight.field + (FIELD - flight.field) * part;
            return Camera::new(place, ahead, DVec3::Z, field.to_radians());
        }
        let camera = self.stand.camera(almanac, self.gaze, self.field);
        camera.turned(self.aside[0], self.aside[1])
    }

    /// Let time pass on a flight. Returns whether the camera moved.
    pub fn step(&mut self, dt: f64) -> bool {
        let Some(flight) = &mut self.flight else {
            return false;
        };
        flight.done += dt / FLIGHT;
        if flight.done >= 1.0 {
            self.stand = Stand::Around {
                body: flight.to,
                side: side_of(flight.end),
                distance: flight.end.length(),
            };
            self.gaze = Gaze::Body(flight.to);
            self.field = FIELD;
            self.aside = [0.0; 2];
            self.flight = None;
        }
        true
    }

    /// Fly to a body, and stop where it is lit from the side.
    pub fn fly_to(&mut self, body: usize, almanac: &Almanac) {
        let camera = self.camera(almanac);
        let places = almanac.places();
        let start = camera.place - places[body].at;
        let from = start.normalize_or(DVec3::X);
        let to_sun = places[BODY_SUN].at - places[body].at;
        let side = if body == BODY_SUN {
            from
        } else {
            (0.6 * from + to_sun.normalize() + 0.15 * DVec3::Z).normalize_or(DVec3::X)
        };
        self.flight = Some(Flight {
            to: body,
            start,
            end: side * distance_to_fill(body, FIELD, FILLS),
            ahead: camera.ahead,
            field: camera.field.to_degrees(),
            done: 0.0,
        });
    }

    /// Look at a body from where the camera is.
    pub fn look_at(&mut self, body: usize) {
        self.gaze = Gaze::Body(body);
        self.aside = [0.0; 2];
    }

    /// Go straight to another place.
    pub fn stand_at(&mut self, stand: Stand, gaze: Gaze, field: f64) {
        *self = Self::new(stand, gaze, field);
    }

    /// Go down to the ground right below, or up from it.
    pub fn land(&mut self, down: bool, almanac: &Almanac) {
        let camera = self.camera(almanac);
        let body = self.stand.body();
        let away = camera.place - almanac.places()[body].at;
        let sun = Gaze::Body(BODY_SUN);
        if down {
            let place = on_map(body, turn_of(body, almanac.moment()).transpose() * away);
            let stand = Stand::Ground {
                body,
                place,
                height: 0.01,
            };
            // To where the Sun is, along the ground.
            let to_sun = stand.camera(almanac, sun, 1.0).ahead;
            let [azimuth, _] = stand.bearing(almanac, to_sun);
            self.stand_at(stand, Gaze::Horizon([azimuth, 5.0]), 60.0);
        } else {
            let stand = Stand::Around {
                body,
                side: side_of(away),
                distance: distance_to_fill(body, FIELD, FILLS),
            };
            self.stand_at(stand, Gaze::Body(body), FIELD);
        }
    }

    /// The pointer went right and down, by parts of the height of the canvas.
    pub fn drag(&mut self, right: f64, down: f64, aside: bool, almanac: &Almanac) {
        if self.flight.is_some() {
            return;
        }
        let angle = self.field.min(90.0);
        match &mut self.stand {
            Stand::Around {
                body,
                side,
                distance,
            } if !aside => {
                // Close to the ground, it should not rush by.
                let height = *distance / RADII[*body][0] - 1.0;
                let rate = 180.0 * height.clamp(1e-4, 1.0);
                side[0] = (side[0] - rate * right).rem_euclid(360.0);
                side[1] = (side[1] + rate * down).clamp(-89.0, 89.0);
            }
            Stand::Around { .. } => {
                self.aside[0] -= (angle * right).to_radians();
                self.aside[1] = (self.aside[1] + (angle * down).to_radians()).clamp(-1.5, 1.5);
            }
            Stand::Ground { .. } => {
                let ahead = self.camera(almanac).ahead;
                let [azimuth, altitude] = self.stand.bearing(almanac, ahead);
                let wide = libm::cos(altitude.to_radians()).max(0.1);
                self.gaze = Gaze::Horizon([
                    (azimuth - angle * right / wide).rem_euclid(360.0),
                    (altitude + angle * down).clamp(-89.0, 89.0),
                ]);
            }
        }
    }

    /// Closer with positive numbers. On the ground, and with `lens`, only the picture gets larger.
    pub fn zoom(&mut self, lines: f64, lens: bool) {
        if self.flight.is_some() {
            return;
        }
        let factor = libm::exp(-0.12 * lines);
        match &mut self.stand {
            Stand::Around { body, distance, .. } if !lens => {
                let radius = RADII[*body][0];
                let height = ((*distance - radius) * factor).clamp(1e-5 * radius, 100.0 * AU_KM);
                *distance = radius + height;
            }
            Stand::Ground { height, .. } if lens => {
                *height = (*height / factor).clamp(0.002, 1e5);
            }
            _ => self.field = (self.field * factor).clamp(0.02, 110.0),
        }
    }

    /// The direction to the Sun from a body, a little to the side of it.
    pub fn above_the_day(body: usize, almanac: &Almanac, distance: f64) -> Stand {
        let places = almanac.places();
        let to_sun = seen_from(&places[BODY_SUN], places[body].at) - places[body].at;
        let [longitude, latitude] = side_of(to_sun);
        Stand::Around {
            body,
            side: [longitude - 15.0, latitude + 12.0],
            distance,
        }
    }

    /// Between the Earth and the Moon, where one sees what the Earth sees of the Moon.
    pub fn before_the_moon(moon: usize, almanac: &Almanac) -> Stand {
        let places = almanac.places();
        let [longitude, latitude] = side_of(places[BODY_EARTH].at - places[moon].at);
        Stand::Around {
            body: moon,
            side: [longitude + 5.0, latitude],
            distance: distance_to_fill(moon, FIELD, 0.7),
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_space::solar::{BODY_JUPITER, BODY_MOON};
    use ferron_space::volume::View;

    use super::*;

    /// From outside of the solar system to a moon, without a jump on the way.
    #[test]
    fn a_flight_ends_in_front_of_the_body() {
        let almanac = Almanac::new();
        let stand = Stand::Around {
            body: BODY_SUN,
            side: [20.0, 30.0],
            distance: 60.0 * AU_KM,
        };
        let mut pilot = Pilot::new(stand, Gaze::Body(BODY_SUN), 50.0);
        for body in [BODY_MOON, BODY_JUPITER, BODY_SUN] {
            pilot.fly_to(body, &almanac);
            let mut before = pilot.camera(&almanac);
            let mut steps = 0;
            while pilot.is_flying() {
                pilot.step(1.0 / 60.0);
                let camera = pilot.camera(&almanac);
                let middle = almanac.places()[body].at;
                let closer = (camera.place - middle).length() / (before.place - middle).length();
                assert!((0.7..1.4).contains(&closer), "{closer} at {steps}");
                assert!(camera.ahead.angle_between(before.ahead) < 0.1);
                before = camera;
                steps += 1;
            }
            assert!((170..200).contains(&steps), "{steps}");
            let view = View::new(&almanac, pilot.camera(&almanac));
            let (place, _) = view
                .camera
                .project(view.bodies[body].away)
                .expect("it is ahead");
            assert!(place.length() < 0.01, "{place}");
            let fills = view.size_of(body) / (0.5 * view.camera.field);
            assert!((fills - FILLS).abs() < 0.02, "{fills}");
            // One sees more of the day than of the night.
            assert!(body == BODY_SUN || view.phase_of(body) < 1.2);
        }
    }

    /// Down to the ground and up again, over the same place.
    #[test]
    fn landing_stays_over_the_place() {
        let almanac = Almanac::new();
        let stand = Pilot::above_the_day(BODY_EARTH, &almanac, 50_000.0);
        let mut pilot = Pilot::new(stand, Gaze::Body(BODY_EARTH), 20.0);
        let middle = almanac.places()[BODY_EARTH].at;
        let above = (pilot.camera(&almanac).place - middle).normalize();
        pilot.land(true, &almanac);
        assert!(pilot.is_on_ground());
        let ground = (pilot.camera(&almanac).place - middle).normalize();
        // The Earth is a little flat, so down isn't quite towards its middle.
        assert!(ground.angle_between(above) < 0.01);
        let before = pilot.camera(&almanac);
        pilot.drag(0.1, 0.0, false, &almanac);
        let turned = pilot.camera(&almanac).ahead.angle_between(before.ahead);
        assert!((turned.to_degrees() - 6.0).abs() < 0.2, "{turned}");
        pilot.land(false, &almanac);
        let above = (pilot.camera(&almanac).place - middle).normalize();
        assert!(ground.angle_between(above) < 0.01);
    }
}
