//! The orbit of one body around another, as an ellipse or hyperbola.

use std::f64::consts::{PI, TAU};

use ferron_core::Dim;

use crate::Body;

/// The shape and direction of an orbit, and where on it the body is. All angles are in radians.
///
/// In 2D the inclination and the node don't count.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Elements {
    /// Half the long axis of the ellipse. Below 0 for a hyperbola, which isn't closed.
    pub semi_major: f64,
    /// 0 for a circle, below 1 for an ellipse, and above 1 for a hyperbola.
    pub eccentricity: f64,
    /// The angle between the orbit and the xy plane.
    pub inclination: f64,
    /// Where the orbit comes up through the xy plane, as an angle from the x axis.
    pub node: f64,
    /// The angle from the node to the point that is closest to the other body.
    pub periapsis: f64,
    /// The time since the closest point, as an angle that grows evenly.
    pub mean_anomaly: f64,
}

impl Elements {
    /// How fast the mean anomaly grows. `pull` is the constant of gravity times both masses.
    pub fn mean_motion(&self, pull: f64) -> f64 {
        let size = self.semi_major.abs();
        (pull / size).sqrt() / size
    }

    /// The body itself, seen from the other one. Its mass is 0.
    ///
    /// `pull` is the constant of gravity times both masses.
    pub fn body<D: Dim>(&self, pull: f64) -> Body<D> {
        let e = self.eccentricity;
        let size = self.semi_major;
        // Place and velocity with the closest point on the x axis.
        let flat = if e < 1.0 {
            let angle = solve_kepler(self.mean_anomaly, e);
            let (sin, cos) = (libm::sin(angle), libm::cos(angle));
            let round = ((1.0 - e) * (1.0 + e)).sqrt();
            let speed = (pull / size).sqrt() / (1.0 - e * cos);
            [
                size * (cos - e),
                size * round * sin,
                -speed * sin,
                speed * round * cos,
            ]
        } else {
            let angle = solve_hyperbolic(self.mean_anomaly, e);
            let (sinh, cosh) = (libm::sinh(angle), libm::cosh(angle));
            let round = ((e - 1.0) * (e + 1.0)).sqrt();
            let speed = (pull / -size).sqrt() / (e * cosh - 1.0);
            [
                size * (cosh - e),
                -size * round * sinh,
                -speed * sinh,
                speed * round * cosh,
            ]
        };
        let turn = |x: f64, y: f64| {
            let (sin, cos) = (libm::sin(self.periapsis), libm::cos(self.periapsis));
            let (x, y) = (x * cos - y * sin, x * sin + y * cos);
            if D::AXES == 2 {
                return D::dvec(|axis| [x, y][axis]);
            }
            let (y, z) = (
                y * libm::cos(self.inclination),
                y * libm::sin(self.inclination),
            );
            let (sin, cos) = (libm::sin(self.node), libm::cos(self.node));
            D::dvec(|axis| [x * cos - y * sin, x * sin + y * cos, z][axis])
        };
        Body {
            mass: 0.0,
            place: turn(flat[0], flat[1]),
            velocity: turn(flat[2], flat[3]),
        }
    }

    /// The orbit of a body around another, from where it is and how it moves as seen from there.
    ///
    /// `pull` is the constant of gravity times both masses. Angles that a circle or an orbit in
    /// the xy plane doesn't have are 0. In 2D an orbit that goes clockwise has an inclination of
    /// half a turn.
    pub fn of<D: Dim>(place: D::DVec, velocity: D::DVec, pull: f64) -> Self {
        let wide = |v: D::DVec| [v[0], v[1], if D::AXES == 3 { v[2] } else { 0.0 }];
        let (r, v) = (wide(place), wide(velocity));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let length = |a: [f64; 3]| dot(a, a).sqrt();
        let distance = length(r);
        let spin = cross(r, v);
        let semi_major = 1.0 / (2.0 / distance - dot(v, v) / pull);
        // It points from the other body to the closest point, and is as long as the eccentricity.
        let turned = cross(v, spin);
        let closest: [f64; 3] =
            std::array::from_fn(|axis| turned[axis] / pull - r[axis] / distance);
        let eccentricity = length(closest);

        let flat = libm::hypot(spin[0], spin[1]);
        let inclination = libm::atan2(flat, spin[2]);
        let node = if flat > 1e-15 * length(spin) {
            libm::atan2(spin[0], -spin[1])
        } else {
            0.0
        };
        // Two directions in the plane of the orbit: to the node, and a quarter turn on.
        let ahead = [libm::cos(node), libm::sin(node), 0.0];
        let up = cross(spin, ahead).map(|x| x / length(spin));
        let angle = |a: [f64; 3]| libm::atan2(dot(a, up), dot(a, ahead));
        let periapsis = if eccentricity > 1e-15 {
            angle(closest)
        } else {
            0.0
        };
        let past = angle(r) - periapsis;
        let (sin, cos) = (libm::sin(past), libm::cos(past));
        let mean_anomaly = if eccentricity < 1.0 {
            let round = ((1.0 - eccentricity) * (1.0 + eccentricity)).sqrt();
            let angle = libm::atan2(round * sin, eccentricity + cos);
            (angle - eccentricity * libm::sin(angle)).rem_euclid(TAU)
        } else {
            let round = ((eccentricity - 1.0) * (eccentricity + 1.0)).sqrt();
            let sinh = round * sin / (1.0 + eccentricity * cos);
            eccentricity * sinh - libm::asinh(sinh)
        };
        Self {
            semi_major,
            eccentricity,
            inclination,
            node: node.rem_euclid(TAU),
            periapsis: periapsis.rem_euclid(TAU),
            mean_anomaly,
        }
    }
}

/// Solve Kepler's equation `E - e sin(E) = M` for `E`, with `e` from 0 up to 1.
///
/// The solution is in the same turn as `mean_anomaly` after both are brought to 0 up to 2π.
pub fn solve_kepler(mean_anomaly: f64, eccentricity: f64) -> f64 {
    let mean = mean_anomaly.rem_euclid(TAU);
    // From half a turn, Newton's method gets there for any eccentricity.
    let mut angle = if eccentricity > 0.8 {
        PI
    } else {
        mean + eccentricity * libm::sin(mean)
    };
    for _ in 0..50 {
        let off = angle - eccentricity * libm::sin(angle) - mean;
        let change = off / (1.0 - eccentricity * libm::cos(angle));
        angle -= change;
        if change.abs() < 1e-14 {
            break;
        }
    }
    angle
}

/// Solve `e sinh(H) - H = M` for `H`, with `e` above 1.
fn solve_hyperbolic(mean_anomaly: f64, eccentricity: f64) -> f64 {
    // Starting on the far side, every step of Newton's method stays there and gets closer.
    let far = mean_anomaly.abs();
    let mut angle = libm::asinh(
        (far + libm::log(1.0 + 2.0 * far / eccentricity) + 1.0) / (eccentricity - 1.0).min(1.0),
    );
    for _ in 0..100 {
        let off = eccentricity * libm::sinh(angle) - angle - far;
        let change = off / (eccentricity * libm::cosh(angle) - 1.0);
        angle -= change;
        if change.abs() <= 1e-15 * angle.abs() {
            break;
        }
    }
    angle.copysign(mean_anomaly)
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;

    #[test]
    fn kepler_equations_are_solved() {
        for e in [0.0, 0.1, 0.5, 0.79, 0.81, 0.95, 0.999, 0.999_999] {
            for i in 0_u8..100 {
                let mean = f64::from(i) * 0.0629;
                let angle = solve_kepler(mean, e);
                let off = angle - e * libm::sin(angle) - mean;
                assert!(off.abs() < 3e-15, "{off:e} at {mean} with {e}");
            }
        }
        for e in [1.000_01, 1.1, 2.0, 30.0] {
            for mean in [-40.0, -0.3, 0.0, 1e-6, 0.02, 1.0, 300.0] {
                let angle = solve_hyperbolic(mean, e);
                let off = e * libm::sinh(angle) - angle - mean;
                assert!(
                    off.abs() < 1e-14 * mean.abs().max(1.0),
                    "{off:e} at {mean} with {e}"
                );
            }
        }
    }

    #[test]
    fn elements_come_back() {
        let ellipse = Elements {
            semi_major: 2.5,
            eccentricity: 0.3,
            inclination: 0.7,
            node: 4.0,
            periapsis: 1.2,
            mean_anomaly: 5.1,
        };
        let hyperbola = Elements {
            semi_major: -1.3,
            eccentricity: 1.8,
            mean_anomaly: -3.0,
            ..ellipse
        };
        let flat = |elements: Elements| Elements {
            inclination: 0.0,
            node: 0.0,
            ..elements
        };
        let near = |a: Elements, b: Elements| {
            let pairs = [
                (a.semi_major, b.semi_major),
                (a.eccentricity, b.eccentricity),
                (a.inclination, b.inclination),
                (a.node, b.node),
                (a.periapsis, b.periapsis),
                (a.mean_anomaly, b.mean_anomaly),
            ];
            assert!(
                pairs.iter().all(|(a, b)| (a - b).abs() < 2e-14),
                "{a:?} {b:?}"
            );
        };
        for elements in [ellipse, hyperbola] {
            let body = elements.body::<D3>(7.0);
            near(Elements::of::<D3>(body.place, body.velocity, 7.0), elements);
            let body = elements.body::<D2>(7.0);
            near(
                Elements::of::<D2>(body.place, body.velocity, 7.0),
                flat(elements),
            );
        }
    }

    #[test]
    fn velocity_is_how_the_place_changes() {
        for (semi_major, eccentricity) in [(1.7, 0.6), (-0.8, 1.4)] {
            let at = |mean_anomaly| {
                let elements = Elements {
                    semi_major,
                    eccentricity,
                    inclination: 1.0,
                    node: 2.0,
                    periapsis: 3.0,
                    mean_anomaly,
                };
                (elements.body::<D3>(2.0), elements.mean_motion(2.0))
            };
            let step = 1e-4;
            let (before, _) = at(0.9 - step);
            let (after, motion) = at(0.9 + step);
            let velocity = (after.place - before.place) * (motion / (2.0 * step));
            assert!((velocity - at(0.9).0.velocity).length() < 1e-7);
        }
    }
}
