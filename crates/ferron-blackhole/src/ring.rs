//! Light that circles a black hole: the edge of the shadow, and how thin its rings are.
//!
//! Light can stay at one radius, on an orbit that isn't stable. What passes it by a little goes
//! around a few times and leaves. So each picture has rings inside of rings, one for each half turn,
//! and each is thinner than the one before by the same factor [207].

use std::f64::consts::{PI, TAU};

use crate::rays::{Kerr, Ray};

/// An orbit of light at one radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightOrbit {
    pub radius: f64,
    /// Spin around the axis for each unit of energy.
    pub spin: f64,
    /// Carter's constant over the square of the energy.
    pub carter: f64,
}

impl LightOrbit {
    /// The orbit at a radius. Only for a hole that spins; without spin all of them are at 3.
    fn at(kerr: Kerr, radius: f64) -> Self {
        let (a, r) = (kerr.spin, radius);
        let delta = kerr.delta(r);
        Self {
            radius,
            spin: a + r / a * (r - 2.0 * delta / (r - 1.0)),
            carter: r * r * r / (a * a) * (4.0 * delta / ((r - 1.0) * (r - 1.0)) - r),
        }
    }

    /// Where its light appears for an eye far away at the angle `theta` to the axis: to the right
    /// and up, squared, in units of the mass over the distance.
    fn on_picture(self, kerr: Kerr, theta: f64) -> (f64, f64) {
        let (sin, cos) = libm::sincos(theta);
        let (a, l) = (kerr.spin, self.spin);
        (
            -l / sin,
            self.carter + cos * cos * (a * a - l * l / (sin * sin)),
        )
    }

    /// By which power of e light that is a little off this orbit moves away from it in each half
    /// turn, from north to south or back (Johnson et al. 2020). Rings get thinner and dimmer by the
    /// same.
    pub fn lyapunov(self, kerr: Kerr) -> f64 {
        let (a, r) = (kerr.spin, self.radius);
        let total = self.carter + self.spin * self.spin;
        let bend = a * a - total;
        // Mino time of a half turn, from the roots of the motion between north and south.
        let root = 0.5 * (libm::sqrt(bend * bend + 4.0 * a * a * self.carter) - bend);
        let half_turn = PI
            / libm::sqrt(root)
            / mean(1.0, libm::sqrt(1.0 + a * a * self.carter / (root * root)));
        libm::sqrt(6.0 * r * r + bend) * half_turn
    }
}

/// The mean of Gauss, of the arithmetic and the geometric one, as in elliptic integrals.
fn mean(mut a: f64, mut b: f64) -> f64 {
    for _ in 0..30 {
        (a, b) = (0.5 * (a + b), libm::sqrt(a * b));
    }
    a
}

/// The orbits of light that an eye far away at the angle `theta` to the axis sees as the edge of
/// the shadow, `count` of them all the way around, each with where it appears: to the right and
/// up, in units of the mass over the distance. The axis of the hole points up.
pub fn orbits(kerr: Kerr, theta: f64, count: usize) -> Vec<(LightOrbit, [f64; 2])> {
    let angles = (0..count).map(|index| TAU * (index as f64 + 0.5) / count as f64);
    if kerr.spin.abs() < 1e-6 {
        let size = libm::sqrt(27.0);
        return angles
            .map(|angle| {
                let (sin, cos) = libm::sincos(angle);
                let spin = -size * cos * libm::sin(theta);
                let orbit = LightOrbit {
                    radius: 3.0,
                    spin,
                    carter: 27.0 - spin * spin,
                };
                (orbit, [size * cos, size * sin])
            })
            .collect();
    }
    let height = |radius: f64| LightOrbit::at(kerr, radius).on_picture(kerr, theta).1;
    // Along the axis all of them are at the radius where there is no spin.
    let around = |side: f64| 2.0 * (1.0 + libm::cos(2.0 / 3.0 * libm::acos(side)));
    let a = kerr.spin.abs();
    let (inner, outer) = (around(-a), around(a));
    let polar = bisect(inner, outer, |r| LightOrbit::at(kerr, r).spin * kerr.spin);
    let start = bisect(polar, inner, height);
    let end = bisect(polar, outer, height);
    angles
        .map(|angle| {
            let (sin, cos) = libm::sincos(angle);
            let radius = 0.5 * (start + end) + 0.5 * (end - start) * cos;
            let orbit = LightOrbit::at(kerr, radius);
            let (right, up) = orbit.on_picture(kerr, theta);
            (orbit, [right, libm::sqrt(up.max(0.0)).copysign(sin)])
        })
        .collect()
}

/// Only the points of [`orbits`].
pub fn edge(kerr: Kerr, theta: f64, count: usize) -> Vec<(f64, f64)> {
    let points = orbits(kerr, theta, count).into_iter();
    points.map(|(_, [right, up])| (right, up)).collect()
}

impl Ray {
    /// If this light came out of the dark in front of the horizon and not from the sky, by the
    /// formula for light that stays at one radius: without following it. For any place, inside of
    /// the horizon too.
    pub fn is_of_the_hole(&self) -> bool {
        if self.energy <= 0.0 {
            return true;
        }
        let kerr = self.kerr;
        let spin = self.spin / self.energy;
        let total = self.total / (self.energy * self.energy);
        // The orbit with the same spin, and how much Carter's constant with the square of the spin
        // it has.
        let (radius, most) = if kerr.spin.abs() < 1e-6 {
            (3.0, 27.0)
        } else {
            let around = |side: f64| 2.0 * (1.0 + libm::cos(2.0 / 3.0 * libm::acos(side)));
            let a = kerr.spin.abs();
            let along = spin * kerr.spin.signum();
            let of = |radius: f64| {
                let orbit = LightOrbit::at(kerr, radius);
                (orbit.spin * kerr.spin.signum(), orbit.carter)
            };
            let (inner, outer) = (around(-a), around(a));
            if along >= of(inner).0 {
                (inner, f64::NEG_INFINITY)
            } else if along <= of(outer).0 {
                (outer, f64::NEG_INFINITY)
            } else {
                let radius = bisect(inner, outer, |r| of(r).0 - along);
                (radius, of(radius).1 + spin * spin)
            }
        };
        let outwards = self.v_rate > 0.0;
        // With less than that it never turns around.
        let straight = total < most;
        if self.radius() > radius {
            outwards && straight
        } else {
            outwards || !straight
        }
    }
}

/// Where `f`, positive at `yes`, falls to zero on the way to `no`.
fn bisect(mut yes: f64, mut no: f64, f: impl Fn(f64) -> f64) -> f64 {
    for _ in 0..80 {
        let middle = 0.5 * (yes + no);
        if f(middle) > 0.0 {
            yes = middle;
        } else {
            no = middle;
        }
    }
    yes
}
