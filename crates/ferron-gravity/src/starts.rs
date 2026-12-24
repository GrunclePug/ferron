//! Many bodies to start with: balls, star clusters, galaxies and a whole universe.

mod galaxy;
mod universe;

use std::f64::consts::TAU;

use ferron_core::glam::DVec3;
use ferron_core::{D3, Dim, Rng};

use crate::Body;

pub use galaxy::{Galaxy, GalaxyBodies, Part};
pub use universe::Universe;

/// A number from 0 up to, but not including, 1, in steps of 2^-48.
fn random(rng: &mut Rng) -> f64 {
    let high = f64::from(rng.next_u32() >> 8);
    let low = f64::from(rng.next_u32() >> 8);
    (high + low / 16_777_216.0) / 16_777_216.0
}

/// A number from the normal distribution (Box and Muller 1958).
fn normal(rng: &mut Rng) -> f64 {
    (-2.0 * libm::log(1.0 - random(rng))).sqrt() * libm::cos(TAU * random(rng))
}

/// A vector of length 1 that points anywhere.
fn direction<D: Dim>(rng: &mut Rng) -> D::DVec {
    loop {
        let to = D::dvec(|_| normal(rng));
        let length = D::dot(to, to).sqrt();
        if length > 1e-9 {
            return to * (1.0 / length);
        }
    }
}

/// Bodies spread evenly over a ball, or over a disc in 2D, around the origin. All are at rest and
/// have the same mass.
///
/// Gravity makes them fall into the middle all at once, after a time of
/// `π/2 √(radius³ / (2 gravity mass))` in 3D.
pub fn ball<D: Dim>(count: usize, mass: f64, radius: f64, rng: &mut Rng) -> Vec<Body<D>> {
    (0..count)
        .map(|_| {
            let far = radius * libm::pow(random(rng), 1.0 / D::AXES as f64);
            Body {
                mass: mass / count as f64,
                place: direction::<D>(rng) * far,
                velocity: D::DVec::default(),
            }
        })
        .collect()
}

/// A round star cluster that stays as it is, after Plummer 1911. Half of it is within 1.3 times
/// the `radius`, and it has no edge, though the outermost thousandth is left out.
///
/// The speeds are sampled as in Aarseth, Hénon and Wielen 1974.
pub fn plummer(count: usize, mass: f64, radius: f64, gravity: f64, rng: &mut Rng) -> Vec<Body<D3>> {
    let escape = (2.0 * gravity * mass / radius).sqrt();
    let mut bodies: Vec<Body<D3>> = (0..count)
        .map(|_| {
            let inside = 0.999 * random(rng);
            // A body at the very middle would do no harm, but 1 / 0 would.
            let far = 1.0 / (libm::pow(inside.max(1e-12), -2.0 / 3.0) - 1.0).sqrt();
            // The speed by that needed to escape, `q`, is there `q² (1 - q²)^3.5` times.
            let speed = loop {
                let q = random(rng);
                if 0.1 * random(rng) < q * q * libm::pow(1.0 - q * q, 3.5) {
                    break q * escape / libm::pow(1.0 + far * far, 0.25);
                }
            };
            Body {
                mass: mass / count as f64,
                place: direction::<D3>(rng) * (far * radius),
                velocity: direction::<D3>(rng) * speed,
            }
        })
        .collect();
    rest(&mut bodies);
    bodies
}

/// Bring the centre of mass to the origin, and to rest.
fn rest(bodies: &mut [Body<D3>]) {
    let (mut place, mut velocity, mut mass) = (DVec3::ZERO, DVec3::ZERO, 0.0);
    for body in &*bodies {
        place += body.place * body.mass;
        velocity += body.velocity * body.mass;
        mass += body.mass;
    }
    if mass > 0.0 {
        for body in bodies {
            body.place -= place / mass;
            body.velocity -= velocity / mass;
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::D2;

    use super::*;

    #[test]
    fn a_ball_is_even() {
        fn half<D: Dim>() -> f64 {
            let bodies = ball::<D>(20_000, 3.0, 2.0, &mut Rng::new(1, 0));
            let mass: f64 = bodies.iter().map(|body| body.mass).sum();
            assert!((mass - 3.0).abs() < 1e-9);
            let inside = bodies.iter().filter(|b| D::dot(b.place, b.place) < 1.0);
            inside.count() as f64 / 20_000.0
        }
        assert!((half::<D2>() - 0.25).abs() < 0.01);
        assert!((half::<D3>() - 0.125).abs() < 0.01);
    }

    #[test]
    fn a_cluster_has_the_right_shape_and_energy() {
        let (count, mass, radius, gravity) = (50_000, 2.0, 3.0, 5.0);
        let bodies = plummer(count, mass, radius, gravity, &mut Rng::new(2, 0));
        let inside = |far: f64| {
            let inside = bodies.iter().filter(|b| b.place.length() < far * radius);
            inside.count() as f64 / count as f64
        };
        for far in [0.5, 1.0, 2.0, 5.0] {
            let right = libm::pow(1.0 + 1.0 / (far * far), -1.5) / 0.999;
            assert!((inside(far) - right).abs() < 0.01, "{far}");
        }
        // 3π/64 G M²/a, half of what the potential energy is.
        let kinetic: f64 = bodies
            .iter()
            .map(|b| 0.5 * b.mass * b.velocity.length_squared())
            .sum();
        let right = 3.0 * std::f64::consts::PI / 64.0 * gravity * mass * mass / radius;
        assert!((kinetic / right - 1.0).abs() < 0.02, "{}", kinetic / right);
    }
}
