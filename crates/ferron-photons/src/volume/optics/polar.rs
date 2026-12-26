//! Polarised light: Stokes vectors, what turns one into another, and Fresnel's equations with their
//! phases.
//!
//! These are the exact functions in `f64`. `shaders/volume_optics.wgsl` does the same in `f32`.
//!
//! Light that travels along `d` has its polarisation in a frame: `x` across it, and `y = d × x`. With
//! the field `E = (Ex, Ey)`, as `exp(i (k z - w t))`,
//!
//! ```text
//! I = |Ex|² + |Ey|²    Q = |Ex|² - |Ey|²    U + i V = 2 Ex* Ey
//! ```
//!
//! so `Q` is 1 for a field along `x`, `U` for one halfway between `x` and `y`, and `V` for one that
//! turns from `x` to `y`, around `d` like a right hand (which optics calls left circular light).

use glam::DVec3;

use super::complex::{Complex, complex};

/// Light with its polarisation: `I`, `Q`, `U` and `V`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stokes(pub [f64; 4]);

impl Stokes {
    /// Light that isn't polarised.
    pub const PLAIN: Self = Self([1.0, 0.0, 0.0, 0.0]);

    /// Light from a field.
    pub fn of(field: [Complex; 2]) -> Self {
        let [x, y] = field;
        let both = x.conj() * y * 2.0;
        Self([
            x.square() + y.square(),
            x.square() - y.square(),
            both.re,
            both.im,
        ])
    }

    /// Light whose field goes back and forth at an angle from `x` towards `y`.
    pub fn linear(angle: f64) -> Self {
        Self([1.0, libm::cos(2.0 * angle), libm::sin(2.0 * angle), 0.0])
    }

    /// The same light in a frame that is turned by an angle from `x` towards `y`.
    pub fn seen_from(self, angle: f64) -> Self {
        let [i, q, u, v] = self.0;
        let (cos, sin) = (libm::cos(2.0 * angle), libm::sin(2.0 * angle));
        Self([i, q * cos + u * sin, u * cos - q * sin, v])
    }

    /// What a delay between two parts of the field makes of it. The two numbers are the delay in radians
    /// of the field along `y` over that along `x`, and of the one a right angle further than halfway
    /// between them over the one halfway. If both are there, it is a delay for a direction in between.
    pub fn delayed(self, delay: [f64; 2]) -> Self {
        let angle = libm::hypot(delay[0], delay[1]);
        if angle == 0.0 {
            return self;
        }
        let [i, q, u, v] = self.0;
        let (a, b) = (delay[0] / angle, delay[1] / angle);
        let (along, beside) = (a * q + b * u, a * u - b * q);
        let turned = complex(beside, v) * Complex::turn(angle);
        Self([
            i,
            a * along - b * turned.re,
            b * along + a * turned.re,
            turned.im,
        ])
    }

    /// Part of the light that is polarised.
    pub fn polarised(self) -> f64 {
        let [i, q, u, v] = self.0;
        libm::sqrt(q * q + u * u + v * v) / i
    }

    /// Part that is polarised in a line.
    pub fn linearly(self) -> f64 {
        let [i, q, u, _] = self.0;
        libm::hypot(q, u) / i
    }
}

/// What something does to the two parts of the field if it mixes neither into the other. In numbers
/// for light, this is a Mueller matrix with four different entries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Change {
    /// Part of the light without polarisation that goes on.
    pub whole: f64,
    /// Between `I` and `Q`.
    pub cross: f64,
    /// Between `U` and `V`: `a* b` for the two factors.
    pub twist: Complex,
}

impl Change {
    /// From the factors for the field along `x` and along `y`. `flow` is the factor from their squares
    /// to the energy that goes on.
    pub fn of(a: Complex, b: Complex, flow: f64) -> Self {
        Self {
            whole: 0.5 * flow * (a.square() + b.square()),
            cross: 0.5 * flow * (a.square() - b.square()),
            twist: a.conj() * b * flow,
        }
    }

    /// The light that goes on.
    pub fn apply(&self, light: Stokes) -> Stokes {
        let [i, q, u, v] = light.0;
        let twisted = self.twist * complex(u, v);
        Stokes([
            self.whole * i + self.cross * q,
            self.cross * i + self.whole * q,
            twisted.re,
            twisted.im,
        ])
    }

    /// For a sheet that lets the parts `along` and
    /// `across` of the light through.
    pub fn sheet(along: f64, across: f64) -> Self {
        Self::of(libm::sqrt(along).into(), libm::sqrt(across).into(), 1.0)
    }

    /// The part of the field along `y` falls behind by an angle.
    pub fn delay(angle: f64) -> Self {
        Self::of(Complex::ONE, Complex::turn(angle), 1.0)
    }
}

/// Fresnel's factors at a surface.
///
/// `s` is the field across the plane that the light turns in, and `p` the one within it, `d × s` for
/// light along `d`, before and after. So both change their sign in the same way only at grazing angles:
/// at a right angle `rp = -rs`, though the field itself does the same.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Surface {
    /// Reflected field across the plane.
    pub rs: Complex,
    /// Reflected field within the plane.
    pub rp: Complex,
    /// Field that goes through, across the plane.
    pub ts: Complex,
    /// The same within it.
    pub tp: Complex,
    /// From the squares of the last two to energy.
    pub flow: f64,
    /// Cosine of the angle behind the surface. It is imaginary if all light is reflected.
    pub cosine: Complex,
}

impl Surface {
    /// Light arrives in a medium with the index `before`, under the cosine of the angle to the normal,
    /// at one with the index `behind`.
    pub fn new(before: f64, behind: Complex, cosine: f64) -> Self {
        Self::between(before.into(), behind, cosine.into())
    }

    /// The same where the first medium may absorb too, and light in it may fade.
    pub fn between(before: Complex, behind: Complex, cosine: Complex) -> Self {
        let square = before * before * (Complex::ONE - cosine * cosine);
        // Index times cosine, with the root that fades behind the surface.
        let normal = (behind * behind - square).fading_root();
        let after = normal / behind;
        let (s1, s2) = (before * cosine, normal);
        let (p1, p2) = (behind * cosine, before * after);
        let twice = s1 * 2.0;
        Self {
            rs: (s1 - s2) / (s1 + s2),
            rp: (p1 - p2) / (p1 + p2),
            ts: twice / (s1 + s2),
            tp: twice / (p1 + p2),
            flow: if s1.re > 0.0 { s2.re / s1.re } else { 0.0 },
            cosine: after,
        }
    }

    /// What is reflected.
    pub fn reflected(&self) -> Change {
        Change::of(self.rs, self.rp, 1.0)
    }

    /// What goes through, if neither side absorbs.
    pub fn through(&self) -> Change {
        Change::of(self.ts, self.tp, self.flow)
    }
}

/// The angle at which glass reflects no light with its field in the plane, in radians.
pub fn brewster(before: f64, behind: f64) -> f64 {
    libm::atan2(behind, before)
}

/// A direction across `along`, across the plane of `along` and `other`. Any, if both are the same.
pub fn across(along: DVec3, other: DVec3) -> DVec3 {
    let side = along.cross(other);
    if side.length_squared() > 1e-24 {
        side.normalize()
    } else {
        along.any_orthonormal_vector()
    }
}

/// Light without polarisation that a small ball scatters, such as a molecule of air: how much of it is
/// polarised after turning by an angle, for light that isn't polarised (Rayleigh).
pub fn rayleigh(cosine: f64) -> f64 {
    (1.0 - cosine * cosine) / (1.0 + cosine * cosine)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surfaces_lose_no_light() {
        for (before, behind) in [(1.0, 1.5), (1.5, 1.0), (1.33, 2.417)] {
            for step in 1..200 {
                let cosine = f64::from(step) / 200.0;
                let surface = Surface::new(before, behind.into(), cosine);
                for (r, t) in [(surface.rs, surface.ts), (surface.rp, surface.tp)] {
                    let sum = r.square() + surface.flow * t.square();
                    assert!(
                        (sum - 1.0).abs() < 1e-12,
                        "{before} {behind} {cosine}: {sum}"
                    );
                }
            }
        }
    }

    /// The shader's formulas for glass, total reflection and metal against the exact ones.
    #[test]
    fn the_shader_reflects_like_this() {
        use super::super::{Needs, check};
        let changes = |change: Change| {
            let Change {
                whole,
                cross,
                twist,
            } = change;
            [whole, cross, twist.re, twist.im]
        };
        let mut inputs = Vec::new();
        let mut right = Vec::new();
        for step in 1..=300 {
            let cosine = f64::from(step) / 301.0;
            for ratio in [1.0 / 1.5, 1.5, 2.417, 1.0 / 2.417] {
                let surface = Surface::new(ratio, Complex::ONE, cosine);
                inputs.push([[cosine as f32, ratio as f32, 0.0, 0.0], [0.0; 4]]);
                let through = Change::of(surface.ts, surface.tp, surface.flow);
                right.push([changes(surface.reflected()), changes(through)]);
            }
            for (n, k) in [(0.05, 3.3), (1.0, 6.7), (1.4, 1.9)] {
                let surface = Surface::new(1.0, complex(n, k), cosine);
                inputs.push([[cosine as f32, 0.0, n as f32, k as f32], [0.0; 4]]);
                right.push([changes(surface.reflected()), [0.0; 4]]);
            }
        }
        let found = check::run(
            Needs {
                polar: true,
                ..Default::default()
            },
            &[],
            &inputs,
            "    if a.y > 0.0 {
                 let both = fresnel_both(a.x, Light(a.y));
                 out[0] = vec4(both.reflected.whole.x, both.reflected.cross.x, both.reflected.re.x, both.reflected.im.x);
                 out[1] = vec4(both.through.whole.x, both.through.cross.x, both.through.re.x, both.through.im.x);
             } else {
                 let change = fresnel_absorbing(a.x, Light(a.z), Light(a.w));
                 out[0] = vec4(change.whole.x, change.cross.x, change.re.x, change.im.x);
             }",
        );
        let mut most = 0.0_f64;
        for ((found, right), [input, _]) in found.iter().zip(&right).zip(&inputs) {
            let worst = check::worst(found, right);
            most = most.max(worst);
            assert!(worst < 2e-5, "{input:?}: {found:?}, should be {right:?}");
        }
        println!("largest difference {most:.1e}");
    }

    #[test]
    fn brewsters_angle_leaves_one_part() {
        let angle = brewster(1.0, 1.5);
        let surface = Surface::new(1.0, 1.5.into(), libm::cos(angle));
        let light = surface.reflected().apply(Stokes::PLAIN);
        assert!(surface.rp.abs() < 1e-15);
        assert!((light.polarised() - 1.0).abs() < 1e-12);
        // Across the plane.
        assert!(light.0[1] > 0.0);
        assert!((angle.to_degrees() - 56.309_932_474).abs() < 1e-9);
    }

    /// Two total reflections in crown glass turn a straight field into a circle. Born and Wolf
    /// (section 1.5.4) give 48° 37' and 54° 37' for the index 1.51.
    #[test]
    fn a_rhomb_makes_circular_light() {
        for (degrees, minutes) in [(48.0, 37.0), (54.0, 37.0)] {
            let angle: f64 = degrees + minutes / 60.0;
            let surface = Surface::new(1.51, Complex::ONE, libm::cos(angle.to_radians()));
            let mut light = Stokes::linear(std::f64::consts::FRAC_PI_4);
            for _ in 0..2 {
                light = surface.reflected().apply(light);
            }
            assert!((light.0[0] - 1.0).abs() < 1e-12);
            assert!(light.0[3].abs() > 0.99999, "{angle}: {light:?}");
        }
    }

    #[test]
    fn frames_and_fields_agree() {
        let field = [complex(0.8, 0.1), complex(-0.3, 0.5)];
        let angle = 0.7;
        let (cos, sin) = (libm::cos(angle), libm::sin(angle));
        let turned = [
            field[0] * cos + field[1] * sin,
            field[1] * cos - field[0] * sin,
        ];
        let one = Stokes::of(field).seen_from(angle);
        let other = Stokes::of(turned);
        for i in 0..4 {
            assert!((one.0[i] - other.0[i]).abs() < 1e-15);
        }
        assert!((one.polarised() - 1.0).abs() < 1e-15);
    }
}
