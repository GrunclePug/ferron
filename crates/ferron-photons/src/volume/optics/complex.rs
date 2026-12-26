//! Complex numbers, for waves.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

/// A complex number. Waves go as `exp(i (k z - w t))` everywhere here, so the index of something that
/// absorbs has an imaginary part above zero.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    /// The real part.
    pub re: f64,
    /// The imaginary part.
    pub im: f64,
}

/// A complex number from its parts.
pub const fn complex(re: f64, im: f64) -> Complex {
    Complex { re, im }
}

impl Complex {
    /// Zero.
    pub const ZERO: Self = complex(0.0, 0.0);
    /// One.
    pub const ONE: Self = complex(1.0, 0.0);
    /// The imaginary unit.
    pub const I: Self = complex(0.0, 1.0);

    /// `exp(i angle)`.
    pub fn turn(angle: f64) -> Self {
        complex(libm::cos(angle), libm::sin(angle))
    }

    /// The exponential function.
    pub fn exp(self) -> Self {
        Self::turn(self.im) * libm::exp(self.re)
    }

    /// The same with the other sign of the imaginary part.
    pub fn conj(self) -> Self {
        complex(self.re, -self.im)
    }

    /// Square of the length.
    pub fn square(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// The length.
    pub fn abs(self) -> f64 {
        libm::hypot(self.re, self.im)
    }

    /// The angle, from -pi to pi.
    pub fn angle(self) -> f64 {
        libm::atan2(self.im, self.re)
    }

    /// The root whose imaginary part isn't below zero. For a wave along an axis, this is the one that
    /// fades.
    pub fn fading_root(self) -> Self {
        let long = self.abs();
        let re = libm::sqrt((0.5 * (long + self.re)).max(0.0));
        let im = libm::sqrt((0.5 * (long - self.re)).max(0.0));
        complex(if self.im < 0.0 { -re } else { re }, im)
    }

    /// Cosine.
    pub fn cos(self) -> Self {
        let (up, down) = (libm::exp(self.im), libm::exp(-self.im));
        complex(
            0.5 * libm::cos(self.re) * (up + down),
            -0.5 * libm::sin(self.re) * (up - down),
        )
    }

    /// Sine.
    pub fn sin(self) -> Self {
        let (up, down) = (libm::exp(self.im), libm::exp(-self.im));
        complex(
            0.5 * libm::sin(self.re) * (up + down),
            0.5 * libm::cos(self.re) * (up - down),
        )
    }
}

impl From<f64> for Complex {
    fn from(re: f64) -> Self {
        complex(re, 0.0)
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        complex(self.re + other.re, self.im + other.im)
    }
}

impl AddAssign for Complex {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        complex(self.re - other.re, self.im - other.im)
    }
}

impl Neg for Complex {
    type Output = Self;
    fn neg(self) -> Self {
        complex(-self.re, -self.im)
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        complex(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
}

impl Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, by: f64) -> Self {
        complex(self.re * by, self.im * by)
    }
}

impl Div for Complex {
    type Output = Self;
    fn div(self, by: Self) -> Self {
        // Scaled, so that no square leaves the range of the numbers (Smith 1962).
        if by.re.abs() >= by.im.abs() {
            let part = by.im / by.re;
            let under = by.re + by.im * part;
            complex(
                (self.re + self.im * part) / under,
                (self.im - self.re * part) / under,
            )
        } else {
            let part = by.re / by.im;
            let under = by.re * part + by.im;
            complex(
                (self.re * part + self.im) / under,
                (self.im * part - self.re) / under,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_follow_the_rules() {
        let (a, b) = (complex(1.5, -0.75), complex(-0.25, 2.0));
        assert!((a / b * b - a).abs() < 1e-15);
        assert!((b / a * a - b).abs() < 1e-15);
        for x in [a, b, a * b, complex(-2.0, 0.0), complex(-2.0, -0.0)] {
            let root = x.fading_root();
            assert!((root * root - x).abs() < 1e-15 && root.im >= 0.0, "{x:?}");
            let (sin, cos) = (x.sin(), x.cos());
            assert!((sin * sin + cos * cos - Complex::ONE).abs() < 1e-12);
            assert!((cos + Complex::I * sin - (Complex::I * x).exp()).abs() < 1e-12);
        }
        assert!((Complex::turn(1.0).angle() - 1.0).abs() < 1e-15);
    }
}
