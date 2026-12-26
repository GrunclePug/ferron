//! Complex numbers.

use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

/// A complex number.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    /// The real part.
    pub re: f64,
    /// The imaginary part.
    pub im: f64,
}

impl Complex {
    /// Nothing.
    pub const ZERO: Self = Self::new(0.0, 0.0);
    /// One.
    pub const ONE: Self = Self::new(1.0, 0.0);
    /// The square root of -1.
    pub const I: Self = Self::new(0.0, 1.0);

    /// From both parts.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// A number of this size, turned by an angle in radians.
    pub fn turned(size: f64, angle: f64) -> Self {
        let (sin, cos) = libm::sincos(angle);
        Self::new(size * cos, size * sin)
    }

    /// The same with the other sign of the imaginary part.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// The square of its size. For an amplitude, that is the chance.
    pub fn power(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Its size.
    pub fn size(self) -> f64 {
        libm::hypot(self.re, self.im)
    }

    /// Its angle in radians, from -pi to pi.
    pub fn angle(self) -> f64 {
        libm::atan2(self.im, self.re)
    }

    /// One divided by it.
    pub fn inverse(self) -> Self {
        let power = self.power();
        Self::new(self.re / power, -self.im / power)
    }

    /// `e` to the power of it.
    pub fn exp(self) -> Self {
        Self::turned(libm::exp(self.re), self.im)
    }
}

impl From<f64> for Complex {
    fn from(re: f64) -> Self {
        Self::new(re, 0.0)
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
}

impl Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, by: f64) -> Self {
        Self::new(self.re * by, self.im * by)
    }
}

impl Neg for Complex {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl AddAssign for Complex {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl SubAssign for Complex {
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

impl Sum for Complex {
    fn sum<I: Iterator<Item = Self>>(numbers: I) -> Self {
        numbers.fold(Self::ZERO, Add::add)
    }
}
