//! `f32` or `f64`, so that the plain version can say what the shorter numbers of the graphics card
//! cost.

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// A number that the plain version can count with.
pub trait Real:
    Copy
    + Debug
    + Default
    + PartialOrd
    + Send
    + Sync
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + Neg<Output = Self>
    + 'static
{
    /// The closest one.
    fn of(value: f64) -> Self;
    /// The same as `f64`.
    fn wide(self) -> f64;
    /// The square root.
    fn sqrt(self) -> Self;
    /// `self` to the power `by`.
    fn pow(self, by: Self) -> Self;
    /// Without its sign.
    fn abs(self) -> Self;

    /// The smaller one.
    fn min(self, other: Self) -> Self {
        if self < other { self } else { other }
    }

    /// The larger one.
    fn max(self, other: Self) -> Self {
        if self > other { self } else { other }
    }
}

impl Real for f32 {
    fn of(value: f64) -> Self {
        value as f32
    }
    fn wide(self) -> f64 {
        self.into()
    }
    fn sqrt(self) -> Self {
        libm::sqrtf(self)
    }
    fn pow(self, by: Self) -> Self {
        libm::powf(self, by)
    }
    fn abs(self) -> Self {
        libm::fabsf(self)
    }
}

impl Real for f64 {
    fn of(value: f64) -> Self {
        value
    }
    fn wide(self) -> f64 {
        self
    }
    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }
    fn pow(self, by: Self) -> Self {
        libm::pow(self, by)
    }
    fn abs(self) -> Self {
        libm::fabs(self)
    }
}
