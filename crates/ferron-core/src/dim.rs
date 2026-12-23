//! Choosing between two and three dimensions with a type parameter.

use std::fmt::Debug;
use std::ops::{Add, Index, IndexMut, Mul, Sub};

use bytemuck::Pod;
use glam::{Vec2, Vec3};

/// Two dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D2;

/// Three dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D3;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::D2 {}
    impl Sealed for super::D3 {}
}

/// [`D2`] or [`D3`]. A simulation is generic over this, so one crate holds both versions.
pub trait Dim: sealed::Sealed + Copy + Debug + PartialEq + Send + Sync + 'static {
    /// A position or velocity. A slice of these is tightly packed, as the shaders expect.
    type Vec: Pod
        + Debug
        + PartialEq
        + Index<usize, Output = f32>
        + IndexMut<usize>
        + Add<Output = Self::Vec>
        + Sub<Output = Self::Vec>
        + Mul<f32, Output = Self::Vec>;

    /// One value for each axis: `[T; 2]` or `[T; 3]`.
    type PerAxis<T: Copy + Debug + PartialEq + Send + Sync + 'static>: Copy
        + Debug
        + PartialEq
        + Send
        + Sync
        + Index<usize, Output = T>
        + IndexMut<usize>;

    /// How many axes there are.
    const AXES: usize;

    /// Build a [`Dim::PerAxis`] from the number of each axis.
    fn per_axis<T: Copy + Debug + PartialEq + Send + Sync + 'static>(
        value: impl FnMut(usize) -> T,
    ) -> Self::PerAxis<T>;

    /// Build a [`Dim::Vec`] from the number of each axis.
    fn vec(value: impl FnMut(usize) -> f32) -> Self::Vec;
}

impl Dim for D2 {
    type Vec = Vec2;
    type PerAxis<T: Copy + Debug + PartialEq + Send + Sync + 'static> = [T; 2];

    const AXES: usize = 2;

    fn per_axis<T: Copy + Debug + PartialEq + Send + Sync + 'static>(
        value: impl FnMut(usize) -> T,
    ) -> [T; 2] {
        std::array::from_fn(value)
    }

    fn vec(value: impl FnMut(usize) -> f32) -> Vec2 {
        std::array::from_fn(value).into()
    }
}

impl Dim for D3 {
    type Vec = Vec3;
    type PerAxis<T: Copy + Debug + PartialEq + Send + Sync + 'static> = [T; 3];

    const AXES: usize = 3;

    fn per_axis<T: Copy + Debug + PartialEq + Send + Sync + 'static>(
        value: impl FnMut(usize) -> T,
    ) -> [T; 3] {
        std::array::from_fn(value)
    }

    fn vec(value: impl FnMut(usize) -> f32) -> Vec3 {
        std::array::from_fn(value).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axes_line_up<D: Dim>() {
        let numbers = D::per_axis(|axis| axis);
        let vec = D::vec(|axis| axis as f32);
        for axis in 0..D::AXES {
            assert_eq!(numbers[axis], axis);
            assert_eq!(vec[axis], axis as f32);
        }
        assert_eq!(vec + vec, vec * 2.0);
    }

    #[test]
    fn values_follow_the_axis_order() {
        axes_line_up::<D2>();
        axes_line_up::<D3>();
    }

    #[test]
    fn vectors_have_no_padding() {
        let flat = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            bytemuck::cast_slice::<f32, Vec2>(&flat),
            [
                Vec2::new(1.0, 2.0),
                Vec2::new(3.0, 4.0),
                Vec2::new(5.0, 6.0)
            ]
        );
        assert_eq!(
            bytemuck::cast_slice::<f32, Vec3>(&flat),
            [Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0)]
        );
    }
}
