//! Measuring how light pushes things.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;

use crate::Map;

/// A box around a thing, to measure how light pushes it.
///
/// What light does to a thing can be seen on any surface around it: Maxwell's stress there is the
/// momentum that goes in. There has to be the same clear matter on the whole surface, a few cells away
/// from the thing and from the edges of the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cage<D: Dim> {
    /// The corner with the smallest coordinates.
    pub lower: D::Vec,
    /// The one with the largest.
    pub upper: D::Vec,
}

/// `Cage` in `force.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct RawCage {
    lower: [u32; 3],
    permittivity: f32,
    upper: [u32; 3],
    scale: f32,
}

const _: () = assert!(size_of::<RawCage>() == 32);

impl<D: Dim> Cage<D> {
    /// The cells in it, and what is around it.
    pub(crate) fn raw(&self, map: &Map<D>, permittivity: f32) -> RawCage {
        let spacing = map.spacing();
        let cell = |corner: D::Vec, axis: usize, usual: u32| {
            if axis >= D::AXES {
                return usual;
            }
            // Casts of floats stop at the ends of the range.
            ((corner[axis] / spacing).round() as u32).min(map.size()[axis] - 1)
        };
        RawCage {
            lower: std::array::from_fn(|axis| cell(self.lower, axis, 0)),
            permittivity,
            upper: std::array::from_fn(|axis| cell(self.upper, axis, 1)),
            scale: libm::powf(spacing, D::AXES as f32 - 1.0),
        }
    }
}
