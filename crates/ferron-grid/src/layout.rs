//! Dividing a box into cells.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{CountingSort, GpuError};
use thiserror::Error;

/// Most cells in a grid. A box that needs more gets wider cells instead.
const MAX_CELLS: u32 = 1 << 22;

/// How far apart the cells of two particles can seem because of rounding, as a fraction of the box.
///
/// The shader works out a position in units of cells with six `f32` operations. Up to one box
/// length outside, the errors add up to less than 16 * 2^-24 of the number of cells for each
/// particle: 6 from the subtraction, the scale and the multiplication, which can reach twice the
/// number of cells, 5 from the division, and 1 from the last subtraction.
const ROUNDING: f64 = 1.0 / (1 << 19) as f64;

/// The box that particles move in, and how far apart they can still affect each other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridSettings<D: Dim> {
    /// The corner with the smallest coordinates.
    pub lower: D::Vec,
    /// The length of each side.
    pub size: D::Vec,
    /// Whether each axis wraps around, so that what leaves on one side comes back on the other.
    /// Otherwise it ends in walls. The grid doesn't move particles: that is up to the simulation.
    pub wrap: D::PerAxis<bool>,
    /// Particles closer than this are neighbours.
    pub radius: f32,
}

/// Why a [`Grid`](crate::Grid) can't be made.
#[derive(Debug, Error)]
pub enum GridError {
    /// The radius isn't a positive number.
    #[error("the radius is {0}, but has to be above 0")]
    Radius(f32),
    /// The box is empty, endless or not a number along an axis.
    #[error("axis {axis} of the box starts at {lower} and is {size} long")]
    Box {
        /// 0 for x, 1 for y, 2 for z.
        axis: usize,
        /// Where the box starts.
        lower: f32,
        /// How long it is.
        size: f32,
    },
    /// An axis wraps around so soon that a particle could meet the same neighbour twice.
    #[error(
        "axis {axis} wraps around after {size}, which has to be at least 3 times the radius of \
         {radius}"
    )]
    WrapsTooSoon {
        /// 0 for x, 1 for y, 2 for z.
        axis: usize,
        /// The length of the axis.
        size: f32,
        /// The radius asked for.
        radius: f32,
    },
    /// There are no particles, or too many.
    #[error("{0} particles, but a grid holds 1 to {max}", max = CountingSort::MAX_LEN)]
    Particles(u32),
    /// The device can't do it.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// `GridParams` in `grid.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GridParams {
    lower: [f32; 4],
    size: [f32; 4],
    scale: [f32; 4],
    inverse: [f32; 4],
    cells: [u32; 4],
    wrap: [u32; 4],
}

const _: () = assert!(size_of::<GridParams>() == 96);

impl<D: Dim> GridSettings<D> {
    /// Check the settings and choose the cells.
    pub(crate) fn params(&self) -> Result<GridParams, GridError> {
        let radius = self.radius;
        if !(radius.is_finite() && radius > 0.0) {
            return Err(GridError::Radius(radius));
        }
        let mut params = GridParams {
            lower: [0.0; 4],
            size: [1.0; 4],
            scale: [1.0; 4],
            inverse: [1.0; 4],
            cells: [1; 4],
            wrap: [0; 4],
        };
        for axis in 0..D::AXES {
            let (lower, size) = (self.lower[axis], self.size[axis]);
            if !(lower.is_finite() && size.is_finite() && size > 0.0) {
                return Err(GridError::Box { axis, lower, size });
            }
            let wrap = self.wrap[axis];
            if wrap && f64::from(size) < 3.0 * f64::from(radius) {
                return Err(GridError::WrapsTooSoon { axis, size, radius });
            }
            // A particle's neighbours are at most one cell away if the radius and the rounding
            // error fit in a cell. With 3 cells that wrap around, every cell is a neighbour, so
            // rounding doesn't matter.
            let fit = 1.0 / (f64::from(radius) / f64::from(size) + ROUNDING);
            params.lower[axis] = lower;
            params.size[axis] = size;
            params.inverse[axis] = 1.0 / size;
            // `fit` is at most 2^19.
            params.cells[axis] = (fit as u32).max(if wrap { 3 } else { 1 });
            params.wrap[axis] = u32::from(wrap);
        }
        while params.cells_wanted() > u64::from(MAX_CELLS) {
            // Halving the longest axis of more than 2^22 cells leaves far more than 3.
            if let Some(longest) = params.cells.iter_mut().max() {
                *longest /= 2;
            }
        }
        for axis in 0..D::AXES {
            params.scale[axis] = params.cells[axis] as f32 / params.size[axis];
        }
        Ok(params)
    }
}

impl GridParams {
    /// The number of cells before it is brought below [`MAX_CELLS`]: at most 2^57.
    fn cells_wanted(&self) -> u64 {
        self.cells.iter().map(|n| u64::from(*n)).product()
    }

    /// The number of cells, at most [`MAX_CELLS`].
    pub(crate) fn cell_count(&self) -> u32 {
        self.cells.iter().product()
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::{Vec2, Vec3};
    use ferron_core::{D2, D3};

    use super::*;

    fn flat(size: Vec2, wrap: [bool; 2], radius: f32) -> GridSettings<D2> {
        GridSettings {
            lower: Vec2::ZERO,
            size,
            wrap,
            radius,
        }
    }

    #[test]
    fn cells_are_as_small_as_the_radius_allows() {
        for (size, radius, wrap, cells) in [
            (10.5, 1.0, false, 10),
            // Exactly 10 cells leave no room for rounding.
            (10.0, 1.0, false, 9),
            (10.0, 1.0, true, 9),
            (3.0, 1.0, true, 3),
            (3.9, 1.0, true, 3),
            (0.5, 1.0, false, 1),
            (1e30, 1e29, false, 9),
        ] {
            let params = flat(Vec2::new(size, 8.0 * radius), [wrap, false], radius)
                .params()
                .expect("valid settings");
            assert_eq!(params.cells, [cells, 7, 1, 1], "{size} / {radius}");
        }
    }

    #[test]
    fn huge_grids_get_wider_cells() {
        let params = GridSettings::<D3> {
            lower: Vec3::ZERO,
            size: Vec3::new(1e6, 1e3, 1e6),
            wrap: [true; 3],
            radius: 1.0,
        }
        .params()
        .expect("valid settings");
        let count = params.cell_count();
        assert!(count <= MAX_CELLS && count > MAX_CELLS / 2, "{count}");
        for axis in 0..3 {
            assert!(params.size[axis] / params.cells[axis] as f32 > 1.0);
        }
    }

    #[test]
    fn impossible_settings_are_refused() {
        let size = Vec2::splat(10.0);
        for radius in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                flat(size, [false; 2], radius).params(),
                Err(GridError::Radius(_))
            ));
        }
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                flat(Vec2::new(10.0, bad), [false; 2], 1.0).params(),
                Err(GridError::Box { axis: 1, .. })
            ));
        }
        assert!(matches!(
            flat(Vec2::new(10.0, 2.99), [false, true], 1.0).params(),
            Err(GridError::WrapsTooSoon { axis: 1, .. })
        ));
        assert!(
            flat(Vec2::new(10.0, 2.99), [true, false], 1.0)
                .params()
                .is_ok()
        );
    }
}
