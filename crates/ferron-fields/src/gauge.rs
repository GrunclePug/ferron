//! Measuring what goes through a gate, and means over time.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;

use crate::Map;

/// A flat square across an axis, or a line in 2D, through which energy flows.
///
/// It should be a few cells away from everything else, because the values around it are used to
/// find out what is on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gate<D: Dim> {
    /// Its middle.
    pub at: D::Vec,
    /// The axis it lies across. What flows towards larger coordinates counts as positive.
    pub axis: usize,
    /// How wide it is. What sticks out of the grid doesn't count.
    pub width: f32,
}

/// `Meter` in `gauge.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Meter {
    axis: u32,
    /// The number of the cells whose lower faces it goes through.
    at: u32,
    /// The first cells along the two axes that come next, and those after the last.
    lower: [u32; 2],
    upper: [u32; 2],
    scale: f32,
    _pad: u32,
}

const _: () = assert!(size_of::<Meter>() == 32);

impl<D: Dim> Gate<D> {
    /// What it covers. `scale` is what the sum over its cells has to be multiplied with.
    pub(crate) fn meter(&self, map: &Map<D>, scale: f32) -> Meter {
        let spacing = map.spacing();
        let range = |axis: usize| {
            if axis >= D::AXES {
                return [0, 1];
            }
            let last = map.size()[axis];
            // Casts of floats stop at the ends of the range.
            [-0.5, 0.5].map(|end| {
                let end = (self.at[axis] + end * self.width) / spacing;
                (end.round() as u32).min(last)
            })
        };
        let axis = self.axis % D::AXES;
        let [a, b] = [range((axis + 1) % 3), range((axis + 2) % 3)];
        let at = (self.at[axis] / spacing).round() as u32;
        Meter {
            axis: axis as u32,
            at: at.min(map.size()[axis] - 1),
            lower: [a[0], b[0]],
            upper: [a[1], b[1]],
            scale,
            _pad: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::{Vec2, Vec3};
    use ferron_core::{D2, D3};

    use super::*;

    #[test]
    fn gates_cover_the_right_cells() {
        let gate = Gate::<D2> {
            at: Vec2::new(5.0, 2.0),
            axis: 0,
            width: 2.0,
        };
        let meter = gate.meter(&Map::new([20, 10], 0.5), 1.0);
        assert_eq!((meter.axis, meter.at), (0, 10));
        assert_eq!((meter.lower, meter.upper), ([2, 0], [6, 1]));
        let gate = Gate::<D3> {
            at: Vec3::new(5.0, 2.0, 1.0),
            axis: 1,
            width: 100.0,
        };
        let meter = gate.meter(&Map::new([20, 10, 4], 0.5), 1.0);
        assert_eq!((meter.axis, meter.at), (1, 4));
        assert_eq!((meter.lower, meter.upper), ([0, 0], [4, 20]));
    }
}
