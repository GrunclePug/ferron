//! Turning sources of waves into what they add to the values of a grid.

use std::f64::consts::PI;

use ferron_core::Dim;

use crate::lattice::Emitter;
use crate::{Map, Signal};

/// Half the thickness of the sheet that a beam comes from, in cells.
const SHEET: f64 = 3.0;

/// A wave that starts on a line or a plane and goes one way. If it is wide, it is a plane wave.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beam<D: Dim> {
    /// Its middle where it starts, in the material that is there.
    pub at: D::Vec,
    /// Where it goes. Any length.
    pub towards: D::Vec,
    /// How far from its middle it is weaker by a factor of e. A beam that is only a few waves wide
    /// spreads. With infinity it has no edges.
    pub width: f32,
    /// How far ahead it is narrowest, if that isn't where it starts.
    pub focus: Option<f32>,
    /// The highest value in its middle, where it starts.
    pub amplitude: f32,
    /// What it does over time.
    pub signal: Signal,
}

/// Where a value sits within its cell, along each axis: 0 on the lower face, a half in the middle.
pub(crate) type Seat = [f64; 3];

/// Everything that is needed to put sources on a grid.
pub(crate) struct Ground {
    size: [u32; 3],
    axes: usize,
    spacing: f64,
}

impl Ground {
    pub(crate) fn new<D: Dim>(map: &Map<D>) -> Self {
        Self {
            size: crate::lattice::sizes(map),
            axes: D::AXES,
            spacing: f64::from(map.spacing()),
        }
    }

    /// Call `f` with the index and the place of all values that are at most `reach` from `at`.
    fn near(&self, at: [f64; 3], reach: f64, seat: Seat, mut f: impl FnMut(u32, [f64; 3])) {
        let range = |axis: usize| {
            if axis >= self.axes {
                return 0..1;
            }
            let end = |sign: f64| (at[axis] + sign * reach) / self.spacing - seat[axis];
            // Casts of floats stop at the ends of the range.
            let last = (end(1.0).floor() + 1.0).max(0.0) as u32;
            end(-1.0).ceil() as u32..last.min(self.size[axis])
        };
        for z in range(2) {
            for y in range(1) {
                for x in range(0) {
                    let cell = [x, y, z];
                    let place = std::array::from_fn(|axis| {
                        if axis < self.axes {
                            (f64::from(cell[axis]) + seat[axis]) * self.spacing
                        } else {
                            0.0
                        }
                    });
                    f(x + self.size[0] * (y + self.size[1] * z), place);
                }
            }
        }
    }

    /// What a beam adds to a value in a step, where it would add `most` without edges and
    /// everywhere at once. Its waves go at `speed`, and have this `frequency`.
    #[expect(clippy::too_many_arguments, reason = "each says something else")]
    pub(crate) fn beam<D: Dim>(
        &self,
        beam: &Beam<D>,
        seat: Seat,
        first: u32,
        most: f64,
        speed: f64,
        signal: u32,
        out: &mut Vec<Emitter>,
    ) {
        if most == 0.0 {
            return;
        }
        let at = wide::<D>(beam.at);
        let towards = unit(wide::<D>(beam.towards));
        let sheet = SHEET * self.spacing;
        // Nothing is left where it is a millionth as strong.
        let reach = 3.8 * f64::from(beam.width) + sheet;
        let focus = beam.focus.map(f64::from);
        self.near(at, reach, seat, |index, place| {
            let away: [f64; 3] = std::array::from_fn(|axis| place[axis] - at[axis]);
            let ahead = dot(away, towards);
            if ahead.abs() >= sheet {
                return;
            }
            let aside = (dot(away, away) - ahead * ahead).max(0.0);
            // Adds up to 1 across the sheet.
            let share = (1.0 + libm::cos(PI * ahead / sheet)) / (2.0 * SHEET);
            let width = f64::from(beam.width);
            let edge = if width.is_finite() {
                libm::exp(-aside / (width * width))
            } else {
                1.0
            };
            // The rim is ahead, so that all of it gets to the focus at once.
            let bend = focus.map_or(0.0, |focus| {
                let far = libm::sqrt(focus * focus + aside);
                focus.abs() - far
            });
            out.push(Emitter {
                index: first + index,
                weight: (most * share * edge / self.spacing) as f32,
                delay: ((ahead + bend) / speed) as f32,
                signal,
            });
        });
    }

    /// What a round source adds to a value in a step. All values together get `most`, by volume.
    /// One that is smaller than a cell is the nearest value alone: like a point, it then sends
    /// waves of all lengths as strongly.
    #[expect(clippy::too_many_arguments, reason = "each says something else")]
    pub(crate) fn ball<D: Dim>(
        &self,
        at: D::Vec,
        radius: f32,
        seat: Seat,
        first: u32,
        most: f64,
        signal: u32,
        out: &mut Vec<Emitter>,
    ) {
        if most == 0.0 {
            return;
        }
        let radius = f64::from(radius);
        let small = radius <= self.spacing;
        let at = wide::<D>(at);
        let mut found = vec![];
        self.near(at, radius.max(self.spacing), seat, |index, place| {
            let away: [f64; 3] = std::array::from_fn(|axis| place[axis] - at[axis]);
            let far = dot(away, away);
            let share = 1.0 - far / (radius * radius);
            if small {
                found.push((index, far));
            } else if share > 0.0 {
                found.push((index, share * share));
            }
        });
        if small {
            // Of those as near as each other, the first.
            found.sort_by(|a, b| a.1.total_cmp(&b.1));
            found.truncate(1);
            found.iter_mut().for_each(|(_, share)| *share = 1.0);
        }
        let volume = libm::pow(self.spacing, self.axes as f64);
        let sum: f64 = found.iter().map(|(_, share)| share * volume).sum();
        out.extend(found.into_iter().map(|(index, share)| Emitter {
            index: first + index,
            weight: (most * share / sum) as f32,
            delay: 0.0,
            signal,
        }));
    }
}

pub(crate) fn wide<D: Dim>(v: D::Vec) -> [f64; 3] {
    std::array::from_fn(|axis| {
        if axis < D::AXES {
            f64::from(v[axis])
        } else {
            0.0
        }
    })
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn unit(v: [f64; 3]) -> [f64; 3] {
    let length = libm::sqrt(dot(v, v));
    if length > 0.0 {
        v.map(|part| part / length)
    } else {
        v
    }
}
