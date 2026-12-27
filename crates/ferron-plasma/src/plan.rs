//! Where cells are, and everything else that both the graphics card and the plain version need to
//! know.

use std::f64::consts::{PI, TAU};

use crate::hole::Space;
use crate::settings::{Edge, Hole, Settings, World};

/// Cells around the grid that hold what is beyond its edges.
pub(crate) const PAD: usize = 3;

/// What the program does at an edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Border {
    Edge(Edge),
    /// Like an open one, but nothing comes in.
    Outlet,
    /// The axis of a ball: what follows is on its other side.
    Axis,
}

impl Border {
    /// `BORDER_` in the shaders.
    pub(crate) fn number(self) -> u32 {
        match self {
            Self::Edge(Edge::Wrap) => 0,
            Self::Edge(Edge::Open) => 1,
            Self::Edge(Edge::Wall) => 2,
            Self::Edge(Edge::Held) => 3,
            Self::Edge(Edge::Rooted) => 4,
            Self::Outlet => 5,
            Self::Axis => 6,
        }
    }
}

/// The settings, checked, with what follows from them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Plan {
    pub cells: [usize; 3],
    pub borders: [[Border; 2]; 3],
    pub settings: Settings,
}

/// A column of cells of the same radius: `radii` in the shaders.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Radius {
    /// In the middle of a cell and at its lower face.
    pub middle: f64,
    pub face: f64,
}

/// A row of cells of the same `θ`: `rows` in the shaders.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Row {
    /// Sine, cosine, and how fast `θ` grows with the cells, in the middle.
    pub middle: [f64; 3],
    /// The same at the lower face.
    pub face: [f64; 3],
    /// How many cells around the axis act as one.
    pub merged: usize,
}

impl Plan {
    /// How far apart cells are in the coordinates. An axis with one cell gets a similar number, so
    /// that about as much field goes through all faces.
    pub(crate) fn spacing(&self) -> [f64; 3] {
        match self.settings.world {
            World::Flat { spacing, .. } => [spacing; 3],
            World::Hole(Hole { inner, outer, .. }) => {
                let [a, b, c] = self.cells.map(|cells| cells as f64);
                let radial = libm::log(outer / inner) / a;
                [radial, 1.0 / b, if c > 1.0 { TAU / c } else { radial }]
            }
        }
    }

    /// The volume of a cell in the coordinates. Along axes with one cell it is for a length of 1, or
    /// for the whole circle.
    pub(crate) fn volume(&self) -> f64 {
        let d = self.spacing();
        let along = |axis: usize| match (self.cells[axis], self.curved()) {
            (1, false) => 1.0,
            (1, true) => TAU,
            _ => d[axis],
        };
        along(0) * along(1) * along(2)
    }

    /// Cells around the grid along an axis.
    pub(crate) fn pad(&self, axis: usize) -> usize {
        if self.cells[axis] > 1 { PAD } else { 0 }
    }

    /// Cells along each axis with those around the grid.
    pub(crate) fn padded(&self) -> [usize; 3] {
        std::array::from_fn(|axis| self.cells[axis] + 2 * self.pad(axis))
    }

    pub(crate) fn len(&self) -> usize {
        self.padded().iter().product()
    }

    /// Where a cell is in memory. The first one of the grid is `[0; 3]`.
    pub(crate) fn index(&self, at: [i32; 3]) -> usize {
        let [x, y, _] = self.padded();
        let [i, j, k]: [usize; 3] =
            std::array::from_fn(|axis| (at[axis] + self.pad(axis) as i32) as usize);
        (k * y + j) * x + i
    }

    /// The other way.
    pub(crate) fn place(&self, index: usize) -> [i32; 3] {
        let [x, y, _] = self.padded();
        let at = [index % x, index / x % y, index / (x * y)];
        std::array::from_fn(|axis| at[axis] as i32 - self.pad(axis) as i32)
    }

    /// If a cell belongs to the grid.
    pub(crate) fn inside(&self, at: [i32; 3]) -> bool {
        (0..3).all(|axis| at[axis] >= 0 && at[axis] < self.cells[axis] as i32)
    }

    /// Coordinates of a place that is `at` cells from the lower corner: x, y and z, or the radius,
    /// `θ` and `φ`.
    pub(crate) fn coordinates(&self, at: [f64; 3]) -> [f64; 3] {
        match self.settings.world {
            World::Flat { spacing, .. } => std::array::from_fn(|axis| match self.cells[axis] {
                1 => 0.0,
                _ => at[axis] * spacing,
            }),
            World::Hole(Hole { inner, .. }) => {
                let [a, b, c] = self.spacing();
                [
                    inner * libm::exp(at[0] * a),
                    self.theta(at[1] * b),
                    at[2] * c,
                ]
            }
        }
    }

    fn squeeze(&self) -> f64 {
        match self.settings.world {
            World::Flat { .. } => 0.0,
            World::Hole(Hole { squeeze, .. }) => squeeze,
        }
    }

    fn theta(&self, y: f64) -> f64 {
        PI * y + 0.5 * self.squeeze() * libm::sin(TAU * y)
    }

    /// Each column of cells, with those around the grid and one more.
    pub(crate) fn radii(&self) -> Vec<Radius> {
        let pad = self.pad(0) as f64;
        (0..=self.padded()[0])
            .map(|i| {
                if let World::Flat { .. } = self.settings.world {
                    return Radius {
                        middle: 1.0,
                        face: 1.0,
                    };
                }
                let radius = |at: f64| self.coordinates([at, 0.5, 0.0])[0];
                let at = i as f64 - pad;
                Radius {
                    middle: radius(at + 0.5),
                    face: radius(at),
                }
            })
            .collect()
    }

    /// Each row of cells, with those around the grid and one more.
    pub(crate) fn rows(&self) -> Vec<Row> {
        let pad = self.pad(1) as f64;
        let count = self.padded()[1] + 1;
        if let World::Flat { .. } = self.settings.world {
            let flat = Row {
                middle: [1.0, 0.0, 1.0],
                face: [1.0, 0.0, 1.0],
                merged: 1,
            };
            return vec![flat; count];
        }
        let step = self.spacing()[1];
        let row = |at: f64| {
            let y = at * step;
            let theta = self.theta(y);
            let grow = PI + PI * self.squeeze() * libm::cos(TAU * y);
            // Beyond the axis is the same circle again.
            [libm::fabs(libm::sin(theta)), libm::cos(theta), grow]
        };
        let mut rows: Vec<Row> = (0..count)
            .map(|j| {
                let at = j as f64 - pad;
                Row {
                    middle: row(at + 0.5),
                    face: row(at),
                    merged: 1,
                }
            })
            .collect();
        // So few cells around the axis that they aren't what limits the step.
        let radii = self.radii();
        let around = self.cells[2];
        let first = self.pad(1);
        let last = first + self.cells[1];
        let middle = rows[(first + last) / 2];
        let limit = (first..last)
            .map(|j| self.rate_in(&radii, &rows[j], f64::INFINITY))
            .fold(self.rate_in(&radii, &middle, 1.0), f64::max);
        for row in &mut rows[first..last] {
            while self.rate_in(&radii, row, row.merged as f64) > limit * 1.001
                && around.is_multiple_of(4 * row.merged)
                && around >= 8 * row.merged
            {
                row.merged *= 2;
            }
        }
        rows
    }

    /// How many cells light crosses in a unit of time along all axes, at most, in a row in which
    /// `merged` cells around the axis are one.
    fn rate_in(&self, radii: &[Radius], row: &Row, merged: f64) -> f64 {
        let World::Hole(Hole { spin, .. }) = self.settings.world else {
            return 0.0;
        };
        let spacing = self.spacing();
        let pad = self.pad(0);
        radii[pad..pad + self.cells[0]]
            .iter()
            .map(|radius| {
                let r = radius.middle;
                let [sin, cos, grow] = row.middle;
                let space = Space::<f64>::new(spin, r, sin, cos);
                let radial = space.lapse / space.normal + space.shift;
                let south = space.lapse / space.south / r;
                let around = if self.cells[2] > 1 {
                    space.lapse / space.normal2 / (r * sin * merged)
                } else {
                    0.0
                };
                radial / (r * spacing[0]) + south / (grow * spacing[1]) + around / spacing[2]
            })
            .fold(0.0, f64::max)
    }

    /// The same for the whole grid. Waves in slow gas don't have one that is known before.
    pub(crate) fn rate(&self) -> Option<f64> {
        match self.settings.world {
            World::Flat { spacing, .. } => {
                let axes = self.cells.iter().filter(|cells| **cells > 1).count();
                self.settings.fast.then_some(axes as f64 / spacing)
            }
            World::Hole(_) => {
                let radii = self.radii();
                let rows = self.rows();
                let first = self.pad(1);
                let own = &rows[first..first + self.cells[1]];
                let rates = own
                    .iter()
                    .map(|row| self.rate_in(&radii, row, row.merged as f64));
                Some(rates.fold(0.0, f64::max))
            }
        }
    }

    pub(crate) fn curved(&self) -> bool {
        matches!(self.settings.world, World::Hole(_))
    }

    pub(crate) fn spin(&self) -> f64 {
        match self.settings.world {
            World::Flat { .. } => 0.0,
            World::Hole(Hole { spin, .. }) => spin,
        }
    }

    /// How much larger the lower face of a cell across an axis is than in flat space.
    pub(crate) fn stretch(&self, at: [i32; 3], axis: usize) -> f64 {
        if !self.curved() {
            return 1.0;
        }
        let [r, theta, _] = self.middle(at);
        let grow = PI
            + PI * self.squeeze() * libm::cos(TAU * (f64::from(at[1]) + 0.5) * self.spacing()[1]);
        let (sin, cos) = (libm::fabs(libm::sin(theta)), libm::cos(theta));
        let space = Space::<f64>::new(self.spin(), r, sin, cos);
        // The field at right angles is this much shorter than its even parts.
        match axis {
            0 => space.volume * sin * grow / space.normal,
            1 => space.volume * sin / space.south,
            _ => space.volume * grow / space.normal2,
        }
    }
}
