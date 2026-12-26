//! Gas in cells, as a simulation around the hole leaves it: the interface between the renderer and
//! whoever computes the gas.
//!
//! # What a simulation has to provide
//!
//! A storage buffer on the graphics card with one or more **snapshots**, one after the other. Each
//! has a [`Cell`] of 32 bytes for every cell of a [`CellGrid`]. The renderer only reads it. It never
//! copies it, so both can work on the same buffer.
//!
//! * **Coordinates** are those of Kerr and Schild that fall in with light, `(t, r, θ, φ)`, in units
//!   of G = c = M = 1. They are fine at the horizon, so the grid should start inside of it. The
//!   metric is [`Kerr::metric`](crate::rays::Kerr::metric).
//! * **Cells** are even steps of `ln r`, of a number that goes with `θ` and can put more cells near
//!   the equator ([`CellGrid::squeeze`]), and of `φ`. Values belong to the middle of a cell. The
//!   radius runs fastest, then `θ`, then `φ`, then the snapshot ([`CellGrid::index`]).
//! * **Values** are what codes for such gas evolve. The speed is `ũ`, against somebody who falls in
//!   along the normal of the time slices, so any three numbers are slower than light and can be
//!   mixed. The field is `B^i = *F^it`. Parts along `φ` are times `sin θ`, so they stay finite on
//!   the axis.
//! * **Units** of density are up to the simulation. [`Plasma`] says what one of them is worth, and
//!   the rest follows: energy in `c²` of that, and the field so that its pressure is `b²/2`.
//! * **Times** say when each snapshot was, on the clock of the coordinates. Light on its way sees
//!   the mix of the two snapshots around its own time. Before the first and after the last the gas
//!   stands still.
//!
//! ```
//! use ferron_blackhole::cells::{Cell, CellGrid};
//!
//! let grid = CellGrid { inner: 1.2, outer: 50.0, counts: [96, 48, 64], squeeze: 0.6 };
//! // Snapshot 1 of a buffer with several, at one cell.
//! let [i, j, k] = [10, 24, 0];
//! let at = grid.index(1, [i, j, k]);
//! let (radius, theta, phi) = grid.middle([i, j, k]);
//! assert!(at == 96 * 48 * 64 + 24 * 96 + 10 && radius > 1.2 && theta < 1.6 && phi > 0.0);
//! assert_eq!(size_of::<Cell>(), 32);
//! ```

use std::f64::consts::{PI, TAU};

use bytemuck::{Pod, Zeroable};
use glam::{DVec4, Vec4};

use crate::gas::Radio;
use crate::rays::{Kerr, Place};
use crate::reference::{Flow, Gas};
use crate::stokes::Medium;
use crate::synchrotron::{ELECTRON, Electrons, LIGHT, PROTON};

/// The gas in one cell. `cells` in `shaders/gas_cells.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct Cell {
    /// Mass in a volume, for somebody who moves with the gas.
    pub density: f32,
    /// Heat in a volume, for the same.
    pub energy: f32,
    /// `ũ` along `r`, along `θ`, and along `φ` times `sin θ`.
    pub speed: [f32; 3],
    /// `B` along the same.
    pub field: [f32; 3],
}

const _: () = {
    assert!(size_of::<Cell>() == 32);
    assert!(std::mem::offset_of!(Cell, speed) == 8);
    assert!(std::mem::offset_of!(Cell, field) == 20);
};

/// Where the cells are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellGrid {
    /// Radius of the inner edge of the first cell. Best a little inside of the horizon.
    pub inner: f64,
    /// Radius of the outer edge of the last cell.
    pub outer: f64,
    /// Number of cells along the radius, along `θ` from north to south, and around.
    pub counts: [u32; 3],
    /// How much closer together cells are near the equator than near the axis, from 0 (the same)
    /// to below 1: `θ = π y + squeeze/2 sin(2π y)` for even steps of `y`.
    pub squeeze: f64,
}

impl CellGrid {
    /// Cells of one snapshot.
    pub fn len(&self) -> usize {
        self.counts.iter().map(|count| *count as usize).product()
    }

    /// If there are no cells.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Where a cell is in the buffer.
    pub fn index(&self, snapshot: usize, [i, j, k]: [u32; 3]) -> usize {
        let [radii, thetas, _] = self.counts.map(|count| count as usize);
        snapshot * self.len() + (k as usize * thetas + j as usize) * radii + i as usize
    }

    /// Radius, `θ` and `φ` of the middle of a cell.
    pub fn middle(&self, cell: [u32; 3]) -> (f64, f64, f64) {
        let [x, y, z]: [f64; 3] = std::array::from_fn(|axis| {
            (f64::from(cell[axis]) + 0.5) / f64::from(self.counts[axis])
        });
        let radius = self.inner * libm::exp(x * libm::log(self.outer / self.inner));
        (radius, self.theta(y), TAU * z)
    }

    /// `θ` for `y`, from 0 in the north to 1 in the south.
    pub fn theta(&self, y: f64) -> f64 {
        PI * y + 0.5 * self.squeeze * libm::sin(TAU * y)
    }

    /// `y` for `θ`.
    pub fn y(&self, theta: f64) -> f64 {
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if self.theta(middle) < theta {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    }
}

/// Which snapshots light passes on its way: two of them, and how much of the second.
pub fn between(times: &[f64], time: f64) -> (usize, usize, f64) {
    let after = times.partition_point(|snapshot| *snapshot <= time);
    if after == 0 {
        (0, 0, 0.0)
    } else if after == times.len() {
        (after - 1, after - 1, 0.0)
    } else {
        let part = (time - times[after - 1]) / (times[after] - times[after - 1]);
        (after - 1, after, part)
    }
}

/// What the numbers in the cells are worth, and how warm electrons are in them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plasma {
    /// One unit of density in g/cm³. This is chosen so that the picture is as bright as the sky.
    pub density: f64,
    /// How much hotter protons are than electrons where the field is strong, and where gas is
    /// strong (Mościbrodzka et al. 2016).
    pub ratios: [f64; 2],
    /// Gas with more than this much `b²/ρ` is left out: simulations can't tell its density.
    pub most_magnetic: f64,
}

impl Cell {
    /// From vectors with their index up (time, radius, south, east), in the units of the cells.
    pub fn new(
        kerr: Kerr,
        place: &Place,
        [density, energy]: [f64; 2],
        velocity: DVec4,
        field: DVec4,
    ) -> Self {
        let pull = 2.0 * place.radius / kerr.sigma(place.radius, place.direction.z);
        // The normal of a time slice falls in. In its frame the gas has the time γ.
        let lapse = 1.0 / libm::sqrt(1.0 + pull);
        let fast = lapse * velocity.x;
        let speed = velocity + DVec4::Y * (fast * lapse * pull);
        let b = field * velocity.x - velocity * field.x;
        let small = |v: DVec4| [v.y as f32, v.z as f32, v.w as f32];
        Self {
            density: density as f32,
            energy: energy as f32,
            speed: small(speed),
            field: small(b),
        }
    }

    /// The four-velocity and the magnetic field of the gas, with their index up.
    pub fn vectors(&self, kerr: Kerr, place: &Place) -> (DVec4, DVec4) {
        let long = |[x, y, z]: [f32; 3]| DVec4::new(0.0, x.into(), y.into(), z.into());
        let pull = 2.0 * place.radius / kerr.sigma(place.radius, place.direction.z);
        let lapse = 1.0 / libm::sqrt(1.0 + pull);
        let speed = long(self.speed);
        let fast = libm::sqrt(1.0 + kerr.dot(place, speed, speed));
        let velocity = speed + DVec4::new(fast / lapse, -fast * lapse * pull, 0.0, 0.0);
        let b = long(self.field);
        let time = kerr.dot(place, b, velocity);
        (velocity, (b + velocity * time) / velocity.x)
    }
}

impl Plasma {
    /// Electrons in a cm³, their temperature as `k T / (m c²)`, and gauss for a field of one.
    pub fn electrons(&self, density: f64, energy: f64, square: f64) -> (f64, f64, f64) {
        let gauss = LIGHT * libm::sqrt(4.0 * PI * self.density);
        if density <= 0.0 || square > self.most_magnetic * density {
            return (0.0, 0.0, gauss);
        }
        // Gas pressure over that of the field.
        let beta = 2.0 / 3.0 * energy / (0.5 * square).max(1e-30);
        let share = beta * beta / (1.0 + beta * beta);
        let ratio = self.ratios[0] * (1.0 - share) + self.ratios[1] * share;
        // Electrons are almost as fast as light, and protons aren't: 4/3 and 5/3.
        let (light, slow) = (1.0 / 3.0, 2.0 / 3.0);
        let heat = PROTON / ELECTRON * light * slow / (slow + light * ratio) * energy / density;
        (density * self.density / PROTON, heat, gauss)
    }
}

/// Gas in cells on the processor, for tests and for the slow reference.
#[derive(Debug, Clone)]
pub struct CellGas {
    pub grid: CellGrid,
    pub cells: Vec<Cell>,
    /// When each snapshot was, the oldest first.
    pub times: Vec<f64>,
    pub plasma: Plasma,
    pub radio: Radio,
}

impl CellGas {
    /// The gas at a place, mixed from the cells around it and the snapshots before and after.
    pub fn cell(&self, place: &Place) -> Option<Cell> {
        let grid = &self.grid;
        if place.radius < grid.inner || place.radius > grid.outer {
            return None;
        }
        let theta = libm::acos(place.direction.z.clamp(-1.0, 1.0));
        let parts = [
            libm::log(place.radius / grid.inner) / libm::log(grid.outer / grid.inner),
            grid.y(theta),
            (place.phi() / TAU).rem_euclid(1.0),
        ];
        let mut lower = [0_i64; 3];
        let mut share = [0.0; 3];
        for axis in 0..3 {
            let at = parts[axis] * f64::from(grid.counts[axis]) - 0.5;
            lower[axis] = libm::floor(at) as i64;
            share[axis] = at - libm::floor(at);
        }
        let (old, new, part) = between(&self.times, place.time);
        let mut sum = [Vec4::ZERO; 2];
        for corner in 0..16_u32 {
            let mut weight = if corner & 8 == 0 { 1.0 - part } else { part };
            let cell: [u32; 3] = std::array::from_fn(|axis| {
                let up = corner >> axis & 1;
                weight *= if up == 1 {
                    share[axis]
                } else {
                    1.0 - share[axis]
                };
                let count = i64::from(grid.counts[axis]);
                let at = lower[axis] + i64::from(up);
                let at = if axis == 2 {
                    at.rem_euclid(count)
                } else {
                    at.clamp(0, count - 1)
                };
                at as u32
            });
            let snapshot = if corner & 8 == 0 { old } else { new };
            let values: [Vec4; 2] = bytemuck::cast(self.cells[grid.index(snapshot, cell)]);
            for (sum, value) in sum.iter_mut().zip(values) {
                *sum += value * weight as f32;
            }
        }
        Some(bytemuck::cast(sum))
    }
}

impl Gas for CellGas {
    fn flow(&self, kerr: Kerr, place: &Place) -> Option<Flow> {
        let (velocity, field) = self.cell(place)?.vectors(kerr, place);
        Some(Flow { velocity, field })
    }

    fn medium(&self, kerr: Kerr, place: &Place, frequency: f64, cos: f64) -> Medium {
        let Some(cell) = self.cell(place) else {
            return Medium::default();
        };
        let (_, field) = cell.vectors(kerr, place);
        let square = kerr.dot(place, field, field).max(0.0);
        let (density, heat, gauss) =
            self.plasma
                .electrons(cell.density.into(), cell.energy.into(), square);
        let electrons = Electrons {
            density,
            heat,
            field: libm::sqrt(square) * gauss,
        };
        let mut medium = electrons.medium(self.radio.frequency * frequency, cos);
        let length = self.radio.length();
        for part in medium
            .emission
            .iter_mut()
            .chain(&mut medium.absorption)
            .chain(&mut medium.rotation)
        {
            *part *= length;
        }
        if !self.radio.faraday {
            medium.rotation = [0.0; 3];
        }
        medium
    }

    fn reach(&self) -> f64 {
        self.grid.outer
    }

    /// About as long as a cell.
    fn stride(&self, place: &Place) -> f64 {
        stride(&self.grid, place.direction.z)
    }
}

/// The longest step through cells, as a part of the radius.
pub(crate) fn stride(grid: &CellGrid, z: f64) -> f64 {
    let radial = libm::log(grid.outer / grid.inner) / f64::from(grid.counts[0]);
    let near = 1.0 - z * z;
    let polar = PI / f64::from(grid.counts[1]) * (1.0 - grid.squeeze * near);
    radial.min(polar).clamp(0.005, 0.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gas::{FieldLines, HotFlow, Shape};

    /// A cell gives back the vectors that it was made from.
    #[test]
    fn cells_keep_vectors() {
        let kerr = Kerr { spin: 0.9 };
        let shape = Shape::HotFlow(HotFlow {
            density: 1e6,
            heat: 50.0,
            height: 0.5,
            magnetism: 0.1,
            infall: 0.4,
            lines: FieldLines {
                radial: 1.0,
                vertical: 0.3,
                around: 0.8,
            },
        });
        for radius in [1.4, 2.0, 9.0] {
            let place = Place::new(0.0, radius, 1.1, 2.0);
            let matter = shape.matter(kerr, &place);
            let cell = Cell::new(kerr, &place, [1.0, 0.1], matter.velocity, matter.field);
            let (velocity, field) = cell.vectors(kerr, &place);
            assert!((velocity - matter.velocity).length() < 1e-5 * velocity.length());
            assert!((field - matter.field).length() < 1e-5 * field.length());
        }
    }

    #[test]
    fn cells_are_where_they_say() {
        let grid = CellGrid {
            inner: 1.3,
            outer: 80.0,
            counts: [32, 24, 16],
            squeeze: 0.7,
        };
        for theta in [0.01, 0.7, 1.5, 3.0] {
            assert!((grid.theta(grid.y(theta)) - theta).abs() < 1e-14);
        }
        let mut gas = CellGas {
            cells: vec![Cell::default(); 2 * grid.len()],
            times: vec![10.0, 14.0],
            grid,
            plasma: Plasma {
                density: 1.0,
                ratios: [1.0, 10.0],
                most_magnetic: 1.0,
            },
            radio: Radio {
                suns: 1.0,
                frequency: 1e11,
                faraday: false,
            },
        };
        let cell = [20, 7, 15];
        let at = grid.index(1, cell);
        gas.cells[at].density = 4.0;
        let (radius, theta, phi) = grid.middle(cell);
        for (time, wanted) in [(14.0, 4.0), (99.0, 4.0), (11.0, 1.0), (3.0, 0.0)] {
            let found = gas.cell(&Place::new(time, radius, theta, phi)).unwrap();
            assert!((found.density - wanted).abs() < 1e-5, "{time}: {found:?}");
        }
        assert!(gas.cell(&Place::new(0.0, 1.0, theta, phi)).is_none());
    }
}
