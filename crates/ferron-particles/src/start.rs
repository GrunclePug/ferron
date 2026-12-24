//! What particles there are at the start.

use ferron_core::{Dim, Rng};
use ferron_grid::GridSettings;

/// Particles to start with.
#[derive(Clone, Debug, PartialEq)]
pub struct Start<D: Dim> {
    /// Where they are.
    pub positions: Vec<D::Vec>,
    /// How fast they move. As many as positions.
    pub velocities: Vec<D::Vec>,
    /// What they are, counted from 0. As many as positions.
    pub species: Vec<u32>,
    /// How heavy they are. As many as positions, or none if all have a mass of 1. A particle with
    /// an infinite mass is fixed: it keeps its velocity whatever pulls on it, except for drag.
    ///
    /// Only for [`Springs`](crate::Springs).
    pub masses: Vec<f32>,
    /// Springs between them. Only for [`Springs`](crate::Springs).
    pub bonds: Vec<Bond>,
    /// What keeps rows of them straight. Only for [`Springs`](crate::Springs).
    pub hinges: Vec<Hinge>,
}

/// A spring between two particles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bond {
    /// The two particles, as places in the lists of the [`Start`].
    pub ends: [u32; 2],
    /// How long the spring is when nothing pulls on it. Above 0. In a box that wraps around, it
    /// has to stay shorter than half the box.
    pub length: f32,
    /// The force for each unit of length that it is stretched or pressed.
    pub stiffness: f32,
}

/// Three particles in a row that resist being bent, as in stiff cloth or a wire.
///
/// The one in the middle is pushed to halfway between the others, and they are pushed the other
/// way by half as much each. So neither momentum nor spin changes. Pulling the ends straight apart
/// is up to bonds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hinge {
    /// The particles in the order of the row, as places in the lists of the [`Start`].
    pub row: [u32; 3],
    /// How far they are apart. This only matters for when it breaks: when one of its two parts is
    /// stretched as far as a bond of this length could be.
    pub length: f32,
    /// The energy is half of this times `(a - 2 b + c)^2`, for particles at `a`, `b` and `c`.
    pub stiffness: f32,
}

/// No particles.
impl<D: Dim> Default for Start<D> {
    fn default() -> Self {
        Self {
            positions: Vec::new(),
            velocities: Vec::new(),
            species: Vec::new(),
            masses: Vec::new(),
            bonds: Vec::new(),
            hinges: Vec::new(),
        }
    }
}

impl<D: Dim> Start<D> {
    /// `count` particles at rest, spread over the box, each of a random one of `species` species.
    ///
    /// # Panics
    ///
    /// If `species` is 0.
    pub fn scattered(grid: &GridSettings<D>, count: u32, species: u32, rng: &mut Rng) -> Self {
        Self {
            positions: (0..count)
                .map(|_| D::vec(|axis| grid.lower[axis] + rng.next_f32() * grid.size[axis]))
                .collect(),
            velocities: (0..count).map(|_| D::vec(|_| 0.0)).collect(),
            species: (0..count).map(|_| rng.below(species)).collect(),
            ..Self::default()
        }
    }

    /// Particles at rest, packed as tightly as possible at a distance of `spacing`: in a
    /// triangular pattern in 2D, and like oranges in a crate (face-centred cubic) in 3D.
    ///
    /// The pattern covers the whole box. `species` gets each place in it, and returns the species
    /// of the particle there, or `None` to leave it empty. That is how to make any shape.
    pub fn packed(
        grid: &GridSettings<D>,
        spacing: f32,
        mut species: impl FnMut(D::Vec) -> Option<u32>,
    ) -> Self {
        // A cell of the pattern has a particle in one corner, and one in the middle of each side
        // that touches it.
        let flat = D::AXES == 2;
        let cell = D::per_axis(|axis| {
            f64::from(spacing)
                * match (flat, axis) {
                    (true, 0) => 1.0,
                    (true, _) => libm::sqrt(3.0),
                    (false, _) => std::f64::consts::SQRT_2,
                }
        });
        let corners: &[[f64; 3]] = if flat {
            &[[0.25, 0.25, 0.0], [0.75, 0.75, 0.0]]
        } else {
            &[
                [0.25, 0.25, 0.25],
                [0.75, 0.75, 0.25],
                [0.75, 0.25, 0.75],
                [0.25, 0.75, 0.75],
            ]
        };
        let mut cells = [1_u32; 3];
        for (axis, cells) in cells.iter_mut().enumerate().take(D::AXES) {
            *cells = libm::ceil(f64::from(grid.size[axis]) / cell[axis]) as u32;
        }
        let mut start = Self::default();
        for z in 0..cells[2] {
            for y in 0..cells[1] {
                for x in 0..cells[0] {
                    for corner in corners {
                        let at = D::per_axis(|axis| {
                            (f64::from([x, y, z][axis]) + corner[axis]) * cell[axis]
                        });
                        if (0..D::AXES).any(|axis| at[axis] > f64::from(grid.size[axis])) {
                            continue;
                        }
                        let position = D::vec(|axis| grid.lower[axis] + at[axis] as f32);
                        if let Some(species) = species(position) {
                            start.positions.push(position);
                            start.velocities.push(D::vec(|_| 0.0));
                            start.species.push(species);
                        }
                    }
                }
            }
        }
        start
    }

    /// The same particles, each moving in a random direction at `speed`.
    pub fn moving(mut self, speed: f32, rng: &mut Rng) -> Self {
        for velocity in &mut self.velocities {
            // Points spread evenly over a ball have no favourite direction.
            *velocity = loop {
                let point = D::vec(|_| rng.next_f32() * 2.0 - 1.0);
                let squared: f32 = (0..D::AXES).map(|axis| point[axis] * point[axis]).sum();
                if squared > 0.01 && squared < 1.0 {
                    let scale = speed / libm::sqrtf(squared);
                    break D::vec(|axis| point[axis] * scale);
                }
            };
        }
        self
    }

    /// The same particles, with springs between all of the same species that are closer than
    /// `reach` to each other. The springs are at rest for now. Those across an edge of `grid`
    /// that wraps around are closer than they look.
    pub fn tied(mut self, grid: &GridSettings<D>, reach: f32, stiffness: f32) -> Self {
        let cells = Cells::new(grid, reach, &self.positions);
        for (i, position) in self.positions.iter().enumerate() {
            let mut found = Vec::new();
            cells.around(position, |j| {
                if j <= i || self.species[i] != self.species[j] {
                    return;
                }
                let mut squared = 0.0;
                for axis in 0..D::AXES {
                    let size = f64::from(grid.size[axis]);
                    let mut way = f64::from(self.positions[j][axis]) - f64::from(position[axis]);
                    if grid.wrap[axis] {
                        way -= libm::round(way / size) * size;
                    }
                    squared += way * way;
                }
                let length = libm::sqrt(squared) as f32;
                if length < reach && length > 0.0 {
                    found.push(Bond {
                        // A grid holds fewer than 2^24 particles.
                        ends: [i as u32, j as u32],
                        length,
                        stiffness,
                    });
                }
            });
            found.sort_by_key(|bond| bond.ends);
            self.bonds.append(&mut found);
        }
        self
    }

    /// The same particles, with hinges that keep a row of them straight. They are `spacing` apart.
    ///
    /// `bending` is the moment that it takes to bend the row to a curvature of 1: Young's modulus
    /// times the second moment of area for a wire. For cloth, it is the bending stiffness of the
    /// cloth times the distance between its rows. In 2D, it is for each unit of length across the
    /// plane.
    pub fn stiffened(mut self, row: &[u32], spacing: f32, bending: f32) -> Self {
        self.hinges.extend(row.windows(3).map(|three| Hinge {
            row: [three[0], three[1], three[2]],
            length: spacing,
            stiffness: bending / (spacing * spacing * spacing),
        }));
        self
    }

    /// Both groups of particles in one, with these first.
    pub fn with(mut self, mut other: Self) -> Self {
        let before = self.positions.len();
        if !(self.masses.is_empty() && other.masses.is_empty()) {
            self.masses.resize(before, 1.0);
            other.masses.resize(other.positions.len(), 1.0);
        }
        self.positions.append(&mut other.positions);
        self.velocities.append(&mut other.velocities);
        self.species.append(&mut other.species);
        self.masses.append(&mut other.masses);
        self.bonds.extend(other.bonds.iter().map(|bond| Bond {
            ends: bond.ends.map(|end| end + before as u32),
            ..*bond
        }));
        self.hinges.extend(other.hinges.iter().map(|hinge| Hinge {
            row: hinge.row.map(|end| end + before as u32),
            ..*hinge
        }));
        self
    }
}

/// Particles sorted into cells on the CPU, to find pairs once at the start.
struct Cells<'a, D: Dim> {
    grid: &'a GridSettings<D>,
    counts: D::PerAxis<usize>,
    /// Where each cell begins in `order`, and one more for the end.
    starts: Vec<usize>,
    order: Vec<usize>,
}

impl<'a, D: Dim> Cells<'a, D> {
    /// Cells at least `reach` wide, but not many more than there are particles.
    fn new(grid: &'a GridSettings<D>, reach: f32, positions: &[D::Vec]) -> Self {
        let most = libm::pow(positions.len() as f64, 1.0 / D::AXES as f64) as usize + 1;
        let counts = D::per_axis(|axis| {
            ((f64::from(grid.size[axis]) / f64::from(reach)) as usize).clamp(1, 2 * most)
        });
        let mut cells = Self {
            grid,
            counts,
            starts: Vec::new(),
            order: Vec::new(),
        };
        let homes: Vec<usize> = positions
            .iter()
            .map(|p| cells.number(&cells.home(p)))
            .collect();
        let total = (0..D::AXES).map(|axis| counts[axis]).product();
        let mut starts = vec![0; total + 1];
        for home in &homes {
            starts[home + 1] += 1;
        }
        for cell in 0..total {
            starts[cell + 1] += starts[cell];
        }
        let mut order: Vec<usize> = (0..positions.len()).collect();
        order.sort_by_key(|i| homes[*i]);
        cells.starts = starts;
        cells.order = order;
        cells
    }

    fn home(&self, position: &D::Vec) -> D::PerAxis<usize> {
        D::per_axis(|axis| {
            let way = f64::from(position[axis]) - f64::from(self.grid.lower[axis]);
            let share = way / f64::from(self.grid.size[axis]);
            // Below 0 becomes 0.
            ((share * self.counts[axis] as f64) as usize).min(self.counts[axis] - 1)
        })
    }

    fn number(&self, cell: &D::PerAxis<usize>) -> usize {
        (0..D::AXES)
            .rev()
            .fold(0, |number, axis| number * self.counts[axis] + cell[axis])
    }

    /// Call `visit` with everything in the cell of `position` and the ones around it, once each.
    fn around(&self, position: &D::Vec, mut visit: impl FnMut(usize)) {
        let home = self.home(position);
        let mut seen = [usize::MAX; 27];
        for (k, slot) in seen
            .iter_mut()
            .enumerate()
            .take(if D::AXES == 2 { 9 } else { 27 })
        {
            let mut rest = k;
            let mut inside = true;
            let cell = D::per_axis(|axis| {
                let count = self.counts[axis];
                // One too far, so that it can't go below 0.
                let c = home[axis] + rest % 3;
                rest /= 3;
                if self.grid.wrap[axis] {
                    (c + count - 1) % count
                } else if c == 0 || c > count {
                    inside = false;
                    0
                } else {
                    c - 1
                }
            });
            if inside {
                *slot = self.number(&cell);
            }
        }
        // With few cells, the same one can be on both sides.
        seen.sort_unstable();
        for (k, cell) in seen.iter().enumerate() {
            if *cell == usize::MAX || (k > 0 && seen[k - 1] == *cell) {
                continue;
            }
            for i in &self.order[self.starts[*cell]..self.starts[cell + 1]] {
                visit(*i);
            }
        }
    }
}
