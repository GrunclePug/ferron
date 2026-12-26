//! What is where: a grid of cells, each filled with one or two materials.

use std::collections::BTreeMap;

use ferron_core::Dim;

use crate::Shape;

/// Points for each axis of a cell that decide how much of it a shape covers, in 2D and in 3D. There
/// is a bit for each of them in a `u128`.
const SAMPLES: [u32; 2] = [8, 5];

/// Shares of the second material in a cell go up to this.
const WHOLE: u32 = 255;

/// A grid of square or cubic cells, and the material in each.
///
/// Materials are numbers. What they mean is up to the simulation, which has a list of them. A
/// cell on the edge of a shape holds two of them, so that round things don't become stairs.
#[derive(Clone, Debug, PartialEq)]
pub struct Map<D: Dim> {
    size: D::PerAxis<u32>,
    spacing: f32,
    cells: Vec<u32>,
    /// At which points of each cell with two materials the second one is, so that things that
    /// touch each other inside of a cell leave no gap there.
    edges: BTreeMap<usize, u128>,
}

impl<D: Dim> Map<D> {
    /// A grid of `size` cells that are `spacing` wide. All of them hold material 0. The lowest
    /// corner is at the origin.
    ///
    /// # Panics
    ///
    /// If there are no cells, more than fit into a `u32`, or `spacing` isn't above 0.
    pub fn new(size: D::PerAxis<u32>, spacing: f32) -> Self {
        assert!(spacing.is_finite() && spacing > 0.0, "a cell needs a width");
        let count = (0..D::AXES).try_fold(1_u32, |count, axis| count.checked_mul(size[axis]));
        let count = count.expect("a grid has fewer than four billion cells");
        assert!(count > 0, "a grid needs cells");
        Self {
            size,
            spacing,
            cells: vec![0; count as usize],
            edges: BTreeMap::new(),
        }
    }

    /// How many cells there are along each axis.
    pub fn size(&self) -> D::PerAxis<u32> {
        self.size
    }

    /// How wide a cell is.
    pub fn spacing(&self) -> f32 {
        self.spacing
    }

    /// The corner with the largest coordinates.
    pub fn upper(&self) -> D::Vec {
        D::vec(|axis| self.size[axis] as f32 * self.spacing)
    }

    /// One value for each cell, with neighbours along x next to each other, then along y, then
    /// along z. The lowest 8 bits are a material, the next 8 another one, and the next 8 how much
    /// of the cell the second one fills, from 0 to 255.
    pub fn cells(&self) -> &[u32] {
        &self.cells
    }

    /// Where the cell at `at` is in [`Map::cells`].
    pub fn index(&self, at: D::PerAxis<u32>) -> usize {
        (0..D::AXES).rev().fold(0, |index, axis| {
            index * self.size[axis] as usize + at[axis] as usize
        })
    }

    /// The cell that `place` is in, if any.
    pub fn cell_at(&self, place: D::Vec) -> Option<D::PerAxis<u32>> {
        let at = D::per_axis(|axis| place[axis] / self.spacing);
        (0..D::AXES)
            .all(|axis| (0.0..self.size[axis] as f32).contains(&at[axis]))
            .then(|| D::per_axis(|axis| at[axis] as u32))
    }

    /// The index of the cell that is nearest to `place`.
    pub(crate) fn nearest(&self, place: D::Vec) -> u32 {
        // Casts of floats stop at the ends of the range.
        let at = D::per_axis(|axis| ((place[axis] / self.spacing) as u32).min(self.size[axis] - 1));
        self.index(at) as u32
    }

    /// The middle of a cell.
    pub fn centre(&self, at: D::PerAxis<u32>) -> D::Vec {
        D::vec(|axis| (at[axis] as f32 + 0.5) * self.spacing)
    }

    /// The material that fills most of the cell with this index.
    pub fn material(&self, index: usize) -> u8 {
        mostly(self.cells[index])
    }

    /// Fill whole cells. The function says what is in one from the place of its middle, or nothing if it
    /// stays as it is. Use it for matter that changes slowly from cell to cell.
    pub fn fill_cells(&mut self, material: impl Fn(D::Vec) -> Option<u8>) {
        let mut at = D::per_axis(|_| 0_u32);
        for index in 0..self.cells.len() {
            if let Some(material) = material(self.centre(at)) {
                self.cells[index] = u32::from(material);
                self.edges.remove(&index);
            }
            // The first axis is the fastest.
            for axis in 0..D::AXES {
                at[axis] += 1;
                if at[axis] < self.size[axis] {
                    break;
                }
                at[axis] = 0;
            }
        }
    }

    /// Put `material` where `shape` is. Cells on its edge keep a part of what they had: of all other
    /// materials that with most left.
    ///
    /// Things that are thinner than a cell can get lost.
    pub fn fill(&mut self, material: u8, shape: &Shape<D>) {
        let spacing = self.spacing;
        let mut from = D::per_axis(|_| 0_u32);
        let mut to = self.size;
        for axis in 0..D::AXES {
            let [lower, upper] = shape.reach(axis).map(|end| end / spacing);
            // Casts of floats stop at the ends of the range.
            from[axis] = lower.floor() as u32;
            to[axis] = (upper.ceil().max(0.0) as u32).min(self.size[axis]);
            if from[axis] >= to[axis] {
                return;
            }
        }
        // Whether a point is inside, from how far into the cell it is along each axis.
        let inside = |at: D::PerAxis<u32>, seat: &dyn Fn(u32) -> f32| {
            shape.contains(D::vec(|axis| {
                (at[axis] as f32 + seat(axis as u32)) * spacing
            }))
        };
        let axes = D::AXES as u32;
        let samples = SAMPLES[D::AXES - 2];
        let count = samples.pow(axes);
        let mut at = from;
        loop {
            // The middle and the corners tell most cells apart.
            let first = inside(at, &|_| 0.5);
            let same = (0..2_u32.pow(axes))
                .all(|corner| inside(at, &|axis| (corner >> axis & 1) as f32) == first);
            let index = self.index(at);
            if !same {
                let covered = (0..count).filter(|point| {
                    inside(at, &|axis| {
                        ((point / samples.pow(axis) % samples) as f32 + 0.5) / samples as f32
                    })
                });
                let covered = covered.fold(0, |points, point| points | 1 << point);
                let there = self.edges.get(&index).copied().unwrap_or(0);
                let (cell, second) = mixed((self.cells[index], there), material, covered, count);
                self.cells[index] = cell;
                if second == 0 {
                    self.edges.remove(&index);
                } else {
                    self.edges.insert(index, second);
                }
            } else if first {
                self.cells[index] = u32::from(material);
                self.edges.remove(&index);
            }
            // Count up through the box of cells.
            let Some(axis) = (0..D::AXES).find(|&axis| at[axis] + 1 < to[axis]) else {
                break;
            };
            for lower in 0..axis {
                at[lower] = from[lower];
            }
            at[axis] += 1;
        }
    }
}

/// The material that fills most of a cell.
fn mostly(cell: u32) -> u8 {
    let second = (cell >> 16 & 0xff) * 2 > WHOLE;
    (if second { cell >> 8 } else { cell }) as u8
}

/// A cell with the points where its second material is, after `material` has come to the points in
/// `covered`. `count` is how many points there are.
fn mixed((cell, there): (u32, u128), material: u8, covered: u128, count: u32) -> (u32, u128) {
    let all = (1_u128 << count) - 1;
    let olds = [(cell as u8, all & !there), ((cell >> 8) as u8, there)];
    let own = olds.iter().filter(|(old, _)| *old == material);
    let points = own.fold(covered, |points, (_, there)| points | there);
    let others = olds.iter().filter(|(old, _)| *old != material);
    let left = |there: u128| (there & !points).count_ones();
    let Some((other, _)) = others.max_by_key(|(_, there)| left(*there)) else {
        return (u32::from(material), 0);
    };
    match points.count_ones() * WHOLE / count {
        // Too little to show in the numbers.
        0 => (u32::from(*other), 0),
        WHOLE => (u32::from(material), 0),
        share => (
            u32::from(*other) | u32::from(material) << 8 | share << 16,
            points,
        ),
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::{Vec2, Vec3};
    use ferron_core::{D2, D3};

    use super::*;

    /// How much of the space `material` fills.
    fn share<D: Dim>(map: &Map<D>, material: u8) -> f32 {
        let part = |cell: u32| {
            let second = (cell >> 16 & 0xff) as f32 / WHOLE as f32;
            let first = if cell as u8 == material { 1.0 } else { 0.0 };
            let other = if (cell >> 8) as u8 == material {
                1.0
            } else {
                0.0
            };
            first * (1.0 - second) + other * second
        };
        map.cells.iter().map(|&cell| part(cell)).sum::<f32>()
            * libm::powf(map.spacing, D::AXES as f32)
    }

    #[test]
    fn round_things_have_the_right_size() {
        use std::f32::consts::PI;
        let mut flat = Map::<D2>::new([64, 48], 0.25);
        flat.fill(
            3,
            &Shape::Ball {
                centre: Vec2::new(7.1, 5.3),
                radius: 3.0,
            },
        );
        let area = share(&flat, 3);
        assert!((area / (9.0 * PI) - 1.0).abs() < 0.005, "{area}");

        let mut deep = Map::<D3>::new([32, 24, 28], 0.5);
        let ball = Shape::Ball {
            centre: Vec3::new(8.2, 6.3, 7.4),
            radius: 4.0,
        };
        deep.fill(2, &ball);
        let volume = share(&deep, 2);
        assert!((volume / (256.0 / 3.0 * PI) - 1.0).abs() < 0.005);
        // Filling it again changes nothing.
        let before = deep.clone();
        deep.fill(2, &ball);
        assert_eq!(deep, before);
    }

    #[test]
    fn blocks_on_the_grid_fill_whole_cells() {
        let mut map = Map::<D2>::new([8, 8], 1.0);
        map.fill(
            1,
            &Shape::Block {
                lower: Vec2::new(2.0, 3.0),
                upper: Vec2::new(5.0, 20.0),
            },
        );
        for y in 0..8 {
            for x in 0..8 {
                let inside = (2..5).contains(&x) && y >= 3;
                assert_eq!(map.cells[map.index([x, y])], u32::from(inside));
            }
        }
        assert_eq!(map.cell_at(Vec2::new(2.5, 3.5)), Some([2, 3]));
        assert_eq!(map.cell_at(Vec2::new(-0.1, 3.5)), None);
        assert_eq!(map.centre([2, 3]), Vec2::new(2.5, 3.5));
    }

    #[test]
    fn a_cell_keeps_the_two_materials_with_most_in_it() {
        // Ten points, of which the first `n` are covered.
        let first = |n: u32| (1_u128 << n) - 1;
        let some = mixed((1, 0), 2, first(4), 10);
        assert_eq!(some, (1 | 2 << 8 | 102 << 16, first(4)));
        assert_eq!(mixed((1, 0), 2, first(10), 10), (2, 0));
        assert_eq!(mixed((1, 0), 1, first(3), 10), (1, 0));
        assert_eq!(mixed(some, 2, first(3), 10), some);
        assert_eq!(mixed(some, 1, first(10), 10), (1, 0));
        // It covers more of the first one, and then all of it.
        let last = |n: u32| first(10) & !first(10 - n);
        assert_eq!(mixed(some, 3, last(4), 10).0, 2 | 3 << 8 | 102 << 16);
        assert_eq!(mixed(some, 3, last(6), 10).0, 2 | 3 << 8 | 153 << 16);
        // It covers the second one.
        assert_eq!(mixed(some, 3, first(4), 10).0, 1 | 3 << 8 | 102 << 16);
        assert_eq!(
            [mostly(some.0), mostly(mixed(some, 2, first(6), 10).0)],
            [1, 2]
        );
    }

    #[test]
    fn things_that_touch_leave_no_gap() {
        let mut map = Map::<D2>::new([4, 4], 1.0);
        for (material, [low, high]) in [(1, [0.6, 1.5]), (2, [1.5, 2.7])] {
            let block = Shape::Block {
                lower: Vec2::new(-1.0, low),
                upper: Vec2::new(5.0, high),
            };
            map.fill(material, &block);
        }
        let cell = map.cells[map.index([1, 1])];
        assert_eq!(cell, 1 | 2 << 8 | 127 << 16);
        // Another block in the place of the first one has the same edges.
        let block = Shape::Block {
            lower: Vec2::new(-1.0, 0.6),
            upper: Vec2::new(5.0, 1.5),
        };
        map.fill(3, &block);
        assert_eq!(map.cells[map.index([1, 1])] & 0xff, 2);
        assert_eq!(map.cells[map.index([1, 0])] & 0xffff, 3 << 8);
    }
}
