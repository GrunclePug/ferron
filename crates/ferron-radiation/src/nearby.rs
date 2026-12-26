//! A grid that knows for each of its cells which bodies can be there, so that finding the one at a point
//! doesn't take longer the more there are.

use crate::dice::{Vec3, dot};
use crate::{Body, Shape, Space};

/// Cells along each axis, in 3D and in 2D.
const CELLS: u32 = 48;
const FLAT_CELLS: u32 = 192;

/// In a list: this body fills the whole cell, so the ones before it don't matter.
const SURE: u32 = 1 << 31;

/// Points are in `f32` where this is used, so cells reach this much further \[m\].
const EDGE: f64 = 1e-6;

/// For each cell where its list begins, and then all lists. One has bodies that may cover a part of its cell,
/// from the last to the first, and ends with one that fills it, or with the number of bodies if none does.
pub struct Nearby {
    /// Its lower corner \[m\].
    pub low: Vec3,
    /// Cells for each metre.
    pub scale: Vec3,
    pub cells: [u32; 3],
    pub words: Vec<u32>,
}

impl Nearby {
    /// A grid around the first body of a space.
    pub fn new(space: &Space) -> Self {
        let first = &space.bodies[0];
        let (axes, size) = (first.axes(), first.size());
        let half: Vec3 =
            std::array::from_fn(|i| EDGE + (0..3).map(|k| axes[k][i].abs() * size[k]).sum::<f64>());
        let low: Vec3 = std::array::from_fn(|i| first.center()[i] - half[i]);
        let cells = if space.flat {
            [FLAT_CELLS, FLAT_CELLS, 1]
        } else {
            [CELLS; 3]
        };
        let scale: Vec3 = std::array::from_fn(|i| f64::from(cells[i]) / (2.0 * half[i]));
        let rows = cells[1] * cells[2];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
        let part = rows.div_ceil(threads);
        let one = |row: u32, x: u32| {
            let at = [x, row % cells[1], row / cells[1]];
            let mut middle: Vec3 =
                std::array::from_fn(|i| low[i] + (f64::from(at[i]) + 0.5) / scale[i]);
            let mut reach = scale.map(|scale| 0.5 / scale + EDGE);
            if space.flat {
                (middle[2], reach[2]) = (0.0, 0.0);
            }
            list(space, middle, reach)
        };
        let lists: Vec<Vec<u32>> = std::thread::scope(|scope| {
            let one = &one;
            let workers: Vec<_> = (0..rows.div_ceil(part))
                .map(|i| {
                    let own = i * part..((i + 1) * part).min(rows);
                    scope.spawn(move || {
                        own.flat_map(|row| (0..cells[0]).map(move |x| one(row, x)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let lists = workers.into_iter().flat_map(|worker| match worker.join() {
                Ok(lists) => lists,
                Err(panic) => std::panic::resume_unwind(panic),
            });
            lists.collect()
        });
        let mut words: Vec<u32> = vec![0; lists.len()];
        for (i, list) in lists.iter().enumerate() {
            words[i] = words.len() as u32;
            words.extend(list);
        }
        Self {
            low,
            scale,
            cells,
            words,
        }
    }

    /// The body that counts at a point of the first body, like [`Space::body_at`]. `body_at` in `pet.wgsl`
    /// does the same.
    pub fn body_at(&self, space: &Space, point: Vec3) -> Option<usize> {
        let cell: [u32; 3] = std::array::from_fn(|i| {
            let at = (point[i] - self.low[i]) * self.scale[i];
            (at.max(0.0) as u32).min(self.cells[i] - 1)
        });
        let number = cell[0] + self.cells[0] * (cell[1] + self.cells[1] * cell[2]);
        let mut next = self.words[number as usize] as usize;
        loop {
            let word = self.words[next];
            let body = (word & !SURE) as usize;
            if word >= SURE {
                return (body < space.bodies.len()).then_some(body);
            }
            if space.bodies[body].contains(point) {
                return Some(body);
            }
            next += 1;
        }
    }
}

/// The bodies that matter in a box.
fn list(space: &Space, middle: Vec3, reach: Vec3) -> Vec<u32> {
    let mut list = vec![];
    for (i, body) in space.bodies.iter().enumerate().rev() {
        match cover(body, middle, reach) {
            Cover::Nothing => {}
            Cover::Part => list.push(i as u32),
            Cover::Whole => {
                list.push(i as u32 | SURE);
                return list;
            }
        }
    }
    list.push(space.bodies.len() as u32 | SURE);
    list
}

enum Cover {
    Nothing,
    /// Or nothing, if that isn't easy to say.
    Part,
    Whole,
}

fn cover(body: &Body, middle: Vec3, reach: Vec3) -> Cover {
    let rows = body.to_shape();
    // The box around the box, where the body is a plain shape.
    let at = rows.map(|[a, b, c, d]| dot([a, b, c], middle) + d);
    let far = rows.map(|[a, b, c, _]| dot([a.abs(), b.abs(), c.abs()], reach));
    let [x, y, z]: Vec3 = std::array::from_fn(|i| (at[i].abs() - far[i]).max(0.0));
    let apart = match body.shape {
        Shape::Ball => x * x + y * y + z * z > 1.0,
        Shape::Block => x > 1.0 || y > 1.0 || z > 1.0,
        Shape::Tube => x * x + y * y > 1.0 || z > 1.0,
    };
    if apart {
        return Cover::Nothing;
    }
    // No shape has a hollow, so it has all of a box if it has its corners.
    let corner = |i: usize| {
        body.contains(std::array::from_fn(|k| {
            middle[k] + if i >> k & 1 == 1 { reach[k] } else { -reach[k] }
        }))
    };
    if (0..8).all(corner) {
        Cover::Whole
    } else {
        Cover::Part
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dice, Matter};

    #[test]
    fn a_grid_finds_the_same_bodies() {
        for flat in [false, true] {
            let mut dice = Dice::new(3, 0);
            let mut bodies = vec![Body::tube(0, 0.1, 0.12).at([0.01, 0.0, 0.0])];
            for i in 0..120 {
                let mut any = |size: f64| [0; 3].map(|_| size * (2.0 * dice.roll() - 1.0));
                let shape = [Shape::Ball, Shape::Block, Shape::Tube][i % 3];
                let size = any(0.03).map(|v| v.abs() + 1e-3);
                let (at, along) = (any(0.09), any(1.0));
                bodies.push(Body::new(shape, 0, size).pointed(along).at(at));
            }
            let mut space = Space::new(vec![Matter::water()], bodies).unwrap();
            space.flat = flat;
            let grid = Nearby::new(&space);
            let (mut looked, mut found) = (0, 0);
            for _ in 0..200_000 {
                let mut point = [0; 3].map(|_| 0.12 * (2.0 * dice.roll() - 1.0));
                if flat {
                    point[2] = 0.0;
                }
                let Some(body) = space.body_at(point) else {
                    continue;
                };
                assert_eq!(grid.body_at(&space, point), Some(body), "{point:?}");
                looked += 1;
                found += usize::from(body > 0);
            }
            let cells: u32 = grid.cells.iter().product();
            let long = grid.words.len() as f64 / f64::from(cells) - 1.0;
            println!("flat {flat}: {looked} points, {found} in small bodies, lists of {long:.1}");
            // Most points don't need to look at many.
            assert!(looked > 50_000 && found > 10_000 && long < 12.0, "{long}");
        }
    }
}
