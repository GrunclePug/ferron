//! Random numbers for places, and patterns made of them that go on where a picture begins again.
//!
//! All functions take a place from 0 to 1 times a whole number of steps, and that number as the
//! `period`. So the right edge of a picture fits its left edge, and the bottom fits the top.

use glam::{IVec2, Vec2};

/// A number that looks random, but is always the same for the same input (PCG, O'Neill 2014, as in
/// Jarzynski and Olano 2020).
pub(crate) fn hash(seed: u32, x: i32, y: i32) -> u32 {
    let mix = |v: u32| {
        let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
        (word >> 22) ^ word
    };
    mix(mix(mix(seed) ^ x as u32) ^ (y as u32).rotate_left(16))
}

/// From 0 up to 1.
pub(crate) fn unit(hash: u32) -> f32 {
    (hash >> 8) as f32 / 16_777_216.0
}

/// Numbers that look random, one after another.
#[derive(Clone, Debug)]
pub(crate) struct Dice {
    seed: u32,
    count: i32,
}

impl Dice {
    pub fn new(seed: u32) -> Self {
        Self { seed, count: 0 }
    }

    pub fn whole(&mut self) -> u32 {
        self.count += 1;
        hash(self.seed, self.count, 77)
    }

    /// From 0 up to 1.
    pub fn unit(&mut self) -> f32 {
        unit(self.whole())
    }

    pub fn within(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }

    /// Between minus and plus this.
    pub fn about(&mut self, most: f32) -> f32 {
        self.within(-most, most)
    }

    /// One of `count`.
    pub fn below(&mut self, count: usize) -> usize {
        self.whole() as usize % count.max(1)
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    pub fn chance(&mut self, part: f32) -> bool {
        self.unit() < part
    }
}

pub(crate) fn smooth(from: f32, to: f32, v: f32) -> f32 {
    let t = ((v - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn split(p: Vec2) -> (IVec2, Vec2) {
    let low = Vec2::new(libm::floorf(p.x), libm::floorf(p.y));
    (low.as_ivec2(), p - low)
}

fn corner(seed: u32, at: IVec2, period: IVec2) -> u32 {
    hash(seed, at.x.rem_euclid(period.x), at.y.rem_euclid(period.y))
}

/// Hills and valleys about one step wide, mostly between -0.7 and 0.7 (Perlin 2002).
pub(crate) fn waves(p: Vec2, period: IVec2, seed: u32) -> f32 {
    let (low, f) = split(p);
    let slope = |dx: i32, dy: i32| {
        let hash = corner(seed, low + IVec2::new(dx, dy), period);
        // One of 16 directions, from a table that has no equal ones next to each other.
        const TURNS: [[f32; 2]; 16] = [
            [1.0, 0.0],
            [0.92388, 0.382_683],
            [0.707_107, 0.707_107],
            [0.382_683, 0.92388],
            [0.0, 1.0],
            [-0.382_683, 0.92388],
            [-0.707_107, 0.707_107],
            [-0.92388, 0.382_683],
            [-1.0, 0.0],
            [-0.92388, -0.382_683],
            [-0.707_107, -0.707_107],
            [-0.382_683, -0.92388],
            [0.0, -1.0],
            [0.382_683, -0.92388],
            [0.707_107, -0.707_107],
            [0.92388, -0.382_683],
        ];
        let [x, y] = TURNS[(hash >> 13 & 15) as usize];
        x * (f.x - dx as f32) + y * (f.y - dy as f32)
    };
    let ease = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v) = (ease(f.x), ease(f.y));
    1.4 * mix(
        mix(slope(0, 0), slope(1, 0), u),
        mix(slope(0, 1), slope(1, 1), u),
        v,
    )
}

/// The same with finer and finer waves on top, each half as high.
pub(crate) fn layers(p: Vec2, period: IVec2, count: u32, seed: u32) -> f32 {
    let (mut sum, mut high, mut scale) = (0.0, 1.0, 1);
    for i in 0..count {
        sum += high
            * waves(
                p * scale as f32,
                period * scale,
                seed.wrapping_add(i * 1013),
            );
        high *= 0.5;
        scale *= 2;
    }
    sum
}

/// Lines where [`layers`] would cross zero: 1 on a line and less away from it.
pub(crate) fn veins(p: Vec2, period: IVec2, count: u32, seed: u32) -> f32 {
    let (mut sum, mut high, mut all, mut scale) = (0.0, 1.0, 0.0, 1);
    for i in 0..count {
        let v = waves(
            p * scale as f32,
            period * scale,
            seed.wrapping_add(i * 1013),
        );
        sum += high * (1.0 - v.abs());
        all += high;
        high *= 0.5;
        scale *= 2;
    }
    sum / all
}

/// Where a place is among points that are strewn over it, one in each square of the grid.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cell {
    /// Distance to the nearest point, and to the second one, in steps.
    pub near: f32,
    pub next: f32,
    /// A random number of the nearest one.
    pub id: u32,
    /// From there to here.
    pub from: Vec2,
}

impl Cell {
    /// About how far it is to the border with the next cell.
    pub fn border(&self) -> f32 {
        (self.next - self.near) / 2.0
    }
}

/// Cells around random points (Worley 1996). `even` is 0 for points anywhere in their squares, and 1
/// for a regular grid.
pub(crate) fn cells(p: Vec2, period: IVec2, even: f32, seed: u32) -> Cell {
    let (low, f) = split(p);
    let mut cell = Cell {
        near: 1e9,
        next: 1e9,
        id: 0,
        from: Vec2::ZERO,
    };
    for y in -1..=1 {
        for x in -1..=1 {
            let step = IVec2::new(x, y);
            let id = corner(seed, low + step, period);
            let part = Vec2::new((id & 0xffff) as f32, (id >> 16) as f32) / 65536.0;
            let point = step.as_vec2() + (part - 0.5) * (1.0 - even) + 0.5;
            let from = f - point;
            let far = from.length_squared();
            if far < cell.near {
                (cell.next, cell.near) = (cell.near, far);
                (cell.id, cell.from) = (id, from);
            } else if far < cell.next {
                cell.next = far;
            }
        }
    }
    cell.near = libm::sqrtf(cell.near);
    cell.next = libm::sqrtf(cell.next);
    cell.id = hash(seed ^ 0x9e37, cell.id as i32, 1);
    cell
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_go_on_behind_the_edge() {
        let period = IVec2::new(7, 5);
        for i in 0..200 {
            let p = Vec2::new(i as f32 * 0.037, i as f32 * 0.021);
            for by in [Vec2::new(7.0, 0.0), Vec2::new(0.0, 5.0)] {
                let near = |a: f32, b: f32| assert!((a - b).abs() < 2e-4, "{a} and {b} at {p}");
                near(waves(p, period, 3), waves(p + by, period, 3));
                near(layers(p, period, 5, 3), layers(p + by, period, 5, 3));
                near(
                    cells(p, period, 0.1, 3).near,
                    cells(p + by, period, 0.1, 3).near,
                );
            }
        }
    }

    #[test]
    fn dice_are_even() {
        let mut dice = Dice::new(5);
        let mut counts = [0; 10];
        for _ in 0..10_000 {
            counts[(dice.unit() * 10.0) as usize] += 1;
        }
        assert!(counts.iter().all(|c| (900..1100).contains(c)), "{counts:?}");
    }
}
