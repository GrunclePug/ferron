//! How far a surface on a grid is from the one it should be.

use ferron_core::glam::{IVec3, Vec3};

use crate::methods::Nodes;
use crate::scenes::{Mark, SPACING, Scene};

/// Numbers on nodes, below 0 inside.
pub struct Field {
    pub nodes: Nodes,
    pub values: Vec<f32>,
}

/// What is wrong with a surface. Lengths are in particle spacings.
#[derive(Clone, Copy, Debug, Default)]
pub struct Errors {
    /// The part of the marks without any surface close by.
    pub lost: f32,
    /// How much too high the surface is on average.
    pub high: f32,
    /// How far it is from there: the root of the mean square.
    pub rough: f32,
    /// The angle between its normals and the right ones in degrees, the root of the mean square.
    pub tilt: f32,
    /// How much volume there is too much, as a part of the right one.
    pub volume: f32,
}

/// What a surface looks like at the marks: how far away from them it is, and its normal.
pub type Look = Vec<Option<(f32, Vec3)>>;

impl Field {
    fn at_node(&self, at: IVec3) -> f32 {
        let [x, y, z] = self.nodes.counts;
        let last = IVec3::new(x as i32, y as i32, z as i32) - 1;
        let at = at.clamp(IVec3::ZERO, last).as_uvec3();
        self.values[(at.x + x * (at.y + y * at.z)) as usize]
    }

    /// Straight lines between the nodes of a cell, for anything that nodes have.
    fn between<T: std::ops::Mul<f32, Output = T> + std::iter::Sum>(
        &self,
        place: Vec3,
        of: impl Fn(IVec3) -> T,
    ) -> T {
        let at = (place - self.nodes.lower) / self.nodes.step;
        let first = at.floor();
        let part = at - first;
        (0..8)
            .map(|corner| {
                let to = IVec3::new(corner & 1, corner >> 1 & 1, corner >> 2);
                let weight = Vec3::select(to.cmpeq(IVec3::ONE), part, 1.0 - part);
                of(first.as_ivec3() + to) * weight.element_product()
            })
            .sum()
    }

    pub fn value(&self, place: Vec3) -> f32 {
        self.between(place, |at| self.at_node(at))
    }

    /// The slopes at the nodes, with straight lines between them. A renderer that shades with
    /// this doesn't show the cells.
    pub fn normal(&self, place: Vec3) -> Vec3 {
        let slope = |at: IVec3| {
            let along = |to: IVec3| self.at_node(at + to) - self.at_node(at - to);
            Vec3::new(along(IVec3::X), along(IVec3::Y), along(IVec3::Z))
        };
        self.between(place, slope).normalize_or_zero()
    }

    /// Where the surface is closest to a mark on the line along its normal.
    fn near(&self, mark: &Mark) -> Option<(f32, Vec3)> {
        const REACH: i32 = 15;
        let step = 0.1 * SPACING;
        let value = |i: i32| self.value(mark.place + mark.normal * (i as f32 * step));
        let mut best: Option<f32> = None;
        let mut before = value(-REACH);
        for i in 1 - REACH..=REACH {
            let after = value(i);
            if before < 0.0 && after >= 0.0 {
                let away = step * ((i - 1) as f32 + before / (before - after));
                if best.is_none_or(|best| away.abs() < best.abs()) {
                    best = Some(away);
                }
            }
            before = after;
        }
        best.map(|away| (away, self.normal(mark.place + mark.normal * away)))
    }

    pub fn look(&self, marks: &[Mark]) -> Look {
        marks.iter().map(|mark| self.near(mark)).collect()
    }

    /// The volume inside, in the part of space from `low` to `high`.
    fn volume(&self, [low, high]: [Vec3; 2]) -> f32 {
        const PARTS: i32 = 4;
        let step = self.nodes.step;
        let small = step / PARTS as f32;
        let [x, y, z] = self.nodes.counts.map(|n| n as i32);
        let mut inside = 0_u64;
        for cell in (0..(x - 1) * (y - 1) * (z - 1))
            .map(|i| IVec3::new(i % (x - 1), i / (x - 1) % (y - 1), i / ((x - 1) * (y - 1))))
        {
            let corners = [0, 1, 2, 3, 4, 5, 6, 7]
                .map(|i| self.at_node(cell + IVec3::new(i & 1, i >> 1 & 1, i >> 2)));
            if corners.iter().all(|value| *value >= 0.0) {
                continue;
            }
            let lower = self.nodes.lower + cell.as_vec3() * step;
            for i in 0..PARTS * PARTS * PARTS {
                let at = IVec3::new(i % PARTS, i / PARTS % PARTS, i / (PARTS * PARTS));
                let place = lower + (at.as_vec3() + 0.5) * small;
                let counts = place.cmpge(low).all() && place.cmplt(high).all();
                inside += u64::from(counts && self.value(place) < 0.0);
            }
        }
        inside as f32 * small * small * small
    }

    pub fn errors(&self, scene: &Scene) -> Errors {
        let look = self.look(&scene.marks);
        let found: Vec<_> = look
            .iter()
            .zip(&scene.marks)
            .filter_map(|(look, mark)| look.map(|(away, normal)| (away, normal, mark.normal)))
            .collect();
        let count = found.len().max(1) as f32;
        let high = found.iter().map(|(away, ..)| away).sum::<f32>() / count;
        let rough = found.iter().map(|(away, ..)| (away - high) * (away - high));
        let tilt = found
            .iter()
            .map(|(_, normal, right)| angle(*normal, *right));
        Errors {
            lost: 1.0 - found.len() as f32 / look.len() as f32,
            high: high / SPACING,
            rough: (rough.sum::<f32>() / count).sqrt() / SPACING,
            tilt: (tilt.map(|angle| angle * angle).sum::<f32>() / count).sqrt(),
            volume: self.volume(scene.part) / scene.volume - 1.0,
        }
    }
}

/// In degrees.
fn angle(a: Vec3, b: Vec3) -> f32 {
    libm::atan2f(a.cross(b).length(), a.dot(b)).to_degrees()
}

/// How much a surface changes from one picture to the next: its height in spacings, and its
/// normals in degrees. Each the root of the mean square.
pub fn tremble(looks: &[Look]) -> [f32; 2] {
    let mut sums = [0.0; 2];
    let mut count = 0.0;
    for (before, after) in looks.iter().zip(&looks[1..]) {
        for (before, after) in before.iter().zip(after) {
            if let (Some(before), Some(after)) = (before, after) {
                let height = (after.0 - before.0) / SPACING;
                let turn = angle(before.1, after.1);
                sums[0] += height * height;
                sums[1] += turn * turn;
                count += 1.0;
            }
        }
    }
    sums.map(|sum| (sum / count).sqrt())
}
