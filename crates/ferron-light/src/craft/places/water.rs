//! Water that moves in a pool.

use std::f32::consts::TAU;

use glam::{Vec2, Vec3};

use crate::craft::noise::Dice;
use crate::{LightError, Mesh, MeshId, ThingId, World};

/// A body of water with waves on it. It has the same triangles at every time, so that only its points
/// have to be sent to the graphics card.
///
/// The waves are a sum of sines that run in all directions, each as fast as gravity makes waves of its
/// length in deep water: the square of the frequency is `g k` (Lamb 1932, chapter 9). Short ones also feel
/// the skin of the water, which adds `σ k³ / ρ`.
#[derive(Clone, Debug)]
pub struct Water {
    /// Its shape in the world.
    pub mesh: MeshId,
    /// The thing that has it.
    pub thing: ThingId,
    pub(super) low: Vec3,
    pub(super) high: Vec3,
    counts: [u32; 2],
    waves: Vec<Wave>,
}

#[derive(Clone, Copy, Debug)]
struct Wave {
    way: Vec2,
    high: f32,
    speed: f32,
    phase: f32,
}

impl Water {
    /// Between two corners, with squares of `step` metres. `slope` is how steep the waves are on
    /// average: 0.05 for a light wind.
    pub(super) fn new(low: Vec3, high: Vec3, step: f32, slope: f32, seed: u32) -> Self {
        const COUNT: usize = 28;
        let mut dice = Dice::new(seed);
        let waves = (0..COUNT)
            .map(|i| {
                // From 1.6 m down to 14 cm.
                let long = 1.6 * libm::powf(0.0875, (i as f32 + dice.unit()) / COUNT as f32);
                let k = TAU / long;
                let turn = 0.6 + dice.about(1.0) * dice.about(1.0) * 3.0;
                let (sin, cos) = libm::sincosf(turn);
                Wave {
                    way: Vec2::new(cos, sin) * k,
                    // Each has the same part of the slope.
                    high: slope * libm::sqrtf(2.0 / COUNT as f32) / k,
                    speed: libm::sqrtf(9.81 * k + 7.3e-5 * k * k * k),
                    phase: dice.unit() * TAU,
                }
            })
            .collect();
        let counts = [high.x - low.x, high.z - low.z].map(|size| libm::roundf(size / step) as u32);
        Self {
            mesh: MeshId(0),
            thing: ThingId(0),
            low,
            high,
            counts,
            waves,
        }
    }

    /// Its lowest corner, and the one across from it, which is as high as the water at rest.
    pub fn corners(&self) -> [Vec3; 2] {
        [self.low, self.high]
    }

    /// How much higher the water is at a place after so many seconds, and its slope along `x` and `z`.
    pub fn height(&self, at: Vec2, seconds: f32) -> (f32, Vec2) {
        self.waves
            .iter()
            .fold((0.0, Vec2::ZERO), |(sum, slope), wave| {
                let (sin, cos) =
                    libm::sincosf(wave.way.dot(at) - wave.speed * seconds + wave.phase);
                (sum + wave.high * sin, slope + wave.way * (wave.high * cos))
            })
    }

    /// The same as [`height`](Self::height) for all points of the shape, row by row. From one point to the next, each wave
    /// turns by the same angle, so only the first ones need a sine.
    fn surface(&self, seconds: f32) -> (Vec<f32>, Vec<Vec2>) {
        let [wide, deep] = self.counts;
        let row = wide as usize + 1;
        let mut ups = vec![0.0; row * (deep as usize + 1)];
        let mut slopes = vec![Vec2::ZERO; ups.len()];
        let step = Vec2::new(
            (self.high.x - self.low.x) / wide as f32,
            (self.high.z - self.low.z) / deep as f32,
        );
        for wave in &self.waves {
            let (sin, cos) = libm::sincosf(wave.way.x * step.x);
            let turn = Vec2::new(cos, sin);
            let rows = ups.chunks_exact_mut(row).zip(slopes.chunks_exact_mut(row));
            for (j, (ups, slopes)) in rows.enumerate() {
                let at = Vec2::new(self.low.x, self.low.z + j as f32 * step.y);
                let angle = wave.way.dot(at) - wave.speed * seconds + wave.phase;
                let (sin, cos) = libm::sincosf(angle);
                let mut now = Vec2::new(cos, sin) * wave.high;
                for (up, slope) in ups.iter_mut().zip(slopes) {
                    *up += now.y;
                    *slope += wave.way * now.x;
                    now = turn.rotate(now);
                }
            }
        }
        (ups, slopes)
    }

    /// Bring the water in a world to where it is after so many seconds.
    ///
    /// # Errors
    ///
    /// If the world has another shape in its place.
    pub fn flow(&self, world: &mut World, seconds: f32) -> Result<(), LightError> {
        let shape = self.shape(seconds);
        world.bend(self.mesh, &shape.points, &shape.normals, &[])
    }

    /// The whole body of water after so many seconds. It is closed.
    pub fn shape(&self, seconds: f32) -> Mesh {
        let [wide, deep] = self.counts;
        let mut mesh = Mesh::default();
        let (low, high) = (self.low, self.high);
        let size = Vec2::new(high.x - low.x, high.z - low.z);
        let (ups, slopes) = self.surface(seconds);
        for j in 0..=deep {
            for i in 0..=wide {
                let part = Vec2::new(i as f32 / wide as f32, j as f32 / deep as f32);
                let at = Vec2::new(low.x, low.z) + part * size;
                let number = (j * (wide + 1) + i) as usize;
                let slope = slopes[number];
                mesh.points
                    .push(Vec3::new(at.x, high.y + ups[number], at.y));
                mesh.normals
                    .push(Vec3::new(-slope.x, 1.0, -slope.y).normalize());
                mesh.places.push(at);
            }
        }
        let row = wide + 1;
        for j in 0..deep {
            for i in 0..wide {
                let a = j * row + i;
                mesh.faces.push([a, a + row, a + row + 1]);
                mesh.faces.push([a, a + row + 1, a + 1]);
            }
        }
        // The sides, below each point of the edge.
        let edges: [(Vec3, Vec<u32>); 4] = [
            (Vec3::Z, (0..=wide).map(|i| deep * row + i).collect()),
            (Vec3::X, (0..=deep).rev().map(|j| j * row + wide).collect()),
            (Vec3::NEG_Z, (0..=wide).rev().collect()),
            (Vec3::NEG_X, (0..=deep).map(|j| j * row).collect()),
        ];
        for (normal, edge) in &edges {
            let first = mesh.points.len() as u32;
            for i in edge {
                let top = mesh.points[*i as usize];
                for point in [top, Vec3::new(top.x, low.y, top.z)] {
                    mesh.points.push(point);
                    mesh.normals.push(*normal);
                    mesh.places.push(Vec2::new(point.x + point.z, point.y));
                }
            }
            for k in 0..edge.len() as u32 - 1 {
                let a = first + 2 * k;
                mesh.faces.push([a, a + 1, a + 3]);
                mesh.faces.push([a, a + 3, a + 2]);
            }
        }
        // The ground: a fan from its middle.
        let ring: Vec<u32> = edges
            .iter()
            .flat_map(|(_, edge)| edge[..edge.len() - 1].to_vec())
            .collect();
        let first = mesh.points.len() as u32;
        let middle = Vec3::new((low.x + high.x) / 2.0, low.y, (low.z + high.z) / 2.0);
        let mut flat = |point: Vec3| {
            mesh.points.push(point);
            mesh.normals.push(Vec3::NEG_Y);
            mesh.places.push(Vec2::new(point.x, point.z));
        };
        flat(middle);
        let round: Vec<Vec3> = ring
            .iter()
            .map(|i| i % row)
            .zip(ring.iter().map(|i| i / row))
            .map(|(i, j)| {
                Vec3::new(
                    low.x + i as f32 / wide as f32 * (high.x - low.x),
                    low.y,
                    low.z + j as f32 / deep as f32 * (high.z - low.z),
                )
            })
            .collect();
        for point in round {
            flat(point);
        }
        let count = ring.len() as u32;
        for k in 0..count {
            mesh.faces
                .push([first, first + 1 + (k + 1) % count, first + 1 + k]);
        }
        mesh
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::craft::check::faults;

    #[test]
    fn water_is_closed_and_keeps_its_triangles() {
        let water = Water::new(
            Vec3::new(-2.0, -1.2, 7.0),
            Vec3::new(2.0, -0.1, 9.0),
            0.05,
            0.06,
            3,
        );
        let (now, later) = (water.shape(0.0), water.shape(1.7));
        assert_eq!(faults(&now), Vec::<String>::new());
        assert_eq!(faults(&later), Vec::<String>::new());
        assert_eq!(now.faces, later.faces);
        assert_ne!(now.points, later.points);
        // As steep as asked, on average.
        let mean = (0..4000)
            .map(|i| {
                water
                    .height(Vec2::new(i as f32 * 0.037, i as f32 * 0.011), 3.0)
                    .1
                    .length_squared()
            })
            .sum::<f32>()
            / 4000.0;
        let slope = libm::sqrtf(mean);
        assert!((slope - 0.06).abs() < 0.012, "{slope}");
    }
}
