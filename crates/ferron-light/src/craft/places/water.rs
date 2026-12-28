//! Water that moves in a pool.

use std::f32::consts::TAU;

use glam::{Vec2, Vec3, Vec4};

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

/// Points that are worked out at once.
const LANES: usize = 8;

/// What moves with the waves.
#[derive(Default)]
struct Points {
    at: Vec<Vec3>,
    normals: Vec<Vec3>,
    tangents: Vec<Vec4>,
}

impl Points {
    /// `along` is where the first number of the [`place`] grows.
    fn add(&mut self, at: Vec3, normal: Vec3, along: Vec3) {
        let other = if is_side(normal) { Vec3::Y } else { Vec3::Z };
        let hand = normal.cross(along).dot(other).signum();
        self.at.push(at);
        self.normals.push(normal);
        self.tangents.push(along.extend(hand));
    }
}

fn is_side(normal: Vec3) -> bool {
    normal.y == 0.0
}

/// Where a point is on the material, in metres.
fn place(at: Vec3, normal: Vec3) -> Vec2 {
    if is_side(normal) {
        Vec2::new(at.x + at.z, at.y)
    } else {
        Vec2::new(at.x, at.z)
    }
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

    /// The same as [`height`](Self::height) for a row of points, `up` first and then the slopes. From one point to
    /// the next, each wave turns by the same angle, so only the first ones need a sine. The processor takes
    /// eight points at once.
    fn row(&self, z: f32, seconds: f32, row: &mut [[[f32; LANES]; 3]]) {
        row.fill([[0.0; LANES]; 3]);
        let step = (self.high.x - self.low.x) / self.counts[0] as f32;
        let start = Vec2::new(self.low.x, z);
        for wave in &self.waves {
            let turned = |by: f32| {
                let (sin, cos) = libm::sincosf(by);
                Vec2::new(cos, sin)
            };
            let turn = turned(wave.way.x * step);
            let mut now = turned(wave.way.dot(start) - wave.speed * seconds + wave.phase);
            let (mut cos, mut sin) = ([0.0; LANES], [0.0; LANES]);
            for i in 0..LANES {
                (cos[i], sin[i]) = (now.x * wave.high, now.y * wave.high);
                now = turn.rotate(now);
            }
            let far = turned(wave.way.x * step * LANES as f32);
            for [up, east, south] in row.iter_mut() {
                for i in 0..LANES {
                    up[i] += sin[i];
                    east[i] += wave.way.x * cos[i];
                    south[i] += wave.way.y * cos[i];
                    let next = cos[i] * far.x - sin[i] * far.y;
                    sin[i] = sin[i] * far.x + cos[i] * far.y;
                    cos[i] = next;
                }
            }
        }
    }

    /// Bring the water in a world to where it is after so many seconds.
    ///
    /// # Errors
    ///
    /// If the world has another shape in its place.
    pub fn flow(&self, world: &mut World, seconds: f32) -> Result<(), LightError> {
        let points = self.points(seconds);
        world.bend(self.mesh, &points.at, &points.normals, &points.tangents)
    }

    /// Where the points of the shape are after so many seconds: the top row by row, the sides, and the ground.
    fn points(&self, seconds: f32) -> Points {
        let [wide, deep] = self.counts.map(|count| count as usize);
        let (low, high) = (self.low, self.high);
        let mut points = Points::default();
        let x_of = |i: usize| low.x + i as f32 / wide as f32 * (high.x - low.x);
        let z_of = |j: usize| low.z + j as f32 / deep as f32 * (high.z - low.z);
        let mut row = vec![[[0.0; LANES]; 3]; (wide + 1).div_ceil(LANES)];
        for j in 0..=deep {
            let z = z_of(j);
            self.row(z, seconds, &mut row);
            for i in 0..=wide {
                let [up, east, south] = row[i / LANES].map(|lanes| lanes[i % LANES]);
                let normal = Vec3::new(-east, 1.0, -south).normalize();
                let along = Vec3::new(1.0, east, 0.0).normalize();
                points.add(Vec3::new(x_of(i), high.y + up, z), normal, along);
            }
        }
        for (normal, edge) in self.edges() {
            // Along `x + z`, as the places on its material.
            let along = Vec3::new(normal.z.abs(), 0.0, normal.x.abs());
            for i in edge {
                let top = points.at[i as usize];
                points.add(top, normal, along);
                points.add(Vec3::new(top.x, low.y, top.z), normal, along);
            }
        }
        let middle = Vec3::new((low.x + high.x) / 2.0, low.y, (low.z + high.z) / 2.0);
        points.add(middle, Vec3::NEG_Y, Vec3::X);
        for i in self.ring() {
            let (i, j) = (i as usize % (wide + 1), i as usize / (wide + 1));
            points.add(Vec3::new(x_of(i), low.y, z_of(j)), Vec3::NEG_Y, Vec3::X);
        }
        points
    }

    /// The points of the top at each side, and which way the side looks.
    fn edges(&self) -> [(Vec3, Vec<u32>); 4] {
        let [wide, deep] = self.counts;
        let row = wide + 1;
        [
            (Vec3::Z, (0..=wide).map(|i| deep * row + i).collect()),
            (Vec3::X, (0..=deep).rev().map(|j| j * row + wide).collect()),
            (Vec3::NEG_Z, (0..=wide).rev().collect()),
            (Vec3::NEG_X, (0..=deep).map(|j| j * row).collect()),
        ]
    }

    /// The points of the top around it, each once.
    fn ring(&self) -> impl Iterator<Item = u32> {
        self.edges().into_iter().flat_map(|(_, mut edge)| {
            edge.pop();
            edge
        })
    }

    /// The whole body of water after so many seconds. It is closed.
    pub fn shape(&self, seconds: f32) -> Mesh {
        let [wide, deep] = self.counts;
        let Points {
            at,
            normals,
            tangents,
        } = self.points(seconds);
        let places = at.iter().zip(&normals).map(|(at, n)| place(*at, *n));
        let mut mesh = Mesh {
            places: places.collect(),
            points: at,
            normals,
            tangents,
            ..Mesh::default()
        };
        let row = wide + 1;
        for j in 0..deep {
            for i in 0..wide {
                let a = j * row + i;
                mesh.faces.push([a, a + row, a + row + 1]);
                mesh.faces.push([a, a + row + 1, a + 1]);
            }
        }
        // The sides, below each point of the edge.
        let mut first = row * (deep + 1);
        for (_, edge) in self.edges() {
            let count = edge.len() as u32;
            for k in 0..count - 1 {
                let a = first + 2 * k;
                mesh.faces.push([a, a + 1, a + 3]);
                mesh.faces.push([a, a + 3, a + 2]);
            }
            first += 2 * count;
        }
        // The ground: a fan from its middle.
        let count = self.ring().count() as u32;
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
        // The same height for one point as for a whole row.
        for (point, normal) in later.points.iter().zip(&later.normals) {
            let (up, slope) = water.height(Vec2::new(point.x, point.z), 1.7);
            if normal.y > 0.0 {
                let want = Vec3::new(-slope.x, 1.0, -slope.y).normalize();
                assert!((point.y - (-0.1 + up)).abs() < 1e-5, "{point}");
                assert!(normal.abs_diff_eq(want, 1e-4), "{normal} {want}");
            }
        }
        // And the directions that follow from the triangles.
        let mut plain = later.clone();
        plain.tangents.clear();
        let plain = plain.complete().expect("the shape is whole");
        for (own, want) in later.tangents.iter().zip(&plain.tangents) {
            assert_eq!(own.w, want.w);
            assert!(own.truncate().dot(want.truncate()) > 0.999, "{own} {want}");
        }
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
