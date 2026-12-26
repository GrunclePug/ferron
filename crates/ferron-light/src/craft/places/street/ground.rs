//! The road with its puddles, the pavements, and what is let into them.

use glam::{IVec2, Vec2, Vec3};

use super::{ALLEY, END, FACE, KERB, NORTH, ROAD, SHORE, SOUTH, Site, Skins};
use crate::craft::fittings::bar;
use crate::craft::kit::{Assembly, at, turned};
use crate::craft::noise::{Dice, layers};
use crate::craft::places::building::{Laid, laid};
use crate::craft::places::walk::Slope;
use crate::craft::shapes::{Hole, lathe, pierced, rounded, rounded_between};
use crate::{LightError, Mesh};

/// A hollow in the road: its middle, its size in both directions, and how deep it is.
struct Hollow {
    middle: Vec2,
    size: Vec2,
    deep: f32,
}

/// The surface of the road.
pub(super) struct Road {
    hollows: Vec<Hollow>,
    seed: u32,
}

impl Road {
    pub(super) fn new(seed: u32) -> Self {
        let mut dice = Dice::new(seed ^ 0x51);
        // Along both kerbs, where the water runs to, and some where wheels have pressed the road down.
        let mut hollows = vec![];
        let mut z = SHORE + 0.8;
        while z < SOUTH + 5.0 {
            for side in [-1.0_f32, 1.0] {
                if dice.chance(0.72) {
                    let long = dice.within(0.7, 2.3);
                    hollows.push(Hollow {
                        middle: Vec2::new(
                            side * dice.within(2.75, 3.35),
                            z + dice.within(0.0, 1.6),
                        ),
                        size: Vec2::new(dice.within(0.35, 0.8), long),
                        deep: dice.within(0.012, 0.024),
                    });
                }
            }
            if dice.chance(0.62) {
                hollows.push(Hollow {
                    middle: Vec2::new(dice.within(-2.2, 2.2), z + dice.within(0.0, 1.8)),
                    size: Vec2::new(dice.within(0.4, 1.2), dice.within(0.6, 1.9)),
                    deep: dice.within(0.014, 0.030),
                });
            }
            z += dice.within(1.9, 3.1);
        }
        Self { hollows, seed }
    }

    fn high(&self, p: Vec2) -> f32 {
        let crown = -0.150 + 0.075 * (1.0 - (p.x / ROAD) * (p.x / ROAD));
        let wave = layers(p * 0.7 + 90.0, IVec2::splat(256), 4, self.seed);
        crown + 0.0045 * wave
    }

    /// How far a point is from the middle of a hollow, where 1 is its edge. The edge isn't a clean oval.
    fn far(&self, hollow: &Hollow, p: Vec2) -> f32 {
        let d = (p - hollow.middle) / hollow.size;
        let warp = layers(p * 1.6 + 40.0, IVec2::splat(512), 4, self.seed ^ 9);
        d.length() * (1.0 + 0.55 * warp)
    }

    /// The height of the road at a place.
    pub(super) fn at(&self, p: Vec2) -> f32 {
        let mut y = self.high(p);
        for hollow in &self.hollows {
            if (p - hollow.middle).abs().cmpgt(hollow.size * 3.0).any() {
                continue;
            }
            let far = self.far(hollow, p);
            y -= hollow.deep * libm::expf(-1.4 * far * far);
        }
        y
    }

    /// The water in a hollow: a level plate that ends below the road.
    fn puddle(&self, hollow: &Hollow) -> Option<Mesh> {
        const STEP: f32 = 0.045;
        const RIM: f32 = 1.45;
        let low = hollow.middle - hollow.size * 2.2;
        let count = (hollow.size * 4.4 / STEP).ceil().as_ivec2();
        let place = |i: i32, j: i32| low + Vec2::new(i as f32, j as f32) * STEP;
        let inside = |p: Vec2| p.x.abs() < ROAD - 0.004 && self.far(hollow, p) < RIM;
        // It is full up to the lowest place of its rim, or not quite.
        let mut level = f32::INFINITY;
        for i in 0..=count.x {
            for j in 0..=count.y {
                let p = place(i, j);
                if p.x.abs() < ROAD && (self.far(hollow, p) - RIM).abs() < 0.12 {
                    level = level.min(self.at(p));
                }
            }
        }
        level -= 0.0008;
        if !level.is_finite() || level - self.at(hollow.middle) < 0.003 {
            return None;
        }
        let wet = |i: i32, j: i32| {
            i >= 0 && j >= 0 && i < count.x && j < count.y && {
                let corners = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(a, b)| place(i + a, j + b));
                corners.iter().all(|p| inside(*p))
                    && corners.iter().any(|p| self.at(*p) < level + 0.002)
            }
        };
        let mut mesh = Mesh::default();
        let mut quad = |corners: [Vec3; 4], normal: Vec3| {
            let first = mesh.points.len() as u32;
            for p in corners {
                mesh.points.push(p);
                mesh.normals.push(normal);
                mesh.places.push(Vec2::new(p.x, p.z));
            }
            mesh.faces.push([first, first + 1, first + 2]);
            mesh.faces.push([first, first + 2, first + 3]);
        };
        for i in 0..count.x {
            for j in 0..count.y {
                if !wet(i, j) {
                    continue;
                }
                let up = |i: i32, j: i32| {
                    let p = place(i, j);
                    Vec3::new(p.x, level, p.y)
                };
                let down = |i: i32, j: i32| up(i, j) - Vec3::Y * 0.03;
                let (a, b, c, d) = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j));
                quad([a, b, c, d].map(|(i, j)| up(i, j)), Vec3::Y);
                quad([d, c, b, a].map(|(i, j)| down(i, j)), -Vec3::Y);
                for (next, p, q, out) in [
                    ((i - 1, j), a, b, -Vec3::X),
                    ((i + 1, j), c, d, Vec3::X),
                    ((i, j - 1), d, a, -Vec3::Z),
                    ((i, j + 1), b, c, Vec3::Z),
                ] {
                    if !wet(next.0, next.1) {
                        quad(
                            [up(q.0, q.1), up(p.0, p.1), down(p.0, p.1), down(q.0, q.1)],
                            out,
                        );
                    }
                }
            }
        }
        (!mesh.faces.is_empty()).then_some(mesh)
    }

    /// A slab that follows the road between two corners, `over` metres above it and `thick` down from
    /// there.
    fn slab(&self, low: Vec2, high: Vec2, step: f32, over: f32, thick: f32) -> Mesh {
        let count = ((high - low) / step)
            .ceil()
            .as_uvec2()
            .max(glam::UVec2::ONE);
        let size = high - low;
        crate::craft::shapes::thick_sheet([count.x, count.y], size, thick, |q| {
            let p = Vec2::new(low.x + size.x * q.x, high.y - size.y * q.y);
            Vec3::new(p.x, self.at(p) + over, p.y)
        })
    }

    /// The road itself: fine above, and flat below.
    fn mesh(&self) -> Mesh {
        const STEP: f32 = 0.075;
        let (low, high) = (
            Vec2::new(-ROAD - 0.02, SHORE - 0.02),
            Vec2::new(ROAD + 0.02, END),
        );
        let size = high - low;
        let count = (size / STEP).ceil().as_uvec2();
        let mut mesh = Mesh::default();
        let point = |i: u32, j: u32| {
            low + size * Vec2::new(i as f32 / count.x as f32, j as f32 / count.y as f32)
        };
        for j in 0..=count.y {
            for i in 0..=count.x {
                let p = point(i, j);
                let slope = Vec2::new(
                    self.at(p + Vec2::X * 0.02) - self.at(p - Vec2::X * 0.02),
                    self.at(p + Vec2::Y * 0.02) - self.at(p - Vec2::Y * 0.02),
                ) / 0.04;
                mesh.points.push(Vec3::new(p.x, self.at(p), p.y));
                mesh.normals
                    .push(Vec3::new(-slope.x, 1.0, -slope.y).normalize());
                mesh.places.push(p);
            }
        }
        let number = |i: u32, j: u32| j * (count.x + 1) + i;
        for j in 0..count.y {
            for i in 0..count.x {
                let (a, b, c, d) = (
                    number(i, j),
                    number(i, j + 1),
                    number(i + 1, j + 1),
                    number(i + 1, j),
                );
                mesh.faces.extend([[a, b, c], [a, c, d]]);
            }
        }
        // Around it, and below.
        let mut rim: Vec<Vec3> = vec![];
        rim.extend((0..count.y).map(|j| mesh.points[number(0, j) as usize]));
        rim.extend((0..count.x).map(|i| mesh.points[number(i, count.y) as usize]));
        rim.extend(
            (1..=count.y)
                .rev()
                .map(|j| mesh.points[number(count.x, j) as usize]),
        );
        rim.extend(
            (1..=count.x)
                .rev()
                .map(|i| mesh.points[number(i, 0) as usize]),
        );
        let deep = -0.42;
        let middle = (low + high) / 2.0;
        for i in 0..rim.len() {
            let (p, q) = (rim[i], rim[(i + 1) % rim.len()]);
            let (r, s) = (q.with_y(deep), p.with_y(deep));
            let side = (s - p).cross(q - p).normalize_or(Vec3::X);
            let mut flat = |corners: &[Vec3], normal: Vec3| {
                let first = mesh.points.len() as u32;
                for p in corners {
                    mesh.points.push(*p);
                    mesh.normals.push(normal);
                    mesh.places.push(Vec2::new(p.x, p.z));
                }
                for i in 2..corners.len() as u32 {
                    mesh.faces.push([first, first + i - 1, first + i]);
                }
            };
            flat(&[p, s, r, q], side);
            flat(&[s, Vec3::new(middle.x, deep, middle.y), r], -Vec3::Y);
        }
        mesh
    }
}

/// Lean each slab by a hair, as they do after some years.
fn worn(meshes: Vec<Mesh>, dice: &mut Dice) -> Vec<Mesh> {
    meshes
        .into_iter()
        .map(|mesh| {
            let middle = mesh.points.iter().sum::<Vec3>() / mesh.points.len() as f32;
            let lean = glam::Quat::from_rotation_x(dice.about(0.004))
                * glam::Quat::from_rotation_z(dice.about(0.004));
            let place = at(middle.x, middle.y + dice.about(0.0012), middle.z)
                * glam::Affine3A::from_quat(lean)
                * at(-middle.x, -middle.y, -middle.z);
            mesh.placed(place)
        })
        .collect()
}

/// A lid of cast iron with a pattern, 64 cm wide.
fn manhole() -> Mesh {
    let mut line = vec![
        Vec2::new(0.0, -0.03),
        Vec2::new(0.32, -0.03),
        Vec2::new(0.32, 0.0),
    ];
    let mut r = 0.30;
    while r > 0.05 {
        line.extend([
            Vec2::new(r, 0.0),
            Vec2::new(r - 0.006, -0.005),
            Vec2::new(r - 0.018, -0.005),
            Vec2::new(r - 0.024, 0.0),
        ]);
        r -= 0.048;
    }
    line.push(Vec2::ZERO);
    lathe(&line, 48, 0.4)
}

/// A grate at the kerb, 50 x 35 cm.
fn drain() -> Mesh {
    let holes: Vec<Hole> = (0..9)
        .map(|i| Hole::flat(0.045 + 0.047 * i as f32, 0.04, 0.028, 0.27))
        .collect();
    pierced(Vec2::new(0.50, 0.35), 0.03, &holes).placed(glam::Affine3A::from_rotation_x(
        -std::f32::consts::FRAC_PI_2,
    ))
}

pub(super) fn ground(site: &mut Site, s: &Skins, seed: u32) -> Result<Road, LightError> {
    let road = Road::new(seed);
    let mut dice = Dice::new(seed ^ 0x77);
    let here = at(0.0, 0.0, 0.0);
    site.kit.set(s.asphalt, road.mesh(), here)?;
    let puddles: Vec<Mesh> = road
        .hollows
        .iter()
        .filter_map(|hollow| road.puddle(hollow))
        .collect();
    for puddle in puddles {
        site.kit.set(s.puddle, puddle, here)?;
    }
    // Where somebody has mended it.
    for (x, z, wide, long) in [
        (-1.4, 6.2, 1.3, 2.6),
        (0.9, -6.0, 0.9, 3.4),
        (1.9, 13.6, 1.5, 1.2),
    ] {
        let (a, b) = (Vec2::new(x, z), Vec2::new(x + wide, z + long));
        site.kit
            .set(s.tar, road.slab(a, b, 0.15, 0.004, 0.03), here)?;
    }
    // Lines: a crossing, and dashes in the middle.
    let mut lines = Assembly::new();
    for i in 0..7 {
        let x = -3.0 + 0.93 * i as f32;
        let (a, b) = (Vec2::new(x, -15.6), Vec2::new(x + 0.46, -12.8));
        lines.add(s.line, road.slab(a, b, 0.12, 0.0025, 0.02));
    }
    let mut z = -11.2;
    while z < SOUTH + 4.0 {
        let (a, b) = (Vec2::new(-0.055, z), Vec2::new(0.055, z + 1.4));
        lines.add(s.line, road.slab(a, b, 0.055, 0.0025, 0.02));
        z += 3.4;
    }
    site.kit.build(lines, here)?;
    let lid = manhole();
    let grate = drain();
    let mut iron = Assembly::new();
    let mut lids = vec![];
    for (x, z) in [(-0.9, 3.1), (1.1, -9.4), (0.7, 17.8)] {
        let y = road.at(Vec2::new(x, z));
        lids.push(turned(x, y + 0.003, z, dice.unit() * 90.0));
    }
    iron.copies(s.cast, lid, lids);
    let mut grates = vec![];
    for (side, z) in [(-1.0, -7.2), (1.0, -1.0), (-1.0, 9.0), (1.0, 14.6)] {
        let (x, z): (f32, f32) = (side * 3.30, z);
        let lean = glam::Affine3A::from_rotation_z(-side * 0.04);
        let y = road.at(Vec2::new(x, z)) + 0.006;
        grates.push(at(x, y, z) * lean * turned(-0.175, 0.0, -0.25, -90.0));
    }
    iron.copies(s.cast, grate, grates);
    site.kit.build(iron, here)?;
    // Kerbs of granite.
    let stones: Vec<Mesh> = (0..5)
        .map(|_| {
            rounded(Vec3::new(KERB, 0.34, 0.992), 0.012)
                .shifted(Vec2::new(dice.unit() * 2.0, dice.unit() * 2.0))
        })
        .collect();
    let mut places: Vec<Vec<glam::Affine3A>> = vec![vec![]; stones.len()];
    let mut z = SHORE + 0.5;
    while z < END {
        for side in [-1.0_f32, 1.0] {
            let place = turned(
                side * (ROAD + KERB / 2.0) + dice.about(0.003),
                -0.1705 + dice.about(0.0015),
                z,
                if dice.chance(0.5) { 0.0 } else { 180.0 },
            );
            places[dice.below(stones.len())].push(place);
        }
        z += 1.0;
    }
    let mut x = -ROAD - KERB + 0.5;
    while x < ROAD + KERB {
        let place = turned(x, -0.1705 + dice.about(0.0015), SHORE - KERB / 2.0, 90.0);
        places[dice.below(stones.len())].push(place);
        x += 1.0;
    }
    let mut kerbs = Assembly::new();
    for (stone, places) in stones.into_iter().zip(places) {
        kerbs.copies(s.granite, stone, places);
    }
    site.kit.build(kerbs, here)?;
    // Slabs of the pavements, on sand.
    let edge = ROAD + KERB + 0.004;
    let mut slabs = Assembly::new();
    let mut bed = Assembly::new();
    for (i, (a, b)) in [
        (Vec2::new(-FACE, SHORE), Vec2::new(-edge, SOUTH + 8.0)),
        (Vec2::new(edge, SHORE), Vec2::new(FACE, SOUTH + 8.0)),
        (
            Vec2::new(-FACE, NORTH),
            Vec2::new(FACE, SHORE - KERB - 0.004),
        ),
        (
            Vec2::new(-FACE, SHORE - KERB - 0.004),
            Vec2::new(-edge, SHORE),
        ),
        (
            Vec2::new(edge, SHORE - KERB - 0.004),
            Vec2::new(FACE, SHORE),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let [first, _] = laid(a, b, 0.0, 0.07, Laid::Slabs(0.44), seed ^ (0x90 + i as u32));
        for mesh in worn(first, &mut dice) {
            slabs.add(s.slab, mesh);
        }
        bed.add(
            s.sand,
            rounded_between(
                Vec3::new(a.x + 0.001, -0.36, a.y + 0.001),
                Vec3::new(b.x - 0.001, -0.014, b.y - 0.001),
                0.002,
            ),
        );
    }
    site.kit.build(slabs, here)?;
    site.kit.build(bed, here)?;
    // The alley: old asphalt with a gutter in the middle.
    let [z0, z1] = ALLEY;
    let deep = -FACE - 11.0;
    let [stones, _] = laid(
        Vec2::new(deep, z0),
        Vec2::new(-FACE, z1),
        -0.006,
        0.08,
        Laid::Slabs(0.22),
        seed ^ 0xa1,
    );
    let mut alley = Assembly::new();
    for mesh in worn(stones, &mut dice) {
        alley.add(s.cobble, mesh);
    }
    alley.add(
        s.sand,
        rounded_between(
            Vec3::new(deep, -0.36, z0 - 0.15),
            Vec3::new(-FACE - 0.001, -0.022, z1 + 0.15),
            0.002,
        ),
    );
    site.kit.build(alley, here)?;
    // For people.
    site.solid(
        Vec3::new(-FACE - 8.0, -0.5, NORTH - 8.0),
        Vec3::new(-ROAD, 0.0, END + 1.0),
    );
    site.solid(
        Vec3::new(ROAD, -0.5, NORTH - 8.0),
        Vec3::new(FACE + 8.0, 0.0, END + 1.0),
    );
    site.solid(
        Vec3::new(-ROAD, -0.5, NORTH - 8.0),
        Vec3::new(ROAD, 0.0, SHORE),
    );
    site.solid(Vec3::new(deep, -0.5, z0), Vec3::new(-FACE - 7.9, 0.0, z1));
    for side in [-1.0_f32, 1.0] {
        let (a, b) = (0.0_f32.min(side * ROAD), 0.0_f32.max(side * ROAD));
        site.walk.slopes.push(Slope {
            low: Vec2::new(a, SHORE),
            high: Vec2::new(b, END),
            heights: if side < 0.0 {
                [-0.15, -0.085]
            } else {
                [-0.085, -0.15]
            },
            along_x: true,
        });
    }
    Ok(road)
}

/// A gate or a railing of iron bars from one point to another.
pub(super) fn bars(from: Vec3, to: Vec3, high: f32, step: f32) -> Vec<Mesh> {
    let long = from.distance(to);
    let count = (long / step) as u32;
    let mut all = vec![];
    for y in [0.12, high - 0.10] {
        all.push(bar(
            from + Vec3::Y * y,
            to + Vec3::Y * y,
            0.035,
            0.012,
            0.002,
        ));
    }
    for i in 0..=count {
        let p = from.lerp(to, i as f32 / count as f32);
        let tip = crate::craft::shapes::tube(
            &[
                p + Vec3::Y * 0.03,
                p + Vec3::Y * (high - 0.05),
                p + Vec3::Y * high,
            ],
            |t| if t > 0.99 { 0.002 } else { 0.008 },
            8,
        );
        all.push(tip);
    }
    all
}
