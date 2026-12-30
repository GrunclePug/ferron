//! Plants. Their leaves are thin sheets that let light through, with pictures from
//! [`crate::craft::foliage`]. They stand on the ground at the origin.

use std::f32::consts::{PI, TAU};

use glam::{Affine3A, Quat, Vec2, Vec3};

use crate::Mesh;
use crate::craft::Skin;
use crate::craft::kit::Assembly;
use crate::craft::noise::Dice;
use crate::craft::shapes::{curve, lathe, shell, tube};

/// A leaf that is being made: from its stem at `from` it grows along `along`, with its upper side
/// towards `up`.
#[derive(Clone, Copy, Debug)]
struct Leaf {
    from: Vec3,
    along: Vec3,
    up: Vec3,
    long: f32,
    wide: f32,
    /// How far it hangs down at its tip, in parts of its length.
    hang: f32,
    /// Which of the 16 fields of the picture it shows.
    field: usize,
    /// Pieces along it.
    steps: u32,
    /// Where it is widest, from 0 at its stem to 1.
    belly: f32,
}

impl Leaf {
    /// Add it to a mesh: two rows of triangles that are folded a bit along the middle.
    fn grow(&self, mesh: &mut Mesh) {
        let along = self.along.normalize_or(Vec3::Y);
        let right = along
            .cross(self.up)
            .try_normalize()
            .unwrap_or_else(|| along.any_orthonormal_vector());
        let up = right.cross(along);
        let corner = Vec2::new((self.field % 4) as f32, (self.field / 4 % 4) as f32) * 0.25;
        let first = mesh.points.len() as u32;
        let half = |t: f32| {
            // An oval with a tip.
            let s = if t < self.belly {
                t / self.belly * 0.5
            } else {
                0.5 + 0.5 * (t - self.belly) / (1.0 - self.belly)
            };
            0.5 * self.wide * libm::powf(libm::sinf(PI * s).max(0.0), 0.8)
        };
        // Leaves that stand or hang straight don't bend.
        let hang = self.hang * (1.0 - along.y * along.y);
        let at = |t: f32, side: f32| {
            let drop = hang * t * t;
            let middle = self.from + along * (self.long * (t - 0.3 * hang * t * t * t))
                - Vec3::Y * (drop * self.long);
            let w = half(t);
            middle + right * (side * w) + up * (0.22 * w * side.abs())
        };
        for i in 0..=self.steps {
            let t = i as f32 / self.steps as f32;
            for side in [-1.0, 0.0, 1.0] {
                let e = 0.02;
                let x = at(t, side + e) - at(t, side - e);
                let y = at((t + e).min(1.0), side * 0.5) - at((t - e).max(0.0), side * 0.5);
                let tip = half(t) < 1e-5;
                let normal = if tip { right } else { x }.cross(y).normalize_or(up);
                mesh.points.push(at(t, side));
                mesh.normals.push(normal);
                mesh.places
                    .push(corner + 0.25 * Vec2::new(0.5 + 0.48 * side, 0.99 - 0.98 * t));
            }
        }
        for i in 0..self.steps {
            for side in 0..2 {
                let a = first + 3 * i + side;
                for face in [[a, a + 1, a + 4], [a, a + 4, a + 3]] {
                    let [p, q, r] = face.map(|i| mesh.points[i as usize]);
                    if (q - p).cross(r - p).length() > 1e-10 {
                        mesh.faces.push(face);
                    }
                }
            }
        }
    }
}

/// How a [`tree`] grows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Growth {
    /// Height in metres.
    pub high: f32,
    /// How wide its crown is.
    pub wide: f32,
    /// Where the crown begins.
    pub bare: f32,
    /// Radius of the trunk at the ground.
    pub trunk: f32,
    /// How many leaves.
    pub leaves: u32,
    /// Length of a leaf in metres.
    pub leaf: f32,
}

/// A tree with leaves: a trunk whose limbs divide three times, with leaves on all twigs. The first mesh
/// is its wood, which is closed, and the second one its leaves, which are sheets.
pub fn tree(growth: &Growth, seed: u32) -> (Mesh, Mesh) {
    let mut dice = Dice::new(seed);
    let mut wood = vec![];
    let mut twigs: Vec<(Vec3, Vec3)> = vec![];
    let (high, bare) = (growth.high, growth.bare);
    let lean = Vec3::new(dice.about(0.05), 0.0, dice.about(0.05)) * high;
    let trunk: Vec<Vec3> = curve(
        &[
            Vec3::ZERO,
            Vec3::new(dice.about(0.04), bare * 0.6, dice.about(0.04)),
            Vec3::new(lean.x * 0.5, bare + 0.3 * (high - bare), lean.z * 0.5),
            Vec3::new(lean.x, high * 0.88, lean.z),
        ],
        7,
    );
    let thick = |t: f32| {
        growth.trunk
            * (0.12 + 0.88 * libm::powf(1.0 - t, 0.9))
            * (1.0 + 0.5 * libm::expf(-t * 40.0))
    };
    wood.push(tube(&trunk, thick, 14).at(0.0, -0.05, 0.0));
    let on_trunk = |y: f32| {
        let i = trunk
            .iter()
            .position(|p| p.y >= y)
            .unwrap_or(trunk.len() - 1)
            .max(1);
        let (a, b) = (trunk[i - 1], trunk[i]);
        a.lerp(b, ((y - a.y) / (b.y - a.y)).clamp(0.0, 1.0))
    };
    // The crown is an egg. Limbs go to points on it.
    let middle = Vec3::new(lean.x * 0.6, bare + (high - bare) * 0.48, lean.z * 0.6);
    let half = Vec3::new(growth.wide / 2.0, (high - bare) * 0.56, growth.wide / 2.0);
    let limbs = 19;
    let mut turn = dice.unit() * TAU;
    for i in 0..limbs {
        let t = (i as f32 + dice.unit() * 0.8) / limbs as f32;
        turn += 2.4 + dice.about(0.35);
        let rise = -0.75 + 1.65 * t;
        let flat = libm::sqrtf((1.0 - rise * rise * 0.95).max(0.05));
        let (sin, cos) = libm::sincosf(turn);
        let to = middle + half * Vec3::new(sin * flat, rise, cos * flat) * dice.within(0.72, 0.94);
        let from = on_trunk(bare + (high * 0.84 - bare) * (0.02 + 0.92 * t));
        let long = from.distance(to);
        let sag = Vec3::new(0.0, 0.10 * long * (0.4 + dice.unit()), 0.0);
        let limb = curve(
            &[
                from,
                from.lerp(to, 0.35) + sag * 0.6 + jitter(&mut dice, long * 0.05),
                from.lerp(to, 0.7) + sag + jitter(&mut dice, long * 0.06),
                to,
            ],
            4,
        );
        let base = (growth.trunk * 0.46 * (1.0 - 0.6 * t)).max(0.012);
        wood.push(tube(&limb, |t| base * (1.0 - 0.85 * t), 8));
        let count = 9 + dice.below(4);
        for k in 0..count {
            let part = 0.28 + 0.72 * (k as f32 + dice.unit()) / count as f32;
            let i = ((part * (limb.len() - 1) as f32) as usize).min(limb.len() - 2);
            let start = limb[i].lerp(limb[i + 1], dice.unit());
            let along = (limb[i + 1] - limb[i]).normalize_or(Vec3::Y);
            let side =
                Quat::from_axis_angle(along, dice.unit() * TAU) * along.any_orthonormal_vector();
            let way = (along * 0.7 + side * dice.within(0.5, 1.1) + Vec3::Y * 0.25).normalize();
            let far = long * dice.within(0.26, 0.46) * (1.15 - 0.45 * part);
            let end = start + way * far;
            let bough = curve(
                &[
                    start,
                    start + way * far * 0.5 + jitter(&mut dice, far * 0.10),
                    end,
                ],
                3,
            );
            wood.push(tube(
                &bough,
                |t| (base * 0.34 * (1.0 - 0.8 * t)).max(0.0025),
                if high < 2.5 { 3 } else { 5 },
            ));
            for _ in 0..if high < 2.5 { 4 } else { 6 } + dice.below(4) {
                let j = dice.below(bough.len() - 1);
                let s = bough[j].lerp(bough[j + 1], dice.unit());
                let out = (way + jitter(&mut dice, 1.0) + Vec3::Y * 0.15).normalize_or(way);
                let e = s + out * far * dice.within(0.3, 0.7);
                wood.push(tube(&[s, e], |t| 0.0035 * (1.0 - 0.6 * t), 3));
                twigs.push((s, e));
            }
        }
    }
    let mut leaves = Mesh::default();
    let each = (growth.leaves as usize).div_ceil(twigs.len());
    for (from, to) in &twigs {
        let along = (*to - *from).normalize_or(Vec3::Y);
        for i in 0..each {
            let t = 0.15 + 0.88 * (i as f32 + dice.unit()) / each as f32;
            let turn = i as f32 * 2.4 + dice.about(0.6);
            let side = Quat::from_axis_angle(along, turn) * along.any_orthonormal_vector();
            let way = (side + along * 0.5 + Vec3::Y * dice.about(0.35)).normalize();
            let size = growth.leaf * dice.within(0.65, 1.2);
            Leaf {
                from: from.lerp(*to, t) + side * 0.004,
                along: way,
                up: Vec3::Y + jitter(&mut dice, 0.5),
                long: size,
                wide: size * 0.66,
                hang: dice.within(0.05, 0.45),
                field: dice.below(16),
                steps: 2,
                belly: 0.42,
            }
            .grow(&mut leaves);
        }
    }
    // The ridges of the bark go along the limbs.
    (Mesh::joined(wood).across_grain(), leaves)
}

fn jitter(dice: &mut Dice, most: f32) -> Vec3 {
    Vec3::new(dice.about(most), dice.about(most), dice.about(most))
}

/// A square metre of grass with so many blades, up to `high` metres high. It is a sheet.
pub fn grass(blades: u32, high: f32, seed: u32) -> Mesh {
    let mut dice = Dice::new(seed);
    let mut mesh = Mesh::default();
    let side = libm::ceilf(libm::sqrtf(blades as f32)) as u32;
    for i in 0..blades {
        let x = ((i % side) as f32 + dice.unit()) / side as f32 - 0.5;
        let z = ((i / side) as f32 + dice.unit()) / side as f32 - 0.5;
        let (sin, cos) = libm::sincosf(dice.unit() * TAU);
        let long = high * dice.within(0.55, 1.1);
        let lean = dice.within(0.1, 0.7);
        let corner = Vec2::new(dice.below(4) as f32, dice.below(4) as f32) * 0.25;
        let wide = dice.within(0.0022, 0.0042);
        let out = Vec3::new(sin, 0.0, cos);
        let right = Vec3::new(cos, 0.0, -sin) * wide / 2.0;
        let root = Vec3::new(x, -0.004, z);
        let first = mesh.points.len() as u32;
        let middle = root + (Vec3::Y * 0.6 + out * 0.22 * lean) * long;
        let tip = root + (Vec3::Y * (1.0 - 0.45 * lean) + out * 0.75 * lean) * long;
        let normal = right.cross(tip - root).normalize_or(Vec3::Y);
        for (point, u, v) in [
            (root - right, 0.30, 0.95),
            (root + right, 0.36, 0.95),
            (middle - right * 0.8, 0.30, 0.5),
            (middle + right * 0.8, 0.36, 0.5),
            (tip, 0.33, 0.1),
        ] {
            mesh.points.push(point);
            mesh.normals.push(normal);
            mesh.places.push(corner + 0.25 * Vec2::new(u, v));
        }
        for face in [[0, 1, 3], [0, 3, 2], [2, 3, 4]] {
            mesh.faces.push(face.map(|i| i + first));
        }
    }
    mesh
}

/// A piece of a hedge or a bush: leaves on the skin of a box of `size`, whose lower side stands at the
/// origin. `round` makes it an egg. The second mesh is what is dark inside of it, and is closed.
pub fn hedge(size: Vec3, round: bool, leaves: u32, leaf: f32, seed: u32) -> (Mesh, Mesh) {
    let mut dice = Dice::new(seed);
    let mut mesh = Mesh::default();
    let half = size / 2.0;
    let area = [size.y * size.z, size.x * size.z, size.x * size.y];
    let sum = 2.0 * area[0] + area[1] + 2.0 * area[2];
    for _ in 0..leaves {
        let (point, out) = if round {
            let z = dice.within(-0.75, 1.0);
            let r = libm::sqrtf(1.0 - z * z);
            let (sin, cos) = libm::sincosf(dice.unit() * TAU);
            let q = Vec3::new(r * sin, z, r * cos);
            (q * half, (q / half).normalize())
        } else {
            let mut pick = dice.unit() * sum;
            let (a, b) = (dice.about(1.0), dice.about(1.0));
            let sign = if dice.chance(0.5) { 1.0 } else { -1.0 };
            let out = if pick < 2.0 * area[0] {
                Vec3::X * sign
            } else {
                pick -= 2.0 * area[0];
                if pick < area[1] {
                    Vec3::Y
                } else {
                    Vec3::Z * sign
                }
            };
            let q = if out.x != 0.0 {
                Vec3::new(sign, a, b)
            } else if out.y != 0.0 {
                Vec3::new(a, 1.0, b)
            } else {
                Vec3::new(a, b, sign)
            };
            (q * half, out)
        };
        let deep = dice.unit() * dice.unit();
        let from = point - out * (leaf * 0.9 + 0.09 * deep);
        let way = (out * 0.8 + jitter(&mut dice, 0.9) + Vec3::Y * 0.35).normalize_or(out);
        let long = leaf * dice.within(0.7, 1.25);
        Leaf {
            from,
            along: way,
            up: Vec3::Y * 0.8 + out * 0.6 + jitter(&mut dice, 0.3),
            long,
            wide: long * 0.55,
            hang: dice.within(0.0, 0.3),
            field: dice.below(16),
            steps: 2,
            belly: 0.5,
        }
        .grow(&mut mesh);
    }
    let dark = if round {
        let mut line = crate::craft::shapes::bow(1.0, -90.0, 90.0, 10);
        line[0].x = 0.0;
        line[10].x = 0.0;
        lathe(&line, 16, 1.0).placed(Affine3A::from_scale(
            (half - leaf * 0.9 - 0.05).max(half * 0.6),
        ))
    } else {
        crate::craft::shapes::rounded(
            Vec3::new(
                size.x - 0.02,
                size.y - 2.0 * leaf - 0.12,
                size.z - 2.0 * leaf - 0.12,
            ),
            0.02,
        )
    };
    let up = Affine3A::from_translation(Vec3::Y * half.y);
    (mesh.placed(up), dark.placed(up))
}

/// Ivy on a wall at `z = 0` that faces `z`: it climbs from the origin, `size` wide and high.
pub fn ivy(size: Vec2, stems: u32, leaves: u32, seed: u32) -> (Mesh, Mesh) {
    let mut dice = Dice::new(seed);
    let mut wood = vec![];
    let mut mesh = Mesh::default();
    let each = leaves / stems;
    for i in 0..stems {
        let mut p = Vec2::new(
            ((i as f32 + dice.unit()) / stems as f32 - 0.5) * size.x * 0.6,
            0.0,
        );
        let mut way = dice.about(0.7);
        let long = size.y * dice.within(0.45, 1.0);
        let mut path = vec![Vec3::new(p.x, -0.02, 0.006)];
        while p.y < long && path.len() < 200 {
            // Away from the edges.
            let edge = p.x / (size.x / 2.0);
            way = (way + dice.about(0.40)) * 0.93 - 0.3 * edge * edge * edge;
            let (sin, cos) = libm::sincosf(way);
            p += Vec2::new(sin, cos) * 0.07;
            path.push(Vec3::new(p.x, p.y, 0.006 + 0.004 * dice.unit()));
        }
        wood.push(tube(&path, |t| 0.005 * (1.0 - 0.75 * t), 5));
        for _ in 0..each {
            let j = dice.below(path.len() - 1);
            let from = path[j].lerp(path[j + 1], dice.unit());
            let spread = Vec3::new(dice.about(0.20), dice.about(0.12), dice.within(0.010, 0.07));
            let size = dice.within(0.045, 0.09);
            Leaf {
                from: from + spread,
                along: Vec3::new(dice.about(0.9), -0.7 + dice.about(0.5), 0.25),
                up: Vec3::new(dice.about(0.3), 0.35, 1.0),
                long: size,
                wide: size * 0.95,
                hang: 0.1,
                field: dice.below(16),
                steps: 3,
                belly: 0.3,
            }
            .grow(&mut mesh);
        }
    }
    (Mesh::joined(wood), mesh)
}

/// A pot of clay with earth in it, `radius` metres wide.
pub fn flowerpot(radius: f32, high: f32, clay: Skin, earth: Skin) -> Assembly {
    let mut all = Assembly::new();
    let (r, h) = (radius, high);
    let line = [
        Vec2::ZERO,
        Vec2::new(r * 0.68, 0.0),
        Vec2::new(r * 0.70, 0.004),
        Vec2::new(r * 0.90, h * 0.80),
        Vec2::new(r * 0.985, h * 0.81),
        Vec2::new(r, h * 0.83),
        Vec2::new(r, h * 0.985),
        Vec2::new(r * 0.985, h),
    ];
    all.add(clay, shell(&line, (r * 0.09).max(0.004), 40, 0.6));
    let soil = [
        Vec2::new(0.0, h * 0.70),
        Vec2::new(r * 0.80, h * 0.70),
        Vec2::new(r * 0.86, h * 0.90),
        Vec2::new(r * 0.5, h * 0.93),
        Vec2::new(0.0, h * 0.94),
    ];
    all.add(earth, lathe(&soil, 24, 0.9));
    all
}

/// Kinds of plants for a pot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pot {
    /// Large oval leaves on a stem: a rubber plant, 1.3 m high.
    Rubber,
    /// Long leaves with many small ones that hang over: a fern.
    Fern,
    /// Stiff leaves that stand up like swords.
    Sword,
    /// Small leaves on many stems, such as basil or mint.
    Herb,
    /// A palm with fans of narrow leaves, 1.7 m high.
    Palm,
}

/// A plant for a [`flowerpot`], from the earth at the origin up. The first mesh is its stems, which are
/// closed, and the second one its leaves.
pub fn potted(kind: Pot, seed: u32) -> (Mesh, Mesh) {
    potted_beside(kind, seed, Vec3::INFINITY)
}

/// The same next to walls, which are so far away towards x and z. There, the fans of a palm grow up instead of to the side.
pub fn potted_beside(kind: Pot, seed: u32, room: Vec3) -> (Mesh, Mesh) {
    let mut dice = Dice::new(seed);
    let mut wood = vec![];
    let mut mesh = Mesh::default();
    match kind {
        Pot::Rubber => {
            for _ in 0..3 {
                let foot = Vec3::new(dice.about(0.03), -0.02, dice.about(0.03));
                let high = dice.within(0.75, 1.15);
                let top = foot + Vec3::new(dice.about(0.18), high, dice.about(0.18));
                let stem = curve(
                    &[foot, foot.lerp(top, 0.5) + jitter(&mut dice, 0.03), top],
                    6,
                );
                wood.push(tube(&stem, |t| 0.010 - 0.005 * t, 8));
                let count = (high * 15.0) as u32;
                for i in 0..count {
                    let t = 0.18 + 0.82 * i as f32 / count as f32;
                    let at = t * (stem.len() - 1) as f32;
                    let j = (at as usize).min(stem.len() - 2);
                    let p = stem[j].lerp(stem[j + 1], at - j as f32);
                    let (sin, cos) = libm::sincosf(i as f32 * 2.4 + dice.about(0.4));
                    let rise = 0.25 + 0.9 * t + dice.about(0.2);
                    let way = Vec3::new(sin, rise, cos).normalize();
                    let from = p + way * 0.045;
                    wood.push(tube(&[p, from], |_| 0.0028, 5));
                    let long = dice.within(0.17, 0.26) * (1.1 - 0.35 * t);
                    Leaf {
                        from,
                        along: way,
                        up: Vec3::Y,
                        long,
                        wide: long * 0.46,
                        hang: dice.within(0.12, 0.45),
                        field: dice.below(16),
                        steps: 9,
                        belly: 0.5,
                    }
                    .grow(&mut mesh);
                }
            }
        }
        Pot::Fern => {
            for i in 0..34 {
                let (sin, cos) = libm::sincosf(i as f32 * 2.4 + dice.about(0.3));
                let out = Vec3::new(sin, 0.0, cos);
                let long = dice.within(0.30, 0.52);
                let rise = dice.within(0.45, 1.3);
                let path: Vec<Vec3> = (0..=14)
                    .map(|k| {
                        let t = k as f32 / 14.0;
                        out * (0.02 + long * (t * 0.95))
                            + Vec3::Y * (long * (rise * t - (0.55 + 0.7 * rise) * t * t))
                    })
                    .collect();
                wood.push(tube(&path, |t| 0.0016 * (1.0 - 0.7 * t), 4));
                let field = dice.below(16);
                for k in 1..42 {
                    let t = k as f32 / 42.0;
                    let at = t * 14.0;
                    let j = (at as usize).min(13);
                    let p = path[j].lerp(path[j + 1], at - j as f32);
                    let along = (path[j + 1] - path[j]).normalize();
                    let side = along.cross(Vec3::Y).normalize();
                    let size = 0.075 * libm::sinf(PI * (0.12 + 0.86 * t));
                    for s in [-1.0, 1.0] {
                        Leaf {
                            from: p,
                            along: side * s + along * 0.35,
                            up: Vec3::Y,
                            long: size,
                            wide: 0.0115,
                            hang: 0.25,
                            field,
                            steps: 2,
                            belly: 0.3,
                        }
                        .grow(&mut mesh);
                    }
                }
            }
        }
        Pot::Sword => {
            for i in 0..17 {
                let (sin, cos) = libm::sincosf(i as f32 * 2.4);
                let r = 0.018 * libm::sqrtf(i as f32);
                let long = dice.within(0.38, 0.75);
                Leaf {
                    from: Vec3::new(sin * r, -0.01, cos * r),
                    along: Vec3::new(sin * 0.13, 1.0, cos * 0.13) + jitter(&mut dice, 0.05),
                    up: Vec3::new(sin, 0.1, cos),
                    long,
                    wide: dice.within(0.045, 0.062),
                    hang: -0.01,
                    field: dice.below(16),
                    steps: 10,
                    belly: 0.35,
                }
                .grow(&mut mesh);
            }
        }
        Pot::Herb => {
            for i in 0..26 {
                let (sin, cos) = libm::sincosf(i as f32 * 2.4);
                let r = 0.012 * libm::sqrtf(i as f32);
                let foot = Vec3::new(sin * r, -0.01, cos * r);
                let top = foot
                    + Vec3::new(sin * r * 0.9, dice.within(0.10, 0.20), cos * r * 0.9)
                    + jitter(&mut dice, 0.02);
                wood.push(tube(
                    &[foot, foot.lerp(top, 0.5), top],
                    |t| 0.0016 - 0.0008 * t,
                    5,
                ));
                for k in 0..12 {
                    let t = 0.3 + 0.7 * k as f32 / 11.0;
                    let (sin, cos) =
                        libm::sincosf(k as f32 * PI / 2.0 + (k / 2) as f32 * 0.8 + i as f32);
                    let long = dice.within(0.020, 0.038) * (1.2 - 0.6 * t);
                    Leaf {
                        from: foot.lerp(top, t),
                        along: Vec3::new(sin, 0.35 + 0.5 * t, cos),
                        up: Vec3::Y,
                        long,
                        wide: long * 0.6,
                        hang: 0.25,
                        field: dice.below(16),
                        steps: 4,
                        belly: 0.45,
                    }
                    .grow(&mut mesh);
                }
            }
        }
        Pot::Palm => {
            for i in 0..11 {
                let (sin, cos) = libm::sincosf(i as f32 * 2.4 + dice.about(0.3));
                let out = Vec3::new(sin, 0.0, cos);
                let high = dice.within(0.7, 1.35);
                // From the end of a stem, its leaves go on for 0.3 m.
                let free = |room: f32, out: f32| (room - 0.3) / (1.25 * out.max(1e-3));
                let reach = dice
                    .within(0.25, 0.7)
                    .min(free(room.x, out.x))
                    .min(free(room.z, out.z));
                let path: Vec<Vec3> = curve(
                    &[
                        out * 0.02 - Vec3::Y * 0.02,
                        out * reach * 0.25 + Vec3::Y * high * 0.6,
                        out * reach * 0.7 + Vec3::Y * high,
                        out * reach * 1.25 + Vec3::Y * high * 0.93,
                    ],
                    8,
                );
                wood.push(tube(&path, |t| 0.0055 * (1.0 - 0.75 * t), 6));
                let field = dice.below(16);
                for k in 0..30 {
                    let t = 0.42 + 0.58 * k as f32 / 29.0;
                    let at = t * (path.len() - 1) as f32;
                    let j = (at as usize).min(path.len() - 2);
                    let p = path[j].lerp(path[j + 1], at - j as f32);
                    let along = (path[j + 1] - path[j]).normalize();
                    let side = along.cross(Vec3::Y).normalize_or(Vec3::X);
                    let size = 0.34 * libm::sinf(PI * (0.22 + 0.66 * (t - 0.42) / 0.58));
                    for s in [-1.0, 1.0] {
                        Leaf {
                            from: p,
                            along: side * s + along * 0.75 + Vec3::Y * 0.25,
                            up: Vec3::Y,
                            long: size * dice.within(0.9, 1.05),
                            wide: 0.021,
                            hang: dice.within(0.35, 0.6),
                            field,
                            steps: 5,
                            belly: 0.35,
                        }
                        .grow(&mut mesh);
                    }
                }
            }
        }
    }
    (Mesh::joined(wood), mesh)
}

/// Flowers for a vase or a bed: stems with leaves, `high` metres high, and blossoms of thin petals at
/// their ends. The meshes are stems, leaves and petals.
pub fn flowers(count: u32, high: f32, spread: f32, blossom: f32, seed: u32) -> [Mesh; 3] {
    let mut dice = Dice::new(seed);
    let mut stems = vec![];
    let mut leaves = Mesh::default();
    let mut petals = Mesh::default();
    for i in 0..count {
        let (sin, cos) = libm::sincosf(i as f32 * 2.4 + dice.about(0.4));
        let r = libm::sqrtf((i as f32 + 0.5) / count as f32);
        let foot = Vec3::new(sin, 0.0, cos) * r * spread * 0.18;
        let top = Vec3::new(
            sin * r * spread,
            high * dice.within(0.78, 1.05) * (1.0 - 0.18 * r),
            cos * r * spread,
        );
        let path = curve(&[foot, foot.lerp(top, 0.5) + Vec3::Y * 0.05 * high, top], 6);
        stems.push(tube(&path, |t| 0.0022 - 0.0006 * t, 6));
        for k in 0..3 {
            let t = 0.62 + 0.09 * k as f32 + dice.about(0.04);
            let j = ((t * 12.0) as usize).min(11);
            let (sin, cos) = libm::sincosf(k as f32 * 2.4 + i as f32);
            let long = high * dice.within(0.13, 0.2);
            Leaf {
                from: path[j],
                along: Vec3::new(sin, 0.9, cos),
                up: Vec3::Y,
                long,
                wide: long * 0.32,
                hang: 0.25,
                field: dice.below(16),
                steps: 5,
                belly: 0.4,
            }
            .grow(&mut leaves);
        }
        // Rings of petals, closed inside and open outside.
        let out = (top - path[path.len() - 3]).normalize_or(Vec3::Y);
        let turn = Quat::from_rotation_arc(Vec3::Y, out);
        for ring in 0..4 {
            let many = 4 + ring;
            for k in 0..many {
                let (sin, cos) = libm::sincosf(
                    (k as f32 + 0.5 * ring as f32 + dice.about(0.12)) / many as f32 * TAU,
                );
                let open = 0.25 + 0.30 * ring as f32 + dice.about(0.08);
                let way = Vec3::new(sin * open, 1.0, cos * open).normalize();
                let from = Vec3::new(sin, 0.0, cos) * blossom * 0.05 * (ring + 1) as f32;
                let long = blossom * (0.55 + 0.12 * ring as f32);
                Leaf {
                    from: top + turn * from,
                    along: turn * way,
                    up: turn * Vec3::new(-sin, 0.6, -cos),
                    long,
                    wide: long * 0.95,
                    hang: 0.05 * ring as f32,
                    field: dice.below(16),
                    steps: 4,
                    belly: 0.62,
                }
                .grow(&mut petals);
            }
        }
    }
    [Mesh::joined(stems), leaves, petals]
}

/// Leaves that fell on the ground around the origin, within `radius` metres. They are sheets.
pub fn fallen(count: u32, radius: f32, leaf: f32, seed: u32) -> Mesh {
    let mut dice = Dice::new(seed);
    let mut mesh = Mesh::default();
    for _ in 0..count {
        let (sin, cos) = libm::sincosf(dice.unit() * TAU);
        let r = radius * libm::sqrtf(dice.unit());
        let (s, c) = libm::sincosf(dice.unit() * TAU);
        let long = leaf * dice.within(0.7, 1.2);
        Leaf {
            from: Vec3::new(sin * r, 0.003 + 0.004 * dice.unit(), cos * r),
            along: Vec3::new(s, dice.within(0.0, 0.12), c),
            up: Vec3::Y,
            long,
            wide: long * 0.7,
            hang: 0.0,
            field: dice.below(16),
            steps: 3,
            belly: 0.42,
        }
        .grow(&mut mesh);
    }
    mesh
}
