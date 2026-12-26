//! Walls, floors, ceilings, roofs, windows, doors and stairs of the house.

use glam::{Affine3A, Quat, Vec2, Vec3};

use super::*;
use crate::craft::noise::Dice;
use crate::craft::*;
use crate::{LightError, Mesh};

/// Walls, floors, ceilings, roofs, windows and doors.
pub(super) struct Shell<'a> {
    pub s: &'a Skins,
    pub gaps: &'a Gaps,
}

impl Shell<'_> {
    pub fn build(&self, site: &mut Site, seed: u32) -> Result<(), LightError> {
        let s = self.s;
        let g = self.gaps;
        LIVING.build(site, s.warm, &g.living)?;
        KITCHEN.build(site, s.sage, &g.kitchen)?;
        HALL.build(site, s.red, &g.hall)?;
        STUDY.build(site, s.blue, &g.study)?;
        BATHROOM.build(site, s.white, &g.bath)?;
        self.outside(site)?;
        self.slabs(site, seed)?;
        self.roofs(site)?;
        self.openings(site)
    }

    /// The outer layer of the outer walls.
    fn outside(&self, site: &mut Site) -> Result<(), LightError> {
        let g = self.gaps;
        let render = self.s.render;
        let (low, high) = (-0.5, 5.86);
        let layer = 0.23;
        // Middle, floor and size of each opening in the wall, as holes that begin at the lower corner.
        let holes = |list: &[(&[Gap], f32)], side: Side, from: f32| -> Vec<Hole> {
            list.iter()
                .flat_map(|(gaps, floor)| {
                    gaps.iter()
                        .filter(move |gap| gap.side == side)
                        .map(move |gap| {
                            Hole::flat(
                                gap.middle - gap.size.x / 2.0 - from,
                                gap.sill + floor - low,
                                gap.size.x,
                                gap.size.y,
                            )
                        })
                })
                .collect()
        };
        let tall = high - low;
        let (west, east) = (LIVING.low.x - WALL, KITCHEN.high.x + WALL);
        let south = LIVING.high.z + WALL;
        let main: [(&[Gap], f32); 4] = [
            (&g.living, 0.0),
            (&g.kitchen, 0.0),
            (&g.study, UP),
            (&g.bath, UP),
        ];
        // South.
        let mesh = pierced(
            Vec2::new(east - west, tall),
            layer,
            &holes(&main, Side::South, west),
        );
        site.kit
            .set(render, mesh, at(west, low, south - layer / 2.0))?;
        // West and east, between the walls in the south and north.
        let north = -0.075;
        let deep = south - layer - north;
        for (side, x) in [
            (Side::West, west + layer / 2.0),
            (Side::East, east - layer / 2.0),
        ] {
            let some: &[(&[Gap], f32)] = if side == Side::West {
                &[main[0], main[2]]
            } else {
                &[main[1], main[3]]
            };
            let mesh = pierced(Vec2::new(deep, tall), layer, &holes(some, side, north));
            site.kit.set(render, mesh, turned(x, low, north, -90.0))?;
        }
        // North, on both sides of the hall.
        let hall = HALL.high.x + WALL;
        let some: Vec<Gap> = g
            .living
            .iter()
            .copied()
            .filter(|gap| gap.middle < -hall)
            .collect();
        let mesh = pierced(
            Vec2::new(-hall - west, tall),
            layer,
            &holes(&[(&some, 0.0)], Side::North, west),
        );
        site.kit
            .set(render, mesh, at(west, low, north - layer / 2.0))?;
        let mesh = pierced(Vec2::new(east - hall, tall), layer, &[]);
        site.kit
            .set(render, mesh, at(hall, low, north - layer / 2.0))?;
        // The hall, which is a bit higher.
        let front = HALL.low.z - WALL;
        let tall = tall + 0.62;
        let mesh = pierced(
            Vec2::new(2.0 * hall, tall),
            layer,
            &holes(&[(&g.hall, 0.0)], Side::North, -hall),
        );
        site.kit
            .set(render, mesh, at(-hall, low, front + layer / 2.0))?;
        for (side, x) in [
            (Side::West, -hall + layer / 2.0),
            (Side::East, hall - layer / 2.0),
        ] {
            let from = front + layer;
            let mesh = pierced(
                Vec2::new(north - from, tall),
                layer,
                &holes(&[(&g.hall, 0.0)], side, from),
            );
            site.kit.set(render, mesh, turned(x, low, from, -90.0))?;
        }
        let back = Vec3::new(-hall + layer + 0.001, high + 0.002, -0.305);
        site.kit.set(
            render,
            rounded_between(
                back,
                Vec3::new(hall - layer - 0.001, low + tall, -0.0755),
                0.001,
            ),
            Affine3A::IDENTITY,
        )?;
        // A foot of stone, and a band between the storeys.
        let mut stone = Assembly::new();
        for (a, b, out) in [
            (
                Vec3::new(west, 0.0, south),
                Vec3::new(east, 0.0, south),
                Vec3::Z,
            ),
            (
                Vec3::new(west, 0.0, -0.305),
                Vec3::new(west, 0.0, south),
                Vec3::NEG_X,
            ),
            (
                Vec3::new(east, 0.0, -0.305),
                Vec3::new(east, 0.0, south),
                Vec3::X,
            ),
            (
                Vec3::new(-hall, 0.0, front),
                Vec3::new(-hall, 0.0, -0.305),
                Vec3::NEG_X,
            ),
            (
                Vec3::new(hall, 0.0, front),
                Vec3::new(hall, 0.0, -0.305),
                Vec3::X,
            ),
            (
                Vec3::new(west, 0.0, -0.305),
                Vec3::new(-hall, 0.0, -0.305),
                Vec3::NEG_Z,
            ),
            (
                Vec3::new(hall, 0.0, -0.305),
                Vec3::new(east, 0.0, -0.305),
                Vec3::NEG_Z,
            ),
            (
                Vec3::new(-hall, 0.0, front),
                Vec3::new(hall, 0.0, front),
                Vec3::NEG_Z,
            ),
        ] {
            let along = (b - a).normalize();
            // The bands along x go around the corners.
            let edge = along * if along.x.abs() > 0.5 { 0.030 } else { -0.0305 };
            let corner = |p: Vec3, y: f32, far: f32| p + Vec3::Y * y + out * far;
            let band = |low: f32, high: f32, far: f32| {
                let (p, q) = (corner(a - edge, low, -0.031), corner(b + edge, high, far));
                rounded_between(p.min(q), p.max(q), 0.004)
            };
            stone.add(self.s.lime, band(UP - 0.17, UP - 0.05, 0.030));
        }
        site.kit.build(stone, Affine3A::IDENTITY)?;
        Ok(())
    }

    /// Floors and ceilings.
    fn slabs(&self, site: &mut Site, seed: u32) -> Result<(), LightError> {
        let s = self.s;
        let (west, east) = (LIVING.low.x - 0.12, KITCHEN.high.x + 0.12);
        let (north, south) = (-0.075, 5.12);
        // Below the ground floor. The boards lie on it.
        let mut concrete = Assembly::new();
        concrete.add(
            s.lime,
            rounded_between(
                Vec3::new(west, -0.5, north),
                Vec3::new(east, -0.028, south),
                0.001,
            ),
        );
        concrete.add(
            s.lime,
            rounded_between(
                Vec3::new(-2.52, -0.5, -5.12),
                Vec3::new(2.52, -0.028, north - 0.0002),
                0.001,
            ),
        );
        site.kit.build(concrete, Affine3A::IDENTITY)?;
        let mut floors = Assembly::new();
        let [living, _] = laid(
            Vec2::new(west, north),
            Vec2::new(0.975, south),
            0.0,
            0.028,
            Laid::Boards(0.148),
            seed ^ 1,
        );
        let [kitchen, _] = laid(
            Vec2::new(0.975, north),
            Vec2::new(east, south),
            0.0,
            0.028,
            Laid::Slabs(0.30),
            seed ^ 2,
        );
        for mesh in living {
            floors.add(s.old_oak, mesh);
        }
        for mesh in kitchen {
            floors.add(s.slab, mesh);
        }
        let [light, dark] = laid(
            Vec2::new(-2.52, -5.12),
            Vec2::new(2.52, north),
            0.0,
            0.028,
            Laid::Squares(0.42),
            seed ^ 3,
        );
        for mesh in light {
            floors.add(s.marble, mesh);
        }
        for mesh in dark {
            floors.add(s.dark_marble, mesh);
        }
        // Upstairs.
        let [study, _] = laid(
            Vec2::new(west, north),
            Vec2::new(-0.025, south),
            UP,
            0.028,
            Laid::Boards(0.12),
            seed ^ 4,
        );
        for mesh in study {
            floors.add(s.old_oak, mesh);
        }
        let bath = rounded_between(
            Vec3::new(-0.025, UP - 0.028, north),
            Vec3::new(east, UP, south),
            0.001,
        );
        floors.add(s.stars, bath);
        let [gallery, _] = laid(
            Vec2::new(-2.4, -1.35),
            Vec2::new(2.4, -0.15),
            UP,
            0.028,
            Laid::Boards(0.12),
            seed ^ 5,
        );
        for mesh in gallery {
            floors.add(s.old_oak, mesh);
        }
        site.kit.build(floors, Affine3A::IDENTITY)?;
        // Ceilings: the lower side of the upper floor, and the upper ones.
        let mut plaster = Assembly::new();
        plaster.add(
            s.white,
            rounded_between(
                Vec3::new(west, 2.8, north),
                Vec3::new(east, UP - 0.028, south),
                0.0005,
            ),
        );
        plaster.add(
            s.white,
            rounded_between(
                Vec3::new(-2.4, 2.86, -1.35),
                Vec3::new(2.4, UP - 0.028, -0.15),
                0.004,
            ),
        );
        plaster.add(
            s.white,
            rounded_between(
                Vec3::new(west, 5.75, north),
                Vec3::new(east, 5.86, south),
                0.0005,
            ),
        );
        // The one of the hall has a skylight.
        let hole = Hole::flat(2.52 - 1.0, 1.55, 2.0, 2.0);
        let lid = pierced(Vec2::new(5.04, 5.045), 0.36, &[hole]).placed(
            Affine3A::from_rotation_translation(
                Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                Vec3::new(-2.52, 5.93, -5.12),
            ),
        );
        plaster.add(s.white, lid);
        for room in [&LIVING, &KITCHEN, &STUDY, &BATHROOM, &HALL] {
            plaster.add(s.trim, room.crown(0.09, 0.09));
        }
        site.kit.build(plaster, Affine3A::IDENTITY)?;
        // Beams below the kitchen's ceiling.
        let mut beams = Assembly::new();
        let mut dice = Dice::new(seed ^ 6);
        for i in 0..6 {
            let beam = rounded(Vec3::new(4.99, 0.19, 0.15), 0.006)
                .shifted(Vec2::new(dice.unit() * 2.4, 0.15 * dice.below(8) as f32))
                .turned_by(90.0);
            beams.add(
                s.old_oak,
                beam.at(1.05 + 0.45 + 0.91 * i as f32, 2.8 - 0.094, 2.5),
            );
        }
        site.kit.build(beams, Affine3A::IDENTITY)?;
        // Skirting.
        let g = self.gaps;
        let mut base = Assembly::new();
        let stand =
            |side: Side, from: f32, to: f32| Gap::new(side, (from + to) / 2.0, 0.0, to - from, 1.0);
        let rooms: [(&Room, &[Gap], Vec<Gap>); 4] = [
            (&LIVING, &g.living, vec![stand(Side::West, 0.08, 4.92)]),
            (
                &KITCHEN,
                &g.kitchen,
                vec![
                    stand(Side::North, 2.30, 6.5),
                    stand(Side::East, 0.0, 3.12),
                    stand(Side::East, 3.24, 4.72),
                ],
            ),
            (
                &STUDY,
                &g.study,
                vec![
                    stand(Side::West, 0.05, 4.95),
                    stand(Side::North, -6.5, -2.90),
                    stand(Side::East, 1.54, 3.16),
                ],
            ),
            (
                &HALL,
                &g.hall,
                vec![
                    stand(Side::East, -5.0, -1.36),
                    stand(Side::North, 0.26, 2.4),
                    stand(Side::West, -4.71, -4.13),
                ],
            ),
        ];
        for (room, gaps, free) in rooms {
            for mesh in room.base(0.018, 0.13, gaps, &free, 0.076) {
                base.add(s.trim, mesh);
            }
        }
        let up = Room {
            low: Vec3::new(-2.4, UP, -1.35),
            ..HALL
        };
        let shifted: Vec<Gap> = g
            .hall
            .iter()
            .filter(|gap| gap.sill > 3.0 && gap.side == Side::South)
            .map(|gap| Gap { sill: 0.0, ..*gap })
            .collect();
        for mesh in up.base(
            0.018,
            0.13,
            &shifted,
            &[stand(Side::North, -3.0, 3.0)],
            0.076,
        ) {
            base.add(s.trim, mesh);
        }
        site.kit.build(base, Affine3A::IDENTITY)?;
        // To walk on.
        site.solid(
            Vec3::new(west - 0.3, -1.0, north),
            Vec3::new(east + 0.3, 0.0, south + 0.3),
        );
        site.solid(Vec3::new(-2.75, -1.0, -5.4), Vec3::new(2.75, 0.0, north));
        site.solid(Vec3::new(west, 2.8, north), Vec3::new(east, UP, south));
        site.solid(Vec3::new(-2.4, 2.86, -1.35), Vec3::new(2.4, UP, north));
        Ok(())
    }

    fn roofs(&self, site: &mut Site) -> Result<(), LightError> {
        let s = self.s;
        // A gable along x over the main part.
        let (west, east) = (LIVING.low.x - WALL, KITCHEN.high.x + WALL);
        let (north, south) = (-0.305, 5.35);
        let middle = (north + south) / 2.0;
        let half = (south - north) / 2.0;
        let (over, pitch) = (0.48, 0.46);
        let eave = 5.86;
        let rise = |out: f32| eave + (half - out) * pitch;
        let slope = libm::sqrtf(1.0 + pitch * pitch);
        let mut roofs = Assembly::new();
        for side in [-1.0_f32, 1.0] {
            let long = (half + over) * slope;
            let slab = rounded(
                Vec3::new(east - west + 0.70 + 0.002 * side, long, 0.10),
                0.01,
            );
            let turn =
                Quat::from_rotation_y(if side > 0.0 {
                    0.0
                } else {
                    std::f32::consts::PI
                }) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2 + libm::atanf(pitch));
            let at = Vec3::new(
                (west + east) / 2.0,
                (rise(0.0) + rise(half + over)) / 2.0 + 0.075,
                middle + side * (half + over) / 2.0,
            );
            roofs.add(
                s.roof,
                slab.placed(Affine3A::from_rotation_translation(turn, at)),
            );
        }
        // The ridge: half round tiles.
        let ridge: Vec<Vec3> = (0..=30)
            .map(|i| {
                Vec3::new(
                    west - 0.37 + (east - west + 0.74) * i as f32 / 30.0,
                    rise(0.0) + 0.10,
                    middle,
                )
            })
            .collect();
        for w in ridge.windows(2) {
            let cap = tube(&[w[0], w[1] + Vec3::X * 0.02], |t| 0.115 + 0.012 * t, 14);
            roofs.add(s.terracotta, cap);
        }
        site.kit.build(roofs, Affine3A::IDENTITY)?;
        // The gables, and boards at the eaves.
        let mut walls = Assembly::new();
        for x in [west + 0.115, east - 0.115] {
            let outline = [
                Vec2::new(-half, 0.0),
                Vec2::new(half, 0.0),
                Vec2::new(0.0, half * pitch),
            ];
            walls.add(
                s.render,
                extrude(&outline, 0.23, 0.1)
                    .turned_by(90.0)
                    .at(x, eave + 0.0005, middle),
            );
        }
        for side in [-1.0, 1.0] {
            let z = middle + side * (half + over - 0.02);
            let y = rise(half + over);
            walls.add(
                s.trim,
                rounded(Vec3::new(east - west + 0.66, 0.16, 0.022), 0.003).at(
                    (west + east) / 2.0,
                    y - 0.03,
                    z,
                ),
            );
            // A gutter of copper.
            let gutter = shell(
                &[
                    Vec2::new(0.0, -0.06),
                    Vec2::new(0.043, -0.043),
                    Vec2::new(0.06, 0.0),
                ],
                0.0015,
                4,
                0.1,
            );
            debug_assert!(!gutter.faces.is_empty());
            let half_round: Vec<Vec2> = bow(0.062, 180.0, 360.0, 10)
                .into_iter()
                .chain(bow(0.0605, 360.0, 180.0, 10))
                .collect();
            let path = [
                Vec3::new(west - 0.36, y - 0.02, z + side * 0.075),
                Vec3::new(east + 0.36, y - 0.02, z + side * 0.075),
            ];
            walls.add(s.copper, sweep(&path, &half_round, Vec3::Y, 0.5));
        }
        // Pipes down the corners.
        for (x, z, out) in [
            (west + 0.25, south, 1.0),
            (east - 0.25, south, 1.0),
            (west + 0.25, north, -1.0),
            (east - 0.25, north, -1.0),
        ] {
            let y = rise(half + over) - 0.08;
            let path = bent(
                &[
                    Vec3::new(x, y + 0.02, z + out * (over + 0.055)),
                    Vec3::new(x, y - 0.16, z + out * (over + 0.055)),
                    Vec3::new(x, y - 0.60, z + out * 0.075),
                    Vec3::new(x, 0.13, z + out * 0.075),
                    Vec3::new(x, 0.09, z + out * 0.28),
                ],
                0.09,
                6,
            );
            walls.add(s.copper, tube(&path, |_| 0.04, 14));
        }
        // The chimney.
        let top = rise(0.0) + 0.75;
        walls.add(
            s.render,
            rounded_between(
                Vec3::new(-6.62, 5.9, 2.0),
                Vec3::new(-6.02, top, 3.0),
                0.004,
            ),
        );
        walls.add(
            s.lime,
            rounded_between(
                Vec3::new(-6.70, top, 1.92),
                Vec3::new(-5.94, top + 0.09, 3.08),
                0.01,
            ),
        );
        for z in [2.25, 2.75] {
            let pot = [
                Vec2::new(0.11, 0.0),
                Vec2::new(0.095, 0.05),
                Vec2::new(0.085, 0.36),
                Vec2::new(0.105, 0.38),
                Vec2::new(0.105, 0.42),
            ];
            walls.add(
                s.terracotta,
                shell(&pot, 0.015, 24, 0.6).at(-6.32, top + 0.088, z),
            );
        }
        // The roof of the hall: flat, with a parapet and a house of glass over the opening.
        for (low, high) in [
            (Vec3::new(-2.89, 5.98, -5.49), Vec3::new(2.89, 6.05, -5.07)),
            (
                Vec3::new(-2.89, 5.981, -5.07),
                Vec3::new(-2.47, 6.049, -0.31),
            ),
            (Vec3::new(2.47, 5.981, -5.07), Vec3::new(2.89, 6.049, -0.31)),
        ] {
            walls.add(s.lime, rounded_between(low, high, 0.008).at(0.0, 0.51, 0.0));
        }
        // A cornice below it.
        let cornice = [
            [-0.01, 0.0],
            [0.018, 0.0],
            [0.024, 0.028],
            [0.040, 0.036],
            [0.046, 0.075],
            [0.074, 0.115],
            [0.108, 0.135],
            [0.112, 0.180],
            [-0.01, 0.180],
        ]
        .map(Vec2::from);
        let y = 6.312;
        let path = [
            Vec3::new(2.75, y, -0.306),
            Vec3::new(2.75, y, -5.35),
            Vec3::new(-2.75, y, -5.35),
            Vec3::new(-2.75, y, -0.306),
        ];
        walls.add(s.lime, sweep(&path, &cornice, Vec3::Y, 0.4));
        let gravel = rounded_between(
            Vec3::new(-2.52, 6.111, -5.12),
            Vec3::new(2.52, 6.14, -3.62),
            0.002,
        );
        walls.add(s.gravel, gravel);
        walls.add(
            s.gravel,
            rounded_between(
                Vec3::new(-2.52, 6.111, -1.48),
                Vec3::new(2.52, 6.139, -0.31),
                0.002,
            ),
        );
        for x in [-1.0, 1.0_f32] {
            let (a, b) = if x < 0.0 {
                (-2.52, -1.05)
            } else {
                (1.05, 2.52)
            };
            walls.add(
                s.gravel,
                rounded_between(
                    Vec3::new(a, 6.111, -3.6198),
                    Vec3::new(b, 6.1385, -1.4802),
                    0.002,
                ),
            );
        }
        site.kit.build(walls, Affine3A::IDENTITY)?;
        self.skylight(site)
    }

    /// A small house of glass over the opening in the hall's ceiling.
    fn skylight(&self, site: &mut Site) -> Result<(), LightError> {
        let s = self.s;
        let mut all = Assembly::new();
        let (x, y, z) = (1.0, 6.11, 1.0);
        let middle = Vec3::new(0.0, 0.0, -2.57);
        let (wall, ridge) = (0.34, 0.86);
        // A curb of wood.
        let curb = [
            Vec2::new(0.0, 0.0),
            Vec2::new(0.06, 0.0),
            Vec2::new(0.06, 0.10),
            Vec2::new(0.0, 0.10),
        ];
        let loop_ = |half_x: f32, half_z: f32, y: f32| {
            [
                [-half_x, -half_z],
                [half_x, -half_z],
                [half_x, half_z],
                [-half_x, half_z],
                [-half_x, -half_z],
            ]
            .map(|[x, z]| Vec3::new(x, y, z) + middle)
        };
        let outward: Vec<Vec2> = curb.iter().map(|p| Vec2::new(-p.x, p.y)).collect();
        all.add(s.trim, sweep(&loop_(x, z, y), &outward, Vec3::Y, 0.2));
        let bar = |from: Vec3, to: Vec3| tube(&[from + middle, to + middle], |_| 0.016, 8);
        let (low, up) = (y + 0.08, y + wall);
        let r = 1.03;
        for (px, pz) in [(-r, -r), (r, -r), (r, r), (-r, r)] {
            all.add(s.trim, bar(Vec3::new(px, low, pz), Vec3::new(px, up, pz)));
            all.add(
                s.trim,
                bar(Vec3::new(px, up, pz), Vec3::new(px * 0.35, y + ridge, 0.0)),
            );
        }
        for i in 0..4 {
            let turn = Affine3A::from_rotation_y(i as f32 * std::f32::consts::FRAC_PI_2);
            let p = |v: Vec3| turn.transform_point3(v);
            all.add(s.trim, bar(p(Vec3::new(-r, up, r)), p(Vec3::new(r, up, r))));
            for t in [-0.34, 0.34] {
                all.add(s.trim, bar(p(Vec3::new(t, low, r)), p(Vec3::new(t, up, r))));
            }
            let pane =
                Mesh::wall(Vec2::new(2.0 * r, wall - 0.08), 1.0).at(0.0, (low + up) / 2.0, r);
            all.add(s.pane, pane.placed(turn).at(middle.x, 0.0, middle.z));
        }
        all.add(
            s.trim,
            bar(
                Vec3::new(-r * 0.35, y + ridge, 0.0),
                Vec3::new(r * 0.35, y + ridge, 0.0),
            ),
        );
        // The four slopes of its roof.
        for side in [-1.0_f32, 1.0] {
            let slope = sheet([1, 1], Vec2::new(2.0, 1.2), |p| {
                let x = (p.x * 2.0 - 1.0) * (r + (0.35 * r - r) * p.y);
                Vec3::new(
                    x * side,
                    up + (y + ridge - up) * p.y,
                    side * r * (1.0 - p.y),
                ) + middle
            });
            all.add(s.pane, slope);
            for t in [-0.34, 0.34] {
                all.add(
                    s.trim,
                    bar(
                        Vec3::new(t, up, side * r),
                        Vec3::new(t * 0.8, y + ridge, 0.0),
                    ),
                );
            }
            let end = sheet([1, 1], Vec2::new(2.0, 1.2), |p| {
                let z = -(p.x * 2.0 - 1.0) * r * (1.0 - p.y) * side;
                Vec3::new(
                    side * (r + (0.35 * r - r) * p.y),
                    up + (y + ridge - up) * p.y,
                    z,
                ) + middle
            });
            all.add(s.pane, end);
        }
        site.kit.build(all, Affine3A::IDENTITY)?;
        Ok(())
    }

    fn openings(&self, site: &mut Site) -> Result<(), LightError> {
        let s = self.s;
        let g = self.gaps;
        let skins = OpeningSkins {
            window: WindowSkins {
                wood: s.trim,
                glass: s.pane,
                metal: s.brass,
            },
            trim: s.trim,
            stone: s.lime,
            shutter: s.shutter,
            iron: s.iron,
        };
        let with =
            |shutters: bool, curtains: Option<Skin>, blind: Option<Skin>, rows: u32| Extras {
                shutters,
                curtains,
                blind,
                rows,
            };
        for (i, gap) in g.living.iter().enumerate().take(4) {
            if i < 3 {
                let name = format!("terrace window {}", i + 1);
                window(
                    site,
                    &name,
                    LIVING.gap(gap),
                    gap.size,
                    WALL,
                    &skins,
                    &with(true, Some(s.gauze), None, 4),
                )?;
            } else {
                window(
                    site,
                    "north window",
                    LIVING.gap(gap),
                    gap.size,
                    0.305,
                    &skins,
                    &with(true, None, None, 3),
                )?;
            }
        }
        let names = ["kitchen window", "kitchen garden door", "sink window"];
        for (gap, name) in g.kitchen.iter().zip(names) {
            window(
                site,
                name,
                KITCHEN.gap(gap),
                gap.size,
                WALL,
                &skins,
                &with(true, None, None, if gap.size.y > 2.0 { 4 } else { 3 }),
            )?;
        }
        for (i, gap) in g.study.iter().enumerate().take(3) {
            let blind = (i == 0).then_some(s.oak);
            window(
                site,
                &format!("study window {}", i + 1),
                STUDY.gap(gap),
                gap.size,
                WALL,
                &skins,
                &with(true, None, blind, 3),
            )?;
        }
        for (i, gap) in g.bath.iter().enumerate().take(3) {
            window(
                site,
                &format!("bathroom window {}", i + 1),
                BATHROOM.gap(gap),
                gap.size,
                WALL,
                &skins,
                &with(true, None, None, 3),
            )?;
        }
        window(
            site,
            "stair window",
            HALL.gap(&g.hall[5]),
            g.hall[5].size,
            WALL,
            &skins,
            &with(false, None, None, 4),
        )?;
        window(
            site,
            "hall window",
            HALL.gap(&g.hall[6]),
            g.hall[6].size,
            WALL,
            &skins,
            &with(true, None, None, 3),
        )?;
        // Windows for the look of the house, whose shutters are always closed.
        for (place, size) in [
            (at(4.85, 0.9, -0.305), Vec2::new(1.0, 1.4)),
            (at(4.85, UP + 0.85, -0.305), Vec2::new(1.0, 1.4)),
            (at(-5.3, UP + 0.85, -0.305), Vec2::new(1.0, 1.4)),
            (at(-1.2, UP + 0.95, -5.35), Vec2::new(0.92, 1.3)),
            (turned(2.75, UP + 0.85, -2.85, -90.0), Vec2::new(1.0, 1.4)),
        ] {
            site.kit.build(closed_window(size, &skins), place)?;
        }
        // Doors inside.
        let look = (s.trim, s.trim, s.brass);
        let deep = 0.15;
        for (name, room, gap, right, open) in [
            ("living room door", &LIVING, &g.living[4], true, 168.0),
            ("kitchen door", &KITCHEN, &g.kitchen[3], false, 100.0),
            ("study door", &STUDY, &g.study[3], true, 172.0),
            ("bathroom door", &BATHROOM, &g.bath[3], false, 100.0),
        ] {
            let place = room.gap(gap);
            inner_door(site, name, place, (gap.size, deep), (right, open), look)?;
            site.kit
                .build(threshold(gap.size - 0.044, deep, s.walnut), place)?;
        }
        let gap = &g.living[5];
        site.kit
            .build(opening(gap.size, deep, s.trim), LIVING.gap(gap))?;
        site.kit
            .build(threshold(gap.size - 0.044, deep, s.walnut), LIVING.gap(gap))?;
        // The front door, with a lamp over it.
        let gap = &g.hall[4];
        let place = HALL.gap(gap);
        let mut frame = window_frame(gap.size, 0.17, false, s.trim);
        let casing = around(
            gap.size + 0.0006,
            &Moulding::Casing.outline(0.10, 0.024),
            false,
        );
        frame.add(s.trim, casing.at(0.0, -0.001, -0.001));
        let flat = [
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 0.04),
            Vec2::new(0.17, 0.04),
            Vec2::new(0.17, 0.0),
        ];
        frame.add(
            s.lime,
            around(gap.size + 0.0006, &flat, false).placed(turned(0.0, 0.0, -WALL + 0.001, 180.0)),
        );
        frame.add(
            s.lime,
            rounded_between(
                Vec3::new(-0.80, -0.09, -WALL - 0.42),
                Vec3::new(0.80, 0.008, -0.13),
                0.008,
            ),
        );
        frame.add(
            s.lime,
            rounded_between(
                Vec3::new(-1.0, -0.22, -WALL - 0.80),
                Vec3::new(1.0, -0.085, -0.34),
                0.008,
            ),
        );
        site.kit.build(frame, place)?;
        let leaf = Vec2::new(gap.size.x - 0.106, gap.size.y - 0.066);
        let front = door(leaf, &[0.8, 0.5, 0.6], s.green, s.brass);
        site.hinged(
            ("front door", Kind::Door),
            front,
            None,
            place * at(-leaf.x / 2.0, 0.012, -0.17),
            (0.0, -95.0),
            Some(leaf.extend(0.05)),
        )?;
        self.porch(site, place)
    }

    /// A small roof over the front door on brackets of wood, a number, and two trees in pots.
    fn porch(&self, site: &mut Site, place: Affine3A) -> Result<(), LightError> {
        let s = self.s;
        let mut all = Assembly::new();
        let wall = -WALL;
        let (high, out, pitch) = (2.62, 1.05, 24.0);
        let slab = rounded(Vec3::new(2.3, 0.05, out + 0.12), 0.006);
        let lean = leaning(
            Vec3::new(0.0, high + 0.27, wall - out / 2.0 + 0.03),
            0.0,
            -pitch,
        );
        all.add(s.old_oak, slab.placed(lean));
        let tiles = rounded(Vec3::new(2.38, out + 0.20, 0.06), 0.01);
        let flat = Affine3A::from_rotation_y(std::f32::consts::PI)
            * Affine3A::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        all.add(s.roof, tiles.placed(lean * at(0.0, 0.0552, 0.0) * flat));
        for x in [-0.92, 0.92] {
            all.add(
                s.old_oak,
                rounded_between(
                    Vec3::new(x - 0.045, high - 0.66, wall - 0.09),
                    Vec3::new(x + 0.045, high + 0.40, wall + 0.002),
                    0.006,
                ),
            );
            all.add(
                s.old_oak,
                rounded_between(
                    Vec3::new(x - 0.044, high - 0.02, wall - out + 0.12),
                    Vec3::new(x + 0.044, high + 0.07, wall - 0.089),
                    0.006,
                ),
            );
            let bow = curve(
                &[
                    Vec3::new(x, high - 0.58, wall - 0.07),
                    Vec3::new(x, high - 0.38, wall - 0.22),
                    Vec3::new(x, high - 0.20, wall - 0.46),
                    Vec3::new(x, high + 0.01, wall - 0.80),
                ],
                6,
            );
            let beam = round_rectangle(Vec2::new(0.07, 0.07), 0.006, 2);
            all.add(s.old_oak, sweep(&bow, &beam, Vec3::X, 0.4));
        }
        let (wide, number) = neon("12", 0.16);
        all.add(
            s.brass,
            number.placed(turned(-0.98 - wide, 1.62, wall - 0.012, 180.0) * at(-wide, 0.0, 0.0)),
        );
        site.kit.build(all, place)?;
        let growth = Growth {
            high: 1.75,
            wide: 0.95,
            bare: 0.8,
            trunk: 0.026,
            leaves: 9_000,
            leaf: 0.034,
        };
        let (wood, leaves) = tree(&growth, 40);
        for (x, turn) in [(-1.32, 0.0), (1.24, 200.0)] {
            let pot = place * turned(x, LAWN, wall - 0.45, turn);
            site.kit
                .build(flowerpot(0.23, 0.42, s.terracotta, s.earth), pot)?;
            let up = pot * at(0.0, 0.39, 0.0);
            site.kit.set(s.bark, wood.clone(), up)?;
            site.kit.set(s.needles, leaves.clone(), up)?;
            let middle = Vec3::from(pot.translation);
            site.solid(
                middle - Vec3::new(0.25, 0.1, 0.25),
                middle + Vec3::new(0.25, 1.2, 0.25),
            );
        }
        Ok(())
    }
}

/// Stairs in the hall that turn on a landing.
pub(super) fn stairs_and_gallery(site: &mut Site, s: &Skins) -> Result<(), LightError> {
    let (rise, run, wide) = (0.175, 0.28, 1.0);
    let start = -1.35;
    let end = start - 8.0 * run;
    let landing = 9.0 * rise;
    let mut all = Assembly::new();
    all.include(
        stairs(9, rise, run, wide, s.old_oak, s.trim),
        at(0.80, 0.0, start),
    );
    // The second one comes back to the gallery.
    all.include(
        stairs(9, rise, run, wide, s.old_oak, s.trim),
        turned(1.90, landing, end - 0.0, 180.0),
    );
    // The landing, on a wall below its edge.
    let [boards, _] = laid(
        Vec2::new(0.284, -5.0),
        Vec2::new(2.4, end),
        landing,
        0.034,
        Laid::Boards(0.148),
        71,
    );
    for board in boards {
        all.add(s.old_oak, board);
    }
    all.add(
        s.trim,
        rounded_between(
            Vec3::new(0.29, landing - 0.20, -5.0),
            Vec3::new(2.4, landing - 0.0345, end + 0.004),
            0.002,
        ),
    );
    // A closet below the landing, with a small door.
    all.add(
        s.red,
        rounded_between(
            Vec3::new(0.34, 0.0, -5.0),
            Vec3::new(2.4, landing - 0.20, end - 0.10),
            0.002,
        ),
    );
    all.include(
        panel_front(Vec2::new(0.62, 1.12), s.trim),
        turned(0.338, 0.60, -4.3, -90.0),
    );
    all.add(
        s.brass,
        knob(0.015).placed(turned(0.338, 0.66, -4.06, -90.0)),
    );
    site.kit.build(all, Affine3A::IDENTITY)?;
    // Railings: up the first flight, along the landing, up the second and along the gallery.
    let high = 0.90;
    let post = baluster(high - 0.02);
    let mut rails = Assembly::new();
    let left = 0.33;
    let nose = |i: f32| i * rise;
    let first = [
        Vec3::new(left, nose(1.0), start - 0.10),
        Vec3::new(left, landing - 0.02, end + 0.09),
    ];
    rails.include(
        railing(&first, high, 0.14, &post, s.trim, s.walnut),
        Affine3A::IDENTITY,
    );
    let flat = [
        Vec3::new(left, landing, end - 0.05),
        Vec3::new(left, landing, -4.955),
    ];
    rails.include(
        railing(&flat, high, 0.12, &post, s.trim, s.walnut),
        Affine3A::IDENTITY,
    );
    let second = [
        Vec3::new(1.43, landing + nose(1.0), end + 0.10),
        Vec3::new(1.43, UP - 0.02, start - 0.09),
    ];
    rails.include(
        railing(&second, high, 0.14, &post, s.trim, s.walnut),
        Affine3A::IDENTITY,
    );
    let top = [
        Vec3::new(-2.395, UP, start + 0.05),
        Vec3::new(1.38, UP, start + 0.05),
    ];
    rails.include(
        railing(&top, high, 0.12, &post, s.trim, s.walnut),
        Affine3A::IDENTITY,
    );
    for (x, y, z, high) in [
        (left, -0.003, start - 0.035, 1.163),
        (left, landing - 0.30, end - 0.005, 1.45),
        (1.38, landing - 0.004, end - 0.005, 1.184),
        (1.41, UP - 0.32, start + 0.05, 1.45),
    ] {
        rails.add(s.walnut, newel(high).at(x, y, z));
    }
    site.kit.build(rails, Affine3A::IDENTITY)?;
    // The way up.
    site.walk.slopes.push(Slope {
        low: Vec2::new(0.30, end),
        high: Vec2::new(1.36, start),
        heights: [landing, 0.0],
        along_x: false,
    });
    site.walk.slopes.push(Slope {
        low: Vec2::new(1.36, end),
        high: Vec2::new(2.4, start),
        heights: [landing, UP],
        along_x: false,
    });
    site.solid(
        Vec3::new(0.29, landing - 0.2, -5.0),
        Vec3::new(2.4, landing, end),
    );
    site.solid(
        Vec3::new(0.29, 0.0, -5.0),
        Vec3::new(2.4, landing - 0.2, end - 0.05),
    );
    let rail = |site: &mut Site, a: Vec3, b: Vec3| {
        let low = a.min(b) - Vec3::new(0.02, 0.0, 0.02);
        site.solid(
            low,
            Vec3::new(
                a.x.max(b.x) + 0.02,
                a.y.max(b.y) + 0.95,
                a.z.max(b.z) + 0.02,
            ),
        );
    };
    rail(
        site,
        Vec3::new(left, 0.0, start - 0.02),
        Vec3::new(left, landing, end),
    );
    rail(site, flat[0], flat[1]);
    rail(
        site,
        Vec3::new(1.38, landing, end),
        Vec3::new(1.38, UP, start),
    );
    rail(site, top[0], Vec3::new(1.33, UP, start + 0.05));
    // Nobody walks under the second flight.
    site.solid(Vec3::new(1.42, 0.0, end), Vec3::new(2.4, 1.55, start - 0.9));
    Ok(())
}
