//! What stands in the nave and in the aisles: doors, pews, a pulpit, a font, a tomb, statues, the
//! organ, and what one sees through the open door.

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{Affine3A, Vec2, Vec3};

use super::super::building::{Laid, laid};
use super::super::{Kind, Site, Solid};
use super::candles::flames;
use super::*;
use crate::craft::noise::Dice;
use crate::craft::*;
use crate::{LightError, Mesh};

type Done = Result<(), LightError>;

pub(super) fn nave(site: &mut Site, s: &Skins, seed: u32) -> Done {
    doors(site, s)?;
    outside(site, s, seed)?;
    pews(site, s, seed)?;
    pulpit(site, s)?;
    font(site, s)?;
    tomb(site, s)?;
    statues(site, s, seed)?;
    organ(site, s)?;
    tablets(site, s)
}

fn v(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

/// Two doors of oak boards with straps of iron, that open to the outside.
fn doors(site: &mut Site, s: &Skins) -> Done {
    let (wide, high) = (DOOR.x / 2.0 - 0.0045, LINTEL - 0.016);
    let mut leaf = Assembly::new();
    for i in 0..7 {
        let one = wide / 7.0;
        leaf.add(
            s.old_oak,
            rounded(
                Vec3::new(high, one - 0.003, 0.062 - 0.001 * (i % 2) as f32),
                0.004,
            )
            .shifted(v(0.9 * i as f32, 0.31 * i as f32))
            .placed(
                at(one * (i as f32 + 0.5), high / 2.0, 0.0) * Affine3A::from_rotation_z(FRAC_PI_2),
            ),
        );
    }
    // Boards across, inside of the leaf, so that no light comes through the joints.
    leaf.add(
        s.old_oak,
        rounded(Vec3::new(wide - 0.004, high - 0.004, 0.022), 0.002).placed(at(
            wide / 2.0,
            high / 2.0,
            0.0,
        )),
    );
    let spiral = |turn: f32| {
        let path: Vec<Vec3> = (0..=26)
            .map(|i| {
                let t = i as f32 / 26.0;
                let (sin, cos) = libm::sincosf(turn * (0.2 + 5.2 * t));
                let r = 0.115 * (1.0 - 0.82 * t);
                Vec3::new(r * sin, turn * (0.115 - r * cos), 0.0)
            })
            .collect();
        tube(&path, |t| 0.0105 - 0.004 * t, 8)
    };
    let stud = lathe(
        &[
            v(0.0, 0.0),
            v(0.014, 0.0),
            v(0.012, 0.006),
            v(0.006, 0.010),
            v(0.0, 0.011),
        ],
        10,
        0.8,
    );
    let mut studs = vec![];
    for face in [-1.0_f32, 1.0] {
        let side = |x: f32, y: f32, out: f32| at(x, y, face * (0.031 + out));
        for (k, y) in [0.42, 1.72, 3.0].into_iter().enumerate() {
            leaf.add(
                s.iron,
                rounded(Vec3::new(wide * 0.80, 0.062, 0.010), 0.003).placed(side(
                    wide * 0.40 + 0.01,
                    y,
                    0.0045 + 0.0004 * k as f32,
                )),
            );
            for turn in [-1.0_f32, 1.0] {
                for x in [0.80, 0.42] {
                    leaf.add(
                        s.iron,
                        spiral(turn).placed(side(wide * x, y + turn * 0.012, 0.007)),
                    );
                }
            }
            for i in 0..5 {
                studs.push(
                    side(0.09 + 0.21 * i as f32, y, 0.0085)
                        * Affine3A::from_rotation_x(face * FRAC_PI_2),
                );
            }
        }
        for y in [0.12, 1.07, 2.36, 3.33] {
            for i in 0..7 {
                studs.push(
                    side(wide / 7.0 * (i as f32 + 0.5), y, -0.001)
                        * Affine3A::from_rotation_x(face * FRAC_PI_2),
                );
            }
        }
        // A plate with a ring to pull at.
        leaf.add(
            s.iron,
            extrude(&circle(0.062, 24), 0.007, 0.4).placed(side(wide - 0.13, 1.14, 0.0025)),
        );
        leaf.add(
            s.iron,
            ring(0.058, 0.0068, 30, 8)
                .placed(side(wide - 0.13, 1.095, 0.016) * Affine3A::from_rotation_x(FRAC_PI_2)),
        );
        leaf.add(
            s.iron,
            rounded(Vec3::new(0.020, 0.034, 0.030), 0.005).placed(side(wide - 0.13, 1.152, 0.0145)),
        );
    }
    leaf.copies(s.iron, stud, studs);
    let solid = Some(Vec3::new(wide, high, 0.12));
    for (name, x, closed, open) in [
        ("north door", -DOOR.x / 2.0 + 0.003, 0.0, -98.0),
        ("south door", DOOR.x / 2.0 - 0.003, 180.0, 278.0),
    ] {
        site.hinged(
            (name, Kind::Door),
            leaf.clone(),
            None,
            at(x, 0.008, 0.40),
            (closed, open),
            solid,
        )?;
    }
    // The threshold.
    site.kit.set(
        s.stone,
        rounded_between(
            Vec3::new(-DOOR.x / 2.0 - 0.04, -0.15, 0.62),
            Vec3::new(DOOR.x / 2.0 + 0.04, 0.004, 1.62),
            0.015,
        ),
        Affine3A::IDENTITY,
    )?;
    Ok(())
}

/// A path to the door between two rows of trees, and old graves in the grass.
fn outside(site: &mut Site, s: &Skins, seed: u32) -> Done {
    let y = -0.12;
    let mut all = Assembly::new();
    let [slabs, _] = laid(
        v(-2.0, 1.64),
        v(2.0, 44.0),
        y,
        0.05,
        Laid::Slabs(0.42),
        seed ^ 21,
    );
    for slab in slabs {
        all.add(s.dark_stone, slab);
    }
    all.add(
        s.lawn,
        rounded_between(
            Vec3::new(-2.02, y - 0.3, 1.61),
            Vec3::new(2.02, y - 0.02, 44.0),
            0.001,
        ),
    );
    for (a, b) in [(-60.0, -2.04), (2.04, 60.0)] {
        all.add(
            s.lawn,
            rounded_between(
                Vec3::new(a, y - 0.3, 1.22),
                Vec3::new(b, y - 0.006, 78.0),
                0.001,
            ),
        );
    }
    let mut dice = Dice::new(seed ^ 0x77);
    let stone = |high: f32| {
        let hole = Hole::arched(-0.27, 0.0, 0.54, high, Arch::Pointed);
        let mut line = vec![v(-0.27, -0.2)];
        line.extend(hole.bow(8));
        line.push(v(0.27, -0.2));
        line.reverse();
        extrude(&line, 0.09, 0.4)
    };
    for i in 0..14 {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let place = at(
            side * (3.4 + 1.9 * (i / 2 % 3) as f32 + dice.about(0.3)),
            y,
            6.0 + 3.1 * (i / 2) as f32 + dice.about(0.6),
        ) * Affine3A::from_rotation_y(dice.about(0.10))
            * Affine3A::from_rotation_x(dice.about(0.09))
            * Affine3A::from_rotation_z(dice.about(0.06));
        all.add(
            s.stone,
            stone(0.78 + 0.12 * (i % 4) as f32)
                .shifted(v(i as f32 * 0.7, 0.0))
                .placed(place),
        );
    }
    site.kit.build(all, Affine3A::IDENTITY)?;
    let mut trees = vec![];
    for i in 0..2 {
        let growth = Growth {
            high: 9.5 + 1.5 * i as f32,
            wide: 6.4,
            bare: 2.7,
            trunk: 0.21,
            leaves: 9_500,
            leaf: 0.19,
        };
        let (wood, leaves) = tree(&growth, seed ^ (90 + i));
        let mut one = Assembly::new();
        one.add(s.bark, wood);
        one.add(s.leaves, leaves);
        trees.push(site.kit.model(one)?);
    }
    for i in 0..12 {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let place = at(
            side * (8.6 + dice.about(0.5)),
            y,
            9.0 + 7.6 * (i / 2) as f32 + dice.about(0.8),
        ) * Affine3A::from_rotation_y(dice.unit() * TAU)
            * Affine3A::from_scale(Vec3::splat(dice.within(0.88, 1.12)));
        site.kit.put(&trees[(i / 2 + i) % 2], place);
    }
    let mut patches = vec![];
    for i in 0..3 {
        let mut one = Assembly::new();
        one.add(s.leaves, grass(1_300, 0.085, seed ^ (31 + i)));
        patches.push(site.kit.model(one)?);
    }
    for i in 0..110 {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let (row, k) = (i / 2 % 5, i / 10);
        let place = at(
            side * (2.55 + 1.0 * row as f32),
            y - 0.008,
            2.3 + 1.0 * k as f32,
        ) * Affine3A::from_rotation_y(FRAC_PI_2 * dice.below(4) as f32);
        site.kit.put(&patches[i % 3], place);
    }
    site.solid(Vec3::new(-60.0, y - 1.0, 0.0), Vec3::new(60.0, y, 78.0));
    site.solid(
        Vec3::new(-DOOR.x / 2.0, -0.5, 0.0),
        Vec3::new(DOOR.x / 2.0, 0.0, 1.62),
    );
    for side in [-1.0_f32, 1.0] {
        // Nobody walks around the church.
        site.solid(
            Vec3::new((side * 11.0).min(side * 60.0), -1.0, 1.0),
            Vec3::new((side * 11.0).max(side * 60.0), 3.0, 78.0),
        );
    }
    site.solid(Vec3::new(-60.0, -1.0, 40.0), Vec3::new(60.0, 3.0, 41.0));
    Ok(())
}

/// The end of a bench, seen from its side, with the back of the bench at the right.
fn bench_end() -> Vec<Vec2> {
    let mut line = vec![v(0.245, 0.0)];
    line.extend(curve(
        &[
            v(0.245, 0.62),
            v(0.235, 0.86),
            v(0.205, 0.985),
            v(0.150, 1.03),
            v(0.095, 1.00),
            v(0.055, 0.90),
            v(0.020, 0.78),
            v(-0.060, 0.705),
            v(-0.165, 0.695),
            v(-0.225, 0.65),
            v(-0.245, 0.56),
            v(-0.245, 0.40),
        ],
        4,
    ));
    line.push(v(-0.245, 0.0));
    line
}

/// A pew for six people who look towards `-z`, `long` metres wide around the origin.
fn pew(long: f32, s: &Skins, seed: u32) -> Assembly {
    let mut all = Assembly::new();
    let mut dice = Dice::new(seed);
    let side = Affine3A::from_rotation_y(-FRAC_PI_2);
    for (i, x) in [-long / 2.0, long / 2.0].into_iter().enumerate() {
        let end = extrude(&bench_end(), 0.058, 0.5).shifted(v(0.4 * i as f32, 0.3 * i as f32));
        all.add(s.old_oak, end.across_grain().placed(at(x, 0.0, 0.0) * side));
        let hole = Hole::arched(-0.115, 0.13, 0.23, 0.46, Arch::Pointed);
        for face in [-1.0_f32, 1.0] {
            let place =
                at(x + face * 0.029, 0.0, 0.0) * Affine3A::from_rotation_y(face * FRAC_PI_2);
            all.add(
                s.old_oak,
                hood(&hole, 0.13, 0.0, &circle(0.0075, 8)).placed(place),
            );
            all.add(
                s.old_oak,
                hood(&hole, 0.13, 0.026, &circle(0.0045, 8)).placed(place),
            );
            all.add(
                s.old_oak,
                rounded(Vec3::new(0.30, 0.014, 0.016), 0.004).placed(place * at(0.0, 0.127, 0.001)),
            );
        }
        all.add(s.old_oak, finial(0.20).at(x, 1.018, 0.148));
    }
    let wide = long - 0.05;
    let mut board = |size: Vec3, place: Affine3A| {
        let shift = v(dice.unit() * 2.0, dice.unit() * 2.0);
        all.add(s.old_oak, rounded(size, 0.005).shifted(shift).placed(place));
    };
    // Seat, back with a rail, and a front board below the seat.
    board(
        Vec3::new(wide, 0.032, 0.40),
        at(0.0, 0.442, -0.025) * Affine3A::from_rotation_x(0.05),
    );
    let back = at(0.0, 0.665, 0.190) * Affine3A::from_rotation_x(0.12);
    board(Vec3::new(wide, 0.43, 0.022), back);
    board(
        Vec3::new(wide + 0.002, 0.062, 0.042),
        back * at(0.0, 0.232, 0.0),
    );
    board(Vec3::new(wide, 0.115, 0.024), at(0.0, 0.372, -0.175));
    for k in 1..4 {
        let x = wide * (k as f32 / 4.0 - 0.5);
        board(Vec3::new(0.034, 0.42, 0.31), at(x, 0.215, -0.01));
        board(Vec3::new(0.060, 0.41, 0.010), back * at(x, -0.002, -0.0135));
    }
    // Behind the back: a shelf for the books of those who sit there, and a board to kneel on.
    board(Vec3::new(wide, 0.018, 0.155), at(0.0, 0.742, 0.292));
    board(Vec3::new(wide, 0.040, 0.014), at(0.0, 0.757, 0.369));
    board(Vec3::new(wide - 0.08, 0.030, 0.165), at(0.0, 0.150, 0.50));
    for k in [-0.44, 0.0, 0.44] {
        board(Vec3::new(0.045, 0.138, 0.13), at(k * wide, 0.068, 0.50));
        board(
            Vec3::new(0.030, 0.115, 0.105),
            at((k * 0.9 + 0.02) * wide, 0.6825, 0.268),
        );
    }
    all.add(
        s.leather,
        soft(Vec3::new(wide - 0.12, 0.052, 0.155), 0.014, 0.008, seed).at(0.0, 0.190, 0.50),
    );
    let mut dice = Dice::new(seed ^ 5);
    for k in 0..6 {
        if dice.chance(0.8) {
            let x = wide * ((k as f32 + 0.5) / 6.0 - 0.5) + dice.about(0.07);
            let size = Vec3::new(dice.within(0.024, 0.030), 0.165, 0.112);
            let which = [3, 3, 3, 9, 14][dice.below(5)];
            all.include(
                lying_book(size, which, s.books, s.page),
                at(x, 0.7512, 0.296) * Affine3A::from_rotation_y(FRAC_PI_2 + dice.about(0.12)),
            );
        }
    }
    all
}

/// Where the first row stands, and how far it is to the next.
const ROWS_AT: f32 = -13.0;
const ROW: f32 = 0.98;

fn pews(site: &mut Site, s: &Skins, seed: u32) -> Done {
    let long = 2.95;
    let mut models = vec![];
    for i in 0..3 {
        models.push(site.kit.model(pew(long, s, seed ^ (50 + i)))?);
    }
    for row in 0..9_usize {
        let z = ROWS_AT - ROW * row as f32;
        for side in [-1.0_f32, 1.0] {
            let x = side * (0.86 + long / 2.0);
            let which = (row * 2 + usize::from(side > 0.0)) % 3;
            site.kit.put(&models[which], at(x, 0.0, z));
            site.solid(
                Vec3::new(x - long / 2.0 - 0.03, 0.0, z - 0.25),
                Vec3::new(x + long / 2.0 + 0.03, 0.95, z + 0.25),
            );
        }
    }
    // Something that somebody forgot.
    let z = ROWS_AT - ROW * 7.0;
    site.loose(
        "hymn book",
        lying_book(Vec3::new(0.028, 0.165, 0.112), 3, s.books, s.page),
        at(-1.32, 0.4632, z - 0.05)
            * Affine3A::from_rotation_y(0.7)
            * Affine3A::from_rotation_x(0.0),
        0.3,
        Vec3::new(0.112, 0.028, 0.165),
    )
}

/// Eight sides around the origin, whose flat faces look along the axes, `half` metres away. The lines are
/// those of [`lathe`].
fn eight(line: &[Vec2]) -> Mesh {
    let turn = Affine3A::from_rotation_y(TAU / 16.0);
    let line: Vec<Vec2> = line.iter().map(|p| v(p.x / 0.923_879_5, p.y)).collect();
    facets(&lathe(&line, 8, 0.45)).placed(turn)
}

/// A pulpit at a pier in the north, with stairs that wind around it, and a roof that throws the voice
/// down.
fn pulpit(site: &mut Site, s: &Skins) -> Done {
    let pier = Vec3::new(-AXIS, 0.0, -4.0 * BAY);
    let middle = pier + Vec3::new(1.52, 0.0, 0.42);
    let floor = 1.55;
    let mut all = Assembly::new();
    let foot = [
        [0.0, -0.01],
        [0.42, -0.01],
        [0.42, 0.10],
        [0.38, 0.14],
        [0.30, 0.17],
        [0.24, 0.25],
        [0.17, 0.29],
        [0.15, 0.36],
        [0.15, 0.86],
        [0.19, 0.90],
        [0.16, 0.94],
        [0.20, 1.06],
        [0.34, 1.22],
        [0.52, 1.33],
        [0.56, 1.36],
        [0.56, 1.42],
        [0.62, 1.46],
        [0.62, floor],
        [0.0, floor],
    ]
    .map(Vec2::from);
    all.add(s.stone, eight(&foot));
    let wide = 2.0 * 0.60 * 0.414_213_56;
    let hole = Hole::arched(0.075, 0.12, wide - 0.15, 0.70, Arch::Pointed);
    let panel = pierced(v(wide - 0.004, 0.94), 0.045, &[hole]);
    for i in 0..8 {
        let turn = Affine3A::from_rotation_y(i as f32 * TAU / 8.0);
        // A column at each corner.
        let post = [
            [0.0, 0.0],
            [0.040, 0.0],
            [0.040, 0.05],
            [0.026, 0.07],
            [0.024, 0.78],
            [0.034, 0.80],
            [0.028, 0.83],
            [0.044, 0.92],
            [0.044, 0.945],
            [0.0, 0.945],
        ]
        .map(Vec2::from);
        let far = 0.60 / 0.923_879_5;
        all.add(
            s.marble,
            lathe(&post, 14, 0.6).placed(
                Affine3A::from_rotation_y((i as f32 + 0.5) * TAU / 8.0)
                    * at(0.0, floor - 0.001, far),
            ),
        );
        // One side is open for the stairs.
        if i == 5 {
            continue;
        }
        all.add(
            s.stone,
            panel
                .clone()
                .shifted(v(i as f32 * 0.6, 0.0))
                .placed(turn * at(0.002 - wide / 2.0, floor - 0.002 - 0.0004 * i as f32, 0.58)),
        );
        all.add(
            s.red_silk,
            rounded(Vec3::new(wide - 0.06, 0.86, 0.012), 0.002)
                .placed(turn * at(0.0, floor + 0.46, 0.566)),
        );
        let bow = Hole::arched(-(wide - 0.15) / 2.0, 0.12, wide - 0.15, 0.70, Arch::Pointed);
        all.add(
            s.gilding,
            hood(&bow, 0.12, 0.004, &circle(0.009, 8)).placed(turn * at(0.0, floor, 0.603)),
        );
        let rail = [
            [-0.06, 0.0],
            [0.05, 0.0],
            [0.06, 0.02],
            [0.045, 0.04],
            [0.055, 0.065],
            [0.03, 0.085],
            [-0.05, 0.085],
            [-0.06, 0.07],
        ]
        .map(Vec2::from);
        let half = wide / 2.0 + 0.02;
        all.add(
            s.walnut,
            sweep(
                &[Vec3::new(-half, 0.0, 0.0), Vec3::new(half, 0.0, 0.0)],
                &rail,
                Vec3::Y,
                0.4,
            )
            .placed(turn * at(0.0, floor + 0.936 + 0.0006 * (i % 2) as f32, 0.585)),
        );
    }
    let figures = [Hands::Book, Hands::Staff, Hands::Blessing];
    for (k, i) in [7, 0, 1].into_iter().enumerate() {
        let [body, head] = figure(
            Figure {
                hands: figures[k],
                beard: true,
                seed: 60 + k as u32,
            },
            0.026,
        );
        let place = Affine3A::from_rotation_y(i as f32 * TAU / 8.0)
            * at(0.0, floor + 0.13, 0.600)
            * Affine3A::from_scale(Vec3::splat(0.335));
        all.add(s.gilding, body.placed(place));
        all.add(s.gilding, head.placed(place));
    }
    // The roof over it.
    let roof = [
        [0.0, 4.02],
        [0.70, 4.02],
        [0.72, 4.05],
        [0.68, 4.09],
        [0.74, 4.15],
        [0.78, 4.22],
        [0.76, 4.25],
        [0.60, 4.28],
        [0.36, 4.42],
        [0.16, 4.62],
        [0.10, 4.72],
        [0.0, 4.72],
    ]
    .map(Vec2::from);
    all.add(s.walnut, eight(&roof));
    all.add(s.gilding, finial(0.34).at(0.0, 4.70, 0.0));
    let leaf = crocket(0.15);
    let mut places = vec![];
    for i in 0..8 {
        for k in 0..4 {
            places.push(
                Affine3A::from_rotation_y(i as f32 * TAU / 8.0)
                    * at((k as f32 - 1.5) * 0.15, 4.245, 0.735),
            );
        }
    }
    all.copies(s.gilding, leaf, places);
    let turn = libm::atan2f(1.52, 0.42).to_degrees();
    let place = turned(middle.x, 0.0, middle.z, turn);
    site.kit.build(all, place)?;
    // The roof hangs at the pier, and people read by a candle.
    let mut stairs = Assembly::new();
    let back = Vec3::new(-1.0, 0.0, -0.28).normalize();
    stairs.add(
        s.iron,
        tube(
            &[
                middle + Vec3::Y * 4.45 + back * 0.2,
                middle + Vec3::Y * 4.62 + back * 0.95,
            ],
            |_| 0.02,
            8,
        ),
    );
    let on = |turn: f32, r: f32| {
        let (sin, cos) = libm::sincosf(turn.to_radians());
        v(r * cos, r * sin)
    };
    let (inner, outer) = (0.80, 1.74);
    const STEPS: usize = 9;
    let first = 53.0;
    let each = 14.0;
    let mut rail = vec![];
    let baluster = lathe(
        &[
            [0.0, 0.0],
            [0.017, 0.0],
            [0.017, 0.03],
            [0.009, 0.05],
            [0.009, 0.44],
            [0.017, 0.47],
            [0.009, 0.50],
            [0.009, 0.90],
            [0.0, 0.90],
        ]
        .map(Vec2::from),
        10,
        0.6,
    );
    let mut places = vec![];
    for i in 0..STEPS {
        let top = floor - 0.02 - 0.155 * i as f32;
        let (a, b) = (
            first + each * i as f32,
            first + each * (i + 1) as f32 - 0.05,
        );
        let mut line: Vec<Vec2> = (0..=4)
            .map(|k| on(a + (b - a) * k as f32 / 4.0, outer))
            .collect();
        line.extend((0..=2).map(|k| on(b - (b - a) * k as f32 / 2.0, inner)));
        // The outline is seen from below, so that its thickness goes up.
        let step = extrude(&line, top + 0.02 + 0.003 * i as f32, 0.4)
            .placed(Affine3A::from_rotation_x(FRAC_PI_2))
            .at(0.0, (top - 0.02 - 0.003 * i as f32) / 2.0, 0.0);
        stairs.add(
            s.stone,
            step.shifted(v(0.4 * i as f32, 0.2)).at(pier.x, 0.0, pier.z),
        );
        let p = on((a + b) / 2.0, outer - 0.06);
        places.push(at(pier.x + p.x, top - 0.002, pier.z + p.y));
        rail.push(Vec3::new(pier.x + p.x, top + 0.905, pier.z + p.y));
        let q = on((a + b) / 2.0, (inner + outer) / 2.0);
        let mut solid = Solid::new(Vec3::ZERO, Vec3::new(0.48, top + 0.5, 1.0));
        solid.put(
            turned(pier.x + q.x, 0.0, pier.z + q.y, 90.0 - (a + b) / 2.0),
            Vec3::new(0.0, (top - 0.5) / 2.0, 0.0),
        );
        site.walk.solids.push(solid);
    }
    stairs.copies(s.iron, baluster, places);
    stairs.add(s.walnut, tube(&curve(&rail, 4), |_| 0.026, 12));
    site.kit.build(stairs, Affine3A::IDENTITY)?;
    let mut solid = Solid::new(Vec3::ZERO, Vec3::new(1.2, floor + 0.5, 1.2));
    solid.put(place, Vec3::new(0.0, (floor - 0.5) / 2.0, 0.0));
    site.walk.solids.push(solid);
    // Sides that keep people in.
    for i in [0, 1, 2, 3, 6, 7] {
        let mut solid = Solid::new(Vec3::ZERO, Vec3::new(0.5, 1.0, 0.06));
        solid.put(
            place * Affine3A::from_rotation_y(i as f32 * TAU / 8.0),
            Vec3::new(0.0, floor + 0.5, 0.62),
        );
        site.walk.solids.push(solid);
    }
    let front = place * at(0.0, floor + 1.022, 0.585);
    let light = candle(0.10, 0.014, s.wax, s.wick, 7);
    let mut stick = candlestick(0.13, s.brass);
    stick.include(light.body, at(0.0, 0.125, 0.0));
    let lights = light
        .lights
        .iter()
        .map(|l| at(0.0, 0.125, 0.0) * *l)
        .collect();
    flames(
        site,
        "pulpit candle",
        stick,
        lights,
        front * at(0.20, 0.0, 0.0),
    )?;
    let mut book = open_book(s.page, s.leather);
    book = book.moved_by(Affine3A::from_rotation_y(std::f32::consts::PI));
    site.loose(
        "sermon book",
        book,
        front * at(-0.06, 0.0, -0.01) * Affine3A::from_scale(Vec3::splat(0.72)),
        0.8,
        Vec3::new(0.22, 0.03, 0.16),
    )
}

/// A font for baptisms with eight sides, and water in it.
fn font(site: &mut Site, s: &Skins) -> Done {
    let place = at(-7.75, 0.0, -3.0);
    let mut all = Assembly::new();
    let step = [
        [0.0, -0.01],
        [0.82, -0.01],
        [0.82, 0.13],
        [0.80, 0.15],
        [0.0, 0.15],
    ]
    .map(Vec2::from);
    all.add(s.pale_floor, eight(&step));
    let body = [
        [0.0, 0.148],
        [0.42, 0.148],
        [0.42, 0.24],
        [0.38, 0.27],
        [0.36, 0.31],
        [0.27, 0.35],
        [0.25, 0.40],
        [0.25, 0.60],
        [0.28, 0.63],
        [0.26, 0.66],
        [0.36, 0.74],
        [0.50, 0.80],
        [0.52, 0.82],
        [0.52, 1.10],
        [0.55, 1.12],
        [0.55, 1.17],
        [0.53, 1.19],
        [0.44, 1.19],
        [0.43, 1.18],
        [0.41, 0.98],
        [0.30, 0.90],
        [0.0, 0.88],
    ]
    .map(Vec2::from);
    all.add(s.marble, eight(&body));
    let water = [
        [0.0, 0.878],
        [0.31, 0.898],
        [0.4105, 0.978],
        [0.4242, 1.112],
        [0.0, 1.112],
    ]
    .map(Vec2::from);
    all.add(s.water, eight(&water));
    // Arches on its sides.
    for i in 0..8 {
        let turn = Affine3A::from_rotation_y(i as f32 * TAU / 8.0);
        for side in [-1.0_f32, 1.0] {
            let hole = Hole::arched(side * 0.10 - 0.075, 0.0, 0.15, 0.22, Arch::Pointed);
            all.add(
                s.marble,
                hood(&hole, 0.0, 0.0, &circle(0.010, 8))
                    .placed(turn * at(0.0, 0.845, 0.520 + 0.0004 * side)),
            );
        }
        all.add(s.gilding, crocket(0.10).placed(turn * at(0.0, 0.70, 0.345)));
    }
    site.kit.build(all, place)?;
    site.solid(Vec3::new(-8.55, 0.0, -3.8), Vec3::new(-6.95, 0.15, -2.2));
    site.solid(Vec3::new(-8.25, 0.0, -3.5), Vec3::new(-7.25, 1.2, -2.5));
    site.loose(
        "silver shell",
        {
            let mut all = Assembly::new();
            all.add(s.silver, bowl(0.055, 0.022));
            all
        },
        place * at(0.485, 1.1905, 0.02) * Affine3A::from_scale(Vec3::splat(0.72)),
        0.1,
        Vec3::new(0.08, 0.02, 0.08),
    )
}

/// A tomb of white and black marble in the south aisle, where the colours of the windows fall on it.
/// Somebody lies on it, with folded hands.
fn tomb(site: &mut Site, s: &Skins) -> Done {
    let mut all = Assembly::new();
    let base = |size: Vec3, y: f32, edge: f32| rounded(size, edge).at(0.0, y + size.y / 2.0, 0.0);
    all.add(
        s.black_marble,
        base(Vec3::new(1.16, 0.12, 2.56), -0.004, 0.012),
    );
    all.add(s.marble, base(Vec3::new(1.06, 0.10, 2.46), 0.114, 0.02));
    all.add(
        s.black_marble,
        base(Vec3::new(0.86, 0.56, 2.26), 0.20, 0.003),
    );
    all.add(
        s.black_marble,
        base(Vec3::new(1.12, 0.10, 2.52), 0.80, 0.022).shifted(v(0.6, 0.7)),
    );
    // Arches along the sides, with small mourners in them.
    let arches = |long: f32, count: u32| {
        let one = (long - 0.06) / count as f32;
        let holes: Vec<Hole> = (0..count)
            .map(|i| {
                Hole::arched(
                    0.03 + one * i as f32 + 0.035,
                    0.05,
                    one - 0.07,
                    0.46,
                    Arch::Pointed,
                )
            })
            .collect();
        pierced(v(long, 0.60), 0.045, &holes)
    };
    for (turn, long, count, out) in [
        (90.0, 2.38, 7, 0.475),
        (-90.0, 2.38, 7, 0.475),
        (0.0, 0.946, 3, 1.165),
        (180.0, 0.946, 3, 1.165),
    ] {
        let place = turned(0.0, 0.0, 0.0, turn);
        all.add(
            s.marble,
            arches(long, count).placed(place * at(-long / 2.0, 0.2065 + turn.abs() * 1e-5, out)),
        );
    }
    let mut mourners = vec![];
    for k in 0..7 {
        for turn in [90.0, -90.0] {
            mourners.push(
                turned(0.0, 0.0, 0.0, turn)
                    * at((k as f32 - 3.0) * 0.3314, 0.255, 0.445)
                    * Affine3A::from_scale(Vec3::splat(0.225)),
            );
        }
    }
    let parts = figure(
        Figure {
            hands: Hands::Praying,
            beard: false,
            seed: 71,
        },
        0.036,
    );
    for part in parts {
        all.copies(s.marble, part, mourners.clone());
    }
    // The figure lies with its head in the west.
    let lies = turned(0.0, 1.045, 0.76, 180.0)
        * Affine3A::from_rotation_x(-FRAC_PI_2)
        * at(0.0, -1.52, 0.0)
        * Affine3A::from_scale(Vec3::splat(0.98));
    let [body, head] = figure(
        Figure {
            hands: Hands::Praying,
            beard: true,
            seed: 72,
        },
        0.0135,
    );
    all.add(s.marble, body.placed(lies));
    all.add(s.marble, head.placed(lies));
    all.add(
        s.marble,
        cushion(Vec3::new(0.56, 0.14, 0.40), 0.03, 4).at(0.0, 0.955, 0.86),
    );
    all.add(
        s.marble,
        rounded(Vec3::new(0.46, 0.20, 0.10), 0.03).at(0.0, 0.985, -0.80),
    );
    let place = at(6.95, 0.0, -14.9);
    site.kit.build(all, place)?;
    site.solid(Vec3::new(6.36, 0.0, -16.2), Vec3::new(7.54, 1.2, -13.6));
    // Candles at its corners.
    for (i, (x, z)) in [(-0.86, -1.45), (0.86, -1.45), (-0.86, 1.45), (0.86, 1.45)]
        .into_iter()
        .enumerate()
    {
        let (body, lights) = super::candles::tall_candle(1.18, s, i as u32);
        flames(
            site,
            &format!("tomb candle {}", i + 1),
            body,
            lights,
            place * at(x, 0.0, z),
        )?;
    }
    Ok(())
}

/// Saints at the piers, on consoles and under small roofs.
fn statues(site: &mut Site, s: &Skins, seed: u32) -> Done {
    let mut stand = Assembly::new();
    let console = [
        [0.0, 2.02],
        [0.03, 2.03],
        [0.06, 2.10],
        [0.05, 2.14],
        [0.10, 2.18],
        [0.17, 2.30],
        [0.26, 2.40],
        [0.29, 2.42],
        [0.29, 2.47],
        [0.27, 2.50],
        [0.0, 2.50],
    ]
    .map(Vec2::from);
    stand.add(s.stone, eight(&console));
    let leaves = (0..8)
        .map(|i| Affine3A::from_rotation_y(i as f32 * TAU / 8.0) * at(0.0, 2.19, 0.10))
        .collect();
    stand.copies(s.stone, crocket(0.17), leaves);
    let roof = [
        [0.0, 4.10],
        [0.06, 4.13],
        [0.20, 4.12],
        [0.27, 4.06],
        [0.30, 4.06],
        [0.30, 4.17],
        [0.27, 4.20],
        [0.18, 4.23],
        [0.08, 4.46],
        [0.05, 4.62],
        [0.0, 4.62],
    ]
    .map(Vec2::from);
    stand.add(s.stone, eight(&roof));
    stand.add(s.stone, finial(0.20).at(0.0, 4.60, 0.0));
    for i in 0..8 {
        let gable = Affine3A::from_rotation_y(i as f32 * TAU / 8.0) * at(0.0, 4.16, 0.295);
        stand.add(s.stone, crocket(0.10).placed(gable));
    }
    let stand = site.kit.model(stand)?;
    let mut saints = vec![];
    for (k, (hands, beard)) in [
        (Hands::Book, true),
        (Hands::Praying, false),
        (Hands::Staff, true),
        (Hands::Blessing, true),
    ]
    .into_iter()
    .enumerate()
    {
        let mut one = Assembly::new();
        let [body, head] = figure(
            Figure {
                hands,
                beard,
                seed: seed ^ (80 + k as u32),
            },
            0.015,
        );
        one.add(s.stone, body);
        one.add(s.stone, head);
        if hands == Hands::Staff {
            one.add(
                s.gilding,
                tube(
                    &[Vec3::new(-0.285, 0.0, 0.14), Vec3::new(-0.285, 1.78, 0.14)],
                    |_| 0.0115,
                    10,
                ),
            );
            let crook: Vec<Vec3> = (0..=30)
                .map(|i| {
                    let t = i as f32 / 30.0;
                    let (sin, cos) = libm::sincosf(-FRAC_PI_2 - 7.5 * t);
                    let r = 0.095 * (1.0 - 0.72 * t);
                    Vec3::new(-0.285 + 0.095 + r * sin, 1.775 + r * cos, 0.14)
                })
                .collect();
            one.add(s.gilding, tube(&crook, |t| 0.0115 - 0.005 * t, 10));
        }
        let halo = lathe(
            &[
                v(0.0, -0.004),
                v(0.145, -0.004),
                v(0.155, 0.0),
                v(0.145, 0.005),
                v(0.0, 0.003),
            ],
            40,
            0.5,
        );
        one.add(
            s.gilding,
            halo.placed(at(0.0, 1.61, -0.115) * Affine3A::from_rotation_x(FRAC_PI_2)),
        );
        saints.push(site.kit.model(one)?);
    }
    for (i, z) in [-6.0_f32, -12.0, -18.0].into_iter().enumerate() {
        for side in [-1.0_f32, 1.0] {
            let place = turned(side * 4.06, 0.0, z, -side * 90.0);
            site.kit.put(&stand, place);
            let which = (2 * i + usize::from(side > 0.0)) % 4;
            site.kit.put(
                &saints[which],
                place * at(0.0, 2.498, 0.02) * Affine3A::from_scale(Vec3::splat(0.86)),
            );
        }
    }
    Ok(())
}

/// A pipe of an organ, `long` metres high with its foot at the origin. Its mouth is towards `z`.
fn pipe(long: f32, radius: f32, tin: Skin, dark: Skin) -> Assembly {
    let mut all = Assembly::new();
    let foot = 0.22 + radius * 1.5;
    let line = [
        v(0.0, 0.0),
        v(radius * 0.22, 0.0),
        v(radius, foot),
        v(radius, long),
        v(radius * 0.92, long),
        v(radius * 0.92, long - 0.12),
        v(0.0, long - 0.12),
    ];
    all.add(tin, lathe(&line, 24, 0.5));
    all.add(
        dark,
        rounded(Vec3::new(radius * 1.25, radius * 0.42, radius * 0.5), 0.002).at(
            0.0,
            foot + radius * 0.22,
            radius * 0.72,
        ),
    );
    // The upper lip is flat and has a point.
    let lip = [
        v(-radius * 0.64, foot + radius * 0.40),
        v(radius * 0.64, foot + radius * 0.40),
        v(radius * 0.50, foot + radius * 1.6),
        v(0.0, foot + radius * 2.6),
        v(-radius * 0.50, foot + radius * 1.6),
    ];
    all.add(
        tin,
        extrude(&lip, radius * 0.30, 0.4).at(0.0, 0.0, radius * 0.86),
    );
    all
}

/// The organ on a gallery over the door, in two towers beside the round window and small pipes below it.
fn organ(site: &mut Site, s: &Skins) -> Done {
    let (low, high) = (6.12, 6.36);
    let deep = 2.35;
    let half = INNER - 0.012;
    let mut all = Assembly::new();
    all.add(
        s.old_oak,
        rounded_between(
            Vec3::new(-half, low + 0.16, -deep),
            Vec3::new(half, high, -0.004),
            0.004,
        ),
    );
    for i in 0..11 {
        let x = (i as f32 / 10.0 - 0.5) * (2.0 * half - 0.4);
        all.add(
            s.old_oak,
            rounded_between(
                Vec3::new(x - 0.07, low, -deep + 0.12),
                Vec3::new(x + 0.07, low + 0.17, -0.004),
                0.008,
            )
            .shifted(v(i as f32 * 0.37, i as f32 * 0.7)),
        );
    }
    // A beam in front on two posts.
    all.add(
        s.old_oak,
        rounded_between(
            Vec3::new(-half, low - 0.18, -deep + 0.16),
            Vec3::new(half, low + 0.012, -deep + 0.40),
            0.012,
        ),
    );
    let post = [
        [0.0, 0.0],
        [0.20, 0.0],
        [0.20, 0.22],
        [0.15, 0.27],
        [0.12, 0.30],
        [0.105, 0.36],
        [0.10, 5.45],
        [0.13, 5.49],
        [0.105, 5.53],
        [0.14, 5.74],
        [0.20, 5.86],
        [0.20, low - 0.178],
        [0.0, low - 0.178],
    ]
    .map(Vec2::from);
    for x in [-2.55_f32, 2.55] {
        all.add(s.old_oak, eight(&post).at(x, 0.0, -deep + 0.28));
        site.solid(
            Vec3::new(x - 0.2, 0.0, -deep + 0.08),
            Vec3::new(x + 0.2, 6.0, -deep + 0.48),
        );
    }
    // The parapet: panels with arches.
    let count = 11;
    let one = 2.0 * half / count as f32;
    let holes: Vec<Hole> = (0..count)
        .flat_map(|i| {
            [0.0, 1.0].map(|k| {
                Hole::arched(
                    one * i as f32 + 0.07 + k * (one - 0.10) / 2.0,
                    0.10,
                    (one - 0.10) / 2.0 - 0.04,
                    0.62,
                    Arch::Pointed,
                )
            })
        })
        .collect();
    all.add(
        s.walnut,
        pierced(v(2.0 * half - 0.002, 0.86), 0.05, &holes).at(
            -half + 0.001,
            high - 0.012,
            -deep + 0.05,
        ),
    );
    let w = half - 0.002;
    all.add(
        s.red_silk,
        rounded_between(
            Vec3::new(-w, high - 0.02, -deep + 0.078),
            Vec3::new(w, high + 0.80, -deep + 0.095),
            0.002,
        ),
    );
    let rail = [
        [-0.07, 0.0],
        [0.07, 0.0],
        [0.085, 0.03],
        [0.06, 0.05],
        [0.075, 0.08],
        [0.05, 0.10],
        [-0.05, 0.10],
        [-0.07, 0.085],
    ]
    .map(Vec2::from);
    all.add(
        s.walnut,
        sweep(
            &[
                Vec3::new(w - 0.001, 0.0, 0.0),
                Vec3::new(0.001 - w, 0.0, 0.0),
            ],
            &rail,
            Vec3::Y,
            0.4,
        )
        .at(0.0, high + 0.845, -deep + 0.055),
    );
    all.add(
        s.gilding,
        sweep(
            &[
                Vec3::new(w - 0.002, 0.0, 0.0),
                Vec3::new(0.002 - w, 0.0, 0.0),
            ],
            &circle(0.022, 10),
            Vec3::Y,
            1.0,
        )
        .at(0.0, high + 0.03, -deep + 0.02),
    );
    site.kit.build(all, Affine3A::IDENTITY)?;
    // Cases with pipes. Seen from inside, `z` goes away from the wall.
    let place = turned(0.0, high, 0.0, 180.0);
    let mut cases = Assembly::new();
    let mut case = |x: f32, wide: f32, tall: [f32; 2], pipes: u32, middle_high: bool| {
        // Neighbours touch each other, so each stands a little further out than the one before.
        let out = 0.0012 * (x + 4.0);
        let (foot, front) = (0.95 + out, 1.05 + out);
        let turn = at(x, 0.0, 0.0);
        let block = |a: Vec3, b: Vec3, edge: f32| rounded_between(a, b, edge);
        let w = wide / 2.0;
        cases.add(
            s.walnut,
            block(Vec3::new(-w, 0.0, 0.10), Vec3::new(w, foot, front), 0.006).placed(turn),
        );
        for k in 0..2 {
            let mid = (k as f32 - 0.5) * w;
            cases.include(
                panel_front(v(w - 0.08, foot - 0.22), s.walnut),
                turn * at(mid, foot / 2.0, front + 0.022),
            );
        }
        let cornice = [
            [-0.05, 0.0],
            [0.03, 0.0],
            [0.05, 0.03],
            [0.04, 0.05],
            [0.09, 0.09],
            [0.10, 0.12],
            [-0.05, 0.12],
        ]
        .map(Vec2::from);
        let top = tall[0].max(tall[1]) + 0.32;
        for y in [foot - 0.10, top] {
            let path = [
                Vec3::new(-w, y, 0.12 + out),
                Vec3::new(-w, y, front),
                Vec3::new(w, y, front),
                Vec3::new(w, y, 0.12 + out),
            ];
            cases.add(s.walnut, sweep(&path, &cornice, Vec3::Y, 0.4).placed(turn));
        }
        // The back, the sides and the roof.
        cases.add(
            s.walnut,
            block(
                Vec3::new(-w + 0.002, foot - 0.01, 0.14),
                Vec3::new(w - 0.002, top + 0.118, 0.20),
                0.004,
            )
            .placed(turn),
        );
        for side in [-1.0_f32, 1.0] {
            cases.add(
                s.walnut,
                block(
                    Vec3::new(side * w - 0.035, foot - 0.02, 0.13),
                    Vec3::new(side * w + 0.035, top + 0.05, front + 0.02),
                    0.006,
                )
                .placed(turn),
            );
            cases.add(
                s.gilding,
                finial(0.42).placed(turn * at(side * (w - 0.03), top + 0.115, front - 0.02)),
            );
        }
        cases.add(
            s.walnut,
            block(
                Vec3::new(-w + 0.01, top + 0.02, 0.15),
                Vec3::new(w - 0.01, top + 0.116, front),
                0.004,
            )
            .placed(turn),
        );
        let leaves = (0..libm::floorf(wide / 0.13) as u32)
            .map(|k| turn * at(-w + 0.12 + 0.13 * k as f32, top + 0.112, front + 0.05))
            .collect();
        cases.copies(s.gilding, crocket(0.14), leaves);
        // Carved leaves hang between the tops of the pipes and the cornice.
        let step = (wide - 0.09) / pipes as f32;
        for k in 0..pipes {
            let t = (k as f32 + 0.5) / pipes as f32 * 2.0 - 1.0;
            let t = if middle_high { 1.0 - t.abs() } else { t.abs() };
            let long = tall[0] - foot + (tall[1] - tall[0]) * t;
            let bend = if middle_high {
                0.16 * libm::cosf((k as f32 + 0.5 - pipes as f32 / 2.0) / pipes as f32 * 2.6)
            } else {
                0.02
            };
            let x = -w + 0.045 + step * (k as f32 + 0.5);
            cases.include(
                pipe(long, step * 0.46, s.tin, s.wick),
                turn * at(x, foot - 0.002 + 0.0003 * k as f32, front - 0.26 + bend),
            );
            cases.add(
                s.gilding,
                crocket(0.20).placed(
                    turn * at(x, top - 0.02, front - 0.02)
                        * Affine3A::from_rotation_z(std::f32::consts::PI),
                ),
            );
        }
    };
    case(-3.28, 1.50, [4.3, 5.0], 7, true);
    case(3.28, 1.50, [4.3, 5.0], 7, true);
    case(-1.63, 1.66, [2.9, 2.5], 13, false);
    case(1.63, 1.66, [2.9, 2.5], 13, false);
    case(0.0, 1.46, [3.05, 3.4], 9, true);
    site.kit.build(cases, place)?;
    Ok(())
}

/// Tablets for the dead between the windows of the aisles.
fn tablets(site: &mut Site, s: &Skins) -> Done {
    let mut one = Assembly::new();
    one.add(
        s.black_marble,
        rounded(Vec3::new(0.92, 0.70, 0.05), 0.006).at(0.0, 0.42, 0.018),
    );
    let frame = Moulding::Frame.outline(0.075, 0.05);
    one.add(
        s.marble,
        around(v(0.86, 0.64), &frame, true).at(0.0, 0.10, 0.040),
    );
    let pediment = [
        v(-0.56, 0.0),
        v(0.56, 0.0),
        v(0.56, 0.05),
        v(0.0, 0.36),
        v(-0.56, 0.05),
    ];
    one.add(s.marble, extrude(&pediment, 0.10, 0.4).at(0.0, 0.80, 0.045));
    one.add(
        s.gilding,
        ring(0.082, 0.012, 32, 8)
            .placed(at(0.0, 0.935, 0.098) * Affine3A::from_rotation_x(FRAC_PI_2)),
    );
    let shelf = [
        [-0.02, -0.10],
        [0.05, -0.08],
        [0.07, -0.04],
        [0.12, -0.02],
        [0.13, 0.02],
        [-0.02, 0.02],
    ]
    .map(Vec2::from);
    one.add(
        s.marble,
        sweep(
            &[Vec3::new(-0.58, 0.0, 0.0), Vec3::new(0.58, 0.0, 0.0)],
            &shelf,
            Vec3::Y,
            0.4,
        )
        .at(0.0, 0.02, 0.0),
    );
    for x in [-0.42, 0.42] {
        one.add(
            s.marble,
            crocket(0.18)
                .placed(at(x, -0.06, 0.03) * Affine3A::from_rotation_z(std::f32::consts::PI)),
        );
    }
    let one = site.kit.model(one)?;
    // Below the windows.
    for (i, (side, z)) in [
        (1.0_f32, -9.0_f32),
        (-1.0, -9.0),
        (1.0, -21.0),
        (-1.0, -27.0),
        (1.0, -27.0),
    ]
    .into_iter()
    .enumerate()
    {
        let place =
            turned(side * SIDE, 0.56, z, -side * 90.0) * Affine3A::from_scale(Vec3::splat(0.86));
        site.kit.put(&one, place);
        let words = block_with_picture(v(0.80, 0.56), 0.012).at(0.0, 0.42, 0.046);
        site.kit.set(s.epitaphs[i % 3], words, place)?;
    }
    Ok(())
}
