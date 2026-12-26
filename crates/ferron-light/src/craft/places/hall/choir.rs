//! The choir: the altar with its gilded shrine, stalls and screens, a lectern, and small altars at the
//! ends of the aisles.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{Affine3A, Vec2, Vec3};

use super::super::Site;
use super::candles::{altar_lights, flames, tall_candle};
use super::*;
use crate::craft::*;
use crate::{LightError, Mesh};

type Done = Result<(), LightError>;

pub(super) fn choir(site: &mut Site, s: &Skins, seed: u32) -> Done {
    sides(site, s)?;
    screens(site, s)?;
    stalls(site, s, seed)?;
    altar(site, s, seed)?;
    lectern(site, s)?;
    small_altars(site, s)?;
    // A runner from the steps to the altar.
    let size = Vec2::new(1.7, 7.6);
    let rug = thick_sheet([8, 40], size, 0.009, |p| {
        let wave =
            0.0012 * libm::sinf(p.x * 17.0 + 5.0 * libm::sinf(p.y * 9.0)) * libm::sinf(p.y * 41.0);
        Vec3::new((p.x - 0.5) * size.x, 0.0105 + wave, (0.5 - p.y) * size.y)
    });
    site.kit.set(s.carpet, rug, at(0.0, CHOIR, -30.7))?;
    Ok(())
}

fn v(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

/// Low walls at the ends of the steps, and at the open sides of the choir.
fn sides(site: &mut Site, s: &Skins) -> Done {
    for side in [-1.0_f32, 1.0] {
        let x = side * 4.86;
        let mut all = Assembly::new();
        all.add(
            s.stone,
            rounded_between(
                Vec3::new(x - 0.42, -0.03, -26.20),
                Vec3::new(x + 0.42, CHOIR + 0.40, -24.72),
                0.012,
            ),
        );
        all.add(
            s.marble,
            rounded_between(
                Vec3::new(x - 0.46, CHOIR + 0.398, -26.24),
                Vec3::new(x + 0.46, CHOIR + 0.48, -24.68),
                0.02,
            ),
        );
        site.kit.build(all, Affine3A::IDENTITY)?;
        site.solid(
            Vec3::new(x - 0.46, 0.0, -26.24),
            Vec3::new(x + 0.46, CHOIR + 0.9, -24.68),
        );
    }
    Ok(())
}

/// Screens of carved oak between the piers, on walls of stone.
fn screens(site: &mut Site, s: &Skins) -> Done {
    let long = 4.34;
    let mut one = Assembly::new();
    one.add(
        s.stone,
        rounded_between(
            Vec3::new(-long / 2.0 - 0.3, -0.02, -0.17),
            Vec3::new(long / 2.0 + 0.3, CHOIR + 0.62, 0.17),
            0.01,
        ),
    );
    one.add(
        s.marble,
        rounded_between(
            Vec3::new(-long / 2.0 - 0.3, CHOIR + 0.618, -0.21),
            Vec3::new(long / 2.0 + 0.3, CHOIR + 0.68, 0.21),
            0.015,
        ),
    );
    let foot = CHOIR + 0.678;
    let high = 2.10;
    let count = 9;
    let each = (long - 0.10) / count as f32;
    let mut holes = vec![];
    for i in 0..count {
        let x = 0.05 + each * i as f32 + 0.028;
        let wide = each - 0.056;
        holes.push(Hole::arched(x, 0.12, wide, 1.45, Arch::Pointed));
        let half = (wide - 0.04) / 2.0;
        for k in 0..2 {
            holes.push(Hole::arched(
                x + k as f32 * (half + 0.04),
                1.64,
                half,
                0.30,
                Arch::Pointed,
            ));
        }
    }
    one.add(
        s.old_oak,
        pierced(v(long, high), 0.07, &holes).at(-long / 2.0, foot, 0.0),
    );
    for i in 0..count {
        let x = -long / 2.0 + 0.05 + each * (i as f32 + 0.5);
        let wide = each - 0.056;
        let hole = Hole::arched(-wide / 2.0, 0.12, wide, 1.45, Arch::Pointed);
        for face in [0.0_f32, 180.0] {
            let place = at(x, foot, 0.0) * turned(0.0, 0.0, 0.0, face) * at(0.0, 0.0, 0.035);
            one.add(
                s.old_oak,
                hood(&hole, 0.12, 0.004 + face * 1e-5, &circle(0.010, 8)).placed(place),
            );
        }
        // A bow with a trefoil in each opening.
        let cusp = Hole::arched(-wide * 0.30, 0.0, wide * 0.60, 0.42, Arch::Pointed);
        one.add(
            s.gilding,
            hood(&cusp, 0.05, 0.0, &circle(0.0075, 8)).at(x, foot + 1.02, 0.0),
        );
    }
    // Slender posts and a beam with leaves.
    let post = [
        [0.0, 0.0],
        [0.045, 0.0],
        [0.045, 0.10],
        [0.030, 0.13],
        [0.026, 1.92],
        [0.040, 1.96],
        [0.030, 2.0],
        [0.045, 2.06],
        [0.045, 2.10],
        [0.0, 2.10],
    ]
    .map(Vec2::from);
    for i in 0..=3 {
        let x = -long / 2.0 + 0.05 + each * 3.0 * i as f32;
        for z in [-0.045_f32, 0.045] {
            one.add(s.old_oak, lathe(&post, 12, 0.6).at(x, foot - 0.001, z));
        }
        one.add(s.gilding, finial(0.40).at(x, foot + high + 0.13, 0.0));
    }
    let beam = [
        [-0.10, 0.0],
        [0.10, 0.0],
        [0.12, 0.03],
        [0.09, 0.05],
        [0.11, 0.09],
        [0.13, 0.12],
        [0.10, 0.14],
        [-0.10, 0.14],
        [-0.13, 0.12],
        [-0.11, 0.09],
        [-0.09, 0.05],
        [-0.12, 0.03],
    ]
    .map(Vec2::from);
    one.add(
        s.old_oak,
        sweep(
            &[
                Vec3::new(-long / 2.0 - 0.2, 0.0, 0.0),
                Vec3::new(long / 2.0 + 0.2, 0.0, 0.0),
            ],
            &beam,
            Vec3::Y,
            0.4,
        )
        .at(0.0, foot + high - 0.004, 0.0),
    );
    let leaves = (0..29)
        .map(|i| at((i as f32 - 14.0) * 0.15, foot + high + 0.13, 0.0))
        .collect();
    one.copies(s.gilding, crocket(0.17), leaves);
    let one = site.kit.model(one)?;
    for bay in [4.5_f32, 5.5] {
        for side in [-1.0_f32, 1.0] {
            site.kit
                .put(&one, turned(side * AXIS, 0.0, -BAY * bay, -side * 90.0));
            site.solid(
                Vec3::new(side * AXIS - 0.22, 0.0, -BAY * bay - 2.6),
                Vec3::new(side * AXIS + 0.22, 3.4, -BAY * bay + 2.6),
            );
        }
    }
    Ok(())
}

/// How wide a seat in the stalls is.
const SEAT: f32 = 0.70;

/// One seat with its high back and the arm at its left. It looks towards `z`.
fn seat(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let w = SEAT;
    let shift = |mesh: Mesh, i: u32| mesh.shifted(v(0.47 * i as f32, 0.31 * i as f32));
    all.add(
        s.walnut,
        shift(rounded(Vec3::new(w - 0.05, 0.034, 0.42), 0.008), 1).at(0.0, 0.455, 0.27),
    );
    all.add(
        s.walnut,
        shift(rounded(Vec3::new(w - 0.05, 0.42, 0.022), 0.003), 2).at(0.0, 0.235, 0.42),
    );
    // The back: a panel of brocade in a frame with an arch.
    let hole = Hole::arched(0.075, 0.12, w - 0.15, 1.24, Arch::Pointed);
    all.add(
        s.walnut,
        pierced(v(w - 0.002, 1.62), 0.045, &[hole]).at(-w / 2.0 + 0.001, 0.80, 0.03),
    );
    all.add(
        s.walnut,
        shift(
            rounded_between(
                Vec3::new(-w / 2.0 + 0.002, 0.0, -0.012),
                Vec3::new(w / 2.0 - 0.002, 2.40, 0.0085),
                0.002,
            ),
            3,
        ),
    );
    all.add(
        s.red_silk,
        rounded_between(
            Vec3::new(-w / 2.0 + 0.05, 0.84, 0.0),
            Vec3::new(w / 2.0 - 0.05, 2.24, 0.0125),
            0.002,
        ),
    );
    let hole = Hole::arched(-w / 2.0 + 0.075, 0.12, w - 0.15, 1.24, Arch::Pointed);
    all.add(
        s.gilding,
        hood(&hole, 0.12, 0.004, &circle(0.0085, 8)).at(0.0, 0.80, 0.055),
    );
    all.add(
        s.walnut,
        shift(rounded(Vec3::new(w - 0.03, 0.40, 0.024), 0.003), 4).at(0.0, 0.62, 0.045),
    );
    // The arm between two seats, with a round end for the hand.
    let arm = curve(
        &[
            v(0.0, 0.0),
            v(0.46, 0.0),
            v(0.455, 0.30),
            v(0.40, 0.44),
            v(0.35, 0.56),
            v(0.40, 0.70),
            v(0.50, 0.80),
            v(0.505, 0.87),
            v(0.45, 0.905),
            v(0.30, 0.90),
            v(0.16, 0.96),
            v(0.06, 1.12),
            v(0.0, 1.16),
        ],
        3,
    );
    // The first corners are straight.
    let mut line = vec![v(0.0, 0.0), v(0.46, 0.0)];
    line.extend(arm.into_iter().skip(5).filter(|p| p.x > 0.004));
    line.push(v(0.0, 1.16));
    let side = Affine3A::from_rotation_y(-FRAC_PI_2);
    all.add(
        s.walnut,
        extrude(&line, 0.048, 0.5)
            .across_grain()
            .placed(at(-w / 2.0, 0.0, 0.012) * side),
    );
    all.add(
        s.walnut,
        lathe(
            &[
                [0.0, 0.0],
                [0.030, 0.004],
                [0.040, 0.025],
                [0.030, 0.046],
                [0.0, 0.050],
            ]
            .map(Vec2::from),
            18,
            0.9,
        )
        .at(-w / 2.0, 0.870, 0.475),
    );
    // A canopy: a small vault with a gable and a finial over each seat.
    all.add(
        s.walnut,
        rounded_between(
            Vec3::new(-w / 2.0 + 0.0014, 2.39, -0.011),
            Vec3::new(w / 2.0 - 0.0014, 2.43, 0.455),
            0.004,
        ),
    );
    // A board in front whose lower edge is an arch.
    let bow = Hole::arched(-w / 2.0 + 0.05, -1.0, w - 0.10, 1.27, Arch::Pointed);
    let half = w / 2.0 - 0.0005;
    let mut line = vec![v(half, 0.0), v(half, 0.36), v(-half, 0.36), v(-half, 0.0)];
    let low = 0.27 - (w - 0.10) * 0.866_025_4;
    line.extend(
        bow.bow(24)
            .into_iter()
            .map(|p| v(p.x, (p.y - low) * 0.46 + 0.004)),
    );
    all.add(s.walnut, extrude(&line, 0.03, 0.4).at(0.0, 2.17, 0.445));
    let gable = [
        v(-w / 2.0 + 0.03, 0.0),
        v(w / 2.0 - 0.03, 0.0),
        v(0.0, 0.40),
    ];
    all.add(s.walnut, extrude(&gable, 0.028, 0.3).at(0.0, 2.428, 0.445));
    all.add(s.gilding, finial(0.24).at(0.0, 2.80, 0.445));
    all.add(
        s.gilding,
        ring(0.062, 0.008, 28, 8)
            .placed(at(0.0, 2.555, 0.461) * Affine3A::from_rotation_x(FRAC_PI_2)),
    );
    let mut leaves = vec![];
    for side in [-1.0_f32, 1.0] {
        for k in 0..4 {
            let t = (k as f32 + 0.6) / 4.6;
            leaves.push(
                at(side * (w / 2.0 - 0.03) * (1.0 - t), 2.426 + 0.40 * t, 0.445)
                    * Affine3A::from_rotation_z(-side * 0.9)
                    * Affine3A::from_rotation_y(side * FRAC_PI_2),
            );
        }
    }
    all.copies(s.gilding, crocket(0.075), leaves);
    all.add(s.walnut, finial(0.36).at(-w / 2.0, 2.428, 0.442));
    all
}

/// Two rows of stalls that look at each other, with a desk for books before each.
fn stalls(site: &mut Site, s: &Skins, seed: u32) -> Done {
    const SEATS: usize = 6;
    let long = SEAT * SEATS as f32;
    let model = site.kit.model(seat(s))?;
    let mut desk = Assembly::new();
    desk.add(
        s.walnut,
        rounded(Vec3::new(long + 0.06, 0.028, 0.34), 0.008)
            .placed(at(0.0, 0.905, 0.94) * Affine3A::from_rotation_x(-0.20)),
    );
    desk.add(
        s.walnut,
        rounded(Vec3::new(long + 0.02, 0.022, 0.030), 0.006).at(0.0, 0.893, 0.775),
    );
    let each = long / 4.0;
    for k in 0..4 {
        desk.include(
            panel_front(v(each - 0.004, 0.84), s.walnut),
            at((k as f32 - 1.5) * each, 0.436, 1.03),
        );
        let hole = Hole::arched(-0.33, 0.12, 0.66, 0.62, Arch::Pointed);
        desk.add(
            s.gilding,
            hood(&hole, 0.12, 0.0, &circle(0.008, 8)).at((k as f32 - 1.5) * each, 0.0, 1.0215),
        );
    }
    let end = [
        v(0.0, 0.0),
        v(0.42, 0.0),
        v(0.42, 0.98),
        v(0.34, 1.04),
        v(0.24, 0.98),
        v(0.10, 0.94),
        v(0.0, 0.86),
    ];
    for x in [-1.0_f32, 1.0] {
        let place = at(x * (long / 2.0 + 0.028), 0.0, 0.70) * Affine3A::from_rotation_y(-FRAC_PI_2);
        desk.add(
            s.walnut,
            extrude(&end, 0.05, 0.3).across_grain().placed(place),
        );
        desk.add(
            s.walnut,
            finial(0.22).at(x * (long / 2.0 + 0.028), 1.02, 1.04),
        );
    }
    let arm = {
        let mut one = Assembly::new();
        let line = [
            v(0.0, 0.0),
            v(0.46, 0.0),
            v(0.44, 0.42),
            v(0.36, 0.60),
            v(0.50, 0.84),
            v(0.42, 0.90),
            v(0.18, 0.95),
            v(0.0, 2.44),
        ];
        one.add(
            s.walnut,
            extrude(&line, 0.05, 0.3)
                .across_grain()
                .placed(at(long / 2.0 + 0.024, 0.0, 0.014) * Affine3A::from_rotation_y(-FRAC_PI_2)),
        );
        one
    };
    desk.include(arm, Affine3A::IDENTITY);
    let mut dice = crate::craft::noise::Dice::new(seed ^ 0x51);
    let desk = site.kit.model(desk)?;
    for bay in [4.5_f32, 5.5] {
        for side in [-1.0_f32, 1.0] {
            let place = turned(side * (AXIS - 0.24), CHOIR, -BAY * bay, -side * 90.0);
            for i in 0..SEATS {
                site.kit.put(
                    &model,
                    place * at((i as f32 + 0.5) * SEAT - long / 2.0, 0.0, 0.0),
                );
            }
            site.kit.put(&desk, place);
            let x = side * (AXIS - 0.24);
            site.solid(
                Vec3::new(x - 0.5, CHOIR, -BAY * bay - long / 2.0),
                Vec3::new(x + 0.5, CHOIR + 1.0, -BAY * bay + long / 2.0),
            );
            let x = side * (AXIS - 0.24 - 0.95);
            site.solid(
                Vec3::new(x - 0.2, CHOIR, -BAY * bay - long / 2.0),
                Vec3::new(x + 0.2, CHOIR + 1.0, -BAY * bay + long / 2.0),
            );
            // Books and candles on the desks.
            let mut on = Assembly::new();
            let slope = at(0.0, 0.920, 0.94) * Affine3A::from_rotation_x(-0.20);
            for i in 0..SEATS {
                let x = (i as f32 + 0.5) * SEAT - long / 2.0 + dice.about(0.10);
                let foot = slope
                    * at(x, 0.0004, -0.02 + dice.about(0.02))
                    * Affine3A::from_rotation_y(PI + dice.about(0.12));
                if dice.chance(0.4) {
                    on.include(open_book(s.page, s.leather), foot);
                } else if dice.chance(0.7) {
                    let size = Vec3::new(dice.within(0.03, 0.05), 0.24, 0.17);
                    on.include(
                        lying_book(size, dice.whole() % (BOOKS[0] * BOOKS[1]), s.books, s.page),
                        foot,
                    );
                }
            }
            site.kit.build(on, place)?;
        }
    }
    Ok(())
}

/// A shrine of gilded wood with saints in it, `wide` metres wide: a base, niches with gables, and
/// pinnacles between them.
fn shrine(wide: f32, count: u32, s: &Skins, seed: u32) -> Assembly {
    let mut all = Assembly::new();
    let step = wide / count as f32;
    let deep = 0.34;
    let block =
        |a: [f32; 3], b: [f32; 3], edge: f32| rounded_between(Vec3::from(a), Vec3::from(b), edge);
    let half = wide / 2.0;
    // The base with small round pictures of enamel.
    all.add(
        s.gilding,
        block([-half, 0.0, 0.0], [half, 0.34, deep], 0.008),
    );
    for i in 0..2 * count {
        let x = -half + step / 2.0 * (i as f32 + 0.5);
        let round = at(x, 0.17, deep) * Affine3A::from_rotation_x(FRAC_PI_2);
        let skin = [s.blue_glaze, s.red_glaze][i as usize % 2];
        all.add(
            skin,
            lathe(
                &[[0.0, -0.002], [0.095, -0.002], [0.092, 0.006], [0.0, 0.010]].map(Vec2::from),
                32,
                0.5,
            )
            .placed(round),
        );
        all.add(s.gold, ring(0.10, 0.009, 36, 8).placed(round));
        all.add(s.gold, finial(0.13).at(x, 0.105, deep + 0.006));
    }
    let bar = [
        [-0.03, 0.0],
        [0.03, 0.0],
        [0.05, 0.02],
        [0.03, 0.04],
        [0.045, 0.06],
        [-0.03, 0.06],
    ]
    .map(Vec2::from);
    let run = |y: f32, z: f32| {
        sweep(
            &[Vec3::new(-half - 0.03, y, z), Vec3::new(half + 0.03, y, z)],
            &bar,
            Vec3::Y,
            0.4,
        )
    };
    all.add(s.gold, run(0.335, deep));
    // The back of the niches, and saints on a ground of brocade.
    let foot = 0.394;
    all.add(
        s.gilding,
        block([-half, 0.33, 0.0], [half, 2.05, 0.05], 0.004),
    );
    let mut leaves = vec![];
    for i in 0..count {
        let x = -half + step * (i as f32 + 0.5);
        let k = (i as f32 - (count as f32 - 1.0) / 2.0).abs();
        // The one in the middle is taller.
        let tall = if k < 0.4 { 1.52 } else { 1.26 };
        let w = step - 0.10;
        let hole = Hole::arched(0.05, 0.0, w, tall, Arch::Pointed);
        all.add(
            s.gilding,
            pierced(v(step - 0.001 * (i % 2) as f32, 1.66), 0.05, &[hole]).at(
                x - step / 2.0,
                foot - 0.004,
                deep - 0.04 - 0.001 * (i % 2) as f32,
            ),
        );
        let ground = [s.red_silk, s.small_stars][i as usize % 2];
        all.add(
            ground,
            block(
                [x - step / 2.0 + 0.02, foot - 0.01, 0.04],
                [x + step / 2.0 - 0.02, foot + 1.63, 0.062],
                0.002,
            ),
        );
        let own = Hole::arched(-w / 2.0, 0.0, w, tall, Arch::Pointed);
        all.add(
            s.gold,
            hood(&own, 0.0, 0.0, &circle(0.013, 10)).at(x, foot, deep - 0.012),
        );
        all.add(
            s.gold,
            hood(&own, 0.0, 0.032, &circle(0.007, 8)).at(x, foot, deep - 0.012),
        );
        // Saints.
        let size = tall * 0.62 / 1.72;
        let hands = [Hands::Book, Hands::Praying, Hands::Blessing, Hands::Staff]
            [(i as usize + (k < 0.4) as usize * 2) % 4];
        let [body, head] = figure(
            Figure {
                hands,
                beard: hands != Hands::Praying,
                seed: seed ^ (i * 7 + 200),
            },
            0.019,
        );
        let place = at(x, foot + 0.10, 0.185) * Affine3A::from_scale(Vec3::splat(size));
        all.add(s.gilding, body.placed(place));
        all.add(s.ivory, head.placed(place));
        all.add(s.gold, eight_small(0.15, 0.104).at(x, foot - 0.002, 0.185));
        let halo = lathe(
            &[
                [0.0, 0.0],
                [0.080, 0.0],
                [0.086, 0.003],
                [0.080, 0.006],
                [0.0, 0.004],
            ]
            .map(Vec2::from),
            36,
            0.5,
        );
        all.add(
            s.gold,
            halo.placed(
                at(x, foot + 0.10 + 1.60 * size, 0.125) * Affine3A::from_rotation_x(FRAC_PI_2),
            ),
        );
        // A gable over each arch with leaves on its edges.
        let low = foot + 1.64;
        let top = if k < 0.4 { 1.12 } else { 0.78 };
        let gable = [
            v(-step / 2.0 + 0.03, 0.0),
            v(step / 2.0 - 0.03, 0.0),
            v(0.0, top),
        ];
        all.add(
            s.gilding,
            extrude(&gable, 0.05, 0.3).at(x, low, deep - 0.05),
        );
        let r = step * 0.17;
        let round = at(x, low + step * 0.30, deep - 0.024) * Affine3A::from_rotation_x(FRAC_PI_2);
        all.add(s.gold, ring(r, 0.010, 36, 8).placed(round));
        all.add(
            [s.blue_glaze, s.red_glaze][i as usize % 2],
            lathe(
                &[
                    v(0.0, -0.002),
                    v(r, -0.002),
                    v(r * 0.97, 0.004),
                    v(0.0, 0.010),
                ],
                32,
                0.5,
            )
            .placed(round),
        );
        for side in [-1.0_f32, 1.0] {
            let lean = libm::atan2f(step / 2.0 - 0.03, top);
            for n in 0..6 {
                let t = (n as f32 + 0.6) / 6.6;
                leaves.push(
                    at(
                        x + side * (step / 2.0 - 0.03) * (1.0 - t),
                        low + top * t,
                        deep - 0.05,
                    ) * Affine3A::from_rotation_z(-side * lean)
                        * Affine3A::from_rotation_y(side * FRAC_PI_2),
                );
            }
        }
        all.add(s.gold, finial(0.30).at(x, low + top - 0.02, deep - 0.05));
    }
    all.copies(s.gold, crocket(0.105), leaves);
    all.add(s.gold, run(foot + 1.60, deep - 0.03));
    // Pinnacles between the niches.
    for i in 0..=count {
        let x = -half + step * i as f32;
        let line = [
            [0.0, 0.0],
            [0.055, 0.0],
            [0.055, 0.06],
            [0.040, 0.09],
            [0.036, 1.02],
            [0.050, 1.06],
            [0.036, 1.10],
            [0.034, 1.72],
            [0.052, 1.76],
            [0.052, 1.82],
            [0.034, 1.86],
            [0.0, 2.42],
        ]
        .map(Vec2::from);
        all.add(s.gold, lathe(&line, 8, 0.4).at(x, 0.337, deep + 0.012));
        all.add(s.gold, finial(0.20).at(x, 2.70, deep + 0.012));
    }
    all
}

/// A foot with eight sides for a small figure.
fn eight_small(radius: f32, high: f32) -> Mesh {
    lathe(
        &[
            v(0.0, 0.0),
            v(radius, 0.0),
            v(radius, high * 0.3),
            v(radius * 0.8, high * 0.5),
            v(radius * 0.8, high * 0.8),
            v(radius * 0.9, high),
            v(0.0, high),
        ],
        8,
        0.4,
    )
    .placed(Affine3A::from_rotation_y(TAU / 16.0))
}

/// A cloth that lies on a table and hangs down at both ends: `size` is its length and depth, and `over`
/// how much of the length hangs at each end.
fn altar_cloth(size: Vec2, over: f32) -> Mesh {
    let flat = size.x - 2.0 * over;
    let bend = 0.02;
    thick_sheet([90, 10], size, 0.0016, |p| {
        let x = (p.x - 0.5) * size.x;
        let far = x.abs() - flat / 2.0;
        let z = (0.5 - p.y) * size.y;
        let wave = |d: f32| 0.012 * (d / over).max(0.0) * libm::sinf(z * 21.0 + x.signum());
        let (out, down) = if far <= 0.0 {
            (x.abs(), 0.0)
        } else if far < bend * FRAC_PI_2 {
            let (sin, cos) = libm::sincosf(far / bend);
            (flat / 2.0 + bend * sin, bend * (1.0 - cos))
        } else {
            let d = far - bend * FRAC_PI_2;
            (flat / 2.0 + bend + wave(d) + 0.012 * d / over, bend + d)
        };
        Vec3::new(x.signum() * out, -down, z)
    })
}

/// The altar on three steps, with its shrine behind it.
fn altar(site: &mut Site, s: &Skins, seed: u32) -> Done {
    let mut all = Assembly::new();
    let rise = 0.15;
    for i in 0..3 {
        let grow = 0.36 * (2 - i) as f32;
        let y = CHOIR + rise * i as f32;
        all.add(
            [s.marble, s.red_marble, s.marble][i],
            rounded_between(
                Vec3::new(-2.15 - grow, y - 0.01, -39.35),
                Vec3::new(2.15 + grow, y + rise, -35.95 + grow),
                0.012,
            )
            .shifted(v(0.7 * i as f32, 0.3)),
        );
        site.solid(
            Vec3::new(-2.15 - grow, CHOIR - 0.2, -39.35),
            Vec3::new(2.15 + grow, y + rise, -35.95 + grow),
        );
    }
    let floor = CHOIR + 3.0 * rise;
    let place = at(0.0, floor, -37.55);
    let (wide, deep, high) = (3.0, 0.96, 1.02);
    let half = wide / 2.0;
    let mut table = Assembly::new();
    table.add(
        s.black_marble,
        rounded_between(
            Vec3::new(-half + 0.02, -0.004, -deep / 2.0 + 0.02),
            Vec3::new(half - 0.02, 0.10, deep / 2.0 - 0.02),
            0.01,
        ),
    );
    table.add(
        s.black_marble,
        rounded_between(
            Vec3::new(-half + 0.10, 0.09, -deep / 2.0 + 0.10),
            Vec3::new(half - 0.10, high - 0.09, deep / 2.0 - 0.115),
            0.004,
        ),
    );
    table.add(
        s.marble,
        rounded_between(
            Vec3::new(-half, high - 0.10, -deep / 2.0),
            Vec3::new(half, high, deep / 2.0),
            0.018,
        )
        .shifted(v(0.4, 0.9)),
    );
    // Its front: gilded arches with columns before brocade.
    let count = 7;
    let each = (wide - 0.16) / count as f32;
    let holes: Vec<Hole> = (0..count)
        .map(|i| {
            Hole::arched(
                each * i as f32 + 0.045,
                0.02,
                each - 0.09,
                0.70,
                Arch::Round,
            )
        })
        .collect();
    let front = pierced(v(wide - 0.16, high - 0.196), 0.05, &holes);
    table.add(s.gilding, front.at(-half + 0.08, 0.098, deep / 2.0 - 0.075));
    table.add(
        s.red_silk,
        rounded_between(
            Vec3::new(-half + 0.11, 0.10, deep / 2.0 - 0.13),
            Vec3::new(half - 0.11, high - 0.10, deep / 2.0 - 0.104),
            0.002,
        ),
    );
    let post = [
        [0.0, 0.0],
        [0.034, 0.0],
        [0.034, 0.03],
        [0.022, 0.05],
        [0.020, 0.52],
        [0.034, 0.57],
        [0.034, 0.59],
        [0.0, 0.59],
    ]
    .map(Vec2::from);
    let posts = (0..=count)
        .map(|i| at(-half + 0.08 + each * i as f32, 0.0985, deep / 2.0 - 0.045))
        .collect();
    table.copies(s.gold, lathe(&post, 14, 0.6), posts);
    let hold = [s.blue_glaze, s.red_glaze];
    for i in 0..count {
        let x = -half + 0.08 + each * (i as f32 + 0.5);
        let round = at(x, 0.46, deep / 2.0 - 0.103) * Affine3A::from_rotation_x(FRAC_PI_2);
        table.add(
            hold[i as usize % 2],
            lathe(
                &[[0.0, -0.002], [0.075, -0.002], [0.070, 0.008], [0.0, 0.014]].map(Vec2::from),
                28,
                0.5,
            )
            .placed(round),
        );
        table.add(s.gold, ring(0.080, 0.008, 32, 8).placed(round));
    }
    table.add(
        s.linen,
        altar_cloth(v(wide + 1.30, deep + 0.004), 0.62).at(0.0, high + 0.0022, 0.0),
    );
    // Its lower edge hangs down in front, in small waves.
    let lace = thick_sheet([200, 4], v(wide, 0.17), 0.0015, |p| {
        let x = (p.x - 0.5) * wide;
        let down = 1.0 - p.y;
        let bows = 0.018 * libm::sinf(p.x * PI * 30.0).abs();
        Vec3::new(
            x,
            high + 0.002 - down * (0.15 + bows),
            deep / 2.0 + 0.0035 + 0.006 * down * (1.0 + libm::sinf(x * 34.0)),
        )
    });
    table.add(s.linen, lace);
    all.include(table, place);
    let shrine = shrine(3.9, 5, s, seed);
    all.add(
        s.marble,
        rounded_between(
            Vec3::new(-2.05, floor - 0.01, -38.95),
            Vec3::new(2.05, floor + 1.10, -38.12),
            0.012,
        )
        .shifted(v(1.1, 0.2)),
    );
    all.include(shrine, at(0.0, floor + 1.098, -38.86));
    site.kit.build(all, Affine3A::IDENTITY)?;
    site.solid(
        Vec3::new(-2.15, floor, -38.95),
        Vec3::new(2.15, floor + 3.0, -38.0),
    );
    site.solid(
        Vec3::new(-half, floor, -38.1),
        Vec3::new(half, floor + high, -37.07),
    );
    // A cross of gold with stones, a book on its stand, and a cup.
    let mut cross = candlestick(0.30, s.gold);
    let bar = |long: f32, wide: f32| rounded(Vec3::new(wide, long, 0.020), 0.005);
    cross.add(s.gold, bar(0.66, 0.042).at(0.0, 0.60, 0.0));
    cross.add(
        s.gold,
        bar(0.42, 0.041).placed(at(0.0, 0.70, 0.0002) * Affine3A::from_rotation_z(FRAC_PI_2)),
    );
    cross.add(
        s.gold,
        ring(0.115, 0.009, 40, 8).placed(at(0.0, 0.70, 0.0) * Affine3A::from_rotation_x(FRAC_PI_2)),
    );
    let ends = [(0.0, 0.93), (0.0, 0.285), (-0.21, 0.70), (0.21, 0.70)];
    for (x, y) in ends {
        cross.add(
            s.gold,
            extrude(&circle(0.034, 20), 0.022, 0.4).at(x, y, 0.0),
        );
    }
    for (i, (x, y)) in ends.into_iter().chain([(0.0, 0.70)]).enumerate() {
        let stone = lathe(
            &[[0.0, 0.0], [0.016, 0.0], [0.013, 0.007], [0.0, 0.011]].map(Vec2::from),
            14,
            0.9,
        );
        cross.add(
            [s.red_glaze, s.blue_glaze][i % 2],
            stone.placed(at(x, y, 0.0105) * Affine3A::from_rotation_x(FRAC_PI_2)),
        );
    }
    let on = place * at(0.0, high + 0.0045, 0.0);
    site.loose(
        "golden cross",
        cross,
        on * at(0.0, 0.0, -0.22),
        4.0,
        Vec3::new(0.46, 0.96, 0.11),
    )?;
    let mut book = open_book(s.page, s.leather);
    book = book.moved_by(Affine3A::IDENTITY);
    site.loose(
        "altar book",
        book,
        on * at(-0.36, 0.0, 0.10)
            * Affine3A::from_rotation_y(0.18)
            * Affine3A::from_scale(Vec3::splat(1.25)),
        1.8,
        Vec3::new(0.39, 0.035, 0.27),
    )?;
    let cup = [
        [0.0, 0.0],
        [0.065, 0.0],
        [0.066, 0.006],
        [0.040, 0.018],
        [0.012, 0.035],
        [0.011, 0.070],
        [0.024, 0.085],
        [0.011, 0.100],
        [0.014, 0.118],
        [0.044, 0.140],
        [0.052, 0.175],
        [0.053, 0.215],
        [0.050, 0.215],
        [0.048, 0.176],
        [0.040, 0.145],
        [0.0, 0.130],
    ]
    .map(Vec2::from);
    let mut chalice = Assembly::new();
    chalice.add(s.gold, lathe(&cup, 40, 0.7));
    site.loose(
        "golden cup",
        chalice,
        on * at(0.24, 0.0, 0.14),
        0.7,
        Vec3::new(0.13, 0.215, 0.13),
    )?;
    // Lilies in two vases beside the shrine.
    for side in [-1.0_f32, 1.0] {
        let foot = at(side * 1.84, floor, -37.62);
        let mut all = Assembly::new();
        all.add(s.gold, vase(0.40));
        let [stems, leaves, petals] = flowers(17, 0.72, 0.27, 0.085, seed ^ (side > 0.0) as u32);
        all.add(s.stem, stems.at(0.0, 0.26, 0.0));
        all.add(s.leaves, leaves.at(0.0, 0.26, 0.0));
        all.add(s.lily, petals.at(0.0, 0.26, 0.0));
        site.kit.build(all, foot)?;
    }
    altar_lights(site, s, place, high)
}

/// An eagle of brass that carries the large book.
fn lectern(site: &mut Site, s: &Skins) -> Done {
    let mut all = Assembly::new();
    let mut line = vec![Vec2::ZERO];
    line.extend(curve(
        &[
            [0.24, 0.0],
            [0.24, 0.03],
            [0.20, 0.06],
            [0.10, 0.10],
            [0.055, 0.16],
            [0.075, 0.22],
            [0.045, 0.28],
            [0.036, 0.52],
            [0.070, 0.58],
            [0.036, 0.64],
            [0.034, 0.78],
            [0.080, 0.86],
            [0.085, 0.89],
            [0.050, 0.92],
        ]
        .map(Vec2::from),
        4,
    ));
    line.push(v(0.0, 0.92));
    all.add(s.brass, lathe(&line, 36, 0.7));
    all.add(s.brass, eagle(0.0082).at(0.0, 1.0, 0.0));
    // The wings carry a board for the book, which leans towards the reader.
    let desk = at(0.0, 1.515, 0.085) * Affine3A::from_rotation_x(0.86);
    all.add(
        s.brass,
        rounded(Vec3::new(0.52, 0.012, 0.36), 0.004).placed(desk),
    );
    all.add(
        s.brass,
        rounded(Vec3::new(0.50, 0.040, 0.012), 0.004).placed(desk * at(0.0, 0.024, 0.174)),
    );
    let place = turned(1.55, CHOIR, -27.0, 180.0);
    site.kit.build(all, place)?;
    site.solid(
        Vec3::new(1.25, CHOIR, -27.3),
        Vec3::new(1.85, CHOIR + 1.6, -26.7),
    );
    site.loose(
        "large book",
        open_book(s.page, s.leather),
        place * desk * at(0.0, 0.0064, 0.028) * Affine3A::from_scale(Vec3::splat(1.35)),
        2.5,
        Vec3::new(0.42, 0.04, 0.29),
    )
}

/// Altars at the eastern ends of the aisles: a small shrine in the south, and a saint in the north.
fn small_altars(site: &mut Site, s: &Skins) -> Done {
    for side in [-1.0_f32, 1.0] {
        let x = side * 7.78;
        let place = at(x, 0.0, -LONG);
        let mut all = Assembly::new();
        all.add(
            s.marble,
            rounded_between(
                Vec3::new(-1.35, -0.01, 0.004),
                Vec3::new(1.35, 0.15, 1.75),
                0.012,
            )
            .shifted(v(0.2, side)),
        );
        all.add(
            s.stone,
            rounded_between(
                Vec3::new(-0.86, 0.14, 0.25),
                Vec3::new(0.86, 0.96, 0.86),
                0.008,
            ),
        );
        all.add(
            s.marble,
            rounded_between(
                Vec3::new(-0.95, 0.95, 0.20),
                Vec3::new(0.95, 1.05, 0.94),
                0.015,
            )
            .shifted(v(0.9, side)),
        );
        all.add(
            s.linen,
            altar_cloth(v(2.60, 0.50), 0.34).at(0.0, 1.0522, 0.62),
        );
        if side > 0.0 {
            all.include(
                shrine(2.5, 3, s, 9),
                at(0.0, 1.0505, 0.03) * Affine3A::from_scale(Vec3::splat(0.66)),
            );
        } else {
            let [body, head] = figure(
                Figure {
                    hands: Hands::Praying,
                    beard: false,
                    seed: 77,
                },
                0.0135,
            );
            let foot = at(0.0, 1.25, 0.32);
            all.add(s.gilding, eight_small(0.34, 0.205).at(0.0, 1.0465, 0.32));
            all.add(s.marble, body.placed(foot));
            all.add(s.marble, head.placed(foot));
            let rays: Vec<Affine3A> = (0..24)
                .map(|i| {
                    foot * at(0.0, 1.60, -0.13)
                        * Affine3A::from_rotation_z(i as f32 * TAU / 24.0)
                        * at(0.0, 0.150, 0.0)
                })
                .collect();
            let ray =
                |long: f32| extrude(&[v(-0.011, 0.0), v(0.011, 0.0), v(0.0, long)], 0.006, 0.3);
            all.copies(s.gold, ray(0.17), rays.iter().step_by(2).copied().collect());
            all.copies(
                s.gold,
                ray(0.11),
                rays.iter().skip(1).step_by(2).copied().collect(),
            );
            all.add(
                s.gold,
                ring(0.150, 0.008, 48, 8)
                    .placed(foot * at(0.0, 1.60, -0.13) * Affine3A::from_rotation_x(FRAC_PI_2)),
            );
        }
        site.kit.build(all, place)?;
        site.solid(
            Vec3::new(x - 1.35, 0.0, -LONG),
            Vec3::new(x + 1.35, 0.15, -LONG + 1.75),
        );
        site.solid(
            Vec3::new(x - 0.95, 0.0, -LONG),
            Vec3::new(x + 0.95, 1.3, -LONG + 0.94),
        );
        for k in 0..4 {
            let kx = [-0.78, -0.52, 0.52, 0.78][k];
            let mut one = candlestick(0.24, s.silver);
            let light = candle(
                0.17 + 0.02 * (k % 3) as f32,
                0.0115,
                s.wax,
                s.wick,
                k as u32,
            );
            let lights = light
                .lights
                .iter()
                .map(|l| at(0.0, 0.2345, 0.0) * *l)
                .collect();
            one.include(light.body, at(0.0, 0.2345, 0.0));
            let name = if side < 0.0 { "north" } else { "south" };
            flames(
                site,
                &format!("{name} altar candle {}", k + 1),
                one,
                lights,
                place * at(kx, 1.0545, 0.60 + 0.06 * (k % 2) as f32),
            )?;
        }
        for k in [-1.0_f32, 1.0] {
            let (body, lights) = tall_candle(1.05, s, (3.0 + k) as u32);
            let name = if side < 0.0 { "north" } else { "south" };
            let which = if k < 0.0 { "left" } else { "right" };
            flames(
                site,
                &format!("{name} altar, {which}"),
                body,
                lights,
                place * at(k * 1.13, 0.1495, 1.2),
            )?;
        }
    }
    Ok(())
}
