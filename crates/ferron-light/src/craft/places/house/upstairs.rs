//! Study and bathroom.

use glam::{Affine3A, Vec2, Vec3};

use super::*;
use crate::craft::noise::Dice;
use crate::craft::*;
use crate::{Bands, LightError, Mesh};

pub(super) fn study(site: &mut Site, s: &Skins, _: &Gaps, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 400);
    let floor = UP;
    // Bookcases along the west and part of the north.
    for (i, (place, wide)) in [
        (turned(-6.5 + 0.172, floor, 0.90, 90.0), 1.62),
        (turned(-6.5 + 0.172, floor, 2.52, 90.0), 1.62),
        (turned(-6.5 + 0.172, floor, 4.14, 90.0), 1.62),
        (turned(-5.32, floor, 0.172, 0.0), 1.60),
        (turned(-3.72, floor, 0.172, 0.0), 1.60),
    ]
    .into_iter()
    .enumerate()
    {
        let (case, rooms) = bookcase(Vec3::new(wide - 0.026, 2.25, 0.34), 7, s.walnut);
        site.kit.build(case, place)?;
        for (j, (y, room)) in rooms.iter().enumerate() {
            let full = [0.99, 0.97, 0.90, 0.99, 0.82, 0.96, 0.93, 0.70, 0.98][(3 * i + 2 * j) % 9];
            let row = books_row(
                wide - 0.06,
                *room,
                0.28,
                full,
                seed + 500 + (10 * i + j) as u32,
                s.books,
                s.paper,
            );
            site.kit.build(row, place * at(0.0, *y, 0.13))?;
        }
    }
    site.solid(
        Vec3::new(-6.5, floor, 0.0),
        Vec3::new(-6.14, floor + 2.3, 4.95),
    );
    site.solid(
        Vec3::new(-6.14, floor, 0.0),
        Vec3::new(-2.92, floor + 2.3, 0.36),
    );
    // The desk at the middle window.
    let (x, z) = (-3.05, 4.42);
    let place = turned(x, floor, z, 180.0);
    let mut desk = Assembly::new();
    desk.add(
        s.walnut,
        rounded_between(
            Vec3::new(-0.80, 0.725, -0.38),
            Vec3::new(0.80, 0.757, 0.38),
            0.006,
        ),
    );
    desk.add(
        s.green_leather,
        rounded_between(
            Vec3::new(-0.44, 0.75, -0.28),
            Vec3::new(0.44, 0.7585, 0.30),
            0.001,
        ),
    );
    for side in [-1.0, 1.0] {
        let x = side * 0.555;
        desk.add(
            s.walnut,
            rounded_between(
                Vec3::new(x - 0.215, 0.08, -0.35),
                Vec3::new(x + 0.215, 0.7255, 0.325),
                0.003,
            ),
        );
        desk.add(
            s.walnut,
            rounded_between(
                Vec3::new(x - 0.205, 0.0, -0.33),
                Vec3::new(x + 0.205, 0.081, 0.29),
                0.003,
            ),
        );
        for (y, high) in [(0.245, 0.30), (0.485, 0.165), (0.645, 0.135)] {
            desk.include(
                panel_front(Vec2::new(0.40, high), s.walnut),
                at(x, y, 0.3425),
            );
            desk.add(s.brass, knob(0.012).at(x, y, 0.3425));
        }
    }
    desk.add(
        s.walnut,
        rounded_between(
            Vec3::new(-0.35, 0.64, -0.33),
            Vec3::new(0.35, 0.7256, -0.31),
            0.002,
        ),
    );
    site.kit.build(desk, place)?;
    site.solid(
        Vec3::new(x - 0.8, floor, z - 0.38),
        Vec3::new(x + 0.8, floor + 0.76, 5.0),
    );
    let top = floor + 0.757;
    site.lamp(
        "desk lamp",
        desk_lamp(s.green, s.enamel, s.steel),
        (globe(0.026), Bands::of_heat(2_800.0), 600.0),
        on(x + 0.60, top, z + 0.12, 200.0),
    )?;
    // A prism of heavy glass (SF10) with its edge down. It turns the light of the Sun by 60 degrees, up
    // to the ceiling at the other end of the room.
    let mut stand = Assembly::new();
    let foot = [
        [0.0, 0.0],
        [0.040, 0.0],
        [0.042, 0.004],
        [0.034, 0.010],
        [0.008, 0.016],
        [0.006, 0.10],
        [0.0, 0.10],
    ];
    stand.add(s.brass, lathe(&foot.map(Vec2::from), 32, 0.6));
    stand.add(
        s.brass,
        rounded(Vec3::new(0.10, 0.006, 0.008), 0.0015).at(0.0, 0.1012, 0.0),
    );
    for x in [-0.045, 0.045] {
        for side in [-1.0_f32, 1.0] {
            // Along the sides of the prism, 60 degrees from the ground.
            let from = Vec3::new(x, 0.1022, side * 0.0012);
            let to = from + Vec3::new(0.0, 0.0165, side * 0.0095);
            stand.add(s.brass, tube(&[from, to], |_| 0.0016, 8));
        }
    }
    let place = on(-2.68, top, 4.50, -14.0);
    site.kit.build(stand, place)?;
    let edge_down =
        at(0.0, 0.045 * 0.866_03, 0.0) * Affine3A::from_rotation_x(std::f32::consts::PI);
    site.loose(
        "prism",
        one(s.heavy_glass, prism(0.045, 0.11).placed(edge_down)),
        place * at(0.0, 0.1052, 0.0),
        0.4,
        Vec3::new(0.11, 0.039, 0.045),
    )?;
    let y = top + 0.0015;
    site.kit.build(
        open_book(s.print, s.leather),
        on(x - 0.02, y, z - 0.10, 176.0),
    )?;
    for (i, (dx, dz, turn, skin)) in [
        (-0.30, -0.12, 168.0, s.letter),
        (-0.27, -0.08, 187.0, s.print),
        (0.33, -0.18, 199.0, s.letter),
    ]
    .into_iter()
    .enumerate()
    {
        site.kit.set(
            skin,
            page(Vec2::new(0.21, 0.297), i as u32),
            turned(x + dx, y + 0.0022 + 0.0019 * i as f32, z + dz, turn),
        )?;
    }
    site.loose(
        "brass weight",
        one(
            s.brass,
            lathe(
                &[
                    [0.0, 0.0],
                    [0.028, 0.0],
                    [0.030, 0.003],
                    [0.030, 0.018],
                    [0.026, 0.022],
                    [0.010, 0.024],
                    [0.008, 0.034],
                    [0.013, 0.040],
                    [0.0, 0.046],
                ]
                .map(Vec2::from),
                28,
                0.6,
            ),
        ),
        on(x - 0.33, y + 0.0048, z - 0.02, 0.0),
        0.6,
        Vec3::new(0.06, 0.046, 0.06),
    )?;
    let mut inkwell = Assembly::new();
    inkwell.add(
        s.glass,
        shell(
            &[
                Vec2::ZERO,
                Vec2::new(0.026, 0.0),
                Vec2::new(0.028, 0.004),
                Vec2::new(0.028, 0.030),
                Vec2::new(0.016, 0.040),
                Vec2::new(0.016, 0.050),
            ],
            0.005,
            28,
            0.6,
        ),
    );
    site.kit.build(inkwell, on(x - 0.56, top, z + 0.14, 0.0))?;
    site.kit.build(
        earth_globe(s.earth_map, s.walnut, s.brass),
        on(x - 0.60, top, z - 0.14, 40.0),
    )?;
    for (i, which) in [12_u32, 88, 45].into_iter().enumerate() {
        let size = Vec3::new(
            0.030 + 0.006 * i as f32,
            0.23 - 0.02 * i as f32,
            0.16 - 0.012 * i as f32,
        );
        let y = top + [0.0, 0.0305, 0.067][i];
        site.kit.build(
            lying_book(size, which, s.books, s.paper),
            on(x + 0.56, y, z - 0.18, [8.0, -6.0, 17.0][i]),
        )?;
    }
    // A chair for the desk, and one to read in, with a lamp.
    site.kit.build(
        chair(s.walnut, s.green_leather),
        turned(x - 0.02, floor, z - 0.72, 12.0),
    )?;
    site.kit.build(
        armchair(s.leather, s.walnut, seed ^ 5),
        turned(-5.02, floor + 0.009, 1.35, 52.0),
    )?;
    site.solid(
        Vec3::new(-5.4, floor, 0.98),
        Vec3::new(-4.62, floor + 0.9, 1.74),
    );
    let round = Rug {
        size: Vec2::ZERO,
        colours: [[0; 3]; 5],
        reflects: 0.0,
    };
    debug_assert!(round.size == Vec2::ZERO);
    let carpet = thick_sheet([16, 12], Vec2::new(2.6, 1.2), 0.008, |p| {
        Vec3::new((p.x - 0.5) * 1.75, 0.0085, -(p.y - 0.5) * 2.55)
    });
    let mut carpet = carpet;
    for (place, point) in carpet.places.iter_mut().zip(&carpet.points) {
        *place = Vec2::new((point.x / 1.75 + 0.5) * 1.2, (point.z / 2.55 + 0.5) * 2.6);
    }
    site.kit
        .set(s.small_rug, carpet, turned(-4.0, floor, 2.55, 84.0))?;
    site.kit.build(
        round_table(0.25, 0.55, s.walnut, s.brass),
        at(-4.32, floor + 0.0088, 0.86),
    )?;
    site.loose(
        "cup",
        one(s.clay, cup(0.041, 0.08)),
        on(-4.36, floor + 0.559, 0.90, 130.0),
        0.3,
        Vec3::new(0.09, 0.08, 0.09),
    )?;
    site.lamp(
        "reading lamp",
        shaded_lamp(1.5, s.iron, s.shade, s.brass),
        (globe(0.030), Bands::of_heat(2_700.0), 700.0),
        at(-5.72, floor, 0.80),
    )?;
    // A lantern of paper in the middle, and pictures and a plant at the east.
    site.lamp(
        "paper lantern",
        lantern(0.26, s.washi, s.iron),
        (globe(0.032), Bands::of_heat(2_700.0), 1_000.0),
        at(-3.6, 5.10, 2.45),
    )?;
    site.kit.set(
        s.iron,
        tube(
            &[Vec3::new(-3.6, 5.36, 2.45), Vec3::new(-3.6, 5.749, 2.45)],
            |_| 0.0025,
            6,
        ),
        Affine3A::IDENTITY,
    )?;
    site.kit.build(
        framed(Vec2::new(0.8, 1.0), 0.045, s.oak, s.shapes),
        turned(-0.1, floor + 1.55, 1.6, -90.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.9, 0.62), 0.05, s.brass, s.hills),
        turned(-0.1, floor + 1.62, 3.0, -90.0),
    )?;
    let mut sideboard = Assembly::new();
    sideboard.add(
        s.oak,
        rounded_between(
            Vec3::new(-0.80, 0.12, -0.20),
            Vec3::new(0.80, 0.70, 0.19),
            0.004,
        ),
    );
    for i in 0..3 {
        let x = -0.53 + 0.53 * i as f32;
        sideboard.include(
            panel_front(Vec2::new(0.52, 0.55), s.oak),
            at(x, 0.41, 0.206),
        );
        sideboard.add(s.brass, knob(0.012).at(x + 0.20, 0.50, 0.206));
    }
    for (x, z) in [(0.74, 0.14), (-0.74, 0.14), (0.74, -0.15), (-0.74, -0.15)] {
        sideboard.add(s.oak, tapered_leg(0.125, 0.045).at(x, 0.0, z));
    }
    site.kit
        .build(sideboard, turned(-0.30, floor, 2.35, -90.0))?;
    site.solid(
        Vec3::new(-0.52, floor, 1.55),
        Vec3::new(-0.1, floor + 0.7, 3.15),
    );
    let y = floor + 0.70;
    site.kit
        .build(candlestick(0.22, s.brass), on(-0.32, y, 2.95, 0.0))?;
    site.lamp(
        "study candle",
        candle(0.16, 0.0105, s.wax, s.iron, seed ^ 8),
        (flame(), Bands::of_heat(1_850.0), 12.0),
        at(-0.32, y + 0.215, 2.95),
    )?;
    site.kit.set(s.green, vase(0.30), on(-0.31, y, 1.80, 0.0))?;
    let row = books_row(0.46, 0.4, 0.22, 1.0, seed ^ 0x66, s.books, s.paper);
    site.kit
        .build(row, turned(-0.36, y + 0.0002, 2.35, -90.0))?;
    site.kit.build(
        flowerpot(0.16, 0.28, s.terracotta, s.earth),
        at(-0.42, floor, 0.45 + dice.about(0.01)),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Sword, seed ^ 6),
        at(-0.42, floor + 0.26, 0.45),
    )?;
    site.solid(
        Vec3::new(-0.6, floor, 0.28),
        Vec3::new(-0.25, floor + 0.8, 0.62),
    );
    Ok(())
}

pub(super) fn bath(site: &mut Site, s: &Skins, gaps: &Gaps, seed: u32) -> Result<(), LightError> {
    let floor = UP;
    // Tiles up to 1.25 m, with a rail of marble on them.
    let mut wall = Assembly::new();
    let high = 1.24;
    for side in Side::ALL {
        let (from, to) = match side {
            Side::North | Side::South => (BATHROOM.low.x, BATHROOM.high.x),
            _ => (BATHROOM.low.z + 0.012, BATHROOM.high.z - 0.012),
        };
        // Pieces between and below the openings.
        let mut open: Vec<(f32, f32, f32)> = gaps
            .bath
            .iter()
            .filter(|gap| gap.side == side)
            .map(|gap| {
                let margin = if gap.sill > 0.0 { 0.11 } else { 0.080 };
                (
                    gap.middle - gap.size.x / 2.0 - margin,
                    gap.middle + gap.size.x / 2.0 + margin,
                    gap.sill,
                )
            })
            .collect();
        open.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut pieces = vec![];
        let mut start = from;
        for (a, b, sill) in open {
            pieces.push((start, a, high));
            if sill > 0.0 {
                pieces.push((a, b, sill - 0.097));
            }
            start = b;
        }
        pieces.push((start, to, high));
        for (a, b, up) in pieces {
            let (p, q) = (BATHROOM.at(side, a, 0.0), BATHROOM.at(side, b, 0.0));
            let (p, q) = (Vec3::from(p.translation), Vec3::from(q.translation));
            let middle = (p + q) / 2.0;
            let place = turned(middle.x, floor, middle.z, side.turn());
            let long = b - a;
            let tiles = rounded_between(
                Vec3::new(-long / 2.0, -0.002, -0.004),
                Vec3::new(long / 2.0, up, 0.012),
                0.0015,
            );
            wall.add(s.metro, tiles.shifted(Vec2::new(a, 0.0)).placed(place));
            if up == high {
                // In the corners, two of them end at the other two.
                let ends = matches!(side, Side::East | Side::West);
                let less = |is_end: bool| if ends && is_end { 0.0125 } else { 0.0006 };
                let rail = rounded_between(
                    Vec3::new(-long / 2.0 + less(a == from), up, -0.003),
                    Vec3::new(long / 2.0 - less(b == to), up + 0.022, 0.024),
                    0.004,
                );
                wall.add(s.marble, rail.placed(place));
            }
        }
    }
    site.kit.build(wall, Affine3A::IDENTITY)?;
    // The tub in the light of the windows.
    let (tub, water) = bathtub(s.green, s.enamel, s.brass);
    let place = turned(4.55, floor, 3.55, 8.0);
    site.kit.build(tub, place)?;
    site.kit.set(s.water, water, place)?;
    site.solid(
        Vec3::new(3.7, floor, 3.12),
        Vec3::new(5.42, floor + 0.62, 3.98),
    );
    // Its tap stands on the floor.
    let mut stand = Assembly::new();
    for x in [-0.075, 0.075] {
        stand.add(
            s.brass,
            tube(
                &[Vec3::new(x, 0.0, 0.0), Vec3::new(x, 0.70, 0.0)],
                |_| 0.0125,
                14,
            ),
        );
        stand.add(
            s.brass,
            lathe(
                &[
                    [0.0, 0.0],
                    [0.034, 0.0],
                    [0.034, 0.005],
                    [0.016, 0.014],
                    [0.0, 0.014],
                ]
                .map(Vec2::from),
                24,
                0.5,
            )
            .at(x, 0.0, 0.0),
        );
        stand.add(
            s.brass,
            knob(0.02)
                .at(x, 0.69, 0.006)
                .placed(turned(0.0, 0.0, 0.0, 0.0)),
        );
    }
    stand.add(
        s.brass,
        tube(
            &[Vec3::new(-0.10, 0.66, 0.0), Vec3::new(0.10, 0.66, 0.0)],
            |_| 0.016,
            16,
        ),
    );
    let spout = curve(
        &[
            Vec3::new(0.0, 0.66, 0.0),
            Vec3::new(0.0, 0.72, 0.02),
            Vec3::new(0.0, 0.80, 0.06),
            Vec3::new(0.0, 0.82, 0.14),
            Vec3::new(0.0, 0.76, 0.19),
            Vec3::new(0.0, 0.73, 0.192),
        ],
        5,
    );
    stand.add(s.brass, tube(&spout, |_| 0.012, 16));
    site.kit.build(stand, turned(4.55, floor, 3.04, 0.0))?;
    // Two basins with mirrors and lamps.
    for (i, x) in [3.35, 4.35].into_iter().enumerate() {
        site.kit
            .build(washbasin(s.clay, s.brass), at(x, floor, 0.0125))?;
        site.solid(
            Vec3::new(x - 0.3, floor, 0.0),
            Vec3::new(x + 0.3, floor + 0.82, 0.5),
        );
        site.kit.build(
            framed(Vec2::new(0.56, 0.80), 0.045, s.brass, s.silver),
            at(x, floor + 1.78, 0.0),
        )?;
        let mut glass = one(s.glass, tumbler());
        for (k, skin) in [s.wool, s.apple].into_iter().enumerate() {
            let lean = leaning(Vec3::new(0.0, 0.012, 0.0), 80.0 * k as f32, 9.0);
            glass.add(
                skin,
                tube(&[Vec3::ZERO, Vec3::Y * 0.165], |_| 0.0032, 8).placed(lean),
            );
        }
        site.kit
            .build(glass, on(x + 0.235, floor + 0.8095, 0.075, 0.0))?;
        site.loose(
            &format!("soap {}", i + 1),
            one(
                s.wax,
                rounded_fine(Vec3::new(0.075, 0.026, 0.05), 0.011, 3).at(0.0, 0.013, 0.0),
            ),
            on(x - 0.235, floor + 0.8095, 0.09, 20.0),
            0.1,
            Vec3::new(0.075, 0.026, 0.05),
        )?;
    }
    for (i, x) in [2.85, 3.85, 4.85].into_iter().enumerate() {
        site.lamp(
            &format!("bathroom lamp {}", i + 1),
            sconce(s.brass, s.milk),
            (globe(0.024), Bands::of_heat(2_900.0), 420.0),
            at(x, floor + 1.68, 0.0),
        )?;
    }
    // A shower behind glass in the corner at the east.
    let mut shower = Assembly::new();
    shower.add(
        s.pane,
        Mesh::wall(Vec2::new(1.0, 2.0), 1.0).placed(turned(5.42, floor + 1.03, 0.52, 90.0)),
    );
    for (a, b) in [
        (Vec3::new(5.42, 0.03, 0.0), Vec3::new(5.42, 0.03, 1.02)),
        (Vec3::new(5.42, 2.03, 0.0), Vec3::new(5.42, 2.03, 1.02)),
        (Vec3::new(5.42, 0.03, 1.02), Vec3::new(5.42, 2.03, 1.02)),
        (Vec3::new(5.42, 2.03, 1.02), Vec3::new(6.5, 2.03, 1.02)),
    ] {
        shower.add(
            s.brass,
            tube(&[a + Vec3::Y * floor, b + Vec3::Y * floor], |_| 0.009, 10),
        );
    }
    shower.add(
        s.marble,
        rounded_between(
            Vec3::new(5.40, floor, 0.012),
            Vec3::new(6.488, floor + 0.028, 1.05),
            0.006,
        ),
    );
    let pipe = curve(
        &[
            Vec3::new(5.96, floor + 1.05, 0.045),
            Vec3::new(5.96, floor + 1.6, 0.045),
            Vec3::new(5.96, floor + 2.1, 0.045),
            Vec3::new(5.96, floor + 2.22, 0.12),
            Vec3::new(5.96, floor + 2.22, 0.36),
            Vec3::new(5.96, floor + 2.18, 0.43),
        ],
        6,
    );
    shower.add(s.brass, tube(&pipe, |_| 0.0095, 14));
    let head = [
        [0.0, 0.0],
        [0.108, 0.0],
        [0.110, 0.003],
        [0.108, 0.010],
        [0.030, 0.022],
        [0.014, 0.05],
        [0.0, 0.05],
    ]
    .map(Vec2::from);
    shower.add(s.brass, lathe(&head, 40, 0.5).at(5.96, floor + 2.125, 0.43));
    shower.add(
        s.brass,
        tube(
            &[
                Vec3::new(5.84, floor + 1.05, 0.045),
                Vec3::new(6.08, floor + 1.05, 0.045),
            ],
            |_| 0.017,
            16,
        ),
    );
    for x in [5.82, 6.10] {
        shower.add(s.brass, knob(0.02).at(x, floor + 1.05, 0.050));
        shower.add(
            s.brass,
            tube(
                &[
                    Vec3::new(x, floor + 1.05, 0.008),
                    Vec3::new(x, floor + 1.05, 0.05),
                ],
                |_| 0.012,
                14,
            ),
        );
    }
    site.kit.build(shower, Affine3A::IDENTITY)?;
    site.solid(
        Vec3::new(5.40, floor, 0.0),
        Vec3::new(5.44, floor + 2.0, 1.02),
    );
    // A chair to rest in, a ladder with towels, and a lamp in the middle.
    site.kit.build(
        armchair(s.terry, s.oak, seed ^ 25),
        turned(1.02, floor, 4.28, 142.0),
    )?;
    site.solid(
        Vec3::new(0.6, floor, 3.9),
        Vec3::new(1.45, floor + 0.9, 4.7),
    );
    site.kit.build(
        round_table(0.22, 0.52, s.marble, s.brass),
        at(1.92, floor, 4.62),
    )?;
    bouquet(
        site,
        s,
        on(1.92, floor + 0.52, 4.62, 0.0),
        9,
        s.rose,
        seed ^ 0x57,
    )?;
    let place = turned(3.86, floor, 4.985, 180.0);
    site.kit.build(ladder(s.oak), place)?;
    for (i, skin) in [s.terry, s.linen].into_iter().enumerate() {
        let t = 0.34 + 0.36 * i as f32;
        let bar = at(0.0, 1.8 * t, 0.40 - 0.385 * t);
        let cloth = towel(Vec2::new(0.36, 0.95), 0.0180, seed ^ (4 + i as u32));
        site.kit.set(skin, cloth, place * bar)?;
    }
    site.solid(
        Vec3::new(3.6, floor, 4.55),
        Vec3::new(4.12, floor + 1.8, 5.0),
    );
    site.lamp(
        "bathroom ceiling lamp",
        lantern(0.20, s.washi, s.iron),
        (globe(0.030), Bands::of_heat(2_900.0), 700.0),
        at(2.3, 5.28, 2.3),
    )?;
    site.kit.set(
        s.iron,
        tube(
            &[Vec3::new(2.3, 5.48, 2.3), Vec3::new(2.3, 5.749, 2.3)],
            |_| 0.0025,
            6,
        ),
        Affine3A::IDENTITY,
    )?;
    let carpet = thick_sheet([12, 24], Vec2::new(1.2, 2.6), 0.008, |p| {
        Vec3::new((p.x - 0.5) * 1.1, 0.0085, -(p.y - 0.5) * 2.3)
    });
    site.kit
        .set(s.small_rug, carpet, turned(2.05, floor, 2.35, 3.0))?;
    // Towels, a stool with a candle, a plant, a rug.
    let mut rail = Assembly::new();
    let (z, y) = (1.35, floor + 1.42);
    rail.add(
        s.brass,
        tube(
            &[Vec3::new(0.12, y, z - 0.36), Vec3::new(0.12, y, z + 0.36)],
            |_| 0.009,
            14,
        ),
    );
    for dz in [-0.33, 0.33] {
        rail.add(
            s.brass,
            tube(
                &[Vec3::new(0.045, y, z + dz), Vec3::new(0.12, y, z + dz)],
                |_| 0.007,
                10,
            ),
        );
        rail.add(
            s.brass,
            rounded(Vec3::new(0.012, 0.05, 0.05), 0.004).at(0.055, y, z + dz),
        );
    }
    site.kit.build(rail, Affine3A::IDENTITY)?;
    site.kit.set(
        s.terry,
        towel(Vec2::new(0.50, 1.25), 0.0145, seed ^ 2),
        turned(0.12, y, z, 90.0),
    )?;
    let mut cabinet = Assembly::new();
    cabinet.add(
        s.oak,
        rounded_between(
            Vec3::new(-0.42, 0.10, -0.18),
            Vec3::new(0.42, 0.78, 0.17),
            0.004,
        ),
    );
    cabinet.add(
        s.marble,
        rounded_between(
            Vec3::new(-0.44, 0.78, -0.185),
            Vec3::new(0.44, 0.80, 0.205),
            0.003,
        ),
    );
    for x in [-0.21, 0.21] {
        cabinet.include(
            panel_front(Vec2::new(0.41, 0.66), s.oak),
            at(x, 0.44, 0.192),
        );
        cabinet.add(
            s.brass,
            knob(0.012).at(x - 0.16 * f32::signum(x), 0.50, 0.192),
        );
    }
    for (x, z) in [(0.38, 0.13), (-0.38, 0.13), (0.38, -0.14), (-0.38, -0.14)] {
        cabinet.add(s.oak, tapered_leg(0.105, 0.045).at(x, 0.0, z));
    }
    site.kit
        .build(cabinet, turned(0.05 + 0.20, floor, 3.2, 90.0))?;
    site.solid(
        Vec3::new(0.05, floor, 2.75),
        Vec3::new(0.46, floor + 0.8, 3.65),
    );
    let top = floor + 0.80;
    site.kit.set(
        s.terry,
        folded(Vec3::new(0.32, 0.20, 0.24), 4),
        on(0.25, top, 2.98, 90.0),
    )?;
    site.kit.set(
        s.glass,
        bottle().placed(Affine3A::from_scale(Vec3::new(1.0, 0.7, 1.0))),
        on(0.22, top, 3.32, 0.0),
    )?;
    site.kit.set(
        s.olive,
        bottle().placed(Affine3A::from_scale(Vec3::new(0.8, 0.55, 0.8))),
        on(0.29, top, 3.42, 0.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.7, 0.5), 0.04, s.oak, s.lake),
        turned(0.05, floor + 1.72, 3.2, 90.0),
    )?;
    site.kit.build(stool(0.46, s.oak), at(3.46, floor, 3.42))?;
    let y = floor + 0.4515;
    site.lamp(
        "bath candle",
        candle(0.075, 0.030, s.wax, s.iron, seed ^ 12),
        (flame(), Bands::of_heat(1_850.0), 12.0),
        on(3.42, y, 3.38, 0.0),
    )?;
    site.kit.set(
        s.terry,
        folded(Vec3::new(0.15, 0.035, 0.12), 2),
        on(3.51, y, 3.48, 30.0),
    )?;
    site.kit.build(
        flowerpot(0.16, 0.28, s.cream, s.earth),
        at(6.12, floor, 4.55),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Fern, seed ^ 16),
        at(6.12, floor + 0.265, 4.55),
    )?;
    site.solid(
        Vec3::new(5.95, floor, 4.38),
        Vec3::new(6.3, floor + 0.5, 4.72),
    );
    let mat = soft(Vec3::new(0.85, 0.018, 0.55), 0.008, 0.003, 3).at(0.0, 0.0092, 0.0);
    site.kit.set(s.terry, mat, turned(3.85, floor, 1.15, 4.0))?;
    Ok(())
}
