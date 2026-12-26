//! What is in the shops, and their signs.

use glam::{Affine3A, Vec2, Vec3};

use super::fronts::{CEILING, PIER};
use super::{Front, Site, Skins, tubes};
use crate::craft::Skin;
use crate::craft::fittings::{Moulding, along};
use crate::craft::furniture::{
    bookcase, books_row, bottle, bowl, chair, cup, earth_globe, folded, knob, lying_book,
    open_book, plate, pot, round_table, sofa, stool, table, tumbler, turned_leg, vase, wall_clock,
    wine_glass,
};
use crate::craft::kit::{Assembly, Model, at, turned};
use crate::craft::lamps::{
    candle, chandelier, flame, globe, lantern, neon, neon_lines, pendant, ring, shaded_lamp,
};
use crate::craft::letters::words;
use crate::craft::noise::Dice;
use crate::craft::places::building::{Laid, laid};
use crate::craft::plants::{Pot, flowerpot, flowers, potted};
use crate::craft::shapes::{
    bow, curve, extrude, lathe, round_rectangle, rounded, rounded_between, rounded_fine, sheet,
    shell, sweep, thick_sheet, tube,
};
use crate::{Bands, LightError, Mesh};

type Done = Result<(), LightError>;

/// Where the boards for names are, and how far their letters stand off.
const SIGN: Vec3 = Vec3::new(0.0, 3.30, 0.078);

fn one(skin: Skin, mesh: Mesh) -> Assembly {
    let mut all = Assembly::new();
    all.add(skin, mesh);
    all
}

/// Neon words in the middle of a front.
fn name(
    site: &mut Site,
    s: &Skins,
    f: &Front,
    (text, high): (&str, f32),
    middle: f32,
    colour: [f32; 3],
) -> Done {
    let (wide, mesh) = neon(text, high);
    let place = f.place * at(middle - wide / 2.0, SIGN.y, SIGN.z);
    tubes(
        site,
        &format!("{} name", f.name),
        mesh,
        Bands::of_lit_colour(colour),
        330.0,
        place,
        s,
        true,
    )
}

/// Lines of neon at a place, with their colour.
fn drawing(
    site: &mut Site,
    s: &Skins,
    name: &str,
    lines: &[Vec<Vec2>],
    colour: [f32; 3],
    place: Affine3A,
) -> Done {
    tubes(
        site,
        name,
        neon_lines(lines, 0.0055),
        Bands::of_lit_colour(colour),
        280.0,
        place,
        s,
        false,
    )
}

/// Words of thin wire, for what is smaller than a sign.
fn small_word(text: &str, high: f32) -> (f32, Mesh) {
    let (wide, lines) = words(text, 0.22);
    let lines: Vec<Vec<Vec2>> = lines
        .into_iter()
        .map(|line| line.into_iter().map(|p| p * high).collect())
        .collect();
    (wide * high, neon_lines(&lines, 0.04 * high))
}

/// Lamps that hang in a row.
fn hanging(
    site: &mut Site,
    s: &Skins,
    f: &Front,
    what: &str,
    spots: &[[f32; 2]],
    (cord, paint, kelvins, lumens): (f32, Skin, f64, f32),
) -> Done {
    for (i, [x, z]) in spots.iter().enumerate() {
        site.lamp(
            &format!("{} {what} {}", f.name, i + 1),
            pendant(cord, paint, s.enamel, s.brass),
            (globe(0.03), Bands::of_heat(kelvins), lumens),
            f.place * at(*x, CEILING, *z),
        )?;
    }
    Ok(())
}

pub(super) fn books(site: &mut Site, s: &Skins, f: &Front, deep: f32, seed: u32) -> Done {
    let mut dice = Dice::new(seed ^ 0xe1);
    let size = Vec3::new(1.10, 2.55, 0.30);
    let mut cases = vec![];
    for i in 0..3 {
        let (mut all, rooms) = bookcase(size, 6, s.walnut);
        for (k, (y, room)) in rooms.into_iter().enumerate() {
            let row = books_row(
                size.x - 0.06,
                room,
                0.26,
                0.97,
                seed ^ (i * 20 + k as u32 + 7),
                s.books,
                s.paper,
            );
            all.include(row, at(0.0, y + 0.0004, size.z / 2.0 - 0.025));
        }
        cases.push(site.kit.model(all)?);
    }
    let count = ((f.wide - 0.4) / 1.115) as usize;
    let start = (f.wide - count as f32 * 1.115) / 2.0;
    for i in 0..count {
        let x = start + 1.115 * (i as f32 + 0.5);
        site.kit
            .put(&cases[i % 3], f.place * at(x, 0.0, 0.17 - deep));
    }
    f.solid(
        site,
        Vec3::new(0.0, 0.0, -deep),
        Vec3::new(f.wide, 2.6, 0.32 - deep),
    );
    for (x, turn) in [(0.27, 90.0), (f.wide - 0.27, -90.0)] {
        for i in 0..3 {
            let z = -1.95 - 1.115 * i as f32;
            site.kit
                .put(&cases[(i + 1) % 3], f.place * turned(x, 0.0, z, turn));
        }
        f.solid(
            site,
            Vec3::new(x - 0.17, 0.0, -4.8),
            Vec3::new(x + 0.17, 2.6, -1.4),
        );
    }
    let pile = |site: &mut Site, dice: &mut Dice, place: Affine3A, count: u32| -> Done {
        let mut y = 0.0;
        for _ in 0..count {
            let size = Vec3::new(
                dice.within(0.022, 0.045),
                dice.within(0.20, 0.27),
                dice.within(0.14, 0.18),
            );
            let which = dice.whole() % 88;
            site.kit.build(
                lying_book(size, which, s.books, s.paper),
                place * turned(dice.about(0.01), y, dice.about(0.01), dice.about(9.0)),
            )?;
            y += size.x + 0.0006;
        }
        Ok(())
    };
    // A table in the middle with what is new.
    let middle = f.wide * 0.52;
    let desk = Vec3::new(2.1, 0.76, 0.95);
    site.kit.build(
        table(desk, turned_leg(0.72, 0.075), s.oak),
        f.place * at(middle, 0.0, -2.9),
    )?;
    f.solid(
        site,
        Vec3::new(middle - 1.0, 0.0, -3.4),
        Vec3::new(middle + 1.0, 0.8, -2.4),
    );
    for i in 0..5 {
        for z in [-3.12, -2.68] {
            let x = middle - 0.82 + 0.41 * i as f32;
            let count = 1 + dice.below(6) as u32;
            let place = f.place * turned(x, desk.y + 0.0004, z, dice.about(12.0));
            pile(site, &mut dice, place, count)?;
        }
    }
    // The window: steps with books and a globe.
    for (x0, x1) in [
        (PIER + 0.1, f.wide * 0.60),
        (f.wide * 0.82, f.wide - PIER - 0.1),
    ] {
        let mut steps = Assembly::new();
        steps.add(
            s.oak,
            rounded_between(
                Vec3::new(x0, -0.004, -1.12),
                Vec3::new(x1, 0.60, -0.31),
                0.004,
            ),
        );
        steps.add(
            s.oak,
            rounded_between(
                Vec3::new(x0 + 0.02, 0.58, -1.10),
                Vec3::new(x1 - 0.02, 0.80, -0.78),
                0.004,
            ),
        );
        site.kit.build(steps, f.place)?;
        f.solid(site, Vec3::new(x0, 0.0, -1.12), Vec3::new(x1, 0.8, -0.3));
        let mut x = x0 + 0.22;
        while x < x1 - 0.2 {
            match dice.below(4) {
                0 => site
                    .kit
                    .build(
                        open_book(s.print, s.leather),
                        f.place * turned(x, 0.6008, -0.55, dice.about(14.0)),
                    )
                    .map(|_| ())?,
                1 | 2 => {
                    let count = 1 + dice.below(4) as u32;
                    let place = f.place * turned(x, 0.6004, -0.54, 90.0 + dice.about(20.0));
                    pile(site, &mut dice, place, count)?;
                }
                _ => {}
            }
            let long = 0.34;
            let row = books_row(long, 0.36, 0.22, 1.0, dice.whole(), s.books, s.paper);
            site.kit.build(row, f.place * at(x, 0.8004, -0.85))?;
            x += 0.46;
        }
    }
    site.kit.build(
        earth_globe(s.earth_map, s.walnut, s.brass),
        f.place * turned(f.wide * 0.80, 0.0, -1.3, 20.0) * Affine3A::from_scale(Vec3::splat(1.0)),
    )?;
    hanging(
        site,
        s,
        f,
        "lamp",
        &[
            [1.9, -1.6],
            [f.wide - 1.9, -1.6],
            [middle, -2.9],
            [1.9, -4.4],
            [f.wide - 1.9, -4.4],
        ],
        (0.75, s.green, 2_700.0, 1_050.0),
    )?;
    name(site, s, f, ("BOOKS", 0.40), f.wide / 2.0, [1.0, 0.42, 0.08])
}

/// Bottles on a shelf.
fn bottles(s: &Skins, long: f32, dice: &mut Dice) -> Assembly {
    let mut all = Assembly::new();
    let shapes = [s.olive, s.amber, s.glass, s.blue_glass];
    let mut spots: Vec<Vec<Affine3A>> = vec![vec![]; shapes.len()];
    let count = (long / 0.105) as u32;
    for i in 0..count {
        if dice.chance(0.08) {
            continue;
        }
        let x = -long / 2.0 + (i as f32 + 0.5) * long / count as f32 + dice.about(0.008);
        spots[dice.below(shapes.len())].push(
            turned(x, 0.0004, dice.about(0.02), dice.unit() * 360.0)
                * Affine3A::from_scale(Vec3::new(1.0, dice.within(0.86, 1.06), 1.0)),
        );
    }
    for (skin, spots) in shapes.into_iter().zip(spots) {
        if !spots.is_empty() {
            all.copies(skin, bottle(), spots);
        }
    }
    all
}

pub(super) fn bar(site: &mut Site, s: &Skins, f: &Front, deep: f32, seed: u32) -> Done {
    let mut dice = Dice::new(seed ^ 0xe2);
    let wide = f.wide;
    // The bar along the back.
    let (z, x0, x1) = (-deep + 1.75, 1.3, wide - 0.9);
    let mut all = Assembly::new();
    all.add(
        s.walnut,
        rounded_between(
            Vec3::new(x0 + 0.06, 0.10, z - 0.28),
            Vec3::new(x1, 1.04, z + 0.28),
            0.004,
        ),
    );
    all.add(
        s.black,
        rounded_between(
            Vec3::new(x0 + 0.10, -0.004, z - 0.25),
            Vec3::new(x1 - 0.01, 0.11, z + 0.22),
            0.004,
        ),
    );
    all.add(
        s.black_marble,
        rounded_between(
            Vec3::new(x0, 1.04, z - 0.34),
            Vec3::new(x1 + 0.01, 1.085, z + 0.40),
            0.008,
        ),
    );
    let count = ((x1 - x0) / 0.78) as u32;
    for i in 0..count {
        let x = x0 + 0.06 + (x1 - x0 - 0.06) * (i as f32 + 0.5) / count as f32;
        all.add(
            s.walnut,
            rounded(Vec3::new(0.60, 0.66, 0.024), 0.010).at(x, 0.58, z + 0.285),
        );
    }
    let rail = [
        Vec3::new(x0 + 0.1, 0.20, z + 0.46),
        Vec3::new(x1 - 0.05, 0.20, z + 0.46),
    ];
    all.add(s.brass, tube(&rail, |_| 0.019, 14));
    for i in 0..5 {
        let x = x0 + 0.3 + (x1 - x0 - 0.6) * i as f32 / 4.0;
        all.add(
            s.brass,
            tube(
                &[Vec3::new(x, 0.20, z + 0.46), Vec3::new(x, 0.20, z + 0.21)],
                |_| 0.012,
                10,
            ),
        );
    }
    // Shelves before a mirror.
    let back = -deep;
    all.add(
        s.silver,
        rounded_between(
            Vec3::new(x0 + 0.2, 1.12, back + 0.001),
            Vec3::new(x1 - 0.2, 2.62, back + 0.014),
            0.002,
        ),
    );
    all.add(
        s.walnut,
        rounded_between(
            Vec3::new(x0, -0.004, back - 0.001),
            Vec3::new(x1, 0.92, back + 0.42),
            0.004,
        ),
    );
    for y in [1.10, 1.58, 2.06] {
        all.add(
            s.walnut,
            rounded_between(
                Vec3::new(x0 + 0.12, y - 0.028, back + 0.002),
                Vec3::new(x1 - 0.12, y, back + 0.24),
                0.003,
            ),
        );
        all.include(
            bottles(s, x1 - x0 - 0.5, &mut dice),
            at((x0 + x1) / 2.0, y, back + 0.15),
        );
    }
    for x in [x0 + 0.06, x1 - 0.06] {
        all.add(
            s.walnut,
            rounded_between(
                Vec3::new(x - 0.07, 0.90, back + 0.001),
                Vec3::new(x + 0.07, 2.74, back + 0.27),
                0.004,
            ),
        );
    }
    all.add(
        s.walnut,
        rounded_between(
            Vec3::new(x0 - 0.06, 2.72, back + 0.0005),
            Vec3::new(x1 + 0.06, 2.90, back + 0.34),
            0.010,
        ),
    );
    // Glasses, and a coffee machine.
    let mut glasses = vec![];
    for i in 0..9 {
        glasses.push(at(
            x0 + 0.5 + 0.12 * i as f32,
            1.0854,
            z - 0.18 + dice.about(0.02),
        ));
    }
    all.copies(s.glass, tumbler(), glasses);
    site.kit.build(all, f.place)?;
    site.kit.build(
        espresso(s),
        f.place * turned(x1 - 1.1, 0.9204, back + 0.21, 0.0),
    )?;
    f.solid(
        site,
        Vec3::new(x0, 0.0, z - 0.34),
        Vec3::new(x1, 1.1, z + 0.4),
    );
    f.solid(
        site,
        Vec3::new(x0, 0.0, back),
        Vec3::new(x1, 2.9, back + 0.42),
    );
    let one_stool = site.kit.model(bar_stool(s))?;
    for i in 0..6 {
        let x = x0 + 0.55 + (x1 - x0 - 1.0) * i as f32 / 5.0;
        site.kit.put(
            &one_stool,
            f.place * turned(x, 0.0004, z + 0.78 + dice.about(0.04), dice.unit() * 90.0),
        );
    }
    // Tables at the window, each with a candle.
    let seat = site.kit.model(chair(s.walnut, s.red_leather))?;
    let round = site.kit.model(round_table(0.36, 0.74, s.marble, s.iron))?;
    for (i, (x, z)) in [(1.35, -1.15), (3.05, -1.35), (wide - 1.35, -1.15)]
        .into_iter()
        .enumerate()
    {
        let here = f.place * at(x, 0.0004, z);
        site.kit.put(&round, here);
        f.solid(
            site,
            Vec3::new(x - 0.3, 0.0, z - 0.3),
            Vec3::new(x + 0.3, 0.76, z + 0.3),
        );
        for turn in [70.0, 250.0] {
            site.kit.put(
                &seat,
                here * turned(0.0, 0.0, 0.0, turn + dice.about(14.0)) * at(0.0, 0.0, -0.66),
            );
        }
        site.lamp(
            &format!("bar candle {}", i + 1),
            candle(0.09, 0.024, s.wax, s.black, i as u32),
            (flame(), Bands::of_heat(1_900.0), 12.5),
            here * at(0.05, 0.7604, 0.04),
        )?;
        for (skin, mesh, dx, dz) in [
            (s.glass, wine_glass(), -0.14, 0.06),
            (s.glass, tumbler(), 0.10, -0.15),
            (s.clay, plate(0.075), -0.08, -0.14),
        ] {
            site.kit.set(skin, mesh, here * at(dx, 0.7604, dz))?;
        }
        site.kit
            .set(s.clay, cup(0.032, 0.055), here * at(-0.08, 0.768, -0.14))?;
    }
    hanging(
        site,
        s,
        f,
        "lamp",
        &[
            [x0 + 0.9, z + 0.05],
            [(x0 + x1) / 2.0, z + 0.05],
            [x1 - 0.9, z + 0.05],
            [2.2, -1.9],
            [wide - 1.7, -1.9],
        ],
        (1.05, s.black, 2_400.0, 520.0),
    )?;
    // A strip of light under the shelf lights the bottles.
    site.glow(
        "bar shelf",
        {
            let shape = rounded(Vec3::new(x1 - x0 - 0.5, 0.010, 0.014), 0.003);
            let area = shape.area();
            (shape, vec![at((x0 + x1) / 2.0, 2.70, back + 0.20)], area)
        },
        (Bands::of_heat(2_600.0), 900.0),
        f.place,
        Vec3::from(
            f.place
                .transform_point3a(Vec3::new(wide / 2.0, 2.7, back + 0.2).into()),
        ),
    )?;
    // The name with a moon.
    name(
        site,
        s,
        f,
        ("LUNA", 0.46),
        wide / 2.0 + 0.35,
        [0.22, 0.42, 1.0],
    )?;
    let moon = bow(0.27, 40.0, 320.0, 22);
    let inner: Vec<Vec2> = bow(0.215, 58.0, 302.0, 18)
        .into_iter()
        .map(|p| p + Vec2::X * 0.095)
        .collect();
    drawing(
        site,
        s,
        "bar moon",
        &[moon, inner],
        [1.0, 0.78, 0.30],
        f.place * at(wide / 2.0 - 1.02, SIGN.y + 0.23, SIGN.z),
    )?;
    let glass = vec![
        [[-0.16, 0.30], [0.0, 0.12], [0.16, 0.30], [-0.16, 0.30]]
            .map(Vec2::from)
            .to_vec(),
        [[0.0, 0.12], [0.0, -0.10]].map(Vec2::from).to_vec(),
        [[-0.09, -0.10], [0.09, -0.10]].map(Vec2::from).to_vec(),
    ];
    let z_ = -0.23;
    drawing(
        site,
        s,
        "bar glass",
        &glass,
        [1.0, 0.14, 0.45],
        f.place * at(wide - 1.35, 1.90, z_),
    )?;
    drawing(
        site,
        s,
        "bar olive",
        &[
            bow(0.030, 0.0, 360.0, 14),
            [[0.03, 0.02], [0.13, 0.13]].map(Vec2::from).to_vec(),
        ],
        [0.2, 1.0, 0.25],
        f.place * at(wide - 1.36, 2.14, z_),
    )
}

/// A machine for coffee with two spouts.
fn espresso(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    all.add(
        s.chrome,
        rounded_fine(Vec3::new(0.70, 0.12, 0.40), 0.015, 2).at(0.0, 0.065, 0.0),
    );
    all.add(
        s.red,
        rounded_fine(Vec3::new(0.74, 0.22, 0.30), 0.035, 3).at(0.0, 0.46, -0.03),
    );
    all.add(
        s.chrome,
        rounded_fine(Vec3::new(0.64, 0.26, 0.16), 0.01, 2).at(0.0, 0.24, -0.09),
    );
    for x in [-0.18, 0.18] {
        let head = [[0.0, 0.0], [0.036, 0.0], [0.04, 0.05], [0.0, 0.05]];
        all.add(
            s.chrome,
            lathe(&head.map(Vec2::from), 20, 0.4).at(x, 0.305, 0.09),
        );
        all.add(
            s.black,
            tube(
                &[Vec3::new(x, 0.315, 0.11), Vec3::new(x, 0.30, 0.26)],
                |_| 0.013,
                10,
            ),
        );
        all.add(s.clay, cup(0.030, 0.05).at(x, 0.1256, 0.10));
    }
    for i in 0..10 {
        let (x, z) = (
            -0.27 + 0.135 * (i % 5) as f32,
            -0.09 + 0.12 * (i / 5) as f32,
        );
        all.add(s.clay, cup(0.032, 0.055).at(x, 0.5706, z));
    }
    all
}

fn bar_stool(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let foot = [
        [0.0, 0.0],
        [0.20, 0.0],
        [0.20, 0.012],
        [0.06, 0.03],
        [0.026, 0.05],
        [0.026, 0.66],
        [0.09, 0.68],
        [0.0, 0.685],
    ];
    all.add(s.chrome, lathe(&foot.map(Vec2::from), 32, 0.5));
    let seat = curve(
        &[
            Vec2::new(0.0, 0.68),
            Vec2::new(0.15, 0.68),
            Vec2::new(0.18, 0.70),
            Vec2::new(0.182, 0.735),
            Vec2::new(0.15, 0.765),
            Vec2::new(0.0, 0.77),
        ],
        4,
    );
    all.add(s.red_leather, lathe(&seat, 32, 0.9));
    all.add(s.chrome, ring(0.184, 0.008, 32, 8).at(0.0, 0.715, 0.0));
    all.add(s.chrome, ring(0.13, 0.008, 32, 8).at(0.0, 0.27, 0.0));
    for turn in 0..3 {
        let (sin, cos) = libm::sincosf(turn as f32 * std::f32::consts::TAU / 3.0);
        all.add(
            s.chrome,
            tube(
                &[
                    Vec3::new(0.0, 0.27, 0.0),
                    Vec3::new(0.13 * sin, 0.27, 0.13 * cos),
                ],
                |_| 0.006,
                8,
            ),
        );
    }
    all
}

/// A set with a wooden case, and where its picture goes.
fn television(s: &Skins, wood: Skin) -> (Assembly, Affine3A) {
    let mut all = Assembly::new();
    let size = Vec3::new(0.64, 0.46, 0.36);
    all.add(
        wood,
        rounded_fine(size, 0.022, 3).at(0.0, size.y / 2.0, 0.0),
    );
    let screen = at(-0.075, 0.245, size.z / 2.0);
    all.add(
        s.ivory,
        crate::craft::fittings::around(
            Vec2::new(0.415, 0.315),
            &[
                [0.0, -0.01],
                [0.026, -0.01],
                [0.026, 0.006],
                [0.014, 0.014],
                [0.0, 0.006],
            ]
            .map(Vec2::from),
            true,
        )
        .placed(screen * at(0.0, -0.1575, 0.0)),
    );
    for y in [0.33, 0.24] {
        all.add(s.brass, knob(0.018).at(0.245, y, size.z / 2.0 - 0.001));
    }
    for i in 0..6 {
        all.add(
            s.black,
            rounded(Vec3::new(0.085, 0.006, 0.006), 0.002).at(
                0.245,
                0.09 + 0.016 * i as f32,
                size.z / 2.0,
            ),
        );
    }
    for side in [-1.0_f32, 1.0] {
        all.add(
            s.chrome,
            tube(
                &[
                    Vec3::new(side * 0.01, size.y - 0.004, -0.05),
                    Vec3::new(side * 0.24, size.y + 0.42, -0.08),
                ],
                |t| 0.003 - 0.001 * t,
                8,
            ),
        );
    }
    (all, screen)
}

fn radio(s: &Skins, case: Skin) -> Assembly {
    let mut all = Assembly::new();
    all.add(
        case,
        rounded_fine(Vec3::new(0.40, 0.24, 0.17), 0.03, 3).at(0.0, 0.12, 0.0),
    );
    all.add(
        s.linen,
        rounded(Vec3::new(0.19, 0.15, 0.012), 0.005).at(-0.075, 0.12, 0.083),
    );
    all.add(
        s.ivory,
        crate::craft::lamps::ring(0.052, 0.006, 32, 8).placed(
            at(0.105, 0.145, 0.086) * Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2),
        ),
    );
    all.add(
        s.black,
        plate(0.048).placed(
            at(0.105, 0.145, 0.0845) * Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2),
        ),
    );
    for x in [0.075, 0.135] {
        all.add(s.brass, knob(0.012).at(x, 0.05, 0.084));
    }
    all
}

pub(super) fn radios(site: &mut Site, s: &Skins, f: &Front, deep: f32, seed: u32) -> Done {
    let mut dice = Dice::new(seed ^ 0xe3);
    let picture = |site: &mut Site, name: &str, which: usize, place: Affine3A| {
        let screen = thick_sheet([10, 8], Vec2::new(0.42, 0.32), 0.003, |p| {
            let q = p * 2.0 - 1.0;
            Vec3::new(
                q.x * 0.21,
                q.y * 0.16,
                0.002 + 0.016 * (1.0 - q.x * q.x) * (1.0 - q.y * q.y),
            )
        });
        site.bright(name, s.screens[which], screen, place)
    };
    // In the window: a step with sets that all run.
    let mut all = Assembly::new();
    let (x0, x1) = (PIER + 0.1, f.wide * 0.66);
    for (low, y, in_, z0, z1) in [
        (-0.004, 0.50, 0.0, -1.45, -0.32),
        (0.3, 0.98, 0.003, -1.43, -0.92),
    ] {
        all.add(
            s.teal,
            rounded_between(
                Vec3::new(x0 + in_, low, z0),
                Vec3::new(x1 - in_, y, z1),
                0.004,
            ),
        );
    }
    site.kit.build(all, f.place)?;
    f.solid(site, Vec3::new(x0, 0.0, -1.45), Vec3::new(x1, 1.4, -0.3));
    let mut number = 0;
    let count = ((x1 - x0) / 0.82) as u32;
    for (y, z) in [(0.5003, -0.62), (0.9803, -1.18)] {
        for i in 0..count {
            let x = x0 + (x1 - x0) * (i as f32 + 0.5) / count as f32 + dice.about(0.04);
            let (set, screen) = television(s, [s.walnut, s.oak, s.red][dice.below(3)]);
            let place = f.place * turned(x, y, z, dice.about(9.0));
            site.kit.build(set, place)?;
            number += 1;
            picture(
                site,
                &format!("television {number}"),
                (number as usize * 3 + 1) % s.screens.len(),
                place * screen,
            )?;
        }
    }
    // Shelves at the back with radios.
    let mut shelves = Assembly::new();
    for y in [0.55, 1.05, 1.55, 2.05] {
        shelves.add(
            s.oak,
            rounded_between(
                Vec3::new(0.4, y - 0.03, -deep + 0.001),
                Vec3::new(f.wide - 0.4, y, -deep + 0.34),
                0.003,
            ),
        );
    }
    site.kit.build(shelves, f.place)?;
    let models: Vec<Model> = [s.walnut, s.ivory, s.red, s.teal]
        .into_iter()
        .map(|skin| site.kit.model(radio(s, skin)))
        .collect::<Result<_, _>>()?;
    for y in [0.5504, 1.0504, 1.5504, 2.0504] {
        let mut x = 0.7;
        while x < f.wide - 0.6 {
            if dice.chance(0.88) {
                site.kit.put(
                    &models[dice.below(4)],
                    f.place * turned(x, y, -deep + 0.17, dice.about(10.0)),
                );
            }
            x += dice.within(0.46, 0.60);
        }
    }
    f.solid(
        site,
        Vec3::new(0.3, 0.0, -deep),
        Vec3::new(f.wide - 0.3, 2.2, -deep + 0.36),
    );
    site.kit.build(
        table(Vec3::new(1.6, 0.92, 0.6), turned_leg(0.88, 0.07), s.oak),
        f.place * at(f.wide * 0.60, 0.0004, -3.1),
    )?;
    site.kit.put(
        &models[0],
        f.place * turned(f.wide * 0.60 - 0.3, 0.9204, -3.1, 14.0),
    );
    f.solid(
        site,
        Vec3::new(f.wide * 0.60 - 0.8, 0.0, -3.4),
        Vec3::new(f.wide * 0.60 + 0.8, 0.95, -2.8),
    );
    hanging(
        site,
        s,
        f,
        "lamp",
        &[[1.8, -2.4], [f.wide - 1.8, -2.4], [f.wide / 2.0, -3.7]],
        (0.55, s.ivory, 3_000.0, 480.0),
    )?;
    name(site, s, f, ("RADIO", 0.42), f.wide / 2.0, [1.0, 0.62, 0.05])?;
    let bolt: Vec<Vec2> = [
        [0.06, 0.52],
        [-0.10, 0.20],
        [0.02, 0.22],
        [-0.06, -0.08],
        [0.14, 0.28],
        [0.02, 0.26],
        [0.06, 0.52],
    ]
    .map(Vec2::from)
    .to_vec();
    for (i, side) in [-1.0_f32, 1.0].into_iter().enumerate() {
        drawing(
            site,
            s,
            &format!("radio bolt {}", i + 1),
            std::slice::from_ref(&bolt),
            [0.05, 0.9, 0.75],
            f.place * at(f.wide / 2.0 + side * 1.42, SIGN.y, SIGN.z),
        )?;
    }
    Ok(())
}

/// A bucket of zinc, 30 cm high.
fn bucket() -> Mesh {
    shell(
        &[
            Vec2::ZERO,
            Vec2::new(0.095, 0.0),
            Vec2::new(0.10, 0.012),
            Vec2::new(0.128, 0.285),
            Vec2::new(0.137, 0.290),
            Vec2::new(0.137, 0.300),
        ],
        0.0015,
        32,
        0.6,
    )
}

pub(super) fn florist(site: &mut Site, s: &Skins, f: &Front, deep: f32, seed: u32) -> Done {
    let mut dice = Dice::new(seed ^ 0xe4);
    // Bunches of five kinds in their buckets.
    let mut kinds = vec![];
    for (i, petal) in s.petals.iter().enumerate() {
        let [stems, leaves, blossoms] = flowers(
            17,
            [0.44, 0.36, 0.52, 0.40, 0.46][i],
            [0.17, 0.15, 0.19, 0.16, 0.17][i],
            [0.050, 0.038, 0.060, 0.044, 0.050][i],
            seed ^ (i as u32 + 70),
        );
        let mut all = Assembly::new();
        all.add(s.zinc, bucket());
        all.add(s.stem, stems.at(0.0, 0.05, 0.0));
        all.add(s.leaves, leaves.at(0.0, 0.05, 0.0));
        all.add(*petal, blossoms.at(0.0, 0.05, 0.0));
        kinds.push(site.kit.model(all)?);
    }
    // Steps in the window, and some outside.
    let mut steps = Assembly::new();
    let (x0, x1) = (PIER + 0.1, f.wide * 0.60);
    for (y, z0, z1) in [
        (0.30, -0.72, -0.31),
        (0.62, -1.12, -0.70),
        (0.94, -1.52, -1.10),
    ] {
        steps.add(
            s.oak,
            rounded_between(Vec3::new(x0, y - 0.03, z0), Vec3::new(x1, y, z1), 0.004),
        );
        for x in [x0 + 0.03, (x0 + x1) / 2.0, x1 - 0.03] {
            steps.add(
                s.oak,
                rounded_between(
                    Vec3::new(x - 0.02, -0.004, z0 + 0.02),
                    Vec3::new(x + 0.02, y - 0.02, z1 - 0.02),
                    0.003,
                ),
            );
        }
        let count = ((x1 - x0) / 0.36) as u32;
        for i in 0..count {
            let x = x0 + (x1 - x0) * (i as f32 + 0.5) / count as f32;
            site.kit.put(
                &kinds[(i as usize * 2 + (y * 10.0) as usize) % 5],
                f.place
                    * turned(
                        x + dice.about(0.02),
                        y + 0.0004,
                        (z0 + z1) / 2.0,
                        dice.unit() * 360.0,
                    ),
            );
        }
    }
    site.kit.build(steps, f.place)?;
    f.solid(site, Vec3::new(x0, 0.0, -1.52), Vec3::new(x1, 1.3, -0.3));
    for (i, x) in [0.75, 1.15, 1.58, 2.02, 2.44].into_iter().enumerate() {
        for z in [0.30, 0.66] {
            if z > 0.5 && i % 2 == 1 {
                continue;
            }
            site.kit.put(
                &kinds[(i * 2 + (z * 4.0) as usize) % 5],
                f.place
                    * turned(
                        x + dice.about(0.03),
                        0.0012,
                        z + dice.about(0.03),
                        dice.unit() * 360.0,
                    ),
            );
        }
    }
    f.solid(site, Vec3::new(0.5, 0.0, 0.1), Vec3::new(2.7, 0.5, 0.85));
    // Plants at the back and on the counter.
    let mut counter = Assembly::new();
    let (c0, c1) = (f.wide * 0.35, f.wide - 1.1);
    counter.add(
        s.green,
        rounded_between(
            Vec3::new(c0, -0.004, -deep + 1.2),
            Vec3::new(c1, 0.92, -deep + 1.75),
            0.004,
        ),
    );
    counter.add(
        s.marble,
        rounded_between(
            Vec3::new(c0 - 0.03, 0.92, -deep + 1.17),
            Vec3::new(c1 + 0.03, 0.955, -deep + 1.80),
            0.006,
        ),
    );
    for y in [1.2, 1.75, 2.3] {
        counter.add(
            s.oak,
            rounded_between(
                Vec3::new(0.5, y - 0.03, -deep + 0.001),
                Vec3::new(f.wide - 0.5, y, -deep + 0.30),
                0.003,
            ),
        );
    }
    site.kit.build(counter, f.place)?;
    f.solid(
        site,
        Vec3::new(c0, 0.0, -deep + 1.17),
        Vec3::new(c1, 0.96, -deep + 1.8),
    );
    let mut pots = vec![];
    for (i, kind) in [Pot::Fern, Pot::Sword, Pot::Herb].into_iter().enumerate() {
        let r = if kind == Pot::Herb { 0.07 } else { 0.12 };
        let mut all = flowerpot(r, r * 1.7, s.terracotta, s.earth);
        let (stem, leaf) = potted(kind, seed ^ (i as u32 + 3));
        let up = at(0.0, r * 1.7 * 0.94, 0.0);
        if !stem.faces.is_empty() {
            all.add(s.stem, stem.placed(up));
        }
        all.add(s.leaves, leaf.placed(up));
        pots.push(site.kit.model(all)?);
    }
    for y in [1.2004, 1.7504, 2.3004] {
        let mut x = 0.75;
        while x < f.wide - 0.6 {
            let which = if y > 2.2 { 0 } else { 1 + dice.below(2) };
            site.kit.put(
                &pots[which],
                f.place * turned(x, y, -deep + 0.16, dice.unit() * 360.0),
            );
            x += dice.within(0.34, 0.52);
        }
    }
    for x in [f.wide - 0.75, f.wide - 1.35] {
        site.kit.put(
            &pots[0],
            f.place * turned(x, 0.0004, -1.0 - dice.unit() * 0.4, dice.unit() * 360.0),
        );
    }
    site.kit.build(
        one(s.clay, vase(0.30)),
        f.place * at(c0 + 0.5, 0.9554, -deep + 1.5),
    )?;
    site.kit
        .put(&kinds[3], f.place * at(c1 - 0.5, 0.9554, -deep + 1.48));
    // Its light is on until late, for the plants.
    for (i, x) in [1.4, f.wide / 2.0, f.wide - 1.4].into_iter().enumerate() {
        fluorescent(
            site,
            s,
            &format!("florist tube {}", i + 1),
            f.place * turned(x, CEILING, -1.9, 90.0),
            3_500.0,
            1_900.0,
        )?;
    }
    awning(site, s, f, s.awning)?;
    name(
        site,
        s,
        f,
        ("FLOWERS", 0.36),
        f.wide / 2.0,
        [0.16, 1.0, 0.30],
    )?;
    let mut petal = vec![];
    for i in 0..6 {
        let turn = i as f32 * std::f32::consts::TAU / 6.0;
        let way = Vec2::new(libm::cosf(turn), libm::sinf(turn));
        let line: Vec<Vec2> = bow(
            0.070,
            turn.to_degrees() - 128.0,
            turn.to_degrees() + 128.0,
            10,
        )
        .into_iter()
        .map(|p| p + way * 0.135)
        .collect();
        petal.push(line);
    }
    drawing(
        site,
        s,
        "florist blossom",
        &petal,
        [1.0, 0.18, 0.55],
        f.place * at(f.wide / 2.0 - 1.45, SIGN.y + 0.18, SIGN.z),
    )?;
    drawing(
        site,
        s,
        "florist heart",
        &[bow(0.045, 0.0, 360.0, 16)],
        [1.0, 0.70, 0.12],
        f.place * at(f.wide / 2.0 - 1.45, SIGN.y + 0.18, SIGN.z),
    )
}

/// A tube of 1.2 m on its holder at the ceiling, along `x`.
fn fluorescent(
    site: &mut Site,
    s: &Skins,
    name: &str,
    place: Affine3A,
    kelvins: f64,
    lumens: f32,
) -> Done {
    let mut all = Assembly::new();
    all.add(
        s.enamel,
        rounded(Vec3::new(1.26, 0.045, 0.09), 0.008).at(0.0, -0.022, 0.0),
    );
    for x in [-0.605, 0.605] {
        all.add(
            s.ivory,
            rounded(Vec3::new(0.022, 0.06, 0.034), 0.005).at(x, -0.07, 0.0),
        );
    }
    site.kit.build(all, place)?;
    let shape = tube(
        &[Vec3::new(-0.60, -0.085, 0.0), Vec3::new(0.60, -0.085, 0.0)],
        |_| 0.013,
        10,
    );
    let area = shape.area();
    site.glow(
        name,
        (shape, vec![Affine3A::IDENTITY], area),
        (Bands::of_heat(kelvins), lumens),
        place,
        Vec3::from(place.translation),
    )?;
    Ok(())
}

/// Cloth on a frame over a shop window.
fn awning(site: &mut Site, s: &Skins, f: &Front, cloth: Skin) -> Done {
    let (x0, x1) = (0.25, f.wide - 0.25);
    let (top, low) = (Vec2::new(3.02, 0.06), Vec2::new(2.42, 1.30));
    let mut all = Assembly::new();
    let size = Vec2::new(x1 - x0, 1.62);
    all.add(
        cloth,
        thick_sheet([40, 14], size, 0.002, |p| {
            let t = 1.0 - p.y;
            let x = x0 + (x1 - x0) * p.x;
            // It hangs through between its ribs, and has a border that hangs down.
            let ribs = 5.0;
            let sag = libm::sinf(std::f32::consts::PI * (p.x * ribs).fract()).abs();
            if t < 0.86 {
                let q = t / 0.86;
                let on = top.lerp(low, q);
                Vec3::new(
                    x,
                    on.x - 0.035 * sag * libm::sinf(std::f32::consts::PI * q),
                    on.y,
                )
            } else {
                let q = (t - 0.86) / 0.14;
                let wave = 0.012 * libm::sinf(p.x * 60.0) * q;
                Vec3::new(x, low.x - 0.20 * q, low.y + wave)
            }
        }),
    );
    all.add(
        s.iron,
        tube(
            &[
                Vec3::new(x0, low.x - 0.012, low.y),
                Vec3::new(x1, low.x - 0.012, low.y),
            ],
            |_| 0.011,
            10,
        ),
    );
    for x in [x0 + 0.02, x1 - 0.02] {
        all.add(
            s.iron,
            tube(
                &[Vec3::new(x, 2.28, 0.02), Vec3::new(x, low.x - 0.012, low.y)],
                |_| 0.010,
                8,
            ),
        );
    }
    site.kit.build(all, f.place)?;
    Ok(())
}

/// A machine for washing with a round door. Its feet are at the origin.
fn washer(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let size = Vec3::new(0.66, 0.98, 0.62);
    // A box with a round hole: rings from the drum to the edges of the front.
    all.add(
        s.enamel,
        crate::craft::shapes::pierced(
            Vec2::new(size.x, size.y),
            0.012,
            &[crate::craft::shapes::Hole::flat(0.15, 0.24, 0.36, 0.36)],
        )
        .at(-size.x / 2.0, 0.0, size.z / 2.0 - 0.006),
    );
    for (a, b) in [
        (
            Vec3::new(-size.x / 2.0, 0.0, -size.z / 2.0),
            Vec3::new(-size.x / 2.0 + 0.012, size.y, size.z / 2.0 - 0.011),
        ),
        (
            Vec3::new(size.x / 2.0 - 0.012, 0.0, -size.z / 2.0),
            Vec3::new(size.x / 2.0, size.y, size.z / 2.0 - 0.011),
        ),
        (
            Vec3::new(-size.x / 2.0 + 0.011, size.y - 0.012, -size.z / 2.0 + 0.001),
            Vec3::new(size.x / 2.0 - 0.011, size.y - 0.0005, size.z / 2.0 - 0.011),
        ),
        (
            Vec3::new(-size.x / 2.0 + 0.011, 0.001, -size.z / 2.0 + 0.001),
            Vec3::new(size.x / 2.0 - 0.011, size.y - 0.011, -size.z / 2.0 + 0.013),
        ),
    ] {
        all.add(s.enamel, rounded_between(a, b, 0.002));
    }
    let middle =
        at(0.0, 0.42, size.z / 2.0) * Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    // The rim that covers the edge of the hole, and the drum.
    let rim = [
        [0.178, 0.0],
        [0.262, -0.002],
        [0.262, 0.010],
        [0.235, 0.028],
        [0.200, 0.032],
        [0.178, 0.022],
        [0.178, 0.0],
    ];
    all.add(
        s.chrome,
        lathe(&rim.map(Vec2::from), 48, 0.5).placed(middle),
    );
    let drum = [
        [0.0, -0.36],
        [0.190, -0.36],
        [0.190, 0.004],
        [0.184, 0.004],
        [0.184, -0.354],
        [0.0, -0.354],
    ];
    all.add(
        s.steel,
        lathe(&drum.map(Vec2::from), 40, 0.4).placed(middle),
    );
    let pane: Vec<Vec2> = (0..=8)
        .rev()
        .map(|i| {
            let r = 0.180 * i as f32 / 8.0;
            Vec2::new(r, 0.050 - 1.0 * r * r)
        })
        .collect();
    all.add(s.pane, lathe(&pane, 40, 0.9).placed(middle));
    all.add(
        s.chrome,
        rounded_fine(Vec3::new(0.030, 0.11, 0.030), 0.010, 2).at(0.225, 0.42, size.z / 2.0 + 0.030),
    );
    // The board with its knobs.
    all.add(
        s.steel,
        rounded(Vec3::new(size.x - 0.04, 0.17, 0.008), 0.003).at(0.0, 0.865, size.z / 2.0 + 0.002),
    );
    for x in [-0.22, -0.10] {
        all.add(s.black, knob(0.020).at(x, 0.865, size.z / 2.0 + 0.004));
    }
    all.add(
        s.blue,
        rounded(Vec3::new(0.20, 0.07, 0.010), 0.003).at(0.17, 0.865, size.z / 2.0 + 0.004),
    );
    all
}

pub(super) fn laundry(site: &mut Site, s: &Skins, f: &Front, deep: f32, seed: u32) -> Done {
    let mut dice = Dice::new(seed ^ 0xe5);
    let model = site.kit.model(washer(s))?;
    let count = ((f.wide - 0.6) / 0.70) as u32;
    let start = (f.wide - 0.70 * count as f32) / 2.0;
    let mut clothes = vec![];
    for i in 0..count {
        let x = start + 0.70 * (i as f32 + 0.5);
        for y in [0.1004, 1.0912] {
            let place = f.place * at(x, y, -deep + 0.34);
            site.kit.put(&model, place);
            if dice.chance(0.45) {
                clothes.push((place * at(0.0, 0.30, 0.05), dice.below(3)));
            }
        }
    }
    let mut plinth = Assembly::new();
    plinth.add(
        s.concrete,
        rounded_between(
            Vec3::new(start - 0.05, -0.004, -deep + 0.001),
            Vec3::new(f.wide - start + 0.05, 0.10, -deep + 0.70),
            0.006,
        ),
    );
    site.kit.build(plinth, f.place)?;
    for (place, which) in clothes {
        let skin = [s.terry, s.awning, s.wool][which];
        site.kit.set(
            skin,
            crate::craft::shapes::cushion(Vec3::new(0.26, 0.14, 0.30), 0.6, which as u32),
            place,
        )?;
    }
    f.solid(
        site,
        Vec3::new(0.0, 0.0, -deep),
        Vec3::new(f.wide, 2.1, -deep + 0.72),
    );
    // A bench and a table for folding.
    let mut all = Assembly::new();
    let bench = f.wide * 0.30;
    for i in 0..4 {
        all.add(
            s.oak,
            rounded(Vec3::new(2.0, 0.030, 0.095), 0.006).at(bench, 0.445, -1.35 + 0.105 * i as f32),
        );
    }
    for x in [bench - 0.8, bench + 0.8] {
        all.add(
            s.iron,
            sweep(
                &[
                    Vec3::new(x, 0.0, -1.34),
                    Vec3::new(x, 0.425, -1.34),
                    Vec3::new(x, 0.425, -1.05),
                    Vec3::new(x, 0.0, -1.05),
                ],
                &round_rectangle(Vec2::new(0.04, 0.012), 0.003, 1),
                Vec3::X,
                0.2,
            ),
        );
    }
    let desk = Vec3::new(2.2, 0.90, 0.80);
    let (tx, tz) = (f.wide * 0.52, -2.9);
    all.include(
        table(
            desk,
            crate::craft::furniture::tapered_leg(0.86, 0.06),
            s.white_wood,
        ),
        at(tx, 0.0004, tz),
    );
    for (i, (dx, dz)) in [(-0.75, -0.1), (-0.30, 0.12), (0.12, -0.08), (0.75, 0.05)]
        .into_iter()
        .enumerate()
    {
        all.add(
            [s.terry, s.wool, s.linen, s.awning][i],
            folded(Vec3::new(0.34, 0.05 + 0.05 * i as f32, 0.28), 2 + i as u32).placed(turned(
                tx + dx,
                desk.y + 0.001,
                tz + dz,
                6.0 * i as f32 - 9.0,
            )),
        );
    }
    site.kit.build(all, f.place)?;
    f.solid(
        site,
        Vec3::new(bench - 1.0, 0.0, -1.4),
        Vec3::new(bench + 1.0, 0.46, -1.0),
    );
    f.solid(
        site,
        Vec3::new(tx - 1.1, 0.0, tz - 0.4),
        Vec3::new(tx + 1.1, 0.95, tz + 0.4),
    );
    site.kit.build(
        wall_clock(0.19, 22.7, s.chrome, s.enamel, s.black, s.pane),
        f.place * turned(0.102, 2.3, -2.2, 90.0),
    )?;
    for i in 0..4 {
        let x = f.wide * (i as f32 + 0.5) / 4.0;
        fluorescent(
            site,
            s,
            &format!("laundry tube {}", i + 1),
            f.place * turned(x, CEILING, -2.4, 90.0),
            4_300.0,
            2_700.0,
        )?;
    }
    name(
        site,
        s,
        f,
        ("LAUNDRY", 0.36),
        f.wide / 2.0 + 0.1,
        [0.10, 0.36, 1.0],
    )?;
    let bubbles: Vec<Vec<Vec2>> = [
        (0.0, 0.10, 0.11),
        (0.20, 0.28, 0.075),
        (-0.13, 0.33, 0.055),
        (0.10, 0.47, 0.04),
    ]
    .iter()
    .map(|(x, y, r)| {
        bow(*r, 0.0, 360.0, 20)
            .into_iter()
            .map(|p| p + Vec2::new(*x, *y))
            .collect()
    })
    .collect();
    for (i, x) in [f.wide / 2.0 - 1.62, f.wide / 2.0 + 1.72]
        .into_iter()
        .enumerate()
    {
        drawing(
            site,
            s,
            &format!("laundry bubbles {}", i + 1),
            &bubbles,
            [0.55, 0.95, 1.0],
            f.place * at(x, SIGN.y - 0.06, SIGN.z),
        )?;
    }
    Ok(())
}

/// A bar for noodles that is open to the street. It has no front of its own.
pub(super) fn noodles(site: &mut Site, s: &Skins, f: &Front, ground: f32, seed: u32) -> Done {
    let mut dice = Dice::new(seed ^ 0xe6);
    let wide = f.wide;
    let deep = 3.4;
    let head = 2.62;
    let mut all = Assembly::new();
    // Posts, a beam and boards over the opening.
    for x in [0.12, wide - 0.12] {
        all.add(
            s.old_oak,
            rounded_between(
                Vec3::new(x - 0.118, -0.01, -0.36),
                Vec3::new(x + 0.118, head + 0.03, 0.05),
                0.006,
            )
            .across_grain(),
        );
    }
    all.add(
        s.old_oak,
        rounded_between(
            Vec3::new(0.004, head, -0.355),
            Vec3::new(wide - 0.004, head + 0.24, 0.07),
            0.006,
        ),
    );
    let mut y = head + 0.238;
    let mut i = 0;
    while y < ground - 0.03 {
        let to = (y + 0.17).min(ground - 0.022);
        all.add(
            s.old_oak,
            rounded_between(
                Vec3::new(0.006, y, -0.335),
                Vec3::new(wide - 0.006, to - 0.004, 0.020 + 0.003 * (i % 2) as f32),
                0.004,
            )
            .shifted(Vec2::new(0.31 * i as f32, 0.15 * i as f32)),
        );
        y = to;
        i += 1;
    }
    // The counter, open on the left for who cooks.
    let (c0, c1) = (0.24, wide - 1.35);
    all.add(
        s.old_oak,
        rounded_between(
            Vec3::new(c0 - 0.01, -0.01, -0.28),
            Vec3::new(c1, 0.98, -0.12),
            0.005,
        ),
    );
    all.add(
        s.oak,
        rounded_between(
            Vec3::new(c0 - 0.005, 0.98, -0.62),
            Vec3::new(c1 + 0.06, 1.03, 0.16),
            0.012,
        ),
    );
    // The room.
    for (a, b, skin) in [
        (
            Vec3::new(0.02, -0.02, -deep - 0.1),
            Vec3::new(0.12, 3.0, -0.35),
            s.metro,
        ),
        (
            Vec3::new(wide - 0.12, -0.02, -deep - 0.1),
            Vec3::new(wide - 0.02, 3.0, -0.35),
            s.metro,
        ),
        (
            Vec3::new(0.03, -0.021, -deep - 0.11),
            Vec3::new(wide - 0.03, 3.001, -deep),
            s.metro,
        ),
        (
            Vec3::new(0.04, 2.86, -deep - 0.05),
            Vec3::new(wide - 0.04, 2.95, -0.34),
            s.white,
        ),
        (
            Vec3::new(0.05, -0.30, -deep - 0.05),
            Vec3::new(wide - 0.05, -0.001, -0.02),
            s.concrete,
        ),
    ] {
        all.add(skin, rounded_between(a, b, 0.002));
    }
    // The kitchen: a stove with pots, a hood, shelves with bowls.
    let back = -deep;
    all.add(
        s.steel,
        rounded_between(
            Vec3::new(0.6, -0.002, back + 0.001),
            Vec3::new(wide - 0.7, 0.88, back + 0.75),
            0.006,
        ),
    );
    let hood = [
        [0.0, 0.0],
        [0.80, 0.0],
        [0.80, 0.10],
        [0.30, 0.55],
        [0.0, 0.55],
    ]
    .map(|p| Vec2::new(-p[0], p[1]));
    all.add(
        s.steel,
        extrude(&hood, wide - 2.4, 0.3).placed(turned(wide / 2.0, 1.86, back + 0.001, 90.0)),
    );
    for (x, r, h) in [
        (1.6, 0.20, 0.34),
        (2.3, 0.17, 0.26),
        (3.2, 0.22, 0.38),
        (4.2, 0.18, 0.30),
    ] {
        all.include(pot(r, h, s.steel, s.steel), at(x, 0.8804, back + 0.38));
    }
    site.kit.build(all, f.place)?;
    let mut bowls = Assembly::new();
    let mut spots = vec![];
    for i in 0..9 {
        for k in 0..1 + dice.below(5) {
            spots.push(at(
                0.75 + 0.21 * i as f32,
                1.4804 + 0.022 * k as f32,
                back + 0.17,
            ));
        }
    }
    for x in [0.95, 1.95, 3.6] {
        spots.push(at(x + dice.about(0.1), 1.0304, -0.10));
    }
    bowls.copies(s.red, bowl(0.085, 0.075), spots);
    bowls.add(
        s.oak,
        rounded_between(
            Vec3::new(0.6, 1.45, back + 0.001),
            Vec3::new(2.8, 1.48, back + 0.32),
            0.004,
        ),
    );
    // Sticks to eat with, bottles, and the menu on strips of wood.
    for x in [1.4, 2.9, 4.4] {
        let glass = [
            [0.0, 0.0],
            [0.034, 0.0],
            [0.036, 0.10],
            [0.032, 0.10],
            [0.030, 0.006],
            [0.0, 0.006],
        ];
        bowls.add(
            s.clay,
            lathe(&glass.map(Vec2::from), 20, 0.4).at(x, 1.0304, -0.42),
        );
        for _ in 0..12 {
            let (sin, cos) = libm::sincosf(dice.unit() * std::f32::consts::TAU);
            let lean = dice.within(0.01, 0.022);
            bowls.add(
                s.oak,
                tube(
                    &[
                        Vec3::new(x - sin * lean * 0.3, 1.038, -0.42 - cos * lean * 0.3),
                        Vec3::new(x + sin * lean * 1.7, 1.25, -0.42 + cos * lean * 1.7),
                    ],
                    |_| 0.0028,
                    6,
                ),
            );
        }
        bowls.add(
            s.amber,
            bottle().placed(at(x + 0.16, 1.0304, -0.44) * Affine3A::from_scale(Vec3::splat(0.62))),
        );
    }
    for i in 0..9 {
        bowls.add(
            s.menu,
            crate::craft::furniture::block_with_picture(Vec2::new(0.11, 0.40), 0.008).at(
                3.3 + 0.16 * i as f32,
                1.62,
                back + 0.006,
            ),
        );
    }
    site.kit.build(bowls, f.place)?;
    let seat = site.kit.model(stool(0.72, s.old_oak))?;
    for i in 0..6 {
        let x = c0 + 0.45 + (c1 - c0 - 0.8) * i as f32 / 5.0;
        site.kit.put(
            &seat,
            f.place * turned(x, 0.0014, 0.52 + dice.about(0.05), dice.unit() * 90.0),
        );
    }
    f.solid(site, Vec3::new(c0, 0.0, -0.62), Vec3::new(c1, 1.05, 0.16));
    f.solid(site, Vec3::new(0.0, 0.0, -deep), Vec3::new(0.12, 3.0, 0.05));
    f.solid(
        site,
        Vec3::new(wide - 0.12, 0.0, -deep),
        Vec3::new(wide, 3.0, 0.05),
    );
    f.solid(
        site,
        Vec3::new(0.0, 0.0, back - 0.3),
        Vec3::new(wide, 3.0, back + 0.75),
    );
    // Short curtains in the opening, in pieces, and lanterns before it.
    for i in 0..7 {
        let x = 0.62 + (wide - 1.24) * i as f32 / 6.0;
        let shift = dice.unit() * 6.0;
        let cloth = sheet([12, 8], Vec2::new(0.80, 0.52), |p| {
            let down = 1.0 - p.y;
            let q = p.x - 0.5;
            Vec3::new(
                q * (0.86 - 0.05 * down),
                -down * 0.52,
                0.016 * down * libm::sinf(p.x * 9.0 + shift) + 0.012 * down * down,
            )
        });
        site.kit
            .set(s.noren, cloth, f.place * at(x, head - 0.012, 0.01))?;
    }
    let mut rail = Assembly::new();
    rail.add(
        s.oak,
        tube(
            &[
                Vec3::new(0.2, head - 0.012, 0.01),
                Vec3::new(wide - 0.2, head - 0.012, 0.01),
            ],
            |_| 0.011,
            10,
        ),
    );
    site.kit.build(rail, f.place)?;
    for (i, x) in [0.55, 2.05, wide - 2.55, wide - 0.75]
        .into_iter()
        .enumerate()
    {
        let lamp = lantern(0.19, s.red_paper, s.black);
        let mut lamp = lamp;
        lamp.body.add(
            s.black,
            tube(
                &[Vec3::new(0.0, 0.18, 0.0), Vec3::new(0.0, 0.46, 0.0)],
                |_| 0.0025,
                6,
            ),
        );
        lamp.body.add(
            s.iron,
            tube(
                &[Vec3::new(0.0, 0.46, 0.0), Vec3::new(0.0, 0.50, -0.42)],
                |_| 0.008,
                8,
            ),
        );
        site.lamp(
            &format!("red lantern {}", i + 1),
            lamp,
            (globe(0.035), Bands::of_heat(2_300.0), 780.0),
            f.place * at(x, head - 0.24, 0.44),
        )?;
    }
    hanging(
        site,
        s,
        &Front {
            place: f.place * at(0.0, 2.86 - CEILING, 0.0),
            ..*f
        },
        "lamp",
        &[[1.4, -1.0], [wide / 2.0, -1.0], [wide - 1.6, -1.3]],
        (0.42, s.steel, 2_900.0, 800.0),
    )?;
    let (long, mesh) = neon("NOODLES", 0.38);
    tubes(
        site,
        "noodles name",
        mesh,
        Bands::of_lit_colour([1.0, 0.13, 0.05]),
        330.0,
        f.place * at(wide / 2.0 - long / 2.0 + 0.3, 3.18, 0.115),
        s,
        true,
    )?;
    let mut dish = bow(0.24, 180.0, 360.0, 16);
    dish.push(dish[0]);
    let lines = vec![
        dish,
        [[-0.10, -0.26], [0.10, -0.26]].map(Vec2::from).to_vec(),
    ];
    let place = f.place * at(wide / 2.0 - long / 2.0 - 0.18, 3.42, 0.115);
    drawing(site, s, "noodles bowl", &lines, [1.0, 0.72, 0.25], place)?;
    drawing(
        site,
        s,
        "noodles sticks",
        &[
            [[0.02, 0.02], [0.26, 0.30]].map(Vec2::from).to_vec(),
            [[0.09, 0.02], [0.32, 0.26]].map(Vec2::from).to_vec(),
        ],
        [0.6, 0.95, 1.0],
        place,
    )
}

fn jar(high: f32) -> Mesh {
    let r = high * 0.32;
    let line = [
        [0.0, 0.0],
        [r * 0.92, 0.0],
        [r, high * 0.04],
        [r, high * 0.66],
        [r * 0.62, high * 0.76],
        [r * 0.60, high * 0.82],
        [r * 0.74, high * 0.83],
        [r * 0.74, high * 0.87],
        [r * 0.40, high * 0.92],
        [r * 0.16, high * 0.95],
        [r * 0.18, high],
        [0.0, high * 1.01],
    ];
    lathe(&line.map(Vec2::from), 24, 0.7)
}

pub(super) fn pharmacy(site: &mut Site, s: &Skins, f: &Front, deep: f32, seed: u32) -> Done {
    let mut dice = Dice::new(seed ^ 0xe7);
    // Cases with jars along the back and one side.
    let size = Vec3::new(1.30, 2.5, 0.32);
    let mut cases = vec![];
    for _ in 0..3 {
        let (mut all, rooms) = bookcase(size, 7, s.white_wood);
        let mut spots: Vec<Vec<Affine3A>> = vec![vec![]; 4];
        for (y, _) in rooms {
            let mut x = -0.52;
            while x < 0.54 {
                if dice.chance(0.93) {
                    spots[dice.below(4)].push(
                        turned(x, y + 0.0004, dice.within(0.0, 0.06), dice.unit() * 360.0)
                            * Affine3A::from_scale(Vec3::splat(dice.within(0.78, 1.0))),
                    );
                }
                x += 0.148;
            }
        }
        for (skin, spots) in [s.clay, s.amber, s.blue_glass, s.clay]
            .into_iter()
            .zip(spots)
        {
            all.copies(skin, jar(0.21), spots);
        }
        cases.push(site.kit.model(all)?);
    }
    let count = ((f.wide - 0.5) / 1.32) as usize;
    let start = (f.wide - count as f32 * 1.32) / 2.0;
    for i in 0..count {
        let x = start + 1.32 * (i as f32 + 0.5);
        site.kit
            .put(&cases[i % 3], f.place * at(x, 0.0004, 0.18 - deep));
    }
    f.solid(
        site,
        Vec3::new(0.0, 0.0, -deep),
        Vec3::new(f.wide, 2.5, 0.35 - deep),
    );
    let mut all = Assembly::new();
    let (c0, c1, z) = (1.6, f.wide - 1.8, -deep + 1.6);
    all.add(
        s.white_wood,
        rounded_between(
            Vec3::new(c0, -0.004, z - 0.30),
            Vec3::new(c1, 0.95, z + 0.30),
            0.004,
        ),
    );
    all.add(
        s.marble,
        rounded_between(
            Vec3::new(c0 - 0.04, 0.95, z - 0.34),
            Vec3::new(c1 + 0.04, 0.985, z + 0.35),
            0.006,
        ),
    );
    let count = ((c1 - c0) / 0.72) as u32;
    for i in 0..count {
        let x = c0 + (c1 - c0) * (i as f32 + 0.5) / count as f32;
        all.include(
            crate::craft::furniture::panel_front(Vec2::new(0.62, 0.74), s.white_wood),
            at(x, 0.50, z + 0.319),
        );
    }
    // Scales of brass.
    let scale = at(c0 + 0.9, 0.9854, z + 0.02);
    let foot = [
        [0.0, 0.0],
        [0.09, 0.0],
        [0.09, 0.012],
        [0.02, 0.03],
        [0.010, 0.06],
        [0.008, 0.36],
        [0.016, 0.375],
        [0.0, 0.392],
    ];
    all.add(s.brass, lathe(&foot.map(Vec2::from), 28, 0.6).placed(scale));
    let arm = [
        Vec3::new(-0.20, 0.35, 0.0),
        Vec3::new(0.0, 0.365, 0.0),
        Vec3::new(0.20, 0.34, 0.0),
    ];
    all.add(s.brass, tube(&curve(&arm, 6), |_| 0.0045, 8).placed(scale));
    for (x, y) in [(-0.20, 0.35), (0.20, 0.34)] {
        all.add(
            s.brass,
            bowl(0.062, 0.02).placed(scale * at(x, y - 0.24, 0.0)),
        );
        for i in 0..3 {
            let (sin, cos) = libm::sincosf(i as f32 * std::f32::consts::TAU / 3.0);
            all.add(
                s.brass,
                tube(
                    &[
                        Vec3::new(x, y, 0.0),
                        Vec3::new(x + 0.060 * sin, y - 0.221, 0.060 * cos),
                    ],
                    |_| 0.0012,
                    5,
                )
                .placed(scale),
            );
        }
    }
    site.kit.build(all, f.place)?;
    f.solid(
        site,
        Vec3::new(c0, 0.0, z - 0.34),
        Vec3::new(c1, 1.0, z + 0.35),
    );
    // Large bottles with coloured water in the window, as they had them.
    let mut shelf = Assembly::new();
    let (x0, x1) = (PIER + 0.1, f.wide * 0.38);
    shelf.add(
        s.marble,
        rounded_between(
            Vec3::new(x0, -0.004, -0.80),
            Vec3::new(x1, 0.66, -0.31),
            0.006,
        ),
    );
    site.kit.build(shelf, f.place)?;
    f.solid(site, Vec3::new(x0, 0.0, -0.8), Vec3::new(x1, 1.2, -0.3));
    for (i, skin) in [s.red_water, s.green_water, s.blue_water, s.yellow_water]
        .into_iter()
        .enumerate()
    {
        let x = x0 + 0.35 + (x1 - x0 - 0.7) * i as f32 / 3.0;
        let [glass, water] = show_globe();
        let place = f.place * at(x, 0.6604, -0.56);
        site.kit.set(s.glass, glass, place)?;
        site.kit.set(skin, water, place)?;
    }
    for i in 0..4 {
        let x = f.wide * (i as f32 + 0.5) / 4.0;
        fluorescent(
            site,
            s,
            &format!("pharmacy tube {}", i + 1),
            f.place * turned(x, CEILING, -2.2, 90.0),
            4_000.0,
            1_500.0,
        )?;
    }
    name(
        site,
        s,
        f,
        ("PHARMACY", 0.36),
        f.wide / 2.0,
        [0.75, 1.0, 0.92],
    )?;
    // A cross that stands out over the pavement.
    let mut frame = Assembly::new();
    let out = 0.62;
    let place = f.place * at(0.9, 4.75, 0.0);
    for y in [-0.18, 0.18] {
        frame.add(
            s.iron,
            tube(
                &[Vec3::new(0.0, y, -0.05), Vec3::new(0.0, y, out)],
                |_| 0.014,
                10,
            ),
        );
    }
    let cross = |r: f32| {
        let t = r * 0.36;
        vec![
            [t, r],
            [t, t],
            [r, t],
            [r, -t],
            [t, -t],
            [t, -r],
            [-t, -r],
            [-t, -t],
            [-r, -t],
            [-r, t],
            [-t, t],
            [-t, r],
        ]
        .into_iter()
        .map(Vec2::from)
        .collect::<Vec<_>>()
    };
    frame.add(
        s.black,
        extrude(&cross(0.50), 0.10, 0.2).placed(turned(0.0, 0.0, out + 0.15, 90.0)),
    );
    site.kit.build(frame, place)?;
    let mut lines = vec![];
    for side in [-1.0_f32, 1.0] {
        for r in [0.45, 0.36, 0.27] {
            let mut line = cross(r);
            line.push(line[0]);
            lines.push(neon_lines(&[line], 0.0065).placed(turned(
                side * 0.075,
                0.0,
                out + 0.15,
                side * 90.0,
            )));
        }
    }
    tubes(
        site,
        "green cross",
        Mesh::joined(lines),
        Bands::of_lit_colour([0.08, 1.0, 0.28]),
        300.0,
        place,
        s,
        false,
    )
}

/// A bottle in the shape of a pear with a stopper, 46 cm high, and the coloured water in it.
fn show_globe() -> [Mesh; 2] {
    let outside = curve(
        &[
            Vec2::new(0.060, 0.0),
            Vec2::new(0.050, 0.030),
            Vec2::new(0.075, 0.070),
            Vec2::new(0.120, 0.150),
            Vec2::new(0.112, 0.220),
            Vec2::new(0.060, 0.290),
            Vec2::new(0.028, 0.340),
            Vec2::new(0.026, 0.390),
            Vec2::new(0.034, 0.400),
        ],
        5,
    );
    // Glass and water are one thing up to where the water ends: light bends nearly the same in both.
    let level = 0.285;
    let mut full = vec![Vec2::ZERO];
    full.extend(outside.iter().filter(|p| p.y < level));
    full.push(Vec2::new(0.0, full[full.len() - 1].y));
    let neck: Vec<Vec2> = outside.iter().filter(|p| p.y >= level).copied().collect();
    let mut stopper = vec![
        Vec2::new(0.0, 0.392),
        Vec2::new(0.024, 0.392),
        Vec2::new(0.030, 0.408),
    ];
    stopper.extend((0..=8).map(|i| {
        let (sin, cos) = libm::sincosf(0.5 + 2.64 * i as f32 / 8.0);
        Vec2::new(0.036 * sin, 0.440 - 0.036 * cos)
    }));
    stopper.push(Vec2::new(0.0, 0.4765));
    [
        Mesh::joined([ring_wall(&neck, 0.003), lathe(&stopper, 32, 0.8)]),
        lathe(&full, 40, 0.8),
    ]
}

/// The wall of a round vessel that is open above and below: a line from its lower edge up.
fn ring_wall(outside: &[Vec2], thick: f32) -> Mesh {
    let mut line: Vec<Vec2> = outside.to_vec();
    line.extend(outside.iter().rev().map(|p| *p - Vec2::X * thick));
    line.push(line[0]);
    lathe(&line, 40, 0.6)
}

/// Height of the ceiling in the hotel, above the windows.
const LOBBY: f32 = 3.92;

/// The room behind the front of the hotel: panels, a floor of two marbles, and a lift.
fn lobby(site: &mut Site, s: &Skins, f: &Front, deep: f32, seed: u32) -> Done {
    let (x0, x1, back) = (0.10, f.wide - 0.10, -deep);
    let mut all = Assembly::new();
    for (a, b) in [
        (
            Vec3::new(x0 - 0.09, -0.028, back - 0.1),
            Vec3::new(x0, LOBBY + 0.04, -0.33),
        ),
        (
            Vec3::new(x1, -0.028, back - 0.1),
            Vec3::new(x1 + 0.09, LOBBY + 0.04, -0.33),
        ),
        (
            Vec3::new(x0 - 0.05, -0.029, back - 0.099),
            Vec3::new(x1 + 0.05, LOBBY + 0.039, back),
        ),
    ] {
        all.add(s.moss, rounded_between(a, b, 0.002));
    }
    all.add(
        s.white,
        rounded_between(
            Vec3::new(x0 - 0.06, LOBBY, back - 0.06),
            Vec3::new(x1 + 0.06, LOBBY + 0.05, -0.30),
            0.002,
        ),
    );
    all.add(
        s.concrete,
        rounded_between(
            Vec3::new(x0 - 0.08, -0.30, back - 0.08),
            Vec3::new(x1 + 0.08, -0.018, -0.02),
            0.002,
        ),
    );
    let [first, second] = laid(
        Vec2::new(x0 - 0.01, back - 0.01),
        Vec2::new(x1 + 0.01, -0.2495),
        0.0,
        0.019,
        Laid::Squares(0.45),
        seed ^ 0xf7,
    );
    for (skin, meshes) in [(s.marble, first), (s.black_marble, second)] {
        for mesh in meshes {
            all.add(skin, mesh);
        }
    }
    // Panels of walnut with a rail on three sides, up to the lift.
    let lift = 7.55;
    let mut panels = vec![];
    for (k, (from, to, turn, start)) in [
        (x0, x0 + deep - 0.440, 90.0, Vec3::new(x0, 0.0, -0.40)),
        (x0, lift - 0.86, 0.0, Vec3::new(x0, 0.0, back)),
        (lift + 0.86, x1, 0.0, Vec3::new(lift + 0.86, 0.0, back)),
        (
            x0,
            x0 + deep - 0.4235,
            -90.0,
            Vec3::new(x1, 0.0, back + 0.0037),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let in_ = 0.0033 + 0.0008 * k as f32;
        let long = to - from;
        let count = libm::roundf(long / 0.78).max(1.0);
        let step = long / count;
        let place = Affine3A::from_translation(start) * turned(0.0, 0.0, 0.0, turn);
        for i in 0..count as u32 {
            panels.push((
                Vec2::new(step - 0.004, 0.94 - 0.0013 * k as f32),
                place * at(step * (i as f32 + 0.5), 0.55, 0.030),
            ));
        }
        for (y, high, out) in [(0.0, 0.10, 0.036), (1.02, 0.045, 0.052)] {
            all.add(
                s.walnut,
                rounded_between(
                    Vec3::new(in_, y - in_, -0.01),
                    Vec3::new(long - in_, y + high - in_, out - in_),
                    0.004,
                )
                .placed(place),
            );
        }
    }
    for (size, place) in panels {
        all.include(crate::craft::furniture::panel_front(size, s.walnut), place);
    }
    // The lift: two leaves in a frame of brass, and a dial that says where it is.
    let size = Vec2::new(1.16, 2.24);
    let outline = [
        [-0.01, -0.02],
        [0.13, -0.02],
        [0.13, 0.035],
        [0.11, 0.05],
        [0.02, 0.05],
        [-0.01, 0.03],
    ]
    .map(Vec2::from);
    all.add(
        s.brass,
        crate::craft::fittings::around(size, &outline, true).at(lift, 0.13, back + 0.012),
    );
    for side in [-1.0_f32, 1.0] {
        let x = lift + side * size.x / 4.0;
        all.add(
            s.steel,
            rounded(Vec3::new(size.x / 2.0 - 0.004, size.y - 0.004, 0.02), 0.002).at(
                x,
                0.13 + size.y / 2.0,
                back + 0.013,
            ),
        );
        // Rays, as they liked them then.
        for i in 0..5 {
            let turn = 0.22 + 0.27 * i as f32;
            let (sin, cos) = libm::sincosf(turn);
            let way = Vec3::new(side * sin, cos, 0.0);
            let from = Vec3::new(lift + side * 0.035, 0.42, back + 0.024) + way * 0.10;
            let far = (0.50 / sin).min(1.72);
            all.add(
                s.brass,
                tube(&[from, from + way * (far - 0.12)], |_| 0.0045, 8),
            );
        }
    }
    let dial = Vec3::new(lift, 2.66, back + 0.012);
    let arc: Vec<Vec3> = (0..=24)
        .map(|i| {
            let (sin, cos) = libm::sincosf(std::f32::consts::PI * i as f32 / 24.0);
            dial + Vec3::new(0.34 * cos, 0.34 * sin, 0.006)
        })
        .collect();
    all.add(s.brass, tube(&arc, |_| 0.012, 10));
    let mut half: Vec<Vec2> = (0..=24)
        .map(|i| {
            let (sin, cos) = libm::sincosf(std::f32::consts::PI * i as f32 / 24.0);
            Vec2::new(0.335 * cos, 0.335 * sin)
        })
        .collect();
    half.insert(0, Vec2::new(0.335, -0.02));
    half.push(Vec2::new(-0.335, -0.02));
    all.add(
        s.ivory,
        extrude(&half, 0.012, 0.5).at(dial.x, dial.y, dial.z - 0.002),
    );
    for i in 0..5 {
        let (sin, cos) = libm::sincosf(std::f32::consts::PI * (i as f32 + 0.5) / 5.0);
        let (wide, mesh) = small_word(["4", "3", "2", "1", "0"][i], 0.055);
        all.add(
            s.black,
            mesh.at(
                dial.x + 0.27 * cos - wide / 2.0,
                dial.y + 0.27 * sin - 0.028,
                dial.z + 0.002,
            ),
        );
    }
    let (sin, cos) = libm::sincosf(std::f32::consts::PI * 0.9);
    all.add(
        s.red,
        tube(
            &[
                dial + Vec3::new(0.0, 0.0, 0.012),
                dial + Vec3::new(0.21 * cos, 0.21 * sin, 0.012),
            ],
            |t| 0.006 - 0.004 * t,
            8,
        ),
    );
    all.add(
        s.brass,
        rounded(Vec3::new(0.07, 0.16, 0.012), 0.003).at(lift + 0.98, 1.28, back + 0.007),
    );
    site.kit.build(all, f.place)?;
    for (a, b) in [
        (Vec3::new(0.0, 0.0, back - 0.1), Vec3::new(x0, LOBBY, 0.04)),
        (
            Vec3::new(x1, 0.0, back - 0.1),
            Vec3::new(f.wide, LOBBY, 0.04),
        ),
        (
            Vec3::new(0.0, 0.0, back - 0.4),
            Vec3::new(f.wide, LOBBY, back + 0.05),
        ),
    ] {
        f.solid(site, a, b);
    }
    Ok(())
}

pub(super) fn hotel(site: &mut Site, s: &Skins, f: &Front, deep: f32, seed: u32) -> Done {
    let wide = f.wide;
    lobby(site, s, f, deep, seed)?;
    let mut all = Assembly::new();
    // The desk with its board of keys.
    let (x0, x1, back) = (1.2, 4.6, -deep);
    all.add(
        s.walnut,
        rounded_between(
            Vec3::new(x0, -0.004, back + 1.25),
            Vec3::new(x1, 1.06, back + 1.85),
            0.004,
        ),
    );
    all.add(
        s.marble,
        rounded_between(
            Vec3::new(x0 - 0.04, 1.06, back + 1.20),
            Vec3::new(x1 + 0.04, 1.10, back + 1.92),
            0.008,
        ),
    );
    for i in 0..4 {
        let x = x0 + (x1 - x0) * (i as f32 + 0.5) / 4.0;
        all.include(
            crate::craft::furniture::panel_front(Vec2::new(0.74, 0.84), s.walnut),
            at(x, 0.54, back + 1.868),
        );
    }
    all.add(
        s.walnut,
        rounded_between(
            Vec3::new(x0 + 0.3, 1.0, back + 0.001),
            Vec3::new(x1 - 0.3, 2.3, back + 0.05),
            0.006,
        ),
    );
    let mut keys = vec![];
    let mut boxes = vec![];
    for i in 0..10 {
        for j in 0..5 {
            let (x, y) = (x0 + 0.52 + 0.262 * i as f32, 1.14 + 0.235 * j as f32);
            boxes.push(at(x, y, back + 0.052));
            if (i * 7 + j * 5) % 4 != 0 {
                keys.push(at(x, y + 0.045, back + 0.062));
            }
        }
    }
    all.copies(
        s.oak,
        crate::craft::fittings::around(
            Vec2::new(0.21, 0.18),
            &round_rectangle(Vec2::new(0.012, 0.05), 0.002, 1),
            true,
        )
        .at(0.0, -0.08, 0.02),
        boxes,
    );
    all.copies(
        s.brass,
        Mesh::joined([
            ring(0.013, 0.0028, 14, 6)
                .placed(Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            rounded(Vec3::new(0.024, 0.07, 0.006), 0.002).at(0.0, -0.048, 0.0),
        ]),
        keys,
    );
    // Panels on the walls, and a moulding below the ceiling.
    let path = [
        [0.10, -0.36],
        [0.10, back],
        [wide - 0.10, back],
        [wide - 0.10, -0.36],
    ]
    .map(Vec2::from);
    all.add(
        s.white_wood,
        along(&path, LOBBY + 0.002, &Moulding::Crown.outline(0.12, 0.14)),
    );
    site.kit.build(all, f.place)?;
    f.solid(
        site,
        Vec3::new(x0, 0.0, back + 1.2),
        Vec3::new(x1, 1.1, back + 1.9),
    );
    site.kit.build(
        sofa(2.0, s.drape_solid, s.walnut, &[s.gold_cloth, s.gold_cloth]),
        f.place * turned(wide - 0.62, 0.0004, -2.9, -90.0),
    )?;
    f.solid(
        site,
        Vec3::new(wide - 1.1, 0.0, -3.95),
        Vec3::new(wide, 0.8, -1.9),
    );
    let rug = thick_sheet([12, 10], Vec2::new(3.0, 2.2), 0.008, |p| {
        Vec3::new((p.x - 0.5) * 3.0, 0.0, (0.5 - p.y) * 2.2)
    });
    site.kit
        .set(s.rug, rug, f.place * at(wide * 0.62, 0.0095, -2.7))?;
    for (x, z) in [(0.95, -1.05), (wide - 0.95, -1.05)] {
        let mut pot = flowerpot(0.20, 0.36, s.brass, s.earth);
        let (stem, leaf) = potted(Pot::Palm, seed ^ 40);
        pot.add(s.stem, stem.at(0.0, 0.335, 0.0));
        pot.add(s.leaves, leaf.at(0.0, 0.335, 0.0));
        site.kit.build(pot, f.place * at(x, 0.0004, z))?;
        f.solid(
            site,
            Vec3::new(x - 0.2, 0.0, z - 0.2),
            Vec3::new(x + 0.2, 1.2, z + 0.2),
        );
    }
    site.lamp(
        "hotel chandelier",
        chandelier(8, 0.46, 0.30, s.brass, s.wax, s.iron),
        (globe(0.026), Bands::of_heat(2_650.0), 3_900.0),
        f.place * at(wide * 0.62, LOBBY, -2.7),
    )?;
    site.lamp(
        "hotel desk lamp",
        shaded_lamp(0.50, s.brass, s.shade, s.brass),
        (globe(0.028), Bands::of_heat(2_650.0), 520.0),
        f.place * at(x0 + 0.5, 1.1004, back + 1.56),
    )?;
    // A roof over the door with bulbs and a line of light.
    let door = wide / 2.0;
    let mut roof = Assembly::new();
    let (h, d) = (1.5, 1.95);
    roof.add(
        s.brass,
        rounded_between(
            Vec3::new(door - h, 2.98, -0.02),
            Vec3::new(door + h, 3.26, d),
            0.018,
        ),
    );
    roof.add(
        s.drape_solid,
        rounded_between(
            Vec3::new(door - h + 0.05, 3.03, 0.05),
            Vec3::new(door + h - 0.05, 3.20, d + 0.008),
            0.003,
        ),
    );
    let mut spots = vec![];
    for i in 0..6 {
        for j in 0..4 {
            spots.push(at(
                door - 1.25 + 0.5 * i as f32,
                2.98,
                0.24 + 0.49 * j as f32,
            ));
        }
    }
    let socket = [
        [0.0, -0.022],
        [0.020, -0.022],
        [0.026, -0.010],
        [0.040, 0.004],
        [0.0, 0.004],
    ]
    .map(Vec2::from);
    roof.copies(s.brass, lathe(&socket, 12, 0.5), spots.clone());
    for x in [door - h + 0.12, door + h - 0.12] {
        roof.add(
            s.brass,
            tube(
                &[Vec3::new(x, 3.24, d - 0.2), Vec3::new(x, 4.35, 0.0)],
                |_| 0.010,
                8,
            ),
        );
    }
    site.kit.build(roof, f.place)?;
    let bulb = globe(0.028);
    let area = bulb.area() * spots.len() as f32;
    site.glow(
        "hotel bulbs",
        (
            bulb,
            spots.iter().map(|p| *p * at(0.0, -0.046, 0.0)).collect(),
            area,
        ),
        (Bands::of_heat(2_500.0), 24.0 * 60.0),
        f.place,
        Vec3::from(f.place.transform_point3a(Vec3::new(door, 2.9, 1.0).into())),
    )?;
    // The sign: letters one above the other on a board that stands out from the wall.
    let mut board = Assembly::new();
    let (y0, y1, z0, z1) = (4.55, 9.55, 0.42, 1.36);
    board.add(
        s.black,
        rounded_between(
            Vec3::new(1.31 - 0.09, y0, z0),
            Vec3::new(1.31 + 0.09, y1, z1),
            0.02,
        ),
    );
    for y in [y0 + 0.4, (y0 + y1) / 2.0, y1 - 0.4] {
        board.add(
            s.iron,
            tube(
                &[Vec3::new(1.31, y, -0.05), Vec3::new(1.31, y, z0 + 0.03)],
                |_| 0.022,
                10,
            ),
        );
    }
    site.kit.build(board, f.place)?;
    let mut letters = vec![];
    let mut border = vec![];
    for side in [-1.0_f32, 1.0] {
        let place = turned(1.31 + side * 0.125, 0.0, (z0 + z1) / 2.0, side * 90.0);
        for (i, c) in ["H", "O", "T", "E", "L"].iter().enumerate() {
            let (w, mesh) = neon(c, 0.68);
            letters.push(mesh.placed(place * at(-w / 2.0, y1 - 0.92 - 0.92 * i as f32, 0.0)));
        }
        let mut frame = round_rectangle(Vec2::new(z1 - z0 - 0.09, y1 - y0 - 0.09), 0.06, 4);
        frame.push(frame[0]);
        border.push(neon_lines(&[frame], 0.0065).placed(place * at(0.0, (y0 + y1) / 2.0, 0.0)));
    }
    tubes(
        site,
        "hotel name",
        Mesh::joined(letters),
        Bands::of_lit_colour([1.0, 0.09, 0.05]),
        360.0,
        f.place,
        s,
        false,
    )?;
    tubes(
        site,
        "hotel border",
        Mesh::joined(border),
        Bands::of_lit_colour([0.30, 0.42, 1.0]),
        240.0,
        f.place,
        s,
        false,
    )
}
