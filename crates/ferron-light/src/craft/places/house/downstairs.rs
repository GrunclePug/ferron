//! Living room, kitchen and hall.

use glam::{Affine3A, Quat, Vec2, Vec3};

use super::*;
use crate::craft::noise::Dice;
use crate::craft::*;
use crate::{Bands, LightError, Mesh};

pub(super) fn living(site: &mut Site, s: &Skins, _: &Gaps, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 100);
    // The chimney breast, with bricks inside.
    let front = -6.1;
    let mut breast = Assembly::new();
    let (z0, z1) = (1.7, 3.3);
    let hole = Hole::flat(0.35, 0.03, 0.90, 0.75);
    let wall = pierced(Vec2::new(z1 - z0, 2.7992), 0.12, &[hole]);
    breast.add(s.warm, wall.placed(turned(front - 0.06, 0.0, z0, -90.0)));
    for z in [z0 + 0.06, z1 - 0.06] {
        breast.add(
            s.warm,
            rounded_between(
                Vec3::new(-6.4985, 0.0, z - 0.06),
                Vec3::new(front - 0.12, 2.7985, z + 0.06),
                0.001,
            ),
        );
    }
    for z in [z0 + 0.235, z1 - 0.235] {
        breast.add(
            s.brick,
            rounded_between(
                Vec3::new(-6.499, 0.002, z - 0.114),
                Vec3::new(front - 0.1205, 1.0, z + 0.114),
                0.001,
            )
            .turned_by(0.0),
        );
    }
    breast.add(
        s.brick,
        rounded_between(
            Vec3::new(-6.4995, 0.003, z0 + 0.349),
            Vec3::new(-6.44, 1.0, z1 - 0.349),
            0.001,
        ),
    );
    breast.add(
        s.iron,
        rounded_between(
            Vec3::new(-6.44, 0.84, z0 + 0.349),
            Vec3::new(front - 0.1205, 0.95, z1 - 0.349),
            0.001,
        ),
    );
    breast.add(
        s.brick,
        rounded_between(
            Vec3::new(-6.44, 0.004, z0 + 0.349),
            Vec3::new(front - 0.005, 0.0305, z1 - 0.349),
            0.001,
        ),
    );
    // Skirting around it.
    let base = Moulding::Base.outline(0.018, 0.13);
    for (a, b) in [
        (
            Vec3::new(front, 0.0, z1 + 0.017),
            Vec3::new(front, 0.0, z1 - 0.03),
        ),
        (
            Vec3::new(front, 0.0, z0 + 0.03),
            Vec3::new(front, 0.0, z0 - 0.017),
        ),
    ] {
        breast.add(s.trim, sweep(&[a, b], &base, Vec3::Y, 0.6));
    }
    site.kit.build(breast, Affine3A::IDENTITY)?;
    site.kit.build(
        mantel(s.marble, s.dark_marble),
        turned(front, -0.0015, 2.5, 90.0),
    )?;
    site.solid(Vec3::new(-6.5, 0.0, z0), Vec3::new(front + 0.2, 2.8, z1));
    // Iron dogs with logs, and the fire.
    let mut grate = Assembly::new();
    for z in [-0.2, 0.2] {
        let dog = curve(
            &[
                Vec3::new(-0.15, 0.09, z),
                Vec3::new(0.06, 0.09, z),
                Vec3::new(0.12, 0.10, z),
                Vec3::new(0.147, 0.14, z),
                Vec3::new(0.15, 0.2, z),
            ],
            4,
        );
        grate.add(s.iron, tube(&dog, |_| 0.009, 8));
        for x in [-0.13, 0.12] {
            grate.add(
                s.iron,
                tube(
                    &[Vec3::new(x, 0.09, z), Vec3::new(x, 0.004, z)],
                    |_| 0.008,
                    8,
                ),
            );
        }
        grate.add(s.brass, globe(0.018).at(0.15, 0.215, z));
    }
    grate.include(
        logs(5, 0.24, 0.62, s.bark, s.oak, seed ^ 7),
        at(-0.02, 0.1, 0.0),
    );
    site.kit.build(grate, at(-6.26, 0.0305, 2.5))?;
    let flames: Vec<Affine3A> = (0..9)
        .map(|i| {
            let size = dice.within(3.5, 8.0);
            let z = -0.24 + 0.06 * i as f32 + dice.about(0.02);
            at(-6.26 + dice.about(0.07), 0.24 + dice.about(0.02), 2.5 + z)
                * Affine3A::from_rotation_y(dice.unit() * 6.0)
                * Affine3A::from_scale(Vec3::new(size * 0.9, size, size * 0.9))
        })
        .collect();
    let area: f32 = flames
        .iter()
        .map(|place| flame().placed(*place).area())
        .sum();
    site.glow(
        "fire",
        (flame(), flames, area),
        (Bands::of_heat(1_900.0), 1_300.0),
        Affine3A::IDENTITY,
        Vec3::new(-6.26, 0.4, 2.5),
    )?;
    // On the mantel: a clock, candles, a vase, and a mirror above.
    let shelf = 0.03 + 0.78 + 0.25 + 0.10 - 0.03;
    let mirror = framed(Vec2::new(1.0, 1.05), 0.075, s.brass, s.silver);
    site.kit.build(mirror, turned(front, 1.93, 2.5, 90.0))?;
    for (i, z) in [2.0, 2.12, 3.02].into_iter().enumerate() {
        let high = [0.17, 0.24, 0.20][i];
        site.kit
            .build(candlestick(high, s.brass), on(front + 0.11, shelf, z, 0.0))?;
        let one = candle(
            dice.within(0.10, 0.2),
            0.0105,
            s.wax,
            s.iron,
            seed + i as u32,
        );
        site.lamp(
            &format!("mantel candle {}", i + 1),
            one,
            (flame(), Bands::of_heat(1_850.0), 12.0),
            at(front + 0.11, shelf + high - 0.005, z),
        )?;
    }
    site.loose(
        "blue vase",
        one(s.blue, vase(0.21)),
        on(front + 0.11, shelf, 2.80, 0.0),
        0.8,
        Vec3::new(0.12, 0.21, 0.12),
    )?;
    // Bookcases on both sides.
    for (i, z) in [0.86, 4.14].into_iter().enumerate() {
        let (case, rooms) = bookcase(Vec3::new(1.52, 2.35, 0.34), 7, s.walnut);
        let place = turned(-6.5 + 0.172, 0.0, z, 90.0);
        site.kit.build(case, place)?;
        site.solid(
            Vec3::new(-6.5, 0.0, z - 0.76),
            Vec3::new(-6.14, 2.4, z + 0.76),
        );
        for (j, (y, room)) in rooms.iter().enumerate() {
            let full = [0.98, 0.86, 0.97, 0.72, 0.99, 0.90, 0.80][(j + 3 * i) % 7];
            let row = books_row(
                1.46,
                *room,
                0.28,
                full,
                seed + (10 * i + j) as u32,
                s.books,
                s.paper,
            );
            site.kit.build(row, place * at(0.0, *y, 0.13))?;
        }
    }
    // Sofa, armchair, rug and tables.
    let carpet = thick_sheet([26, 18], Vec2::new(3.3, 2.4), 0.009, |p| {
        let wave = 0.0012 * libm::sinf(p.x * 9.0) * libm::sinf(p.y * 7.0);
        Vec3::new(
            (p.x - 0.5) * 3.3,
            0.0105 + wave.max(0.0),
            -(p.y - 0.5) * 2.4,
        )
    });
    site.kit.set(s.rug, carpet, turned(-4.15, 0.0, 2.5, 90.0))?;
    site.kit.build(
        sofa(2.15, s.linen, s.walnut, &[s.wool, s.ochre, s.ochre, s.wool]),
        turned(-2.65, 0.0, 2.5, -90.0),
    )?;
    site.solid(Vec3::new(-3.1, 0.0, 1.42), Vec3::new(-2.2, 0.8, 3.58));
    site.kit.build(
        armchair(s.leather, s.walnut, seed ^ 5),
        turned(-4.75, 0.009, 0.92, 18.0),
    )?;
    site.solid(Vec3::new(-5.12, 0.0, 0.58), Vec3::new(-4.38, 0.9, 1.3));
    site.kit.build(
        table(Vec3::new(1.15, 0.42, 0.62), tapered_leg(0.39, 0.045), s.oak),
        turned(-4.2, 0.0105, 2.55, 90.0),
    )?;
    site.solid(Vec3::new(-4.5, 0.0, 1.98), Vec3::new(-3.9, 0.42, 3.12));
    let y = 0.4305;
    site.loose(
        "green book",
        lying_book(Vec3::new(0.034, 0.25, 0.18), 34, s.books, s.paper),
        on(-4.27, y, 2.20, 14.0),
        0.9,
        Vec3::new(0.18, 0.034, 0.25),
    )?;
    site.loose(
        "small book",
        lying_book(Vec3::new(0.024, 0.19, 0.13), 71, s.books, s.paper),
        on(-4.26, y + 0.0345, 2.21, -8.0),
        0.4,
        Vec3::new(0.13, 0.024, 0.19),
    )?;
    site.loose(
        "teacup",
        one(
            s.clay,
            Mesh::joined([cup(0.043, 0.062), plate(0.075).at(0.0, -0.0036, 0.0)])
                .at(0.0, 0.0036, 0.0),
        ),
        on(-4.06, y, 2.72, 200.0),
        0.35,
        Vec3::new(0.15, 0.066, 0.15),
    )?;
    site.kit
        .set(s.clay, bowl(0.15, 0.075), on(-4.28, y, 2.86, 0.0))?;
    for (i, (x, z)) in [(-0.045, 0.02), (0.045, 0.03), (0.0, -0.05)]
        .into_iter()
        .enumerate()
    {
        let name = format!("apple {}", i + 1);
        site.loose(
            &name,
            one(s.apple, apple()),
            on(-4.28 + x, y + 0.0092, 2.86 + z, 70.0 * i as f32),
            0.18,
            Vec3::new(0.075, 0.075, 0.075),
        )?;
    }
    let tall = shaded_lamp(1.58, s.brass, s.shade, s.brass);
    site.lamp(
        "floor lamp",
        tall,
        (globe(0.030), Bands::of_heat(2_700.0), 800.0),
        at(-5.45, 0.0, 0.45),
    )?;
    // Behind the sofa: a narrow table with a lamp and books.
    site.kit.build(
        table(
            Vec3::new(1.45, 0.74, 0.34),
            tapered_leg(0.71, 0.04),
            s.walnut,
        ),
        turned(-1.98, 0.0, 2.5, 90.0),
    )?;
    site.solid(Vec3::new(-2.16, 0.0, 1.76), Vec3::new(-1.80, 0.75, 3.24));
    site.lamp(
        "table lamp",
        shaded_lamp(0.56, s.green, s.shade, s.brass),
        (globe(0.028), Bands::of_heat(2_700.0), 500.0),
        on(-1.98, 0.74, 2.02, 0.0),
    )?;
    let row = books_row(0.42, 0.5, 0.22, 1.0, seed ^ 0x55, s.books, s.paper);
    site.kit.build(row, turned(-1.90, 0.7403, 3.0, 90.0))?;
    // A piano at the wall in the north.
    piano(site, s, turned(-3.55, 0.0, 0.32, 0.0))?;
    site.solid(Vec3::new(-4.3, 0.0, 0.0), Vec3::new(-2.8, 1.25, 0.62));
    site.kit.build(
        framed(Vec2::new(1.3, 0.85), 0.075, s.brass, s.sea),
        at(-3.55, 1.88, 0.0),
    )?;
    // At the other end: a round table with flowers and two chairs, and a palm.
    site.kit.build(
        round_table(0.46, 0.74, s.walnut, s.iron),
        at(0.05, 0.0, 1.35),
    )?;
    site.solid(Vec3::new(-0.3, 0.0, 1.0), Vec3::new(0.4, 0.75, 1.7));
    site.kit
        .build(chair(s.oak, s.wool), turned(-0.62, 0.0, 1.62, 105.0))?;
    site.kit
        .build(chair(s.oak, s.wool), turned(0.18, 0.0, 0.62, -12.0))?;
    bouquet(site, s, on(0.05, 0.74, 1.35, 0.0), 13, s.rose, seed ^ 0x31)?;
    site.kit.set(
        s.letter,
        page(Vec2::new(0.21, 0.297), 3),
        on(-0.20, 0.74, 1.40, 24.0),
    )?;
    site.kit.build(
        flowerpot(0.19, 0.34, s.terracotta, s.earth),
        at(0.42, 0.0, 4.42),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted_beside(Pot::Palm, seed ^ 3, Vec3::new(0.48, 0.0, 0.58)),
        at(0.42, 0.32, 4.42),
    )?;
    site.solid(Vec3::new(0.22, 0.0, 4.22), Vec3::new(0.62, 1.0, 4.62));
    site.kit.build(
        framed(Vec2::new(0.8, 1.0), 0.03, s.walnut, s.shapes),
        turned(0.9, 1.65, 1.25, -90.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.55, 0.7), 0.05, s.brass, s.flowers),
        at(-0.35, 1.62, 0.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.7, 0.5), 0.045, s.walnut, s.lake),
        turned(0.9, 1.65, 4.55, -90.0),
    )?;
    Ok(())
}

/// An upright piano, 1.48 m wide, with its back at `z = -0.31` and its keys towards `z`.
fn piano(site: &mut Site, s: &Skins, place: Affine3A) -> Result<(), LightError> {
    let mut all = Assembly::new();
    let box_ = |low: [f32; 3], high: [f32; 3], edge: f32| {
        rounded_between(Vec3::from(low), Vec3::from(high), edge)
    };
    all.add(
        s.black,
        box_([-0.74, 0.06, -0.31], [0.74, 1.16, -0.03], 0.004),
    );
    all.add(
        s.black,
        box_([-0.76, 1.16, -0.32], [0.76, 1.19, 0.02], 0.005),
    );
    for x in [-0.72, 0.72] {
        all.add(
            s.black,
            box_([x - 0.025, 0.0, -0.305], [x + 0.025, 0.78, 0.0], 0.004),
        );
        all.add(
            s.black,
            box_([x - 0.024, 0.60, -0.02], [x + 0.024, 0.7805, 0.30], 0.010),
        );
        all.add(
            s.black,
            box_([x - 0.022, 0.0, 0.19], [x + 0.022, 0.61, 0.25], 0.004),
        );
        all.add(
            s.black,
            box_([x - 0.0235, 0.0005, -0.04], [x + 0.0235, 0.06, 0.29], 0.006),
        );
    }
    all.add(
        s.black,
        box_([-0.70, 0.60, -0.04], [0.70, 0.665, 0.29], 0.004),
    );
    all.add(
        s.black,
        box_([-0.70, 0.66, 0.255], [0.70, 0.695, 0.292], 0.004),
    );
    all.add(
        s.black,
        box_([-0.70, 0.66, -0.035], [0.70, 0.83, 0.06], 0.006),
    );
    all.add(
        s.red,
        box_([-0.615, 0.70, 0.058], [0.615, 0.714, 0.066], 0.002),
    );
    let lid = rounded(Vec3::new(1.38, 0.21, 0.018), 0.004);
    all.add(
        s.black,
        lid.placed(leaning(Vec3::new(0.0, 0.915, 0.008), 0.0, -9.0)),
    );
    let rest = rounded(Vec3::new(0.66, 0.24, 0.012), 0.003);
    all.add(
        s.black,
        rest.placed(leaning(Vec3::new(0.0, 1.00, 0.055), 0.0, -14.0)),
    );
    all.add(
        s.black,
        box_([-0.33, 0.872, 0.05], [0.33, 0.886, 0.10], 0.003),
    );
    for (x, turn) in [(-0.11, 2.0), (0.108, -2.0)] {
        let sheet_ = page(Vec2::new(0.21, 0.297), 9);
        let up = leaning(Vec3::new(x, 1.030, 0.074), 0.0, 76.0)
            * Affine3A::from_rotation_y(f32::to_radians(turn));
        site.kit.set(s.print, sheet_, place * up)?;
    }
    // 52 white keys and 36 black ones.
    let wide = 0.0236;
    for i in 0..52 {
        let x = (i as f32 - 25.5) * wide;
        all.add(
            s.ivory,
            box_(
                [x - 0.0113, 0.695, 0.0605],
                [x + 0.0113, 0.716, 0.250],
                0.0012,
            ),
        );
        // From A: after which white keys a black one follows.
        if matches!(i % 7, 0 | 2 | 3 | 5 | 6) && i < 51 {
            all.add(
                s.black,
                box_(
                    [x + wide / 2.0 - 0.0055, 0.70, 0.062],
                    [x + wide / 2.0 + 0.0055, 0.728, 0.155],
                    0.0015,
                ),
            );
        }
    }
    for x in [-0.09, 0.0, 0.09] {
        let pedal = curve(
            &[
                Vec3::new(x, 0.075, -0.05),
                Vec3::new(x, 0.075, 0.02),
                Vec3::new(x, 0.060, 0.07),
                Vec3::new(x, 0.062, 0.10),
            ],
            4,
        );
        all.add(
            s.brass,
            sweep(
                &pedal,
                &round_rectangle(Vec2::new(0.022, 0.007), 0.003, 2),
                Vec3::Y,
                0.8,
            ),
        );
    }
    site.kit.build(all, place)?;
    // The bench.
    let mut bench = Assembly::new();
    bench.add(
        s.green_leather,
        soft(Vec3::new(0.56, 0.07, 0.34), 0.022, 0.018, 5).at(0.0, 0.50, 0.0),
    );
    bench.add(
        s.black,
        box_([-0.27, 0.40, -0.16], [0.27, 0.472, 0.16], 0.004),
    );
    for (x, z) in [(0.24, 0.13), (-0.24, 0.13), (0.24, -0.13), (-0.24, -0.13)] {
        bench.add(s.black, tapered_leg(0.41, 0.045).at(x, 0.0, z));
    }
    site.kit
        .build(bench, place * turned(0.05, 0.0, 0.62, 8.0))?;
    Ok(())
}

pub(super) fn kitchen(site: &mut Site, s: &Skins, _: &Gaps, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 200);
    // The counters: along the north, with a stove, and along the east below the window.
    let north = [
        (Unit::Door, 0.50),
        (Unit::Gap, 0.92),
        (Unit::Drawers, 0.60),
        (Unit::Door, 0.50),
        (Unit::Door, 0.9035),
    ];
    site.kit.build(
        counter(&north, s.green, s.marble, s.brass),
        at(3.075, 0.0, 0.002),
    )?;
    let east = [
        (Unit::Drawers, 0.62),
        (Unit::Door, 0.20),
        (Unit::Sink, 0.60),
        (Unit::Door, 0.45),
        (Unit::Door, 0.50),
    ];
    site.kit.build(
        counter(&east, s.green, s.marble, s.brass),
        turned(6.498, 0.0, 0.616, -90.0),
    )?;
    let sink = 0.616 + 0.82 + 0.30;
    site.kit.build(
        butler_sink(s.clay, s.steel),
        turned(6.498 - 0.375, 0.8995, sink, -90.0),
    )?;
    // A strip of marble behind the sink, on which the tap stands.
    let strip = rounded_between(
        Vec3::new(-0.2985, 0.60, 0.0),
        Vec3::new(0.2985, 0.8995, 0.146),
        0.002,
    );
    site.kit
        .set(s.marble, strip, turned(6.498, 0.0, sink, -90.0))?;
    site.kit.build(
        tap(0.22, 0.31, s.brass),
        turned(6.498 - 0.07, 0.899, sink, -90.0),
    )?;
    site.solid(Vec3::new(2.33, 0.0, 0.0), Vec3::new(6.5, 0.92, 0.62));
    site.solid(Vec3::new(5.88, 0.0, 0.6), Vec3::new(6.5, 0.92, 3.0));
    // Tiles behind the counters.
    let mut wall = Assembly::new();
    wall.add(
        s.metro,
        rounded_between(
            Vec3::new(2.36, 0.88, -0.004),
            Vec3::new(6.5, 2.02, 0.012),
            0.002,
        ),
    );
    let low = rounded_between(
        Vec3::new(0.013, 0.88, -0.004),
        Vec3::new(1.18, 2.02, 0.0118),
        0.002,
    );
    wall.add(s.metro, low.placed(turned(6.5, 0.0, 0.0, -90.0)));
    let under = rounded_between(
        Vec3::new(1.1805, 0.88, -0.004),
        Vec3::new(2.98, 1.022, 0.0118),
        0.002,
    );
    wall.add(s.metro, under.placed(turned(6.5, 0.0, 0.0, -90.0)));
    let beside = rounded_between(
        Vec3::new(2.675, 1.0225, -0.004),
        Vec3::new(2.98, 2.0195, 0.0118),
        0.002,
    );
    wall.add(s.metro, beside.placed(turned(6.5, 0.0, 0.0, -90.0)));
    site.kit.build(wall, Affine3A::IDENTITY)?;
    // The refrigerator.
    fridge(site, s, at(2.71, 0.0, 0.335))?;
    site.solid(Vec3::new(2.38, 0.0, 0.0), Vec3::new(3.05, 1.6, 0.68));
    // The stove and its hood.
    let middle = 3.075 + 0.50 + 0.46;
    stove(site, s, at(middle, 0.0, 0.002))?;
    // Shelves with plates, bowls and glasses.
    for (y, from, to) in [(1.45, 4.62, 6.44), (1.83, 4.62, 6.44)] {
        site.kit.set(
            s.oak,
            rounded_between(
                Vec3::new(from, y, 0.012),
                Vec3::new(to, y + 0.032, 0.27),
                0.004,
            ),
            Affine3A::IDENTITY,
        )?;
        let mut arms = Assembly::new();
        for x in [from + 0.2, (from + to) / 2.0, to - 0.2] {
            let path = curve(
                &[
                    Vec3::new(x, y - 0.17, 0.018),
                    Vec3::new(x, y - 0.13, 0.06),
                    Vec3::new(x, y - 0.02, 0.20),
                    Vec3::new(x, y - 0.007, 0.23),
                ],
                5,
            );
            arms.add(s.brass, tube(&path, |_| 0.006, 8));
            arms.add(
                s.brass,
                rounded_between(
                    Vec3::new(x - 0.012, y - 0.20, 0.011),
                    Vec3::new(x + 0.012, y - 0.001, 0.0165),
                    0.002,
                ),
            );
        }
        site.kit.build(arms, Affine3A::IDENTITY)?;
    }
    let mut dishes = Assembly::new();
    let mut plates = vec![];
    for i in 0..9 {
        plates.push(at(4.82, 1.4823 + 0.0046 * i as f32, 0.145));
    }
    dishes.copies(s.clay, plate(0.125), plates);
    dishes.copies(
        s.clay,
        bowl(0.085, 0.055),
        (0..5)
            .map(|i| at(5.12, 1.4823 + 0.0135 * i as f32, 0.145))
            .collect(),
    );
    dishes.copies(
        s.cream,
        cup(0.041, 0.083),
        (0..4)
            .map(|i| {
                on(
                    5.37 + 0.115 * i as f32,
                    1.482,
                    0.13 + dice.about(0.02),
                    40.0 + dice.about(30.0),
                )
            })
            .collect(),
    );
    dishes.copies(
        s.cream,
        cup(0.041, 0.083),
        (0..5)
            .map(|i| {
                on(
                    4.75 + 0.112 * i as f32,
                    1.862,
                    0.14 + dice.about(0.02),
                    60.0 + dice.about(30.0),
                )
            })
            .collect(),
    );
    site.kit.build(dishes, Affine3A::IDENTITY)?;
    let mut glasses = vec![];
    for i in 0..6 {
        glasses.push(at(
            5.47 + 0.085 * (i % 3) as f32 + 0.02 * (i / 3) as f32,
            1.8623,
            0.095 + 0.09 * (i / 3) as f32,
        ));
    }
    let model = site.kit.model({
        let mut all = Assembly::new();
        all.copies(s.glass, tumbler(), glasses);
        all.copies(
            s.glass,
            wine_glass(),
            (0..4)
                .map(|i| at(5.83 + 0.095 * i as f32, 1.8623, 0.13))
                .collect(),
        );
        all
    })?;
    site.kit.put(&model, Affine3A::IDENTITY);
    // Jars at the end of the lower shelf.
    for (i, (x, high)) in [(5.92, 0.19), (6.05, 0.16), (6.17, 0.13), (6.275, 0.10)]
        .into_iter()
        .enumerate()
    {
        let skin = [s.cream, s.copper, s.copper, s.copper][i];
        let r = 0.052 - 0.004 * i as f32;
        let jar = [
            [0.0, 0.0],
            [r * 0.96, 0.0],
            [r, 0.004],
            [r, high - 0.02],
            [r * 0.98, high - 0.018],
            [r * 1.02, high - 0.016],
            [r * 1.02, high - 0.004],
            [r * 0.9, high],
            [0.012, high + 0.002],
            [0.010, high + 0.012],
            [0.0, high + 0.014],
        ]
        .map(Vec2::from);
        site.kit
            .set(skin, lathe(&jar, 36, 0.6), at(x, 1.4823, 0.14))?;
    }
    // On the counters.
    let y = 0.90;
    site.kit
        .build(kettle(s.cream, s.walnut), on(3.32, y, 0.30, 215.0))?;
    let block = rounded(Vec3::new(0.42, 0.032, 0.28), 0.006);
    site.kit
        .set(s.walnut, block.at(0.0, 0.016, 0.0), on(4.80, y, 0.33, 8.0))?;
    for (i, (x, z)) in [(4.72, 0.30), (4.80, 0.36), (4.86, 0.29)]
        .into_iter()
        .enumerate()
    {
        site.loose(
            &format!("lemon {}", i + 1),
            one(s.lemon, lemon()),
            on(x, y + 0.032, z, 50.0 * i as f32),
            0.12,
            Vec3::new(0.085, 0.057, 0.057),
        )?;
    }
    site.kit.set(s.olive, bottle(), on(5.10, y, 0.18, 0.0))?;
    site.kit.set(
        s.glass,
        bottle().placed(Affine3A::from_scale(Vec3::new(1.05, 0.82, 1.05))),
        on(5.22, y, 0.22, 0.0),
    )?;
    site.kit.set(s.clay, vase(0.17), on(5.55, y, 0.20, 0.0))?;
    for i in 0..5 {
        let lean = Quat::from_rotation_y(i as f32 * 1.4) * Quat::from_rotation_x(0.20);
        let spoon = Mesh::joined([
            tube(
                &[Vec3::new(0.0, 0.01, 0.0), Vec3::new(0.0, 0.24, 0.0)],
                |_| 0.0045,
                8,
            ),
            globe(0.02)
                .placed(at(0.0, 0.265, 0.0) * Affine3A::from_scale(Vec3::new(1.0, 1.5, 0.35))),
        ]);
        site.kit.set(
            if i % 2 == 0 { s.oak } else { s.walnut },
            spoon,
            Affine3A::from_rotation_translation(lean, Vec3::new(5.55, y + 0.02, 0.20)),
        )?;
    }
    for (i, z) in [2.35, 2.52, 2.69].into_iter().enumerate() {
        site.kit.build(
            flowerpot(0.062, 0.105, s.terracotta, s.earth),
            on(6.36, y, z, 0.0),
        )?;
        plant(
            site,
            s.stem,
            s.bright_leaves,
            potted(Pot::Herb, seed + i as u32),
            at(6.36, y + 0.098, z),
        )?;
    }
    site.kit.set(
        s.terry,
        folded(Vec3::new(0.26, 0.028, 0.18), 2),
        on(6.12, y, 2.62, 95.0),
    )?;
    // The table, laid for four.
    let (tx, tz) = (3.65, 3.35);
    site.kit.build(
        table(Vec3::new(1.9, 0.75, 0.92), turned_leg(0.72, 0.075), s.oak),
        at(tx, 0.0, tz),
    )?;
    site.solid(
        Vec3::new(tx - 0.95, 0.0, tz - 0.46),
        Vec3::new(tx + 0.95, 0.75, tz + 0.46),
    );
    for (x, z, turn) in [
        (-0.46, -0.62, 4.0),
        (0.48, -0.60, -7.0),
        (-0.44, 0.63, 176.0),
        (0.50, 0.74, 200.0),
    ] {
        site.kit
            .build(chair(s.oak, s.leather), turned(tx + x, 0.0, tz + z, turn))?;
    }
    let y = 0.75;
    for (i, (x, z)) in [(-0.46, -0.27), (0.48, -0.27), (-0.46, 0.27), (0.48, 0.27)]
        .into_iter()
        .enumerate()
    {
        let side = if z < 0.0 { 1.0 } else { -1.0 };
        site.kit
            .set(s.clay, plate(0.135), on(tx + x, y, tz + z, 0.0))?;
        site.kit
            .set(s.cream, plate(0.10), on(tx + x, y + 0.0060, tz + z, 0.0))?;
        // Beyond the tip of the knife.
        let p = Vec2::new(tx + x - 0.185 * side, tz + z + 0.16 * side);
        let mut glass = one(s.glass, wine_glass());
        if i % 2 == 0 {
            glass.add(s.wine, wine());
        }
        site.loose(
            &format!("wine glass {}", i + 1),
            glass,
            on(p.x, y, p.y, 0.0),
            0.15,
            Vec3::new(0.08, 0.21, 0.08),
        )?;
        site.kit.set(
            s.glass,
            tumbler(),
            on(p.x - 0.09 * side, y, p.y - 0.02 * side, 0.0),
        )?;
        for (tool, d) in [(knife(), 0.165), (spoon(), 0.195), (fork(), -0.165)] {
            // The tips point away from whoever sits there.
            let away = if side > 0.0 { 180.0 } else { 0.0 };
            let turn = away + dice.about(2.0);
            site.kit
                .set(s.steel, tool, on(tx + x - side * d, y, tz + z, turn))?;
        }
    }
    site.kit
        .set(s.olive, bottle(), on(tx + 0.02, y, tz - 0.16, 0.0))?;
    bouquet(
        site,
        s,
        on(tx - 0.02, y, tz + 0.06, 0.0),
        11,
        s.lilac,
        seed ^ 0x77,
    )?;
    site.kit
        .set(s.clay, bowl(0.13, 0.075), on(tx + 0.80, y, tz + 0.02, 0.0))?;
    for (i, (x, z)) in [(-0.04, 0.0), (0.04, 0.03), (0.03, -0.045)]
        .into_iter()
        .enumerate()
    {
        site.kit.set(
            if i == 0 { s.lemon } else { s.apple },
            if i == 0 { lemon() } else { apple() },
            on(tx + 0.80 + x, y + 0.018, tz + 0.02 + z, 0.0),
        )?;
    }
    // Bulbs with wires over the table.
    for (i, x) in [-0.6, 0.0, 0.6].into_iter().enumerate() {
        let cord = [0.98, 0.90, 1.02][i];
        site.lamp(
            &format!("kitchen bulb {}", i + 1),
            bare_bulb(cord, s.pane, s.brass),
            (filament(), Bands::of_heat(2_300.0), 470.0),
            at(tx + x, 2.8, tz),
        )?;
    }
    // A clock, a calendar and hooks with a towel.
    site.kit.build(
        wall_clock(0.17, 10.15, s.black, s.enamel, s.black, s.pane),
        turned(1.05, 2.05, 1.35, 90.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.9, 0.62), 0.04, s.oak, s.hills),
        turned(1.05, 1.60, 0.95 - 0.42, 90.0),
    )?;
    site.kit.build(stool(0.62, s.oak), at(5.55, 0.0, 2.25))?;
    dresser(site, s, turned(6.5, 0.0, 3.98, -90.0), seed)?;
    site.kit.build(
        flowerpot(0.15, 0.26, s.terracotta, s.earth),
        at(3.93, 0.0, 4.74),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Sword, seed ^ 9),
        at(3.93, 0.24, 4.74),
    )?;
    site.solid(Vec3::new(3.78, 0.0, 4.6), Vec3::new(4.08, 0.8, 5.0));
    Ok(())
}

fn fridge(site: &mut Site, s: &Skins, place: Affine3A) -> Result<(), LightError> {
    let mut all = Assembly::new();
    all.add(
        s.cream,
        rounded_fine(Vec3::new(0.62, 1.50, 0.56), 0.035, 4).at(0.0, 0.82, -0.03),
    );
    all.add(
        s.cream,
        rounded_fine(Vec3::new(0.60, 0.98, 0.075), 0.030, 4).at(0.0, 0.62, 0.292),
    );
    all.add(
        s.cream,
        rounded_fine(Vec3::new(0.60, 0.42, 0.075), 0.030, 4).at(0.0, 1.335, 0.292),
    );
    for (y, high) in [(0.86, 0.24), (1.27, 0.16)] {
        let grip = curve(
            &[
                Vec3::new(-0.24, y - high / 2.0, 0.325),
                Vec3::new(-0.24, y - high / 2.0 + 0.02, 0.36),
                Vec3::new(-0.24, y + high / 2.0 - 0.02, 0.36),
                Vec3::new(-0.24, y + high / 2.0, 0.325),
            ],
            5,
        );
        all.add(s.steel, tube(&grip, |_| 0.008, 12));
    }
    for (x, z) in [(0.26, 0.2), (-0.26, 0.2), (0.26, -0.25), (-0.26, -0.25)] {
        all.add(
            s.black,
            lathe(
                &[[0.0, 0.0], [0.02, 0.0], [0.016, 0.08], [0.0, 0.08]].map(Vec2::from),
                14,
                0.4,
            )
            .at(x, 0.0, z),
        );
    }
    // A bread box and a basket on top.
    all.add(
        s.copper,
        rounded_fine(Vec3::new(0.36, 0.17, 0.22), 0.05, 4).at(-0.08, 1.656, -0.04),
    );
    site.kit.build(all, place)?;
    Ok(())
}

fn stove(site: &mut Site, s: &Skins, place: Affine3A) -> Result<(), LightError> {
    let mut all = Assembly::new();
    let half = 0.455;
    let box_ = |low: [f32; 3], high: [f32; 3], edge: f32| {
        rounded_between(Vec3::from(low), Vec3::from(high), edge)
    };
    all.add(
        s.black,
        box_([-half, 0.09, 0.012], [half, 0.885, 0.60], 0.005),
    );
    all.add(
        s.black,
        box_([-half + 0.03, 0.0, 0.03], [half - 0.03, 0.095, 0.54], 0.003),
    );
    all.add(
        s.steel,
        box_(
            [-half - 0.002, 0.884, 0.013],
            [half + 0.002, 0.905, 0.63],
            0.004,
        ),
    );
    // Two ovens with windows and rails, and knobs above them.
    for (x, wide) in [(-0.145, 0.575), (0.302, 0.285)] {
        all.add(
            s.black,
            box_(
                [x - wide / 2.0, 0.15, 0.59],
                [x + wide / 2.0, 0.72, 0.622],
                0.008,
            ),
        );
        all.add(
            s.brass,
            box_(
                [x - wide / 2.0 + 0.055, 0.30, 0.612],
                [x + wide / 2.0 - 0.055, 0.60, 0.6245],
                0.003,
            ),
        );
        all.add(
            s.black,
            box_(
                [x - wide / 2.0 + 0.068, 0.313, 0.615],
                [x + wide / 2.0 - 0.068, 0.587, 0.6262],
                0.002,
            ),
        );
        let reach = wide / 2.0 - 0.035;
        all.add(
            s.brass,
            tube(
                &[
                    Vec3::new(x - reach, 0.685, 0.668),
                    Vec3::new(x + reach, 0.685, 0.668),
                ],
                |_| 0.009,
                14,
            ),
        );
        for side in [-1.0, 1.0] {
            let end = x + side * (reach - 0.03);
            all.add(
                s.brass,
                tube(
                    &[Vec3::new(end, 0.685, 0.61), Vec3::new(end, 0.685, 0.668)],
                    |_| 0.006,
                    10,
                ),
            );
        }
    }
    for i in 0..7 {
        let x = -0.39 + 0.13 * i as f32;
        all.add(s.brass, knob(0.017).at(x, 0.805, 0.599));
    }
    all.add(
        s.brass,
        tube(
            &[
                Vec3::new(-half, 0.875, 0.652),
                Vec3::new(half, 0.875, 0.652),
            ],
            |_| 0.008,
            14,
        ),
    );
    // Burners with grates.
    for (x, z, r) in [
        (-0.29, 0.19, 0.045),
        (-0.29, 0.44, 0.06),
        (0.0, 0.31, 0.07),
        (0.29, 0.19, 0.06),
        (0.29, 0.44, 0.045),
    ] {
        let burner = [
            [0.0, 0.904],
            [r + 0.012, 0.904],
            [r + 0.010, 0.912],
            [r, 0.915],
            [r, 0.924],
            [r - 0.006, 0.928],
            [0.0, 0.928],
        ]
        .map(Vec2::from);
        all.add(s.iron, lathe(&burner, 28, 0.5).at(x, 0.0, z));
    }
    for x in [-0.29, 0.0, 0.29] {
        for (dx, dz) in [(-0.13, 0.0), (0.13, 0.0)] {
            all.add(
                s.iron,
                box_(
                    [x + dx - 0.006, 0.9045, 0.075 + dz],
                    [x + dx + 0.006, 0.944, 0.575 + dz],
                    0.002,
                ),
            );
        }
        for z in [0.078, 0.19, 0.315, 0.44, 0.565] {
            all.add(
                s.iron,
                box_(
                    [x - 0.129, 0.932, z - 0.005],
                    [x + 0.129, 0.9435, z + 0.005],
                    0.002,
                ),
            );
        }
    }
    site.kit.build(all, place)?;
    let top = 0.9442;
    site.kit.build(
        pot(0.115, 0.14, s.copper, s.brass),
        place * on(-0.29, top, 0.42, 20.0),
    )?;
    site.loose(
        "copper pan",
        pan(0.12, 0.065, s.copper, s.brass),
        place * on(0.29, top, 0.42, 65.0),
        1.4,
        Vec3::new(0.24, 0.07, 0.24),
    )?;
    site.kit.build(
        kettle(s.copper, s.brass),
        place * on(0.02, top, 0.29, 150.0),
    )?;
    // A hood of plaster with a shelf of oak, and a rail with pans below it.
    let ring = |y: f32, x: f32, z: f32| Ring::new(y, x, z, 0.004).moved(0.0, z / 2.0 - 0.0031);
    let hood = [
        Ring::point(1.78).moved(0.0, 0.25),
        ring(1.78, 1.06, 0.52),
        ring(1.90, 1.06, 0.52),
        ring(2.04, 0.90, 0.44),
        ring(2.30, 0.66, 0.36),
        ring(2.62, 0.52, 0.32),
        ring(2.799, 0.52, 0.32),
        Ring::point(2.799).moved(0.0, 0.16),
    ];
    let mut above = Assembly::new();
    above.add(s.white, loft(&hood, 2, 0.35));
    above.add(
        s.old_oak,
        box_([-0.56, 1.80, -0.001], [0.56, 1.875, 0.555], 0.005),
    );
    let y = 1.62;
    above.add(
        s.brass,
        tube(
            &[Vec3::new(-0.52, y, 0.055), Vec3::new(0.52, y, 0.055)],
            |_| 0.008,
            14,
        ),
    );
    for x in [-0.45, 0.45] {
        above.add(
            s.brass,
            tube(
                &[Vec3::new(x, y, 0.004), Vec3::new(x, y, 0.055)],
                |_| 0.006,
                10,
            ),
        );
    }
    site.kit.build(above, place)?;
    for (i, (x, r)) in [
        (-0.40, 0.055),
        (-0.235, 0.07),
        (-0.03, 0.085),
        (0.205, 0.10),
        (0.43, 0.065),
    ]
    .into_iter()
    .enumerate()
    {
        // They hang from the rings at the ends of their handles.
        let long = r + 0.232;
        let hang = Affine3A::from_rotation_translation(
            Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2),
            Vec3::new(x + 0.075, y - 0.012 + long, 0.045),
        );
        let turn = hang * Affine3A::from_translation(Vec3::ZERO);
        let mut one = pan(r, 0.055, s.copper, s.brass).moved_by(at(0.0, 0.0, 0.0));
        let hook = curve(
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.012, 0.010, 0.0),
                Vec3::new(0.0, 0.021, 0.0),
                Vec3::new(-0.010, 0.012, 0.0),
            ],
            4,
        );
        one.add(
            s.brass,
            tube(&hook, |_| 0.0016, 6).placed(Affine3A::from_translation(Vec3::new(
                long - 0.011,
                0.073,
                0.0,
            ))),
        );
        // Down along the wall: the handle up, the inside of the pan towards the wall.
        let down = place
            * Affine3A::from_translation(Vec3::new(x, y - 0.012, 0.068))
            * Affine3A::from_mat3(glam::Mat3::from_cols(Vec3::Y, Vec3::NEG_Z, Vec3::NEG_X))
            * at(-long + 0.011, -0.055, 0.0);
        debug_assert!(turn.is_finite());
        site.kit.build(one, down)?;
        debug_assert!(i < 5);
    }
    let strip = rounded(Vec3::new(0.5, 0.006, 0.03), 0.002).inside_out();
    debug_assert!(!strip.faces.is_empty());
    // A lamp in the hood.
    let lens = disc(0.035, 12).placed(Affine3A::from_rotation_x(std::f32::consts::PI));
    let lights = vec![at(-0.25, 1.7965, 0.27), at(0.25, 1.7965, 0.27)];
    let area = lens.area() * lights.len() as f32;
    site.glow(
        "stove light",
        (lens, lights, area),
        (Bands::of_heat(3_000.0), 500.0),
        place,
        place.transform_point3(Vec3::new(0.0, 1.78, 0.27)),
    )?;
    Ok(())
}

pub(super) fn hall(site: &mut Site, s: &Skins, _: &Gaps, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 300);
    let carpet = thick_sheet([12, 24], Vec2::new(1.2, 2.6), 0.008, |p| {
        Vec3::new((p.x - 0.5) * 1.2, 0.0085, -(p.y - 0.5) * 2.6)
    });
    site.kit
        .set(s.small_rug, carpet, turned(-1.15, 0.0, -2.75, 2.0))?;
    // A chest with a mirror, a lamp and a bowl for the keys.
    let (x, z) = (-2.19, -1.72);
    let mut chest = Assembly::new();
    chest.add(
        s.walnut,
        rounded_between(
            Vec3::new(-0.52, 0.14, -0.20),
            Vec3::new(0.52, 0.80, 0.18),
            0.003,
        ),
    );
    chest.add(
        s.walnut,
        rounded_between(
            Vec3::new(-0.55, 0.80, -0.205),
            Vec3::new(0.55, 0.826, 0.215),
            0.006,
        ),
    );
    for (i, y) in [0.255, 0.475, 0.69].into_iter().enumerate() {
        chest.include(
            panel_front(Vec2::new(1.0, [0.21, 0.21, 0.20][i]), s.walnut),
            at(0.0, y, 0.196),
        );
        for x in [-0.3, 0.3] {
            chest.add(s.brass, cup_handle().at(x, y, 0.1935));
        }
    }
    for (x, z) in [(0.48, 0.14), (-0.48, 0.14), (0.48, -0.16), (-0.48, -0.16)] {
        chest.add(s.walnut, tapered_leg(0.145, 0.05).at(x, 0.0, z));
    }
    site.kit.build(chest, turned(x, 0.0, z, 90.0))?;
    site.solid(
        Vec3::new(-2.4, 0.0, z - 0.55),
        Vec3::new(-1.97, 0.83, z + 0.55),
    );
    site.kit.build(
        framed(Vec2::new(0.62, 0.95), 0.06, s.brass, s.silver),
        turned(-2.4, 1.55, z, 90.0),
    )?;
    site.lamp(
        "hall lamp",
        shaded_lamp(0.52, s.copper, s.shade, s.brass),
        (globe(0.028), Bands::of_heat(2_700.0), 450.0),
        on(x, 0.826, z - 0.33, 0.0),
    )?;
    site.kit.set(
        s.copper,
        bowl(0.095, 0.045),
        on(x + 0.02, 0.826, z + 0.12, 0.0),
    )?;
    bouquet(site, s, on(x, 0.826, z + 0.38, 0.0), 7, s.rose, seed ^ 0x3a)?;
    // A bench below the window, and a stand for umbrellas.
    let mut bench = Assembly::new();
    bench.add(
        s.oak,
        rounded(Vec3::new(1.05, 0.036, 0.34), 0.006).at(0.0, 0.445, 0.0),
    );
    for (x, z) in [(0.46, 0.12), (-0.46, 0.12), (0.46, -0.12), (-0.46, -0.12)] {
        bench.add(s.oak, turned_leg(0.43, 0.045).at(x, 0.0, z));
    }
    bench.add(
        s.oak,
        rounded(Vec3::new(0.92, 0.06, 0.02), 0.002).at(0.0, 0.39, 0.12),
    );
    bench.add(
        s.oak,
        rounded(Vec3::new(0.92, 0.06, 0.02), 0.002).at(0.0, 0.39, -0.12),
    );
    bench.add(
        s.ochre,
        cushion(Vec3::new(0.40, 0.11, 0.40), 1.0, 7).at(-0.26, 0.522, 0.0),
    );
    site.kit.build(bench, turned(-2.20, 0.0, -3.2, 90.0))?;
    site.solid(Vec3::new(-2.4, 0.0, -3.75), Vec3::new(-2.02, 0.47, -2.65));
    let mut stand = Assembly::new();
    stand.add(
        s.brass,
        shell(
            &[
                Vec2::ZERO,
                Vec2::new(0.10, 0.0),
                Vec2::new(0.105, 0.01),
                Vec2::new(0.115, 0.52),
                Vec2::new(0.12, 0.53),
            ],
            0.002,
            36,
            0.6,
        ),
    );
    for (i, skin) in [s.wool, s.iron, s.leather].into_iter().enumerate() {
        let lean = Affine3A::from_rotation_y(i as f32 * 2.3)
            * leaning(Vec3::new(0.0, 0.01, 0.0), 0.0, 6.5);
        let body = [
            [0.0, 0.0],
            [0.006, 0.0],
            [0.007, 0.06],
            [0.030, 0.42],
            [0.026, 0.66],
            [0.010, 0.70],
            [0.007, 0.86],
            [0.0, 0.86],
        ]
        .map(Vec2::from);
        stand.add(skin, lathe(&body, 14, 0.9).placed(lean));
        let handle = curve(
            &[
                Vec3::new(0.0, 0.84, 0.0),
                Vec3::new(0.0, 0.92, 0.0),
                Vec3::new(0.035, 0.955, 0.0),
                Vec3::new(0.07, 0.91, 0.0),
            ],
            5,
        );
        stand.add(s.walnut, tube(&handle, |_| 0.010, 10).placed(lean));
    }
    site.kit.build(stand, at(-0.25, 0.0, -4.78))?;
    // Below the stairs: a low shelf with books and baskets. By the door: a tall clock.
    let (case, rooms) = bookcase(Vec3::new(1.15, 0.84, 0.32), 2, s.oak);
    let place = turned(2.4 - 0.162, 0.0, -2.62, -90.0);
    site.kit.build(case, place)?;
    for (j, (y, room)) in rooms.iter().enumerate() {
        let row = books_row(
            1.09,
            *room,
            0.26,
            0.9,
            seed ^ (0x90 + j as u32),
            s.books,
            s.paper,
        );
        site.kit.build(row, place * at(0.0, *y, 0.12))?;
    }
    site.kit
        .set(s.terracotta, vase(0.24), place * on(-0.36, 0.84, 0.0, 0.0))?;
    site.kit
        .set(s.copper, bowl(0.14, 0.09), place * on(0.25, 0.84, 0.0, 0.0))?;
    site.kit.build(
        long_clock(10.15, s.walnut, s.enamel, s.black, s.brass, s.pane),
        turned(-2.4, 0.0, -4.42, 90.0),
    )?;
    site.solid(Vec3::new(-2.4, 0.0, -4.7), Vec3::new(-2.1, 2.1, -4.14));
    // Pictures up the stairs.
    for (i, (y, z, skin, size)) in [
        (1.62, -0.72, s.hills, Vec2::new(0.9, 0.62)),
        (3.35, -3.3, s.lake, Vec2::new(0.7, 0.5)),
        (4.85, -2.35, s.flowers, Vec2::new(0.55, 0.7)),
    ]
    .into_iter()
    .enumerate()
    {
        site.kit.build(
            framed(
                size,
                0.045 + 0.01 * i as f32,
                if i == 1 { s.walnut } else { s.brass },
                skin,
            ),
            turned(2.4, y, z, -90.0),
        )?;
    }
    site.kit.build(
        framed(Vec2::new(1.3, 0.85), 0.05, s.walnut, s.sea),
        at(-0.02, 4.75, -0.15) * Affine3A::from_rotation_y(std::f32::consts::PI),
    )?;
    // The chandelier hangs from a beam below the skylight.
    let mut beam = Assembly::new();
    beam.add(
        s.trim,
        rounded(Vec3::new(2.02, 0.07, 0.07), 0.004).at(0.0, 6.06, -2.57),
    );
    site.kit.build(beam, Affine3A::IDENTITY)?;
    let bulbs = chandelier(8, 0.42, 1.9, s.brass, s.wax, s.wax);
    site.lamp(
        "chandelier",
        bulbs,
        (flame(), Bands::of_heat(2_500.0), 1_900.0),
        at(-0.55, 6.03, -2.57),
    )?;
    // Upstairs: a small table with a paper lantern on it, and a plant.
    site.kit.build(
        round_table(0.24, 0.62, s.walnut, s.brass),
        at(-2.08, UP, -0.86),
    )?;
    site.lamp(
        "gallery lamp",
        lantern(0.17, s.washi, s.iron),
        (globe(0.028), Bands::of_heat(2_700.0), 380.0),
        at(-2.08, UP + 0.62 + 0.166, -0.86),
    )?;
    site.solid(Vec3::new(-2.3, UP, -1.1), Vec3::new(-1.86, UP + 0.7, -0.62));
    site.kit.build(
        flowerpot(0.13, 0.22, s.terracotta, s.earth),
        at(0.55, UP, -0.40),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Fern, seed ^ 4),
        at(0.55, UP + 0.205, -0.40),
    )?;
    site.solid(Vec3::new(0.40, UP, -0.55), Vec3::new(0.70, UP + 0.6, -0.25));
    site.loose(
        "letter",
        {
            let mut all = Assembly::new();
            all.add(s.letter, page(Vec2::new(0.21, 0.15), 8));
            all
        },
        on(x + 0.06, 0.8265, z - 0.08, 74.0 + dice.about(10.0)),
        0.005,
        Vec3::new(0.21, 0.004, 0.15),
    )?;
    Ok(())
}

/// A cupboard with plates on its shelves, 1.4 m wide and 2.1 m high. Its back is at `z = 0`.
fn dresser(site: &mut Site, s: &Skins, place: Affine3A, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 210);
    let mut all = Assembly::new();
    all.add(
        s.oak,
        rounded_between(
            Vec3::new(-0.70, 0.08, 0.0),
            Vec3::new(0.70, 0.86, 0.42),
            0.003,
        ),
    );
    all.add(
        s.oak,
        rounded_between(
            Vec3::new(-0.72, 0.86, 0.0),
            Vec3::new(0.72, 0.89, 0.46),
            0.006,
        ),
    );
    for i in 0..3 {
        let x = -0.46 + 0.46 * i as f32;
        all.include(
            panel_front(Vec2::new(0.445, 0.17), s.oak),
            at(x, 0.755, 0.437),
        );
        all.add(s.brass, cup_handle().at(x, 0.755, 0.4345));
        all.include(
            panel_front(Vec2::new(0.445, 0.55), s.oak),
            at(x, 0.375, 0.437),
        );
        all.add(s.brass, knob(0.012).at(x + 0.17, 0.50, 0.437));
    }
    for (x, z) in [(0.65, 0.37), (-0.65, 0.37), (0.65, 0.05), (-0.65, 0.05)] {
        all.add(s.oak, tapered_leg(0.085, 0.05).at(x, 0.0, z));
    }
    site.kit.build(all, place)?;
    let (case, rooms) = bookcase(Vec3::new(1.36, 1.22, 0.26), 4, s.oak);
    let up = place * at(0.0, 0.8902, 0.132);
    site.kit.build(case, up)?;
    // Plates lean at the back, and cups and jugs stand before them.
    let mut dishes = Assembly::new();
    for (row, (y, _)) in rooms.iter().enumerate() {
        let count = [0, 6, 7, 5][row % 4];
        for i in 0..count {
            let x = -0.62 + 1.24 * (i as f32 + 0.5) / count as f32;
            let r = [0.12, 0.10, 0.085, 0.12][row % 4];
            // Its foot stands at the front, and its rim at the back.
            let lean = leaning(Vec3::new(x, y + 0.004, -0.045), 0.0, 77.0) * at(0.0, 0.0, -r);
            dishes.add(
                if (i + row) % 3 == 0 { s.cream } else { s.clay },
                plate(r).placed(lean),
            );
        }
    }
    for i in 0..6 {
        let place = on(
            -0.52 + 0.21 * i as f32,
            rooms[2].0,
            0.075,
            30.0 + dice.about(40.0),
        );
        dishes.add(s.cream, cup(0.036, 0.062).placed(place));
    }
    let y = rooms[0].0;
    dishes.add(s.clay, bowl(0.12, 0.09).placed(on(-0.42, y, 0.0, 0.0)));
    dishes.add(
        s.clay,
        bowl(0.10, 0.075).placed(on(-0.42, y + 0.02, 0.0, 0.0)),
    );
    dishes.add(s.blue, vase(0.20).placed(on(-0.10, y, 0.0, 0.0)));
    dishes.add(s.copper, bowl(0.11, 0.10).placed(on(0.20, y, 0.0, 0.0)));
    dishes.add(s.cream, vase(0.17).placed(on(0.48, y, 0.01, 0.0)));
    site.kit.build(dishes, up)?;
    let low = Vec3::from(place.translation) - Vec3::new(0.46, 0.0, 0.72);
    site.solid(low, low + Vec3::new(0.46, 2.1, 1.44));
    Ok(())
}
