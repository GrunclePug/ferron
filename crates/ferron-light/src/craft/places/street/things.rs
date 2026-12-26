//! What stands on the pavements and at the kerb, and hangs over the street.

use glam::{Affine3A, Quat, Vec2, Vec3};

use super::fronts::{bulkhead, case};
use super::ground::Road;
use super::{FACE, Front, KERB, ROAD, Site, Skins};
use crate::craft::Skin;
use crate::craft::car::{CarSkins, car};
use crate::craft::fittings::{WindowSkins, bar, door, wing};
use crate::craft::kit::{Assembly, at, turned};
use crate::craft::lamps::{Lamp, disc, globe, ring};
use crate::craft::noise::Dice;
use crate::craft::shapes::{
    bent, curve, extrude, lathe, pierced, round_rectangle, rounded, rounded_between, rounded_fine,
    shell, sweep, tube,
};
use crate::{Bands, LightError, Mesh};

type Done = Result<(), LightError>;

/// A lamp on a post whose top bends over the street like the staff of a shepherd, 5.4 m high.
fn crook(s: &Skins) -> Lamp {
    let mut body = Assembly::new();
    let post = curve(
        &[
            Vec2::new(0.19, 0.0),
            Vec2::new(0.19, 0.08),
            Vec2::new(0.15, 0.13),
            Vec2::new(0.135, 0.62),
            Vec2::new(0.16, 0.68),
            Vec2::new(0.11, 0.78),
            Vec2::new(0.075, 0.98),
            Vec2::new(0.085, 1.02),
            Vec2::new(0.062, 1.08),
            Vec2::new(0.050, 4.10),
            Vec2::new(0.072, 4.16),
            Vec2::new(0.046, 4.22),
        ],
        4,
    );
    let mut line = vec![Vec2::ZERO];
    line.extend(post);
    line.push(Vec2::new(0.0, 4.24));
    body.add(s.iron, lathe(&line, 24, 0.5));
    // Flutes around the foot.
    for i in 0..8 {
        let (sin, cos) = libm::sincosf(i as f32 * std::f32::consts::TAU / 8.0);
        body.add(
            s.iron,
            tube(
                &[
                    Vec3::new(0.146 * sin, 0.16, 0.146 * cos),
                    Vec3::new(0.134 * sin, 0.60, 0.134 * cos),
                ],
                |_| 0.012,
                8,
            ),
        );
    }
    let r = 0.62;
    let mut staff = vec![Vec3::new(0.0, 4.20, 0.0), Vec3::new(0.0, 4.55, 0.0)];
    for i in 0..=18 {
        let (sin, cos) = libm::sincosf(std::f32::consts::PI * 1.08 * i as f32 / 18.0);
        staff.push(Vec3::new(0.0, 4.78 + r * sin, r - r * cos));
    }
    body.add(s.iron, tube(&staff, |t| 0.040 - 0.016 * t, 16));
    // A curl between the staff and the post.
    let curl: Vec<Vec3> = (0..=34)
        .map(|i| {
            let t = i as f32 / 34.0;
            let (sin, cos) = libm::sincosf(-1.45 + 7.6 * t);
            let r = 0.225 * (1.0 - 0.78 * t);
            Vec3::new(0.0, 4.77 + r * sin, 0.31 + r * cos)
        })
        .collect();
    body.add(s.iron, tube(&curl, |t| 0.013 - 0.005 * t, 10));
    let end = staff[staff.len() - 1];
    let head = at(0.0, end.y, end.z);
    let shade = [
        [0.0, 0.03],
        [0.045, 0.02],
        [0.050, -0.06],
        [0.075, -0.09],
        [0.13, -0.13],
        [0.235, -0.27],
        [0.245, -0.285],
        [0.236, -0.287],
        [0.225, -0.272],
        [0.12, -0.145],
        [0.0, -0.125],
    ];
    let shade: Vec<Vec2> = shade.into_iter().rev().map(Vec2::from).collect();
    body.add(s.green_iron, lathe(&shade, 40, 0.6).placed(head));
    let glass: Vec<Vec2> = (0..=12)
        .map(|i| {
            let (sin, cos) = libm::sincosf(std::f32::consts::FRAC_PI_2 * i as f32 / 12.0);
            Vec2::new(0.195 * sin, -0.235 - 0.17 * cos)
        })
        .collect();
    body.add(s.frosted, lathe(&glass, 32, 0.9).placed(head));
    Lamp {
        body,
        lights: vec![head * at(0.0, -0.255, 0.0)],
    }
}

/// A box of iron and glass for a telephone, 2.4 m high and 0.9 m wide. Its door is towards `z`.
fn phone_box(site: &mut Site, s: &Skins, place: Affine3A) -> Done {
    let mut all = Assembly::new();
    let half = 0.45;
    let block =
        |a: [f32; 3], b: [f32; 3], edge: f32| rounded_between(Vec3::from(a), Vec3::from(b), edge);
    all.add(
        s.granite,
        block(
            [-half - 0.02, -0.03, -half - 0.02],
            [half + 0.02, 0.10, half + 0.02],
            0.008,
        ),
    );
    for (x, z) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let (x, z) = (x * (half - 0.05), z * (half - 0.05));
        all.add(
            s.red,
            block(
                [x - 0.05, 0.095, z - 0.05],
                [x + 0.05, 2.16, z + 0.05],
                0.010,
            ),
        );
    }
    // The roof: a field for the word on each side, and a dome with four bows.
    all.add(
        s.red,
        block(
            [-half - 0.004, 2.15, -half - 0.004],
            [half + 0.004, 2.40, half + 0.004],
            0.010,
        ),
    );
    all.add(
        s.red,
        block(
            [-half - 0.03, 2.395, -half - 0.03],
            [half + 0.03, 2.435, half + 0.03],
            0.012,
        ),
    );
    let dome = crate::craft::sculpt::sculpt(
        Vec3::new(-0.56, 2.30, -0.56),
        Vec3::new(0.56, 2.72, 0.56),
        0.026,
        |p| {
            use crate::craft::sculpt::{block, both, melt};
            let q = p - Vec3::new(0.0, 2.42, 0.0);
            let bow = |a: f32, b: f32| {
                let ball = Vec2::new(a, q.y + 0.55).length() - 0.755;
                both(ball, b.abs() - 0.435, 0.01)
            };
            let dome = melt(bow(q.x, q.z), bow(q.z, q.x), 0.01);
            let flat = block(q, Vec3::new(0.435, 0.24, 0.435), 0.02);
            both(both(dome, flat, 0.012), -q.y - 0.0, 0.004)
        },
    );
    all.add(s.red, dome);
    // Three sides of glass; the fourth is the door.
    let bars = |all: &mut Assembly, place: Affine3A, wide: f32, low: f32, high: f32| {
        let mut one = |mesh: Mesh| {
            all.add(s.red, mesh.placed(place));
        };
        let rail = |x0: f32, x1: f32, y0: f32, y1: f32, deep: f32| {
            rounded_between(
                Vec3::new(x0, y0, -deep / 2.0),
                Vec3::new(x1, y1, deep / 2.0),
                0.004,
            )
        };
        let w = wide / 2.0;
        one(rail(-w, w, low, low + 0.24, 0.032));
        one(rail(-w, w, high - 0.06, high, 0.032));
        one(rail(-w + 0.0006, -w + 0.05, low + 0.23, high - 0.05, 0.031));
        one(rail(w - 0.05, w - 0.0006, low + 0.23, high - 0.05, 0.031));
        for x in [-w + 0.17, w - 0.17] {
            one(rail(x - 0.007, x + 0.007, low + 0.23, high - 0.05, 0.022));
        }
        for i in 1..8 {
            let y = low + 0.24 + (high - low - 0.30) * i as f32 / 8.0;
            one(rail(-w + 0.045, w - 0.045, y - 0.007, y + 0.007, 0.021));
        }
        let size = Vec2::new(wide - 0.092, high - low - 0.292);
        all.add(
            s.pane,
            Mesh::wall(size, 1.0)
                .at(0.0, (low + 0.24 + high - 0.06) / 2.0, 0.0)
                .placed(place),
        );
    };
    let side = half - 0.05;
    for (i, turn) in [90.0_f32, 180.0, 270.0].into_iter().enumerate() {
        let less = 0.0008 * i as f32;
        bars(
            &mut all,
            turned(0.0, 0.0, 0.0, turn) * at(0.0, 0.0, side),
            0.802,
            0.100 + less,
            2.152 - less,
        );
    }
    // The telephone on its board, with a shelf and a cord.
    all.add(
        s.black,
        block(
            [-0.26, 0.92, -side + 0.018],
            [0.26, 1.78, -side + 0.032],
            0.004,
        ),
    );
    all.add(
        s.black,
        block(
            [-0.16, 1.12, -side + 0.03],
            [0.16, 1.62, -side + 0.13],
            0.012,
        ),
    );
    all.add(
        s.chrome,
        block(
            [-0.12, 1.18, -side + 0.12],
            [0.12, 1.24, -side + 0.137],
            0.004,
        ),
    );
    let dial =
        at(0.03, 1.42, -side + 0.131) * Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    all.add(s.chrome, crate::craft::furniture::plate(0.065).placed(dial));
    all.add(
        s.black,
        ring(0.046, 0.007, 28, 8).placed(dial * at(0.0, 0.012, 0.0)),
    );
    let hand = [
        Vec3::new(-0.115, 1.58, -side + 0.175),
        Vec3::new(-0.120, 1.54, -side + 0.205),
        Vec3::new(-0.120, 1.44, -side + 0.212),
        Vec3::new(-0.120, 1.34, -side + 0.205),
        Vec3::new(-0.115, 1.30, -side + 0.175),
    ];
    all.add(
        s.black,
        tube(
            &curve(&hand, 5),
            |t| 0.014 + 0.013 * libm::powf((2.0 * t - 1.0).abs(), 6.0),
            14,
        ),
    );
    let cord: Vec<Vec3> = (0..=60)
        .map(|i| {
            let t = i as f32 / 60.0;
            let (sin, cos) = libm::sincosf(t * 70.0);
            Vec3::new(
                -0.115 + 0.08 * t + 0.008 * sin,
                1.29 - 0.62 * libm::sinf(std::f32::consts::PI * t) * (1.0 - 0.45 * t) + 0.02 * t,
                -side + 0.165 - 0.05 * t + 0.008 * cos,
            )
        })
        .collect();
    all.add(s.black, tube(&cord, |_| 0.003, 5));
    all.add(
        s.steel,
        block(
            [-0.30, 0.885, -side + 0.02],
            [0.30, 0.905, -side + 0.26],
            0.004,
        ),
    );
    all.add(
        s.concrete,
        block([-side, 0.092, -side], [side, 0.112, side], 0.003),
    );
    all.add(
        s.white,
        block(
            [-side - 0.01, 2.13, -side - 0.01],
            [side + 0.01, 2.149, side + 0.01],
            0.003,
        ),
    );
    let word: Vec<Mesh> = [0.0_f32, 90.0, 180.0, 270.0]
        .iter()
        .map(|turn| {
            let (wide, lines) = crate::craft::letters::words("TELEPHONE", 0.26);
            let high = 0.082;
            let lines: Vec<Vec<Vec2>> = lines
                .into_iter()
                .map(|line| {
                    line.into_iter()
                        .map(|p| p * high - Vec2::new(wide * high / 2.0, 0.0))
                        .collect()
                })
                .collect();
            crate::craft::lamps::neon_lines(&lines, 0.0052)
                .placed(turned(0.0, 0.0, 0.0, *turn) * at(0.0, 2.235, half + 0.0225))
        })
        .collect();
    all.add(s.black, Mesh::joined(word));
    site.kit.build(all, place)?;
    // The fields behind the words shine.
    for (i, turn) in [0.0_f32, 90.0, 180.0, 270.0].into_iter().enumerate() {
        let mesh = rounded(Vec3::new(0.66, 0.145, 0.018), 0.004);
        let field = place * turned(0.0, 0.0, 0.0, turn) * at(0.0, 2.276, half + 0.010);
        let area = mesh.area();
        site.glow(
            &format!("telephone word {}", i + 1),
            (mesh, vec![Affine3A::IDENTITY], area),
            (Bands::of_heat(3_600.0), 26.0),
            field,
            Vec3::from(field.translation),
        )?;
    }
    let lamp = disc(0.075, 24);
    let area = lamp.area() / 2.0;
    let down = place * at(0.0, 2.126, 0.0) * Affine3A::from_rotation_x(std::f32::consts::PI);
    site.glow(
        "telephone light",
        (lamp, vec![Affine3A::IDENTITY], area),
        (Bands::of_heat(3_400.0), 480.0),
        down,
        Vec3::from(down.translation),
    )?;
    let mut leaf = Assembly::new();
    bars(&mut leaf, at(0.4, -0.10, 0.0), 0.796, 0.104, 2.146);
    leaf.add(
        s.chrome,
        tube(
            &bent(
                &[
                    Vec3::new(0.765, 0.98, 0.012),
                    Vec3::new(0.765, 0.98, 0.055),
                    Vec3::new(0.765, 1.14, 0.055),
                    Vec3::new(0.765, 1.14, 0.012),
                ],
                0.015,
                4,
            ),
            |_| 0.008,
            10,
        ),
    );
    site.hinged(
        ("telephone door", super::super::Kind::Door),
        leaf,
        None,
        place * at(-0.4, 0.10, side),
        (0.0, -88.0),
        Some(Vec3::new(0.8, 2.0, 0.05)),
    )?;
    for turn in [90.0_f32, 180.0, 270.0] {
        let wall = place * turned(0.0, 0.0, 0.0, turn) * at(0.0, 1.2, side);
        let (a, b) = (
            wall.transform_point3(Vec3::new(-0.45, -1.2, -0.05)),
            wall.transform_point3(Vec3::new(0.45, 1.2, 0.05)),
        );
        site.solid(a.min(b), a.max(b));
    }
    Ok(())
}

/// Where one waits for the bus: a roof and walls of glass, a bench, and a picture that shines. Its open
/// side is towards `z`, and the origin is in the middle of the ground.
fn bus_stop(site: &mut Site, s: &Skins, place: Affine3A) -> Done {
    let mut all = Assembly::new();
    let (w, d, h) = (1.85, 0.68, 2.36);
    for x in [-w, 0.0, w] {
        all.add(
            s.steel,
            rounded_between(
                Vec3::new(x - 0.03, -0.02, -d - 0.03),
                Vec3::new(x + 0.03, h, -d + 0.03),
                0.004,
            ),
        );
        all.add(
            s.steel,
            rounded_between(
                Vec3::new(x - 0.028, h - 0.002, -d - 0.05),
                Vec3::new(x + 0.028, h + 0.07, d + 0.14),
                0.004,
            ),
        );
    }
    for z in [-d - 0.02, d + 0.10] {
        all.add(
            s.steel,
            rounded_between(
                Vec3::new(-w - 0.10, h + 0.066, z - 0.03),
                Vec3::new(w + 0.10, h + 0.10, z + 0.03),
                0.004,
            ),
        );
    }
    // Panes of real thickness: 10 mm.
    let pane = |size: Vec3| rounded(size, 0.0012);
    all.add(
        s.glass,
        pane(Vec3::new(2.0 * w + 0.36, 0.012, 2.0 * d + 0.36)).at(0.0, h + 0.1072, 0.03),
    );
    for side in [-1.0_f32, 1.0] {
        all.add(
            s.glass,
            pane(Vec3::new(w - 0.09, 1.88, 0.010)).at(side * w / 2.0, 1.20, -d),
        );
        for y in [0.42, 1.98] {
            for x in [side * 0.06, side * (w - 0.06)] {
                all.add(
                    s.chrome,
                    lathe(
                        &[[0.0, -0.022], [0.020, -0.022], [0.020, 0.022], [0.0, 0.022]]
                            .map(Vec2::from),
                        20,
                        0.4,
                    )
                    .placed(at(x, y, -d) * Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                );
            }
        }
    }
    all.add(
        s.glass,
        pane(Vec3::new(0.010, 1.88, 1.10)).at(-w, 1.20, 0.02),
    );
    all.add(
        s.steel,
        rounded_between(
            Vec3::new(-w - 0.03, -0.02, d - 0.08),
            Vec3::new(-w + 0.03, h, d - 0.02),
            0.004,
        ),
    );
    // The bench.
    for i in 0..4 {
        all.add(
            s.oak,
            rounded(Vec3::new(1.9, 0.028, 0.082), 0.007).at(
                -0.55,
                0.45,
                -d + 0.13 + 0.092 * i as f32,
            ),
        );
    }
    for x in [-1.3, 0.2] {
        all.add(
            s.steel,
            rounded_between(
                Vec3::new(x - 0.02, -0.02, -d + 0.24),
                Vec3::new(x + 0.02, 0.4365, -d + 0.30),
                0.004,
            ),
        );
        all.add(
            s.steel,
            rounded_between(
                Vec3::new(x - 0.021, 0.40, -d + 0.08),
                Vec3::new(x + 0.021, 0.436, -d + 0.46),
                0.004,
            ),
        );
    }
    // The end wall is a box with a picture on both sides.
    all.add(
        s.steel,
        rounded_between(
            Vec3::new(w - 0.045, -0.03, -0.72),
            Vec3::new(w + 0.045, 2.12, 0.62),
            0.012,
        ),
    );
    // A pole with the sign and the times.
    let pole = Vec3::new(w + 0.75, 0.0, d + 0.05);
    all.add(
        s.steel,
        tube(
            &[pole - Vec3::Y * 0.05, pole + Vec3::Y * 2.95],
            |_| 0.030,
            14,
        ),
    );
    let flag = [[0.0, 0.0], [0.42, 0.0], [0.42, 0.42], [0.0, 0.42]].map(Vec2::from);
    all.add(
        s.blue,
        extrude(&flag, 0.024, 0.2).placed(at(pole.x + 0.02, 2.48, pole.z)),
    );
    let (wide, mesh) = crate::craft::lamps::neon("BUS", 0.15);
    for turn in [0.0, 180.0] {
        all.add(
            s.ivory,
            mesh.clone().placed(
                at(pole.x + 0.23, 2.62, pole.z)
                    * turned(0.0, 0.0, 0.0, turn)
                    * at(-wide / 2.0, 0.0, 0.011),
            ),
        );
    }
    all.add(
        s.print,
        crate::craft::furniture::block_with_picture(Vec2::new(0.30, 0.42), 0.02).at(
            pole.x,
            1.52,
            pole.z + 0.040,
        ),
    );
    site.kit.build(all, place)?;
    for (i, side) in [-1.0_f32, 1.0].into_iter().enumerate() {
        case(
            site,
            s,
            &format!("bus stop picture {}", i + 1),
            s.posters_lit[2 + i],
            place * turned(w + side * 0.043, 0.32, -0.05, side * 90.0),
        )?;
    }
    let strip = rounded(Vec3::new(2.4, 0.022, 0.045), 0.005);
    let area = strip.area();
    let up = place * at(-0.3, h + 0.052, -d + 0.05);
    site.glow(
        "bus stop light",
        (strip, vec![Affine3A::IDENTITY], area),
        (Bands::of_heat(4_000.0), 900.0),
        up,
        Vec3::from(up.translation),
    )?;
    for (a, b) in [
        (Vec3::new(-w, 0.0, -d - 0.05), Vec3::new(w, 2.2, -d + 0.05)),
        (
            Vec3::new(w - 0.12, 0.0, -0.75),
            Vec3::new(w + 0.12, 2.2, 0.65),
        ),
        (
            Vec3::new(-w - 0.05, 0.0, -0.55),
            Vec3::new(-w + 0.05, 2.2, 0.65),
        ),
        (Vec3::new(-1.5, 0.0, -d), Vec3::new(0.4, 0.47, -0.2)),
    ] {
        let (a, b) = (place.transform_point3(a), place.transform_point3(b));
        site.solid(a.min(b), a.max(b));
    }
    Ok(())
}

/// Lights for cars and people at a crossing: red above, green below.
fn signal(site: &mut Site, s: &Skins, name: &str, place: Affine3A, red: bool) -> Done {
    let mut all = Assembly::new();
    let post = [
        [0.0, -0.05],
        [0.10, -0.05],
        [0.10, 0.05],
        [0.055, 0.09],
        [0.055, 3.3],
        [0.0, 3.32],
    ];
    all.add(s.green_iron, lathe(&post.map(Vec2::from), 24, 0.4));
    let head = at(0.0, 2.45, 0.13);
    all.add(
        s.black,
        rounded_fine(Vec3::new(0.29, 0.92, 0.17), 0.03, 3).placed(head),
    );
    all.add(
        s.black,
        rounded(Vec3::new(0.52, 1.14, 0.012), 0.004).placed(head * at(0.0, 0.0, -0.04)),
    );
    let mut lens = vec![];
    for i in 0..3 {
        let here = head * at(0.0, 0.29 - 0.29 * i as f32, 0.085);
        // A hood over each.
        let hood = crate::craft::shapes::thick_sheet([20, 3], Vec2::new(0.4, 0.16), 0.003, |p| {
            let (sin, cos) = libm::sincosf(-0.35 + (std::f32::consts::PI + 0.70) * p.x);
            let out = 0.19 * p.y * (0.45 + 0.55 * (sin * 0.5 + 0.5));
            Vec3::new(0.115 * cos, 0.115 * sin, out - 0.004)
        });
        all.add(s.black, hood.placed(here));
        lens.push(here);
    }
    let glass: Vec<Vec2> = (0..=6)
        .rev()
        .map(|i| {
            let r = 0.100 * i as f32 / 6.0;
            Vec2::new(r, 0.022 - 1.7 * r * r)
        })
        .collect();
    let out = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let on = if red { 0 } else { 2 };
    for (i, here) in lens.iter().enumerate() {
        let skin = [s.red_glass, s.amber_pane, s.green_pane][i];
        if i != on {
            all.add(skin, lathe(&glass, 32, 0.9).placed(*here * out));
        }
    }
    site.kit.build(all, place)?;
    let mut line = vec![Vec2::ZERO, Vec2::new(0.100, 0.0)];
    line.extend(glass.iter().skip(1));
    let shape = lathe(&line, 32, 0.5);
    let area = shape.area() * 0.55;
    let colour = if red {
        [1.0, 0.04, 0.02]
    } else {
        [0.02, 1.0, 0.45]
    };
    let here = place * lens[on] * out;
    site.glow(
        name,
        (shape, vec![Affine3A::IDENTITY], area),
        (Bands::of_lit_colour(colour), 8.0),
        here,
        Vec3::from(here.translation),
    )?;
    let p = Vec3::from(place.translation);
    site.solid(
        p - Vec3::new(0.08, 0.1, 0.08),
        p + Vec3::new(0.08, 3.0, 0.08),
    );
    Ok(())
}

/// A bin of bars, half full.
fn bin(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let foot = [[0.0, 0.0], [0.21, 0.0], [0.21, 0.03], [0.0, 0.03]];
    all.add(s.green_iron, lathe(&foot.map(Vec2::from), 28, 0.4));
    for i in 0..22 {
        let (sin, cos) = libm::sincosf(i as f32 * std::f32::consts::TAU / 22.0);
        let p = |r: f32, y: f32| Vec3::new(r * sin, y, r * cos);
        all.add(
            s.green_iron,
            tube(
                &curve(
                    &[
                        p(0.20, 0.02),
                        p(0.215, 0.40),
                        p(0.235, 0.74),
                        p(0.275, 0.82),
                    ],
                    4,
                ),
                |_| 0.008,
                6,
            ),
        );
    }
    all.add(s.green_iron, ring(0.270, 0.013, 36, 8).at(0.0, 0.815, 0.0));
    all.add(s.green_iron, ring(0.216, 0.008, 36, 8).at(0.0, 0.40, 0.0));
    all.add(
        s.zinc,
        shell(
            &[Vec2::ZERO, Vec2::new(0.180, 0.0), Vec2::new(0.205, 0.68)],
            0.002,
            32,
            0.4,
        )
        .at(0.0, 0.032, 0.0),
    );
    for i in 0..5 {
        all.add(
            [s.paper, s.print, s.letter][i % 3],
            crate::craft::shapes::cushion(Vec3::new(0.16, 0.11, 0.14), 0.9, 31 + i as u32).placed(
                turned(
                    0.075 * libm::cosf(i as f32 * 1.9),
                    0.60 + 0.035 * i as f32,
                    0.075 * libm::sinf(i as f32 * 1.9),
                    70.0 * i as f32,
                ) * Affine3A::from_rotation_x(0.4 * i as f32),
            ),
        );
    }
    all
}

/// A hydrant, 75 cm high.
fn hydrant(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let line = curve(
        &[
            Vec2::new(0.155, 0.0),
            Vec2::new(0.155, 0.04),
            Vec2::new(0.105, 0.06),
            Vec2::new(0.095, 0.10),
            Vec2::new(0.095, 0.48),
            Vec2::new(0.125, 0.50),
            Vec2::new(0.125, 0.54),
            Vec2::new(0.105, 0.56),
            Vec2::new(0.090, 0.64),
            Vec2::new(0.045, 0.70),
            Vec2::new(0.026, 0.71),
            Vec2::new(0.026, 0.75),
        ],
        3,
    );
    let mut whole = vec![Vec2::ZERO];
    whole.extend(line);
    whole.push(Vec2::new(0.0, 0.752));
    all.add(s.red, lathe(&whole, 32, 0.5));
    let nut = [
        [0.0, 0.0],
        [0.050, 0.0],
        [0.050, 0.10],
        [0.062, 0.105],
        [0.062, 0.145],
        [0.020, 0.155],
        [0.020, 0.185],
        [0.0, 0.186],
    ];
    for (turn, size) in [(0.0, 1.25), (90.0, 1.0), (-90.0, 1.0)] {
        all.add(
            s.red,
            lathe(&nut.map(Vec2::from), 20, 0.4).placed(
                turned(0.0, 0.40, 0.0, turn)
                    * Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2)
                    * Affine3A::from_scale(Vec3::new(size, 1.0, size)),
            ),
        );
    }
    all
}

/// A box for letters on a foot.
fn mailbox(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let top = 1.18;
    let mut outline = vec![
        Vec2::new(-0.24, 0.24),
        Vec2::new(0.24, 0.24),
        Vec2::new(0.24, top - 0.24),
    ];
    outline.extend((1..12).map(|i| {
        let (sin, cos) = libm::sincosf(std::f32::consts::PI * i as f32 / 12.0);
        Vec2::new(0.24 * cos, top - 0.24 + 0.24 * sin)
    }));
    outline.push(Vec2::new(-0.24, top - 0.24));
    all.add(s.blue, extrude(&outline, 0.50, 0.3).turned_by(90.0));
    for (x, z) in [(-0.2, -0.19), (0.2, -0.19), (-0.2, 0.19), (0.2, 0.19)] {
        all.add(
            s.blue,
            rounded_between(
                Vec3::new(x - 0.025, -0.01, z - 0.025),
                Vec3::new(x + 0.025, 0.26, z + 0.025),
                0.004,
            ),
        );
    }
    all.add(
        s.blue,
        rounded(Vec3::new(0.42, 0.13, 0.03), 0.008)
            .placed(at(0.0, 0.97, 0.235) * Affine3A::from_rotation_x(-0.12)),
    );
    all.add(
        s.chrome,
        rounded(Vec3::new(0.24, 0.016, 0.018), 0.005).at(0.0, 0.955, 0.262),
    );
    all.add(
        s.ivory,
        crate::craft::furniture::block_with_picture(Vec2::new(0.20, 0.13), 0.006)
            .at(0.0, 0.74, 0.2425),
    );
    all
}

/// A bicycle that stands along `x`, 1.75 m long.
fn bicycle(s: &Skins, paint: Skin) -> Assembly {
    let mut all = Assembly::new();
    let r = 0.335;
    let side = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let (back, front) = (Vec3::new(-0.52, r, 0.0), Vec3::new(0.54, r, 0.0));
    for hub in [back, front] {
        let here = Affine3A::from_translation(hub);
        all.add(s.rubber, ring(r - 0.016, 0.016, 56, 10).placed(here * side));
        all.add(s.chrome, ring(r - 0.037, 0.009, 56, 8).placed(here * side));
        all.add(
            s.chrome,
            tube(
                &[hub - Vec3::Z * 0.055, hub + Vec3::Z * 0.055],
                |_| 0.014,
                12,
            ),
        );
        for i in 0..28 {
            let (sin, cos) = libm::sincosf(i as f32 * std::f32::consts::TAU / 28.0);
            let (s2, c2) = libm::sincosf(
                (i as f32 + if i % 4 < 2 { 3.0 } else { -3.0 }) * std::f32::consts::TAU / 28.0,
            );
            let z = if i % 2 == 0 { 0.030 } else { -0.030 };
            all.add(
                s.chrome,
                tube(
                    &[
                        hub + Vec3::new(0.018 * c2, 0.018 * s2, z),
                        hub + Vec3::new((r - 0.036) * cos, (r - 0.036) * sin, 0.0),
                    ],
                    |_| 0.0011,
                    4,
                ),
            );
        }
        // Guards against the wet.
        let guard: Vec<Vec3> = (0..=20)
            .map(|i| {
                let t = (20.0 + 165.0 * i as f32 / 20.0_f32).to_radians();
                let (sin, cos) = libm::sincosf(t);
                hub + Vec3::new(cos, sin, 0.0) * (r + 0.024)
            })
            .collect();
        all.add(
            paint,
            sweep(
                &guard,
                &round_rectangle(Vec2::new(0.048, 0.004), 0.0015, 2),
                Vec3::Z,
                0.6,
            ),
        );
    }
    let crank = Vec3::new(-0.08, 0.285, 0.0);
    let seat = Vec3::new(-0.24, 0.79, 0.0);
    let (head, neck) = (Vec3::new(0.36, 0.82, 0.0), Vec3::new(0.395, 0.68, 0.0));
    for (a, b, r) in [
        (crank, seat, 0.015),
        (crank, neck, 0.016),
        (seat - Vec3::Y * 0.05, head - Vec3::Y * 0.02, 0.014),
        (head + Vec3::Y * 0.03, neck - Vec3::Y * 0.02, 0.019),
    ] {
        all.add(paint, tube(&[a, b], |_| r, 12));
    }
    for z in [-0.045_f32, 0.045] {
        let out = Vec3::Z * z;
        all.add(paint, tube(&[crank + out * 0.5, back + out], |_| 0.009, 10));
        all.add(
            paint,
            tube(
                &[seat - Vec3::Y * 0.06 + out * 0.4, back + out],
                |_| 0.008,
                10,
            ),
        );
        all.add(
            paint,
            tube(
                &curve(
                    &[
                        neck + out * 0.9 - Vec3::Y * 0.03,
                        neck.lerp(front, 0.55) + out,
                        front + out,
                    ],
                    5,
                ),
                |t| 0.012 - 0.004 * t,
                10,
            ),
        );
        // The bar, with grips.
        let bow = curve(
            &[
                Vec3::new(0.335, 0.955, 0.0),
                Vec3::new(0.350, 0.985, z * 2.2),
                Vec3::new(0.300, 1.005, z * 5.0),
                Vec3::new(0.150, 0.985, z * 6.4),
            ],
            5,
        );
        all.add(s.chrome, tube(&bow, |_| 0.011, 12));
        let last = bow[bow.len() - 1];
        all.add(
            s.black,
            tube(
                &[
                    last + Vec3::X * 0.10 + Vec3::Y * 0.0095,
                    last - Vec3::X * 0.015,
                ],
                |_| 0.0155,
                12,
            ),
        );
        let pedal = crank + Vec3::new(z * 2.6, -z.signum() * 0.12, z * 2.2);
        all.add(s.chrome, tube(&[crank + out * 1.3, pedal], |_| 0.008, 8));
        all.add(
            s.black,
            rounded(Vec3::new(0.085, 0.022, 0.075), 0.006).at(pedal.x, pedal.y, pedal.z + z),
        );
    }
    all.add(
        s.chrome,
        tube(&[head, Vec3::new(0.335, 0.955, 0.0)], |_| 0.012, 12),
    );
    all.add(
        s.chrome,
        tube(
            &[seat - Vec3::Y * 0.02, seat + Vec3::new(-0.03, 0.09, 0.0)],
            |_| 0.012,
            12,
        ),
    );
    all.add(
        s.leather,
        crate::craft::sculpt::sculpt(
            Vec3::new(-0.47, 0.82, -0.14),
            Vec3::new(-0.06, 1.0, 0.14),
            0.012,
            |p| {
                use crate::craft::sculpt::{egg, melt};
                let back = egg(
                    p - Vec3::new(-0.34, 0.905, 0.0),
                    Vec3::new(0.10, 0.045, 0.105),
                );
                let nose = egg(
                    p - Vec3::new(-0.21, 0.905, 0.0),
                    Vec3::new(0.13, 0.032, 0.030),
                );
                melt(back, nose, 0.05)
            },
        ),
    );
    all.add(
        s.chrome,
        crate::craft::furniture::plate(0.085).placed(at(crank.x, crank.y, 0.045) * side),
    );
    // A lamp and a basket.
    all.add(
        s.chrome,
        lathe(
            &[
                [0.0, -0.05],
                [0.02, -0.045],
                [0.038, -0.01],
                [0.040, 0.02],
                [0.0, 0.026],
            ]
            .map(Vec2::from),
            24,
            0.6,
        )
        .placed(at(0.445, 0.84, 0.0) * Affine3A::from_rotation_z(-std::f32::consts::FRAC_PI_2)),
    );
    all
}

/// A pipe for the rain at a front, from the cornice to the ground.
fn pipe(s: &Skins, high: f32) -> Assembly {
    let mut all = Assembly::new();
    let path = bent(
        &[
            Vec3::new(0.0, high, 0.10),
            Vec3::new(0.0, 0.16, 0.10),
            Vec3::new(0.0, 0.07, 0.24),
        ],
        0.08,
        5,
    );
    all.add(s.zinc, tube(&path, |_| 0.048, 16));
    let mut y = 1.1;
    while y < high {
        all.add(s.zinc, ring(0.049, 0.007, 20, 6).at(0.0, y, 0.10));
        all.add(
            s.zinc,
            rounded(Vec3::new(0.024, 0.024, 0.07), 0.003).at(0.0, y, 0.020),
        );
        y += 1.95;
    }
    all
}

/// A box that cools a room, in a window or on a bracket.
fn cooler(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let size = Vec3::new(0.66, 0.42, 0.46);
    all.add(
        s.ivory,
        rounded(size, 0.012).at(0.0, size.y / 2.0, size.z / 2.0),
    );
    for i in 0..13 {
        all.add(
            s.zinc,
            rounded(Vec3::new(0.56, 0.010, 0.02), 0.003).at(0.0, 0.055 + 0.026 * i as f32, size.z),
        );
    }
    for x in [-0.25, 0.25] {
        all.add(
            s.iron,
            bar(
                Vec3::new(x, -0.012, -0.02),
                Vec3::new(x, -0.012, size.z - 0.03),
                0.025,
                0.025,
                0.003,
            ),
        );
        all.add(
            s.iron,
            tube(
                &[Vec3::new(x, -0.30, 0.0), Vec3::new(x, -0.02, size.z - 0.06)],
                |_| 0.009,
                8,
            ),
        );
    }
    all
}

/// A wire that hangs between two points.
fn wire(from: Vec3, to: Vec3, sag: f32, thick: f32) -> Mesh {
    let path: Vec<Vec3> = (0..=18)
        .map(|i| {
            let t = i as f32 / 18.0;
            from.lerp(to, t) - Vec3::Y * (4.0 * sag * t * (1.0 - t))
        })
        .collect();
    tube(&path, |_| thick, 6)
}

/// A front with a shutter of steel that is down, and a door beside it.
pub(super) fn garage(site: &mut Site, s: &Skins, f: &Front, ground: f32) -> Done {
    let mut all = Assembly::new();
    let wide = f.wide;
    let (g0, g1, high) = (0.7, wide - 2.2, 3.0);
    let (d0, d1) = (wide - 1.62, wide - 0.62);
    all.add(
        s.dark_brick,
        pierced(
            Vec2::new(wide - 0.004, ground),
            0.36,
            &[
                crate::craft::shapes::Hole::flat(g0, 0.02, g1 - g0, high),
                crate::craft::shapes::Hole::flat(d0, 0.02, d1 - d0, 2.3),
            ],
        )
        .at(0.002, -0.02, -0.18),
    );
    let slat: Vec<Vec2> = (0..=8)
        .map(|i| {
            let t = i as f32 / 8.0;
            Vec2::new(0.016 * libm::sinf(std::f32::consts::PI * t), 0.094 * t)
        })
        .chain([Vec2::new(-0.004, 0.094), Vec2::new(-0.004, 0.0)])
        .collect();
    let one = sweep(
        &[
            Vec3::new(g0 - 0.01, 0.0, 0.0),
            Vec3::new(g1 + 0.01, 0.0, 0.0),
        ],
        &slat,
        Vec3::Y,
        0.5,
    );
    all.copies(
        s.shutter,
        one,
        (0..32)
            .map(|i| at(0.0, 0.012 + 0.0945 * i as f32, -0.20))
            .collect(),
    );
    all.add(
        s.iron,
        rounded_between(
            Vec3::new(g0 - 0.005, high - 0.13, -0.19),
            Vec3::new(g1 + 0.005, high + 0.03, 0.03),
            0.006,
        ),
    );
    all.include(
        door(
            Vec2::new(d1 - d0 - 0.01, 2.28),
            &[0.42, 0.75, 1.0],
            s.red_paint,
            s.brass,
        ),
        at(d0 + 0.005, 0.006, -0.16),
    );
    let (long, mesh) = crate::craft::lamps::neon("GARAGE", 0.26);
    all.add(s.ivory, mesh.at((g0 + g1 - long) / 2.0, 3.30, 0.005));
    for (x, which) in [(0.36, 0), (wide - 1.93, 2)] {
        all.include(
            {
                let mut one = Assembly::new();
                one.add(
                    s.posters[which],
                    crate::craft::furniture::block_with_picture(Vec2::new(0.42, 0.61), 0.003),
                );
                one
            },
            at(x, 1.55, 0.0025),
        );
    }
    site.kit.build(all, f.place)?;
    f.solid(site, Vec3::new(0.0, 0.0, -0.4), Vec3::new(wide, 4.0, 0.0));
    site.lamp(
        "garage lamp",
        bulkhead(s),
        (globe(0.045), Bands::of_heat(2_700.0), 700.0),
        f.place * at((d0 + d1) / 2.0, 2.72, 0.002),
    )
}

/// The door of a house where people live, with steps and names.
pub(super) fn home(site: &mut Site, s: &Skins, f: &Front, ground: f32) -> Done {
    let wide = f.wide;
    let middle = wide / 2.0;
    let (d0, d1) = (middle - 0.56, middle + 0.56);
    let mut all = Assembly::new();
    all.add(
        s.stone,
        pierced(
            Vec2::new(wide - 0.004, ground),
            0.36,
            &[
                crate::craft::shapes::Hole::arched(
                    d0,
                    0.02,
                    d1 - d0,
                    2.95,
                    crate::craft::shapes::Arch::Round,
                ),
                crate::craft::shapes::Hole::flat(0.75, 1.15, 0.86, 1.65),
                crate::craft::shapes::Hole::flat(wide - 1.61, 1.15, 0.86, 1.65),
            ],
        )
        .at(0.002, -0.02, -0.18),
    );
    // Joints between large stones.
    for i in 1..8 {
        all.add(
            s.stone,
            rounded_between(
                Vec3::new(0.003, -0.01 + 0.48 * i as f32, -0.1),
                Vec3::new(d0 - 0.22, 0.02 + 0.48 * i as f32, 0.018),
                0.006,
            ),
        );
        all.add(
            s.stone,
            rounded_between(
                Vec3::new(d1 + 0.22, -0.01 + 0.48 * i as f32, -0.1),
                Vec3::new(wide - 0.003, 0.02 + 0.48 * i as f32, 0.018),
                0.006,
            ),
        );
    }
    for i in 0..2 {
        all.add(
            s.stone,
            rounded_between(
                Vec3::new(
                    d0 - 0.30 + 0.14 * i as f32,
                    -0.05 + 0.1 * i as f32,
                    -0.30 + 0.01 * i as f32,
                ),
                Vec3::new(
                    d1 + 0.30 - 0.14 * i as f32,
                    0.13 + 0.13 * i as f32,
                    0.62 - 0.30 * i as f32,
                ),
                0.012,
            ),
        );
    }
    all.include(
        door(Vec2::new(1.10, 2.12), &[0.40, 0.72, 1.0], s.green, s.brass),
        at(d0 + 0.01, 0.268, -0.20),
    );
    all.add(
        s.green,
        rounded_between(
            Vec3::new(d0 - 0.01, 2.385, -0.24),
            Vec3::new(d1 + 0.01, 2.46, -0.16),
            0.004,
        ),
    );
    all.add(
        s.pane,
        Mesh::wall(Vec2::new(1.2, 0.60), 1.0).at(middle, 2.72, -0.20),
    );
    all.add(
        s.warm,
        rounded_between(
            Vec3::new(d0 - 0.2, 2.30, -1.0),
            Vec3::new(d1 + 0.2, 3.3, -0.95),
            0.002,
        ),
    );
    for x in [0.75 + 0.43, wide - 1.61 + 0.43] {
        for mesh in super::ground::bars(
            Vec3::new(x - 0.40, 1.16, -0.05),
            Vec3::new(x + 0.40, 1.16, -0.05),
            1.62,
            0.13,
        ) {
            all.add(s.iron, mesh);
        }
        all.add(
            s.dark_pane,
            rounded_between(
                Vec3::new(x - 0.45, 1.10, -0.26),
                Vec3::new(x + 0.45, 2.85, -0.24),
                0.002,
            ),
        );
    }
    all.add(
        s.brass,
        rounded(Vec3::new(0.14, 0.26, 0.016), 0.004).at(d1 + 0.42, 1.52, 0.006),
    );
    for i in 0..5 {
        all.add(
            s.ivory,
            rounded(Vec3::new(0.07, 0.018, 0.006), 0.002).at(
                d1 + 0.40,
                1.43 + 0.042 * i as f32,
                0.0145,
            ),
        );
    }
    let (long, mesh) = crate::craft::lamps::neon("27", 0.17);
    all.add(s.brass, mesh.at(d0 - 0.45 - long / 2.0, 1.95, 0.004));
    site.kit.build(all, f.place)?;
    let shape = globe(0.04);
    let area = shape.area();
    site.glow(
        "home hall",
        (shape, vec![at(middle, 2.75, -0.65)], area),
        (Bands::of_heat(2_600.0), 420.0),
        f.place,
        Vec3::from(
            f.place
                .transform_point3a(Vec3::new(middle, 2.75, -0.65).into()),
        ),
    )?;
    site.lamp(
        "home lamp",
        bulkhead(s),
        (globe(0.045), Bands::of_heat(2_500.0), 620.0),
        f.place * at(d1 + 0.42, 2.45, 0.002),
    )?;
    f.solid(site, Vec3::new(0.0, 0.0, -0.4), Vec3::new(wide, 4.0, 0.0));
    f.solid(
        site,
        Vec3::new(d0 - 0.3, 0.0, 0.0),
        Vec3::new(d1 + 0.3, 0.13, 0.62),
    );
    f.solid(
        site,
        Vec3::new(d0 - 0.16, 0.0, 0.0),
        Vec3::new(d1 + 0.16, 0.26, 0.32),
    );
    Ok(())
}

/// The ground floor of the hotel: stone with two windows and a glass door.
pub(super) fn grand(site: &mut Site, s: &Skins, f: &Front, ground: f32) -> Done {
    let wide = f.wide;
    let middle = wide / 2.0;
    use crate::craft::shapes::{Arch, Hole};
    let mut all = Assembly::new();
    let door_half = 0.98;
    let spots = [2.55 / 1.3, wide - 2.55 / 1.3];
    all.add(
        s.ashlar,
        pierced(
            Vec2::new(wide - 0.004, ground),
            0.36,
            &[
                Hole::flat(middle - door_half, 0.006, 2.0 * door_half, 2.734),
                Hole::arched(spots[0] - 0.95, 0.75, 1.9, 2.75, Arch::Round),
                Hole::arched(spots[1] - 0.95, 0.75, 1.9, 2.75, Arch::Round),
            ],
        )
        .at(0.002, -0.02, -0.18),
    );
    for x in spots {
        // The window, with a bar at the foot of its arch.
        all.add(
            s.white_wood,
            rounded_between(
                Vec3::new(x - 0.97, 2.50, -0.22),
                Vec3::new(x + 0.97, 2.57, -0.13),
                0.005,
            ),
        );
        for dx in [-0.93_f32, 0.0, 0.93] {
            let top = if dx == 0.0 { 3.52 } else { 2.58 };
            all.add(
                s.white_wood,
                rounded_between(
                    Vec3::new(x + dx - 0.03, 0.72, -0.21),
                    Vec3::new(x + dx + 0.03, top, -0.14),
                    0.005,
                ),
            );
        }
        all.add(
            s.white_wood,
            rounded_between(
                Vec3::new(x - 0.97, 0.70, -0.215),
                Vec3::new(x + 0.97, 0.80, -0.135),
                0.005,
            ),
        );
        let arch: Vec<Vec3> = (0..=20)
            .map(|i| {
                let (sin, cos) = libm::sincosf(std::f32::consts::PI * i as f32 / 20.0);
                Vec3::new(x + 0.925 * cos, 2.53 + 0.925 * sin, -0.175)
            })
            .collect();
        all.add(
            s.white_wood,
            sweep(
                &arch,
                &round_rectangle(Vec2::new(0.07, 0.066), 0.004, 1),
                Vec3::Z,
                0.6,
            ),
        );
        all.add(
            s.pane,
            Mesh::wall(Vec2::new(1.98, 2.85), 1.0).at(x, 2.10, -0.172),
        );
        all.add(
            s.stone,
            rounded_between(
                Vec3::new(x - 1.08, 0.60, -0.35),
                Vec3::new(x + 1.08, 0.735, 0.10),
                0.010,
            ),
        );
    }
    // A step, and the frame of the door with a window over it.
    all.add(
        s.stone,
        rounded_between(
            Vec3::new(middle - door_half - 0.014, -0.05, -0.37),
            Vec3::new(middle + door_half + 0.014, 0.014, 0.06),
            0.006,
        ),
    );
    for (a, b) in [
        ([-door_half - 0.01, 0.0], [-door_half + 0.055, 2.72]),
        ([door_half - 0.055, 0.0], [door_half + 0.01, 2.72]),
        ([-door_half + 0.05, 2.30], [door_half - 0.05, 2.36]),
        ([-door_half + 0.05, 2.65], [door_half - 0.05, 2.72]),
    ] {
        all.add(
            s.walnut,
            rounded_between(
                Vec3::new(middle + a[0], a[1], -0.235),
                Vec3::new(middle + b[0], b[1], -0.125),
                0.004,
            ),
        );
    }
    all.add(
        s.pane,
        Mesh::wall(Vec2::new(2.0 * door_half - 0.10, 0.31), 1.0).at(middle, 2.505, -0.18),
    );
    // Carpet out to the kerb.
    let carpet = crate::craft::shapes::thick_sheet([4, 12], Vec2::new(1.7, 1.9), 0.007, |p| {
        Vec3::new(middle + (p.x - 0.5) * 1.7, 0.0082, 0.10 + 1.9 * (1.0 - p.y))
    });
    all.add(s.carpet, carpet);
    site.kit.build(all, f.place)?;
    for (side, name) in [(-1.0_f32, "hotel door left"), (1.0, "hotel door right")] {
        let size = Vec2::new(door_half - 0.062, 2.275);
        let mut leaf = wing(
            size,
            [1, 1],
            0.22,
            false,
            &WindowSkins {
                wood: s.walnut,
                glass: s.pane,
                metal: s.brass,
            },
        );
        for z in [-0.07, 0.07] {
            leaf.add(
                s.brass,
                tube(
                    &[
                        Vec3::new(size.x - 0.05, 0.75, z),
                        Vec3::new(size.x - 0.05, 1.55, z),
                    ],
                    |_| 0.014,
                    12,
                ),
            );
            for y in [0.85_f32, 1.45] {
                leaf.add(
                    s.brass,
                    tube(
                        &[
                            Vec3::new(size.x - 0.05, y, z),
                            Vec3::new(size.x - 0.05, y, z.signum() * 0.018),
                        ],
                        |_| 0.008,
                        10,
                    ),
                );
            }
        }
        let x = middle + side * (door_half - 0.058);
        let turn = if side < 0.0 { 0.0 } else { 180.0 };
        site.hinged(
            (name, super::super::Kind::Door),
            leaf,
            None,
            f.place * turned(x, 0.018, -0.18, turn),
            if side < 0.0 {
                (0.0, 95.0)
            } else {
                (0.0, -95.0)
            },
            Some(Vec3::new(size.x, size.y, 0.05)),
        )?;
    }
    f.solid(
        site,
        Vec3::new(0.0, 0.0, -0.4),
        Vec3::new(middle - door_half, 4.0, 0.0),
    );
    f.solid(
        site,
        Vec3::new(middle + door_half, 0.0, -0.4),
        Vec3::new(wide, 4.0, 0.0),
    );
    Ok(())
}

pub(super) fn things(site: &mut Site, s: &Skins, road: &Road, seed: u32) -> Done {
    let mut dice = Dice::new(seed ^ 0xd1);
    let edge = ROAD + KERB;
    for (i, (side, z)) in [
        (-1.0_f32, 17.4),
        (1.0, 8.6),
        (-1.0, 0.2),
        (1.0, -8.8),
        (-1.0, -16.6),
    ]
    .into_iter()
    .enumerate()
    {
        let x = side * (edge + 0.32);
        site.lamp(
            &format!("street lamp {}", i + 1),
            crook(s),
            (globe(0.055), Bands::of_heat(2_350.0), 3_600.0),
            turned(x, 0.0006, z, -side * 90.0),
        )?;
        site.solid(
            Vec3::new(x - 0.17, 0.0, z - 0.17),
            Vec3::new(x + 0.17, 4.0, z + 0.17),
        );
    }
    phone_box(site, s, turned(edge + 0.62, 0.0006, 11.3, -90.0))?;
    bus_stop(site, s, turned(-edge - 1.02, 0.0006, 9.4, 90.0))?;
    signal(
        site,
        s,
        "red light",
        turned(edge + 0.28, 0.0006, -12.3, 0.0),
        true,
    )?;
    signal(
        site,
        s,
        "green light",
        turned(-edge - 0.28, 0.0006, -16.1, 90.0),
        false,
    )?;
    for (model, spots) in [
        (
            bin(s),
            &[
                (-edge - 0.45, 6.4, 0.0),
                (edge + 0.42, -2.6, 40.0),
                (-edge - 0.45, -9.6, 80.0),
            ][..],
        ),
        (hydrant(s), &[(edge + 0.36, 3.2, -90.0)][..]),
        (mailbox(s), &[(-edge - 0.50, 14.6, 90.0)][..]),
        (bicycle(s, s.teal), &[(edge + 0.55, 0.9, 84.0)][..]),
        (bicycle(s, s.black), &[(-FACE + 0.36, -9.9, 92.0)][..]),
    ] {
        let model = site.kit.model(model)?;
        for (x, z, turn) in spots {
            site.kit.put(&model, turned(*x, 0.0010, *z, *turn));
            site.solid(
                Vec3::new(x - 0.22, 0.0, z - 0.22),
                Vec3::new(x + 0.22, 0.9, z + 0.22),
            );
        }
    }
    // Pipes between the buildings, and boxes that cool rooms.
    for (side, z, high) in [
        (-1.0_f32, 13.5, 11.4),
        (-1.0, 4.85, 11.0),
        (-1.0, -9.0, 12.2),
        (1.0, 6.0, 11.5),
        (1.0, -3.5, 10.4),
        (1.0, -11.5, 11.2),
    ] {
        site.kit
            .build(pipe(s, high), turned(side * FACE, 0.0006, z, -side * 90.0))?;
    }
    let cooler = site.kit.model(cooler(s))?;
    for (side, y, z) in [
        (-1.0_f32, 8.05, 16.0),
        (-1.0, 4.62, -14.2),
        (1.0, 7.9, 2.4),
        (1.0, 4.75, -5.2),
        (1.0, 8.0, 18.9),
    ] {
        site.kit
            .put(&cooler, turned(side * (FACE + 0.002), y, z, -side * 90.0));
    }
    // Two cars, and one farther away.
    let skins = |paint: Skin| CarSkins {
        paint,
        chrome: s.chrome,
        glass: s.pane,
        red: s.red_glass,
        rubber: s.rubber,
        white: s.ivory,
        leather: s.leather,
        dark: s.black,
    };
    for (paint, x, z, turn, lit) in [
        (s.car_red, 2.42, 5.3, 181.2, false),
        (s.car_teal, -2.45, -5.4, 0.9, true),
        (s.car_cream, 2.40, 19.6, 179.0, false),
    ] {
        let own = car(&skins(paint));
        // The wheels stand on the road, which falls towards the kerb.
        let y = |dx: f32, dz: f32| {
            let p = turned(0.0, 0.0, 0.0, turn).transform_vector3(Vec3::new(dx, 0.0, dz));
            road.at(Vec2::new(x + p.x, z + p.z))
        };
        let (a, b, c, d) = (y(0.69, 1.3), y(-0.69, 1.3), y(0.69, -1.22), y(-0.69, -1.22));
        let roll = libm::atanf(((a + c) - (b + d)) / 2.0 / 1.38);
        let pitch = -libm::atanf(((a + b) - (c + d)) / 2.0 / 2.52);
        let high = (a + b + c + d) / 4.0 + 0.0012;
        let place = Affine3A::from_rotation_translation(
            Quat::from_rotation_y(turn.to_radians())
                * Quat::from_rotation_x(pitch)
                * Quat::from_rotation_z(roll),
            Vec3::new(x, high, z),
        );
        site.kit.build(own.body, place)?;
        if lit {
            let lamp = disc(0.03, 16);
            let area = lamp.area() / 2.0;
            for (name, lights, light, lumens) in [
                ("headlights", own.front, Bands::of_heat(3_000.0), 1_300.0),
                ("rear lights", own.back, Bands::of_heat(2_600.0), 260.0),
            ] {
                let count = lights.len() as f32;
                let middle = Vec3::from(
                    place.transform_point3a(lights[0].translation.lerp(lights[1].translation, 0.5)),
                );
                site.glow(
                    name,
                    (lamp.clone(), lights, area * count),
                    (light, lumens),
                    place,
                    middle,
                )?;
            }
        }
        site.solid(
            Vec3::new(x - 0.85, -0.3, z - 2.2),
            Vec3::new(x + 0.85, 1.3, z + 2.2),
        );
    }
    // Wires over the street, one with small lamps.
    let mut wires = Assembly::new();
    for (z0, z1, y0, y1) in [
        (12.0, 10.6, 8.9, 9.6),
        (-2.0, -1.2, 8.3, 9.0),
        (-10.6, -12.0, 9.4, 8.6),
        (17.5, 18.4, 9.0, 8.4),
    ] {
        wires.add(
            s.black,
            wire(
                Vec3::new(-FACE + 0.02, y0, z0),
                Vec3::new(FACE - 0.02, y1, z1),
                0.45,
                0.008,
            ),
        );
    }
    let mut spots = vec![];
    for (z0, z1) in [(-4.4, -8.6), (-8.6, -5.0)] {
        let (a, b) = (
            Vec3::new(-FACE + 0.02, 5.6, z0),
            Vec3::new(FACE - 0.02, 5.35, z1),
        );
        wires.add(s.black, wire(a, b, 0.62, 0.005));
        for i in 1..18 {
            let t = i as f32 / 18.0;
            let p = a.lerp(b, t) - Vec3::Y * (4.0 * 0.62 * t * (1.0 - t));
            spots.push(at(p.x, p.y, p.z));
        }
    }
    let socket = [
        [0.0, -0.045],
        [0.013, -0.045],
        [0.016, -0.02],
        [0.012, 0.006],
        [0.0, 0.007],
    ]
    .map(Vec2::from);
    wires.copies(s.black, lathe(&socket, 12, 0.5), spots.clone());
    site.kit.build(wires, at(0.0, 0.0, 0.0))?;
    let bulb = globe(0.022);
    let area = bulb.area() * spots.len() as f32;
    site.glow(
        "string of lamps",
        (
            bulb,
            spots.iter().map(|p| *p * at(0.0, -0.062, 0.0)).collect(),
            area,
        ),
        (Bands::of_heat(2_300.0), 34.0 * 28.0),
        at(0.0, 0.0, 0.0),
        Vec3::new(0.0, 5.0, -6.6),
    )?;
    // Bins, crates and a mat in the alley, and one crate at the florist's.
    let mut yard = Assembly::new();
    let [z0, z1] = super::ALLEY;
    for (x, z, turn) in [
        (-FACE - 2.0, z0 + 0.45, 4.0),
        (-FACE - 2.75, z0 + 0.42, -7.0),
        (-FACE - 6.8, z1 - 0.45, 0.0),
    ] {
        let can = [
            [0.0, 0.0],
            [0.215, 0.0],
            [0.22, 0.015],
            [0.25, 0.66],
            [0.262, 0.67],
            [0.262, 0.69],
            [0.24, 0.72],
            [0.12, 0.765],
            [0.0, 0.775],
        ];
        yard.add(
            s.zinc,
            lathe(&can.map(Vec2::from), 36, 0.4).placed(turned(x, 0.002, z, turn)),
        );
        yard.add(
            s.zinc,
            tube(
                &bent(
                    &[
                        Vec3::new(-0.06, 0.755, 0.0),
                        Vec3::new(-0.06, 0.815, 0.0),
                        Vec3::new(0.06, 0.815, 0.0),
                        Vec3::new(0.06, 0.755, 0.0),
                    ],
                    0.02,
                    3,
                ),
                |_| 0.007,
                8,
            )
            .placed(turned(x, 0.002, z, turn)),
        );
        for y in [0.2, 0.42] {
            yard.add(
                s.zinc,
                ring(0.232 + 0.018 * (y - 0.2) / 0.22, 0.006, 32, 6).at(x, y, z),
            );
        }
        site.solid(
            Vec3::new(x - 0.24, 0.0, z - 0.24),
            Vec3::new(x + 0.24, 0.75, z + 0.24),
        );
    }
    let crate_ = |yard: &mut Assembly, place: Affine3A| {
        let (w, d) = (0.52, 0.36);
        for i in 0..3 {
            let y = 0.05 + 0.10 * i as f32;
            for z in [-d / 2.0, d / 2.0] {
                yard.add(
                    s.old_oak,
                    rounded(Vec3::new(w, 0.08, 0.012), 0.002)
                        .at(0.0, y, z)
                        .placed(place),
                );
            }
            for x in [-w / 2.0 + 0.008, w / 2.0 - 0.008] {
                yard.add(
                    s.old_oak,
                    rounded(Vec3::new(0.012, 0.078, d - 0.012), 0.002)
                        .at(x, y + 0.001, 0.0)
                        .placed(place),
                );
            }
        }
        for i in 0..4 {
            yard.add(
                s.old_oak,
                rounded(Vec3::new(w - 0.03, 0.010, 0.075), 0.002)
                    .at(0.0, 0.016, -d / 2.0 + 0.055 + 0.083 * i as f32)
                    .placed(place),
            );
        }
    };
    for (x, y, z, turn) in [
        (-FACE - 3.7, 0.002, z0 + 0.35, 3.0),
        (-FACE - 3.68, 0.296, z0 + 0.36, -5.0),
        (-FACE - 4.4, 0.002, z0 + 0.38, 12.0),
    ] {
        crate_(&mut yard, turned(x, y, z, turn));
    }
    site.kit.build(yard, at(0.0, 0.0, 0.0))?;
    // Things that one can throw.
    for (i, (x, z)) in [
        (-FACE + 0.35, z0 + 0.5),
        (edge + 0.7, 12.4),
        (-edge - 0.7, 1.2),
    ]
    .into_iter()
    .enumerate()
    {
        let mut one = Assembly::new();
        one.add(
            [s.olive, s.amber, s.olive][i],
            crate::craft::furniture::bottle(),
        );
        site.loose(
            &format!("bottle {}", i + 1),
            one,
            turned(x, 0.0022, z, dice.unit() * 90.0),
            0.5,
            Vec3::new(0.075, 0.30, 0.075),
        )?;
    }
    let mut ball = Assembly::new();
    let r = 0.11;
    let round: Vec<Vec2> = (0..=20)
        .map(|i| {
            let (sin, cos) = libm::sincosf(std::f32::consts::PI * i as f32 / 20.0);
            Vec2::new(if i % 20 == 0 { 0.0 } else { r * sin }, r - r * cos)
        })
        .collect();
    ball.add(s.car_red, lathe(&round, 32, 0.9));
    site.loose(
        "ball",
        ball,
        at(-1.9, road.at(Vec2::new(-1.9, 12.7)) + 0.001, 12.7),
        0.35,
        Vec3::splat(2.0 * r),
    )?;
    Ok(())
}
