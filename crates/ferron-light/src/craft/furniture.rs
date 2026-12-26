//! Furniture, and what people put on it. Everything stands on the floor at the origin, and its front
//! is towards `z`, unless it says something else. Sizes are those of real things.

use glam::{Affine3A, Quat, Vec2, Vec3};

use crate::Mesh;
use crate::craft::Skin;
use crate::craft::fittings::{Moulding, around};
use crate::craft::kit::{Assembly, at, turned};
use crate::craft::noise::{Dice, smooth};
use crate::craft::shapes::{
    Ring, circle, curve, cushion, extrude, lathe, loft, rounded, rounded_between, shell, soft,
    sweep, thick_sheet, tube,
};
use crate::craft::surfaces::BOOKS;

/// A board with its own piece of the grain.
fn board(size: Vec3, edge: f32, dice: &mut Dice) -> Mesh {
    rounded(size, edge).shifted(Vec2::new(
        dice.unit() * 2.4,
        0.075 + 0.15 * dice.below(8) as f32,
    ))
}

/// Four legs under a table or a chair, `half` from the middle.
fn four(leg: &Mesh, half: Vec2) -> Vec<Affine3A> {
    debug_assert!(!leg.faces.is_empty());
    [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        .iter()
        .enumerate()
        .map(|(i, (x, z))| turned(x * half.x, 0.0, z * half.y, i as f32 * 90.0))
        .collect()
}

/// A leg that was turned on a lathe, `high` metres high, with a square block at its top.
pub fn turned_leg(high: f32, wide: f32) -> Mesh {
    let w = wide / 2.0;
    let block = 0.14_f32.min(high * 0.25);
    let h = high - block;
    let line = curve(
        &[
            Vec2::new(w * 0.52, 0.0),
            Vec2::new(w * 0.62, h * 0.02),
            Vec2::new(w * 0.50, h * 0.07),
            Vec2::new(w * 0.72, h * 0.11),
            Vec2::new(w * 0.46, h * 0.15),
            Vec2::new(w * 0.62, h * 0.35),
            Vec2::new(w * 0.86, h * 0.70),
            Vec2::new(w * 0.92, h * 0.82),
            Vec2::new(w * 0.60, h * 0.90),
            Vec2::new(w * 0.94, h * 0.94),
            Vec2::new(w * 0.66, h * 0.98),
            Vec2::new(w * 0.70, h * 1.01),
        ],
        4,
    );
    let mut whole = vec![Vec2::ZERO];
    whole.extend(line);
    whole.push(Vec2::new(0.0, h * 1.01));
    Mesh::joined([
        lathe(&whole, 24, 0.7),
        rounded(Vec3::new(wide, block, wide), 0.003).at(0.0, high - block / 2.0, 0.0),
    ])
}

/// A leg that gets narrower towards the floor.
pub fn tapered_leg(high: f32, wide: f32) -> Mesh {
    let ring = |y: f32, w: f32| Ring::new(y, w, w, 0.003);
    loft(
        &[
            Ring::point(0.0),
            ring(0.0, wide * 0.52),
            ring(0.003, wide * 0.56),
            ring(high - 0.12, wide),
            ring(high, wide),
            Ring::point(high),
        ],
        2,
        0.4,
    )
}

/// A table with four turned legs. `size` is its width, height and depth.
pub fn table(size: Vec3, leg: Mesh, wood: Skin) -> Assembly {
    let mut all = Assembly::new();
    let mut dice = Dice::new(size.x.to_bits());
    let thick = 0.032;
    let count = libm::roundf(size.z / 0.148).max(1.0);
    let wide = size.z / count;
    for i in 0..count as i32 {
        // Boards that were glued, with a joint that one just sees.
        let z = (i as f32 + 0.5) * wide - size.z / 2.0;
        all.add(
            wood,
            board(Vec3::new(size.x, thick, wide - 0.0004), 0.0016, &mut dice).at(
                0.0,
                size.y - thick / 2.0,
                z,
            ),
        );
    }
    let half = Vec2::new(size.x / 2.0 - 0.085, size.z / 2.0 - 0.075);
    let high = size.y - thick + 0.001;
    for place in four(&leg, half) {
        all.add(wood, leg.clone().placed(place));
    }
    let deep = 0.095;
    for side in [-1.0, 1.0] {
        let long = board(Vec3::new(2.0 * half.x, deep, 0.022), 0.002, &mut dice);
        all.add(
            wood,
            long.at(0.0, high - deep / 2.0, side * (half.y + 0.010)),
        );
        let short = board(Vec3::new(2.0 * half.y, deep, 0.022), 0.002, &mut dice).turned_by(90.0);
        all.add(
            wood,
            short.at(side * (half.x + 0.010), high - deep / 2.0, 0.0),
        );
    }
    all
}

/// A round table on one foot with three legs, as in a café. `iron` is its foot.
pub fn round_table(radius: f32, high: f32, top: Skin, iron: Skin) -> Assembly {
    let mut all = Assembly::new();
    let line = [
        [0.0, high - 0.026],
        [radius - 0.006, high - 0.026],
        [radius, high - 0.020],
        [radius, high - 0.006],
        [radius - 0.006, high],
        [0.0, high],
    ]
    .map(Vec2::from);
    let mut plate = lathe(&line, 72, 0.9);
    // Pictures straight from above, instead of around it.
    for (place, point) in plate.places.iter_mut().zip(&plate.points) {
        *place = Vec2::new(point.x, point.z);
    }
    all.add(top, plate);
    let pole = curve(
        &[
            Vec2::new(0.030, 0.12),
            Vec2::new(0.040, 0.16),
            Vec2::new(0.024, 0.22),
            Vec2::new(0.020, high * 0.5),
            Vec2::new(0.032, high * 0.55),
            Vec2::new(0.020, high * 0.60),
            Vec2::new(0.024, high - 0.07),
            Vec2::new(0.075, high - 0.032),
            Vec2::new(0.080, high - 0.025),
        ],
        4,
    );
    let mut whole = vec![Vec2::new(0.0, 0.12)];
    whole.extend(pole);
    whole.push(Vec2::new(0.0, high - 0.025));
    all.add(iron, lathe(&whole, 24, 0.7));
    let foot = curve(
        &[
            Vec3::new(0.0, 0.20, 0.0),
            Vec3::new(0.08, 0.19, 0.0),
            Vec3::new(0.17, 0.09, 0.0),
            Vec3::new(0.24, 0.022, 0.0),
            Vec3::new(0.27, 0.016, 0.0),
        ],
        6,
    );
    for i in 0..3 {
        let one = tube(&foot, |t| 0.016 - 0.003 * t, 12);
        all.add(iron, one.turned_by(i as f32 * 120.0 + 20.0));
    }
    all
}

/// A chair for a table, with a seat of cloth or leather, 45 cm high. Its back is at `-z`.
pub fn chair(wood: Skin, seat: Skin) -> Assembly {
    let mut all = Assembly::new();
    let mut dice = Dice::new(5);
    let (w, d) = (0.215, 0.20);
    for side in [-1.0_f32, 1.0] {
        all.add(
            wood,
            turned_leg(0.445, 0.040).at(side * (w - 0.005), 0.0, d - 0.01),
        );
        let post = curve(
            &[
                Vec3::new(side * (w - 0.025), 0.0, -d - 0.050),
                Vec3::new(side * (w - 0.020), 0.24, -d - 0.012),
                Vec3::new(side * (w - 0.018), 0.45, -d),
                Vec3::new(side * (w - 0.014), 0.72, -d - 0.035),
                Vec3::new(side * (w - 0.006), 0.96, -d - 0.105),
            ],
            6,
        );
        all.add(
            wood,
            sweep(&post, &soft_square(0.032, 0.026), Vec3::X, 0.6).shifted(Vec2::new(0.3, 0.07)),
        );
        let rung = [
            Vec3::new(side * (w - 0.010), 0.20, d - 0.02),
            Vec3::new(side * (w - 0.020), 0.20, -d - 0.02),
        ];
        all.add(
            wood,
            tube(
                &rung,
                |t| 0.0085 + 0.004 * libm::sinf(t * std::f32::consts::PI),
                10,
            ),
        );
        let rail = board(Vec3::new(2.0 * d - 0.02, 0.050, 0.020), 0.003, &mut dice).turned_by(90.0);
        all.add(wood, rail.at(side * (w - 0.006), 0.412, 0.0));
    }
    let rung = [
        Vec3::new(-w + 0.015, 0.20, 0.01),
        Vec3::new(w - 0.015, 0.20, 0.01),
    ];
    all.add(
        wood,
        tube(
            &rung,
            |t| 0.0085 + 0.004 * libm::sinf(t * std::f32::consts::PI),
            10,
        ),
    );
    for z in [d - 0.004, -d + 0.004] {
        all.add(
            wood,
            board(Vec3::new(2.0 * w - 0.02, 0.050, 0.020), 0.003, &mut dice).at(0.0, 0.412, z),
        );
    }
    // Three curved boards in the back.
    for (y, high, back) in [
        (0.62, 0.040, 0.016),
        (0.76, 0.044, 0.045),
        (0.905, 0.085, 0.085),
    ] {
        let bend: Vec<Vec3> = (0..=10)
            .map(|i| {
                let t = i as f32 / 5.0 - 1.0;
                Vec3::new(t * (w - 0.012), y, -d - back - 0.028 * (1.0 - t * t))
            })
            .collect();
        let section = crate::craft::shapes::round_rectangle(Vec2::new(0.014, high), 0.005, 2);
        all.add(
            wood,
            sweep(&bend, &section, Vec3::Y, 0.5).shifted(Vec2::new(y, 0.22)),
        );
    }
    all.add(
        seat,
        soft(
            Vec3::new(2.0 * w + 0.030, 0.052, 2.0 * d + 0.035),
            0.020,
            0.020,
            8,
        )
        .at(0.0, 0.452, 0.004),
    );
    all
}

/// An outline with four sides and round corners.
fn soft_square(wide: f32, high: f32) -> Vec<Vec2> {
    crate::craft::shapes::round_rectangle(Vec2::new(wide, high), 0.006, 2)
}

/// A sofa of `wide` metres with loose cushions, 90 cm deep. `pillows` get a cushion each.
pub fn sofa(wide: f32, cloth: Skin, wood: Skin, pillows: &[Skin]) -> Assembly {
    let mut all = Assembly::new();
    let (deep, arm) = (0.92, 0.19);
    let inner = wide - 2.0 * arm;
    let count = libm::roundf(inner / 0.62).max(1.0);
    let each = inner / count;
    all.add(
        cloth,
        soft(Vec3::new(wide - 0.05, 0.20, deep - 0.08), 0.025, 0.006, 1).at(0.0, 0.22, 0.0),
    );
    all.add(
        cloth,
        soft(Vec3::new(wide - 0.10, 0.50, 0.17), 0.060, 0.012, 2).placed(
            Affine3A::from_rotation_translation(
                Quat::from_rotation_x(-0.10),
                Vec3::new(0.0, 0.52, -deep / 2.0 + 0.105),
            ),
        ),
    );
    for side in [-1.0, 1.0] {
        let x = side * (wide - arm) / 2.0;
        all.add(
            cloth,
            soft(Vec3::new(arm - 0.02, 0.40, deep - 0.03), 0.030, 0.010, 3).at(x, 0.32, 0.005),
        );
        all.add(
            cloth,
            soft(Vec3::new(arm + 0.035, 0.125, deep), 0.058, 0.010, 4).at(x, 0.565, 0.010),
        );
        // A seam around the front of the arm.
        let seam: Vec<Vec3> =
            crate::craft::shapes::round_rectangle(Vec2::new(arm + 0.005, 0.10), 0.049, 6)
                .iter()
                .map(|p| Vec3::new(x + p.x, 0.565 + p.y, deep / 2.0 + 0.004))
                .collect();
        let mut seam = seam;
        seam.push(seam[0]);
        all.add(cloth, sweep(&seam, &circle(0.0045, 8), Vec3::Z, 1.0));
    }
    for i in 0..count as i32 {
        let x = (i as f32 + 0.5) * each - inner / 2.0;
        let seat = soft(
            Vec3::new(each - 0.008, 0.165, 0.70),
            0.045,
            0.034,
            10 + i as u32,
        );
        all.add(cloth, seat.at(x, 0.392, 0.105));
        let back = soft(
            Vec3::new(each - 0.012, 0.44, 0.17),
            0.060,
            0.045,
            20 + i as u32,
        );
        let lean = Affine3A::from_rotation_translation(
            Quat::from_rotation_x(-0.24),
            Vec3::new(x, 0.685, -0.235),
        );
        all.add(cloth, back.placed(lean));
    }
    let foot = lathe(
        &[
            [0.0, 0.0],
            [0.018, 0.0],
            [0.020, 0.004],
            [0.030, 0.11],
            [0.030, 0.13],
            [0.0, 0.13],
        ]
        .map(Vec2::from),
        20,
        0.4,
    );
    for (x, z) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        all.add(
            wood,
            foot.clone()
                .at(x * (wide / 2.0 - 0.11), 0.0, z * (deep / 2.0 - 0.11)),
        );
    }
    let mut dice = Dice::new(9);
    for (i, skin) in pillows.iter().enumerate() {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let x = side * (inner / 2.0 - 0.21 - 0.30 * (i / 2) as f32);
        let lean = Quat::from_rotation_y(-side * dice.within(0.2, 0.5))
            * Quat::from_rotation_x(1.12)
            * Quat::from_rotation_y(dice.about(0.25));
        let place = Affine3A::from_rotation_translation(
            lean,
            Vec3::new(x, 0.675, 0.035 + 0.06 * (i / 2) as f32),
        );
        all.add(
            *skin,
            cushion(Vec3::new(0.46, 0.16, 0.46), 1.0, 30 + i as u32).placed(place),
        );
    }
    all
}

/// An armchair of leather with a high back, 80 cm wide.
pub fn armchair(leather: Skin, wood: Skin, seed: u32) -> Assembly {
    let mut all = Assembly::new();
    all.add(
        leather,
        soft(Vec3::new(0.70, 0.20, 0.70), 0.03, 0.008, seed).at(0.0, 0.25, 0.02),
    );
    all.add(
        leather,
        soft(Vec3::new(0.54, 0.15, 0.62), 0.05, 0.040, seed + 1).at(0.0, 0.40, 0.08),
    );
    let lean = |y: f32, z: f32, turn: f32| {
        Affine3A::from_rotation_translation(Quat::from_rotation_x(turn), Vec3::new(0.0, y, z))
    };
    all.add(
        leather,
        soft(Vec3::new(0.66, 0.78, 0.15), 0.06, 0.012, seed + 2).placed(lean(0.64, -0.33, -0.20)),
    );
    all.add(
        leather,
        soft(Vec3::new(0.53, 0.60, 0.13), 0.055, 0.040, seed + 3).placed(lean(0.70, -0.235, -0.22)),
    );
    for side in [-1.0_f32, 1.0] {
        all.add(
            leather,
            soft(Vec3::new(0.12, 0.34, 0.66), 0.03, 0.01, seed + 4).at(side * 0.325, 0.38, 0.02),
        );
        all.add(
            leather,
            soft(Vec3::new(0.16, 0.11, 0.70), 0.052, 0.008, seed + 5).at(side * 0.325, 0.585, 0.03),
        );
        // Wings at the head.
        let wing = soft(Vec3::new(0.085, 0.42, 0.24), 0.04, 0.008, seed + 6);
        let place = Affine3A::from_rotation_translation(
            Quat::from_rotation_y(side * 0.12) * Quat::from_rotation_x(-0.20),
            Vec3::new(side * 0.305, 0.80, -0.275),
        );
        all.add(leather, wing.placed(place));
    }
    // Buttons in the back.
    let button = lathe(
        &[[0.0, 0.0], [0.011, 0.0], [0.010, 0.004], [0.0, 0.007]].map(Vec2::from),
        14,
        0.9,
    );
    for (x, y) in [
        (-0.13, 0.10),
        (0.13, 0.10),
        (0.0, 0.0),
        (-0.13, -0.10),
        (0.13, -0.10),
    ] {
        let place = lean(0.70, -0.235, -0.22)
            * at(x, y, 0.094)
            * Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
        all.add(leather, button.clone().placed(place));
    }
    for (x, z) in [(0.27, 0.31), (-0.27, 0.31), (0.27, -0.27), (-0.27, -0.27)] {
        all.add(wood, tapered_leg(0.17, 0.045).at(x, 0.0, z));
    }
    all
}

/// A case with shelves, open in front, `size` wide, high and deep. Returns it, and where the shelves
/// are: heights of their upper sides, and how high the room above them is.
pub fn bookcase(size: Vec3, shelves: u32, wood: Skin) -> (Assembly, Vec<(f32, f32)>) {
    let mut all = Assembly::new();
    let mut dice = Dice::new(shelves ^ size.y.to_bits());
    let thick = 0.026;
    let foot = 0.09;
    for side in [-1.0, 1.0] {
        let one = board(Vec3::new(thick, size.y, size.z), 0.0015, &mut dice);
        all.add(
            wood,
            one.at(side * (size.x - thick) / 2.0, size.y / 2.0, 0.0),
        );
    }
    let inner = size.x - 2.0 * thick;
    let back = board(
        Vec3::new(inner + 0.006, size.y - 0.03, 0.010),
        0.001,
        &mut dice,
    );
    all.add(
        wood,
        back.at(0.0, size.y / 2.0 + 0.005, -size.z / 2.0 + 0.011),
    );
    let gap = (size.y - foot - thick) / shelves as f32;
    let mut rooms = vec![];
    for i in 0..=shelves {
        let y = foot + gap * i as f32;
        let one = board(
            Vec3::new(inner + 0.004, thick, size.z - 0.006),
            0.0015,
            &mut dice,
        );
        all.add(
            wood,
            one.at(
                0.0,
                y + thick / 2.0 - 0.0005 * f32::from(i == shelves),
                -0.002,
            ),
        );
        if i < shelves {
            rooms.push((y + thick, gap - thick));
        }
    }
    all.add(
        wood,
        board(
            Vec3::new(inner + 0.004, foot + 0.002, 0.020),
            0.0015,
            &mut dice,
        )
        .at(0.0, foot / 2.0, size.z / 2.0 - 0.030),
    );
    // A cornice, and strips in front of the sides.
    let half = size.x / 2.0;
    let cap = [
        Vec3::new(-half, size.y, -size.z / 2.0),
        Vec3::new(-half, size.y, size.z / 2.0),
        Vec3::new(half, size.y, size.z / 2.0),
        Vec3::new(half, size.y, -size.z / 2.0),
    ];
    let crown: Vec<Vec2> = Moulding::Crown
        .outline(0.045, 0.055)
        .iter()
        .map(|p| Vec2::new(-p.x - 0.0 + 0.004, p.y + 0.056))
        .collect();
    let path: Vec<Vec3> = cap.into_iter().rev().collect();
    all.add(
        wood,
        sweep(
            &path,
            &crown
                .iter()
                .map(|p| Vec2::new(-p.x, p.y))
                .collect::<Vec<_>>(),
            Vec3::Y,
            0.6,
        ),
    );
    all.add(
        wood,
        board(
            Vec3::new(size.x - 0.004, 0.012, size.z - 0.004),
            0.001,
            &mut dice,
        )
        .at(0.0, size.y + 0.048, 0.0),
    );
    (all, rooms)
}

/// One book, `size` thick, high and deep, whose back faces `z` and shows the field `which` of
/// [`crate::craft::books`].
fn book(size: Vec3, which: u32, round: bool) -> Mesh {
    let (w, d) = (size.x / 2.0, size.z);
    let cover = 0.0026_f32.min(w * 0.4);
    // The outline from above, with the back at `z = 0`.
    let mut outline = vec![];
    let bulge = if round { w * 0.45 } else { 0.0015 };
    for i in 0..=6 {
        let t = i as f32 / 3.0 - 1.0;
        outline.push(Vec2::new(t * w, -bulge * t * t));
    }
    outline.push(Vec2::new(w, -d));
    outline.push(Vec2::new(w - cover, -d));
    outline.push(Vec2::new(w - cover, -bulge - 0.004));
    outline.push(Vec2::new(cover - w, -bulge - 0.004));
    outline.push(Vec2::new(cover - w, -d));
    outline.push(Vec2::new(-w, -d));
    let mut mesh = extrude(
        &outline
            .iter()
            .map(|p| Vec2::new(p.x, -p.y))
            .collect::<Vec<_>>(),
        size.y,
        0.75,
    )
    .placed(
        Affine3A::from_translation(Vec3::Y * size.y / 2.0)
            * Affine3A::from_rotation_x(-std::f32::consts::FRAC_PI_2),
    );
    // That turned `z` around.
    let field = Vec2::new(
        (which % BOOKS[0]) as f32,
        (which / BOOKS[0] % BOOKS[1]) as f32,
    );
    let atlas = Vec2::new(0.045, 0.25);
    for ((place, point), normal) in mesh.places.iter_mut().zip(&mesh.points).zip(&mesh.normals) {
        let inside = if normal.z > 0.35 && normal.y.abs() < 0.5 && point.z > -bulge - 0.001 {
            Vec2::new(
                0.5 + 0.49 * point.x / w,
                1.0 - 0.996 * (point.y / size.y) - 0.002,
            )
        } else {
            Vec2::new(
                0.5 + 0.3 * point.z / d,
                0.735 + 0.03 * (point.y / size.y - 0.5),
            )
        };
        *place = (field + inside) * atlas;
    }
    mesh
}

/// A row of books on a shelf of `long` metres and `room` metres to the next one, from left to right
/// around the origin, with their backs at `z = 0`. `full` is how much of the shelf they take. Some of
/// them lean, and some lie on each other.
pub fn books_row(
    long: f32,
    room: f32,
    deep: f32,
    full: f32,
    seed: u32,
    covers: Skin,
    pages: Skin,
) -> Assembly {
    let mut all = Assembly::new();
    let mut dice = Dice::new(seed);
    let mut x = -long / 2.0 + 0.002;
    let end = x + long * full.min(1.0) - 0.004;
    let most = room - 0.02;
    let mut set = (0, 0, Vec3::ZERO);
    while x < end - 0.05 {
        // Some come in sets of one size.
        let which = dice.whole() % (BOOKS[0] * BOOKS[1]);
        let size = if set.0 > 0 {
            set.0 -= 1;
            set.2
        } else {
            let size = Vec3::new(
                dice.within(0.014, 0.048),
                dice.within(0.17, 0.30).min(most),
                dice.within(0.12, 0.20).min(deep - 0.01),
            );
            if dice.chance(0.12) {
                set = (3 + dice.below(5), which, size);
            }
            size
        };
        let which = if set.0 > 0 { set.1 } else { which };
        let mut one = |size: Vec3, which: u32, place: Affine3A| {
            all.add(covers, book(size, which, size.x > 0.02).placed(place));
            let block = Vec3::new(size.x - 0.0054, size.y - 0.007, size.z - 0.010);
            let paper = rounded(block, 0.0008).at(
                0.0,
                size.y / 2.0,
                -0.004 - block.z / 2.0 - 0.45 * size.x / 2.0 * f32::from(size.x > 0.02),
            );
            all.add(pages, paper.placed(place));
        };
        if dice.chance(0.035) && end - x > 0.30 && set.0 == 0 {
            // A pile that lies.
            let mut y = 0.0;
            for _ in 0..3 + dice.below(3) {
                let size = Vec3::new(
                    dice.within(0.018, 0.04),
                    dice.within(0.19, 0.25),
                    dice.within(0.13, 0.18),
                );
                if y + size.x > most {
                    break;
                }
                let place = at(x + 0.13, y + size.x / 2.0 + 0.0002, -dice.within(0.0, 0.02))
                    * Affine3A::from_rotation_y(dice.about(0.05))
                    * Affine3A::from_rotation_z(std::f32::consts::FRAC_PI_2)
                    * at(0.0, -size.y / 2.0, 0.0);
                one(size, dice.whole() % (BOOKS[0] * BOOKS[1]), place);
                y += size.x + 0.0004;
            }
            x += 0.27;
            continue;
        }
        let back = -dice.within(0.0, 0.014);
        if dice.chance(0.05) && set.0 == 0 && end - x > 0.16 {
            // One that leans on the one before.
            let lean = dice.within(0.08, 0.2);
            let (sin, cos) = libm::sincosf(lean);
            let foot = x + size.y * sin + size.x / 2.0 * cos;
            let place =
                at(foot, size.x / 2.0 * sin + 0.0002, back) * Affine3A::from_rotation_z(lean);
            one(size, which, place);
            x = foot + size.x / 2.0 * cos + 0.002;
            continue;
        }
        one(size, which, at(x + size.x / 2.0, 0.0002, back));
        x += size.x + dice.within(0.0004, 0.0018);
    }
    all
}

/// A closed book that lies at the origin, `size` thick, high and deep, with its back at the left.
pub fn lying_book(size: Vec3, which: u32, covers: Skin, pages: Skin) -> Assembly {
    let mut all = Assembly::new();
    let place = Affine3A::from_rotation_translation(
        Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2)
            * Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
        Vec3::new(-size.z / 2.0, size.x / 2.0 + 0.0002, 0.0),
    ) * at(0.0, -size.y / 2.0, 0.0);
    all.add(covers, book(size, which, true).placed(place));
    let block = Vec3::new(size.x - 0.0054, size.y - 0.007, size.z - 0.010);
    let paper = rounded(block, 0.0008).at(
        0.0,
        size.y / 2.0,
        -0.004 - block.z / 2.0 - 0.45 * size.x / 2.0,
    );
    all.add(pages, paper.placed(place));
    all
}

/// An open book with pages that bend, 21 cm high, at the origin.
pub fn open_book(page: Skin, cover: Skin) -> Assembly {
    let mut all = Assembly::new();
    let (wide, high) = (0.15, 0.21);
    for side in [-1.0_f32, 1.0] {
        let line: Vec<Vec2> = (0..=12)
            .map(|i| {
                let t = i as f32 / 12.0;
                Vec2::new(
                    side * (0.0005 + wide * t),
                    0.006 + 0.020 * libm::expf(-3.0 * t) * smooth_start(t) + 0.004 * (1.0 - t),
                )
            })
            .collect();
        let mut outline = line;
        outline.push(Vec2::new(side * (wide + 0.0005), 0.0035));
        outline.push(Vec2::new(side * 0.0005, 0.0035));
        let mut leaf = extrude(&outline, high, 0.6);
        for ((place, point), normal) in leaf.places.iter_mut().zip(&leaf.points).zip(&leaf.normals)
        {
            if normal.y > 0.3 {
                let x = if side < 0.0 { point.x + wide } else { point.x };
                *place = Vec2::new(0.03 + x, 0.04 + point.z + high / 2.0);
            } else {
                *place = Vec2::new(0.004, 0.01);
            }
        }
        all.add(page, leaf);
        all.add(
            cover,
            rounded(Vec3::new(wide + 0.006, 0.003, high + 0.008), 0.001).at(
                side * (wide + 0.007) / 2.0,
                0.0016,
                0.0,
            ),
        );
    }
    all
}

fn smooth_start(t: f32) -> f32 {
    (t * 9.0).min(1.0)
}

/// A door or a drawer front with a frame, `size` wide and high, around the origin. It is 2.2 cm thick,
/// and its front is at `z = 0`.
pub fn panel_front(size: Vec2, wood: Skin) -> Assembly {
    let mut all = Assembly::new();
    let mut dice = Dice::new(size.x.to_bits() ^ size.y.to_bits());
    let wide = 0.062_f32.min(size.y * 0.28);
    all.add(
        wood,
        board(
            Vec3::new(size.x - wide, size.y - wide, 0.012),
            0.0008,
            &mut dice,
        )
        .at(0.0, 0.0, -0.014),
    );
    for side in [-1.0, 1.0] {
        let up = board(Vec3::new(wide, size.y, 0.022), 0.0016, &mut dice);
        all.add(wood, up.at(side * (size.x - wide) / 2.0, 0.0, -0.011));
        let flat = board(
            Vec3::new(size.x - 2.0 * wide + 0.003, wide, 0.0212),
            0.0016,
            &mut dice,
        );
        all.add(wood, flat.at(0.0, side * (size.y - wide) / 2.0, -0.0112));
    }
    all
}

/// A knob on a drawer, towards `z` from the origin.
pub fn knob(radius: f32) -> Mesh {
    let r = radius;
    let line = curve(
        &[
            Vec2::new(r * 0.55, -0.001),
            Vec2::new(r * 0.55, 0.002),
            Vec2::new(r * 0.38, r * 0.5),
            Vec2::new(r * 0.50, r * 0.9),
            Vec2::new(r * 1.0, r * 1.25),
            Vec2::new(r * 0.90, r * 1.7),
            Vec2::new(r * 0.45, r * 1.95),
        ],
        4,
    );
    let mut whole = vec![Vec2::new(0.0, -0.001)];
    whole.extend(line);
    whole.push(Vec2::new(0.0, r * 2.0));
    lathe(&whole, 20, 0.8).placed(Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2))
}

/// A handle like a shell for drawers, 9 cm wide.
pub fn cup_handle() -> Mesh {
    thick_sheet([14, 7], Vec2::new(0.14, 0.05), 0.0015, |p| {
        let turn = (p.x.clamp(-0.02, 1.02) * 180.0).to_radians();
        let lift = (p.y * 90.0).to_radians();
        let (sin, cos) = libm::sincosf(turn);
        let (up, out) = libm::sincosf(lift);
        Vec3::new(
            -0.046 * cos * out.max(0.02),
            0.016 * up - 0.004,
            0.026 * sin * out.max(0.02),
        )
    })
}

/// Which parts a kitchen counter has, from left to right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// A door.
    Door,
    /// Three drawers.
    Drawers,
    /// Nothing: room for a stove, or a sink that comes down in front.
    Gap,
    /// A door that is lower, below a sink of 24 cm.
    Sink,
}

/// Cupboards in a row, 90 cm high with a top of stone, 62 cm deep, with their backs at `z = 0`. They
/// begin at the origin and go to the right. Each has a width.
pub fn counter(units: &[(Unit, f32)], paint: Skin, top: Skin, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let (deep, high) = (0.58, 0.865);
    let mut x = 0.0;
    let mut start = None;
    let mut slabs: Vec<(f32, f32)> = vec![];
    for (kind, wide) in units {
        if matches!(kind, Unit::Gap | Unit::Sink) {
            if let Some(from) = start.take() {
                slabs.push((from, x));
            }
        } else if start.is_none() {
            start = Some(x);
        }
        let middle = x + wide / 2.0;
        let roof = if *kind == Unit::Sink {
            high - 0.215
        } else {
            high
        };
        if *kind != Unit::Gap {
            let body = rounded_between(
                Vec3::new(x + 0.0005, 0.10, 0.002),
                Vec3::new(x + wide - 0.0005, roof, deep - 0.024),
                0.001,
            );
            all.add(paint, body);
            all.add(
                paint,
                rounded_between(
                    Vec3::new(x + 0.0004, 0.0, 0.004),
                    Vec3::new(x + wide - 0.0004, 0.102, deep - 0.075),
                    0.001,
                ),
            );
        }
        let mut front = |low: f32, up: f32, drawer: bool, left: bool| {
            let size = Vec2::new(wide - 0.004, up - low - 0.004);
            let y = (low + up) / 2.0;
            all.include(panel_front(size, paint), at(middle, y, deep));
            if drawer {
                all.add(metal, cup_handle().at(middle, y + 0.004, deep - 0.0005));
            } else {
                let side = if left { 1.0 } else { -1.0 };
                all.add(
                    metal,
                    knob(0.015).at(middle + side * (wide / 2.0 - 0.034), up - 0.085, deep),
                );
            }
        };
        match kind {
            Unit::Door => {
                front(0.10, 0.70, false, (x * 10.0) as i32 % 2 == 0);
                front(0.70, high, true, false);
            }
            Unit::Sink => {
                front(0.10, roof, false, true);
            }
            Unit::Drawers => {
                front(0.10, 0.38, true, false);
                front(0.38, 0.66, true, false);
                front(0.66, high, true, false);
            }
            Unit::Gap => {}
        }
        x += wide;
    }
    if let Some(from) = start.take() {
        slabs.push((from, x));
    }
    for (from, to) in slabs {
        let slab = rounded_between(
            Vec3::new(from - 0.0, high, 0.0),
            Vec3::new(to, high + 0.035, deep + 0.030),
            0.004,
        );
        all.add(top, slab.shifted(Vec2::new(from * 0.7, 0.3)));
    }
    all
}

/// A sink of white clay with a square front, 60 x 45 cm and 25 cm high: its upper edge is at the
/// origin, in the middle.
pub fn butler_sink(clay: Skin, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let (x, z, h) = (0.598, 0.46, 0.25);
    let ring = |y: f32, less: f32, radius: f32| Ring::new(y, x - less, z - less, radius);
    let rings = [
        Ring::point(-h),
        ring(-h, 0.02, 0.012),
        ring(-h + 0.004, 0.006, 0.016),
        ring(-h + 0.012, 0.0, 0.018),
        ring(-0.010, 0.0, 0.018),
        ring(-0.003, 0.005, 0.016),
        ring(0.0, 0.018, 0.012),
        ring(0.0, 0.046, 0.030),
        ring(-0.003, 0.058, 0.030),
        ring(-0.012, 0.064, 0.030),
        ring(-h + 0.060, 0.074, 0.032),
        ring(-h + 0.040, 0.084, 0.036),
        ring(-h + 0.031, 0.110, 0.040),
        ring(-h + 0.028, 0.150, 0.040),
        Ring::new(-h + 0.024, 0.09, 0.09, 0.045),
        Ring::point(-h + 0.024),
    ];
    all.add(clay, loft(&rings, 5, 0.9));
    let drain = [
        [0.0, 0.0],
        [0.040, 0.0],
        [0.042, 0.002],
        [0.038, 0.004],
        [0.026, 0.002],
        [0.0, 0.002],
    ]
    .map(Vec2::from);
    all.add(metal, lathe(&drain, 28, 0.6).at(0.0, -h + 0.0235, 0.0));
    all
}

/// A tap for a kitchen or a basin with a high bow and two handles, on a top at the origin. The water
/// comes out `reach` metres towards `z`.
pub fn tap(reach: f32, high: f32, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let base = [
        [0.0, 0.0],
        [0.026, 0.0],
        [0.027, 0.004],
        [0.020, 0.010],
        [0.015, 0.020],
        [0.015, 0.050],
        [0.018, 0.055],
        [0.012, 0.064],
        [0.0, 0.064],
    ]
    .map(Vec2::from);
    all.add(metal, lathe(&base, 28, 0.6));
    let r = reach / 2.0;
    let mut path = vec![Vec3::Y * 0.05];
    path.extend((0..=16).map(|i| {
        let (sin, cos) = libm::sincosf(std::f32::consts::PI * (1.0 - i as f32 / 16.0));
        Vec3::new(0.0, high - r + r * sin, r + r * cos)
    }));
    path.push(Vec3::new(0.0, high - r - 0.035, reach));
    all.add(metal, tube(&path, |_| 0.0095, 18));
    let nose = [
        [0.0, 0.0],
        [0.0115, 0.0],
        [0.0125, 0.002],
        [0.0125, 0.018],
        [0.0095, 0.022],
        [0.0, 0.022],
    ]
    .map(Vec2::from);
    all.add(
        metal,
        lathe(&nose, 24, 0.5).at(0.0, high - r - 0.050, reach),
    );
    for side in [-1.0_f32, 1.0] {
        all.add(metal, lathe(&base, 28, 0.6).at(side * 0.10, 0.0, 0.0));
        let hub = Vec3::new(side * 0.10, 0.070, 0.0);
        for turn in 0..2 {
            let (sin, cos) = libm::sincosf(0.4 + turn as f32 * std::f32::consts::FRAC_PI_2);
            let along = Vec3::new(cos, 0.0, sin) * 0.031;
            all.add(
                metal,
                tube(
                    &[
                        hub - along,
                        hub - along * 0.7,
                        hub,
                        hub + along * 0.7,
                        hub + along,
                    ],
                    |t| 0.0042 + 0.0028 * (2.0 * t - 1.0).abs(),
                    10,
                ),
            );
        }
        all.add(
            metal,
            lathe(
                &[
                    [0.0, 0.062],
                    [0.008, 0.062],
                    [0.009, 0.078],
                    [0.006, 0.083],
                    [0.0, 0.084],
                ]
                .map(Vec2::from),
                16,
                0.6,
            )
            .at(side * 0.10, 0.0, 0.0),
        );
    }
    let bar = [Vec3::new(-0.10, 0.034, 0.0), Vec3::new(0.10, 0.034, 0.0)];
    all.add(metal, tube(&bar, |_| 0.008, 14));
    all
}

/// Half the length and width of the water in a [`bathtub`], and its height.
pub const BATH: Vec3 = Vec3::new(0.69, 0.43, 0.262);

/// A tub that stands on four feet, 1.72 m long along `x` and 78 cm wide. `outside` is its paint, and
/// `inside` the white enamel. Returns it, and a closed body for the water in it.
pub fn bathtub(outside: Skin, inside: Skin, metal: Skin) -> (Assembly, Mesh) {
    let mut all = Assembly::new();
    let ring = |y: f32, x: f32, z: f32| Ring::new(y, x, z, z / 2.0);
    // Outside, up to below the rim, and a bit inwards, so that it is closed.
    let outer = [
        Ring::point(0.150),
        ring(0.150, 0.90, 0.34),
        ring(0.156, 1.06, 0.44),
        ring(0.180, 1.22, 0.54),
        ring(0.240, 1.38, 0.62),
        ring(0.340, 1.48, 0.66),
        ring(0.460, 1.55, 0.685),
        ring(0.566, 1.61, 0.72),
        ring(0.566, 1.56, 0.67),
        ring(0.470, 1.515, 0.650),
        ring(0.345, 1.445, 0.625),
        ring(0.245, 1.345, 0.585),
        ring(0.186, 1.20, 0.52),
        ring(0.162, 1.05, 0.43),
        ring(0.157, 0.90, 0.33),
        Ring::point(0.157),
    ];
    all.add(outside, loft(&outer, 14, 0.8));
    let inner = [
        Ring::point(0.158),
        ring(0.158, 0.88, 0.32),
        ring(0.163, 1.03, 0.42),
        ring(0.188, 1.18, 0.51),
        ring(0.247, 1.325, 0.575),
        ring(0.347, 1.425, 0.615),
        ring(0.472, 1.500, 0.635),
        ring(0.5665, 1.530, 0.640),
        // The rolled rim.
        ring(0.567, 1.650, 0.740),
        ring(0.572, 1.690, 0.775),
        ring(0.584, 1.715, 0.795),
        ring(0.598, 1.705, 0.788),
        ring(0.606, 1.670, 0.755),
        ring(0.604, 1.620, 0.712),
        ring(0.590, 1.570, 0.672),
        ring(0.560, 1.530, 0.640),
        ring(0.470, 1.480, 0.610),
        ring(0.350, 1.400, 0.590),
        ring(0.255, 1.290, 0.545),
        ring(0.200, 1.140, 0.470),
        ring(0.180, 0.980, 0.370),
        ring(0.174, 0.80, 0.24),
        ring(0.172, 0.40, 0.10),
        Ring::point(0.172),
    ];
    all.add(inside, loft(&inner, 14, 0.8));
    // Water up to 47 cm: a bit into the enamel on all sides.
    let grow = 0.004;
    let water = [
        Ring::point(0.170),
        ring(0.170, 0.40, 0.10),
        ring(0.172, 0.80 + grow, 0.24 + grow),
        ring(0.178, 0.98 + grow, 0.37 + grow),
        ring(0.198, 1.140 + grow, 0.470 + grow),
        ring(0.253, 1.290 + grow, 0.545 + grow),
        ring(0.350, 1.400 + grow, 0.590 + grow),
        ring(0.470, 1.480 + grow, 0.610 + grow),
        Ring::point(0.470),
    ];
    let foot = curve(
        &[
            Vec3::new(0.0, 0.215, -0.09),
            Vec3::new(0.0, 0.175, -0.01),
            Vec3::new(0.0, 0.105, 0.040),
            Vec3::new(0.0, 0.030, 0.056),
        ],
        6,
    );
    let foot = Mesh::joined([
        tube(&foot, |t| 0.028 - 0.012 * libm::sinf(t * 3.0), 14),
        lathe(
            &[
                [0.0, 0.0],
                [0.024, 0.0],
                [0.031, 0.012],
                [0.024, 0.030],
                [0.0, 0.036],
            ]
            .map(Vec2::from),
            18,
            1.0,
        )
        .at(0.0, 0.0, 0.050),
    ]);
    for (x, z) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0_f32)] {
        let turn = if z > 0.0 { x * 32.0 } else { 180.0 - x * 32.0 };
        all.add(
            metal,
            foot.clone().placed(turned(x * 0.50, 0.0, z * 0.21, turn)),
        );
    }
    (all, loft(&water, 14, 0.5))
}

/// A basin to wash in, on a foot of the same clay, 80 cm high with its back at `z = 0`.
pub fn washbasin(clay: Skin, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let z = 0.245;
    let ring = |y: f32, x: f32, d: f32, r: f32| Ring::new(y, x, d, r).moved(0.0, z);
    let rings = [
        Ring::point(0.60).moved(0.0, z - 0.06),
        ring(0.60, 0.18, 0.16, 0.07).moved(0.0, -0.06),
        ring(0.64, 0.24, 0.20, 0.08).moved(0.0, -0.05),
        ring(0.70, 0.44, 0.34, 0.14).moved(0.0, -0.02),
        ring(0.745, 0.57, 0.44, 0.14),
        ring(0.765, 0.60, 0.475, 0.12),
        ring(0.790, 0.61, 0.485, 0.11),
        ring(0.805, 0.60, 0.476, 0.11),
        ring(0.810, 0.585, 0.460, 0.10),
        ring(0.806, 0.46, 0.310, 0.13).moved(0.0, 0.035),
        ring(0.796, 0.43, 0.285, 0.13).moved(0.0, 0.035),
        ring(0.750, 0.39, 0.250, 0.12).moved(0.0, 0.035),
        ring(0.700, 0.31, 0.190, 0.09).moved(0.0, 0.035),
        ring(0.672, 0.18, 0.110, 0.05).moved(0.0, 0.035),
        ring(0.664, 0.05, 0.050, 0.025).moved(0.0, 0.035),
        Ring::point(0.664).moved(0.0, z + 0.035),
    ];
    all.add(clay, loft(&rings, 8, 1.0));
    let foot = [
        Ring::point(0.0),
        Ring::new(0.0, 0.25, 0.22, 0.05),
        Ring::new(0.02, 0.25, 0.22, 0.05),
        Ring::new(0.05, 0.20, 0.18, 0.05),
        Ring::new(0.30, 0.155, 0.145, 0.05),
        Ring::new(0.55, 0.175, 0.155, 0.05),
        Ring::new(0.63, 0.20, 0.17, 0.05),
        Ring::point(0.63),
    ]
    .map(|ring| ring.moved(0.0, z - 0.06));
    all.add(clay, loft(&foot, 6, 0.8));
    let drain = [
        [0.0, 0.0],
        [0.022, 0.0],
        [0.024, 0.0015],
        [0.021, 0.003],
        [0.0, 0.002],
    ]
    .map(Vec2::from);
    all.add(metal, lathe(&drain, 24, 0.6).at(0.0, 0.6636, z + 0.035));
    all.include(tap(0.13, 0.17, metal), at(0.0, 0.807, 0.055));
    all
}

/// A glass on a stem for wine, 21 cm high. It is a closed body of real glass, 1.1 mm thick.
pub fn wine_glass() -> Mesh {
    let mut line = vec![Vec2::new(0.0, 0.0015)];
    line.extend(curve(
        &[
            Vec2::new(0.034, 0.0002),
            Vec2::new(0.0352, 0.0010),
            Vec2::new(0.030, 0.0022),
            Vec2::new(0.012, 0.0050),
            Vec2::new(0.0045, 0.0130),
            Vec2::new(0.0036, 0.0400),
            Vec2::new(0.0040, 0.0800),
            Vec2::new(0.0110, 0.0950),
            Vec2::new(0.0310, 0.1130),
            Vec2::new(0.0400, 0.1370),
            Vec2::new(0.0385, 0.1650),
            Vec2::new(0.0330, 0.2060),
            Vec2::new(0.0324, 0.2085),
            Vec2::new(0.0318, 0.2060),
            Vec2::new(0.0373, 0.1650),
            Vec2::new(0.0388, 0.1370),
            Vec2::new(0.0298, 0.1145),
            Vec2::new(0.0100, 0.0985),
        ],
        4,
    ));
    line.push(Vec2::new(0.0, 0.0965));
    lathe(&line, 40, 1.2)
}

/// Wine in a [`wine_glass`], with a gap of air as thin as a hair between them.
pub fn wine() -> Mesh {
    let mut line = vec![Vec2::new(0.0, 0.0969)];
    line.extend(curve(
        &[
            Vec2::new(0.0096, 0.0989),
            Vec2::new(0.0293, 0.1149),
            Vec2::new(0.0384, 0.1370),
            Vec2::new(0.0385, 0.1420),
        ],
        4,
    ));
    line.push(Vec2::new(0.0, 0.1420));
    lathe(&line, 40, 0.9)
}

/// A glass without a stem, 9.5 cm high, with a thick floor.
pub fn tumbler() -> Mesh {
    let line = [
        [0.0, 0.0],
        [0.030, 0.0],
        [0.0325, 0.002],
        [0.0385, 0.093],
        [0.0380, 0.095],
        [0.0368, 0.0945],
        [0.0318, 0.014],
        [0.028, 0.0105],
        [0.0, 0.010],
    ]
    .map(Vec2::from);
    lathe(&line, 40, 0.7)
}

/// A bottle of glass, 30 cm high.
pub fn bottle() -> Mesh {
    let outside = curve(
        &[
            Vec2::new(0.034, 0.0005),
            Vec2::new(0.0375, 0.006),
            Vec2::new(0.0375, 0.09),
            Vec2::new(0.0375, 0.175),
            Vec2::new(0.032, 0.205),
            Vec2::new(0.0165, 0.235),
            Vec2::new(0.0145, 0.265),
            Vec2::new(0.0145, 0.288),
        ],
        4,
    );
    let mut line = vec![Vec2::new(0.0, 0.014), Vec2::new(0.018, 0.004)];
    line.extend(&outside);
    line.extend(
        [
            [0.0165, 0.289],
            [0.0168, 0.296],
            [0.0150, 0.299],
            [0.0105, 0.299],
            [0.0102, 0.290],
        ]
        .map(Vec2::from),
    );
    line.extend(
        outside
            .iter()
            .rev()
            .skip(1)
            .filter(|p| p.y > 0.008)
            .map(|p| Vec2::new(p.x - 0.0035, p.y)),
    );
    line.extend([
        Vec2::new(0.030, 0.0085),
        Vec2::new(0.016, 0.009),
        Vec2::new(0.0, 0.018),
    ]);
    lathe(&line, 40, 0.7)
}

/// A pan of metal, `radius` metres wide, with a long handle towards `x`.
pub fn pan(radius: f32, high: f32, metal: Skin, handle: Skin) -> Assembly {
    let mut all = Assembly::new();
    let r = radius;
    let mut line = vec![Vec2::ZERO];
    line.extend([
        Vec2::new(r * 0.90, 0.0),
        Vec2::new(r * 0.955, 0.002),
        Vec2::new(r * 0.985, 0.008),
        Vec2::new(r, high),
        Vec2::new(r + 0.004, high + 0.003),
    ]);
    all.add(metal, shell(&line, 0.002, 48, 0.7));
    let grip = curve(
        &[
            Vec3::new(r * 0.985, high * 0.72, 0.0),
            Vec3::new(r + 0.05, high * 0.85, 0.0),
            Vec3::new(r + 0.12, high + 0.012, 0.0),
            Vec3::new(r + 0.21, high + 0.018, 0.0),
        ],
        6,
    );
    let flat: Vec<Vec2> = circle(1.0, 12)
        .iter()
        .map(|p| *p * Vec2::new(0.0095, 0.0042))
        .collect();
    all.add(handle, sweep(&grip, &flat, Vec3::Y, 0.8));
    all.add(
        handle,
        ring_standing(0.011, 0.0025).at(r + 0.220, high + 0.018, 0.0),
    );
    for z in [-0.012, 0.012] {
        let rivet = lathe(
            &[[0.0, 0.0], [0.005, 0.0], [0.004, 0.002], [0.0, 0.003]].map(Vec2::from),
            12,
            0.9,
        );
        let out = Affine3A::from_rotation_translation(
            Quat::from_rotation_z(-1.45),
            Vec3::new(r * 0.982, high * 0.66, z),
        );
        all.add(handle, rivet.placed(out));
    }
    all
}

fn ring_standing(radius: f32, thick: f32) -> Mesh {
    crate::craft::lamps::ring(radius, thick, 20, 8)
}

/// A pot with two handles and a lid.
pub fn pot(radius: f32, high: f32, metal: Skin, handle: Skin) -> Assembly {
    let mut all = Assembly::new();
    let r = radius;
    let line = [
        [0.0, 0.0],
        [r * 0.93, 0.0],
        [r * 0.98, 0.004],
        [r, 0.014],
        [r, high],
        [r - 0.003, high + 0.001],
        [r - 0.003, 0.016],
        [0.0, 0.004],
    ]
    .map(Vec2::from);
    all.add(metal, lathe(&line, 48, 0.7));
    let lid = [
        [0.0, high + 0.030],
        [r * 0.6, high + 0.020],
        [r * 0.93, high + 0.006],
        [r + 0.004, high + 0.0015],
        [r + 0.004, high + 0.005],
        [r * 0.94, high + 0.010],
        [r * 0.6, high + 0.024],
        [0.0, high + 0.034],
    ]
    .map(Vec2::from);
    all.add(metal, lathe(&lid, 48, 0.8));
    let top = knob(0.014).placed(
        at(0.0, high + 0.032, 0.0) * Affine3A::from_rotation_x(-std::f32::consts::FRAC_PI_2),
    );
    all.add(handle, top);
    for side in [-1.0_f32, 1.0] {
        let bow = curve(
            &[
                Vec3::new(side * (r - 0.002), high * 0.78, -0.036),
                Vec3::new(side * (r + 0.026), high * 0.82, -0.030),
                Vec3::new(side * (r + 0.036), high * 0.83, 0.0),
                Vec3::new(side * (r + 0.026), high * 0.82, 0.030),
                Vec3::new(side * (r - 0.002), high * 0.78, 0.036),
            ],
            5,
        );
        all.add(handle, tube(&bow, |_| 0.0045, 10));
    }
    all
}

/// A kettle with a spout towards `x`.
pub fn kettle(metal: Skin, handle: Skin) -> Assembly {
    let mut all = Assembly::new();
    let mut line = vec![Vec2::ZERO];
    line.extend(curve(
        &[
            Vec2::new(0.092, 0.0),
            Vec2::new(0.100, 0.010),
            Vec2::new(0.102, 0.045),
            Vec2::new(0.088, 0.095),
            Vec2::new(0.056, 0.130),
            Vec2::new(0.042, 0.136),
            Vec2::new(0.040, 0.142),
            Vec2::new(0.014, 0.150),
            Vec2::new(0.008, 0.158),
            Vec2::new(0.015, 0.170),
            Vec2::new(0.008, 0.180),
        ],
        4,
    ));
    line.push(Vec2::new(0.0, 0.181));
    all.add(metal, lathe(&line, 48, 0.9));
    let spout = curve(
        &[
            Vec3::new(0.080, 0.050, 0.0),
            Vec3::new(0.115, 0.075, 0.0),
            Vec3::new(0.135, 0.115, 0.0),
            Vec3::new(0.158, 0.138, 0.0),
        ],
        6,
    );
    all.add(metal, tube(&spout, |t| 0.021 - 0.011 * t, 16));
    let bow = curve(
        &[
            Vec3::new(-0.062, 0.112, 0.0),
            Vec3::new(-0.078, 0.180, 0.0),
            Vec3::new(-0.040, 0.232, 0.0),
            Vec3::new(0.040, 0.232, 0.0),
            Vec3::new(0.076, 0.180, 0.0),
            Vec3::new(0.060, 0.114, 0.0),
        ],
        5,
    );
    all.add(
        handle,
        tube(
            &bow,
            |t| 0.0045 + 0.005 * libm::sinf(t * std::f32::consts::PI),
            12,
        ),
    );
    all
}

/// A bowl, `radius` metres wide.
pub fn bowl(radius: f32, high: f32) -> Mesh {
    let r = radius;
    let mut line = vec![
        Vec2::ZERO,
        Vec2::new(r * 0.42, 0.0),
        Vec2::new(r * 0.44, high * 0.06),
    ];
    line.extend(curve(
        &[
            Vec2::new(r * 0.42, high * 0.10),
            Vec2::new(r * 0.68, high * 0.28),
            Vec2::new(r * 0.90, high * 0.60),
            Vec2::new(r, high),
        ],
        5,
    ));
    shell(&line, 0.004, 48, 0.8)
}

/// A plate, `radius` metres wide.
pub fn plate(radius: f32) -> Mesh {
    let r = radius;
    let line = [
        Vec2::ZERO,
        Vec2::new(r * 0.58, 0.0),
        Vec2::new(r * 0.60, 0.004),
        Vec2::new(r * 0.68, 0.007),
        Vec2::new(r * 0.74, 0.013),
        Vec2::new(r * 0.98, 0.021),
        Vec2::new(r, 0.023),
    ];
    shell(&line, 0.0035, 56, 0.8)
}

/// A cup with a handle towards `x`, 8.5 cm high, or lower for coffee.
pub fn cup(radius: f32, high: f32) -> Mesh {
    let r = radius;
    let mut line = vec![
        Vec2::ZERO,
        Vec2::new(r * 0.62, 0.0),
        Vec2::new(r * 0.64, 0.004),
    ];
    line.extend(curve(
        &[
            Vec2::new(r * 0.70, 0.006),
            Vec2::new(r * 0.92, high * 0.30),
            Vec2::new(r * 0.98, high * 0.65),
            Vec2::new(r, high),
        ],
        4,
    ));
    let ear = curve(
        &[
            Vec3::new(r * 0.94, high * 0.80, 0.0),
            Vec3::new(r + 0.022, high * 0.82, 0.0),
            Vec3::new(r + 0.024, high * 0.46, 0.0),
            Vec3::new(r * 0.88, high * 0.26, 0.0),
        ],
        6,
    );
    Mesh::joined([shell(&line, 0.003, 40, 0.8), tube(&ear, |_| 0.0036, 10)])
}

/// A vase, `high` metres high, open above.
pub fn vase(high: f32) -> Mesh {
    let h = high;
    let mut line = vec![Vec2::ZERO];
    line.extend(curve(
        &[
            Vec2::new(h * 0.16, 0.0),
            Vec2::new(h * 0.17, h * 0.02),
            Vec2::new(h * 0.24, h * 0.22),
            Vec2::new(h * 0.27, h * 0.45),
            Vec2::new(h * 0.20, h * 0.70),
            Vec2::new(h * 0.115, h * 0.84),
            Vec2::new(h * 0.11, h * 0.92),
            Vec2::new(h * 0.15, h),
        ],
        6,
    ));
    shell(&line, 0.005, 56, 0.9)
}

/// A frame around a picture or a mirror of `size` metres, which hangs on a wall at `z = 0` with its
/// middle at the origin.
pub fn framed(size: Vec2, wide: f32, frame: Skin, picture: Skin) -> Assembly {
    let mut all = Assembly::new();
    let outline = Moulding::Frame.outline(wide, 0.028 + 0.1 * wide);
    all.add(
        frame,
        around(size - 0.008, &outline, true).placed(at(0.0, -size.y / 2.0 + 0.004, 0.001)),
    );
    all.add(picture, block_with_picture(size, 0.008).at(0.0, 0.0, 0.008));
    all
}

/// A flat box around the origin whose front shows a picture as large as itself.
pub fn block_with_picture(size: Vec2, thick: f32) -> Mesh {
    let mut mesh = rounded(size.extend(thick), 0.0008);
    for (place, point) in mesh.places.iter_mut().zip(&mesh.points) {
        *place = Vec2::new(point.x + size.x / 2.0, size.y / 2.0 - point.y);
    }
    mesh
}

/// A prism of glass with three equal sides of `side` metres, `long` metres along `x`. It lies on one
/// side, with the edges polished off.
pub fn prism(side: f32, long: f32) -> Mesh {
    let high = side * 0.866_025_4;
    let corners = [
        Vec2::new(-side / 2.0, 0.0),
        Vec2::new(side / 2.0, 0.0),
        Vec2::new(0.0, high),
    ];
    let cut = 0.0008;
    let mut outline = vec![];
    for i in 0..3 {
        let (a, b, c) = (corners[(i + 2) % 3], corners[i], corners[(i + 1) % 3]);
        outline.push(b + (a - b).normalize() * cut);
        outline.push(b + (c - b).normalize() * cut);
    }
    extrude(&outline, long, 0.01).turned_by(90.0)
}

/// A towel that hangs over a rail of `radius` at the origin along `x`, `size` wide and long. It is a
/// thick sheet.
pub fn towel(size: Vec2, radius: f32, seed: u32) -> Mesh {
    let mut dice = Dice::new(seed);
    let (a, b) = (dice.unit() * 6.0, dice.unit() * 6.0);
    let bend = std::f32::consts::PI * radius;
    let (front, back) = (size.y * 0.56, size.y * 0.44 - bend);
    thick_sheet([18, 40], size, 0.005, |p| {
        let s = p.y * size.y;
        let wave =
            |low: f32| 0.006 * low * (libm::sinf(p.x * 9.0 + a) + 0.6 * libm::sinf(p.x * 17.0 + b));
        let x = (p.x - 0.5) * size.x;
        if s < front {
            let low = 1.0 - s / front;
            Vec3::new(
                x * (1.0 - 0.03 * low),
                s - front,
                radius + 0.004 * low + wave(low),
            )
        } else if s < front + bend {
            let turn = (s - front) / radius;
            Vec3::new(x, radius * libm::sinf(turn), radius * libm::cosf(turn))
        } else {
            let low = (s - front - bend) / back;
            Vec3::new(
                x * (1.0 - 0.03 * low),
                front + bend - s,
                -radius - wave(low) * 0.5,
            )
        }
    })
}

/// A folded towel, `size` wide, high and deep.
pub fn folded(size: Vec3, layers: u32) -> Mesh {
    let each = size.y / layers as f32;
    Mesh::joined((0..layers).map(|i| {
        let edge = (each * 0.48).min(0.012);
        soft(
            Vec3::new(
                size.x - 0.004 * (i % 2) as f32,
                each - 0.0005,
                size.z - 0.006 * (i % 3) as f32,
            ),
            edge,
            0.002,
            i,
        )
        .at(0.0, (i as f32 + 0.5) * each, 0.0)
    }))
}

/// Logs for a fire, `count` of them, piled up behind each other along `z`, each `long` metres.
pub fn logs(count: u32, wide: f32, long: f32, bark: Skin, cut: Skin, seed: u32) -> Assembly {
    let mut all = Assembly::new();
    let mut dice = Dice::new(seed);
    // Rows of circles that lie in the gaps of the ones below.
    let radius = 0.052;
    let across = (wide / (2.0 * radius)) as u32;
    let mut left = count;
    let mut row = 0;
    while left > 0 {
        let here = (across - row % 2).min(left);
        for i in 0..here {
            let r = radius * dice.within(0.80, 0.99);
            let x = (i as f32 + 0.5 + 0.5 * (row % 2) as f32) * 2.0 * radius - wide / 2.0;
            let y = radius + row as f32 * radius * 1.74;
            let bumps: Vec<Vec2> = (0..14)
                .map(|k| {
                    let (sin, cos) = libm::sincosf(k as f32 / 14.0 * std::f32::consts::TAU);
                    Vec2::new(cos, sin) * r * dice.within(0.92, 1.0)
                })
                .collect();
            let z = dice.about(0.03);
            let turn = Affine3A::from_rotation_z(dice.unit() * 6.0);
            let place = at(x, y, z) * turn;
            let mut one = extrude(&bumps, long, 0.9);
            let ends: Vec<Vec2> = bumps.iter().map(|p| *p * 0.93).collect();
            for (at, normal) in one.places.iter_mut().zip(&one.normals) {
                if normal.z.abs() < 0.5 {
                    *at = at.perp() * Vec2::new(1.0, 1.0);
                }
            }
            all.add(bark, one.placed(place));
            all.add(cut, extrude(&ends, long + 0.003, 0.3).placed(place));
        }
        left -= here;
        row += 1;
    }
    all
}

/// Fruit: an apple with its stem, 7.5 cm wide.
pub fn apple() -> Mesh {
    let mut line = vec![Vec2::new(0.0, 0.006)];
    line.extend(curve(
        &[
            Vec2::new(0.010, 0.0015),
            Vec2::new(0.020, 0.002),
            Vec2::new(0.034, 0.022),
            Vec2::new(0.0375, 0.042),
            Vec2::new(0.031, 0.062),
            Vec2::new(0.016, 0.069),
            Vec2::new(0.006, 0.064),
        ],
        4,
    ));
    line.push(Vec2::new(0.0, 0.058));
    let stem = curve(
        &[
            Vec3::new(0.0, 0.056, 0.0),
            Vec3::new(0.001, 0.070, 0.0),
            Vec3::new(0.005, 0.080, 0.001),
        ],
        4,
    );
    Mesh::joined([
        lathe(&line, 28, 1.2),
        tube(&stem, |t| 0.0012 + 0.0006 * t, 6),
    ])
}

/// A lemon that lies along `x`, 8.5 cm long.
pub fn lemon() -> Mesh {
    let mut line = vec![Vec2::new(0.0, -0.044)];
    line.extend(curve(
        &[
            Vec2::new(0.004, -0.042),
            Vec2::new(0.009, -0.034),
            Vec2::new(0.024, -0.020),
            Vec2::new(0.0285, 0.0),
            Vec2::new(0.024, 0.020),
            Vec2::new(0.008, 0.035),
            Vec2::new(0.005, 0.039),
        ],
        4,
    ));
    line.push(Vec2::new(0.0, 0.040));
    lathe(&line, 24, 1.2)
        .placed(at(0.0, 0.0285, 0.0) * Affine3A::from_rotation_z(-std::f32::consts::FRAC_PI_2))
}

/// A globe of the Earth on a foot of wood with a bow of brass, 45 cm high.
pub fn earth_globe(map: Skin, wood: Skin, brass: Skin) -> Assembly {
    let mut all = Assembly::new();
    let r = 0.15;
    let tilt = at(0.0, 0.265, 0.0) * Affine3A::from_rotation_z(-0.41);
    let mut line = crate::craft::shapes::bow(r, -90.0, 90.0, 24);
    line[0].x = 0.0;
    line[24].x = 0.0;
    all.add(map, lathe(&line, 48, 1.0).placed(tilt));
    let bow: Vec<Vec3> = crate::craft::shapes::bow(r + 0.014, -92.0, 92.0, 36)
        .iter()
        .map(|p| Vec3::new(-p.x, p.y, 0.0))
        .collect();
    let flat = crate::craft::shapes::round_rectangle(Vec2::new(0.014, 0.004), 0.0015, 2);
    all.add(brass, sweep(&bow, &flat, Vec3::X, 0.5).placed(tilt));
    all.add(
        brass,
        tube(
            &[Vec3::Y * -(r + 0.022), Vec3::Y * (r + 0.022)],
            |_| 0.003,
            10,
        )
        .placed(tilt),
    );
    let foot = [
        [0.0, 0.0],
        [0.098, 0.0],
        [0.100, 0.008],
        [0.088, 0.020],
        [0.040, 0.030],
        [0.020, 0.046],
        [0.016, 0.070],
        [0.024, 0.082],
        [0.014, 0.094],
        [0.0, 0.104],
    ]
    .map(Vec2::from);
    all.add(wood, lathe(&foot, 36, 0.8));
    all
}

/// A clock on a wall at `z = 0`, `radius` metres wide around the origin. `face` is its white plate,
/// `dark` the hands and lines.
pub fn wall_clock(
    radius: f32,
    hours: f32,
    rim: Skin,
    face: Skin,
    dark: Skin,
    glass: Skin,
) -> Assembly {
    let mut all = Assembly::new();
    let out = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let r = radius;
    let line = [
        [r * 0.90, 0.004],
        [r * 0.97, 0.004],
        [r, 0.010],
        [r, 0.030],
        [r * 0.975, 0.042],
        [r * 0.93, 0.044],
        [r * 0.90, 0.036],
        [r * 0.90, 0.004],
    ]
    .map(Vec2::from);
    all.add(rim, lathe(&line, 64, 0.6).placed(out));
    all.add(
        face,
        lathe(
            &[
                [0.0, 0.001],
                [r * 0.93, 0.001],
                [r * 0.93, 0.012],
                [0.0, 0.012],
            ]
            .map(Vec2::from),
            64,
            0.3,
        )
        .placed(out),
    );
    for i in 0..60 {
        let long = if i % 5 == 0 { 0.11 } else { 0.04 } * r;
        let wide = if i % 5 == 0 { 0.024 } else { 0.008 } * r;
        let turn = Affine3A::from_rotation_z(-(i as f32) * 6.0_f32.to_radians());
        let mark = rounded(Vec3::new(wide, long, 0.0012), 0.0003);
        all.add(
            dark,
            mark.placed(turn * at(0.0, r * 0.86 - long / 2.0, 0.0124)),
        );
    }
    let hand = |long: f32, wide: f32, turn: f32, z: f32| {
        rounded(Vec3::new(wide, long * 1.18, 0.0012), 0.0004)
            .placed(Affine3A::from_rotation_z(-turn) * at(0.0, long * 0.41, z))
    };
    let tau = std::f32::consts::TAU;
    all.add(dark, hand(r * 0.50, r * 0.040, hours / 12.0 * tau, 0.0165));
    all.add(dark, hand(r * 0.76, r * 0.028, hours * tau, 0.0190));
    all.add(
        dark,
        lathe(
            &[
                [0.0, 0.011],
                [r * 0.04, 0.011],
                [r * 0.04, 0.022],
                [0.0, 0.023],
            ]
            .map(Vec2::from),
            20,
            0.4,
        )
        .placed(out),
    );
    all.add(
        glass,
        lathe(
            &[Vec2::new(r * 0.90, 0.034), Vec2::new(0.0, 0.034)],
            64,
            0.3,
        )
        .placed(out),
    );
    all
}

/// A stool with three legs and a round seat, `high` metres high.
pub fn stool(high: f32, wood: Skin) -> Assembly {
    let mut all = Assembly::new();
    let seat = [
        [0.0, high - 0.034],
        [0.150, high - 0.034],
        [0.166, high - 0.024],
        [0.168, high - 0.012],
        [0.160, high - 0.002],
        [0.130, high - 0.003],
        [0.0, high - 0.009],
    ]
    .map(Vec2::from);
    let mut top = lathe(&seat, 48, 0.8);
    for (place, point) in top.places.iter_mut().zip(&top.points) {
        *place = Vec2::new(point.x + 0.3, point.z + 0.225);
    }
    all.add(wood, top);
    for i in 0..3 {
        let (sin, cos) = libm::sincosf(i as f32 / 3.0 * std::f32::consts::TAU + 0.5);
        let to = Vec3::new(sin * 0.185, 0.006, cos * 0.185);
        let from = Vec3::new(sin * 0.095, high - 0.020, cos * 0.095);
        all.add(
            wood,
            tube(
                &[from, from.lerp(to, 0.45), to],
                |t| 0.013 + 0.007 * libm::sinf(t * std::f32::consts::PI),
                14,
            ),
        );
        let (sin2, cos2) = libm::sincosf((i + 1) as f32 / 3.0 * std::f32::consts::TAU + 0.5);
        let rung = |s: f32, c: f32| Vec3::new(s * 0.150, high * 0.36, c * 0.150);
        all.add(
            wood,
            tube(&[rung(sin, cos), rung(sin2, cos2)], |_| 0.0085, 10),
        );
    }
    all
}

/// A sheet of paper that lies at the origin, with a corner that lifts. It is a sheet.
pub fn page(size: Vec2, seed: u32) -> Mesh {
    let mut dice = Dice::new(seed);
    let lift = dice.within(0.002, 0.012);
    thick_sheet([8, 10], size, 0.00015, |p| {
        let q = p - 0.5;
        let up = 0.0006 + lift * libm::powf(p.x * p.y, 4.0) + 0.0012 * libm::powf(1.0 - p.x, 6.0);
        Vec3::new(q.x * size.x, up, -q.y * size.y)
    })
}

/// A strip of metal along `z` whose width and height change on its way. Both get how far along it is,
/// from 0 to 1, and the height also how far from its middle, from -1 to 1.
fn strip(
    long: f32,
    pieces: u32,
    wide: impl Fn(f32) -> f32,
    high: impl Fn(f32, f32) -> f32,
) -> Mesh {
    thick_sheet([6, pieces], Vec2::new(0.1, long), 0.0016, |p| {
        let side = 2.0 * p.x - 1.0;
        let x = 0.5 * wide(p.y) * side;
        Vec3::new(x, 0.0016 + high(p.y, side), long * (0.5 - p.y))
    })
}

/// How high the handle of cutlery is over the table: it touches it at its end and at its neck.
fn handle(t: f32) -> f32 {
    let s = libm::sinf(std::f32::consts::PI * (t / 0.62).min(1.0));
    0.0045 * s
}

/// A knife that lies along `z`, with its blade towards `-z` and its edge to the left.
pub fn knife() -> Mesh {
    let long = 0.225;
    thick_sheet([6, 40], Vec2::new(0.1, long), 0.0018, |p| {
        let t = p.y;
        // The handle, then the blade with a round tip.
        let (left, right) = if t < 0.45 {
            let w = 0.0065 + 0.0025 * libm::sinf(std::f32::consts::PI * (1.0 - t / 0.45) * 0.55);
            (-w, w)
        } else {
            let s = (t - 0.45) / 0.55;
            let grow = (s / 0.08).min(1.0);
            let tip = libm::sqrtf((1.0 - libm::powf(((s - 0.72) / 0.28).max(0.0), 2.0)).max(0.0));
            (-0.0065 - 0.0045 * grow * tip + 0.0075 * (1.0 - tip), 0.0065)
        };
        let up = if t < 0.45 { 0.0012 } else { 0.0 };
        let x = left + (right - left) * p.x;
        let lens = 1.0 - (2.0 * p.x - 1.0) * (2.0 * p.x - 1.0);
        Vec3::new(x, 0.0018 + up * lens, long * (0.5 - t))
    })
}

/// A fork that lies along `z`, with its four tines towards `-z`.
pub fn fork() -> Mesh {
    let long = 0.150;
    let body = strip(
        long,
        36,
        |t| {
            let neck = 0.0058 + 0.0085 * libm::powf(((0.35 - t) / 0.35).max(0.0), 1.4);
            let head = libm::sinf(std::f32::consts::FRAC_PI_2 * ((t - 0.72) / 0.28).max(0.0));
            neck + 0.0185 * head
        },
        |t, _| handle(t) + 0.006 * libm::powf(((t - 0.62) / 0.38).max(0.0), 1.5),
    );
    let mut parts = vec![body.at(0.0, 0.0, 0.025)];
    for i in 0..4 {
        let x = (i as f32 - 1.5) * 0.0062;
        let path = curve(
            &[
                Vec3::new(x, 0.0066, -0.0480),
                Vec3::new(x, 0.0060, -0.066),
                Vec3::new(x, 0.0042, -0.084),
                Vec3::new(x, 0.0060, -0.102),
            ],
            4,
        );
        parts.push(tube(&path, |t| 0.0014 - 0.0007 * t * t, 8));
    }
    Mesh::joined(parts)
}

/// A spoon that lies along `z`, with its bowl towards `-z`.
pub fn spoon() -> Mesh {
    let long = 0.195;
    strip(
        long,
        48,
        |t| {
            let neck = 0.0052 + 0.0090 * libm::powf(((0.35 - t) / 0.35).max(0.0), 1.4);
            let s = (t - 0.70) / 0.30;
            let bowl = if s > 0.0 {
                libm::sqrtf((1.0 - (2.0 * s - 1.0) * (2.0 * s - 1.0)).max(0.0))
            } else {
                0.0
            };
            (neck * (1.0 - s.max(0.0))).max(0.0408 * bowl).max(0.0080)
        },
        |t, side| {
            let s = ((t - 0.70) / 0.30).clamp(0.0, 1.0);
            let deep = 4.0 * s * (1.0 - s);
            handle(t) + 0.0075 * (1.0 - deep * (1.0 - side * side)) * smooth(0.0, 0.25, s)
        },
    )
}

/// A clock in a tall case that stands on the floor, 2.1 m high, at some hour. Its back is at `z = 0`.
pub fn long_clock(
    hours: f32,
    wood: Skin,
    face: Skin,
    dark: Skin,
    brass: Skin,
    glass: Skin,
) -> Assembly {
    let mut all = Assembly::new();
    let mut part = |low: [f32; 3], high: [f32; 3], edge: f32| {
        all.add(
            wood,
            rounded_between(Vec3::from(low), Vec3::from(high), edge),
        );
    };
    part([-0.27, 0.0, 0.0], [0.27, 0.10, 0.27], 0.006);
    part([-0.25, 0.0995, 0.001], [0.25, 0.55, 0.25], 0.004);
    part([-0.265, 0.55, 0.0005], [0.265, 0.58, 0.265], 0.008);
    // The case of the pendulum is open in front, behind a pane.
    part([-0.17, 0.5795, 0.001], [0.17, 1.52, 0.02], 0.002);
    part([-0.17, 0.5798, 0.0195], [-0.13, 1.5195, 0.19], 0.003);
    part([0.13, 0.5798, 0.0195], [0.17, 1.5195, 0.19], 0.003);
    part([-0.1295, 0.5799, 0.15], [0.1295, 0.64, 0.188], 0.002);
    part([-0.1295, 1.45, 0.15], [0.1295, 1.5197, 0.188], 0.002);
    part([-0.265, 1.52, 0.0005], [0.265, 1.55, 0.265], 0.008);
    part([-0.25, 1.5495, 0.001], [0.25, 2.00, 0.22], 0.004);
    part([-0.27, 2.00, 0.0005], [0.27, 2.03, 0.27], 0.008);
    part([-0.20, 2.0295, 0.001], [0.20, 2.07, 0.21], 0.012);
    for x in [-0.22, 0.22] {
        all.add(brass, crate::craft::lamps::globe(0.022).at(x, 2.052, 0.21));
    }
    all.include(
        wall_clock(0.18, hours, brass, face, dark, glass),
        at(0.0, 1.775, 0.2195),
    );
    all.add(
        glass,
        Mesh::wall(Vec2::new(0.262, 0.812), 1.0).at(0.0, 1.045, 0.17),
    );
    let rod = [Vec3::new(0.0, 1.50, 0.09), Vec3::new(0.02, 0.83, 0.09)];
    all.add(brass, tube(&rod, |_| 0.0035, 8));
    let bob = [
        [0.0, -0.012],
        [0.05, -0.006],
        [0.062, 0.0],
        [0.05, 0.006],
        [0.0, 0.012],
    ]
    .map(Vec2::from);
    let out = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    all.add(
        brass,
        lathe(&bob, 40, 0.7).placed(out).at(0.021, 0.80, 0.09),
    );
    for (x, y) in [(-0.075, 1.02), (0.085, 1.16)] {
        let weight = [
            [0.0, 0.0],
            [0.024, 0.0],
            [0.026, 0.004],
            [0.026, 0.20],
            [0.020, 0.21],
            [0.0, 0.212],
        ]
        .map(Vec2::from);
        all.add(brass, lathe(&weight, 28, 0.6).at(x, y, 0.09));
        all.add(
            brass,
            tube(
                &[Vec3::new(x, y + 0.21, 0.09), Vec3::new(x, 1.51, 0.09)],
                |_| 0.0012,
                6,
            ),
        );
    }
    all
}

/// A ladder that leans at a wall, for towels: 1.8 m high, with its foot at `z = 0.4`.
pub fn ladder(wood: Skin) -> Assembly {
    let mut all = Assembly::new();
    let up = |t: f32| Vec3::new(0.0, 1.8 * t, 0.40 - 0.385 * t);
    for side in [-1.0_f32, 1.0] {
        let x = Vec3::X * side * 0.23;
        all.add(
            wood,
            tube(&[up(0.0) + x + Vec3::Y * 0.004, up(1.0) + x], |_| 0.017, 14),
        );
    }
    for i in 0..5 {
        let at = up(0.16 + 0.18 * i as f32);
        let x = Vec3::X * 0.225;
        all.add(wood, tube(&[at - x, at + x], |_| 0.0125, 12));
    }
    all
}
