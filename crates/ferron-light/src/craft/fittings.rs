//! Parts of buildings. `x` goes to the right, `y` up and `z` into the room, and the origin is in the
//! middle of the lower edge unless it says something else.

use glam::{Affine3A, Quat, Vec2, Vec3};

use crate::Mesh;
use crate::craft::kit::{Assembly, at};
use crate::craft::noise::Dice;
use crate::craft::shapes::{
    circle, curve, extrude, lathe, round_rectangle, rounded, rounded_between, sheet, sweep, tube,
};
use crate::craft::{Skin, shapes::fold};

/// Outlines of mouldings. `x` goes away from the wall and `y` up. The wall is at 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moulding {
    /// Along the floor, from 0 up.
    Base,
    /// Below the ceiling, from 0 down.
    Crown,
    /// Around doors and windows: `x` is away from the opening, and `y` off the wall.
    Casing,
    /// A rail for the hand, around its middle.
    Rail,
    /// Around a picture: the same as for a casing.
    Frame,
}

impl Moulding {
    /// The outline in a box of this size.
    pub fn outline(self, wide: f32, high: f32) -> Vec<Vec2> {
        let points: &[[f32; 2]] = match self {
            Self::Base => &[
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.70],
                [0.96, 0.735],
                [0.80, 0.75],
                [0.76, 0.79],
                [0.68, 0.86],
                [0.50, 0.91],
                [0.36, 0.95],
                [0.30, 1.0],
                [0.0, 1.0],
            ],
            Self::Crown => &[
                [0.0, 0.0],
                [0.0, -1.0],
                [0.10, -1.0],
                [0.10, -0.92],
                [0.16, -0.90],
                [0.20, -0.80],
                [0.24, -0.68],
                [0.34, -0.55],
                [0.48, -0.46],
                [0.62, -0.38],
                [0.74, -0.28],
                [0.80, -0.18],
                [0.82, -0.12],
                [0.92, -0.12],
                [0.94, -0.06],
                [1.0, -0.06],
                [1.0, 0.0],
            ],
            Self::Casing => &[
                [0.0, 0.0],
                [0.0, 0.55],
                [0.03, 0.62],
                [0.10, 0.62],
                [0.13, 0.52],
                [0.17, 0.52],
                [0.66, 0.60],
                [0.70, 0.66],
                [0.74, 0.86],
                [0.82, 0.97],
                [0.92, 1.0],
                [1.0, 0.92],
                [1.0, 0.0],
            ],
            Self::Rail => &[
                [0.30, -0.5],
                [0.36, -0.30],
                [0.46, -0.16],
                [0.50, 0.04],
                [0.46, 0.24],
                [0.34, 0.40],
                [0.16, 0.48],
                [0.0, 0.5],
                [-0.16, 0.48],
                [-0.34, 0.40],
                [-0.46, 0.24],
                [-0.50, 0.04],
                [-0.46, -0.16],
                [-0.36, -0.30],
                [-0.30, -0.5],
            ],
            Self::Frame => &[
                [0.0, 0.0],
                [0.0, 0.40],
                [0.05, 0.46],
                [0.12, 0.42],
                [0.18, 0.40],
                [0.30, 0.52],
                [0.46, 0.80],
                [0.56, 0.92],
                [0.68, 1.0],
                [0.82, 0.96],
                [0.90, 0.80],
                [1.0, 0.70],
                [1.0, 0.0],
            ],
        };
        points
            .iter()
            .map(|[x, y]| Vec2::new(x * wide, y * high))
            .collect()
    }
}

/// A moulding along walls. The path goes over the floor, given as `x` and `z`, with the room on its
/// right side: for the walls around a room, from the far left corner to the far right one and on.
pub fn along(path: &[Vec2], y: f32, outline: &[Vec2]) -> Mesh {
    let path: Vec<Vec3> = path.iter().map(|p| Vec3::new(p.x, y, p.y)).collect();
    sweep(&path, outline, Vec3::Y, 0.6)
}

/// A frame around an opening of `size` whose lower left corner is at `x = -size.x / 2`. With `sill`, it
/// goes all around, and without it only up, over and down. The outline goes away from the opening in
/// `x`, and towards `z` in `y`.
pub fn around(size: Vec2, outline: &[Vec2], sill: bool) -> Mesh {
    let x = size.x / 2.0;
    // Going around to the left, seen from the room, the outside is on the right.
    let mut path = vec![
        Vec3::new(x, 0.0, 0.0),
        Vec3::new(x, size.y, 0.0),
        Vec3::new(-x, size.y, 0.0),
        Vec3::new(-x, 0.0, 0.0),
    ];
    if sill {
        path.push(path[0]);
    }
    sweep(&path, outline, Vec3::Z, 0.6)
}

/// A bar of wood from one point to another.
pub fn bar(from: Vec3, to: Vec3, wide: f32, deep: f32, edge: f32) -> Mesh {
    let long = from.distance(to);
    let turn = Quat::from_rotation_arc(Vec3::X, (to - from) / long);
    rounded(Vec3::new(long, wide, deep), edge)
        .placed(Affine3A::from_rotation_translation(turn, (from + to) / 2.0))
}

/// What a window is made of.
#[derive(Clone, Copy, Debug)]
pub struct WindowSkins {
    /// The frame and the bars.
    pub wood: Skin,
    /// The panes: a matter that is thin and clear.
    pub glass: Skin,
    /// Handles and hinges.
    pub metal: Skin,
}

/// One wing of a window or a glass door, `size` wide and high, with its hinges at the origin on the
/// left and `panes` in rows and columns. `foot` is how high a panel of wood at its lower end is.
pub fn wing(size: Vec2, panes: [u32; 2], foot: f32, handle: bool, skins: &WindowSkins) -> Assembly {
    let mut all = Assembly::new();
    let (wide, deep) = (0.058, 0.044);
    let middle = Vec3::new(size.x / 2.0, 0.0, 0.0);
    let inner = Vec2::new(size.x - 2.0 * wide, size.y - 2.0 * wide - foot);
    // The frame, with a soft edge towards the glass.
    let outline = [
        Vec2::new(0.0, -deep * 0.18),
        Vec2::new(0.0, deep * 0.10),
        Vec2::new(wide * 0.10, deep * 0.16),
        Vec2::new(wide * 0.18, deep * 0.36),
        Vec2::new(wide * 0.30, deep * 0.46),
        Vec2::new(wide * 0.38, deep * 0.5),
        Vec2::new(wide * 0.96, deep * 0.5),
        Vec2::new(wide, deep * 0.46),
        Vec2::new(wide, -deep * 0.46),
        Vec2::new(wide * 0.96, -deep * 0.5),
        Vec2::new(wide * 0.30, -deep * 0.5),
        Vec2::new(wide * 0.12, -deep * 0.34),
    ];
    all.add(
        skins.wood,
        around(inner, &outline, true).placed(at(middle.x, wide + foot, 0.0)),
    );
    if foot > 0.0 {
        let panel = Vec3::new(size.x - 0.0008, foot + 0.02, deep * 0.98);
        all.add(
            skins.wood,
            rounded(panel, 0.002).at(middle.x, foot / 2.0 + 0.01, 0.0),
        );
        let field = Vec3::new(size.x - 0.16, foot - 0.10, deep + 0.012);
        all.add(
            skins.wood,
            rounded(field, 0.006).at(middle.x, foot / 2.0, 0.0),
        );
    }
    let [columns, rows] = panes;
    let (low, thin) = (wide + foot, 0.022);
    for i in 1..columns {
        let x = wide + inner.x * i as f32 / columns as f32;
        let post = Vec3::new(thin, inner.y + 0.004, deep * 0.62);
        all.add(
            skins.wood,
            rounded(post, 0.004).at(x, low + inner.y / 2.0, 0.0),
        );
    }
    for i in 1..rows {
        let y = low + inner.y * i as f32 / rows as f32;
        let post = Vec3::new(inner.x + 0.004, thin, deep * 0.6);
        all.add(skins.wood, rounded(post, 0.004).at(middle.x, y, 0.0));
    }
    let pane = Mesh::wall(inner + 0.004, 1.0);
    all.add(skins.glass, pane.at(middle.x, low + inner.y / 2.0, 0.001));
    if handle {
        let y = if size.y > 1.8 { 1.02 } else { size.y * 0.45 };
        let x = size.x - wide * 0.45;
        all.add(
            skins.metal,
            rounded(Vec3::new(0.022, 0.11, 0.008), 0.003).at(x, y, deep / 2.0 + 0.003),
        );
        let path = curve(
            &[
                Vec3::new(x, y + 0.02, deep / 2.0),
                Vec3::new(x, y + 0.02, deep / 2.0 + 0.034),
                Vec3::new(x, y - 0.012, deep / 2.0 + 0.045),
                Vec3::new(x, y - 0.10, deep / 2.0 + 0.042),
            ],
            5,
        );
        all.add(skins.metal, tube(&path, |t| 0.0065 + 0.002 * t, 12));
    }
    for y in [0.16, size.y - 0.16] {
        let pin = rounded(Vec3::new(0.012, 0.075, 0.012), 0.005);
        all.add(skins.metal, pin.at(-0.002, y, deep / 2.0 + 0.004));
    }
    all
}

/// The fixed frame of a window or a door in a wall of `wall` metres: it stands in the opening, 7 cm
/// deep, `back` metres behind the middle of the wall.
pub fn window_frame(size: Vec2, back: f32, sill: bool, wood: Skin) -> Assembly {
    let mut all = Assembly::new();
    let wide = 0.05;
    let outline = round_rectangle(Vec2::new(wide, 0.07), 0.003, 1);
    let outline: Vec<Vec2> = outline
        .iter()
        .map(|p| *p + Vec2::new(wide / 2.0, 0.0))
        .collect();
    let inner = Vec2::new(
        size.x - 2.0 * wide,
        size.y - if sill { 2.0 } else { 1.0 } * wide,
    );
    let up = if sill { wide } else { 0.0 };
    all.add(
        wood,
        around(inner, &outline, sill).placed(at(0.0, up, -back)),
    );
    all
}

/// A leaf of a shutter, `size` wide and high, with its hinges at the origin on the left. Its slats are
/// copies: [`slat_places`] says where they are for each turn.
pub fn shutter(size: Vec2, wood: Skin, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let (wide, deep) = (0.06, 0.034);
    let outline = round_rectangle(Vec2::new(wide, deep), 0.004, 2);
    let outline: Vec<Vec2> = outline
        .iter()
        .map(|p| *p + Vec2::new(wide / 2.0, 0.0))
        .collect();
    let inner = size - 2.0 * wide;
    all.add(
        wood,
        around(inner, &outline, true).placed(at(size.x / 2.0, wide, 0.0)),
    );
    let rail = Vec3::new(inner.x + 0.004, 0.07, deep * 0.94);
    all.add(
        wood,
        rounded(rail, 0.004).at(size.x / 2.0, size.y / 2.0, 0.0),
    );
    for y in [0.2, size.y - 0.2] {
        let strap = Vec3::new(size.x * 0.55, 0.03, 0.005);
        all.add(
            metal,
            rounded(strap, 0.001).at(size.x * 0.275 - 0.01, y, -deep / 2.0 - 0.0015),
        );
    }
    all
}

/// One slat, `long` metres long, 4.6 cm wide and 7 mm thick, around the origin. It lies flat.
pub fn slat(long: f32, wide: f32, thick: f32) -> Mesh {
    let outline: Vec<Vec2> = circle(1.0, 12)
        .iter()
        .map(|p| Vec2::new(p.x * wide / 2.0, p.y * thick / 2.0))
        .collect();
    sweep(
        &[
            Vec3::new(-long / 2.0, 0.0, 0.0),
            Vec3::new(long / 2.0, 0.0, 0.0),
        ],
        &outline,
        Vec3::Y,
        0.7,
    )
}

/// Where the slats of a [`shutter`] of this size are, turned by so many degrees: 0 lies flat, and 70 is
/// closed.
pub fn slat_places(size: Vec2, degrees: f32) -> Vec<Affine3A> {
    let step = 0.038;
    let mut places = vec![];
    for (low, high) in [
        (0.06, size.y / 2.0 - 0.035),
        (size.y / 2.0 + 0.035, size.y - 0.06),
    ] {
        let count = ((high - low) / step) as i32;
        let gap = (high - low) / count as f32;
        for i in 0..count {
            let y = low + (i as f32 + 0.5) * gap;
            places.push(Affine3A::from_rotation_translation(
                Quat::from_rotation_x(degrees.to_radians()),
                Vec3::new(size.x / 2.0, y, 0.0),
            ));
        }
    }
    places
}

/// Where the slats of a blind for a window of this size are. It hangs from the top, and `open` from 0
/// to 1 says how far it is pulled up.
pub fn blind_places(size: Vec2, degrees: f32, open: f32) -> Vec<Affine3A> {
    let count = (size.y / 0.0215) as i32;
    let step = (size.y - 0.05) / count as f32 * (1.0 - open) + 0.0032 * open;
    (0..count)
        .map(|i| {
            Affine3A::from_rotation_translation(
                Quat::from_rotation_x((degrees * (1.0 - open)).to_radians()),
                Vec3::new(0.0, size.y - 0.05 - (i as f32 + 0.5) * step, 0.0),
            )
        })
        .collect()
}

/// A door, `size` wide and high and 4 cm thick, with its hinges at the origin on the left. `panels`
/// are the parts of its height that the fields have, from below.
pub fn door(size: Vec2, panels: &[f32], wood: Skin, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let mut dice = Dice::new(size.x.to_bits() ^ 77);
    let (stile, thick) = (0.11, 0.040);
    let mut board = |low: Vec2, high: Vec2, thick: f32, edge: f32| {
        let size = (high - low).extend(thick);
        let shift = Vec2::new(dice.unit(), 0.075 + 0.15 * dice.below(8) as f32);
        rounded(size, edge)
            .shifted(shift)
            .at((low.x + high.x) / 2.0, (low.y + high.y) / 2.0, 0.0)
    };
    let mut boards = vec![
        board(Vec2::ZERO, Vec2::new(stile, size.y), thick, 0.002),
        board(Vec2::new(size.x - stile, 0.0), size, thick, 0.002),
    ];
    let rails = panels.len() as f32 + 1.0;
    let free = size.y - rails * stile - 0.08;
    let sum: f32 = panels.iter().sum();
    let mut y = 0.0;
    for i in 0..=panels.len() {
        let high = if i == 0 { stile + 0.08 } else { stile };
        boards.push(board(
            Vec2::new(stile - 0.002, y),
            Vec2::new(size.x - stile + 0.002, y + high),
            thick - 0.0008,
            0.002,
        ));
        y += high;
        if let Some(part) = panels.get(i) {
            let field = free * part / sum;
            let (low, high) = (Vec2::new(stile, y), Vec2::new(size.x - stile, y + field));
            boards.push(board(low - 0.004, high + 0.004, 0.018, 0.001));
            boards.push(board(low + 0.042, high - 0.042, 0.032, 0.0068));
            let trim = [
                Vec2::new(-0.014, -0.0085),
                Vec2::new(-0.014, 0.0085),
                Vec2::new(-0.010, 0.0130),
                Vec2::new(-0.003, 0.0165),
                Vec2::new(0.001, 0.0165),
                Vec2::new(0.001, -0.0165),
                Vec2::new(-0.003, -0.0165),
                Vec2::new(-0.010, -0.0130),
            ];
            boards.push(around(high - low, &trim, true).placed(at(
                (low.x + high.x) / 2.0,
                low.y,
                0.0,
            )));
            y += field;
        }
    }
    for board in boards {
        all.add(wood, board);
    }
    for side in [1.0, -1.0] {
        let mut handle = Assembly::new();
        let plate = Vec3::new(0.042, 0.19, 0.004);
        handle.add(
            metal,
            rounded(plate, 0.0015).at(0.0, -0.03, thick / 2.0 + 0.0015),
        );
        let path = curve(
            &[
                Vec3::new(0.0, 0.02, thick / 2.0),
                Vec3::new(0.0, 0.02, thick / 2.0 + 0.030),
                Vec3::new(-0.007, 0.0205, thick / 2.0 + 0.047),
                Vec3::new(-0.026, 0.021, thick / 2.0 + 0.055),
                Vec3::new(-0.070, 0.018, thick / 2.0 + 0.055),
                Vec3::new(-0.115, 0.012, thick / 2.0 + 0.050),
            ],
            4,
        );
        handle.add(metal, tube(&path, |t| 0.0095 - 0.002 * t, 14));
        let turn = if side > 0.0 {
            Affine3A::IDENTITY
        } else {
            Affine3A::from_scale(Vec3::new(1.0, 1.0, -1.0))
        };
        all.include(handle, at(size.x - 0.06, 1.02, 0.0) * turn);
    }
    for y in [0.22, size.y / 2.0, size.y - 0.22] {
        let pin = rounded(Vec3::new(0.014, 0.09, 0.014), 0.006);
        all.add(metal, pin.at(-0.003, y, thick / 2.0 + 0.004));
    }
    all
}

/// The post of a railing, from a lathe, `high` metres high.
pub fn baluster(high: f32) -> Mesh {
    let line: Vec<Vec2> = curve(
        &[
            Vec2::new(0.017, 0.14),
            Vec2::new(0.021, 0.155),
            Vec2::new(0.014, 0.17),
            Vec2::new(0.013, 0.19),
            Vec2::new(0.023, 0.27),
            Vec2::new(0.022, 0.33),
            Vec2::new(0.013, 0.50),
            Vec2::new(0.010, 0.70),
            Vec2::new(0.016, 0.72),
            Vec2::new(0.011, 0.74),
            Vec2::new(0.015, 0.80),
        ],
        4,
    )
    .into_iter()
    .map(|p| Vec2::new(p.x, p.y * high))
    .collect();
    let mut whole = vec![Vec2::new(0.0, 0.14 * high)];
    whole.extend(line);
    whole.push(Vec2::new(0.0, 0.80 * high));
    let square = |low: f32, up: f32| {
        rounded_between(
            Vec3::new(-0.018, low * high, -0.018),
            Vec3::new(0.018, up * high, 0.018),
            0.002,
        )
    };
    Mesh::joined([square(0.0, 0.15), lathe(&whole, 16, 0.7), square(0.79, 1.0)])
}

/// A post at the end of a railing, 9 cm wide.
pub fn newel(high: f32) -> Mesh {
    let cap = [
        Vec2::new(0.0, 0.0),
        Vec2::new(0.036, 0.0),
        Vec2::new(0.036, 0.012),
        Vec2::new(0.024, 0.02),
        Vec2::new(0.034, 0.032),
        Vec2::new(0.042, 0.052),
        Vec2::new(0.038, 0.074),
        Vec2::new(0.024, 0.09),
        Vec2::new(0.0, 0.096),
    ];
    Mesh::joined([
        rounded(Vec3::new(0.09, high - 0.002, 0.09), 0.003).at(0.0, high / 2.0 + 0.001, 0.0),
        rounded(Vec3::new(0.118, 0.022, 0.118), 0.006).at(0.0, high + 0.010, 0.0),
        rounded(Vec3::new(0.106, 0.16, 0.106), 0.003).at(0.0, 0.08, 0.0),
        lathe(&curve(&cap, 3), 24, 0.7).at(0.0, high + 0.018, 0.0),
    ])
}

/// A railing along a path of points on the floor or on steps, `high` metres high. Every `gap` metres,
/// measured flat, stands a post.
pub fn railing(
    path: &[Vec3],
    high: f32,
    gap: f32,
    post: &Mesh,
    posts: Skin,
    rail: Skin,
) -> Assembly {
    let mut all = Assembly::new();
    let mut places = vec![];
    for w in path.windows(2) {
        let flat = Vec2::new(w[1].x - w[0].x, w[1].z - w[0].z).length();
        let count = libm::roundf(flat / gap).max(1.0) as i32;
        for i in 0..count {
            let p = w[0].lerp(w[1], (i as f32 + 0.5) / count as f32);
            places.push(Affine3A::from_translation(p));
        }
    }
    all.copies(posts, post.clone(), places);
    let up: Vec<Vec3> = path.iter().map(|p| *p + Vec3::Y * (high + 0.022)).collect();
    all.add(
        rail,
        sweep(&up, &Moulding::Rail.outline(0.062, 0.058), Vec3::Y, 0.6),
    );
    all
}

/// A straight flight of stairs that climbs towards `-z` from the origin, which is in the middle of the
/// front edge of its first step. Its treads are `tread`, and everything below them `riser`.
pub fn stairs(count: u32, rise: f32, run: f32, wide: f32, tread: Skin, riser: Skin) -> Assembly {
    let mut all = Assembly::new();
    let mut dice = Dice::new(count * 31);
    for i in 0..count {
        let (y, z) = (rise * (i + 1) as f32, -run * i as f32);
        // The last one is the floor above.
        if i + 1 < count {
            let board = rounded(Vec3::new(wide - 0.004, 0.034, run + 0.032), 0.009)
                .shifted(Vec2::new(dice.unit(), 0.15 * dice.below(8) as f32));
            all.add(tread, board.at(0.0, y - 0.017, z - run / 2.0 + 0.012));
        }
        let board = Vec3::new(
            wide - 0.006,
            rise - if i + 1 < count { 0.030 } else { 0.0 },
            0.018,
        );
        all.add(
            riser,
            rounded(board, 0.001).at(
                0.0,
                y - rise + board.y / 2.0 + if i == 0 { 0.001 } else { -0.002 },
                z - 0.012,
            ),
        );
    }
    // Boards on both sides that follow the slope, and the slope below.
    let (long, high) = (run * (count - 1) as f32, rise * (count - 1) as f32);
    let outline = [
        Vec2::new(-0.03, 0.0),
        Vec2::new(0.26, 0.0),
        Vec2::new(long + 0.02, high - 0.13),
        Vec2::new(long + 0.02, high + rise - 0.004),
        Vec2::new(long - 0.02, high + rise - 0.004),
        Vec2::new(-0.03, rise + 0.03),
    ];
    let side = extrude(&outline, 0.032, 0.3)
        .placed(Affine3A::from_rotation_y(std::f32::consts::FRAC_PI_2));
    for x in [-1.0, 1.0] {
        all.add(riser, side.clone().at(x * (wide / 2.0 + 0.012), 0.0, 0.0));
    }
    let low = Vec2::new(0.23, 0.0);
    let slab = [
        low,
        low + Vec2::new(0.06, 0.0),
        Vec2::new(long + 0.01, high - 0.12),
        Vec2::new(long + 0.01, high - 0.085),
    ];
    all.add(
        riser,
        extrude(&slab, wide - 0.02, 0.1)
            .placed(Affine3A::from_rotation_y(std::f32::consts::FRAC_PI_2)),
    );
    all
}

/// A curtain that hangs from `y = 0` down to `-size.y` with folds, `size.x` wide around the origin. It
/// is a sheet.
pub fn curtain(size: Vec2, folds: f32, seed: u32) -> Mesh {
    let mut dice = Dice::new(seed);
    let shifts: [f32; 4] = std::array::from_fn(|_| dice.unit() * 6.0);
    let steps = (folds * 18.0) as u32;
    sheet([steps, 26], Vec2::new(size.x * 2.1, size.y), |p| {
        let down = 1.0 - p.y;
        let phase = p.x * folds
            + 0.16 * libm::sinf(p.x * 9.0 + shifts[0])
            + 0.10 * down * libm::sinf(p.x * 5.0 + shifts[1] + 1.6 * down);
        // Pinched at the top, and wider below.
        let deep =
            0.030 + 0.026 * down.min(0.3) / 0.3 + 0.012 * down * libm::sinf(p.x * 7.0 + shifts[2]);
        let z = deep * fold(phase, 0.25);
        let x = (p.x - 0.5) * size.x + 0.006 * libm::sinf(2.0 * std::f32::consts::TAU * phase);
        let sway = 0.010 * down * libm::sinf(p.x * 3.0 + shifts[3]);
        Vec3::new(
            x,
            -down * size.y + 0.002 * libm::sinf(phase * std::f32::consts::TAU),
            z + sway,
        )
    })
}

/// The rod for a curtain, `long` metres long, around the origin.
pub fn rod(long: f32, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let half = long / 2.0;
    all.add(
        metal,
        tube(&[Vec3::X * -half, Vec3::X * half], |_| 0.012, 16),
    );
    let knob = curve(
        &[
            Vec2::new(0.0, -0.002),
            Vec2::new(0.013, 0.0),
            Vec2::new(0.014, 0.01),
            Vec2::new(0.010, 0.016),
            Vec2::new(0.022, 0.034),
            Vec2::new(0.018, 0.054),
            Vec2::new(0.0, 0.066),
        ],
        4,
    );
    for side in [-1.0_f32, 1.0] {
        let turn = Quat::from_rotation_z(-side * std::f32::consts::FRAC_PI_2);
        let place = Affine3A::from_rotation_translation(turn, Vec3::X * side * half);
        all.add(metal, lathe(&knob, 20, 0.8).placed(place));
        let arm = [
            Vec3::new(side * (half - 0.08), 0.0, 0.0),
            Vec3::new(side * (half - 0.08), -0.004, -0.09),
        ];
        all.add(metal, tube(&arm, |_| 0.007, 10));
        all.add(
            metal,
            rounded(Vec3::new(0.03, 0.07, 0.006), 0.002).at(side * (half - 0.08), -0.004, -0.092),
        );
    }
    all
}

/// A fireplace of stone or wood around an opening of 90 x 75 cm. It stands before a wall at `z = 0`,
/// and its opening goes 40 cm into it, `deep` metres of which are in front.
pub fn mantel(skin: Skin, hearth: Skin) -> Assembly {
    let mut all = Assembly::new();
    let (wide, high) = (0.96, 0.78);
    for side in [-1.0, 1.0] {
        let x = side * (wide / 2.0 + 0.13);
        // Their backs, which nobody sees, are not quite in one plane.
        all.add(
            skin,
            rounded(Vec3::new(0.26, 0.15, 0.17), 0.004).at(x, 0.076, 0.085),
        );
        all.add(
            skin,
            rounded(Vec3::new(0.22, high + 0.02, 0.13), 0.003).at(
                x,
                0.15 + (high - 0.13) / 2.0,
                0.0651,
            ),
        );
        // Grooves, as in a column.
        for i in -2..=2 {
            let rib = rounded(Vec3::new(0.018, high - 0.22, 0.012), 0.0055);
            all.add(
                skin,
                rib.at(
                    x + i as f32 * 0.034,
                    0.17 + (high - 0.22) / 2.0 + 0.01,
                    0.131,
                ),
            );
        }
        all.add(
            skin,
            rounded(Vec3::new(0.25, 0.05, 0.16), 0.008).at(x, high + 0.03, 0.0802),
        );
    }
    all.add(
        skin,
        rounded(Vec3::new(wide + 0.52, 0.20, 0.14), 0.003).at(0.0, high + 0.15, 0.0703),
    );
    all.add(
        skin,
        rounded(Vec3::new(0.34, 0.12, 0.018), 0.006).at(0.0, high + 0.15, 0.146),
    );
    let shelf = [
        Vec2::new(0.0, 0.0),
        Vec2::new(0.145, 0.0),
        Vec2::new(0.150, 0.015),
        Vec2::new(0.168, 0.030),
        Vec2::new(0.192, 0.040),
        Vec2::new(0.198, 0.050),
        Vec2::new(0.198, 0.062),
        Vec2::new(0.224, 0.066),
        Vec2::new(0.230, 0.072),
        Vec2::new(0.230, 0.094),
        Vec2::new(0.225, 0.100),
        Vec2::new(0.0, 0.100),
    ];
    // Around three sides.
    let half = (wide + 0.52) / 2.0;
    let path = [Vec2::new(-half, 0.0), Vec2::new(half, 0.0)];
    let front: Vec<Vec3> = path
        .iter()
        .map(|p| Vec3::new(p.x, high + 0.25, 0.0004))
        .collect();
    all.add(skin, sweep(&front, &shelf, Vec3::Y, 0.5));
    let end: Vec<Vec2> = shelf.iter().map(|p| Vec2::new(p.x * 0.36, p.y)).collect();
    for side in [-1.0_f32, 1.0] {
        let line = [
            Vec3::new(side * (half - 0.002), high + 0.2502, 0.0005),
            Vec3::new(side * (half - 0.002), high + 0.2502, 0.2295),
        ];
        let out: Vec<Vec2> = end
            .iter()
            .map(|p| Vec2::new(-side * p.x, p.y * 0.992))
            .collect();
        all.add(skin, sweep(&line, &out, Vec3::Y, 0.5));
    }
    all.add(
        hearth,
        rounded(Vec3::new(1.62, 0.03, 0.52), 0.004).at(0.0, 0.015, 0.2606),
    );
    all
}
