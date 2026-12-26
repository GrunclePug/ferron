//! What buildings share: rooms with openings, floors that are laid piece by piece, and windows with
//! everything that belongs to them.

use glam::{Affine3A, Vec2, Vec3};

use super::{Kind, Site};
use crate::craft::Skin;
use crate::craft::fittings::{
    Moulding, WindowSkins, around, blind_places, curtain, door, rod, shutter, slat, slat_places,
    window_frame, wing,
};
use crate::craft::kit::{Assembly, at, turned};
use crate::craft::noise::Dice;
use crate::craft::shapes::{Hole, pierced, rounded, rounded_between, sweep, tube};
use crate::{LightError, Mesh};

/// The sides of a room, by the direction in which they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Side {
    /// At the lowest `z`.
    North,
    /// At the highest `x`.
    East,
    /// At the highest `z`.
    South,
    /// At the lowest `x`.
    West,
}

impl Side {
    pub(super) const ALL: [Self; 4] = [Self::North, Self::East, Self::South, Self::West];

    /// How far something is turned that stands at this side and looks into the room.
    pub(super) fn turn(self) -> f32 {
        match self {
            Self::North => 0.0,
            Self::East => -90.0,
            Self::South => 180.0,
            Self::West => 90.0,
        }
    }
}

/// An opening in a wall: its middle along the wall in the world, its lower edge over the floor, and
/// its size.
#[derive(Clone, Copy, Debug)]
pub(super) struct Gap {
    pub side: Side,
    pub middle: f32,
    pub sill: f32,
    pub size: Vec2,
}

impl Gap {
    pub(super) fn new(side: Side, middle: f32, sill: f32, wide: f32, high: f32) -> Self {
        Self {
            side,
            middle,
            sill,
            size: Vec2::new(wide, high),
        }
    }
}

/// The room between walls, as a box, and how thick its own layer of each wall is, in the order of
/// [`Side::ALL`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Room {
    pub low: Vec3,
    pub high: Vec3,
    pub walls: [f32; 4],
}

impl Room {
    /// The place of an opening: its lower edge in the middle of it, on the inner side of the wall, with
    /// `z` into the room.
    pub(super) fn gap(&self, gap: &Gap) -> Affine3A {
        self.at(gap.side, gap.middle, gap.sill)
    }

    /// A place on the inner side of a wall, with `z` into the room.
    pub(super) fn at(&self, side: Side, along: f32, up: f32) -> Affine3A {
        let y = self.low.y + up;
        let (x, z) = match side {
            Side::North => (along, self.low.z),
            Side::South => (along, self.high.z),
            Side::East => (self.high.x, along),
            Side::West => (self.low.x, along),
        };
        turned(x, y, z, side.turn())
    }

    /// One wall with its openings.
    pub(super) fn wall(&self, side: Side, gaps: &[Gap]) -> (Mesh, Affine3A) {
        let [north, east, south, west] = self.walls;
        let high = self.high.y - self.low.y;
        // The walls in the north and south go through the corners.
        let (start, long, thick, place) = match side {
            Side::North | Side::South => {
                let start = self.low.x - west;
                let long = self.high.x + east - start;
                let (thick, z) = if side == Side::North {
                    (north, self.low.z - north / 2.0)
                } else {
                    (south, self.high.z + south / 2.0)
                };
                (start, long, thick, at(start, self.low.y, z))
            }
            Side::East | Side::West => {
                let (thick, x) = if side == Side::East {
                    (east, self.high.x + east / 2.0)
                } else {
                    (west, self.low.x - west / 2.0)
                };
                (
                    self.low.z,
                    self.high.z - self.low.z,
                    thick,
                    turned(x, self.low.y, self.low.z, -90.0),
                )
            }
        };
        let holes: Vec<Hole> = gaps
            .iter()
            .filter(|gap| gap.side == side)
            .map(|gap| {
                Hole::flat(
                    gap.middle - gap.size.x / 2.0 - start,
                    gap.sill,
                    gap.size.x,
                    gap.size.y,
                )
            })
            .collect();
        (pierced(Vec2::new(long, high), thick, &holes), place)
    }

    /// All four walls, and boxes for people around the openings.
    pub(super) fn build(
        &self,
        site: &mut Site,
        skin: Skin,
        gaps: &[Gap],
    ) -> Result<(), LightError> {
        for side in Side::ALL {
            let (mesh, place) = self.wall(side, gaps);
            site.kit.set(skin, mesh, place)?;
        }
        self.solids(site, gaps);
        Ok(())
    }

    /// Boxes for people: walls between doors. Windows are closed for them, so an opening counts only if it
    /// begins at one of the floors. Doors can lie above each other.
    pub(super) fn solids(&self, site: &mut Site, gaps: &[Gap]) {
        const FLOORS: [f32; 2] = [0.0, super::house::UP];
        let is_door = |gap: &Gap| {
            gap.size.y > 1.4 && FLOORS.iter().any(|floor| (gap.sill - floor).abs() < 0.4)
        };
        let [north, east, south, west] = self.walls;
        for side in Side::ALL {
            let (from, to, thick) = match side {
                Side::North => (self.low.x - west, self.high.x + east, north),
                Side::South => (self.low.x - west, self.high.x + east, south),
                Side::East => (self.low.z, self.high.z, east),
                Side::West => (self.low.z, self.high.z, west),
            };
            let mut doors: Vec<&Gap> = gaps
                .iter()
                .filter(|gap| gap.side == side && is_door(gap))
                .collect();
            doors.sort_by(|a, b| {
                a.middle
                    .total_cmp(&b.middle)
                    .then(a.sill.total_cmp(&b.sill))
            });
            let mut start = from;
            let top = self.high.y - self.low.y;
            let mut piece = |a: f32, b: f32, low: f32, high: f32| {
                if b - a < 1e-3 || high - low < 1e-3 {
                    return;
                }
                let (y0, y1) = (self.low.y + low, self.low.y + high);
                let (low, high) = match side {
                    Side::North => (
                        Vec3::new(a, y0, self.low.z - thick),
                        Vec3::new(b, y1, self.low.z),
                    ),
                    Side::South => (
                        Vec3::new(a, y0, self.high.z),
                        Vec3::new(b, y1, self.high.z + thick),
                    ),
                    Side::East => (
                        Vec3::new(self.high.x, y0, a),
                        Vec3::new(self.high.x + thick, y1, b),
                    ),
                    Side::West => (
                        Vec3::new(self.low.x - thick, y0, a),
                        Vec3::new(self.low.x, y1, b),
                    ),
                };
                site.solid(low, high);
            };
            for above in doors.chunk_by(|a, b| a.middle == b.middle) {
                let half = above[0].size.x / 2.0;
                let (a, b) = (above[0].middle - half, above[0].middle + half);
                piece(start, a, 0.0, top);
                let mut low = 0.0;
                for gap in above {
                    piece(a, b, low, gap.sill);
                    low = gap.sill + gap.size.y;
                }
                piece(a, b, low, top);
                start = b;
            }
            piece(start, to, 0.0, top);
        }
    }

    /// A moulding below the ceiling, all around.
    pub(super) fn crown(&self, wide: f32, high: f32) -> Mesh {
        let (a, b) = (self.low, self.high);
        let path = [[a.x, a.z], [b.x, a.z], [b.x, b.z], [a.x, b.z], [a.x, a.z]].map(Vec2::from);
        crate::craft::fittings::along(&path, b.y, &Moulding::Crown.outline(wide, high))
    }

    /// Boards along the floor, except where the walls are open or something stands: `free` has more
    /// gaps for those.
    pub(super) fn base(
        &self,
        wide: f32,
        high: f32,
        gaps: &[Gap],
        free: &[Gap],
        margin: f32,
    ) -> Vec<Mesh> {
        let outline = Moulding::Base.outline(wide, high);
        let mut all = vec![];
        for side in Side::ALL {
            let (from, to) = match side {
                Side::North | Side::South => (self.low.x, self.high.x),
                // Those at the ends of the others.
                Side::East | Side::West => (self.low.z + wide, self.high.z - wide),
            };
            let mut open: Vec<(f32, f32)> = gaps
                .iter()
                .filter(|gap| gap.side == side && gap.sill < high)
                .map(|gap| {
                    (
                        gap.middle - gap.size.x / 2.0 - margin,
                        gap.middle + gap.size.x / 2.0 + margin,
                    )
                })
                .chain(
                    free.iter()
                        .filter(|gap| gap.side == side)
                        .map(|gap| (gap.middle - gap.size.x / 2.0, gap.middle + gap.size.x / 2.0)),
                )
                .collect();
            open.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut start = from;
            let mut piece = |a: f32, b: f32| {
                if b - a > 0.03 {
                    let (p, q) = (self.at(side, a, -0.002), self.at(side, b, -0.002));
                    let (p, q) = (Vec3::from(p.translation), Vec3::from(q.translation));
                    // The room is to the right of the path.
                    let path = if matches!(side, Side::North | Side::East) {
                        [p, q]
                    } else {
                        [q, p]
                    };
                    all.push(sweep(&path, &outline, Vec3::Y, 0.6).shifted(Vec2::new(a * 3.7, 0.0)));
                }
            };
            for (a, b) in open {
                piece(start, a.min(to));
                start = start.max(b);
            }
            piece(start, to);
        }
        all
    }
}

/// How a floor is laid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Laid {
    /// Boards along `x` of this width, with different lengths.
    Boards(f32),
    /// Squares of this size. Two skins take turns.
    Squares(f32),
    /// Slabs of different sizes, on a grid of this size.
    Slabs(f32),
}

/// A floor of single pieces, each with its own part of the picture, so that nothing repeats. Its upper
/// side is at `y`. The second list is for the second skin of squares.
pub(super) fn laid(
    low: Vec2,
    high: Vec2,
    y: f32,
    thick: f32,
    kind: Laid,
    seed: u32,
) -> [Vec<Mesh>; 2] {
    let mut dice = Dice::new(seed);
    let mut all = [vec![], vec![]];
    let mut piece = |a: Vec2, b: Vec2, gap: f32, edge: f32, which: usize, shift: Vec2| {
        let (a, b) = (a.max(low), b.min(high));
        if (b - a).min_element() < 2.0 * gap + 0.004 {
            return;
        }
        let (size, middle) = (b - a - gap, (a + b) / 2.0);
        let one = rounded(Vec3::new(size.x, thick, size.y), edge).shifted(shift);
        all[which].push(one.at(middle.x, y - thick / 2.0, middle.y));
    };
    match kind {
        Laid::Boards(wide) => {
            let mut z = low.y;
            while z < high.y {
                let mut x = low.x - dice.within(0.0, 1.8);
                while x < high.x {
                    let long = dice.within(1.1, 2.3);
                    let shift = Vec2::new(dice.unit() * 2.4, 0.075 + 0.15 * dice.below(8) as f32);
                    let (a, b) = (Vec2::new(x, z), Vec2::new(x + long, z + wide));
                    piece(a, b, 0.0008, 0.0012, 0, shift);
                    x += long;
                }
                z += wide;
            }
        }
        Laid::Squares(side) => {
            let count = ((high - low) / side).ceil().as_ivec2();
            for j in 0..count.y {
                for i in 0..count.x {
                    let a = low + Vec2::new(i as f32, j as f32) * side;
                    let shift = Vec2::new(dice.unit() * 2.0, dice.unit() * 2.0);
                    piece(a, a + side, 0.0012, 0.0010, ((i + j) % 2) as usize, shift);
                }
            }
        }
        Laid::Slabs(side) => {
            let count = ((high - low) / side).ceil().as_ivec2();
            let mut full = vec![false; (count.x * count.y) as usize];
            for j in 0..count.y {
                for i in 0..count.x {
                    let free = |full: &[bool], x: i32, y: i32| {
                        x < count.x && y < count.y && !full[(y * count.x + x) as usize]
                    };
                    if !free(&full, i, j) {
                        continue;
                    }
                    let wish = dice.pick(&[[1, 1], [2, 1], [1, 2], [2, 2], [2, 1], [3, 2], [2, 3]]);
                    let fits =
                        (0..wish[1]).all(|y| (0..wish[0]).all(|x| free(&full, i + x, j + y)));
                    let [w, h] = if fits { wish } else { [1, 1] };
                    for y in 0..h {
                        for x in 0..w {
                            full[((j + y) * count.x + i + x) as usize] = true;
                        }
                    }
                    let a = low + Vec2::new(i as f32, j as f32) * side;
                    let shift = Vec2::new(dice.unit() * 1.6, dice.unit() * 1.6);
                    piece(
                        a,
                        a + Vec2::new(w as f32, h as f32) * side,
                        0.008,
                        0.004,
                        0,
                        shift,
                    );
                }
            }
        }
    }
    all
}

/// What the openings of a house are made of.
#[derive(Clone, Copy, Debug)]
pub(super) struct OpeningSkins {
    pub window: WindowSkins,
    /// Doors and what is around openings inside.
    pub trim: Skin,
    /// What is around them outside, and sills.
    pub stone: Skin,
    pub shutter: Skin,
    pub iron: Skin,
}

/// Everything that belongs to a window or a glass door.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Extras {
    pub shutters: bool,
    pub curtains: Option<Skin>,
    pub blind: Option<Skin>,
    /// Rows of panes.
    pub rows: u32,
}

/// Put a window into an opening. `place` is that of the opening, and the wall goes `deep` metres
/// outwards from there.
pub(super) fn window(
    site: &mut Site,
    name: &str,
    place: Affine3A,
    size: Vec2,
    deep: f32,
    skins: &OpeningSkins,
    extras: &Extras,
) -> Result<(), LightError> {
    let french = size.y > 2.2;
    let back = 0.17;
    let mut fixed = window_frame(size, back, true, skins.window.wood);
    // A hair wider than the opening, so that no two surfaces are in one plane.
    let wider = size + 0.0006;
    let casing = around(wider, &Moulding::Casing.outline(0.085, 0.022), false);
    fixed.add(skins.trim, casing.at(0.0, -0.001, -0.001));
    // The lining of the opening inside.
    let lining = [
        Vec2::new(0.0, 0.0),
        Vec2::new(0.012, 0.0),
        Vec2::new(0.012, back - 0.034),
        Vec2::new(0.0, back - 0.034),
    ];
    fixed.add(
        skins.trim,
        around(size - Vec2::new(0.022, 0.011), &lining, false).at(0.0, -0.0015, -back + 0.033),
    );
    if french {
        let step = rounded_between(
            Vec3::new(-size.x / 2.0 + 0.001, -0.012, -back - 0.034),
            Vec3::new(size.x / 2.0 - 0.001, 0.016, 0.004),
            0.003,
        );
        fixed.add(skins.trim, step);
        let step = rounded_between(
            Vec3::new(-size.x / 2.0 - 0.1, -0.07, -deep - 0.12),
            Vec3::new(size.x / 2.0 + 0.1, 0.012, -back - 0.030),
            0.006,
        );
        fixed.add(skins.stone, step);
    } else {
        let board = rounded_between(
            Vec3::new(-size.x / 2.0 - 0.11, -0.014, -back + 0.03),
            Vec3::new(size.x / 2.0 + 0.11, 0.014, 0.052),
            0.007,
        );
        fixed.add(skins.trim, board);
        let apron = rounded_between(
            Vec3::new(-size.x / 2.0 - 0.08, -0.095, -0.001),
            Vec3::new(size.x / 2.0 + 0.08, -0.012, 0.016),
            0.004,
        );
        fixed.add(skins.trim, apron);
        let sill = rounded_between(
            Vec3::new(-size.x / 2.0 - 0.13, -0.09, -deep - 0.075),
            Vec3::new(size.x / 2.0 + 0.13, 0.012, -back - 0.02),
            0.008,
        );
        fixed.add(skins.stone, sill);
    }
    // Stone around it outside.
    let flat = [
        Vec2::new(0.0, 0.0),
        Vec2::new(0.0, 0.028),
        Vec2::new(0.004, 0.032),
        Vec2::new(0.128, 0.032),
        Vec2::new(0.132, 0.028),
        Vec2::new(0.132, 0.0),
    ];
    fixed.add(
        skins.stone,
        around(wider, &flat, false).placed(turned(0.0, -0.001, -deep + 0.001, 180.0)),
    );
    site.kit.build(fixed, place)?;
    // Two wings that open inwards.
    let clear = size - 0.1;
    let one = Vec2::new(clear.x / 2.0 - 0.0015, clear.y - 0.006);
    let foot = if french { 0.42 } else { 0.0 };
    let mirror = Affine3A::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let solid = french.then_some(Vec3::new(one.x, one.y, 0.05));
    for (side, own, open) in [(-1.0, Affine3A::IDENTITY, -105.0), (1.0, mirror, 105.0)] {
        let leaf = wing(
            one,
            [if size.x > 1.3 { 2 } else { 1 }, extras.rows.max(1)],
            foot,
            side > 0.0,
            &skins.window,
        );
        let hinge = place * at(side * clear.x / 2.0, 0.053, -back);
        let mirrored = side > 0.0;
        // A mirrored box starts at the hinge, too, but goes the other way.
        let hinge = if mirrored {
            hinge * Affine3A::from_rotation_y(std::f32::consts::PI)
        } else {
            hinge
        };
        let own = if mirrored {
            Affine3A::from_rotation_y(std::f32::consts::PI) * own
        } else {
            own
        };
        site.hinged(
            (name, Kind::Window),
            leaf.moved_by(own),
            None,
            hinge,
            (0.0, open),
            solid,
        )?;
    }
    if extras.shutters {
        let one = Vec2::new(size.x / 2.0 - 0.003, size.y - 0.02);
        let name = format!("{name}: shutters");
        for side in [-1.0_f32, 1.0] {
            let mirrored = side > 0.0;
            let mut hinge = place * at(side * (size.x / 2.0 - 0.001), 0.012, -deep - 0.054);
            let mut own = Affine3A::IDENTITY;
            if mirrored {
                hinge *= Affine3A::from_rotation_y(std::f32::consts::PI);
                own = Affine3A::from_rotation_y(std::f32::consts::PI) * mirror;
            }
            let leaf = shutter(one, skins.shutter, skins.iron).moved_by(own);
            let mut slats = Assembly::new();
            let long = one.x - 0.116;
            // The hinge on the right looks the other way, and so do its slats.
            let look = Affine3A::from_rotation_y(if mirrored { std::f32::consts::PI } else { 0.0 });
            let places = slat_places(one, 0.0)
                .into_iter()
                .map(|p| p * look)
                .collect();
            slats.copies(skins.shutter, slat(long, 0.046, 0.007), places);
            site.hinged(
                (&name, Kind::Shutter),
                leaf,
                Some(slats),
                hinge,
                (0.0, -side * 174.0),
                None,
            )?;
        }
    }
    if let Some(skin) = extras.blind {
        let hung = Vec2::new(size.x - 0.03, size.y - 0.02);
        let mut box_ = Assembly::new();
        box_.add(
            skin,
            rounded(Vec3::new(hung.x, 0.036, 0.040), 0.004).at(0.0, hung.y - 0.018, 0.0),
        );
        for x in [-0.32, 0.32] {
            let cord = [
                Vec3::new(x * hung.x, 0.02, 0.0135),
                Vec3::new(x * hung.x, hung.y - 0.02, 0.0135),
            ];
            box_.add(skin, tube(&cord, |_| 0.0007, 5));
        }
        let hinge = place * at(0.0, 0.016, -0.075);
        site.kit.build(box_, hinge)?;
        let mut slats = Assembly::new();
        slats.copies(
            skin,
            slat(hung.x - 0.012, 0.025, 0.0012),
            blind_places(hung, 0.0, 0.0),
        );
        let things = site.kit.build(slats, Affine3A::IDENTITY)?;
        site.moves(
            (&format!("{name}: blind"), Kind::Blind),
            super::Moving {
                way: super::Way::Lift(hung),
                hinge,
                things: vec![],
                slats: things
                    .into_iter()
                    .map(|thing| (thing, Affine3A::IDENTITY))
                    .collect(),
                open: 0.0,
                slant: 0.35,
                solid: None,
            },
        );
    }
    if let Some(skin) = extras.curtains {
        let high = size.y + 0.17;
        let long = size.x + 0.56;
        site.kit
            .build(rod(long, skins.window.metal), place * at(0.0, high, 0.105))?;
        let half = Vec2::new(long / 2.0 - 0.10, high - 0.022);
        let name = format!("{name}: curtains");
        for side in [-1.0_f32, 1.0] {
            let cloth = curtain(half, 6.5, 2 * name.len() as u32 + u32::from(side > 0.0)).at(
                half.x / 2.0,
                0.0,
                0.0,
            );
            let cloth = if side > 0.0 {
                cloth.placed(mirror)
            } else {
                cloth
            };
            let hinge = place * at(side * (long / 2.0 - 0.09), high + 0.004, 0.105);
            site.curtain(&name, skin, cloth, hinge)?;
        }
    }
    Ok(())
}

/// A window that is only there from outside, as old houses have them: a frame of stone in front of the
/// wall at `z = 0`, with closed shutters. Outside is where `z` is negative.
pub(super) fn closed_window(size: Vec2, skins: &OpeningSkins) -> Assembly {
    let mut all = Assembly::new();
    all.add(
        skins.stone,
        rounded_between(
            Vec3::new(-size.x / 2.0 - 0.13, -0.09, -0.075),
            Vec3::new(size.x / 2.0 + 0.13, 0.012, 0.03),
            0.008,
        ),
    );
    let flat = [
        [0.0, 0.0],
        [0.0, 0.028],
        [0.004, 0.032],
        [0.128, 0.032],
        [0.132, 0.028],
        [0.132, 0.0],
    ]
    .map(Vec2::from);
    all.add(
        skins.stone,
        around(size, &flat, false).placed(turned(0.0, -0.001, 0.001, 180.0)),
    );
    let one = Vec2::new(size.x / 2.0 - 0.003, size.y - 0.02);
    for (x, turn) in [(-size.x / 2.0 + 0.001, 0.0), (size.x / 2.0 - 0.001, 180.0)] {
        let place = turned(x, 0.012, -0.054, turn);
        all.include(shutter(one, skins.shutter, skins.iron), place);
        let places = slat_places(one, if turn > 0.0 { -66.0 } else { 66.0 });
        let places = places.into_iter().map(|slat| place * slat).collect();
        all.copies(skins.shutter, slat(one.x - 0.116, 0.046, 0.007), places);
    }
    all
}

/// A door between two rooms, with its frame. `place` is that of the opening on one side of the wall,
/// where the door opens to, and the wall is `deep` metres thick. The hinges are at the left, or at the
/// right with `right`. It opens by so many degrees.
pub(super) fn inner_door(
    site: &mut Site,
    name: &str,
    place: Affine3A,
    (size, deep): (Vec2, f32),
    (right, open): (bool, f32),
    (trim, wood, metal): (Skin, Skin, Skin),
) -> Result<(), LightError> {
    let thick = 0.022;
    let mut fixed = opening(size, deep, trim);
    let leaf = size - Vec2::new(2.0 * thick + 0.006, thick + 0.010);
    let hinge_x = size.x / 2.0 - thick - 0.003;
    // A stop for the door.
    let stop = [
        Vec2::new(0.0, 0.0),
        Vec2::new(0.013, 0.0),
        Vec2::new(0.013, 0.030),
        Vec2::new(0.0, 0.030),
    ];
    fixed.add(
        trim,
        around(
            size - Vec2::new(2.0 * thick + 0.024, thick + 0.012),
            &stop,
            false,
        )
        .at(0.0, -0.0005, -0.077),
    );
    site.kit.build(fixed, place)?;
    let mut hinge = place * at(-hinge_x, 0.007, -0.0225);
    let mut own = Affine3A::IDENTITY;
    let mut open = -open;
    if right {
        hinge =
            place * at(hinge_x, 0.007, -0.0225) * Affine3A::from_rotation_y(std::f32::consts::PI);
        own = Affine3A::from_rotation_y(std::f32::consts::PI)
            * Affine3A::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        open = -open;
    }
    let body = door(leaf, &[0.72, 1.0], wood, metal).moved_by(own);
    site.hinged(
        (name, Kind::Door),
        body,
        None,
        hinge,
        (0.0, open),
        Some(leaf.extend(0.05)),
    )
}

/// The lining and the casings of an opening without a door.
pub(super) fn opening(size: Vec2, deep: f32, trim: Skin) -> Assembly {
    let mut all = Assembly::new();
    let thick = 0.022;
    let lining = [
        Vec2::new(0.0, 0.0),
        Vec2::new(thick, 0.0),
        Vec2::new(thick, deep - 0.002),
        Vec2::new(0.0, deep - 0.002),
    ];
    all.add(
        trim,
        around(size - Vec2::new(2.0 * thick, thick), &lining, false).at(0.0, 0.0, -deep + 0.001),
    );
    let casing = around(
        size - Vec2::new(0.024, 0.012),
        &Moulding::Casing.outline(0.09, 0.022),
        false,
    );
    all.add(trim, casing.clone().at(0.0, -0.001, -0.0012));
    all.add(
        trim,
        casing.placed(turned(0.0, -0.001, -deep + 0.0012, 180.0)),
    );
    all
}

/// A board on the floor under a door.
pub(super) fn threshold(size: Vec2, deep: f32, wood: Skin) -> Assembly {
    let mut all = Assembly::new();
    all.add(
        wood,
        rounded_between(
            Vec3::new(-size.x / 2.0 + 0.002, -0.01, -deep - 0.012),
            Vec3::new(size.x / 2.0 - 0.002, 0.006, 0.012),
            0.003,
        ),
    );
    all
}
