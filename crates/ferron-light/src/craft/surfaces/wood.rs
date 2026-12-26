//! Wood.

use glam::{IVec2, Vec2, Vec3};

use crate::Matter;
use crate::craft::noise::{Dice, cells, hash, mix, smooth, unit, waves};
use crate::craft::paint::{Canvas, Dot, Surface, srgb};
use crate::craft::surfaces::sub;

/// A kind of wood and what was done to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wood {
    /// Oak with oil. Reflects 27%.
    Oak,
    /// Oak that was smoked and got dark over the years. Reflects 12%.
    OldOak,
    /// Walnut with varnish. Reflects 9%.
    Walnut,
    /// Mahogany with polish. Reflects 8%.
    Mahogany,
    /// Pine. Reflects 45%.
    Pine,
    /// Wood that the weather has made grey. Reflects 25%.
    Grey,
    /// White paint through which one can still feel the wood. Reflects 78%.
    White,
    /// Paint of another colour in sRGB, with how much it reflects.
    Painted([u8; 3], f32),
}

struct Look {
    early: Vec3,
    late: Vec3,
    pore: Vec3,
    /// Pores in the wood, 0 to 1.
    pores: f32,
    rough: f32,
    reflects: f32,
    /// How much the rings differ.
    rings: f32,
    paint: Option<Vec3>,
}

impl Wood {
    fn look(self) -> Look {
        let plain = |early, late, pore, pores, rough, reflects| Look {
            early,
            late,
            pore,
            pores,
            rough,
            reflects,
            rings: 1.0,
            paint: None,
        };
        match self {
            Self::Oak => plain(
                srgb(182, 150, 112),
                srgb(142, 110, 76),
                srgb(84, 56, 32),
                1.0,
                0.42,
                0.27,
            ),
            Self::OldOak => plain(
                srgb(116, 94, 71),
                srgb(77, 59, 43),
                srgb(38, 24, 14),
                1.0,
                0.36,
                0.12,
            ),
            Self::Walnut => plain(
                srgb(110, 84, 63),
                srgb(62, 45, 34),
                srgb(34, 21, 14),
                0.5,
                0.28,
                0.09,
            ),
            Self::Mahogany => plain(
                srgb(116, 66, 47),
                srgb(78, 41, 30),
                srgb(46, 18, 12),
                0.6,
                0.2,
                0.08,
            ),
            Self::Pine => plain(
                srgb(218, 186, 142),
                srgb(182, 134, 84),
                srgb(160, 108, 60),
                0.0,
                0.5,
                0.45,
            ),
            Self::Grey => plain(
                srgb(158, 150, 138),
                srgb(112, 104, 94),
                srgb(66, 60, 54),
                0.8,
                0.85,
                0.25,
            ),
            Self::White => Look {
                rings: 0.35,
                paint: Some(srgb(238, 235, 226)),
                ..plain(Vec3::ONE, Vec3::ONE, Vec3::ONE, 0.5, 0.36, 0.78)
            },
            Self::Painted([r, g, b], reflects) => Look {
                rings: 0.35,
                paint: Some(srgb(r, g, b)),
                ..plain(Vec3::ONE, Vec3::ONE, Vec3::ONE, 0.5, 0.36, reflects)
            },
        }
    }
}

/// How one board was cut out of its trunk.
#[derive(Clone, Copy)]
struct Cut {
    /// Where the middle of the trunk is, from the middle of the board: to the side, and below.
    aside: f32,
    below: f32,
    /// Rings for each metre.
    rings: f32,
    tint: f32,
    warm: f32,
    seed: u32,
    /// A knot: along from 0 to 1, across in metres, and its radius, or none at all with 0.
    knot: Vec3,
}

impl Cut {
    fn new(seed: u32, wide: f32, knots: f32) -> Self {
        let mut dice = Dice::new(seed);
        Self {
            aside: dice.about(1.3) * wide,
            below: dice.within(0.01, 0.12),
            rings: dice.within(150.0, 330.0),
            tint: dice.within(0.72, 1.22),
            warm: dice.about(0.08),
            seed: dice.whole(),
            knot: Vec3::new(
                dice.unit(),
                dice.about(0.35) * wide,
                if dice.chance(knots) {
                    dice.within(0.004, 0.011)
                } else {
                    0.0
                },
            ),
        }
    }

    /// Wood at a place: `along` from 0 to 1 over `long` metres, `across` in metres from the middle.
    fn at(&self, along: f32, across: f32, long: f32, look: &Look) -> Dot {
        // Counts of waves along the grain that fit into the length.
        let count = |metres: f32| ((long / metres) as i32).max(1);
        let slow = count(0.9);
        let line = |per_metre: i32, seed: u32| {
            Vec2::new(
                along * per_metre as f32,
                across * 6.0 + unit(hash(seed, 1, 2)) * 60.0,
            )
        };
        let wander = waves(line(slow, self.seed), IVec2::new(slow, 1 << 12), self.seed);
        let mid = count(0.25);
        let bend = waves(
            Vec2::new(along * mid as f32, across * 22.0),
            IVec2::new(mid, 1 << 12),
            self.seed ^ 2,
        );
        // The trunk isn't straight, so a board cuts through its rings in long arches.
        let depth = self.below
            + 0.028
                * waves(
                    Vec2::new(along * slow as f32, 0.5),
                    IVec2::new(slow, 8),
                    self.seed ^ 3,
                );
        let mut side = across - self.aside + 0.02 * wander + 0.0022 * bend;
        let mut dark = 0.0;
        if self.knot.z > 0.0 {
            // The rings flow around a knot.
            let mut d = along - self.knot.x;
            d -= libm::roundf(d);
            let to = Vec2::new(d * long * 0.55, across - self.knot.y);
            let far = to.length() / self.knot.z;
            side += to.y.signum()
                * self.knot.z
                * 1.4
                * libm::expf(-far * far * 0.22)
                * (1.0 - libm::expf(-far * 3.0));
            dark = 1.0 - smooth(0.7, 1.15, far);
        }
        let radius = libm::sqrtf(side * side + depth * depth);
        let ring = radius * self.rings
            + 0.55
                * waves(
                    Vec2::new(along * slow as f32 * 2.0, radius * 40.0),
                    IVec2::new(slow * 2, 1 << 12),
                    self.seed ^ 5,
                );
        let part = ring - libm::floorf(ring);
        let which = unit(hash(self.seed, libm::floorf(ring) as i32, 8));
        // Wood of the spring gets darker until the summer, and then the next ring begins.
        let late =
            smooth(0.25, 0.92, part) * (1.0 - smooth(0.94, 1.0, part)) * (0.45 + 0.75 * which);
        let fine = count(0.05);
        let fibre = waves(
            Vec2::new(along * fine as f32, across * 1900.0),
            IVec2::new(fine, 1 << 16),
            self.seed ^ 11,
        );
        let streak = waves(
            Vec2::new(along * mid as f32, across * 260.0),
            IVec2::new(mid, 1 << 14),
            self.seed ^ 12,
        );
        // Pores are thin tubes that the saw has opened, mostly in the wood of the spring.
        let many = count(0.011);
        let pore = cells(
            Vec2::new(along * many as f32, across * 1500.0),
            IVec2::new(many, 1 << 16),
            0.0,
            self.seed ^ 21,
        );
        let open = unit(pore.id);
        let chance = look.pores * mix(0.62, 0.12, smooth(0.15, 0.6, part));
        let hole = if open < chance {
            1.0 - smooth(
                0.12,
                0.34,
                libm::sqrtf(pore.from.x * pore.from.x * 0.55 + pore.from.y * pore.from.y * 2.4),
            )
        } else {
            0.0
        };
        let mut colour = look.early.lerp(
            look.late,
            (late * look.rings + 0.10 * streak + 0.07 * fibre).clamp(0.0, 1.0),
        );
        colour *= self.tint * (1.0 + 0.10 * wander + 0.06 * streak);
        colour *= Vec3::new(1.0 + self.warm, 1.0, 1.0 - 1.4 * self.warm);
        colour = colour.lerp(look.pore, 0.72 * hole);
        colour = colour.lerp(look.pore, 0.85 * dark);
        let rough = look.rough + 0.07 * late * look.rings + 0.05 * fibre + 0.25 * hole;
        let height = 2.0e-5 * late * look.rings + 0.7e-5 * fibre - 4.5e-5 * hole;
        match look.paint {
            None => Dot::new(colour, rough, height),
            Some(paint) => {
                // Marks of the brush, and a little of the wood below.
                let brush = waves(
                    Vec2::new(along * count(0.4) as f32, across * 900.0),
                    IVec2::new(count(0.4), 1 << 15),
                    self.seed ^ 31,
                );
                let shade = 1.0 + 0.012 * wander + 0.01 * brush;
                Dot::new(
                    paint * shade,
                    look.rough + 0.04 * brush,
                    height * 0.6 + 1.3e-5 * brush,
                )
            }
        }
    }
}

fn varnish() -> Matter {
    Matter {
        bend: 1.5,
        grain: 0.2,
        ..Matter::default()
    }
}

/// Eight boards of 15 cm next to each other without gaps, 2.4 m long, with the grain to the right. For
/// furniture, and for floors whose boards are laid one by one.
pub fn boards(seed: u32, wood: Wood, side: u32) -> Surface {
    const COUNT: usize = 8;
    let metres = Vec2::new(2.4, 1.2);
    let look = wood.look();
    let knots = if matches!(wood, Wood::Pine | Wood::Oak | Wood::Grey) {
        0.4
    } else {
        0.1
    };
    let cuts: [Cut; COUNT] = std::array::from_fn(|i| Cut::new(sub(seed, i as u32), 0.15, knots));
    Canvas::new(side, metres, |p| {
        let at = p.y * COUNT as f32;
        let board = (at as usize).min(COUNT - 1);
        cuts[board].at(p.x, (at - board as f32 - 0.5) * 0.15, metres.x, &look)
    })
    .reflecting(look.reflects)
    .finish(varnish())
}

/// The top of an old table: boards under polished varnish, with the scratches of many years and dust
/// where nobody wiped. `much` is how bad it is, from 0 to 1.
pub fn varnished(seed: u32, wood: Wood, much: f32, side: u32) -> Surface {
    const COUNT: usize = 8;
    let metres = Vec2::splat(1.2);
    let look = Look {
        rough: 0.12,
        ..wood.look()
    };
    let cuts: [Cut; COUNT] = std::array::from_fn(|i| Cut::new(sub(seed, i as u32), 0.15, 0.05));
    Canvas::new(side, metres, |p| {
        let at = p.y * COUNT as f32;
        let board = (at as usize).min(COUNT - 1);
        let mut dot = cuts[board].at(p.x, (at - board as f32 - 0.5) * 0.15, metres.x, &look);
        // Varnish fills the pores.
        dot.height *= 0.15;
        dot
    })
    .scratched(0.25 + 0.6 * much, sub(seed, 1))
    .dusty(much, sub(seed, 2))
    .reflecting(look.reflects)
    .finish(varnish())
}

/// The gap between boards: how deep, from the distance to it in metres.
fn gap(far: f32, wide: f32) -> f32 {
    1.0 - smooth(wide * 0.5, wide * 0.5 + 0.0012, far)
}

fn joined(dot: Dot, gap: f32) -> Dot {
    let dirt = Dot::new(srgb(28, 22, 17), 0.95, dot.height - 0.0016);
    dot.over(dirt, gap)
}

/// A floor of boards: 14 cm wide, laid with their ends at random places. 2.8 m on each side, with the
/// grain to the right.
pub fn planks(seed: u32, wood: Wood, side: u32) -> Surface {
    const ROWS: usize = 20;
    let metres = Vec2::splat(2.8);
    let look = wood.look();
    let wide = metres.y / ROWS as f32;
    // Two boards in each row, that end where the next one begins.
    let rows: [([Cut; 2], [f32; 2]); ROWS] = std::array::from_fn(|i| {
        let mut dice = Dice::new(sub(seed, 100 + i as u32));
        let start = dice.unit();
        (
            std::array::from_fn(|_| Cut::new(dice.whole(), wide, 0.25)),
            [start, start + dice.within(0.35, 0.65)],
        )
    });
    Canvas::new(side, metres, |p| {
        let at = p.y * ROWS as f32;
        let row = (at as usize).min(ROWS - 1);
        let across = (at - row as f32 - 0.5) * wide;
        let (cuts, ends) = &rows[row];
        let from = |end: f32| {
            let d = p.x - end;
            d - libm::floorf(d)
        };
        let (first, second) = (from(ends[0]), from(ends[1]));
        let board = usize::from(second < first);
        let end = first.min(1.0 - first).min(second).min(1.0 - second) * metres.x;
        let dot = cuts[board].at(p.x, across, metres.x, &look);
        let far = (wide / 2.0 - across.abs()).min(end);
        joined(dot, gap(far, 0.0008))
    })
    .scratched(0.25, sub(seed, 1))
    .reflecting(look.reflects)
    .finish(varnish())
}

/// Parquet of short boards in a herringbone pattern, 7 x 42 cm each. The picture is 1.68 m wide and
/// high.
pub fn parquet(seed: u32, wood: Wood, side: u32) -> Surface {
    const LONG: i32 = 6;
    const STEPS: i32 = 24;
    let metres = Vec2::splat(1.68);
    let wide = metres.x / STEPS as f32;
    let look = wood.look();
    // On a grid of squares as wide as a board, each board covers 6 squares. In row `y`, a board that
    // lies begins at each `x = y`, and one that stands follows it.
    Canvas::new(side, metres, |p| {
        let at = p * STEPS as f32;
        let square = IVec2::new(libm::floorf(at.x) as i32, libm::floorf(at.y) as i32);
        let step = (square.x - square.y).rem_euclid(2 * LONG);
        let (lies, along, across, name) = if step < LONG {
            let start = square.x - step;
            let along = (at.x - start as f32) / LONG as f32;
            (
                true,
                along,
                at.y - square.y as f32 - 0.5,
                IVec2::new(start, square.y),
            )
        } else {
            // A standing board begins at the top where the lying one of that row has ended.
            let below = 2 * LONG - 1 - step;
            let start = square.y - below;
            let along = (at.y - start as f32) / LONG as f32;
            (
                false,
                along,
                at.x - square.x as f32 - 0.5,
                IVec2::new(square.x, start),
            )
        };
        let id = hash(
            sub(seed, u32::from(lies)),
            name.x.rem_euclid(STEPS),
            name.y.rem_euclid(STEPS),
        );
        let cut = Cut::new(id, wide, 0.03);
        let shift = unit(hash(id, 9, 9));
        let mut dot = cut.at(shift + along * 0.3, across * wide, 1.4, &look);
        let ends = (0.5 - (along - 0.5).abs()) * LONG as f32 * wide;
        let far = ((0.5 - across.abs()) * wide).min(ends);
        dot = joined(dot, gap(far, 0.0005));
        dot
    })
    .scratched(0.2, sub(seed, 1))
    .reflecting(look.reflects)
    .finish(varnish())
}
