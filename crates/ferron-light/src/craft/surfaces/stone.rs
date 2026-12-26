//! Walls, stone and everything that is fired or poured.

use glam::{IVec2, Vec2, Vec3};

use crate::Matter;
use crate::craft::noise::{Cell, cells, hash, layers, mix, smooth, unit, waves};
use crate::craft::paint::{Canvas, Dot, Surface, srgb};
use crate::craft::surfaces::sub;

fn mineral(bend: f32, grain: f32) -> Matter {
    Matter {
        bend,
        grain,
        ..Matter::default()
    }
}

/// Lengths as a whole number of steps in a picture.
fn steps(metres: f32, step: f32) -> i32 {
    (libm::roundf(metres / step) as i32).max(1)
}

/// A wall with paint from a roller on smooth plaster, 1.2 m wide and high. `colour` is sRGB, and
/// `reflects` how much of the light comes back: 0.8 for white paint.
pub fn plaster(seed: u32, colour: [u8; 3], reflects: f32, side: u32) -> Surface {
    let [r, g, b] = colour;
    let paint = srgb(r, g, b);
    let metres = 1.2;
    let (skin, wide) = (steps(metres, 0.0032), steps(metres, 0.4));
    Canvas::new(side, Vec2::splat(metres), |p| {
        // The skin of an orange, as rollers leave it.
        let peel = layers(p * skin as f32, IVec2::splat(skin), 2, seed);
        let trowel = layers(p * wide as f32, IVec2::splat(wide), 4, seed ^ 1);
        let fleck = layers(p * 40.0, IVec2::splat(40), 3, seed ^ 2);
        let shade = 1.0 + 0.012 * trowel + 0.01 * fleck;
        Dot::new(
            paint * shade,
            0.62 + 0.05 * fleck,
            7.0e-5 * peel + 3.0e-4 * trowel,
        )
    })
    .reflecting(reflects)
    .finish(mineral(1.45, 0.4))
}

/// A wall of bricks, 24 x 7.1 cm with joints of 1 cm, 2 m wide and 1.944 m high. `reflects` is 0.18
/// for red bricks.
pub fn bricks(seed: u32, colour: [u8; 3], reflects: f32, side: u32) -> Surface {
    const WIDE: i32 = 8;
    const HIGH: i32 = 24;
    let metres = Vec2::new(2.0, 1.944);
    let [r, g, b] = colour;
    let clay = srgb(r, g, b);
    let mortar = srgb(176, 168, 154);
    let brick = metres / Vec2::new(WIDE as f32, HIGH as f32);
    Canvas::new(side, metres, |p| {
        let row = (p.y * HIGH as f32) as i32;
        // Half a brick further in each row, and a little crooked.
        let wave = 0.0012 * waves(p * 9.0, IVec2::splat(9), seed ^ 40) / metres.x;
        let x = (p.x + wave) * WIDE as f32 + if row % 2 == 0 { 0.0 } else { 0.5 };
        let column = libm::floorf(x) as i32;
        let id = hash(sub(seed, 3), column.rem_euclid(WIDE), row);
        let part = |n: i32| unit(hash(id, n, 0));
        let inside = Vec2::new(x - column as f32, p.y * HIGH as f32 - row as f32) - 0.5;
        // Distance to the edge of the brick in metres.
        let rough = 0.0022 * layers(p * 70.0, IVec2::splat(70), 3, seed ^ 41);
        let half = brick / 2.0 - Vec2::new(0.0050, 0.0050) - Vec2::new(part(1), part(2)) * 0.0015;
        let from = (inside * brick).abs() - half + rough;
        let out = from.max(Vec2::ZERO).length() + from.max_element().min(0.0);
        let on = 1.0 - smooth(-0.0015, 0.0015, out);
        let sand = layers(p * 260.0, IVec2::splat(260), 3, seed ^ 42);
        let fired = layers(p * 14.0, IVec2::splat(14), 4, seed ^ 43);
        let pit = cells(p * 190.0, IVec2::splat(190), 0.0, seed ^ 44);
        let hole = if pit.id.is_multiple_of(7) {
            1.0 - smooth(0.1, 0.4, pit.near)
        } else {
            0.0
        };
        let burnt = if part(4) < 0.12 { 0.5 } else { 1.0 };
        let tint = burnt * mix(0.72, 1.3, part(5)) * (1.0 + 0.16 * fired + 0.12 * sand);
        let hue = Vec3::new(
            1.0 + 0.10 * (part(6) - 0.5),
            1.0,
            1.0 + 0.25 * (part(7) - 0.5),
        );
        let clay = clay * hue * tint * (1.0 - 0.45 * hole);
        // Edges of old bricks are round.
        let round = 0.0022 * smooth(-0.008, 0.0, out);
        let tilt = (inside.x * (part(8) - 0.5) + inside.y * (part(9) - 0.5)) * 0.0016;
        let brick = Dot::new(
            clay,
            0.9,
            0.0085 - round + tilt + 0.0004 * sand + 0.0005 * fired - 0.0012 * hole,
        );
        let joint = Dot::new(
            mortar * (0.8 + 0.2 * fired + 0.16 * sand),
            0.95,
            0.0022 + 0.0007 * sand + 0.0006 * fired,
        );
        joint.over(brick, on)
    })
    .reflecting(reflects)
    .finish(mineral(1.4, 0.8))
}

/// Concrete as it comes out of a form of boards, 2.4 m wide and high. Reflects 32%.
pub fn concrete(seed: u32, side: u32) -> Surface {
    let metres = 2.4;
    Canvas::new(side, Vec2::splat(metres), |p| {
        let cloud = layers(p * 4.0, IVec2::splat(4), 6, seed);
        let stain = layers(p * Vec2::new(17.0, 3.0), IVec2::new(17, 3), 4, seed ^ 1);
        let grit = layers(p * 420.0, IVec2::splat(420), 2, seed ^ 2);
        // Bubbles of air.
        let bubble = cells(p * 60.0, IVec2::splat(60), 0.0, seed ^ 3);
        let size = 0.05 + 0.16 * unit(hash(bubble.id, 1, 1));
        let hole = if bubble.id.is_multiple_of(6) {
            1.0 - smooth(size * 0.7, size, bubble.near)
        } else {
            0.0
        };
        let board = libm::floorf(p.y * 16.0);
        let line = (p.y * 16.0 - board - 0.5).abs();
        let seam = smooth(0.485, 0.5, line);
        let lift = unit(hash(seed ^ 4, board as i32 % 16, 0));
        let fibre = waves(
            Vec2::new(p.x * 12.0, p.y * 600.0),
            IVec2::new(12, 600),
            seed ^ 5,
        );
        let tone =
            1.0 + 0.13 * cloud + 0.07 * stain + 0.05 * grit + 0.07 * (lift - 0.5) - 0.5 * hole;
        Dot::new(
            srgb(152, 149, 142) * tone * (1.0 - 0.12 * seam),
            0.78 + 0.08 * cloud,
            0.0014 * lift + 0.00012 * fibre + 0.0001 * grit + 0.0012 * seam - 0.0035 * hole
                + 0.0008 * cloud,
        )
    })
    .reflecting(0.32)
    .finish(mineral(1.45, 0.7))
}

/// Tiles of fired clay with a glaze.
#[derive(Clone, Debug)]
pub struct Tiles {
    /// Width and height of one tile with its joint, in metres.
    pub size: Vec2,
    /// Colours in sRGB, among which each tile gets one by chance, or by `pattern`.
    pub colours: Vec<[u8; 3]>,
    /// Which of the colours a place on a tile has: gets the place from -1 to 1 in both directions and
    /// the row and column of the tile.
    pub pattern: Option<fn(Vec2, IVec2) -> usize>,
    /// Joints in sRGB.
    pub grout: [u8; 3],
    /// Half a tile further in every second row.
    pub shifted: bool,
    /// Roughness of the glaze.
    pub rough: f32,
    /// How uneven tiles made by hand are, from 0 to 1.
    pub uneven: f32,
    /// How much light the floor or wall reflects.
    pub reflects: f32,
}

/// A wall or floor of tiles, about 1.2 m wide.
pub fn tiles(seed: u32, kind: &Tiles, side: u32) -> Surface {
    let mut wide = steps(1.2, kind.size.x);
    let mut high = steps(1.2, kind.size.y);
    if kind.shifted {
        high += high % 2;
    }
    // Patterns can go over two tiles.
    wide += wide % 2;
    high += high % 2;
    let count = IVec2::new(wide, high);
    let metres = kind.size * count.as_vec2();
    let colours: Vec<Vec3> = kind
        .colours
        .iter()
        .map(|[r, g, b]| srgb(*r, *g, *b))
        .collect();
    let [r, g, b] = kind.grout;
    let grout = srgb(r, g, b);
    Canvas::new(side, metres, |p| {
        let mut at = p * count.as_vec2();
        let row = libm::floorf(at.y) as i32;
        if kind.shifted && row % 2 != 0 {
            at.x += 0.5;
        }
        let name = IVec2::new((libm::floorf(at.x) as i32).rem_euclid(wide), row);
        let id = hash(sub(seed, 9), name.x, name.y);
        let part = |n: i32| unit(hash(id, n, 0));
        let inside = Vec2::new(at.x - libm::floorf(at.x), at.y - row as f32) - 0.5;
        let half = kind.size / 2.0 - 0.0014;
        let round = 0.002;
        let from = (inside * kind.size).abs() - half + round;
        let out = from.max(Vec2::ZERO).length() + from.max_element().min(0.0) - round;
        let on = 1.0 - smooth(-0.0004, 0.0005, out);
        let glaze = layers(p * 9.0, IVec2::splat(9), 3, seed ^ 51);
        let fine = layers(p * 120.0, IVec2::splat(120), 3, seed ^ 52);
        let which = match kind.pattern {
            Some(pattern) => pattern(inside * 2.0, name),
            None => (part(1) * colours.len() as f32) as usize,
        };
        let colour = colours[which.min(colours.len() - 1)];
        let tone = 1.0 + kind.uneven * (0.35 * (part(2) - 0.5) + 0.10 * glaze) + 0.02 * fine;
        // Glaze is thinner at the edges, where the tile falls off.
        let edge = smooth(-0.004, 0.0, out);
        let tilt =
            inside * kind.size * (Vec2::new(part(3), part(4)) - 0.5) * 0.02 * (0.2 + kind.uneven);
        let tile = Dot::new(
            colour * tone * (1.0 - 0.15 * edge * kind.uneven),
            kind.rough + 0.03 * fine.max(0.0),
            0.0016 + tilt.element_sum() - 0.0007 * edge * edge
                + kind.uneven * (0.00025 * glaze + 0.000_01 * fine),
        );
        let joint = Dot::new(
            grout * (1.0 + 0.2 * layers(p * 30.0, IVec2::splat(30), 4, seed ^ 53)),
            0.92,
            0.0004 + 0.0001 * fine,
        );
        joint.over(tile, on)
    })
    .reflecting(kind.reflects)
    .finish(mineral(1.5, 0.0))
}

/// Chips of marble in cement, ground and polished, 1 m wide and high. The first colour is the cement.
pub fn terrazzo(seed: u32, colours: &[[u8; 3]], reflects: f32, side: u32) -> Surface {
    let colours: Vec<Vec3> = colours.iter().map(|[r, g, b]| srgb(*r, *g, *b)).collect();
    Canvas::new(side, Vec2::ONE, |p| {
        let sand = layers(p * 300.0, IVec2::splat(300), 2, seed ^ 60);
        let mut dot = Dot::new(colours[0] * (1.0 + 0.08 * sand), 0.16, 0.0);
        for (i, (count, chance)) in [(150, 0.4), (64, 0.5), (30, 0.42)].into_iter().enumerate() {
            let seed = sub(seed, i as u32);
            let bent = p * count as f32
                + 0.12
                    * Vec2::new(
                        waves(p * 2.0 * count as f32, IVec2::splat(2 * count), seed ^ 1),
                        waves(p * 2.0 * count as f32, IVec2::splat(2 * count), seed ^ 2),
                    );
            let cell = cells(bent, IVec2::splat(count), 0.25, seed);
            if unit(cell.id) < chance {
                let id = hash(cell.id, 1, 1);
                // Broken stone has straight sides, so a chip is what is left of a cell after some cuts.
                let mut far = cell.border() - 0.05;
                for cut in 0..3 {
                    let (sin, cos) = libm::sincosf(unit(hash(id, cut, 2)) * std::f32::consts::TAU);
                    far = far.min(
                        0.26 + 0.2 * unit(hash(id, cut, 3)) - cell.from.dot(Vec2::new(cos, sin)),
                    );
                }
                let on = smooth(0.0, 0.03 * count as f32 / 64.0, far);
                let colour = colours[1 + id as usize % (colours.len() - 1)];
                let vein = 0.1 * layers(p * 90.0, IVec2::splat(90), 3, id);
                let chip = Dot::new(
                    colour * (0.85 + 0.3 * unit(hash(id, 4, 4)) + vein),
                    0.09,
                    4.0e-6,
                );
                dot = dot.over(chip, on);
            }
        }
        dot
    })
    .reflecting(reflects)
    .finish(mineral(1.5, 0.0))
}

/// Kinds of polished marble.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marble {
    /// White with grey veins. Reflects 62%.
    White,
    /// Black with white and golden veins. Reflects 5%.
    Black,
    /// Dark green, with light veins. Reflects 9%.
    Green,
    /// Red, with pieces of white. Reflects 14%.
    Red,
    /// Yellow and brown. Reflects 42%.
    Yellow,
}

/// A slab of polished marble, 2 m wide and high.
pub fn marble(seed: u32, kind: Marble, side: u32) -> Surface {
    let reflects = match kind {
        Marble::White => 0.62,
        Marble::Black => 0.05,
        Marble::Green => 0.09,
        Marble::Red => 0.14,
        Marble::Yellow => 0.42,
    };
    Canvas::new(side, Vec2::splat(2.0), |p| {
        let warp = |count: i32, seed: u32| {
            Vec2::new(
                layers(p * count as f32, IVec2::splat(count), 4, seed),
                layers(p * count as f32, IVec2::splat(count), 4, seed ^ 0x55),
            )
        };
        let flow = warp(2, seed ^ 70);
        let q = p + 0.13 * flow;
        // Veins are where a soft landscape is exactly at the height of the sea: thin lines that never
        // end, wider where it is flat.
        let tilted = Vec2::new(q.x + q.y, q.y - q.x);
        let line = |count: i32, wide: f32, seed: u32| {
            let place = tilted * count as f32;
            let land = |place: Vec2| {
                waves(place, IVec2::splat(count), seed)
                    + 0.22 * waves(place * 4.0, IVec2::splat(4 * count), seed ^ 1)
                    + 0.08 * waves(place * 13.0, IVec2::splat(13 * count), seed ^ 2)
            };
            let here = land(place);
            let step = 0.02;
            let slope = Vec2::new(
                land(place + Vec2::X * step) - here,
                land(place + Vec2::Y * step) - here,
            ) / step;
            // Metres from the line, as far as the slope tells.
            let far =
                here.abs() / slope.length().max(0.25) / count as f32 * std::f32::consts::SQRT_2;
            let much = layers(p * 6.0, IVec2::splat(6), 3, seed ^ 3);
            let wide = wide * libm::exp2f(2.2 * much);
            let soft = 0.75 * libm::expf(-far / (wide * 3.5)) * smooth(-0.6, 0.6, much);
            (1.0 - smooth(wide * 0.4, wide, far)).max(soft) * smooth(-0.75, 0.1, much)
        };
        let (large, small) = (line(2, 0.0035, seed ^ 71), line(5, 0.0014, seed ^ 72));
        let hair = line(11, 0.0007, seed ^ 73);
        let mist = layers(q * 5.0, IVec2::splat(5), 6, seed ^ 74);
        let fine = layers(p * 200.0, IVec2::splat(200), 3, seed ^ 75);
        let colour = match kind {
            Marble::White => {
                let base =
                    srgb(236, 234, 229).lerp(srgb(196, 198, 200), smooth(-0.1, 0.9, mist) * 0.7);
                base.lerp(
                    srgb(112, 116, 122),
                    (0.8 * large + 0.5 * small + 0.3 * hair).min(0.9),
                )
            }
            Marble::Black => {
                let base = srgb(24, 23, 24) * (1.0 + 0.3 * mist);
                base.lerp(srgb(206, 202, 194), (0.85 * small + 0.5 * hair).min(0.9))
                    .lerp(srgb(150, 143, 130), 0.40 * large)
            }
            Marble::Green => {
                let base = srgb(34, 62, 46).lerp(srgb(18, 36, 30), smooth(-0.4, 0.5, mist));
                base.lerp(
                    srgb(142, 172, 148),
                    (0.6 * large + 0.45 * small + 0.3 * hair).min(0.8),
                )
            }
            Marble::Red => {
                let base = srgb(132, 66, 54).lerp(srgb(88, 40, 35), smooth(-0.5, 0.5, mist));
                let piece = cells(q * 9.0, IVec2::splat(9), 0.0, seed ^ 76);
                let white = if piece.id.is_multiple_of(4) {
                    1.0 - smooth(0.2, 0.42, piece.near + 0.2 * mist)
                } else {
                    0.0
                };
                base.lerp(
                    srgb(214, 190, 174),
                    (0.8 * white + 0.5 * small + 0.3 * hair).min(0.9),
                )
            }
            Marble::Yellow => {
                let base = srgb(212, 184, 140).lerp(srgb(186, 146, 100), smooth(-0.3, 0.6, mist));
                base.lerp(srgb(124, 78, 48), (0.55 * large + 0.4 * small).min(0.7))
                    .lerp(srgb(238, 222, 190), 0.4 * hair)
            }
        };
        Dot::new(
            colour * (1.0 + 0.03 * fine),
            0.07 + 0.02 * fine.abs(),
            1.2e-6 * fine,
        )
    })
    .reflecting(reflects)
    .finish(mineral(1.53, 0.0))
}

/// Kinds of stone that were cut or split, but not polished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stone {
    /// Pale limestone, of which most cathedrals are. Reflects 45%.
    Lime,
    /// A finer and paler limestone, for what is seen from close by. Reflects 54%.
    Cream,
    /// Sandstone. Reflects 38%.
    Sand,
    /// Grey granite. Reflects 22%.
    Granite,
    /// Dark slate. Reflects 9%.
    Slate,
}

impl Stone {
    fn look(self) -> (Vec3, Vec3, f32, f32) {
        match self {
            Self::Lime => (srgb(204, 192, 168), srgb(168, 154, 128), 0.45, 0.85),
            Self::Cream => (srgb(218, 211, 196), srgb(203, 193, 173), 0.54, 0.8),
            Self::Sand => (srgb(194, 178, 150), srgb(172, 153, 124), 0.38, 0.9),
            Self::Granite => (srgb(140, 138, 134), srgb(92, 90, 90), 0.22, 0.6),
            Self::Slate => (srgb(76, 80, 86), srgb(52, 54, 58), 0.09, 0.55),
        }
    }

    /// Without joints. `p` goes to 1 in a picture of `metres`.
    fn at(self, p: Vec2, metres: f32, seed: u32) -> Dot {
        let (light, dark, _, rough) = self.look();
        let count = |step: f32| steps(metres, step);
        let noise = |step: f32, much: u32, seed: u32| {
            let n = count(step);
            layers(p * n as f32, IVec2::splat(n), much, seed)
        };
        let cloud = noise(0.3, 5, seed ^ 80);
        let grit = noise(0.004, 2, seed ^ 81);
        match self {
            Self::Granite => {
                let n = count(0.004);
                let speck = cells(p * n as f32, IVec2::splat(n), 0.0, seed ^ 82);
                let kind = unit(speck.id);
                let colour = if kind < 0.18 {
                    srgb(34, 33, 34)
                } else if kind < 0.5 {
                    srgb(188, 184, 178)
                } else if kind < 0.6 {
                    srgb(170, 142, 128)
                } else {
                    light.lerp(dark, unit(hash(speck.id, 2, 2)))
                };
                Dot::new(colour * (1.0 + 0.08 * cloud), rough, 0.0002 * grit)
            }
            Self::Slate => {
                let split = noise(0.09, 6, seed ^ 83);
                Dot::new(
                    light.lerp(dark, smooth(-0.4, 0.4, cloud)) * (1.0 + 0.1 * split),
                    rough + 0.1 * split,
                    0.0024 * split + 0.0001 * grit,
                )
            }
            Self::Lime | Self::Cream | Self::Sand => {
                let fine = if self == Self::Cream { 0.45 } else { 1.0 };
                let n = count(0.03);
                let pit = cells(p * n as f32, IVec2::splat(n), 0.0, seed ^ 84);
                let hole = if pit.id.is_multiple_of(9) {
                    1.0 - smooth(0.05, 0.22, pit.near)
                } else {
                    0.0
                };
                let wide = count(0.9);
                let bed = waves(
                    Vec2::new(p.x * wide as f32, p.y * wide as f32 * 14.0 + cloud),
                    IVec2::new(wide, wide * 14),
                    seed ^ 85,
                );
                let tone = 1.0 + (0.12 * cloud + 0.06 * grit + 0.05 * bed - 0.3 * hole) * fine;
                Dot::new(
                    light.lerp(dark, smooth(-0.2, 0.9, cloud + 0.4 * bed)) * tone,
                    rough,
                    0.0016 * cloud * fine + 0.00022 * grit - 0.0014 * hole * fine,
                )
            }
        }
    }
}

/// Stone without joints, 1.6 m wide and high, for slabs, steps and columns.
pub fn stone(seed: u32, kind: Stone, side: u32) -> Surface {
    Canvas::new(side, Vec2::splat(1.6), |p| kind.at(p, 1.6, seed))
        .reflecting(kind.look().2)
        .finish(mineral(1.5, 0.5))
}

/// A wall of cut stones, in rows of 30 cm with stones of different lengths, 3.6 m wide and high.
pub fn ashlar(seed: u32, kind: Stone, side: u32) -> Surface {
    const ROWS: usize = 12;
    let metres = 3.6;
    // Where the stones of each row begin.
    let rows: [Vec<f32>; ROWS] = std::array::from_fn(|row| {
        let mut dice = crate::craft::noise::Dice::new(sub(seed, 200 + row as u32));
        let mut lengths: Vec<f32> = (0..7).map(|_| dice.within(0.7, 1.4)).collect();
        let sum: f32 = lengths.iter().sum();
        let mut at = dice.unit() * 0.12;
        for length in &mut lengths {
            let start = at;
            at += *length / sum;
            *length = start;
        }
        lengths
    });
    Canvas::new(side, Vec2::splat(metres), |p| {
        let at = p.y * ROWS as f32;
        let row = (at as usize).min(ROWS - 1);
        let starts = &rows[row];
        let next = starts
            .iter()
            .position(|start| *start > p.x)
            .unwrap_or(starts.len());
        let (from, to) = match next {
            0 => (starts[starts.len() - 1] - 1.0, starts[0]),
            n if n == starts.len() => (starts[n - 1], starts[0] + 1.0),
            n => (starts[n - 1], starts[n]),
        };
        let stone = if next == 0 { starts.len() } else { next };
        let id = hash(sub(seed, 6), row as i32, stone as i32);
        let part = |n: i32| unit(hash(id, n, 0));
        let half = Vec2::new((to - from) * metres / 2.0, metres / ROWS as f32 / 2.0);
        let inside = Vec2::new(
            (p.x - (from + to) / 2.0) * metres,
            (at - row as f32 - 0.5) * metres / ROWS as f32,
        );
        let worn = 0.004 * layers(p * 50.0, IVec2::splat(50), 3, seed ^ 90);
        let reach = inside.abs() - half + 0.0028 + worn.max(-0.001) * 0.6;
        let out = reach.max(Vec2::ZERO).length() + reach.max_element().min(0.0);
        let on = 1.0 - smooth(-0.001, 0.0015, out);
        let mut dot = kind.at(p, metres, seed ^ (id & 0xff00));
        // The marks of the chisel, in the direction of the mason.
        let turn = if part(1) < 0.5 { 1.0 } else { -1.0 };
        let mark = waves(
            Vec2::new((p.x + turn * p.y) * 420.0, (p.y - turn * p.x) * 40.0),
            IVec2::new(420, 40),
            seed ^ 91,
        );
        dot.colour *= mix(0.82, 1.16, part(2));
        dot.colour *= Vec3::new(
            1.0 + 0.08 * (part(3) - 0.5),
            1.0,
            1.0 - 0.16 * (part(3) - 0.5),
        );
        let tilt = (inside / half).dot(Vec2::new(part(4), part(5)) - 0.5);
        dot.height += 0.006 + 0.0016 * tilt + 0.0002 * mark - 0.002 * smooth(-0.012, 0.0, out);
        let mortar = Dot::new(
            srgb(178, 168, 148) * (0.85 + 0.2 * worn * 200.0),
            0.95,
            0.0018,
        );
        mortar.over(dot, on)
    })
    .reflecting(kind.look().2)
    .finish(mineral(1.5, 0.7))
}

/// Round clay tiles on a roof, 2 m wide and high. Reflects 17%.
pub fn roof(seed: u32, colour: [u8; 3], side: u32) -> Surface {
    let [r, g, b] = colour;
    let clay = srgb(r, g, b);
    Canvas::new(side, Vec2::splat(2.0), |p| {
        let at = p * Vec2::new(12.0, 8.0);
        let row = libm::floorf(at.y) as i32;
        let x = at.x + if row % 2 == 0 { 0.0 } else { 0.5 };
        let name = IVec2::new((libm::floorf(x) as i32).rem_euclid(12), row);
        let id = hash(sub(seed, 7), name.x, name.y);
        let inside = Vec2::new(x - libm::floorf(x), at.y - row as f32);
        let gap = (inside.x - 0.5).abs();
        let on = 1.0 - smooth(0.475, 0.49, gap);
        let moss = layers(p * 11.0, IVec2::splat(11), 5, seed ^ 95);
        let grit = layers(p * 210.0, IVec2::splat(210), 3, seed ^ 96);
        let tone = mix(0.65, 1.3, unit(id)) * (1.0 + 0.15 * grit);
        let colour = (clay * tone).lerp(srgb(74, 80, 52), 0.55 * smooth(0.15, 0.7, moss));
        // Each tile lies on the one below it.
        Dot::new(
            colour * (0.35 + 0.65 * on),
            0.88,
            (0.012 * inside.y + 0.004 * (1.0 - 4.0 * gap * gap)) * on + 0.0006 * grit,
        )
    })
    .reflecting(0.17)
    .finish(mineral(1.45, 0.8))
}

/// How far a place is from the border of its cell, for others who draw cells.
pub(crate) fn cobble(p: Vec2, period: IVec2, seed: u32) -> (Cell, f32) {
    let cell = cells(p, period, 0.2, seed);
    (cell, cell.border())
}

/// A pattern for [`Tiles`] with three colours: stars and petals that go over four tiles.
pub fn star_pattern(place: Vec2, tile: IVec2) -> usize {
    // Turned so that the middle of the star is where four tiles meet.
    let turn = |i: i32| if i.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    let q = Vec2::new(
        (1.0 - place.x * turn(tile.x)) / 2.0,
        (1.0 - place.y * turn(tile.y)) / 2.0,
    );
    let far = q.length();
    let ray = (q.x - q.y).abs();
    let petal = ((q - 0.5).x + (q - 0.5).y).abs() * 0.9 + ray * 2.2;
    if far < 0.16 || petal < 0.26 {
        2
    } else if far < 0.30 || (0.92..1.02).contains(&far) || (1.0 - q.x).max(1.0 - q.y) < 0.24 {
        1
    } else {
        0
    }
}
