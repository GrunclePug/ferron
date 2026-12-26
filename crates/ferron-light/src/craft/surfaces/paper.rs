//! What people print, paint and bind, and coloured glass.

use glam::{IVec2, Vec2, Vec3};

use crate::craft::letters::{to_lines, words};
use crate::craft::noise::{Dice, cells, hash, layers, mix, smooth, unit, waves};
use crate::craft::paint::{Canvas, Dot, Surface, bright, srgb};
use crate::craft::surfaces::sub;
use crate::{Bands, Matter};

/// Paper with fibres, 30 cm wide and high. `through` is the part of the light that goes through a
/// sheet: 0.35 for a lantern.
pub fn paper(seed: u32, colour: [u8; 3], reflects: f32, through: f32, side: u32) -> Surface {
    let [r, g, b] = colour;
    let pulp = srgb(r, g, b);
    let sheet = Bands::of_colour((pulp / bright(pulp)).to_array()) * through;
    Canvas::new(side, Vec2::splat(0.3), |p| {
        let cloud = layers(p * 26.0, IVec2::splat(26), 4, seed ^ 1);
        let mut fibre: f32 = 0.0;
        for i in 0..3 {
            let count = 24;
            let cell = cells(p * count as f32, IVec2::splat(count), 0.0, sub(seed, i));
            let (sin, cos) = libm::sincosf(unit(cell.id) * std::f32::consts::TAU);
            let along = cell.from.x * cos + cell.from.y * sin;
            let across = cell.from.y * cos - cell.from.x * sin + 0.5 * along * along;
            fibre = fibre.max(
                (1.0 - smooth(0.004, 0.022, across.abs())) * (1.0 - smooth(0.3, 0.45, along.abs())),
            );
        }
        Dot::new(
            pulp * (1.0 + 0.03 * cloud - 0.10 * fibre),
            0.9,
            3.0e-5 * cloud + 2.0e-5 * fibre,
        )
    })
    .reflecting(reflects)
    .finish(Matter {
        bend: 1.0,
        thin: through > 0.0,
        through: sheet,
        ..Matter::default()
    })
}

/// Fields of the picture of [`books`]: columns and rows.
pub(crate) const BOOKS: [u32; 2] = [32, 4];

/// The backs of 128 books, each 4.5 cm wide and 25 cm high, with titles in gold. Shapes from
/// [`crate::craft::shelf`] use one of them for each book.
pub fn books(seed: u32, side: u32) -> Surface {
    const TITLES: [&str; 48] = [
        "OPTICS",
        "NEWTON",
        "HUYGENS",
        "MAXWELL",
        "WAVES",
        "COLOUR",
        "FERMAT",
        "SNELL",
        "FRESNEL",
        "YOUNG",
        "ALHAZEN",
        "KEPLER",
        "GALILEI",
        "ON LIGHT",
        "THE SUN",
        "PRISMS",
        "MIRRORS",
        "ETHER",
        "SPECTRA",
        "SHADOWS",
        "ATLAS",
        "HERBARIUM",
        "THE SEA",
        "POEMS",
        "LETTERS",
        "FAUST",
        "HAMLET",
        "ILIAD",
        "ODYSSEY",
        "TRAVELS",
        "ALPS",
        "BIRDS",
        "MOTHS",
        "STARS",
        "COMETS",
        "MAPS",
        "GARDENS",
        "ROSES",
        "HISTORY",
        "ROME",
        "ATHENS",
        "MUSIC",
        "FUGUES",
        "CHESS",
        "CLOCKS",
        "GLASS",
        "STONES",
        "RIVERS",
    ];
    let bindings = [
        srgb(88, 36, 32),
        srgb(36, 52, 40),
        srgb(30, 38, 62),
        srgb(94, 66, 44),
        srgb(48, 30, 22),
        srgb(128, 96, 62),
        srgb(186, 168, 132),
        srgb(66, 24, 34),
        srgb(26, 26, 28),
        srgb(110, 104, 92),
        srgb(136, 68, 50),
        srgb(52, 74, 82),
    ];
    struct Back {
        colour: Vec3,
        label: Option<Vec3>,
        cloth: bool,
        bands: i32,
        gold: bool,
        wide: f32,
        lines: Vec<Vec<Vec2>>,
        worn: f32,
    }
    let count = BOOKS[0] * BOOKS[1];
    let backs: Vec<Back> = (0..count)
        .map(|i| {
            let mut dice = Dice::new(sub(seed, i));
            let (wide, lines) = words(
                TITLES[(i as usize + dice.below(3) * 16) % TITLES.len()],
                0.16,
            );
            let colour = dice.pick(&bindings) * dice.within(0.7, 1.35);
            Back {
                colour,
                label: dice
                    .chance(0.4)
                    .then(|| dice.pick(&[srgb(70, 20, 18), srgb(22, 24, 30), srgb(44, 58, 40)])),
                cloth: dice.chance(0.45),
                bands: dice.pick(&[0, 0, 4, 5, 5]),
                gold: bright(colour) < 0.25,
                wide,
                lines,
                worn: dice.unit(),
            }
        })
        .collect();
    Canvas::new(
        side,
        Vec2::new(0.045 * BOOKS[0] as f32, 0.25 * BOOKS[1] as f32),
        |p| {
            let at = p * Vec2::new(BOOKS[0] as f32, BOOKS[1] as f32);
            let field = Vec2::new(libm::floorf(at.x), libm::floorf(at.y));
            let back = &backs
                [(field.y as usize * BOOKS[0] as usize + field.x as usize).min(count as usize - 1)];
            // From -1 to 1 across, and in parts of the height from the top.
            let across = (at.x - field.x) * 2.0 - 1.0;
            let down = at.y - field.y;
            let grain = cells(
                p * Vec2::new(900.0, 640.0),
                IVec2::new(900, 640),
                0.2,
                seed ^ 1,
            );
            let cloud = layers(p * Vec2::new(64.0, 24.0), IVec2::new(64, 24), 4, seed ^ 2);
            let weave = waves(
                p * Vec2::new(1440.0, 1000.0),
                IVec2::new(1440, 1000),
                seed ^ 3,
            );
            let mut colour = back.colour * (1.0 + 0.16 * cloud);
            let mut rough = 0.45;
            let mut height = 0.0;
            if back.cloth {
                colour *= 1.0 + 0.16 * weave;
                rough = 0.85;
                height += 4.0e-5 * weave;
            } else {
                let crease = 1.0 - smooth(0.0, 0.2, grain.border());
                colour *= 1.0 - 0.25 * crease;
                height -= 5.0e-5 * crease;
            }
            // The sun and hands have made it lighter at the top and at the edges.
            let used =
                smooth(0.75, 1.0, across.abs()) + smooth(0.06, 0.0, down) + smooth(0.95, 1.0, down);
            colour = colour.lerp(back.colour * 1.7 + 0.02, (0.5 * used * back.worn).min(0.8));
            let mut gold: f32 = 0.0;
            let line = |at: f32, wide: f32| 1.0 - smooth(wide, wide + 0.0024, (down - at).abs());
            if back.bands > 0 {
                for i in 1..=back.bands {
                    let at = i as f32 / (back.bands + 1) as f32;
                    height += 0.0016 * (1.0 - smooth(0.004, 0.011, (down - at).abs()));
                    gold = gold
                        .max(line(at - 0.018, 0.0012))
                        .max(line(at + 0.018, 0.0012));
                }
            } else {
                gold = gold
                    .max(line(0.07, 0.002))
                    .max(line(0.085, 0.0008))
                    .max(line(0.93, 0.002));
            }
            let place = if back.bands > 0 {
                1.5 / (back.bands + 1) as f32
            } else {
                0.32
            };
            // The title runs down the back, or across a label if it is short.
            let long = 0.25;
            let high = 0.017;
            let half = back.wide * high / 2.0;
            let q = Vec2::new(
                (down - place) * long + half.min(0.06),
                across * 0.0225 + high / 2.0,
            );
            let squeeze = (0.12 / (2.0 * half)).min(1.0);
            let far = to_lines(Vec2::new(q.x / high / squeeze, q.y / high), &back.lines) * high;
            if let Some(label) = back.label
                && (q.x - half.min(0.06)).abs() < half.min(0.06) + 0.008
                && across.abs() < 0.72
            {
                colour = label;
                rough = 0.4;
                height += 1.0e-4;
            }
            gold = gold.max(1.0 - smooth(0.0008, 0.0016, far));
            gold *= 0.55 + 0.45 * smooth(-0.35, 0.1, cloud + 0.5 - 0.6 * back.worn);
            let print = if back.gold || back.label.is_some() {
                Dot {
                    colour: srgb(255, 208, 120),
                    rough: 0.35,
                    metal: 1.0,
                    height: height - 1.0e-4,
                }
            } else {
                Dot::new(srgb(40, 28, 22), 0.6, height - 1.0e-4)
            };
            Dot::new(colour, rough, height).over(print, gold)
        },
    )
    .finish(Matter {
        bend: 1.5,
        ..Matter::default()
    })
}

/// A page with lines of ink that one can't quite read, 21 x 29.7 cm.
pub fn writing(seed: u32, printed: bool, side: u32) -> Surface {
    Canvas::new(side, Vec2::new(0.21, 0.297), |p| {
        let page = srgb(240, 232, 212) * (1.0 + 0.02 * layers(p * 12.0, IVec2::splat(12), 4, seed));
        let rows = if printed { 42.0 } else { 26.0 };
        let at = p.y * rows;
        let row = libm::floorf(at) as i32;
        let inside = at - row as f32;
        let margin = 0.13;
        let end = 1.0 - margin - 0.25 * smooth(0.6, 1.0, unit(hash(seed, row, 1)));
        let empty = row < 3 || row > rows as i32 - 4 || hash(seed, row, 2).is_multiple_of(9);
        let mut ink: f32 = 0.0;
        if !empty && p.x > margin && p.x < end {
            let count = if printed { 260 } else { 120 };
            let stroke = waves(
                Vec2::new(
                    p.x * count as f32 + if printed { 0.0 } else { inside * 1.2 },
                    inside * 2.0 + row as f32 * 7.0,
                ),
                IVec2::new(count, 1 << 12),
                seed ^ 3,
            );
            let word = waves(
                Vec2::new(p.x * 30.0, row as f32 * 3.0 + 0.5),
                IVec2::new(30, 1 << 12),
                seed ^ 4,
            );
            let line = smooth(0.30, 0.36, inside) * (1.0 - smooth(0.62, 0.70, inside));
            ink = line * smooth(0.05, 0.16, stroke.abs()) * smooth(-0.42, -0.36, word);
        }
        let black = if printed {
            srgb(38, 34, 32)
        } else {
            srgb(30, 40, 78)
        };
        Dot::new(page.lerp(black, 0.85 * ink), 0.85, 1.0e-5 * ink)
    })
    .finish(Matter {
        bend: 1.3,
        ..Matter::default()
    })
}

/// What a [`painting`] shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scene {
    /// The Sun goes down over the sea.
    Sea,
    /// Hills behind each other in the haze.
    Hills,
    /// Fields of colour.
    Shapes,
    /// A lake among mountains.
    Lake,
    /// A vase with flowers on a dark ground.
    Flowers,
}

/// Oil on canvas. The picture is the whole painting: `metres` wide and high.
pub fn painting(seed: u32, scene: Scene, metres: Vec2, side: u32) -> Surface {
    // Pieces of colour: where they are, how large, how they are turned, and more.
    struct Piece {
        middle: Vec2,
        half: Vec2,
        turn: f32,
        round: bool,
        colour: Vec3,
    }
    let mut dice = Dice::new(seed ^ 77);
    let shapes: Vec<Piece> = (0..13)
        .map(|_| Piece {
            middle: Vec2::new(dice.unit(), dice.unit()),
            half: Vec2::new(dice.within(0.04, 0.24), dice.within(0.02, 0.3)),
            turn: dice.about(0.5),
            round: dice.chance(0.4),
            colour: dice.pick(&[
                srgb(176, 74, 54),
                srgb(38, 64, 92),
                srgb(214, 166, 82),
                srgb(36, 36, 38),
                srgb(112, 138, 128),
                srgb(206, 138, 114),
            ]),
        })
        .collect();
    let blossoms: Vec<Piece> = (0..46)
        .map(|i| {
            let turn = dice.unit() * std::f32::consts::TAU;
            let out = libm::sqrtf(dice.unit());
            let (sin, cos) = libm::sincosf(turn);
            let round = i >= 16;
            Piece {
                middle: Vec2::new(0.5 + 0.34 * out * cos, 0.38 + 0.27 * out * sin),
                half: Vec2::splat(dice.within(0.03, 0.075)),
                turn,
                round,
                colour: if round {
                    dice.pick(&[
                        srgb(228, 214, 196),
                        srgb(196, 82, 74),
                        srgb(226, 172, 86),
                        srgb(208, 140, 152),
                        srgb(118, 78, 120),
                    ])
                } else {
                    srgb(66, 86, 50)
                },
            }
        })
        .collect();
    let paint = |p: Vec2| -> Vec3 {
        let noise = |q: Vec2, x: i32, y: i32, much: u32, s: u32| {
            layers(
                q * Vec2::new(x as f32, y as f32),
                IVec2::new(x, y),
                much,
                seed ^ s,
            )
        };
        match scene {
            Scene::Sea => {
                let line = 0.56;
                let sun = Vec2::new(0.62, 0.47);
                let wide = metres.x / metres.y;
                if p.y < line {
                    let t = p.y / line;
                    let cloud = smooth(0.0, 0.5, noise(p + Vec2::new(0.0, 0.1 * p.x), 4, 13, 5, 1));
                    let sky = srgb(42, 62, 104)
                        .lerp(srgb(240, 150, 82), t * t)
                        .lerp(srgb(252, 214, 130), smooth(0.8, 1.0, t));
                    let far = ((p - sun) * Vec2::new(wide, 1.0)).length();
                    let sky = sky
                        .lerp(srgb(196, 92, 78), 0.7 * cloud * t)
                        .lerp(srgb(92, 74, 104), 0.5 * cloud * (1.0 - t));
                    sky.lerp(
                        srgb(255, 244, 200),
                        libm::expf(-far * 9.0) + (1.0 - smooth(0.034, 0.040, far)),
                    )
                } else {
                    let t = (p.y - line) / (1.0 - line);
                    let wave = noise(Vec2::new(p.x, libm::sqrtf(t)), 9, 46, 3, 2);
                    let sea = srgb(150, 110, 100).lerp(srgb(22, 46, 74), smooth(0.0, 0.7, t));
                    let path = libm::expf(-((p.x - sun.x) / (0.03 + 0.12 * t)).powi_two())
                        * smooth(-0.1, 0.3, wave);
                    (sea * (1.0 + 0.5 * wave)).lerp(srgb(255, 208, 130), 0.85 * path)
                }
            }
            Scene::Hills => {
                let mut colour = srgb(226, 214, 190).lerp(srgb(150, 178, 200), 1.0 - p.y);
                for i in 0..7 {
                    let t = i as f32 / 6.0;
                    let line = 0.34
                        + 0.6 * t * t
                        + 0.10
                            * (1.0 - 0.6 * t)
                            * noise(Vec2::new(p.x, 0.5 + i as f32), 2 + i, 16, 4, 3);
                    let near = srgb(176, 188, 194).lerp(srgb(46, 60, 34), t);
                    let tree = 1.0 + 0.4 * noise(p, 60, 60, 3, 4 + i as u32) * t;
                    colour = colour.lerp(near * tree, smooth(line, line + 0.004, p.y));
                }
                colour
            }
            Scene::Shapes => {
                let mut colour = srgb(226, 216, 196);
                for piece in &shapes {
                    let (sin, cos) = libm::sincosf(piece.turn);
                    let d = p - piece.middle;
                    let q = Vec2::new(d.x * cos + d.y * sin, d.y * cos - d.x * sin);
                    let far = if piece.round {
                        (q / piece.half.x).length() - 1.0
                    } else {
                        (q.abs() / piece.half - 1.0).max_element()
                    };
                    if far < 0.1 {
                        let far = far + 0.02 * noise(p, 30, 30, 2, 5);
                        let tone = 1.0 + 0.2 * noise(p, 7, 7, 4, 6);
                        colour =
                            colour.lerp(piece.colour * tone, 0.93 * (1.0 - smooth(0.0, 0.02, far)));
                    }
                }
                colour
            }
            Scene::Lake => {
                let line = 0.6;
                let t = if p.y < line {
                    p.y
                } else {
                    (2.0 * line - p.y).max(0.0)
                };
                let ripple = if p.y < line {
                    0.0
                } else {
                    0.012 * noise(p, 5, 60, 3, 7)
                };
                let x = p.x + ripple;
                let ridge = |base: f32, high: f32, count: i32, s: u32| {
                    base - high * veins_line(x, count, seed ^ s)
                };
                let mut colour = srgb(96, 138, 178).lerp(srgb(232, 222, 206), t / line);
                let cloud = smooth(0.1, 0.6, noise(Vec2::new(x, t), 3, 9, 5, 8));
                colour = colour.lerp(srgb(246, 242, 236), 0.7 * cloud);
                let far = ridge(0.42, 0.3, 3, 9);
                let snow = smooth(
                    0.0,
                    0.2,
                    noise(Vec2::new(x, t), 24, 24, 4, 10) + (0.36 - t) * 3.0,
                );
                colour = colour.lerp(
                    srgb(92, 104, 122).lerp(srgb(240, 240, 244), snow),
                    smooth(far, far + 0.004, t),
                );
                let near = ridge(0.56, 0.12, 5, 11);
                let wood = srgb(40, 62, 46) * (1.0 + 0.5 * noise(Vec2::new(x, t), 70, 50, 3, 12));
                colour = colour.lerp(wood, smooth(near, near + 0.004, t));
                if p.y > line {
                    colour * 0.72 + srgb(20, 34, 44) * 0.3
                } else {
                    colour
                }
            }
            Scene::Flowers => {
                let glow = libm::expf(-(p - Vec2::new(0.35, 0.4)).length_squared() * 5.0);
                let mut colour = srgb(30, 24, 20).lerp(srgb(92, 70, 48), glow)
                    * (1.0 + 0.2 * noise(p, 6, 6, 5, 13));
                let table = 0.84;
                if p.y > table {
                    colour = srgb(96, 58, 34)
                        * (1.0 + 0.25 * noise(p, 3, 40, 3, 14))
                        * (0.6 + 0.6 * glow);
                }
                let vase = Vec2::new((p.x - 0.5) / 0.14, (p.y - 0.76) / 0.16);
                if vase.length() < 1.0 {
                    let shade = (0.5 - 0.6 * vase.x - 0.2 * vase.y).clamp(0.08, 1.0);
                    colour = srgb(70, 104, 142) * shade
                        + Vec3::splat(0.7)
                            * libm::expf(-(vase - Vec2::new(-0.4, -0.3)).length_squared() * 30.0);
                }
                for piece in &blossoms {
                    let q = (p - piece.middle) / piece.half;
                    if q.length_squared() > 1.0 {
                        continue;
                    }
                    let (petals, deep) = if piece.round {
                        (6.0, 0.28)
                    } else {
                        (2.0, 0.75)
                    };
                    let bow = libm::cosf(libm::atan2f(q.y, q.x) * petals + piece.turn);
                    let r = q.length() / (1.0 - deep * (0.5 + 0.5 * bow));
                    if r < 1.0 {
                        let light = (0.75 - 0.35 * q.x - 0.35 * q.y) * (0.55 + 0.45 * r);
                        let petal = 1.0 + 0.25 * libm::sinf(r * 11.0 + piece.turn);
                        colour = piece.colour * light.clamp(0.1, 1.3) * petal;
                        if piece.round && r < 0.2 {
                            colour = srgb(120, 86, 44);
                        }
                    }
                }
                colour
            }
        }
    };
    Canvas::new(side, metres, |p| {
        // Each stroke of the brush has the colour of its middle.
        let mut best = (0.0, Vec3::ZERO, 0.0);
        let strokes = Vec2::new(metres.x, metres.y) * 95.0;
        for layer in 0..3 {
            let count = (strokes * [0.5, 0.8, 1.2][layer as usize])
                .max(Vec2::splat(6.0))
                .as_ivec2();
            let cell = cells(p * count.as_vec2(), count, 0.0, sub(seed, 300 + layer));
            let (sin, cos) = libm::sincosf(2.2 * waves(p * 5.0, IVec2::splat(5), seed ^ 21) + 0.4);
            let along = cell.from.x * cos + cell.from.y * sin;
            let across = cell.from.y * cos - cell.from.x * sin;
            let inside = 1.0 - (along * along / 0.72 + across * across / 0.12);
            if inside > 0.0 || layer == 0 {
                let middle =
                    (p - cell.from / count.as_vec2()).clamp(Vec2::splat(0.002), Vec2::splat(0.998));
                let hair = waves(
                    Vec2::new(along * 2.0, across * 26.0) + unit(cell.id) * 50.0,
                    IVec2::splat(1 << 12),
                    seed,
                );
                let tone = 1.0 + 0.16 * (unit(hash(cell.id, 1, 1)) - 0.5) + 0.08 * hair;
                best = (
                    layer as f32 * 0.35 + inside.max(0.0) + 0.25 * hair,
                    paint(middle) * tone,
                    hair,
                );
            }
        }
        let (thick, colour, hair) = best;
        let weave = waves(
            p * Vec2::new(metres.x, metres.y) * 1500.0,
            (metres * 1500.0).as_ivec2(),
            seed ^ 22,
        );
        Dot::new(
            colour.max(Vec3::splat(0.004)),
            0.32 + 0.06 * hair,
            0.00022 * thick + 0.00003 * weave,
        )
    })
    .finish(Matter {
        bend: 1.5,
        ..Matter::default()
    })
}

/// The line of a ridge from 0 to 1.
fn veins_line(x: f32, count: i32, seed: u32) -> f32 {
    crate::craft::noise::veins(
        Vec2::new(x * count as f32, 0.37),
        IVec2::new(count, 1 << 10),
        5,
        seed,
    )
    .clamp(0.4, 1.0)
        / 0.6
        - 0.66
}

trait Square {
    fn powi_two(self) -> f32;
}

impl Square for f32 {
    fn powi_two(self) -> f32 {
        self * self
    }
}

/// Fields of the picture of [`stained`] in each direction.
pub(crate) const PANES: u32 = 4;

/// Colours that glass makers have had for 800 years, for [`stained`]: clear, straw, gold, amber, four
/// blues, two greens, four reds, violet and a dark grey.
pub const GLASS: [[u8; 3]; 16] = [
    [236, 238, 226],
    [240, 224, 160],
    [246, 188, 54],
    [226, 128, 30],
    [22, 44, 168],
    [30, 84, 206],
    [70, 140, 220],
    [146, 190, 226],
    [18, 118, 62],
    [92, 164, 66],
    [186, 14, 22],
    [214, 40, 30],
    [138, 8, 26],
    [226, 122, 122],
    [96, 34, 138],
    [70, 72, 78],
];

/// Glass that was coloured in the oven, blown and rolled, in 4 x 4 fields with a colour each. The
/// picture says how much of the light goes through. `colours` are what one sees with white light
/// behind them, in sRGB.
pub fn stained(seed: u32, colours: &[[u8; 3]; 16], side: u32) -> Surface {
    let colours = colours.map(|[r, g, b]| srgb(r, g, b));
    let mut surface = Canvas::new(side, Vec2::ONE, |p| {
        let at = p * PANES as f32;
        let field = Vec2::new(libm::floorf(at.x), libm::floorf(at.y));
        let colour = colours[(field.y * PANES as f32 + field.x) as usize % 16];
        // Streaks from the blowing, bubbles, and glass that is thicker here and there.
        let streak = layers(p * Vec2::new(9.0, 40.0), IVec2::new(9, 40), 4, seed ^ 1);
        let thick = layers(p * 9.0, IVec2::splat(9), 4, seed ^ 2);
        let bubble = cells(p * 110.0, IVec2::splat(110), 0.0, seed ^ 3);
        let small = if bubble.id.is_multiple_of(9) {
            1.0 - smooth(0.05, 0.16, bubble.near)
        } else {
            0.0
        };
        // Thicker glass has a purer colour (Beer and Lambert).
        let deep = 1.0 + 0.45 * thick + 0.25 * streak;
        let colour = colour.max(Vec3::splat(1e-3));
        let through = Vec3::from(colour.to_array().map(|c| libm::powf(c, deep)));
        Dot::new(
            through * (1.0 - 0.25 * small),
            1.0,
            0.0011 * thick + 0.0005 * streak + 0.0002 * small,
        )
    })
    .finish(Matter {
        thin: true,
        clear: 1.0,
        bend: 1.52,
        ..Matter::default()
    });
    surface.matter.rough = 0.0;
    surface
}

/// How much one mixes into two, for those who paint by hand.
pub(crate) fn between(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    std::array::from_fn(|i| mix(f32::from(a[i]), f32::from(b[i]), t) as u8)
}
