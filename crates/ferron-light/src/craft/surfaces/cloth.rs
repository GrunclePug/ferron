//! What is woven, knotted or tanned.

use glam::{IVec2, Vec2, Vec3};

use crate::craft::noise::{cells, hash, layers, mix, smooth, unit, waves};
use crate::craft::paint::{Canvas, Dot, Surface, srgb};
use crate::craft::surfaces::sub;
use crate::{Bands, Matter};

/// Woven cloth with threads of `thread` metres in two colours: the ones that go up, and the ones that
/// go across. `reflects` is how much light comes back, and `through` how much goes through a sheet of
/// it: 0 for thick cloth, 0.3 for a white curtain.
pub fn cloth(
    seed: u32,
    [up, across]: [[u8; 3]; 2],
    thread: f32,
    reflects: f32,
    through: f32,
    side: u32,
) -> Surface {
    let count = ((side as f32 / 9.0) as i32 / 2 * 2).max(8);
    let metres = count as f32 * thread;
    let [up, across] = [up, across].map(|[r, g, b]| srgb(r, g, b));
    let canvas = Canvas::new(side, Vec2::splat(metres), |p| {
        let wave = |seed| 0.12 * waves(p * 14.0, IVec2::splat(14), seed);
        let at = p * count as f32 + Vec2::new(wave(seed ^ 1), wave(seed ^ 2));
        let square = IVec2::new(libm::floorf(at.x) as i32, libm::floorf(at.y) as i32);
        let inside = at - square.as_vec2() - 0.5;
        let over = (square.x + square.y).rem_euclid(2) == 0;
        // The thread on top runs up where `over`, and is highest in the middle of its square.
        let (along, side_of, name, colour) = if over {
            (
                inside.y,
                inside.x,
                hash(sub(seed, 1), square.x.rem_euclid(count), 0),
                up,
            )
        } else {
            (
                inside.x,
                inside.y,
                hash(sub(seed, 2), square.y.rem_euclid(count), 0),
                across,
            )
        };
        let round = libm::sqrtf((1.0 - 3.4 * side_of * side_of).max(0.0));
        let bow = libm::cosf(along * std::f32::consts::PI);
        // Threads are twisted out of fibres.
        let fibre = waves(
            Vec2::new(p.x + p.y, p.y - p.x) * (count * 3) as f32,
            IVec2::splat(count * 3),
            seed ^ 3,
        );
        let thick = 0.8 + 0.4 * unit(name);
        let tone = mix(0.86, 1.14, unit(hash(name, 1, 0)))
            * (0.62 + 0.38 * round * (0.5 + 0.5 * bow))
            * (1.0 + 0.10 * fibre);
        Dot::new(
            colour * tone,
            0.9,
            thread * (0.30 * round * (0.4 + 0.6 * bow) * thick + 0.02 * fibre),
        )
    })
    .reflecting(reflects);
    let light = [up, across].into_iter().sum::<Vec3>() / 2.0;
    let sheet = Bands::of_colour((light / light.max_element().max(1e-3)).to_array()) * through;
    canvas.finish(Matter {
        bend: 1.0,
        grain: 0.6,
        thin: through > 0.0,
        through: sheet,
        ..Matter::default()
    })
}

/// Leather, 50 cm wide and high. `reflects` is 0.08 for dark brown.
pub fn leather(seed: u32, colour: [u8; 3], reflects: f32, side: u32) -> Surface {
    let [r, g, b] = colour;
    let hide = srgb(r, g, b);
    Canvas::new(side, Vec2::splat(0.5), |p| {
        let bend = Vec2::new(
            waves(p * 30.0, IVec2::splat(30), seed ^ 1),
            waves(p * 30.0, IVec2::splat(30), seed ^ 2),
        );
        let grain = cells(p * 150.0 + 0.8 * bend, IVec2::splat(150), 0.15, seed ^ 3);
        let small = cells(p * 330.0 + bend, IVec2::splat(330), 0.1, seed ^ 4);
        let crease = 1.0 - smooth(0.0, 0.17, grain.border());
        let line = 1.0 - smooth(0.0, 0.2, small.border());
        // Folds where someone sat.
        let fold = layers(p * Vec2::new(5.0, 9.0), IVec2::new(5, 9), 5, seed ^ 5);
        let wrinkle = smooth(0.86, 1.0, 1.0 - fold.abs());
        let worn = smooth(-0.1, 0.8, layers(p * 3.0, IVec2::splat(3), 4, seed ^ 6));
        let tone = 1.0 - 0.38 * crease - 0.10 * line - 0.25 * wrinkle + 0.35 * worn;
        Dot::new(
            hide * tone,
            0.40 + 0.16 * crease - 0.08 * worn,
            0.00012 * (1.0 - crease) + 0.00003 * (1.0 - line) - 0.0002 * wrinkle + 0.0004 * fold,
        )
    })
    .reflecting(reflects)
    .finish(Matter {
        bend: 1.5,
        grain: 0.3,
        ..Matter::default()
    })
}

/// Colours of a [`rug`] in sRGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rug {
    /// Its width and length in metres.
    pub size: Vec2,
    /// The ground, the border, light lines, and two colours for flowers.
    pub colours: [[u8; 3]; 5],
    /// How much light it reflects: 0.1 for a dark red one.
    pub reflects: f32,
}

/// Distance from a flower with petals around the origin, in its own size.
fn flower(p: Vec2, petals: f32, deep: f32) -> f32 {
    let turn = libm::atan2f(p.y, p.x);
    let petal = 1.0 - deep * (0.5 + 0.5 * libm::cosf(turn * petals));
    p.length() - petal
}

/// A knotted rug with a border and a medallion, as they are made in Persia. The picture is the whole
/// rug.
pub fn rug(seed: u32, kind: &Rug, side: u32) -> Surface {
    let [ground, border, line, first, second] = kind.colours.map(|[r, g, b]| srgb(r, g, b));
    let size = kind.size;
    let dark = ground * 0.25;
    // About 3.2 mm for each knot.
    let knots = (size / 0.0032).as_ivec2();
    Canvas::new(side, size, |p| {
        let at = p * knots.as_vec2();
        let knot = IVec2::new(libm::floorf(at.x) as i32, libm::floorf(at.y) as i32);
        // Each knot has one colour.
        let place = ((knot.as_vec2() + 0.5) / knots.as_vec2() - 0.5) * size;
        let far = size / 2.0 - place.abs();
        let edge = far.min_element();
        let repeat = |v: f32, step: f32| {
            let n = libm::floorf(v / step);
            (v - (n + 0.5) * step, n as i32)
        };
        let mut colour = if edge < 0.30 {
            // Three bands. The long way around, each has its own flowers.
            let along = if far.x < far.y { place.y } else { place.x };
            let bands = [
                (0.018, 0.0),
                (0.075, 0.018),
                (0.235, 0.075),
                (0.29, 0.235),
                (0.30, 0.29),
            ];
            let band = bands.iter().position(|(to, _)| edge < *to).unwrap_or(4);
            let (to, from) = bands[band];
            let across = (edge - (to + from) / 2.0) / (to - from) * 2.0;
            match band {
                0 | 4 => dark,
                1 | 3 => {
                    let step = to - from;
                    let (d, n) = repeat(along, step);
                    let q = Vec2::new(d / step * 2.0, across);
                    let ground = if band == 1 { line } else { second };
                    if q.abs().element_sum() < 0.42 {
                        dark
                    } else if q.abs().element_sum() < 0.85 {
                        if n.rem_euclid(2) == 0 { first } else { border }
                    } else {
                        ground
                    }
                }
                _ => {
                    let (d, n) = repeat(along, 0.21);
                    let q = Vec2::new(d / 0.08, across * 0.98);
                    let blossom = flower(q * 1.25, 8.0, 0.35);
                    let vine = across - 0.75 * libm::sinf(along / 0.21 * std::f32::consts::PI);
                    if blossom < -0.62 {
                        line
                    } else if blossom < -0.3 {
                        dark
                    } else if blossom < -0.02 {
                        if n.rem_euclid(2) == 0 { first } else { second }
                    } else if blossom < 0.08 {
                        line
                    } else if vine.abs() < 0.10 {
                        line * 0.8
                    } else {
                        // Leaves along the vine.
                        let (l, m) = repeat(along + 0.02, 0.0525);
                        let leaf = Vec2::new(l / 0.018, (across.abs() - 0.62) * 2.4);
                        if leaf.length() < 0.8 {
                            if m.rem_euclid(3) == 0 {
                                second
                            } else {
                                first * 0.8
                            }
                        } else {
                            border
                        }
                    }
                }
            }
        } else {
            let inner = size / 2.0 - 0.30;
            // Corners with another ground, and the medallion in the middle.
            let q = place.abs();
            let corner = ((inner - q) / inner.min_element()).length();
            let scallop = 0.05 * libm::cosf(10.0 * libm::atan2f(inner.y - q.y, inner.x - q.x));
            let r = Vec2::new(place.x / (inner.x * 0.50), place.y / (inner.y * 0.46));
            let star = flower(r, 16.0, 0.12);
            let (step, tile) = (0.115, 0.115);
            let (dx, nx) = repeat(place.x + step / 2.0, step);
            let shift = if nx.rem_euclid(2) == 0 {
                0.0
            } else {
                tile / 2.0
            };
            let (dy, ny) = repeat(place.y + tile / 2.0 + shift, tile);
            let small = Vec2::new(dx, dy) / 0.030;
            let blossom = flower(small, 6.0, 0.4);
            let motif = |ground: Vec3, one: Vec3, two: Vec3| {
                if blossom < -0.7 {
                    line
                } else if blossom < -0.1 {
                    if (nx + 2 * ny).rem_euclid(3) == 0 {
                        one
                    } else {
                        two
                    }
                } else if blossom < 0.06 {
                    dark
                } else if (small.x.abs() < 0.12 || small.y.abs() < 0.12) && blossom < 1.3 {
                    line * 0.55
                } else {
                    ground
                }
            };
            if corner + scallop < 0.62 {
                motif(border, first, second)
            } else if corner + scallop < 0.655 {
                line
            } else if star < -0.62 {
                motif(first, line, border)
            } else if star < -0.58 {
                line
            } else if star < -0.07 {
                motif(border, first, second)
            } else if star < 0.0 {
                line
            } else if star < 0.035 {
                dark
            } else {
                motif(ground, border, second)
            }
        };
        // Wool from different days of dyeing makes lines across the rug.
        let dyed = unit(hash(sub(seed, 5), knot.y / 34, 3)) - 0.5;
        let own = unit(hash(sub(seed, 6), knot.x, knot.y)) - 0.5;
        let used = layers(p * 4.0, IVec2::splat(4), 5, seed ^ 8);
        colour = colour.lerp(Vec3::splat(colour.element_sum() / 3.0), 0.12);
        colour *= 1.0 + 0.16 * dyed + 0.22 * own + 0.12 * used;
        let inside = at - knot.as_vec2() - 0.5;
        let bow = 1.0 - 2.4 * inside.length_squared();
        let fluff = layers(p * 400.0, IVec2::splat(400), 2, seed ^ 9);
        colour *= 0.86 + 0.14 * bow + 0.08 * fluff;
        Dot::new(colour, 1.0, 0.0011 * bow + 0.0007 * fluff + 0.0009 * used)
    })
    .reflecting(kind.reflects)
    .finish(Matter {
        bend: 1.0,
        grain: 1.0,
        ..Matter::default()
    })
}
