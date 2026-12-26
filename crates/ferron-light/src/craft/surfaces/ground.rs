//! What is outside on the ground, and what grows there.

use glam::{IVec2, Vec2, Vec3};

use crate::craft::noise::{cells, hash, layers, mix, smooth, unit, veins, waves};
use crate::craft::paint::{Canvas, Dot, Surface, bright, srgb};
use crate::craft::surfaces::stone::cobble;
use crate::craft::surfaces::sub;
use crate::{Bands, Matter};

/// How wet a road is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asphalt {
    /// Dry and some years old. Reflects 11%.
    Dry,
    /// A film of water on it after the rain. Reflects 5%, and shines.
    Wet,
    /// With water in all pores and hollows, and puddles in the deepest ones.
    Puddles,
    /// Under water that stands above it: a mirror. For the surface of a puddle that is a shape of its
    /// own.
    Flooded,
}

/// The surface of a road: stones of 3 to 12 mm in bitumen, 3 m wide and high. Fresh asphalt reflects
/// 5% and old asphalt up to 15%. It is about half as bright when it is wet (Lekner and Dorf 1988).
pub fn asphalt(seed: u32, kind: Asphalt, side: u32) -> Surface {
    let metres = 3.0;
    let canvas = Canvas::new(side, Vec2::splat(metres), |p| {
        let stones = |count: i32, seed: u32| {
            let cell = cells(p * count as f32, IVec2::splat(count), 0.1, seed);
            let round = 1.0 - smooth(0.12, 0.62, cell.near + 0.25 * unit(hash(cell.id, 1, 1)));
            (cell.id, round)
        };
        let (one, large) = stones(330, seed ^ 1);
        let (two, small) = stones(620, seed ^ 2);
        let (id, stone, size) = if large * 1.2 > small {
            (one, large, 1.0)
        } else {
            (two, small, 0.55)
        };
        let kind_of = unit(hash(id, 2, 2));
        let colour = srgb(120, 116, 110).lerp(srgb(172, 162, 148), kind_of)
            * if unit(hash(id, 3, 3)) < 0.2 {
                0.45
            } else {
                1.0
            };
        let tar = srgb(58, 57, 56);
        let worn = layers(p * 5.0, IVec2::splat(5), 5, seed ^ 3);
        let bare = (0.55 + 0.4 * worn).clamp(0.1, 1.0) * smooth(0.1, 0.6, stone);
        let mut height = 0.0011 * stone * size + 0.0012 * worn;
        // Cracks, some filled with tar.
        let warp = Vec2::new(
            layers(p * 6.0, IVec2::splat(6), 5, seed ^ 5),
            layers(p * 6.0, IVec2::splat(6), 5, seed ^ 6),
        ) * 0.06;
        let line = veins(p * 2.0 + warp * 2.0, IVec2::splat(2), 1, seed ^ 4);
        let crack = smooth(0.988, 0.996, line);
        height -= 0.004 * crack;
        let mut dot = Dot::new(tar.lerp(colour, bare) * (1.0 + 0.12 * worn), 0.92, height);
        dot.colour *= 1.0 - 0.8 * crack;
        // Oil and rubber.
        let spot = smooth(0.35, 0.75, layers(p * 3.0, IVec2::splat(3), 4, seed ^ 7));
        dot.colour *= 1.0 - 0.35 * spot;
        dot
    });
    let mut matter = Matter {
        bend: 1.5,
        grain: 0.6,
        ..Matter::default()
    };
    if kind == Asphalt::Dry {
        return canvas.reflecting(0.11).finish(matter);
    }
    matter.bend = 1.333;
    matter.grain = 0.2;
    canvas
        .with(|p, mut dot| {
            // How high the water stands in the pores: more in the hollows of the road.
            let hollow = layers(p * 3.0, IVec2::splat(3), 5, seed ^ 11);
            let level = match kind {
                Asphalt::Puddles => 0.0002 - 0.0045 * hollow,
                Asphalt::Flooded => 1.0,
                _ => 0.0001 - 0.0009 * hollow,
            };
            let under = smooth(-0.0005, 0.0004, level - dot.height);
            // Light that the water keeps inside makes it darker.
            dot.colour *= mix(0.62, 0.52, under);
            dot.rough = mix(0.34, 0.0, smooth(0.35, 1.0, under));
            if under > 0.0 {
                dot.height = mix(dot.height * 0.45, level.min(0.01), under);
            }
            if kind == Asphalt::Flooded {
                dot.height = 0.0;
                dot.rough = 0.0;
            }
            dot
        })
        .reflecting(0.05)
        .finish(matter)
}

/// Bare earth with small stones, 2 m wide and high. Reflects 12%.
pub fn earth(seed: u32, side: u32) -> Surface {
    Canvas::new(side, Vec2::splat(2.0), |p| {
        let clod = layers(p * 14.0, IVec2::splat(14), 6, seed ^ 1);
        let crumb = cells(p * 130.0, IVec2::splat(130), 0.0, seed ^ 2);
        let grit = layers(p * 300.0, IVec2::splat(300), 2, seed ^ 3);
        let stone = cells(p * 48.0, IVec2::splat(48), 0.0, seed ^ 4);
        let size = 0.14 + 0.26 * unit(hash(stone.id, 1, 1));
        let on = if stone.id.is_multiple_of(6) {
            1.0 - smooth(size * 0.85, size, stone.near)
        } else {
            0.0
        };
        let soil = Dot::new(
            srgb(100, 84, 66) * (1.0 + 0.35 * clod - 0.4 * crumb.near * crumb.near + 0.15 * grit),
            1.0,
            0.009 * clod + 0.003 * (1.0 - crumb.near) + 0.0006 * grit,
        );
        let round = 1.0 - (stone.near / size).min(1.0) * (stone.near / size).min(1.0);
        let pebble = Dot::new(
            srgb(150, 142, 130) * (0.6 + 0.7 * unit(hash(stone.id, 2, 2)) + 0.1 * grit),
            0.85,
            0.004 + 0.012 * round * size + 0.009 * clod,
        );
        soil.over(pebble, on)
    })
    .reflecting(0.12)
    .finish(Matter {
        bend: 1.0,
        grain: 1.0,
        ..Matter::default()
    })
}

/// Gravel of a garden path, 1.2 m wide and high. Reflects 30%.
pub fn gravel(seed: u32, side: u32) -> Surface {
    Canvas::new(side, Vec2::splat(1.2), |p| {
        let mut best = Dot::new(srgb(70, 62, 52), 1.0, 0.0);
        for (i, count) in [95, 74, 58].into_iter().enumerate() {
            let seed = sub(seed, i as u32);
            let bent = p * count as f32
                + 0.2
                    * Vec2::new(
                        waves(p * 2.0 * count as f32, IVec2::splat(2 * count), seed ^ 1),
                        waves(p * 2.0 * count as f32, IVec2::splat(2 * count), seed ^ 2),
                    );
            let (cell, border) = cobble(bent, IVec2::splat(count), seed);
            if i > 0 && unit(hash(cell.id, 9, 9)) > 0.62 {
                continue;
            }
            let round = libm::sqrtf(smooth(0.0, 0.36, border));
            let height = (0.35 + 0.4 * i as f32 * unit(hash(cell.id, 1, 1)) + 0.5 * round) * 0.7
                / count as f32;
            if round > 0.02 && height > best.height {
                let kind = unit(hash(cell.id, 2, 2));
                let base = if kind < 0.45 {
                    srgb(186, 174, 154)
                } else if kind < 0.75 {
                    srgb(158, 150, 142)
                } else if kind < 0.9 {
                    srgb(206, 196, 182)
                } else {
                    srgb(150, 126, 104)
                };
                let vein = layers(p * 130.0, IVec2::splat(130), 3, cell.id);
                let shade = (0.72 + 0.4 * unit(hash(cell.id, 3, 3)))
                    * (1.0 + 0.14 * vein)
                    * mix(0.35, 1.0, round);
                best = Dot::new(base * shade, 0.8, height);
            }
        }
        best
    })
    .reflecting(0.30)
    .finish(Matter {
        bend: 1.5,
        grain: 0.6,
        ..Matter::default()
    })
}

/// What covers land that is far away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cover {
    /// Tall grass, some of it dry. 64 m, reflects 11%.
    Meadow,
    /// Trees of many kinds from above. 96 m, reflects 6%.
    Woods,
    /// Woods with clearings and pale rocks. 600 m, reflects 10%.
    Hills,
}

/// Land that nobody comes close to, as thin sheets.
pub fn country(seed: u32, cover: Cover, side: u32) -> Surface {
    let trees = |p: Vec2, count: i32| {
        let crown = cells(p * count as f32, IVec2::splat(count), 0.1, seed ^ 1);
        let bough = cells(
            p * (count * 5) as f32,
            IVec2::splat(count * 5),
            0.0,
            seed ^ 2,
        );
        let round = libm::sqrtf((1.0 - crown.near * crown.near * 1.3).max(0.0));
        let kind = unit(hash(crown.id, 1, 0));
        let green = srgb(52, 72, 34).lerp(srgb(104, 122, 52), kind * kind);
        let light = 0.55 + 0.45 * round - 0.25 * bough.near;
        (
            green * light,
            round * (0.7 + 0.5 * kind) - 0.12 * bough.near,
        )
    };
    let (metres, reflects) = match cover {
        Cover::Meadow => (64.0, 0.11),
        Cover::Woods => (96.0, 0.06),
        Cover::Hills => (600.0, 0.10),
    };
    Canvas::new(side, Vec2::splat(metres), |p| match cover {
        Cover::Meadow => {
            let large = layers(p * 5.0, IVec2::splat(5), 5, seed ^ 3);
            let tuft = layers(p * 90.0, IVec2::splat(90), 4, seed ^ 4);
            let dry = smooth(-0.25, 0.45, large + 0.35 * tuft);
            let colour = srgb(92, 116, 48).lerp(srgb(158, 146, 88), dry) * (1.0 + 0.4 * tuft);
            Dot::new(colour, 1.0, 0.12 * tuft)
        }
        Cover::Woods => {
            let (colour, high) = trees(p, 14);
            Dot::new(colour, 1.0, 2.2 * high)
        }
        Cover::Hills => {
            let (colour, high) = trees(p, 60);
            let bare = layers(p * 4.0, IVec2::splat(4), 7, seed ^ 5);
            let rock = layers(p * 40.0, IVec2::splat(40), 4, seed ^ 6);
            let ground = srgb(132, 130, 92).lerp(srgb(176, 168, 150), smooth(0.0, 0.4, rock));
            let wood = Dot::new(colour, 1.0, 3.0 * high);
            wood.over(Dot::new(ground, 1.0, 1.5 * rock), smooth(0.16, 0.24, bare))
        }
    })
    .reflecting(reflects)
    .finish(Matter {
        bend: 1.0,
        grain: 1.0,
        thin: true,
        ..Matter::default()
    })
}

/// Short grass from above, 2 m wide and high, for lawns that are far away. Reflects 9% of the light
/// that one sees: leaves keep most of it, and give back infrared.
pub fn lawn(seed: u32, side: u32) -> Surface {
    Canvas::new(side, Vec2::splat(2.0), |p| {
        let mut best = Dot::new(srgb(46, 44, 26), 1.0, 0.0);
        for layer in 0..6 {
            let seed = sub(seed, layer);
            let count = 110;
            let cell = cells(p * count as f32, IVec2::splat(count), 0.0, seed);
            let (sin, cos) = libm::sincosf(unit(hash(cell.id, 1, 0)) * std::f32::consts::TAU);
            let along = cell.from.x * cos + cell.from.y * sin;
            let across = (cell.from.y * cos - cell.from.x * sin).abs();
            let wide = 0.10 * (1.0 - along.abs() * 1.3).max(0.0);
            if across < wide {
                let height = 0.006 + 0.014 * unit(hash(cell.id, 2, 0)) + 0.010 * along;
                if height > best.height {
                    let kind = unit(hash(cell.id, 3, 0));
                    let green = srgb(84, 118, 42).lerp(srgb(136, 154, 66), kind);
                    let blade = if kind > 0.93 {
                        srgb(176, 160, 100)
                    } else {
                        green
                    };
                    best = Dot::new(blade * (0.65 + 0.35 * across / wide.max(1e-4)), 0.7, height);
                }
            }
        }
        let patch = layers(p * 4.0, IVec2::splat(4), 5, seed ^ 9);
        best.colour *= 1.0 + 0.25 * patch;
        best
    })
    .reflecting(0.09)
    .finish(Matter {
        bend: 1.4,
        grain: 0.8,
        ..Matter::default()
    })
}

/// Bark of an old tree, 60 cm wide and 1.2 m high, with its lines up and down. Reflects 14%.
pub fn bark(seed: u32, side: u32) -> Surface {
    Canvas::new(side, Vec2::new(0.6, 1.2), |p| {
        let bend = Vec2::new(
            layers(p * Vec2::new(4.0, 7.0), IVec2::new(4, 7), 4, seed ^ 1),
            layers(p * Vec2::new(4.0, 7.0), IVec2::new(4, 7), 4, seed ^ 2),
        );
        let plate = cells(
            p * Vec2::new(13.0, 9.0) + bend * Vec2::new(0.9, 0.5),
            IVec2::new(13, 9),
            0.1,
            seed ^ 3,
        );
        let small = cells(
            p * Vec2::new(46.0, 22.0) + bend * 2.0,
            IVec2::new(46, 22),
            0.0,
            seed ^ 4,
        );
        let grit = layers(
            p * Vec2::new(160.0, 220.0),
            IVec2::new(160, 220),
            3,
            seed ^ 5,
        );
        let ridge =
            smooth(0.0, 0.32, plate.border()) * (0.7 + 0.3 * smooth(0.0, 0.25, small.border()));
        let moss = smooth(0.2, 0.7, layers(p * 5.0, IVec2::splat(5), 5, seed ^ 6));
        let colour = srgb(74, 60, 48).lerp(srgb(130, 114, 96), ridge)
            * (0.85 + 0.3 * unit(plate.id) + 0.14 * grit);
        Dot::new(
            colour.lerp(srgb(96, 108, 58), 0.4 * moss * ridge),
            0.95,
            0.012 * ridge + 0.0012 * grit,
        )
    })
    .reflecting(0.14)
    .finish(Matter {
        bend: 1.4,
        grain: 0.8,
        ..Matter::default()
    })
}

/// Petals of flowers, in 4 x 4 fields as in [`foliage`]. `colours` are those of the edge and of the
/// heart. A third as much light as comes back goes through them.
pub fn petals(seed: u32, colours: [[u8; 3]; 2], reflects: f32, side: u32) -> Surface {
    let [edge, heart] = colours.map(|[r, g, b]| srgb(r, g, b));
    let through = Bands::of_colour((edge * (0.33 * reflects / bright(edge))).to_array());
    Canvas::new(side, Vec2::ONE, |p| {
        let at = p * 4.0;
        let field = Vec2::new(libm::floorf(at.x), libm::floorf(at.y));
        let id = hash(sub(seed, 1), field.x as i32, field.y as i32);
        let across = (at.x - field.x) * 2.0 - 1.0;
        let up = 1.0 - (at.y - field.y);
        let rib = waves(
            Vec2::new(p.x * 240.0, p.y * 12.0),
            IVec2::new(240, 12),
            seed ^ 2,
        );
        let cloud = layers(p * 20.0, IVec2::splat(20), 4, seed ^ 3);
        let deep = smooth(0.75, 0.0, up) + 0.2 * across.abs();
        let colour = edge.lerp(heart, (deep + 0.15 * cloud).clamp(0.0, 1.0));
        Dot::new(
            colour * (0.85 + 0.3 * unit(hash(id, 1, 0)) + 0.10 * rib),
            0.6,
            0.0002 * rib + 0.0005 * cloud,
        )
    })
    .reflecting(reflects)
    .finish(Matter {
        bend: 1.35,
        thin: true,
        through,
        ..Matter::default()
    })
}

/// Leaves with their veins, in 4 x 4 fields that go from young to old: each leaf of a plant takes one
/// of them. They reflect 8% of the light that one sees, and let 6% through.
pub fn foliage(seed: u32, greens: [[u8; 3]; 3], side: u32) -> Surface {
    let [young, old, dry] = greens.map(|[r, g, b]| srgb(r, g, b));
    let through = {
        let light = young * Vec3::new(1.15, 1.2, 0.5);
        Bands::of_colour((light * 0.06 / bright(light)).to_array())
    };
    Canvas::new(side, Vec2::ONE, |p| {
        let at = p * 4.0;
        let field = Vec2::new(libm::floorf(at.x), libm::floorf(at.y));
        let id = hash(sub(seed, 1), field.x as i32, field.y as i32);
        // From -1 to 1 across the leaf, and from its stem at the bottom to its tip.
        let across = (at.x - field.x) * 2.0 - 1.0;
        let up = 1.0 - (at.y - field.y);
        let middle = 1.0 - smooth(0.01, 0.06, across.abs());
        let rise = (up - 0.55 * across.abs()) * 9.0;
        let side_vein = (rise - libm::floorf(rise) - 0.5).abs() * 2.0;
        let vein = smooth(0.80, 0.97, side_vein) * (1.0 - smooth(0.7, 1.0, across.abs()));
        let blotch = layers(p * 24.0, IVec2::splat(24), 4, seed ^ 2);
        let net = cells(p * 170.0, IVec2::splat(170), 0.0, seed ^ 3);
        let part = |n: i32| unit(hash(id, n, 0));
        let mut colour = young.lerp(old, part(1));
        if part(2) < 0.1 {
            colour = colour.lerp(dry, 0.7);
        }
        colour *= 0.85 + 0.3 * part(3) + 0.12 * blotch;
        colour = colour.lerp(young * 1.5, 0.5 * middle + 0.22 * vein);
        colour = colour.lerp(dry, 0.4 * smooth(0.8, 1.0, across.abs()) * part(4));
        Dot::new(
            colour,
            0.42 + 0.1 * blotch,
            -0.0006 * vein - 0.0012 * middle
                + 0.0001 * smooth(0.0, 0.2, net.border())
                + 0.0004 * blotch,
        )
    })
    .reflecting(0.085)
    .finish(Matter {
        bend: 1.45,
        thin: true,
        through,
        ..Matter::default()
    })
}
