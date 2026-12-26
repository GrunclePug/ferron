//! Metals, and paint on them.

use glam::{IVec2, Vec2, Vec3};

use crate::craft::noise::{cells, hash, layers, mix, smooth, unit, waves};
use crate::craft::paint::{Canvas, Dot, Surface, srgb};
use crate::craft::surfaces::sub;
use crate::{Bands, Matter, Metal};

/// What the pictures multiply.
fn bare(metal: Metal) -> Matter {
    Matter::metal(metal, 1.0)
}

/// The picture says how much is metal, and its colour is that of the matter times that of the picture.
fn of_metal(canvas: Canvas, metal: Metal) -> Surface {
    let matter = bare(metal);
    let mut surface = canvas.finish(matter);
    surface.matter.colour = matter.colour;
    surface
}

/// Metal that was brushed along the picture's width, 40 cm wide and high. `rough` is 0.25 for a fine
/// brush.
pub fn brushed(seed: u32, metal: Metal, rough: f32, side: u32) -> Surface {
    let canvas = Canvas::new(side, Vec2::splat(0.4), |p| {
        let hair = |along: i32, across: i32, seed: u32| {
            waves(
                Vec2::new(p.x * along as f32, p.y * across as f32),
                IVec2::new(along, across),
                seed,
            )
        };
        let line = 0.6 * hair(3, 400, seed ^ 1) + 0.4 * hair(7, 900, seed ^ 2);
        let cloud = layers(p * 4.0, IVec2::splat(4), 4, seed ^ 3);
        Dot {
            colour: Vec3::splat(0.95 + 0.04 * line),
            rough: rough + 0.05 * line + 0.04 * cloud,
            metal: 1.0,
            height: 3.0e-6 * line,
        }
    })
    .scratched(0.15, seed ^ 5);
    of_metal(canvas, metal)
}

/// Metal that shines, with the marks of cloths and fingers, 50 cm wide and high.
pub fn polished(seed: u32, metal: Metal, rough: f32, side: u32) -> Surface {
    let canvas = Canvas::new(side, Vec2::splat(0.5), |p| {
        let cloud = layers(p * 5.0, IVec2::splat(5), 5, seed ^ 1);
        let tarnish = smooth(-0.5, 1.2, layers(p * 5.0, IVec2::splat(5), 7, seed ^ 2));
        Dot {
            colour: Vec3::new(1.0, 1.0 - 0.06 * tarnish, 1.0 - 0.14 * tarnish)
                * (0.98 - 0.12 * tarnish),
            rough: rough + 0.06 * (cloud * 0.5 + 0.5) + 0.12 * tarnish,
            metal: 1.0,
            height: 2.0e-5 * cloud,
        }
    })
    .scratched(0.35, seed ^ 5);
    of_metal(canvas, metal)
}

/// Metal that was made round with a hammer, 40 cm wide and high: copper pans and old silver.
pub fn hammered(seed: u32, metal: Metal, rough: f32, side: u32) -> Surface {
    let canvas = Canvas::new(side, Vec2::splat(0.4), |p| {
        let dent = cells(p * 24.0, IVec2::splat(24), 0.1, seed ^ 1);
        let deep = 0.6 + 0.8 * unit(hash(dent.id, 1, 0));
        // Each blow leaves a shallow bowl.
        let bowl = dent.near * dent.near * deep;
        let tarnish = smooth(-0.7, 1.0, layers(p * 4.0, IVec2::splat(4), 6, seed ^ 2));
        Dot {
            colour: Vec3::new(1.0, 1.0 - 0.10 * tarnish, 1.0 - 0.18 * tarnish)
                * (0.97 - 0.25 * tarnish),
            rough: rough + 0.14 * tarnish,
            metal: 1.0,
            height: 0.0005 * bowl,
        }
    })
    .scratched(0.2, seed ^ 5);
    of_metal(canvas, metal)
}

/// Iron that has rusted for years, 60 cm wide and high. Reflects 12%.
pub fn rust(seed: u32, side: u32) -> Surface {
    Canvas::new(side, Vec2::splat(0.6), |p| {
        let cloud = layers(p * 5.0, IVec2::splat(5), 6, seed ^ 1);
        let flake = layers(p * 22.0, IVec2::splat(22), 5, seed ^ 2);
        let grit = layers(p * 190.0, IVec2::splat(190), 3, seed ^ 3);
        let run = layers(p * Vec2::new(26.0, 3.0), IVec2::new(26, 3), 4, seed ^ 4);
        let bright = srgb(148, 88, 54);
        let dark = srgb(68, 46, 38);
        let mut colour = dark.lerp(bright, smooth(-0.5, 0.6, cloud + 0.4 * flake));
        colour = colour.lerp(srgb(176, 126, 82), 0.3 * smooth(0.0, 0.9, run));
        Dot::new(
            colour * (1.0 + 0.2 * grit),
            0.88,
            0.0007 * smooth(-0.3, 0.4, flake) + 0.00016 * grit,
        )
    })
    .reflecting(0.12)
    .finish(Matter {
        bend: 1.5,
        grain: 0.7,
        ..Matter::default()
    })
}

/// Clean varnish with drops of rain that stand on it, from 1 to 9 mm wide, 40 cm wide and high.
pub fn beaded(seed: u32, colour: [u8; 3], reflects: f32, side: u32) -> Surface {
    let [r, g, b] = colour;
    let paint = srgb(r, g, b);
    let metres = 0.4;
    Canvas::new(side, Vec2::splat(metres), |p| {
        let mut height: f32 = 0.0;
        for (i, (count, some)) in [(30, 0.09), (58, 0.12)].into_iter().enumerate() {
            let seed = sub(seed, i as u32);
            let cell = cells(p * count as f32, IVec2::splat(count), 0.0, seed);
            if unit(hash(cell.id, 1, 1)) > some {
                continue;
            }
            // Large drops are a bit out of shape.
            let bent = 1.0 + 0.10 * layers(p * 90.0, IVec2::splat(90), 2, seed ^ 5);
            let half = (0.12 + 0.25 * unit(hash(cell.id, 2, 2))) * bent;
            let part = cell.near / half;
            if part < 1.0 {
                let wide = half / count as f32 * metres;
                height = height.max(0.62 * wide * libm::powf(1.0 - part * part, 0.62));
            }
        }
        Dot::new(paint, 0.0, height)
    })
    .reflecting(reflects)
    .finish(Matter {
        bend: 1.5,
        ..Matter::default()
    })
}

/// Enamel or varnish on metal, with chips where rust or bare metal shows, 1 m wide and high. `worn` is
/// 0 for a new car and 1 for an old door.
pub fn enamel(
    seed: u32,
    colour: [u8; 3],
    reflects: f32,
    rough: f32,
    worn: f32,
    side: u32,
) -> Surface {
    let [r, g, b] = colour;
    let paint = srgb(r, g, b);
    let mut canvas = Canvas::new(side, Vec2::ONE, |p| {
        let peel = layers(p * 160.0, IVec2::splat(160), 2, seed ^ 1);
        let cloud = layers(p * 5.0, IVec2::splat(5), 5, seed ^ 2);
        let run = layers(p * Vec2::new(40.0, 3.0), IVec2::new(40, 3), 3, seed ^ 3);
        Dot::new(
            paint * (1.0 + 0.05 * worn * cloud - 0.12 * worn * smooth(0.2, 0.8, run)),
            rough + worn * (0.10 + 0.10 * cloud),
            (0.4 + worn) * 1.2e-5 * peel,
        )
    })
    .reflecting(reflects);
    if worn > 0.0 {
        canvas = canvas
            .with(|p, dot| {
                let place = layers(p * 7.0, IVec2::splat(7), 6, seed ^ 4)
                    + 0.35 * layers(p * 60.0, IVec2::splat(60), 3, seed ^ 5);
                let edge = 1.02 - 0.5 * worn;
                let chip = smooth(edge, edge + 0.03, place);
                let stain = smooth(edge - 0.25, edge, place) * (1.0 - chip);
                let grit = layers(p * 190.0, IVec2::splat(190), 3, seed ^ 6);
                let rusty = Dot::new(
                    srgb(104, 64, 44) * (1.0 + 0.3 * grit),
                    0.9,
                    dot.height - 0.0003 + 0.0001 * grit,
                );
                let mut dot = dot;
                dot.colour = dot.colour.lerp(srgb(120, 70, 40), 0.35 * stain);
                dot.rough = mix(dot.rough, 0.7, 0.5 * stain);
                dot.over(rusty, chip)
            })
            .scratched(0.3 * worn, seed ^ 7);
    }
    canvas.finish(Matter {
        bend: 1.5,
        colour: Bands::ALL,
        ..Matter::default()
    })
}
/// Blue paint with stars of gold leaf, as on the vaults of chapels, 1.2 m wide and high. The paint
/// reflects 6%.
pub fn starry(seed: u32, side: u32) -> Surface {
    Canvas::new(side, Vec2::splat(1.2), |p| {
        let cloud = layers(p * 6.0, IVec2::splat(6), 6, seed ^ 1);
        let brush = waves(p * Vec2::new(8.0, 160.0), IVec2::new(8, 160), seed ^ 2);
        let paint = Dot::new(
            srgb(28, 52, 132) * (1.0 + 0.30 * cloud + 0.08 * brush),
            0.62 + 0.08 * cloud,
            0.00004 * brush + 0.0003 * cloud,
        );
        // Four rows of four, each row half a step further.
        let row = libm::floorf(p.y * 4.0);
        let x = p.x * 4.0 + 0.5 * (row % 2.0);
        let c = Vec2::new(x - libm::floorf(x) - 0.5, p.y * 4.0 - row - 0.5) * 0.3;
        let id = hash(seed, libm::floorf(x) as i32 % 4, row as i32);
        let turn = libm::atan2f(c.x, -c.y) + 0.12 * (unit(id) - 0.5);
        let fifth = std::f32::consts::TAU / 6.0;
        let t = (turn / fifth - libm::roundf(turn / fifth)).abs() * 2.0;
        let edge = mix(0.062, 0.024, libm::powf(t, 0.7));
        let far = c.length() - edge;
        let worn = smooth(0.35, 0.75, layers(p * 40.0, IVec2::splat(40), 4, seed ^ 3));
        let on = (1.0 - smooth(-0.0012, 0.0008, far)) * (1.0 - 0.7 * worn);
        let gold = Dot {
            colour: Vec3::new(0.95, 0.70, 0.31),
            rough: 0.27 + 0.05 * cloud,
            metal: 1.0,
            // Each star has rays that rise to their middle.
            height: 0.0012 * (1.0 - t) * (1.0 - c.length() / 0.062).max(0.0) + 0.0003,
        };
        paint.over(gold, on)
    })
    .finish(Matter {
        metal: 1.0,
        bend: 1.5,
        ..Matter::default()
    })
}

/// Heavy silk with a pattern of gold threads, 60 cm wide and 80 cm high, for altars and hangings.
/// `ground` is the colour of the silk in sRGB.
pub fn brocade(seed: u32, ground: [u8; 3], side: u32) -> Surface {
    let metres = Vec2::new(0.6, 0.8);
    let [r, g, b] = ground;
    Canvas::new(side, metres, |p| {
        // Pointed ovals, each second row shifted, with a flower in each.
        let one = |p: Vec2| {
            let c = Vec2::new(
                p.x * 2.0 - libm::roundf(p.x * 2.0),
                p.y * 2.0 - libm::roundf(p.y * 2.0),
            );
            let q = Vec2::new(c.x.abs(), c.y.abs());
            let net = q.x - 0.5 * (0.5 + 0.5 * libm::cosf(q.y * std::f32::consts::TAU));
            let turn = libm::atan2f(c.x * 0.75, c.y);
            let far = Vec2::new(c.x * 0.75, c.y).length();
            let flower = far - 0.13 - 0.055 * libm::cosf(5.0 * turn).abs();
            let heart = far - 0.045;
            let leaf = (Vec2::new(q.x - 0.13, c.y + 0.27) * Vec2::new(1.0, 0.55)).length() - 0.055;
            (net, flower.max(-heart + 0.018).min(leaf))
        };
        let (a, _) = one(p);
        let near = one(p).1.min(one(p + Vec2::splat(0.25)).1);
        let line = (a.abs() - 0.035).abs() - 0.014;
        let pattern = near.min(line);
        let threads = waves(
            Vec2::new(p.x * 900.0, p.y * 30.0),
            IVec2::new(900, 30),
            seed ^ 5,
        );
        let weave = libm::sinf(p.y * std::f32::consts::TAU * 800.0) * 0.5
            + 0.5 * libm::sinf(p.x * std::f32::consts::TAU * 600.0);
        let on = 1.0 - smooth(-0.006, 0.006, pattern + 0.004 * threads);
        let silk = Dot::new(
            srgb(r, g, b) * (1.0 + 0.10 * threads + 0.06 * weave),
            0.55,
            0.00005 * weave,
        );
        let gold = Dot {
            colour: Vec3::new(0.80, 0.56, 0.24) * (1.0 + 0.12 * threads),
            rough: 0.42,
            metal: 0.85,
            height: 0.00035 + 0.00008 * weave,
        };
        silk.over(gold, on)
    })
    .finish(Matter {
        metal: 1.0,
        bend: 1.5,
        grain: 0.4,
        ..Matter::default()
    })
}
