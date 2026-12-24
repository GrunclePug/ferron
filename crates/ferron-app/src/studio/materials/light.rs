//! What light falls on in the scenes with materials in 3D.

use std::f32::consts::TAU;

use ferron_core::Dim;
use ferron_core::glam::Vec3;
use ferron_grid::surface;
use ferron_materials::{Law, Obstacle, Shape};
use ferron_photons::volume::presets::{clear, matte};
use ferron_photons::volume::scene::{Haze, Matter, Thing};
use ferron_photons::volume::shape::{Piece, Shape as LightShape};
use ferron_photons::volume::spectrum::Glass;

use super::scenes::Stuff;
use super::wide;
use crate::studio::lit::{self, Grid, Lit};

/// How thick the glass of an hourglass is, as in the quick pictures.
const PANE: f32 = 0.022;

const WOOD: [f32; 3] = [0.30, 0.15, 0.07];

/// Light has the colour of jelly after this many metres in it. With less, the colours are so deep
/// that the four wavelengths of a picture in motion can't show them, and red looks orange.
const JELLY: f32 = 0.3;

/// How much smoother than a liquid the surface of all this is. Grains of sand don't lie evenly.
pub const CALM: f32 = 2.0;

/// Grains stay almost this far away from glass, in distances between them. So glass is that much
/// thicker on the inside. Then there is no air behind it, and it hides how uneven they lie there.
const APART: f32 = 1.4;

fn jelly(stuff: &Stuff) -> bool {
    matches!(stuff.material.law, Law::Elastic { .. })
}

/// Whether light goes through some of this and takes on its colours.
pub fn stained(stuff: &[Stuff]) -> bool {
    stuff.iter().any(jelly)
}

/// The surfaces of the matter in a scene, and the kinds of grains in each of them, as bits.
fn matters(stuff: &[Stuff], grid: &Grid) -> (Vec<Thing>, Vec<u32>) {
    let kinds = |chosen: fn(&Law) -> bool| -> u32 {
        let bits = stuff.iter().enumerate();
        bits.filter(|(_, stuff)| chosen(&stuff.material.law))
            .fold(0, |bits, (kind, _)| bits | 1 << kind)
    };
    let jelly = kinds(|law| matches!(law, Law::Elastic { .. }));
    let water = kinds(|law| matches!(law, Law::Liquid { .. }));
    let opaque = kinds(|law| !matches!(law, Law::Elastic { .. } | Law::Liquid { .. }));
    let mut things = vec![];
    let mut all = vec![];
    if jelly != 0 {
        things.push(grid.thing(Matter::Stained {
            glass: Glass::Water,
            depth: JELLY,
        }));
        all.push(jelly);
    }
    if water != 0 {
        // Where both are, the first in the list counts. So there is never any air between them.
        things.push(grid.thing(Matter::Glass {
            glass: Glass::Water,
            tint: [0.5, 0.84, 0.93],
            depth: 0.6,
            haze: Haze::NONE,
        }));
        all.push(water | jelly);
    }
    if opaque != 0 {
        things.push(grid.thing(Matter::Painted));
        all.push(opaque);
    }
    (things, all)
}

/// A side of something round, with the same radius everywhere.
fn straight(low: f32, high: f32, radius: f32, outer: bool) -> Piece {
    Piece::Side {
        low,
        high,
        square: [radius * radius, 0.0, 0.0],
        outer,
    }
}

fn flat(at: f32, from: f32, to: f32, up: bool) -> Piece {
    Piece::Flat { at, from, to, up }
}

/// A thing in a scene, with matter whose grains are `spacing` apart.
pub fn things<D: Dim>(obstacle: &Obstacle<D>, colour: [f32; 3], spacing: f32) -> Vec<Thing> {
    let place = wide::<D>(obstacle.place);
    let one =
        |shape: LightShape, matter: Matter| Thing::new(shape, matter, place).turned(obstacle.turn);
    match obstacle.shape {
        // `lit::day` has one.
        Shape::Ground => vec![],
        Shape::Ball { radius } => vec![one(LightShape::Ball(radius), matte(colour))],
        Shape::Block { half } => vec![one(LightShape::block(wide::<D>(half)), matte(colour))],
        Shape::Capsule {
            radius,
            half_length: half,
        } => {
            let square = radius * radius - half * half;
            // A little past the tips, so that no ray along the axis slips through.
            let end = half + 1.001 * radius;
            let pieces = vec![
                Piece::Side {
                    low: -end,
                    high: -half,
                    square: [square, -2.0 * half, -1.0],
                    outer: true,
                },
                straight(-half, half, radius, true),
                Piece::Side {
                    low: half,
                    high: end,
                    square: [square, 2.0 * half, -1.0],
                    outer: true,
                },
            ];
            vec![one(LightShape::Turned(pieces), matte(colour))]
        }
        Shape::Cup {
            radius,
            half_height: high,
            wall,
        } => {
            let inner = radius - wall - APART * spacing;
            let floor = wall - high + APART * spacing;
            let pieces = vec![
                flat(-high, 0.0, radius, false),
                straight(-high, high, radius, true),
                flat(high, inner, radius, true),
                straight(floor, high, inner, false),
                flat(floor, 0.0, inner, true),
            ];
            vec![one(LightShape::Turned(pieces), clear(Glass::Crown))]
        }
        Shape::Hourglass {
            radius,
            neck,
            half_height: high,
            slope,
            ..
        } => {
            // Where the cone ends and the straight side begins.
            let bend = libm::sqrtf(radius * radius - neck * neck) / slope;
            let [wide, waist] = [radius + PANE, neck + PANE];
            let steep = (wide * wide - waist * waist) / (bend * bend);
            let pieces = vec![
                flat(-high, radius, wide, false),
                straight(-high, -bend, wide, true),
                Piece::Side {
                    low: -bend,
                    high: bend,
                    square: [waist * waist, 0.0, steep],
                    outer: true,
                },
                straight(bend, high, wide, true),
                flat(high, radius, wide, true),
                straight(bend, high, radius, false),
                Piece::Side {
                    low: -bend,
                    high: bend,
                    square: [neck * neck, 0.0, slope * slope],
                    outer: false,
                },
                straight(-high, -bend, radius, false),
            ];
            let mut things = vec![one(LightShape::Turned(pieces), clear(Glass::Crown))];
            let end = high + 0.025;
            let mut wood = |shape: LightShape, at: Vec3| {
                let thing = Thing::new(shape, matte(WOOD), place + obstacle.turn * at);
                things.push(thing.turned(obstacle.turn));
            };
            for i in 0..3_u8 {
                let (sin, cos) = libm::sincosf(TAU * (f32::from(i) / 3.0 + 0.08));
                let at = Vec3::new(cos, 0.0, sin) * (radius + 0.055);
                wood(LightShape::cylinder(0.018, end), at);
            }
            for side in [-1.0, 1.0] {
                wood(
                    LightShape::cylinder(radius + 0.09, 0.025),
                    Vec3::Y * side * end,
                );
            }
            things
        }
    }
}

/// The things that matter lies against, as far as they are simple enough.
pub fn solids<D: Dim>(obstacles: &[Obstacle<D>]) -> Vec<surface::Solid> {
    let solids = obstacles.iter().filter_map(|obstacle| {
        let (half, radius) = match obstacle.shape {
            Shape::Ball { radius } => (Vec3::ZERO, radius),
            Shape::Block { half } => (wide::<D>(half), 0.0),
            Shape::Capsule {
                radius,
                half_length,
            } => (Vec3::Y * half_length, radius),
            Shape::Ground | Shape::Cup { .. } | Shape::Hourglass { .. } => return None,
        };
        Some(surface::Solid {
            half: half.to_array(),
            rotation: obstacle.turn.to_array(),
            ..surface::Solid::ball(wide::<D>(obstacle.place).to_array(), radius)
        })
    });
    solids.collect()
}

/// Everything in a scene, and the kinds of grains in each of the surfaces.
pub fn lit(
    stuff: &[Stuff],
    solids: Vec<Thing>,
    grid: &Grid,
    [lower, upper]: [Vec3; 2],
) -> (Lit, Vec<u32>) {
    let (matter, kinds) = matters(stuff, grid);
    let clear = matter.iter().any(Thing::is_clear);
    // Where two clear things are, the first one counts.
    let (mut things, others): (Vec<_>, _) = solids.into_iter().partition(Thing::is_clear);
    things.extend(matter);
    things.extend(others);
    let size = (upper - lower).max_element();
    let lit = lit::day(things, grid, (lower + upper) / 2.0, size, clear);
    (lit, kinds)
}

#[cfg(test)]
mod tests {
    use ferron_core::D3;
    use ferron_core::glam::{DVec3, Quat};
    use ferron_materials::Contact;

    use super::super::scenes::{COUNT, SAND, preset};
    use super::*;

    const SPACING: f32 = 0.02;

    /// Light meets things where the matter does, except for the glass that is made thicker.
    #[test]
    fn light_and_matter_meet_the_same_things() {
        let round = |p: DVec3| DVec3::new(p.x, 0.0, p.z).length();
        // Room that is left in the glass, and how far it is from where the matter ends.
        let gap = f64::from(APART * SPACING);
        type Inside = Box<dyn Fn(DVec3) -> bool>;
        let shapes: [(&str, Shape<D3>, Inside); 5] = [
            (
                "ball",
                Shape::Ball { radius: 0.3 },
                Box::new(|p| p.length() < 0.3),
            ),
            (
                "block",
                Shape::Block {
                    half: Vec3::new(0.1, 0.2, 0.3),
                },
                Box::new(|p| p.x.abs() < 0.1 && p.y.abs() < 0.2 && p.z.abs() < 0.3),
            ),
            (
                "rod",
                Shape::Capsule {
                    radius: 0.1,
                    half_length: 0.3,
                },
                Box::new(|p| (p - DVec3::Y * p.y.clamp(-0.3, 0.3)).length() < 0.1),
            ),
            (
                "cup",
                Shape::Cup {
                    radius: 0.3,
                    half_height: 0.4,
                    wall: 0.05,
                },
                Box::new(move |p| {
                    let within = p.y > -0.35 + gap && round(p) < 0.25 - gap;
                    p.y.abs() < 0.4 && round(p) < 0.3 && !within
                }),
            ),
            (
                "hourglass",
                Shape::Hourglass {
                    radius: 0.35,
                    neck: 0.05,
                    half_height: 0.6,
                    slope: 0.8,
                    wall: 0.1,
                },
                Box::new(move |p| {
                    let wide = (0.05 * 0.05 + (0.8 * p.y) * (0.8 * p.y)).sqrt();
                    let inner = wide.min(0.35);
                    // The outside is a pane further out at the neck and at the widest place.
                    let bend = (0.35 * 0.35 - 0.05 * 0.05_f64).sqrt() / 0.8;
                    let pane = f64::from(PANE);
                    let (far, near) = (0.35 + pane, 0.05 + pane);
                    let part = (p.y / bend).abs().min(1.0);
                    let outer = (near * near + (far * far - near * near) * part * part).sqrt();
                    p.y.abs() < 0.6 && (inner..outer).contains(&round(p))
                }),
            ),
        ];
        let place = Vec3::new(0.3, 1.0, -0.2);
        let turn = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 2.0) / 3.0, 0.7);
        for (name, shape, inside) in shapes {
            let obstacle = Obstacle::<D3> {
                shape,
                place,
                turn,
                velocity: Vec3::ZERO,
                spin: Vec3::ZERO,
                contact: Contact::Stick,
            };
            // The first thing is the obstacle. The hourglass has a frame, too.
            let thing = &things(&obstacle, [0.5; 3], SPACING)[0];
            let back = turn.inverse().as_dquat();
            let holds = |p: DVec3| inside(back * (p - place.as_dvec3()));
            let mut found = 0;
            for i in 0..600_u32 {
                // From all around toward a place somewhere in it.
                let part = |step: f64| (f64::from(i) * step).fract() - 0.5;
                let from = DVec3::new(part(0.754_878), part(0.569_840), part(0.430_160)) * 0.8;
                let start = place.as_dvec3() + from.normalize() * 3.0;
                let aim = DVec3::new(part(0.819_173), part(0.671_044), part(0.549_700));
                let along = (place.as_dvec3() + aim * 0.7 - start).normalize();
                // Go through all of its surfaces.
                let (mut at, mut within) = (start, false);
                while let Some((way, normal)) = thing.cross(at, along, within) {
                    let near = 1e-5 / normal.dot(along).abs().max(0.02);
                    let met = at + way * along;
                    // Where the way grazes an edge, both sides of the surface can be outside.
                    if normal.dot(along).abs() > 0.02 {
                        let sides = [met - near * along, met + near * along].map(holds);
                        assert_eq!(sides, [within, !within], "{name}: way {i}");
                    }
                    found += 1;
                    within = !within;
                    at = met + 1e-9 * along;
                }
                assert!(!within, "{name}: way {i} doesn't come out");
            }
            println!("{name}: {found} crossings");
            assert!(found > 200, "{name}");
        }
    }

    /// Every kind of grain is in a surface, and there is no air between jelly and water.
    #[test]
    fn all_grains_have_a_surface() {
        let grid = Grid::around([Vec3::ZERO, Vec3::ONE], SPACING);
        for scene in 0..COUNT {
            let stuff = preset::<D3>(scene).stuff;
            let (things, kinds) = matters(stuff, &grid);
            assert_eq!(things.len(), kinds.len());
            let all = kinds.iter().fold(0, |all, kinds| all | kinds);
            assert_eq!(all, (1 << stuff.len()) - 1, "scene {scene}");
            // The tracer takes the first of the clear things at a place.
            let clear: Vec<_> = things.iter().map(Thing::is_clear).collect();
            assert!(clear.is_sorted_by(|a, b| a >= b), "scene {scene}");
        }
        let (_, kinds) = matters(&[SAND, SAND], &grid);
        assert_eq!(kinds, [0b11]);
    }
}
