//! The building: walls, piers, vaults, windows and floors.

use std::f32::consts::FRAC_PI_2;

use glam::{Affine3A, Vec2, Vec3};

use super::super::Site;
use super::super::building::{Laid, laid};
use super::*;
use crate::craft::Skin;
use crate::craft::gothic::*;
use crate::craft::kit::{Assembly, at, turned};
use crate::craft::noise::{hash, unit};
use crate::craft::shapes::{
    Arch, Hole, circle, extrude, lathe, pierced, rounded, rounded_between, sheet, sweep,
};
use crate::{LightError, Mesh};

type Done = Result<(), LightError>;

pub(super) const NAVE: Vault = Vault {
    spring: 12.6,
    rise: 6.2,
    point: 0.27,
};
pub(super) const AISLE: Vault = Vault {
    spring: 5.2,
    rise: 4.2,
    point: 0.36,
};
/// How far the edges of vaults go into the walls.
const TUCK: f32 = 0.05;

/// A place on a wall along the nave: `z` goes into the room, away from the wall on this `side`, which
/// is 1 for the south and -1 for the north.
pub(super) fn on_wall(side: f32, x: f32, y: f32, z: f32) -> Affine3A {
    turned(x, y, z, -side * 90.0)
}

/// Corners of the apse, from the south to the north.
pub(super) fn corner(i: usize, radius: f32) -> Vec2 {
    let (sin, cos) = libm::sincosf(i as f32 * std::f32::consts::PI / 5.0);
    match i {
        0 => Vec2::new(radius, -LONG),
        5 => Vec2::new(-radius, -LONG),
        _ => Vec2::new(radius * cos, -LONG - radius * sin),
    }
}

/// The five sides of the apse: a place in the middle of each, with `z` into the room, and how wide it
/// is.
pub(super) fn side_of_apse(i: usize) -> (Affine3A, f32) {
    let (a, b) = (corner(i, INNER), corner(i + 1, INNER));
    let (middle, d) = ((a + b) / 2.0, (a - b).normalize());
    let turn = libm::atan2f(-d.y, d.x).to_degrees();
    (turned(middle.x, 0.0, middle.y, turn), a.distance(b))
}

/// The circles of a pier.
fn pier() -> Vec<(Vec2, f32)> {
    let mut all = vec![(Vec2::ZERO, 0.60)];
    for i in 0..4 {
        let (sin, cos) = libm::sincosf(i as f32 * FRAC_PI_2);
        all.push((Vec2::new(cos, sin) * 0.62, 0.175));
        let (sin, cos) = libm::sincosf((i as f32 + 0.5) * FRAC_PI_2);
        all.push((Vec2::new(cos, sin) * 0.66, 0.085));
    }
    all
}

/// Three shafts before a wall, with `x` along it.
fn three() -> Vec<(Vec2, f32)> {
    vec![
        (Vec2::ZERO, 0.135),
        (Vec2::new(0.185, -0.045), 0.085),
        (Vec2::new(-0.185, -0.045), 0.085),
        (Vec2::new(0.0, -0.09), 0.16),
    ]
}

fn leafy(
    all: &mut Assembly,
    skin: Skin,
    circles: &[(Vec2, f32)],
    [low, high]: [f32; 2],
    step: f32,
) {
    let tall = high - low;
    let outline = shafts(circles, 180);
    let leaf = crocket(tall * 0.46);
    let mut places = wreath(&outline, step, 0.004, low + 0.07 * tall);
    let grown: Vec<(Vec2, f32)> = circles.iter().map(|(p, r)| (*p, r + tall * 0.05)).collect();
    places.extend(wreath(
        &shafts(&grown, 180),
        step * 1.12,
        0.0,
        low + 0.30 * tall,
    ));
    all.copies(skin, leaf, places);
}

/// The sheet of glass of a window, `size` wide and high from the middle of its lower edge. `left` is
/// where it begins in the picture, and `over` how far its top is below that of the picture. The many
/// pieces lie a bit askew in their lead, so that each mirrors something else.
pub(super) fn pane(size: Vec2, left: f32, over: f32) -> Mesh {
    let count = (size / 0.16).ceil().as_uvec2();
    let mut mesh = sheet(count.to_array(), size, |p| {
        Vec3::new((p.x - 0.5) * size.x, p.y * size.y, 0.0)
    });
    for i in 0..mesh.points.len() {
        let point = mesh.points[i];
        let askew = |part: u32| (unit(hash(part, i as i32, 7)) - 0.5) * 0.05;
        mesh.normals[i] = Vec3::new(askew(1), askew(2), 1.0).normalize();
        mesh.places[i] = Vec2::new(left + point.x + size.x / 2.0, over + size.y - point.y);
    }
    mesh
}

/// A wall in two layers with a gap for the glass between them, as deep as `glass` below its inner face.
/// `shape` makes one of a thickness around the middle, and the inner face is towards `z` if `front` is
/// so. The live light remembers what falls on parts of a thing: if a wall went on past the coloured
/// glass, the daylight before it would get into the colours behind it.
fn layers(
    [thick, glass]: [f32; 2],
    front: bool,
    skin: Skin,
    shape: impl Fn(f32) -> Mesh,
) -> Assembly {
    const GAP: f32 = 0.002;
    let to = if front { 1.0 } else { -1.0 };
    let (inner, outer) = (glass - GAP, thick - glass - GAP);
    let mut all = Assembly::new();
    all.add(skin, shape(inner).at(0.0, 0.0, to * (thick - inner) / 2.0));
    all.add(skin, shape(outer).at(0.0, 0.0, to * (outer - thick) / 2.0));
    all
}

/// How deep below the inner face of a wall its glass is, as a part of the thickness.
const GLASS: f32 = 0.62;

/// A round bar at the edge of an opening.
fn bead(radius: f32) -> Vec<Vec2> {
    circle(radius, 12)
}

/// A bar around an opening that sticks out of the wall.
fn drip(wide: f32, out: f32) -> Vec<Vec2> {
    [
        [-0.5, -0.1],
        [0.5, -0.1],
        [0.5, 0.35],
        [0.34, 0.62],
        [0.12, 0.74],
        [0.05, 0.95],
        [-0.12, 1.0],
        [-0.30, 0.92],
        [-0.42, 0.70],
        [-0.5, 0.42],
    ]
    .map(|[x, y]| Vec2::new(x * wide, y * out))
    .to_vec()
}

fn window_hole(wide: f32, high: f32) -> Hole {
    Hole::arched(-wide / 2.0, 0.0, wide, high, Arch::Pointed)
}

/// A window with two lights and everything that belongs to it, to put copies of into walls. The
/// opening is `size`, the wall `thick`, and the inner face of the wall at `z = 0`.
fn pair_window(size: Vec2, thick: f32, s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    let glass = -thick * GLASS;
    all.add(
        s.stone,
        tracery(size, 0.13, 0.26).at(0.0, 0.0, glass + 0.135),
    );
    // Rounds along the edges of the opening, inside and before the tracery.
    let hole = window_hole(size.x, size.y);
    all.add(
        s.stone,
        hood(&hole, -0.06, 0.0, &bead(0.085)).at(0.0, 0.0, -0.03),
    );
    all.add(
        s.stone,
        hood(&hole, -0.05, -0.035, &bead(0.05)).at(0.0, 0.0, -thick * 0.30),
    );
    all.add(s.stone, hood(&hole, -0.10, 0.26, &drip(0.15, 0.10)));
    // The sill slopes so that water runs off, and light runs in.
    let half = size.x / 2.0 + 0.02;
    let slope = [
        [0.10, -0.16],
        [0.10, -0.03],
        [0.06, 0.0],
        [glass + 0.26, 0.20],
        [glass + 0.004, 0.20],
        [glass + 0.004, -0.16],
    ]
    .map(Vec2::from);
    all.add(
        s.stone,
        sweep(
            &[Vec3::new(-half, 0.0, 0.0), Vec3::new(half, 0.0, 0.0)],
            &slope,
            Vec3::Y,
            0.3,
        ),
    );
    let bars = saddle_bars(
        Vec2::new(size.x, size.y - size.x * 0.866_025_4),
        0.66,
        0.0085,
    );
    all.add(s.iron, bars.at(0.0, 0.0, glass + 0.022));
    all
}

/// The outline of a shape turned by a quarter, so that its depth goes into an opening.
fn into(outline: &[Vec2]) -> Vec<Vec2> {
    outline.iter().map(|p| Vec2::new(-p.y, p.x)).collect()
}

pub(super) fn shell(site: &mut Site, s: &Skins, seed: u32) -> Done {
    walls(site, s)?;
    west(site, s)?;
    apse(site, s)?;
    piers(site, s)?;
    vaults(site, s)?;
    floors(site, s, seed)
}

fn walls(site: &mut Site, s: &Skins) -> Done {
    let long = LONG + 0.10;
    let bay = |i: u32| 0.05 + BAY * i as f32;
    let small =
        |x: f32, n: u32| Hole::arched(x + 0.80 + 1.15 * n as f32, 5.15, 0.95, 1.85, Arch::Pointed);
    // The walls over the piers, with the gallery and the upper windows.
    let mut holes = vec![];
    for i in 0..BAYS {
        let x = bay(i);
        holes.push(Hole::arched(
            x + 0.85,
            0.0,
            4.3,
            0.35 + 4.3 * 0.866_025_4,
            Arch::Pointed,
        ));
        for n in 0..4 {
            holes.push(small(x, n));
        }
        holes.push(Hole::arched(
            x + 3.0 - UPPER.x / 2.0,
            UPPER_SILL - 5.0,
            UPPER.x,
            UPPER.y,
            Arch::Pointed,
        ));
    }
    let nave = layers([WALL, WALL * GLASS], false, s.wall, |thick| {
        pierced(Vec2::new(long, 14.45), thick, &holes)
    });
    let holes: Vec<Hole> = (0..BAYS)
        .map(|i| {
            Hole::arched(
                bay(i) + 3.0 - LOWER.x / 2.0,
                LOWER_SILL + 0.3,
                LOWER.x,
                LOWER.y,
                Arch::Pointed,
            )
        })
        .collect();
    let outer = layers([WALL, WALL * GLASS], false, s.wall, |thick| {
        pierced(Vec2::new(long, 10.6), thick, &holes)
    });
    let mut both = Assembly::new();
    both.include(nave, turned(AXIS, 5.0, 0.05, 90.0));
    both.include(outer, turned(SIDE + WALL / 2.0, -0.3, 0.05, 90.0));
    let both = site.kit.model(both)?;
    for side in [-1.0_f32, 1.0] {
        let turn = if side > 0.0 {
            Affine3A::IDENTITY
        } else {
            turned(0.0, 0.0, -LONG, 180.0)
        };
        site.kit.put(&both, turn);
        site.solid(
            Vec3::new(side * (SIDE + 0.55) - 0.55, -0.3, -LONG - 1.2),
            Vec3::new(side * (SIDE + 0.55) + 0.55, 10.0, 1.2),
        );
        // The dark passage behind the gallery.
        let mut passage = Assembly::new();
        for (a, b, more) in [
            ([5.515, 9.86], [6.95, 10.09], 0.040),
            ([6.75, 9.87], [6.96, 12.6], 0.043),
            ([5.53, 12.42], [6.94, 12.61], 0.046),
        ] {
            passage.add(
                s.wall,
                rounded_between(
                    Vec3::new(a[0], a[1], -LONG - more),
                    Vec3::new(b[0], b[1], more),
                    0.004,
                ),
            );
        }
        site.kit.build(passage, turn)?;
    }
    // Mouldings that run along the whole nave.
    let run = |outline: &[Vec2]| {
        sweep(
            &[Vec3::new(0.0, 0.0, 0.03), Vec3::new(0.0, 0.0, -LONG - 0.02)],
            outline,
            Vec3::Y,
            0.5,
        )
    };
    let string = |high: f32, out: f32| -> Vec<Vec2> {
        [
            [-0.10, 0.0],
            [0.62, 0.0],
            [0.70, 0.10],
            [0.58, 0.22],
            [0.72, 0.36],
            [0.94, 0.50],
            [1.0, 0.66],
            [0.94, 0.84],
            [0.80, 0.92],
            [0.40, 1.0],
            [-0.10, 1.0],
        ]
        .map(|[x, y]| Vec2::new(x * out, y * high))
        .to_vec()
    };
    let mut bands = Assembly::new();
    for (y, high, out) in [(9.78, 0.22, 0.15), (12.30, 0.20, 0.13)] {
        bands.add(s.stone, run(&string(high, out)).at(0.0, y, 0.0));
    }
    let bands = site.kit.model(bands)?;
    let mut low = Assembly::new();
    low.add(s.stone, run(&string(0.17, 0.12)).at(0.0, 1.62, 0.0));
    low.add(
        s.stone,
        run(&[
            [-0.1, -0.1],
            [0.10, -0.1],
            [0.10, 0.34],
            [0.03, 0.42],
            [-0.1, 0.42],
        ]
        .map(Vec2::from)),
    );
    let low = site.kit.model(low)?;
    for side in [-1.0_f32, 1.0] {
        // Along `-z`, the room is to the left of the southern wall.
        let place = |x: f32| {
            if side < 0.0 {
                at(-x, 0.0, 0.0)
            } else {
                at(x, 0.0, -LONG) * turned(0.0, 0.0, 0.0, 180.0)
            }
        };
        site.kit.put(&bands, place(INNER));
        site.kit.put(&low, place(SIDE));
    }
    // Everything around the openings, which is the same in each bay.
    let arch = Hole::arched(-2.15, 0.0, 4.3, 0.35 + 4.3 * 0.866_025_4, Arch::Pointed);
    let mut order = Assembly::new();
    order.add(
        s.stone,
        hood(&arch, 0.18, 0.01, &into(&rib_outline(0.62, 0.20))),
    );
    for face in [-1.0_f32, 1.0] {
        let turn = if face > 0.0 { 0.0 } else { 180.0 };
        let place = turned(0.0, 0.0, face * WALL / 2.0, turn);
        order.add(
            s.stone,
            hood(&arch, 0.18, 0.005 + 0.001 * face, &bead(0.095))
                .at(0.0, 0.0, -0.035)
                .placed(place),
        );
        order.add(
            s.stone,
            hood(&arch, 0.17, 0.115, &bead(0.05))
                .at(0.0, 0.0, 0.004)
                .placed(place),
        );
        order.add(
            s.stone,
            hood(&arch, 0.16, 0.36, &drip(0.17, 0.12)).placed(place),
        );
    }
    let order = site.kit.model(order)?;
    // Little columns before the gallery, with a bow between them.
    let mut gallery = Assembly::new();
    let column = [
        [0.0, 0.0],
        [0.095, 0.0],
        [0.095, 0.05],
        [0.080, 0.075],
        [0.086, 0.10],
        [0.055, 0.13],
        [0.050, 0.15],
        [0.050, 0.78],
        [0.062, 0.80],
        [0.050, 0.82],
        [0.066, 0.90],
        [0.105, 0.965],
        [0.112, 0.975],
        [0.112, 1.01],
        [0.0, 1.01],
    ]
    .map(Vec2::from);
    let columns = (0..5)
        .map(|n| at(-2.3 + 1.15 * n as f32, 10.0, 0.02))
        .collect();
    gallery.copies(s.stone, lathe(&column, 20, 0.6), columns);
    for n in 0..4 {
        let hole = Hole::arched(-0.475, 0.0, 0.95, 1.85, Arch::Pointed);
        gallery.add(
            s.stone,
            hood(&hole, 1.02, 0.035, &bead(0.055)).at(-1.725 + 1.15 * n as f32, 10.15, 0.012),
        );
    }
    let gallery = site.kit.model(gallery)?;
    let upper = site.kit.model(pair_window(UPPER, WALL, s))?;
    let lower = site.kit.model(pair_window(LOWER, WALL, s))?;
    let glass = -WALL * GLASS;
    for i in 0..BAYS {
        let z = -BAY * (i as f32 + 0.5);
        for side in [-1.0_f32, 1.0] {
            site.kit.put(&order, on_wall(side, side * AXIS, 5.0, z));
            site.kit.put(&gallery, on_wall(side, side * INNER, 0.0, z));
            let place = on_wall(side, side * INNER, UPPER_SILL, z);
            site.kit.put(&upper, place);
            let which = (i + u32::from(side > 0.0)) % 2;
            let sheet = pane(UPPER, UPPER.x * which as f32, 0.0);
            site.kit.set(s.pale, sheet, place * at(0.0, 0.0, glass))?;
            let place = on_wall(side, side * SIDE, LOWER_SILL, z);
            site.kit.put(&lower, place);
            let which = if side > 0.0 { i % 2 } else { (i + 1) % 2 };
            let sheet = pane(LOWER, LOWER.x * which as f32, 0.0);
            let skin = if side > 0.0 {
                s.stories
            } else {
                s.stories_north
            };
            site.kit.set(skin, sheet, place * at(0.0, 0.0, glass))?;
        }
    }
    Ok(())
}

/// The wall in the west with the door and the round window, and those at the ends of the aisles.
fn west(site: &mut Site, s: &Skins) -> Done {
    let thick = 1.2;
    let wide = 2.0 * AXIS + WALL + 0.01;
    let door = Hole::arched(
        wide / 2.0 - DOOR.x / 2.0,
        0.28,
        DOOR.x,
        DOOR.y + 0.03,
        Arch::Pointed,
    );
    let z = 0.0;
    site.kit.set(
        s.wall,
        pierced(Vec2::new(wide, 10.1), thick, &[door]),
        at(-wide / 2.0, -0.31, z + thick / 2.0),
    )?;
    // Two halves around the round window.
    const STEPS: usize = 48;
    let half: Vec<Vec2> = {
        let mut line = vec![
            Vec2::new(0.0, 19.5),
            Vec2::new(-wide / 2.0 - 0.01, 19.5),
            Vec2::new(-wide / 2.0 - 0.01, 9.8),
            Vec2::new(0.0, 9.8),
        ];
        line.extend((0..=STEPS).map(|i| {
            let (sin, cos) = libm::sincosf(std::f32::consts::PI * (i as f32 / STEPS as f32));
            let x = if i == 0 || i == STEPS {
                0.0
            } else {
                -ROUND * sin
            };
            Vec2::new(x, ROSE_Y - ROUND * cos)
        }));
        line
    };
    let other: Vec<Vec2> = half.iter().rev().map(|p| Vec2::new(-p.x, p.y)).collect();
    for line in [half, other] {
        let half = layers([thick, thick * 0.6], false, s.wall, |thick| {
            extrude(&line, thick, 0.3)
        });
        site.kit
            .build(half, at(0.0, 0.0, z + 0.002 + thick / 2.0))?;
    }
    // Seen from inside, `z` goes away from the wall.
    let inside = |y: f32| turned(0.0, y, z, 180.0);
    let mut round = Assembly::new();
    round.add(
        s.stone,
        rose_tracery(ROUND, 0.13, 0.30).at(0.0, 0.0, -thick * 0.6 + 0.153),
    );
    let ring = |r: f32, z: f32, outline: &[Vec2]| {
        let path: Vec<Vec3> = (0..=96)
            .map(|i| {
                let (sin, cos) = libm::sincosf((i % 96) as f32 / 96.0 * std::f32::consts::TAU);
                Vec3::new(r * cos, r * sin, z)
            })
            .collect();
        sweep(&path, outline, Vec3::Z, 0.5)
    };
    round.add(s.stone, ring(ROUND + 0.01, -0.03, &bead(0.10)));
    round.add(s.stone, ring(ROUND - 0.03, -0.32, &bead(0.06)));
    round.add(s.stone, ring(ROUND + 0.36, 0.0, &drip(0.20, 0.13)));
    site.kit.build(round, inside(ROSE_Y))?;
    let glass = pane(Vec2::splat(2.0 * ROUND), 0.0, 0.0);
    site.kit.set(
        s.rose,
        glass,
        inside(ROSE_Y - ROUND) * at(0.0, 0.0, 0.002 - thick * 0.6),
    )?;
    let mut portal = Assembly::new();
    let hole = window_hole(DOOR.x, DOOR.y);
    for (off, z, r) in [(0.0, -0.03, 0.10), (0.20, 0.0, 0.055)] {
        portal.add(s.stone, hood(&hole, 0.0, off, &bead(r)).at(0.0, 0.0, z));
    }
    portal.add(s.stone, hood(&hole, 0.0, 0.40, &drip(0.20, 0.14)));
    // Over the doors: a field with three leaves.
    let sill = LINTEL;
    portal.add(
        s.stone,
        rounded_between(
            Vec3::new(-DOOR.x / 2.0 - 0.05, sill, -0.62),
            Vec3::new(DOOR.x / 2.0 + 0.05, sill + 0.24, -0.30),
            0.02,
        ),
    );
    portal.add(
        s.marble,
        rounded_between(
            Vec3::new(-DOOR.x / 2.0 - 0.046, sill + 0.2, -0.56),
            Vec3::new(DOOR.x / 2.0 + 0.046, DOOR.y + 0.05, -0.44),
            0.004,
        ),
    );
    for (x, y, r) in [(0.0, 1.28, 0.32), (-0.46, 0.62, 0.30), (0.46, 0.62, 0.30)] {
        let ring = ring(r, 0.0, &bead(0.035)).at(x, sill + 0.2 + y * 0.8, -0.43);
        portal.add(s.gilding, ring);
    }
    site.kit.build(portal, inside(0.0))?;
    // The ends of the aisles, with a window over each.
    let across = SIDE + WALL - AXIS - WALL / 2.0;
    let small = END;
    let middle = (SIDE + AXIS + WALL / 2.0) / 2.0 - AXIS - WALL / 2.0;
    let hole = Hole::arched(
        middle - small.x / 2.0,
        END_SILL + 0.3,
        small.x,
        small.y,
        Arch::Pointed,
    );
    let wall = |front: bool| {
        layers([1.1, 0.624], front, s.wall, |thick| {
            pierced(Vec2::new(across + 0.04, 10.6), thick, &[hole])
        })
    };
    let mut frame = Assembly::new();
    let hole = window_hole(small.x, small.y);
    frame.add(
        s.stone,
        hood(&hole, -0.06, 0.0, &bead(0.075)).at(0.0, 0.0, -0.03),
    );
    frame.add(s.stone, hood(&hole, -0.10, 0.22, &drip(0.14, 0.09)));
    frame.add(
        s.stone,
        hood(&hole, -0.06, -0.03, &bead(0.05)).at(0.0, 0.0, -0.62),
    );
    let frame = site.kit.model(frame)?;
    for (z, turn, back) in [(0.0, 180.0, 0.554), (-LONG, 0.0, -0.554)] {
        for side in [-1.0_f32, 1.0] {
            let place = if side > 0.0 {
                at(AXIS + WALL / 2.0 - 0.03, -0.306, z + back)
            } else {
                turned(-AXIS - WALL / 2.0 + 0.03, -0.306, z + back, 180.0)
            };
            site.kit.build(wall((z < 0.0) == (side > 0.0)), place)?;
            let x = side * (AXIS + WALL / 2.0 - 0.03 + middle);
            let place = turned(x, END_SILL, z, turn);
            site.kit.put(&frame, place);
            let which = if z < 0.0 { 1.0 } else { 0.0 } + if side > 0.0 { 1.0 } else { 0.0 };
            site.kit.set(
                s.people,
                pane(small, PEOPLE.x * which, 0.0),
                place * at(0.0, 0.0, -0.62),
            )?;
        }
        if z < 0.0 {
            for side in [-1.0_f32, 1.0] {
                let (a, b) = (side * INNER, side * (SIDE + 1.0));
                site.solid(
                    Vec3::new(a.min(b), -0.3, z - 1.1),
                    Vec3::new(a.max(b), 10.0, z),
                );
            }
        }
    }
    // The wall with its door, for people.
    let half = DOOR.x / 2.0;
    for (a, b) in [(-SIDE - 1.0, -half), (half, SIDE + 1.0)] {
        site.solid(Vec3::new(a, -0.3, 0.0), Vec3::new(b, 10.0, thick));
    }
    site.solid(Vec3::new(-half, LINTEL, 0.0), Vec3::new(half, 10.0, thick));
    Ok(())
}

fn apse(site: &mut Site, s: &Skins) -> Done {
    let (_, wide) = side_of_apse(0);
    let more = 0.36;
    let hole = Hole::arched(
        more + wide / 2.0 - PEOPLE.x / 2.0,
        PEOPLE_SILL + 0.3,
        PEOPLE.x,
        PEOPLE.y,
        Arch::Pointed,
    );
    let wall = layers([1.0, 0.55], true, s.wall, |thick| {
        pierced(Vec2::new(wide + 2.0 * more, 19.75), thick, &[hole])
    });
    let wall = site.kit.model(wall)?;
    let mut frame = Assembly::new();
    let hole = window_hole(PEOPLE.x, PEOPLE.y);
    frame.add(
        s.stone,
        hood(&hole, -0.06, 0.0, &bead(0.075)).at(0.0, 0.0, -0.03),
    );
    frame.add(
        s.stone,
        hood(&hole, -0.06, -0.03, &bead(0.05)).at(0.0, 0.0, -0.55),
    );
    frame.add(s.gilding, hood(&hole, -0.10, 0.17, &drip(0.10, 0.07)));
    frame.add(
        s.iron,
        saddle_bars(Vec2::new(PEOPLE.x, PEOPLE.y - 1.3), 0.79, 0.009).at(0.0, 0.0, -0.52),
    );
    let sill = [
        [0.09, -0.14],
        [0.09, -0.03],
        [0.05, 0.0],
        [-0.45, 0.12],
        [-0.546, 0.12],
        [-0.546, -0.14],
    ]
    .map(Vec2::from);
    let half = PEOPLE.x / 2.0 + 0.02;
    frame.add(
        s.stone,
        sweep(
            &[Vec3::new(-half, 0.0, 0.0), Vec3::new(half, 0.0, 0.0)],
            &sill,
            Vec3::Y,
            0.3,
        ),
    );
    // A band below the windows.
    frame.add(
        s.stone,
        sweep(
            &[
                Vec3::new(-wide / 2.0 + 0.004, -0.42, 0.0),
                Vec3::new(wide / 2.0 - 0.004, -0.42, 0.0),
            ],
            &[
                [-0.05, 0.0],
                [0.07, 0.0],
                [0.08, 0.04],
                [0.06, 0.07],
                [0.10, 0.12],
                [0.11, 0.17],
                [0.05, 0.20],
                [-0.05, 0.20],
            ]
            .map(Vec2::from),
            Vec3::Y,
            0.4,
        ),
    );
    let frame = site.kit.model(frame)?;
    for i in 0..5 {
        let (place, _) = side_of_apse(i);
        site.kit.put(
            &wall,
            place * at(-wide / 2.0 - more, -0.304 - 0.002 * i as f32, -0.5),
        );
        let place = place * at(0.0, PEOPLE_SILL + 0.002 * (i % 2) as f32, 0.0);
        site.kit.put(&frame, place);
        let which = [1.0, 2.0, 0.0, 1.0, 2.0][i];
        site.kit.set(
            s.people,
            pane(PEOPLE, PEOPLE.x * which, 0.0),
            place * at(0.0, 0.0, -0.55),
        )?;
        let solid = &mut site.walk.solids;
        solid.push(super::super::Solid::new(
            Vec3::ZERO,
            Vec3::new(wide + 0.6, 10.0, 1.0),
        ));
        let last = solid.len() - 1;
        solid[last].put(place, Vec3::new(0.0, 0.0, -0.5));
    }
    Ok(())
}

fn piers(site: &mut Site, s: &Skins) -> Done {
    let circles = pier();
    let mut one = Assembly::new();
    let mut rings = foot_rings(0.78, 0.17);
    rings.extend([[2.6, 0.0], [4.42, 0.0]]);
    // They stand a little deeper than the floor.
    rings.insert(0, [-0.013, 0.17]);
    rings.remove(1);
    one.add(s.wall, stack(&circles, 144, &rings));
    one.add(
        s.stone,
        stack(&circles, 144, &capital_rings(4.40, 5.20, 0.21)),
    );
    leafy(&mut one, s.stone, &circles, [4.40, 5.20], 0.21);
    let one = site.kit.model(one)?;
    // Shafts before the walls: in the aisles, in the nave from the capitals to the vault, and in the
    // corners of the apse.
    let shaft = |low: f32, high: f32| {
        let circles = three();
        let mut all = Assembly::new();
        let mut rings: Vec<[f32; 2]> = foot_rings(0.42, 0.085)
            .into_iter()
            .map(|[y, off]| [low + y, off])
            .collect();
        let mut y = low + 3.4;
        while y < high - 1.0 {
            rings.push([y, 0.0]);
            y += 3.0;
        }
        rings.push([high - 0.42, 0.0]);
        all.add(s.stone, stack(&circles, 72, &rings));
        all.add(
            s.stone,
            stack(&circles, 72, &capital_rings(high - 0.45, high, 0.12)),
        );
        leafy(&mut all, s.stone, &circles, [high - 0.45, high], 0.115);
        all
    };
    let aisle = site.kit.model(shaft(0.0, AISLE.spring))?;
    let mut nave = shaft(5.18, NAVE.spring);
    // A ring where the band of the wall goes around the shafts.
    nave.add(
        s.stone,
        stack(
            &three(),
            72,
            &[
                [9.783, 0.0],
                [9.80, 0.045],
                [9.86, 0.055],
                [9.90, 0.04],
                [9.95, 0.05],
                [9.99, 0.03],
                [10.004, 0.0],
            ],
        ),
    );
    let nave = site.kit.model(nave)?;
    let mut end = shaft(CHOIR - 0.02, NAVE.spring);
    end.add(
        s.gilding,
        stack(
            &three(),
            72,
            &[
                [7.0, 0.0],
                [7.02, 0.04],
                [7.08, 0.05],
                [7.12, 0.035],
                [7.17, 0.045],
                [7.21, 0.03],
                [7.22, 0.0],
            ],
        ),
    );
    let end = site.kit.model(end)?;
    for i in 0..=BAYS {
        let z = -BAY * i as f32;
        for side in [-1.0_f32, 1.0] {
            site.kit.put(&one, at(side * AXIS, 0.0, z));
            site.kit
                .put(&aisle, on_wall(side, side * (SIDE - 0.02), 0.0, z));
            site.kit
                .put(&nave, on_wall(side, side * (INNER - 0.03), 0.0, z));
            site.kit.put(
                &aisle,
                on_wall(-side, side * (AXIS + WALL / 2.0 + 0.24), -0.004, z),
            );
            let half = Vec3::new(0.86, 0.0, 0.86);
            let p = Vec3::new(side * AXIS, 0.0, z);
            site.solid(p - half, p + half + Vec3::Y * 5.0);
            let p = Vec3::new(side * SIDE, 0.0, z);
            let half = Vec3::new(0.28, 0.0, 0.32);
            site.solid(p - half, p + half + Vec3::Y * 5.0);
        }
    }
    for i in 1..5 {
        let p = corner(i, INNER - 0.03);
        let out = p - Vec2::new(0.0, -LONG);
        let turn = libm::atan2f(-out.x, -out.y).to_degrees();
        site.kit.put(&end, turned(p.x, 0.0, p.y, turn));
    }
    Ok(())
}

fn vaults(site: &mut Site, s: &Skins) -> Done {
    let half = INNER + TUCK;
    let v = Vec2::new;
    // One bay of the nave around the origin, with its ribs.
    let bay = |vault: &Vault, x: f32, thick: f32| {
        let z = BAY / 2.0;
        let corners = [v(x, z), v(x, -z), v(-x, -z), v(-x, z)];
        Mesh::joined((0..4).map(|i| {
            vault
                .web(Vec2::ZERO, [corners[i], corners[(i + 1) % 4]], thick)
                .shifted(v(0.8 * i as f32, 0.6 * i as f32))
        }))
    };
    let ribs = |vault: &Vault, x: f32, wide: f32, deep: f32| {
        let z = BAY / 2.0;
        let mut all = vec![];
        let thin = rib_outline(wide, deep);
        let wall = rib_outline(wide * 0.8, deep * 0.72);
        all.push(rib(&vault.arch(v(x, z), v(-x, -z), 26), &thin));
        all.push(rib(
            &vault.arch(v(x, -z), v(-x, z), 26),
            &rib_outline(wide, deep * 0.99),
        ));
        for side in [-1.0, 1.0] {
            // Not quite straight, so that it isn't in one plane with that of the next bay.
            let path = vault.arch(v(side * x, z), v(side * (x + 0.0008), -z), 22);
            all.push(rib(&path, &wall));
        }
        Mesh::joined(all)
    };
    let cross = |vault: &Vault, x: f32, wide: f32, deep: f32| {
        rib(
            &vault.arch(v(-x, 0.0), v(x, 0.0), 26),
            &rib_outline(wide, deep),
        )
    };
    let mut boss = Assembly::new();
    let crown = NAVE.spring + NAVE.rise;
    let knob = [
        [0.0, 0.10],
        [0.30, 0.10],
        [0.36, 0.02],
        [0.34, -0.10],
        [0.27, -0.19],
        [0.22, -0.20],
        [0.18, -0.26],
        [0.08, -0.31],
        [0.0, -0.32],
    ]
    .map(|[x, y]| v(x, y));
    let knob: Vec<Vec2> = knob.iter().rev().copied().collect();
    boss.add(s.gilding, lathe(&knob, 32, 0.6).at(0.0, crown - 0.14, 0.0));
    let leaves = (0..8)
        .map(|i| {
            at(0.0, crown - 0.24, 0.0)
                * Affine3A::from_rotation_y(i as f32 * std::f32::consts::FRAC_PI_4)
                * at(0.0, 0.0, 0.16)
                * Affine3A::from_rotation_x(1.75)
        })
        .collect();
    boss.copies(s.gilding, crocket(0.24), leaves);
    let boss = site.kit.model(boss)?;
    for (first, last, web, line) in [
        (0, BAYS - 2, s.web, s.stone),
        (BAYS - 2, BAYS, s.stars, s.gilding),
    ] {
        let mut one = Assembly::new();
        one.add(web, bay(&NAVE, half, 0.25));
        one.add(line, ribs(&NAVE, half, 0.26, 0.27));
        let one = site.kit.model(one)?;
        for i in first..last {
            let place = at(0.0, 0.0, -BAY * (i as f32 + 0.5));
            site.kit.put(&one, place);
            site.kit.put(&boss, place);
        }
    }
    let mut one = Assembly::new();
    one.add(s.stone, cross(&NAVE, half, 0.44, 0.33));
    let arch = site.kit.model(one)?;
    for i in 0..=BAYS {
        site.kit.put(&arch, at(0.0, 0.0, -BAY * i as f32));
    }
    // The aisles.
    let (a, b) = (AXIS + WALL / 2.0 - TUCK, SIDE + TUCK);
    let (middle, half) = ((a + b) / 2.0, (b - a) / 2.0);
    let mut one = Assembly::new();
    one.add(s.web, bay(&AISLE, half, 0.22));
    one.add(s.stone, ribs(&AISLE, half, 0.20, 0.21));
    let crown = AISLE.spring + AISLE.rise;
    let small: Vec<Vec2> = knob.iter().map(|p| *p * 0.62).collect();
    one.add(s.stone, lathe(&small, 28, 0.6).at(0.0, crown - 0.12, 0.0));
    let one = site.kit.model(one)?;
    let mut arch = Assembly::new();
    arch.add(s.stone, cross(&AISLE, half, 0.34, 0.25));
    let arch = site.kit.model(arch)?;
    for side in [-1.0_f32, 1.0] {
        for i in 0..=BAYS {
            site.kit.put(&arch, at(side * middle, 0.0, -BAY * i as f32));
            if i < BAYS {
                site.kit
                    .put(&one, at(side * middle, 0.0, -BAY * (i as f32 + 0.5)));
            }
        }
    }
    // The apse: five webs that meet in one point.
    let mut end = Assembly::new();
    let top = v(0.0, -LONG);
    for i in 0..5 {
        let (a, b) = (corner(i, INNER + TUCK), corner(i + 1, INNER + TUCK));
        end.add(
            s.stars,
            NAVE.web(top, [a, b], 0.25)
                .shifted(v(0.7 * i as f32, 0.3 * i as f32)),
        );
        // Without the points next to the sharp top, where the rib would fold.
        let mut path = NAVE.arch(a, b, 20);
        let peak = path[path.len() / 2];
        path.retain(|p| *p == peak || p.distance(peak) > 0.62);
        end.add(s.gilding, rib(&path, &rib_outline(0.20, 0.19)));
        if i > 0 {
            let path = NAVE.arch(a, 2.0 * top - a, 26);
            end.add(
                s.gilding,
                rib(&path[..=26], &rib_outline(0.26, 0.27 + 0.002 * i as f32)),
            );
        }
    }
    site.kit.build(end, Affine3A::IDENTITY)?;
    site.kit.put(&boss, at(0.0, -0.05, -LONG + 0.1));
    Ok(())
}

/// A flat piece of an inlay, whose outline is seen from above with `y` to the north. Its upper side is
/// at 0.
fn inlay(outline: &[Vec2]) -> Mesh {
    let middle = outline.iter().sum::<Vec2>() / outline.len() as f32;
    // A joint of a millimetre and a half.
    let line: Vec<Vec2> = outline
        .iter()
        .map(|p| *p + (middle - *p).normalize_or_zero() * 0.0009)
        .collect();
    extrude(&line, 0.024, 0.1)
        .at(0.0, 0.0, -0.012)
        .placed(Affine3A::from_rotation_x(-FRAC_PI_2))
}

/// A star of many marbles in a square of `side`.
fn star(s: &Skins, side: f32) -> Assembly {
    let mut all = Assembly::new();
    let turn = |r: f32, i: f32, count: f32| {
        let (sin, cos) = libm::sincosf(i / count * std::f32::consts::TAU);
        Vec2::new(r * sin, r * cos)
    };
    let mut ring = |r0: f32, r1: f32, count: u32, skins: &[Skin]| {
        for i in 0..count {
            let i = i as f32;
            let mut line = vec![];
            for k in 0..=6 {
                line.push(turn(r1, i + k as f32 / 6.0, count as f32));
            }
            for k in (0..=6).rev() {
                line.push(turn(r0, i + k as f32 / 6.0, count as f32));
            }
            let shift = Vec2::new(i * 0.37, i * 0.21);
            all.add(skins[i as usize % skins.len()], inlay(&line).shifted(shift));
        }
    };
    let r = side / 2.0;
    ring(0.30, 0.40, 8, &[s.black_marble]);
    ring(0.64 * r, 0.70 * r, 32, &[s.black_marble]);
    ring(0.86 * r, 0.90 * r, 40, &[s.red_marble]);
    ring(0.90 * r, 0.985 * r, 48, &[s.black_marble, s.marble]);
    ring(0.70 * r, 0.735 * r, 32, &[s.marble]);
    ring(0.825 * r, 0.86 * r, 40, &[s.marble]);
    // Lozenges with triangles between them.
    let (a, b) = (0.735 * r, 0.825 * r);
    let count = 24.0;
    for i in 0..24 {
        let i = i as f32;
        let m = (a + b) / 2.0;
        all.add(
            s.green_marble,
            inlay(&[
                turn(b, i, count),
                turn(m, i + 0.5, count),
                turn(a, i, count),
                turn(m, i - 0.5, count),
            ])
            .shifted(Vec2::splat(i * 0.13)),
        );
        let bow = |r: f32| -> Vec<Vec2> {
            (0..=6)
                .map(|k| turn(r, i + k as f32 / 6.0, count))
                .collect()
        };
        let mut out = bow(b);
        out.push(turn(m, i + 0.5, count));
        all.add(s.red_marble, inlay(&out).shifted(Vec2::splat(i * 0.17)));
        let mut inn: Vec<Vec2> = bow(a).into_iter().rev().collect();
        inn.push(turn(m, i + 0.5, count));
        all.add(s.gold_marble, inlay(&inn).shifted(Vec2::splat(i * 0.19)));
    }
    // The star: sixteen rays, each of two halves.
    let (r0, r1, r2) = (0.40, 0.64 * r, 0.30 * r);
    for i in 0..16 {
        let i = i as f32;
        let long = if (i as u32).is_multiple_of(2) {
            r1
        } else {
            0.50 * r
        };
        let tip = turn(long, i, 16.0);
        let bow = |from: f32, to: f32, r: f32| -> Vec<Vec2> {
            (0..=5)
                .map(|k| turn(r, i + from + (to - from) * k as f32 / 5.0, 16.0))
                .collect()
        };
        let colours = if (i as u32).is_multiple_of(2) {
            [s.red_marble, s.gold_marble]
        } else {
            [s.black_marble, s.green_marble]
        };
        for (half, skin) in [(-0.5_f32, colours[0]), (0.5, colours[1])] {
            let mut line = bow(0.0, half, r0);
            line.push(turn(r2, i + half, 16.0));
            line.push(tip);
            all.add(skin, inlay(&line).shifted(Vec2::new(i * 0.31, half)));
        }
        // The pale ground between two rays.
        let next = if (i as u32).is_multiple_of(2) {
            0.50 * r
        } else {
            r1
        };
        let mut line = vec![turn(r2, i + 0.5, 16.0), tip];
        if long < r1 {
            line.push(turn(r1, i, 16.0));
        }
        line.extend((1..6).map(|k| turn(r1, i + k as f32 / 6.0, 16.0)));
        if next < r1 {
            line.push(turn(r1, i + 1.0, 16.0));
        }
        line.push(turn(next, i + 1.0, 16.0));
        all.add(
            s.marble,
            inlay(&line).shifted(Vec2::new(i * 0.29, i * 0.41)),
        );
    }
    let round: Vec<Vec2> = (0..48).map(|k| turn(0.30, k as f32, 48.0)).collect();
    all.add(s.brass, inlay(&round));
    // The corners of the square.
    let edge = 0.985 * r;
    for i in 0..4 {
        let quarter = Affine3A::from_rotation_y(i as f32 * FRAC_PI_2);
        let mut line = vec![
            Vec2::new(r - 0.02, 0.0),
            Vec2::new(r - 0.02, r - 0.02),
            Vec2::new(0.0, r - 0.02),
        ];
        line.extend((0..=72).map(|k| turn(edge, k as f32 / 18.0, 16.0)));
        all.add(
            s.pale_floor,
            inlay(&line).shifted(Vec2::splat(i as f32)).placed(quarter),
        );
    }
    all
}

fn floors(site: &mut Site, s: &Skins, seed: u32) -> Done {
    let mut all = Assembly::new();
    // What everything lies on.
    all.add(
        s.dark_stone,
        rounded_between(
            Vec3::new(-SIDE - 0.9, -0.29, -LONG - 5.6),
            Vec3::new(SIDE + 0.9, -0.020, 1.15),
            0.002,
        ),
    );
    let v = Vec2::new;
    let steps = STEPS_AT;
    let side = 6.0;
    let mut lay = |low: Vec2, high: Vec2, y: f32, kind: Laid, skins: [Skin; 2], seed: u32| {
        let pieces = laid(low, high, y, 0.024, kind, seed);
        for (skin, meshes) in skins.into_iter().zip(pieces) {
            for mesh in meshes {
                all.add(skin, mesh);
            }
        }
    };
    let two = [s.marble, s.pale_floor];
    let half = side / 2.0;
    let (z0, z1) = (STAR_AT - half, STAR_AT + half);
    let edge = 4.2;
    lay(
        v(-edge, z1 + 0.12),
        v(edge, 0.62),
        0.0,
        Laid::Squares(0.6),
        two,
        seed ^ 1,
    );
    lay(
        v(-edge, z0),
        v(-half - 0.12, z1),
        0.0,
        Laid::Squares(0.6),
        two,
        seed ^ 2,
    );
    lay(
        v(half + 0.12, z0),
        v(edge, z1),
        0.0,
        Laid::Squares(0.6),
        two,
        seed ^ 3,
    );
    lay(
        v(-edge, steps),
        v(edge, z0 - 0.12),
        0.0,
        Laid::Squares(0.6),
        two,
        seed ^ 4,
    );
    let slabs = [s.pale_floor; 2];
    for side in [-1.0_f32, 1.0] {
        let (a, b) = (side * (edge + 0.30), side * (SIDE + 0.02));
        lay(
            v(a.min(b), -LONG - 0.01),
            v(a.max(b), 0.01),
            0.0,
            Laid::Slabs(0.45),
            slabs,
            seed ^ 5 ^ side.to_bits(),
        );
    }
    // The floor of the choir.
    lay(
        v(-AXIS, -LONG - 4.6),
        v(AXIS, steps - 2.0 * STEP_DEEP - 0.4215),
        CHOIR,
        Laid::Squares(0.45),
        [s.marble, s.black_marble],
        seed ^ 6,
    );
    // Dark bands between them.
    for side in [-1.0_f32, 1.0] {
        let x = side * (edge + 0.15);
        let mut z = 0.0;
        let mut i = 0;
        while z > steps + 0.01 {
            let long = 1.5_f32.min(z - steps);
            all.add(
                s.black_marble,
                rounded(Vec3::new(long - 0.0014, 0.024, 0.2986), 0.001)
                    .shifted(v(i as f32 * 0.73, side))
                    .turned_by(90.0)
                    .at(x, -0.012, z - long / 2.0),
            );
            z -= long;
            i += 1;
        }
    }
    let frame = half + 0.06;
    for (i, (x, z, long, turn)) in [
        (0.0, STAR_AT - frame, side + 0.24, 0.0),
        (0.0, STAR_AT + frame, side + 0.24, 0.0),
        (-frame, STAR_AT, side, 90.0),
        (frame, STAR_AT, side, 90.0),
    ]
    .into_iter()
    .enumerate()
    {
        all.add(
            s.black_marble,
            rounded(Vec3::new(long - 0.0015, 0.024, 0.1185), 0.001)
                .shifted(v(i as f32 * 1.1, 0.4))
                .turned_by(turn)
                .at(x, -0.012, z),
        );
    }
    all.include(star(s, side), at(0.0, 0.0, STAR_AT));
    // Steps up to the choir, and the ground of its floor.
    for i in 0..3 {
        let y = CHOIR * (i + 1) as f32 / 3.0;
        let z = steps - STEP_DEEP * i as f32;
        all.add(
            s.marble,
            rounded_between(
                Vec3::new(-edge - 0.28 + 0.001 * i as f32, y - 0.150, z - 0.42),
                Vec3::new(edge + 0.28 - 0.001 * i as f32, y, z),
                0.012,
            )
            .shifted(v(0.6 * i as f32, 0.5 * i as f32)),
        );
    }
    all.add(
        s.dark_stone,
        rounded_between(
            Vec3::new(-AXIS + 0.02, -0.1, -LONG - 5.0),
            Vec3::new(AXIS - 0.02, CHOIR - 0.022, steps - 2.0 * STEP_DEEP - 0.12),
            0.002,
        ),
    );
    site.kit.build(all, Affine3A::IDENTITY)?;
    site.solid(
        Vec3::new(-SIDE - 1.0, -0.5, -LONG - 1.0),
        Vec3::new(SIDE + 1.0, 0.0, 1.2),
    );
    for i in 0..3 {
        site.solid(
            Vec3::new(-AXIS, -0.4, -LONG - 5.0),
            Vec3::new(
                AXIS,
                CHOIR * (i + 1) as f32 / 3.0,
                steps - STEP_DEEP * i as f32,
            ),
        );
    }
    Ok(())
}
