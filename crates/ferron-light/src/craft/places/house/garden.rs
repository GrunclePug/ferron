//! Pool, terrace and garden.

use glam::{Affine3A, Quat, Vec2, Vec3};

use super::*;
use crate::craft::noise::Dice;
use crate::craft::*;
use crate::{Bands, LightError, Mesh};

/// How high the lawn is: flat at the house, with hollows further away.
fn ground_at(x: f32, z: f32) -> f32 {
    let away = ((Vec2::new(x, z) - Vec2::new(-0.5, 4.0)).abs() - Vec2::new(9.5, 10.5))
        .max(Vec2::ZERO)
        .length();
    let wave =
        libm::sinf(x * 0.31 + 0.6) * libm::sinf(z * 0.27) + 0.6 * libm::sinf(x * 0.83 + z * 0.6);
    // And flat along the way to the front door.
    let way = if z < 0.0 {
        ((x + 1.2).abs() - 1.4).max(0.0)
    } else {
        6.0
    };
    LAWN + 0.10 * wave * (away.min(way) / 6.0).min(1.0)
}

/// Something at a place on the lawn that leans with it, turned by so many degrees.
fn on_lawn(x: f32, z: f32, degrees: f32) -> Affine3A {
    let step = 0.4;
    let slope = |a: f32, b: f32| (a - b) / (2.0 * step);
    let up = Vec3::new(
        -slope(ground_at(x + step, z), ground_at(x - step, z)),
        1.0,
        -slope(ground_at(x, z + step), ground_at(x, z - step)),
    );
    at(x, ground_at(x, z), z)
        * Affine3A::from_quat(Quat::from_rotation_arc(Vec3::Y, up.normalize()))
        * Affine3A::from_rotation_y(degrees.to_radians())
}

pub(super) fn garden(site: &mut Site, s: &Skins, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 600);
    let [low, high] = POOL;
    // The terrace, from the house to beyond the pool.
    let (west, east) = (-8.6, 7.6);
    let (near, far) = (5.35, 12.0);
    let mut stone = Assembly::new();
    let edge = 0.34;
    let around_pool = [
        (Vec2::new(west, near), Vec2::new(east, low.z - edge)),
        (Vec2::new(west, high.z + edge), Vec2::new(east, far)),
        (
            Vec2::new(west, low.z - edge),
            Vec2::new(low.x - edge, high.z + edge),
        ),
        (
            Vec2::new(high.x + edge, low.z - edge),
            Vec2::new(east, high.z + edge),
        ),
    ];
    for (i, (a, b)) in around_pool.into_iter().enumerate() {
        let [slabs, _] = laid(a, b, TERRACE, 0.05, Laid::Slabs(0.32), seed + 40 + i as u32);
        for slab in slabs {
            stone.add(s.slab, slab);
        }
        // The bed below, which one sees in the joints.
        stone.add(
            s.lime,
            rounded_between(
                Vec3::new(a.x, -0.40, a.y),
                Vec3::new(b.x, TERRACE - 0.0495, b.y),
                0.0004,
            ),
        );
    }
    // Round edges of pale stone around the water.
    let along = |a: Vec2, b: Vec2, stone: &mut Assembly| {
        let count = libm::roundf(a.distance(b) / 0.6).max(1.0) as i32;
        for i in 0..count {
            let (p, q) = (
                a.lerp(b, i as f32 / count as f32),
                a.lerp(b, (i + 1) as f32 / count as f32),
            );
            let along = (b - a).normalize();
            let size = if along.x.abs() > 0.5 {
                Vec3::new(p.distance(q) - 0.004, 0.06, edge)
            } else {
                Vec3::new(edge, 0.06, p.distance(q) - 0.004)
            };
            let middle = (p + q) / 2.0;
            let one =
                rounded_fine(size, 0.014, 2).shifted(Vec2::new(i as f32 * 0.7, i as f32 * 0.31));
            stone.add(s.lime, one.at(middle.x, TERRACE - 0.024, middle.y));
        }
    };
    let e = edge / 2.0;
    along(
        Vec2::new(low.x - edge, low.z - e),
        Vec2::new(high.x + edge, low.z - e),
        &mut stone,
    );
    along(
        Vec2::new(low.x - edge, high.z + e),
        Vec2::new(high.x + edge, high.z + e),
        &mut stone,
    );
    along(
        Vec2::new(low.x - e, low.z),
        Vec2::new(low.x - e, high.z),
        &mut stone,
    );
    along(
        Vec2::new(high.x + e, low.z),
        Vec2::new(high.x + e, high.z),
        &mut stone,
    );
    site.kit.build(stone, Affine3A::IDENTITY)?;
    // The basin: a floor and four sides of small tiles. The water goes 3 mm into them.
    let mut basin = Assembly::new();
    let inset = 0.003;
    let deep = low.y + inset;
    let top = TERRACE - 0.0545;
    let (a, b) = (
        Vec3::new(low.x + inset, deep, low.z + inset),
        Vec3::new(high.x - inset, top, high.z - inset),
    );
    basin.add(
        s.mosaic,
        rounded_between(
            Vec3::new(a.x - 0.2, deep - 0.2, a.z - 0.2),
            Vec3::new(b.x + 0.2, deep, b.z + 0.2),
            0.0004,
        ),
    );
    basin.add(
        s.mosaic,
        rounded_between(
            Vec3::new(a.x - 0.2, deep, a.z - 0.2),
            Vec3::new(b.x + 0.2, top, a.z),
            0.0004,
        ),
    );
    basin.add(
        s.mosaic,
        rounded_between(
            Vec3::new(a.x - 0.2, deep, b.z),
            Vec3::new(b.x + 0.2, top, b.z + 0.2),
            0.0004,
        ),
    );
    basin.add(
        s.mosaic,
        rounded_between(
            Vec3::new(a.x - 0.2, deep, a.z),
            Vec3::new(a.x, top, b.z),
            0.0004,
        ),
    );
    basin.add(
        s.mosaic,
        rounded_between(
            Vec3::new(b.x, deep, a.z),
            Vec3::new(b.x + 0.2, top, b.z),
            0.0004,
        ),
    );
    // Steps in the corner.
    for i in 0..4 {
        let y = top - 0.30 * (i + 1) as f32;
        let x = b.x - 0.32 * (i + 1) as f32;
        basin.add(
            s.mosaic,
            rounded_between(
                Vec3::new(x, deep, a.z),
                Vec3::new(x + 0.32, y, a.z + 1.1 - 0.002 * i as f32),
                0.002,
            ),
        );
    }
    site.kit.build(basin, Affine3A::IDENTITY)?;
    // Lamps in the walls of the pool that shine through the water.
    for (i, x) in [-4.9, -2.6, -0.3].into_iter().enumerate() {
        let place = turned(x, -0.62, b.z, 180.0);
        let ring = [
            [0.085, -0.002],
            [0.115, -0.002],
            [0.115, 0.004],
            [0.110, 0.008],
            [0.090, 0.008],
            [0.085, 0.004],
            [0.085, -0.002],
        ]
        .map(Vec2::from);
        let out = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
        site.kit
            .set(s.steel, lathe(&ring, 32, 0.5).placed(out), place)?;
        let lens = disc(0.088, 16).placed(out);
        let area = lens.area();
        site.glow(
            &format!("pool lamp {}", i + 1),
            (lens, vec![at(0.0, 0.0, 0.004)], area),
            (Bands::of_heat(4_000.0), 450.0),
            place,
            Vec3::new(x, -0.62, b.z),
        )?;
    }
    for (a, b) in around_pool {
        site.solid(Vec3::new(a.x, -1.0, a.y), Vec3::new(b.x, TERRACE, b.y));
    }
    for (p, q) in [
        (
            Vec2::new(low.x - edge, low.z - edge),
            Vec2::new(high.x + edge, low.z),
        ),
        (
            Vec2::new(low.x - edge, high.z),
            Vec2::new(high.x + edge, high.z + edge),
        ),
        (Vec2::new(low.x - edge, low.z), Vec2::new(low.x, high.z)),
        (Vec2::new(high.x, low.z), Vec2::new(high.x + edge, high.z)),
    ] {
        site.solid(Vec3::new(p.x, -1.0, p.y), Vec3::new(q.x, TERRACE, q.y));
    }
    // One can wade in the pool.
    site.solid(
        Vec3::new(low.x, -3.0, low.z),
        Vec3::new(high.x, deep, high.z),
    );
    for i in 0..4 {
        let x = b.x - 0.32 * (i + 1) as f32;
        site.solid(
            Vec3::new(x, -3.0, a.z),
            Vec3::new(x + 0.32, top - 0.30 * (i + 1) as f32, a.z + 1.1),
        );
    }
    // The ground around: four pieces of lawn, so that nothing lies in the pool or below the house.
    let ground = |x0: f32, z0: f32, x1: f32, z1: f32| {
        let size = Vec2::new(x1 - x0, z1 - z0);
        let counts = [(size.x / 1.5) as u32 + 1, (size.y / 1.5) as u32 + 1];
        thick_sheet(counts, size, 0.3, move |p| {
            let (x, z) = (x0 + size.x * p.x, z1 - size.y * p.y);
            Vec3::new(x, ground_at(x, z), z)
        })
    };
    let side = 34.0;
    for (x0, z0, x1, z1) in [
        (-side, far, side, side),
        (-side, -side, side, -6.6),
        (-side, -6.6, west, far),
        (east, -6.6, side, far),
    ] {
        site.kit
            .set(s.lawn, ground(x0, z0, x1, z1), Affine3A::IDENTITY)?;
    }
    for (a, b) in [
        (Vec2::new(-side, far), Vec2::new(side, side)),
        (Vec2::new(-side, -side), Vec2::new(side, -6.6)),
        (Vec2::new(-side, -6.6), Vec2::new(west, far)),
        (Vec2::new(east, -6.6), Vec2::new(side, far)),
    ] {
        site.solid(Vec3::new(a.x, -1.0, a.y), Vec3::new(b.x, LAWN, b.y));
    }
    // Gravel at the sides and in front of the house.
    let mut path = Assembly::new();
    let gravel = |x0: f32, z0: f32, x1: f32, z1: f32, y: f32| {
        rounded_between(Vec3::new(x0, y - 0.2, z0), Vec3::new(x1, y, z1), 0.002)
    };
    path.add(s.gravel, gravel(west, -6.6, -6.85, near, LAWN - 0.001));
    path.add(s.gravel, gravel(6.85, -6.6, east, near, LAWN - 0.001));
    path.add(s.gravel, gravel(-6.85, -6.6, -2.75, -0.305, LAWN - 0.001));
    path.add(s.gravel, gravel(2.75, -6.6, 6.85, -0.305, LAWN - 0.001));
    path.add(s.gravel, gravel(-2.75, -6.6, 2.75, -5.35, LAWN - 0.001));
    path.add(s.gravel, gravel(-2.4, -22.0, 0.0, -6.601, LAWN + 0.03));
    for x in [-2.43, 0.03] {
        for i in 0..38 {
            let z = -6.8 - 0.4 * i as f32;
            path.add(
                s.lime,
                rounded(Vec3::new(0.10, 0.20, 0.385), 0.014)
                    .shifted(Vec2::new(i as f32 * 0.37, 0.2))
                    .at(x, LAWN - 0.02 + dice.about(0.008), z),
            );
        }
    }
    site.kit.build(path, Affine3A::IDENTITY)?;
    site.solid(Vec3::new(west, -1.0, -6.6), Vec3::new(east, LAWN, near));
    planting(site, s, &mut dice, seed)?;
    outdoors(site, s, &mut dice, seed)
}

/// Trees, hedges, bushes, flowers and grass.
fn planting(site: &mut Site, s: &Skins, dice: &mut Dice, seed: u32) -> Result<(), LightError> {
    let kinds = [
        (
            Growth {
                high: 8.5,
                wide: 7.0,
                bare: 2.1,
                trunk: 0.19,
                leaves: 22_000,
                leaf: 0.135,
            },
            s.leaves,
        ),
        (
            Growth {
                high: 6.0,
                wide: 5.2,
                bare: 1.6,
                trunk: 0.14,
                leaves: 20_000,
                leaf: 0.11,
            },
            s.bright_leaves,
        ),
        (
            Growth {
                high: 4.6,
                wide: 4.6,
                bare: 1.35,
                trunk: 0.16,
                leaves: 20_000,
                leaf: 0.085,
            },
            s.needles,
        ),
    ];
    let mut models = vec![];
    for (i, (growth, leaf)) in kinds.into_iter().enumerate() {
        let (wood, leaves) = tree(&growth, seed + 70 + i as u32);
        let mut all = Assembly::new();
        all.add(s.bark, wood);
        all.add(leaf, leaves);
        models.push(site.kit.model(all)?);
    }
    for (x, z, kind, size) in [
        (-12.5, 9.0, 2, 1.0),
        (-10.8, 15.5, 1, 1.05),
        (-5.0, 19.5, 0, 1.0),
        (3.5, 20.5, 1, 1.1),
        (9.5, 17.0, 0, 0.92),
        (11.0, 9.5, 2, 1.08),
        (12.8, 1.0, 1, 0.95),
        (-12.0, -1.5, 0, 0.9),
        (-7.5, -11.5, 1, 1.0),
        (7.0, -12.0, 0, 0.95),
        (15.5, -8.0, 2, 1.2),
        (-16.0, -12.0, 0, 1.1),
    ] {
        site.kit.put(
            &models[kind],
            turned(x, ground_at(x, z) - 0.02, z, dice.unit() * 360.0)
                * Affine3A::from_scale(Vec3::splat(size)),
        );
        site.solid(
            Vec3::new(x - 0.2, -1.0, z - 0.2),
            Vec3::new(x + 0.2, 2.5, z + 0.2),
        );
    }
    // The land outside, with woods, single trees, and hills.
    super::super::land::land(site, [s.meadow, s.wood, s.haze], seed ^ 91)?;
    for i in 0..230 {
        // In groups, more of them further away.
        let group = dice.below(23) as f32 / 23.0;
        let turn = group + dice.about(0.028);
        let far = 38.0 + 330.0 * dice.unit() * dice.unit();
        let size = dice.within(0.9, 1.7);
        site.kit.put(
            &models[i % 3],
            super::super::land::spot(turn, far, seed ^ 91)
                * Affine3A::from_scale(Vec3::splat(size)),
        );
    }
    // A hedge around the garden.
    let (leaves, inside) = hedge(Vec3::new(1.12, 1.75, 0.8), false, 9_000, 0.06, seed ^ 81);
    let mut one_ = Assembly::new();
    one_.add(s.leaves, leaves);
    one_.add(s.stem, inside);
    let model = site.kit.model(one_)?;
    let border = 23.0;
    for i in 0..42 {
        let t = -border + 1.1 * (i as f32 + 0.5);
        for (x, z, turn) in [
            (t, border, 0.0),
            (t, -border, 0.0),
            (-border, t, 90.0),
            (border, t, 90.0),
        ] {
            // The way to the road is open.
            if z == -border && (-2.9..0.6).contains(&x) {
                continue;
            }
            let flip = if dice.chance(0.5) { 180.0 } else { 0.0 };
            let size = Vec3::new(1.0, dice.within(0.94, 1.05), dice.within(0.94, 1.08));
            site.kit.put(
                &model,
                turned(x, LAWN - 0.05, z, turn + flip) * Affine3A::from_scale(size),
            );
        }
    }
    for (low, high) in [
        (
            Vec3::new(-border - 0.5, -1.0, border - 0.45),
            Vec3::new(border + 0.5, 1.6, border + 0.45),
        ),
        (
            Vec3::new(-border - 0.5, -1.0, -border - 0.45),
            Vec3::new(border + 0.5, 1.6, -border + 0.45),
        ),
        (
            Vec3::new(-border - 0.45, -1.0, -border),
            Vec3::new(-border + 0.45, 1.6, border),
        ),
        (
            Vec3::new(border - 0.45, -1.0, -border),
            Vec3::new(border + 0.45, 1.6, border),
        ),
    ] {
        site.solid(low, high);
    }
    // Bushes with flowers at the walls and at the edge of the terrace.
    let mut bushes = vec![];
    for (i, (leaf, petal)) in [
        (s.bright_leaves, s.rose),
        (s.leaves, s.lilac),
        (s.needles, s.lilac),
    ]
    .into_iter()
    .enumerate()
    {
        let size = [
            Vec3::new(0.9, 0.85, 0.9),
            Vec3::new(0.7, 0.6, 0.7),
            Vec3::new(0.55, 0.5, 0.55),
        ][i];
        let (leaves, inside) = hedge(
            size,
            true,
            2_600,
            [0.05, 0.042, 0.03][i],
            seed + 90 + i as u32,
        );
        let mut all = Assembly::new();
        all.add(leaf, leaves);
        all.add(s.stem, inside);
        let [_, _, blossoms] = flowers(
            26,
            size.y * 0.98,
            size.x * 0.48,
            0.045,
            seed + 95 + i as u32,
        );
        all.add(petal, blossoms);
        bushes.push(site.kit.model(all)?);
    }
    let places = [
        (-7.7, 3.8, 0),
        (-7.6, 2.6, 1),
        (-7.8, 1.5, 2),
        (-7.6, 0.6, 0),
        (7.25, 4.4, 1),
        (7.3, 3.4, 0),
        (7.25, 0.4, 2),
        (7.25, -0.6, 1),
        (-6.3, -1.0, 0),
        (-5.1, -0.85, 2),
        (-4.1, -0.95, 1),
        (-3.3, -1.1, 0),
        (3.4, -1.0, 1),
        (4.3, -0.9, 0),
        (5.3, -0.9, 2),
        (6.2, -1.0, 0),
        (-2.95, -5.9, 2),
        (0.6, -5.95, 2),
        (1.5, -5.9, 0),
        (2.4, -5.95, 1),
        (-9.1, 6.3, 1),
        (-9.2, 7.6, 0),
        (-9.1, 8.9, 2),
        (-9.25, 10.4, 1),
        (8.2, 6.6, 0),
        (8.15, 8.0, 2),
        (8.2, 9.5, 1),
        (8.2, 11.0, 0),
    ];
    for (x, z, kind) in places {
        let size = dice.within(0.85, 1.2);
        site.kit.put(
            &bushes[kind],
            turned(x, LAWN - 0.03, z, dice.unit() * 360.0)
                * Affine3A::from_scale(Vec3::splat(size)),
        );
    }
    // Ivy up the west side, and roses at the terrace.
    plant(
        site,
        s.bark,
        s.leaves,
        ivy(Vec2::new(2.6, 5.2), 9, 5_400, seed ^ 84),
        turned(-6.85, LAWN, 3.9, -90.0),
    )?;
    plant(
        site,
        s.bark,
        s.bright_leaves,
        ivy(Vec2::new(0.95, 4.7), 5, 2_100, seed ^ 85),
        at(6.35, TERRACE, 5.35),
    )?;
    plant(
        site,
        s.bark,
        s.leaves,
        ivy(Vec2::new(1.7, 5.4), 7, 3_900, seed ^ 86),
        turned(1.9, LAWN, -5.35, 180.0),
    )?;
    // Grass where one comes close to it.
    let mut patches = vec![];
    for i in 0..3 {
        let mut all = Assembly::new();
        all.add(s.blades, grass(1_500, 0.065, seed + 30 + i));
        patches.push(site.kit.model(all)?);
    }
    let mut squares = vec![];
    for z in 12..21 {
        squares.extend((-11..12).map(|x| Vec2::new(x as f32 + 0.5, z as f32 + 0.5)));
    }
    // On both sides of the way to the front door.
    for z in 0..8 {
        let z = -7.1 - z as f32;
        squares.extend((0..11).map(|x| Vec2::new(0.59 + x as f32, z)));
        squares.extend((0..10).map(|x| Vec2::new(-2.99 - x as f32, z)));
    }
    for p in squares {
        if p.y > 0.0 && p.distance(Vec2::new(0.5, 12.5)) > 13.5 {
            continue;
        }
        let place = on_lawn(p.x, p.y, 90.0 * dice.below(4) as f32);
        site.kit.put(
            &patches[dice.below(3)],
            place * Affine3A::from_scale(Vec3::new(1.0, dice.within(0.8, 1.15), 1.0)),
        );
    }
    let leaves = fallen(110, 4.0, 0.075, seed ^ 87);
    site.kit.set(s.leaves, leaves, at(4.5, TERRACE, 9.6))?;
    Ok(())
}

/// What stands on the terrace.
fn outdoors(site: &mut Site, s: &Skins, dice: &mut Dice, seed: u32) -> Result<(), LightError> {
    let y = TERRACE;
    // A table with four chairs of iron.
    let (x, z) = (4.6, 7.6);
    site.kit
        .build(round_table(0.55, 0.73, s.marble, s.iron), at(x, y, z))?;
    site.solid(
        Vec3::new(x - 0.45, y, z - 0.45),
        Vec3::new(x + 0.45, y + 0.73, z + 0.45),
    );
    let model = site.kit.model(garden_chair(s))?;
    for (i, turn) in [20.0_f32, 115.0, 205.0, 290.0].into_iter().enumerate() {
        let (sin, cos) = libm::sincosf(turn.to_radians());
        let far = 0.78 + 0.05 * i as f32;
        site.kit.put(
            &model,
            turned(
                x + sin * far,
                y,
                z + cos * far,
                turn + 180.0 + dice.about(9.0),
            ),
        );
    }
    let top = y + 0.73;
    site.kit.set(
        s.glass,
        bottle().placed(Affine3A::from_scale(Vec3::new(1.15, 0.8, 1.15))),
        on(x + 0.05, top, z - 0.10, 0.0),
    )?;
    for (dx, dz) in [(-0.17, 0.09), (0.21, 0.13), (-0.04, 0.25)] {
        site.kit
            .set(s.glass, tumbler(), on(x + dx, top, z + dz, 0.0))?;
    }
    site.kit
        .set(s.cream, bowl(0.12, 0.07), on(x - 0.21, top, z - 0.18, 0.0))?;
    for (dx, dz) in [(-0.035, 0.0), (0.035, 0.03), (0.01, -0.04)] {
        site.kit.set(
            s.lemon,
            lemon(),
            on(x - 0.21 + dx, top + 0.017, z - 0.18 + dz, 600.0 * dx),
        )?;
    }
    // Lanterns with candles at the pool.
    for (i, (x, z)) in [(-6.95, 6.6), (1.85, 11.4), (-6.95, 11.35)]
        .into_iter()
        .enumerate()
    {
        let mut body = Assembly::new();
        let (w, h) = (0.105, 0.30);
        body.add(
            s.iron,
            rounded(Vec3::new(2.0 * w + 0.03, 0.018, 2.0 * w + 0.03), 0.004).at(0.0, 0.009, 0.0),
        );
        body.add(
            s.iron,
            rounded(Vec3::new(2.0 * w + 0.03, 0.014, 2.0 * w + 0.03), 0.004).at(0.0, h, 0.0),
        );
        for i in 0..4 {
            let turn = Affine3A::from_rotation_y(i as f32 * std::f32::consts::FRAC_PI_2);
            body.add(
                s.iron,
                rounded(Vec3::new(0.012, h - 0.01, 0.012), 0.002)
                    .at(w, h / 2.0 + 0.005, w)
                    .placed(turn),
            );
            body.add(
                s.pane,
                Mesh::wall(Vec2::new(2.0 * w - 0.004, h - 0.02), 1.0)
                    .at(0.0, h / 2.0 + 0.005, w)
                    .placed(turn),
            );
        }
        let cap = [
            [0.0, h + 0.006],
            [0.115, h + 0.006],
            [0.06, h + 0.06],
            [0.055, h + 0.085],
            [0.0, h + 0.09],
        ]
        .map(Vec2::from);
        body.add(s.iron, lathe(&cap, 24, 0.4));
        body.add(
            s.iron,
            ring(0.035, 0.0035, 20, 8).placed(
                at(0.0, h + 0.12, 0.0) * Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2),
            ),
        );
        let candle_ = candle(0.12, 0.032, s.wax, s.iron, seed + 20 + i as u32);
        body.include(candle_.body, at(0.0, 0.0182, 0.0));
        let lights = candle_
            .lights
            .iter()
            .map(|light| at(0.0, 0.0182, 0.0) * *light)
            .collect();
        site.lamp(
            &format!("lantern {}", i + 1),
            Lamp { body, lights },
            (flame(), Bands::of_heat(1_850.0), 12.0),
            on(x, y, z, 15.0 * i as f32),
        )?;
    }
    // Two lamps on the wall, and a string of small bulbs from the house to two poles.
    for (i, (x, y)) in [(-4.175, 2.50), (0.78, 1.90)].into_iter().enumerate() {
        site.lamp(
            &format!("terrace lamp {}", i + 1),
            sconce(s.iron, s.milk),
            (globe(0.026), Bands::of_heat(2_700.0), 500.0),
            at(x, y, 5.35),
        )?;
    }
    let poles = [Vec3::new(2.9, 2.55, 9.9), Vec3::new(7.0, 2.55, 9.9)];
    let hooks = [Vec3::new(2.2, 2.90, 5.40), Vec3::new(6.55, 2.90, 5.40)];
    let mut wires = Assembly::new();
    for pole in poles {
        wires.add(
            s.iron,
            tube(&[Vec3::new(pole.x, y, pole.z), pole], |_| 0.018, 12),
        );
        wires.add(
            s.lime,
            lathe(
                &[
                    [0.0, 0.0],
                    [0.17, 0.0],
                    [0.17, 0.10],
                    [0.15, 0.12],
                    [0.0, 0.12],
                ]
                .map(Vec2::from),
                28,
                0.5,
            )
            .at(pole.x, y, pole.z),
        );
        site.solid(
            Vec3::new(pole.x - 0.15, y, pole.z - 0.15),
            Vec3::new(pole.x + 0.15, y + 2.6, pole.z + 0.15),
        );
    }
    for hook in hooks {
        // An eye of iron holds the cable away from the wall.
        let wall = Vec3::new(hook.x, hook.y, 5.34);
        wires.add(s.iron, tube(&[wall, hook], |_| 0.004, 8));
        wires.add(
            s.iron,
            ring(0.012, 0.003, 16, 8).placed(at(hook.x, hook.y, hook.z + 0.012)),
        );
        wires.add(
            s.iron,
            rounded(Vec3::new(0.05, 0.05, 0.02), 0.004).at(hook.x, hook.y, 5.35),
        );
    }
    let mut lights = vec![];
    for (from, to) in [
        (hooks[0], poles[0]),
        (poles[0], poles[1]),
        (poles[1], hooks[1]),
    ] {
        let long = from.distance(to);
        let line = |t: f32| from.lerp(to, t) - Vec3::Y * (0.34 * 4.0 * t * (1.0 - t));
        let path: Vec<Vec3> = (0..=24).map(|i| line(i as f32 / 24.0)).collect();
        wires.add(s.iron, tube(&path, |_| 0.0028, 5));
        let count = (long / 0.52) as i32;
        for i in 0..count {
            let p = line((i as f32 + 0.5) / count as f32);
            wires.add(
                s.iron,
                lathe(
                    &[
                        [0.0, -0.036],
                        [0.013, -0.036],
                        [0.013, -0.006],
                        [0.006, 0.002],
                        [0.0, 0.002],
                    ]
                    .map(Vec2::from),
                    12,
                    0.5,
                )
                .at(p.x, p.y, p.z),
            );
            lights.push(at(p.x, p.y - 0.056, p.z));
        }
    }
    let ball = globe(0.021);
    let area = ball.area() * lights.len() as f32;
    let lumens = 30.0 * lights.len() as f32;
    site.kit.build(wires, Affine3A::IDENTITY)?;
    site.glow(
        "string of bulbs",
        (ball, lights, area),
        (Bands::of_heat(2_400.0), lumens),
        Affine3A::IDENTITY,
        Vec3::new(4.9, 2.5, 8.5),
    )?;
    // Large pots with plants, and two beds to lie on.
    for (i, (x, z, r)) in [
        (-7.9, 5.95, 0.24),
        (1.95, 5.80, 0.21),
        (6.9, 6.1, 0.24),
        (-7.9, 11.4, 0.22),
    ]
    .into_iter()
    .enumerate()
    {
        site.kit
            .build(flowerpot(r, r * 1.75, s.terracotta, s.earth), at(x, y, z))?;
        let kind = [Pot::Palm, Pot::Sword, Pot::Palm, Pot::Fern][i];
        plant(
            site,
            s.stem,
            if i % 2 == 0 {
                s.bright_leaves
            } else {
                s.leaves
            },
            potted(kind, seed + 60 + i as u32),
            at(x, y + r * 1.75 * 0.93, z),
        )?;
        site.solid(Vec3::new(x - r, y, z - r), Vec3::new(x + r, y + 0.7, z + r));
    }
    for (i, x) in [-4.8, -3.4].into_iter().enumerate() {
        site.kit
            .build(lounger(s), turned(x, y, 11.25, 178.0 + 6.0 * i as f32))?;
        site.solid(
            Vec3::new(x - 0.33, y, 11.0),
            Vec3::new(x + 0.33, y + 0.35, 11.9),
        );
    }
    site.loose(
        "ball",
        one(s.apple, {
            let mut line = bow(0.11, -90.0, 90.0, 20);
            line[0].x = 0.0;
            line[20].x = 0.0;
            lathe(&line, 40, 1.0).at(0.0, 0.11, 0.0)
        }),
        on(2.55, y, 7.9, 0.0),
        0.4,
        Vec3::splat(0.22),
    )?;
    // The lamp at the front door.
    site.lamp(
        "front lamp",
        sconce(s.iron, s.milk),
        (globe(0.026), Bands::of_heat(2_700.0), 500.0),
        turned(-0.30, 1.9, -5.35, 180.0),
    )?;
    Ok(())
}

/// A chair of iron with a seat of slats.
fn garden_chair(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    for side in [-1.0_f32, 1.0] {
        let x = side * 0.20;
        let back = curve(
            &[
                Vec3::new(x, 0.0, -0.24),
                Vec3::new(x, 0.30, -0.17),
                Vec3::new(x, 0.46, -0.16),
                Vec3::new(x, 0.70, -0.20),
                Vec3::new(x * 0.92, 0.86, -0.25),
                Vec3::new(x * 0.5, 0.925, -0.27),
                Vec3::new(0.0, 0.94, -0.275),
            ],
            5,
        );
        all.add(s.iron, tube(&back, |_| 0.0085, 10));
        let front = curve(
            &[
                Vec3::new(x * 1.08, 0.0, 0.23),
                Vec3::new(x, 0.25, 0.18),
                Vec3::new(x, 0.43, 0.17),
                Vec3::new(x, 0.447, 0.10),
                Vec3::new(x, 0.447, -0.155),
            ],
            5,
        );
        all.add(s.iron, tube(&front, |_| 0.0085, 10));
        let brace = [Vec3::new(x, 0.20, 0.188), Vec3::new(x, 0.20, -0.195)];
        all.add(s.iron, tube(&brace, |_| 0.006, 8));
    }
    for i in 0..7 {
        let z = -0.135 + 0.053 * i as f32;
        all.add(
            s.oak,
            rounded(Vec3::new(0.415, 0.016, 0.043), 0.004)
                .shifted(Vec2::new(i as f32 * 0.4, 0.15 * i as f32))
                .at(0.0, 0.464, z),
        );
    }
    // Bows in the back.
    for (r, y) in [(0.10, 0.60), (0.065, 0.76)] {
        let round: Vec<Vec3> = (0..=24)
            .map(|i| {
                let (sin, cos) = libm::sincosf(i as f32 / 24.0 * std::f32::consts::TAU * 0.999);
                Vec3::new(
                    r * cos,
                    y + r * 0.9 * sin,
                    -0.195 - (y + r * 0.9 * sin - 0.60) * 0.17,
                )
            })
            .collect();
        all.add(s.iron, tube(&round, |_| 0.0055, 8));
    }
    all.add(
        s.iron,
        tube(
            &[Vec3::new(-0.2, 0.52, -0.163), Vec3::new(0.2, 0.52, -0.163)],
            |_| 0.006,
            8,
        ),
    );
    all.add(
        s.iron,
        tube(
            &[Vec3::new(0.0, 0.52, -0.163), Vec3::new(0.0, 0.93, -0.27)],
            |_| 0.0055,
            8,
        ),
    );
    all
}

/// A bed for the Sun, 1.9 m long along `z`, with its head at `-z`.
fn lounger(s: &Skins) -> Assembly {
    let mut all = Assembly::new();
    for side in [-1.0, 1.0] {
        let x = side * 0.32;
        all.add(
            s.oak,
            rounded(Vec3::new(1.9, 0.07, 0.035), 0.005)
                .turned_by(90.0)
                .at(x, 0.27, 0.0),
        );
        for z in [-0.75, 0.75] {
            all.add(
                s.oak,
                rounded(Vec3::new(0.045, 0.245, 0.06), 0.005).at(x * 0.93, 0.1235, z),
            );
        }
    }
    for i in 0..15 {
        all.add(
            s.oak,
            rounded(Vec3::new(0.606, 0.018, 0.062), 0.003)
                .shifted(Vec2::new(i as f32 * 0.3, i as f32 * 0.15))
                .at(0.0, 0.295, -0.28 + 0.083 * i as f32),
        );
    }
    let lean = |mesh: Mesh| mesh.placed(leaning(Vec3::new(0.0, 0.30, -0.33), 0.0, 32.0));
    for i in 0..7 {
        all.add(
            s.oak,
            lean(rounded(Vec3::new(0.600, 0.018, 0.062), 0.003).at(
                0.0,
                0.0,
                -0.04 - 0.083 * i as f32,
            )),
        );
    }
    all.add(
        s.linen,
        soft(Vec3::new(0.60, 0.07, 1.22), 0.025, 0.014, 5).at(0.0, 0.340, 0.30),
    );
    all.add(
        s.linen,
        lean(soft(Vec3::new(0.60, 0.07, 0.66), 0.025, 0.014, 6).at(0.0, 0.045, -0.31)),
    );
    all.add(
        s.terry,
        folded(Vec3::new(0.34, 0.07, 0.26), 3).at(0.05, 0.3895, 0.55),
    );
    all
}
