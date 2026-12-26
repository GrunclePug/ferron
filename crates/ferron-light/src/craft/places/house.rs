//! A house on a hill in the south, with a pool.
//!
//! `x` goes to the east, `z` to the south, and the floor of its lower storey is at `y = 0`. It has a
//! living room and a kitchen in the south, a hall with stairs in the north, and above them a study and
//! a bathroom.

mod downstairs;
mod garden;
mod shell;
mod upstairs;

use downstairs::{hall, kitchen, living};
use garden::garden;
use shell::{Shell, stairs_and_gallery};
use upstairs::{bath, study};

use glam::{Affine3A, Vec2, Vec3};

use super::building::{
    Extras, Gap, Laid, OpeningSkins, Room, Side, inner_door, laid, opening, threshold, window,
};
use super::{EYES, Kind, Place, Site, Slope, Water, clear_sky, leaning, moonlit_sky, skins};
use crate::craft::*;
use crate::{Bands, Eye, LightError, Matter, Mesh, Metal, Thing};

/// When one visits the [`house`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hour {
    /// The Sun shines into the rooms in the south.
    Day,
    /// The Sun is just above the hills in the west.
    Evening,
    /// Only the Moon and the lamps.
    Night,
}

/// Height of the upper floor.
const UP: f32 = 3.15;
/// The living room.
const LIVING: Room = Room {
    low: Vec3::new(-6.5, 0.0, 0.0),
    high: Vec3::new(0.9, 2.8, 5.0),
    walls: [0.075, 0.075, 0.12, 0.12],
};
const KITCHEN: Room = Room {
    low: Vec3::new(1.05, 0.0, 0.0),
    high: Vec3::new(6.5, 2.8, 5.0),
    walls: [0.075, 0.12, 0.12, 0.075],
};
const HALL: Room = Room {
    low: Vec3::new(-2.4, 0.0, -5.0),
    high: Vec3::new(2.4, 5.75, -0.15),
    walls: [0.12, 0.12, 0.075, 0.12],
};
const STUDY: Room = Room {
    low: Vec3::new(-6.5, UP, 0.0),
    high: Vec3::new(-0.1, 5.75, 5.0),
    walls: [0.075, 0.075, 0.12, 0.12],
};
const BATHROOM: Room = Room {
    low: Vec3::new(0.05, UP, 0.0),
    high: Vec3::new(6.5, 5.75, 5.0),
    walls: [0.075, 0.12, 0.12, 0.075],
};
/// How far the outer walls go from the rooms.
const WALL: f32 = 0.35;
/// The water in the pool, between two corners.
const POOL: [Vec3; 2] = [Vec3::new(-6.4, -1.55, 7.3), Vec3::new(1.2, -0.17, 10.7)];
/// The upper side of the terrace, and of the lawn.
const TERRACE: f32 = -0.05;
const LAWN: f32 = -0.12;

/// Doors and windows of each room. Those between two rooms are in both.
struct Gaps {
    living: Vec<Gap>,
    kitchen: Vec<Gap>,
    hall: Vec<Gap>,
    study: Vec<Gap>,
    bath: Vec<Gap>,
}

fn gaps() -> Gaps {
    use Side::{East, North, South, West};
    let up = UP;
    Gaps {
        living: vec![
            Gap::new(South, -5.3, 0.0, 1.1, 2.3),
            Gap::new(South, -3.05, 0.0, 1.1, 2.3),
            Gap::new(South, -0.8, 0.0, 1.1, 2.3),
            Gap::new(North, -5.3, 0.9, 1.0, 1.4),
            Gap::new(North, -1.5, 0.0, 0.92, 2.10),
            Gap::new(East, 3.2, 0.0, 1.7, 2.3),
        ],
        kitchen: vec![
            Gap::new(South, 2.55, 0.95, 1.3, 1.35),
            Gap::new(South, 5.2, 0.0, 1.2, 2.3),
            Gap::new(East, 1.92, 1.12, 1.3, 1.18),
            Gap::new(North, 1.75, 0.0, 0.92, 2.10),
            Gap::new(West, 3.2, 0.0, 1.7, 2.3),
        ],
        hall: vec![
            Gap::new(South, -1.5, 0.0, 0.92, 2.10),
            Gap::new(South, 1.75, 0.0, 0.92, 2.10),
            Gap::new(South, -1.5, up, 0.92, 2.10),
            Gap::new(South, 1.75, up, 0.92, 2.10),
            Gap::new(North, -1.2, 0.0, 1.1, 2.25),
            Gap::new(North, 1.35, 2.55, 1.2, 2.1),
            Gap::new(West, -3.2, 0.9, 1.0, 1.4),
        ],
        study: vec![
            Gap::new(South, -5.3, 0.85, 1.1, 1.4),
            Gap::new(South, -3.05, 0.85, 1.1, 1.4),
            Gap::new(South, -0.8, 0.85, 1.1, 1.4),
            Gap::new(North, -1.5, 0.0, 0.92, 2.10),
        ],
        bath: vec![
            Gap::new(South, 2.55, 0.85, 1.2, 1.4),
            Gap::new(South, 5.2, 0.85, 1.2, 1.4),
            Gap::new(East, 2.6, 0.85, 1.0, 1.4),
            Gap::new(North, 1.75, 0.0, 0.92, 2.10),
        ],
    }
}

/// Everything that things are made of.
struct Skins {
    white: Skin,
    warm: Skin,
    sage: Skin,
    blue: Skin,
    red: Skin,
    render: Skin,
    oak: Skin,
    old_oak: Skin,
    walnut: Skin,
    trim: Skin,
    slab: Skin,
    lime: Skin,
    marble: Skin,
    dark_marble: Skin,
    metro: Skin,
    stars: Skin,
    mosaic: Skin,
    roof: Skin,
    brick: Skin,
    rug: Skin,
    small_rug: Skin,
    linen: Skin,
    wool: Skin,
    ochre: Skin,
    gauze: Skin,
    shade: Skin,
    terry: Skin,
    leather: Skin,
    green_leather: Skin,
    brass: Skin,
    copper: Skin,
    steel: Skin,
    cream: Skin,
    green: Skin,
    shutter: Skin,
    paper: Skin,
    washi: Skin,
    books: Skin,
    print: Skin,
    letter: Skin,
    leaves: Skin,
    bright_leaves: Skin,
    needles: Skin,
    blades: Skin,
    bark: Skin,
    earth: Skin,
    lawn: Skin,
    gravel: Skin,
    rose: Skin,
    lilac: Skin,
    sea: Skin,
    hills: Skin,
    lake: Skin,
    shapes: Skin,
    flowers: Skin,
    pane: Skin,
    glass: Skin,
    olive: Skin,
    water: Skin,
    wine: Skin,
    clay: Skin,
    heavy_glass: Skin,
    earth_map: Skin,
    meadow: Skin,
    wood: Skin,
    haze: Skin,
    enamel: Skin,
    terracotta: Skin,
    iron: Skin,
    black: Skin,
    ivory: Skin,
    silver: Skin,
    wax: Skin,
    milk: Skin,
    apple: Skin,
    lemon: Skin,
    stem: Skin,
}

fn all_skins(kit: &mut Kit, seed: u32) -> Result<Skins, LightError> {
    let s = move |i: u32| seed.wrapping_mul(0x9e37).wrapping_add(i);
    let tile = |size: [f32; 2], colours: Vec<[u8; 3]>, shifted, rough, uneven, reflects| Tiles {
        size: Vec2::from(size),
        colours,
        pattern: None,
        grout: [196, 192, 182],
        shifted,
        rough,
        uneven,
        reflects,
    };
    let metro = tile([0.15, 0.075], vec![[236, 234, 226]], true, 0.09, 0.5, 0.72);
    let mosaic = tile(
        [0.03, 0.03],
        vec![
            [70, 142, 156],
            [92, 164, 172],
            [120, 186, 188],
            [58, 124, 146],
            [150, 204, 200],
        ],
        false,
        0.12,
        0.6,
        0.36,
    );
    let star = Tiles {
        pattern: Some(star_pattern),
        ..tile(
            [0.2, 0.2],
            vec![[226, 222, 210], [58, 78, 100], [150, 162, 168]],
            false,
            0.4,
            0.35,
            0.42,
        )
    };
    let dark_rug = Rug {
        size: Vec2::new(3.3, 2.4),
        colours: [
            [122, 34, 34],
            [30, 38, 62],
            [216, 200, 168],
            [178, 104, 60],
            [96, 118, 124],
        ],
        reflects: 0.1,
    };
    let runner = Rug {
        size: Vec2::new(1.2, 2.6),
        colours: [
            [44, 62, 84],
            [96, 40, 36],
            [214, 200, 170],
            [170, 120, 70],
            [110, 128, 120],
        ],
        reflects: 0.11,
    };
    let [
        white,
        warm,
        sage,
        blue,
        red,
        render,
        oak,
        old_oak,
        walnut,
        trim,
        slab,
        lime,
        marble,
        dark_marble,
        metro,
        stars,
        mosaic,
        roof,
        brick,
        rug,
        small_rug,
    ] = skins(
        kit,
        [
            Box::new(move || plaster(s(1), [240, 238, 232], 0.80, 1024)),
            Box::new(move || plaster(s(2), [236, 230, 218], 0.68, 1024)),
            Box::new(move || plaster(s(3), [186, 194, 172], 0.45, 1024)),
            Box::new(move || plaster(s(4), [70, 92, 104], 0.12, 1024)),
            Box::new(move || plaster(s(5), [232, 228, 218], 0.66, 1024)),
            Box::new(move || plaster(s(6), [230, 208, 172], 0.55, 2048)),
            Box::new(move || boards(s(7), Wood::Oak, 2048)),
            Box::new(move || boards(s(8), Wood::OldOak, 2048)),
            Box::new(move || boards(s(9), Wood::Walnut, 2048)),
            Box::new(move || boards(s(10), Wood::White, 1024)),
            Box::new(move || stone(s(11), Stone::Sand, 2048)),
            Box::new(move || stone(s(12), Stone::Lime, 1024)),
            Box::new(move || marble(s(13), Marble::White, 2048)),
            Box::new(move || marble(s(14), Marble::Black, 1024)),
            Box::new(move || tiles(s(15), &metro, 1024)),
            Box::new(move || tiles(s(16), &star, 1024)),
            Box::new(move || tiles(s(17), &mosaic, 1024)),
            Box::new(move || roof(s(18), [168, 106, 80], 1024)),
            Box::new(move || bricks(s(19), [120, 84, 70], 0.11, 1024)),
            Box::new(move || rug(s(20), &dark_rug, 2048)),
            Box::new(move || rug(s(21), &runner, 1024)),
        ],
    )?;
    let [
        linen,
        wool,
        ochre,
        gauze,
        shade,
        terry,
        leather_,
        green_leather,
        brass,
        copper,
        steel,
        cream,
        green,
        shutter,
    ] = skins(
        kit,
        [
            Box::new(move || {
                cloth(
                    s(30),
                    [[178, 170, 154], [198, 190, 174]],
                    0.0012,
                    0.42,
                    0.0,
                    1024,
                )
            }),
            Box::new(move || cloth(s(31), [[56, 74, 92], [74, 90, 106]], 0.0022, 0.09, 0.0, 512)),
            Box::new(move || {
                cloth(
                    s(32),
                    [[186, 136, 62], [168, 120, 58]],
                    0.0018,
                    0.24,
                    0.0,
                    512,
                )
            }),
            Box::new(move || {
                cloth(
                    s(33),
                    [[238, 234, 224], [242, 238, 230]],
                    0.0009,
                    0.45,
                    0.38,
                    1024,
                )
            }),
            Box::new(move || {
                cloth(
                    s(34),
                    [[222, 206, 172], [228, 214, 184]],
                    0.0011,
                    0.45,
                    0.32,
                    512,
                )
            }),
            Box::new(move || {
                cloth(
                    s(35),
                    [[228, 226, 220], [236, 234, 228]],
                    0.0030,
                    0.68,
                    0.0,
                    512,
                )
            }),
            Box::new(move || leather(s(36), [94, 62, 44], 0.08, 1024)),
            Box::new(move || leather(s(37), [40, 66, 54], 0.05, 512)),
            Box::new(move || polished(s(38), Metal::Gold, 0.14, 512)),
            Box::new(move || hammered(s(39), Metal::Copper, 0.16, 1024)),
            Box::new(move || brushed(s(40), Metal::Aluminium, 0.26, 512)),
            Box::new(move || enamel(s(41), [232, 224, 202], 0.66, 0.16, 0.0, 512)),
            Box::new(move || enamel(s(42), [62, 88, 80], 0.09, 0.3, 0.03, 1024)),
            Box::new(move || enamel(s(43), [74, 106, 110], 0.13, 0.4, 0.12, 1024)),
        ],
    )?;
    let [
        paper_,
        washi,
        books_,
        print,
        letter,
        leaves,
        bright_leaves,
        needles,
        blades,
        bark_,
        earth_,
        lawn_,
        gravel_,
        rose,
        lilac,
    ] = skins(
        kit,
        [
            Box::new(move || paper(s(50), [236, 226, 202], 0.62, 0.0, 512)),
            Box::new(move || paper(s(51), [250, 245, 234], 0.58, 0.33, 512)),
            Box::new(move || books(s(52), 2048)),
            Box::new(move || writing(s(53), true, 1024)),
            Box::new(move || writing(s(54), false, 1024)),
            Box::new(move || foliage(s(55), [[104, 128, 56], [62, 90, 44], [150, 128, 62]], 1024)),
            Box::new(move || foliage(s(56), [[132, 150, 70], [84, 114, 50], [170, 146, 70]], 1024)),
            Box::new(move || foliage(s(57), [[70, 92, 52], [44, 68, 40], [96, 84, 52]], 512)),
            Box::new(move || foliage(s(58), [[122, 142, 62], [84, 112, 46], [172, 156, 92]], 512)),
            Box::new(move || bark(s(59), 1024)),
            Box::new(move || earth(s(60), 1024)),
            Box::new(move || lawn(s(61), 1024)),
            Box::new(move || gravel(s(62), 1024)),
            Box::new(move || petals(s(63), [[222, 140, 140], [176, 60, 74]], 0.24, 512)),
            Box::new(move || petals(s(64), [[158, 136, 186], [112, 88, 150]], 0.2, 512)),
        ],
    )?;
    let [sea, hills, lake, shapes, flowers_, earth_map] = skins(
        kit,
        [
            Box::new(move || painting(s(70), Scene::Sea, Vec2::new(1.3, 0.85), 1024)),
            Box::new(move || painting(s(71), Scene::Hills, Vec2::new(0.9, 0.62), 1024)),
            Box::new(move || painting(s(72), Scene::Lake, Vec2::new(0.7, 0.5), 1024)),
            Box::new(move || painting(s(73), Scene::Shapes, Vec2::new(0.8, 1.0), 1024)),
            Box::new(move || painting(s(74), Scene::Flowers, Vec2::new(0.55, 0.7), 1024)),
            Box::new(move || globe_map(s(75), 0.15, 2048)),
        ],
    )?;
    let srgb = Bands::of_srgb;
    let mut paint = |colour: [u8; 3], rough: f32| kit.plain(Matter::glossy(srgb(colour), rough));
    let clay = paint([230, 229, 224], 0.06);
    let enamel_ = paint([236, 236, 232], 0.10);
    let iron = paint([40, 40, 42], 0.38);
    let black = paint([14, 14, 15], 0.05);
    let ivory = paint([232, 226, 206], 0.15);
    let wax = paint([236, 224, 196], 0.35);
    let apple_ = paint([150, 34, 26], 0.22);
    let lemon_ = paint([226, 184, 58], 0.38);
    let stem = paint([74, 92, 44], 0.5);
    Ok(Skins {
        terracotta: kit.plain(Matter {
            grain: 0.5,
            ..Matter::matte(srgb([184, 116, 84]))
        }),
        silver: kit.plain(Matter::metal(Metal::Silver, 0.0)),
        milk: kit.plain(Matter {
            thin: true,
            through: Bands([0.55; 4]),
            ..Matter::glossy(Bands([0.35; 4]), 0.25)
        }),
        pane: kit.plain(Matter {
            thin: true,
            ..Matter::glass()
        }),
        glass: kit.plain(Matter::glass()),
        heavy_glass: kit.plain(Matter {
            bend: 1.728,
            abbe: 28.4,
            ..Matter::glass()
        }),
        earth_map,
        meadow: kit.plain(Matter {
            grain: 1.0,
            ..Matter::matte(srgb([112, 118, 72]))
        }),
        wood: kit.plain(Matter {
            grain: 1.0,
            ..Matter::matte(srgb([72, 88, 62]))
        }),
        haze: kit.plain(Matter {
            grain: 1.0,
            ..Matter::matte(srgb([118, 134, 148]))
        }),
        olive: kit.plain(Matter {
            deep: Bands([320.0, 70.0, 90.0, 170.0]),
            ..Matter::glass()
        }),
        water: kit.plain(Matter::water()),
        wine: kit.plain(Matter {
            deep: Bands([800.0, 900.0, 260.0, 45.0]),
            ..Matter::water()
        }),
        white,
        warm,
        sage,
        blue,
        red,
        render,
        oak,
        old_oak,
        walnut,
        trim,
        slab,
        lime,
        marble,
        dark_marble,
        metro,
        stars,
        mosaic,
        roof,
        brick,
        rug,
        small_rug,
        linen,
        wool,
        ochre,
        gauze,
        shade,
        terry,
        leather: leather_,
        green_leather,
        brass,
        copper,
        steel,
        cream,
        green,
        shutter,
        paper: paper_,
        washi,
        books: books_,
        print,
        letter,
        leaves,
        bright_leaves,
        needles,
        blades,
        bark: bark_,
        earth: earth_,
        lawn: lawn_,
        gravel: gravel_,
        rose,
        lilac,
        sea,
        hills,
        lake,
        shapes,
        flowers: flowers_,
        clay,
        enamel: enamel_,
        iron,
        black,
        ivory,
        wax,
        apple: apple_,
        lemon: lemon_,
        stem,
    })
}

/// A house in the south with a pool, a terrace and a garden, by day, in the evening or at night. The
/// same `seed` always makes the same house.
///
/// # Errors
///
/// Returns an error if the world can't take one of its shapes or pictures, which would be a bug.
pub fn house(hour: Hour, seed: u32) -> Result<Place, LightError> {
    let mut site = Site::default();
    let s = all_skins(&mut site.kit, seed)?;
    let gaps = gaps();
    let shell = Shell { s: &s, gaps: &gaps };
    shell.build(&mut site, seed)?;
    stairs_and_gallery(&mut site, &s)?;
    living(&mut site, &s, &gaps, seed)?;
    kitchen(&mut site, &s, &gaps, seed)?;
    hall(&mut site, &s, &gaps, seed)?;
    study(&mut site, &s, &gaps, seed)?;
    bath(&mut site, &s, &gaps, seed)?;
    garden(&mut site, &s, seed)?;
    let mut water = Water::new(POOL[0], POOL[1], 0.05, 0.032, seed);
    water.mesh = site.kit.world.add_mesh(water.shape(0.0))?;
    water.thing = site.kit.world.add_thing(Thing {
        mesh: water.mesh,
        matter: s.water.matter,
        place: Affine3A::IDENTITY,
    });
    let direction = |turn: f32, high: f32| {
        let (sin, cos) = libm::sincosf(turn.to_radians());
        let (up, flat) = libm::sincosf(high.to_radians());
        // From the south, turning to the west.
        Vec3::new(-sin * flat, up, cos * flat)
    };
    let (sky, white) = match hour {
        Hour::Day => (clear_sky(direction(14.0, 36.0), 0.32, 1024, seed), 5_000.0),
        Hour::Evening => (clear_sky(direction(48.0, 7.0), 0.42, 1024, seed), 900.0),
        Hour::Night => (moonlit_sky(direction(-28.0, 38.0), 0.04, 512, seed), 45.0),
    };
    site.kit.world.set_sky(sky);
    let start = Eye {
        fov: 1.05,
        ..Eye::towards(Vec3::new(0.62, EYES, 2.3), Vec3::new(-4.6, 1.1, 2.9))
    };
    let mut amounts = vec![
        ("living room door", 1.0),
        ("kitchen door", 0.95),
        ("study door", 0.9),
        ("bathroom door", 0.8),
    ];
    match hour {
        Hour::Day => amounts.extend([
            ("terrace window 2", 0.95),
            ("terrace window 1: shutters", 1.0),
            ("terrace window 2: shutters", 1.0),
            ("terrace window 3: shutters", 0.55),
            ("terrace window 1: curtains", 0.8),
            ("terrace window 2: curtains", 0.96),
            ("terrace window 2: shutters", 1.0),
            ("terrace window 3: curtains", 0.35),
            ("kitchen window: shutters", 1.0),
            ("kitchen garden door: shutters", 1.0),
            ("study window", 0.0),
            ("study window 1: shutters", 0.92),
            ("study window 2: shutters", 1.0),
            ("study window 3: shutters", 1.0),
            ("bathroom window 1: shutters", 1.0),
            ("bathroom window 2: shutters", 1.0),
            ("study window 1: blind", 0.0),
            ("fire", 0.0),
        ]),
        Hour::Evening => amounts.extend([
            ("terrace window 2", 0.95),
            ("terrace window 1: shutters", 1.0),
            ("terrace window 2: shutters", 1.0),
            ("terrace window 3: shutters", 1.0),
            ("terrace window 1: curtains", 0.9),
            ("terrace window 2: curtains", 0.96),
            ("terrace window 3: curtains", 0.8),
            ("kitchen window: shutters", 1.0),
            ("kitchen garden door: shutters", 1.0),
            ("study window 1: shutters", 1.0),
            ("study window 2: shutters", 1.0),
            ("study window 3: shutters", 1.0),
            ("bathroom window 1: shutters", 1.0),
            ("bathroom window 2: shutters", 1.0),
        ]),
        Hour::Night => amounts.extend([
            ("terrace window 2", 0.95),
            ("terrace window 1: shutters", 1.0),
            ("terrace window 2: shutters", 1.0),
            ("terrace window 3: shutters", 1.0),
            ("terrace window 1: curtains", 0.7),
            ("terrace window 2: curtains", 0.96),
            ("terrace window 3: curtains", 0.5),
            ("kitchen window: shutters", 1.0),
            ("kitchen garden door: shutters", 1.0),
            ("study window 1: shutters", 1.0),
            ("study window 2: shutters", 1.0),
            ("study window 3: shutters", 1.0),
            ("bathroom window 1: shutters", 1.0),
            ("bathroom window 2: shutters", 1.0),
        ]),
    }
    let mut place = site.finish(start, white, &amounts);
    // Between the light outside and the warmer light in the rooms, as for an eye that sees both.
    place.tint = Bands::of_heat(match hour {
        Hour::Day => 4_800.0,
        Hour::Evening => 4_600.0,
        Hour::Night => 2_850.0,
    });
    place.water = Some(water);
    place.views = views();
    Ok(place)
}

fn views() -> Vec<(&'static str, Eye)> {
    let eye = |at: [f32; 3], to: [f32; 3], fov: f32| Eye {
        fov,
        ..Eye::towards(Vec3::from(at), Vec3::from(to))
    };
    vec![
        ("living", eye([0.62, 1.6, 2.3], [-4.6, 1.1, 2.9], 1.05)),
        ("fireplace", eye([-2.0, 1.45, 4.0], [-6.3, 1.0, 1.9], 0.95)),
        ("ceiling", eye([-3.0, 1.5, 0.9], [-2.7, 2.5, 5.0], 1.1)),
        ("kitchen", eye([1.5, 1.6, 4.6], [5.6, 1.15, 0.6], 1.05)),
        ("glasses", eye([2.55, 1.18, 2.45], [3.7, 0.85, 3.4], 0.75)),
        ("stove", eye([3.0, 1.5, 2.2], [3.9, 1.2, 0.0], 0.95)),
        ("hall", eye([-1.9, 1.6, -0.6], [1.4, 2.0, -4.6], 1.15)),
        ("gallery", eye([-2.0, 4.75, -0.6], [1.0, 2.6, -4.2], 1.15)),
        ("study", eye([-0.6, 4.75, 0.7], [-4.2, 4.2, 3.9], 1.05)),
        ("prism", eye([-3.6, 4.55, 3.5], [-2.8, 3.95, 4.75], 0.8)),
        ("spectrum", eye([-3.0, 4.55, 3.6], [-1.6, 5.1, 0.3], 1.0)),
        ("bathroom", eye([0.62, 4.7, 1.0], [4.6, 3.9, 3.5], 1.05)),
        ("mirror", eye([2.3, 4.7, 3.2], [3.3, 4.4, 0.0], 0.95)),
        ("tub", eye([2.3, 4.55, 2.3], [4.9, 3.55, 3.7], 0.85)),
        ("terrace", eye([3.6, 1.6, 9.2], [-3.4, 1.4, 4.6], 1.05)),
        ("pool", eye([-6.3, 0.9, 11.6], [-1.0, 0.6, 5.5], 1.0)),
        ("garden", eye([5.5, 1.7, 15.5], [-2.0, 2.2, 4.0], 0.95)),
        ("front", eye([5.0, 1.7, -13.0], [-0.6, 2.4, -4.0], 0.95)),
    ]
}

/// Something that lies on something else.
fn on(x: f32, y: f32, z: f32, degrees: f32) -> Affine3A {
    turned(x, y + 0.0003, z, degrees)
}

fn one(skin: Skin, mesh: Mesh) -> Assembly {
    let mut all = Assembly::new();
    all.add(skin, mesh);
    all
}

fn plant(
    site: &mut Site,
    stem: Skin,
    leaf: Skin,
    (wood, leaves): (Mesh, Mesh),
    place: Affine3A,
) -> Result<(), LightError> {
    if !wood.faces.is_empty() {
        site.kit.set(stem, wood, place)?;
    }
    site.kit.set(leaf, leaves, place)?;
    Ok(())
}

/// Flowers in a vase.
fn bouquet(
    site: &mut Site,
    s: &Skins,
    place: Affine3A,
    count: u32,
    petal: Skin,
    seed: u32,
) -> Result<(), LightError> {
    site.kit.set(s.clay, vase(0.22), place)?;
    let [stems, leaves, blossoms] = flowers(count, 0.36, 0.15, 0.052, seed);
    let up = place * at(0.0, 0.03, 0.0);
    site.kit.set(s.stem, stems, up)?;
    site.kit.set(s.leaves, leaves, up)?;
    site.kit.set(petal, blossoms, up)?;
    Ok(())
}
