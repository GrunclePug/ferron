//! A house on a hill in the south, with a pool.
//!
//! `x` goes to the east, `z` to the south, and the floor of its lower storey is at `y = 0`. It has a
//! living room and a kitchen in the south, a hall with stairs in the north, and above them a study and
//! a bathroom.

use glam::{Affine3A, Quat, Vec2, Vec3};

use super::building::{
    Extras, Gap, Laid, OpeningSkins, Room, Side, inner_door, laid, opening, threshold, window,
};
use super::{EYES, Kind, Place, Site, Slope, Solid, Water, clear_sky, leaning, moonlit_sky, skins};
use crate::craft::noise::Dice;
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
const BATH: Room = Room {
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
            Gap::new(South, -5.0, 0.0, 1.4, 2.3),
            Gap::new(South, -2.85, 0.0, 1.4, 2.3),
            Gap::new(South, -0.75, 0.0, 1.4, 2.3),
            Gap::new(North, -5.3, 0.9, 1.0, 1.4),
            Gap::new(North, -1.5, 0.0, 0.92, 2.10),
            Gap::new(East, 3.2, 0.0, 1.7, 2.3),
        ],
        kitchen: vec![
            Gap::new(South, 2.7, 0.95, 1.5, 1.35),
            Gap::new(South, 5.1, 0.0, 1.4, 2.3),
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
            Gap::new(South, -5.0, 0.85, 1.2, 1.4),
            Gap::new(South, -2.85, 0.85, 1.2, 1.4),
            Gap::new(South, -0.95, 0.85, 1.2, 1.4),
            Gap::new(North, -1.5, 0.0, 0.92, 2.10),
        ],
        bath: vec![
            Gap::new(South, 2.7, 0.85, 1.2, 1.4),
            Gap::new(South, 5.1, 0.85, 1.2, 1.4),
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
            Box::new(move || plaster(s(2), [234, 224, 204], 0.66, 1024)),
            Box::new(move || plaster(s(3), [186, 194, 172], 0.45, 1024)),
            Box::new(move || plaster(s(4), [70, 92, 104], 0.12, 1024)),
            Box::new(move || plaster(s(5), [226, 216, 198], 0.60, 1024)),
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
                    0.42,
                    1024,
                )
            }),
            Box::new(move || {
                cloth(
                    s(34),
                    [[222, 206, 172], [228, 214, 184]],
                    0.0011,
                    0.45,
                    0.35,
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
            Box::new(move || paper(s(51), [250, 245, 234], 0.6, 0.35, 512)),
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
    let [sea, hills, lake, shapes, flowers_] = skins(
        kit,
        [
            Box::new(move || painting(s(70), Scene::Sea, Vec2::new(1.3, 0.85), 1024)),
            Box::new(move || painting(s(71), Scene::Hills, Vec2::new(0.9, 0.62), 1024)),
            Box::new(move || painting(s(72), Scene::Lake, Vec2::new(0.7, 0.5), 1024)),
            Box::new(move || painting(s(73), Scene::Shapes, Vec2::new(0.8, 1.0), 1024)),
            Box::new(move || painting(s(74), Scene::Flowers, Vec2::new(0.55, 0.7), 1024)),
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
    let mut water = Water::new(POOL[0], POOL[1], 0.05, 0.055, seed);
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
        ..Eye::towards(Vec3::new(0.35, EYES, 0.75), Vec3::new(-4.6, 1.15, 3.6))
    };
    let mut amounts = vec![
        ("living room door", 1.0),
        ("kitchen door", 0.95),
        ("study door", 0.9),
        ("bathroom door", 0.8),
    ];
    match hour {
        Hour::Day => amounts.extend([
            ("", 0.0),
            ("living room door", 1.0),
            ("kitchen door", 0.95),
            ("study door", 0.9),
            ("bathroom door", 0.8),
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
        ("living", eye([0.35, 1.6, 0.75], [-4.6, 1.15, 3.6], 1.05)),
        ("fireplace", eye([-1.9, 1.35, 4.4], [-6.3, 1.1, 2.0], 0.95)),
        ("ceiling", eye([-3.0, 1.5, 0.9], [-2.7, 2.5, 5.0], 1.1)),
        ("kitchen", eye([1.5, 1.6, 4.6], [5.6, 1.15, 0.6], 1.05)),
        ("glasses", eye([2.55, 1.18, 2.45], [3.7, 0.85, 3.4], 0.75)),
        ("stove", eye([3.0, 1.5, 2.2], [3.9, 1.2, 0.0], 0.95)),
        ("hall", eye([-1.9, 1.6, -0.6], [1.4, 2.0, -4.6], 1.15)),
        ("gallery", eye([-2.0, 4.75, -0.6], [1.0, 2.6, -4.2], 1.15)),
        ("study", eye([-0.6, 4.75, 0.7], [-4.2, 4.2, 3.9], 1.05)),
        ("prism", eye([-3.6, 4.55, 3.5], [-2.75, 3.95, 4.75], 0.8)),
        ("bathroom", eye([0.5, 4.7, 0.6], [4.6, 3.9, 3.4], 1.05)),
        ("mirror", eye([2.3, 4.7, 3.2], [3.3, 4.4, 0.0], 0.95)),
        ("tub", eye([2.3, 4.55, 2.3], [4.9, 3.55, 3.7], 0.85)),
        ("terrace", eye([3.6, 1.6, 9.2], [-3.4, 1.4, 4.6], 1.05)),
        ("pool", eye([-6.3, 0.9, 11.6], [-1.0, 0.6, 5.5], 1.0)),
        ("garden", eye([5.5, 1.7, 15.5], [-2.0, 2.2, 4.0], 0.95)),
        ("front", eye([5.0, 1.7, -13.0], [-0.6, 2.4, -4.0], 0.95)),
    ]
}

/// Walls, floors, ceilings, roofs, windows and doors.
struct Shell<'a> {
    s: &'a Skins,
    gaps: &'a Gaps,
}

impl Shell<'_> {
    fn build(&self, site: &mut Site, seed: u32) -> Result<(), LightError> {
        let s = self.s;
        let g = self.gaps;
        LIVING.build(site, s.warm, &g.living)?;
        KITCHEN.build(site, s.sage, &g.kitchen)?;
        HALL.build(site, s.red, &g.hall)?;
        STUDY.build(site, s.blue, &g.study)?;
        BATH.build(site, s.white, &g.bath)?;
        self.outside(site)?;
        self.slabs(site, seed)?;
        self.roofs(site)?;
        self.openings(site)
    }

    /// The outer layer of the outer walls.
    fn outside(&self, site: &mut Site) -> Result<(), LightError> {
        let g = self.gaps;
        let render = self.s.render;
        let (low, high) = (-0.5, 5.86);
        let layer = 0.23;
        // Middle, floor and size of each opening in the wall, as holes that begin at the lower corner.
        let holes = |list: &[(&[Gap], f32)], side: Side, from: f32| -> Vec<Hole> {
            list.iter()
                .flat_map(|(gaps, floor)| {
                    gaps.iter()
                        .filter(move |gap| gap.side == side)
                        .map(move |gap| {
                            Hole::flat(
                                gap.middle - gap.size.x / 2.0 - from,
                                gap.sill + floor - low,
                                gap.size.x,
                                gap.size.y,
                            )
                        })
                })
                .collect()
        };
        let tall = high - low;
        let (west, east) = (LIVING.low.x - WALL, KITCHEN.high.x + WALL);
        let south = LIVING.high.z + WALL;
        let main: [(&[Gap], f32); 4] = [
            (&g.living, 0.0),
            (&g.kitchen, 0.0),
            (&g.study, UP),
            (&g.bath, UP),
        ];
        // South.
        let mesh = pierced(
            Vec2::new(east - west, tall),
            layer,
            &holes(&main, Side::South, west),
        );
        site.kit
            .set(render, mesh, at(west, low, south - layer / 2.0))?;
        // West and east, between the walls in the south and north.
        let north = -0.075;
        let deep = south - layer - north;
        for (side, x) in [
            (Side::West, west + layer / 2.0),
            (Side::East, east - layer / 2.0),
        ] {
            let some: &[(&[Gap], f32)] = if side == Side::West {
                &[main[0], main[2]]
            } else {
                &[main[1], main[3]]
            };
            let mesh = pierced(Vec2::new(deep, tall), layer, &holes(some, side, north));
            site.kit.set(render, mesh, turned(x, low, north, -90.0))?;
        }
        // North, on both sides of the hall.
        let hall = HALL.high.x + WALL;
        let some: Vec<Gap> = g
            .living
            .iter()
            .copied()
            .filter(|gap| gap.middle < -hall)
            .collect();
        let mesh = pierced(
            Vec2::new(-hall - west, tall),
            layer,
            &holes(&[(&some, 0.0)], Side::North, west),
        );
        site.kit
            .set(render, mesh, at(west, low, north - layer / 2.0))?;
        let mesh = pierced(Vec2::new(east - hall, tall), layer, &[]);
        site.kit
            .set(render, mesh, at(hall, low, north - layer / 2.0))?;
        // The hall, which is a bit higher.
        let front = HALL.low.z - WALL;
        let tall = tall + 0.62;
        let mesh = pierced(
            Vec2::new(2.0 * hall, tall),
            layer,
            &holes(&[(&g.hall, 0.0)], Side::North, -hall),
        );
        site.kit
            .set(render, mesh, at(-hall, low, front + layer / 2.0))?;
        for (side, x) in [
            (Side::West, -hall + layer / 2.0),
            (Side::East, hall - layer / 2.0),
        ] {
            let from = front + layer;
            let mesh = pierced(
                Vec2::new(north - from, tall),
                layer,
                &holes(&[(&g.hall, 0.0)], side, from),
            );
            site.kit.set(render, mesh, turned(x, low, from, -90.0))?;
        }
        let back = Vec3::new(-hall + layer, high + 0.002, -0.305);
        site.kit.set(
            render,
            rounded_between(back, Vec3::new(hall - layer, low + tall, -0.0755), 0.001),
            Affine3A::IDENTITY,
        )?;
        // A foot of stone, and a band between the storeys.
        let mut stone = Assembly::new();
        for (a, b, out) in [
            (
                Vec3::new(west, 0.0, south),
                Vec3::new(east, 0.0, south),
                Vec3::Z,
            ),
            (
                Vec3::new(west, 0.0, -0.305),
                Vec3::new(west, 0.0, south),
                Vec3::NEG_X,
            ),
            (
                Vec3::new(east, 0.0, -0.305),
                Vec3::new(east, 0.0, south),
                Vec3::X,
            ),
            (
                Vec3::new(-hall, 0.0, front),
                Vec3::new(-hall, 0.0, -0.305),
                Vec3::NEG_X,
            ),
            (
                Vec3::new(hall, 0.0, front),
                Vec3::new(hall, 0.0, -0.305),
                Vec3::X,
            ),
            (
                Vec3::new(west, 0.0, -0.305),
                Vec3::new(-hall, 0.0, -0.305),
                Vec3::NEG_Z,
            ),
            (
                Vec3::new(hall, 0.0, -0.305),
                Vec3::new(east, 0.0, -0.305),
                Vec3::NEG_Z,
            ),
            (
                Vec3::new(-hall, 0.0, front),
                Vec3::new(hall, 0.0, front),
                Vec3::NEG_Z,
            ),
        ] {
            let along = (b - a).normalize();
            let edge = along * 0.030;
            let corner = |p: Vec3, y: f32, far: f32| p + Vec3::Y * y + out * far;
            let band = |low: f32, high: f32, far: f32| {
                let (p, q) = (corner(a - edge, low, -0.02), corner(b + edge, high, far));
                rounded_between(p.min(q), p.max(q), 0.004)
            };
            stone.add(self.s.lime, band(UP - 0.17, UP - 0.05, 0.030));
        }
        site.kit.build(stone, Affine3A::IDENTITY)?;
        Ok(())
    }

    /// Floors and ceilings.
    fn slabs(&self, site: &mut Site, seed: u32) -> Result<(), LightError> {
        let s = self.s;
        let (west, east) = (LIVING.low.x - 0.12, KITCHEN.high.x + 0.12);
        let (north, south) = (-0.075, 5.12);
        // Below the ground floor. The boards lie on it.
        let mut concrete = Assembly::new();
        concrete.add(
            s.lime,
            rounded_between(
                Vec3::new(west, -0.5, north),
                Vec3::new(east, -0.028, south),
                0.001,
            ),
        );
        concrete.add(
            s.lime,
            rounded_between(
                Vec3::new(-2.52, -0.5, -5.12),
                Vec3::new(2.52, -0.028, north - 0.0002),
                0.001,
            ),
        );
        site.kit.build(concrete, Affine3A::IDENTITY)?;
        let mut floors = Assembly::new();
        let [living, _] = laid(
            Vec2::new(west, north),
            Vec2::new(0.975, south),
            0.0,
            0.028,
            Laid::Boards(0.148),
            seed ^ 1,
        );
        let [kitchen, _] = laid(
            Vec2::new(0.975, north),
            Vec2::new(east, south),
            0.0,
            0.028,
            Laid::Slabs(0.30),
            seed ^ 2,
        );
        for mesh in living {
            floors.add(s.old_oak, mesh);
        }
        for mesh in kitchen {
            floors.add(s.slab, mesh);
        }
        let [light, dark] = laid(
            Vec2::new(-2.52, -5.12),
            Vec2::new(2.52, north),
            0.0,
            0.028,
            Laid::Squares(0.42),
            seed ^ 3,
        );
        for mesh in light {
            floors.add(s.marble, mesh);
        }
        for mesh in dark {
            floors.add(s.dark_marble, mesh);
        }
        // Upstairs.
        let [study, _] = laid(
            Vec2::new(west, north),
            Vec2::new(-0.025, south),
            UP,
            0.028,
            Laid::Boards(0.12),
            seed ^ 4,
        );
        for mesh in study {
            floors.add(s.old_oak, mesh);
        }
        let bath = rounded_between(
            Vec3::new(-0.025, UP - 0.028, north),
            Vec3::new(east, UP, south),
            0.001,
        );
        floors.add(s.stars, bath);
        let [gallery, _] = laid(
            Vec2::new(-2.4, -1.35),
            Vec2::new(2.4, -0.15),
            UP,
            0.028,
            Laid::Boards(0.12),
            seed ^ 5,
        );
        for mesh in gallery {
            floors.add(s.old_oak, mesh);
        }
        site.kit.build(floors, Affine3A::IDENTITY)?;
        // Ceilings: the lower side of the upper floor, and the upper ones.
        let mut plaster = Assembly::new();
        plaster.add(
            s.white,
            rounded_between(
                Vec3::new(west, 2.8, north),
                Vec3::new(east, UP - 0.028, south),
                0.0005,
            ),
        );
        plaster.add(
            s.white,
            rounded_between(
                Vec3::new(-2.4, 2.86, -1.35),
                Vec3::new(2.4, UP - 0.028, -0.15),
                0.004,
            ),
        );
        plaster.add(
            s.white,
            rounded_between(
                Vec3::new(west, 5.75, north),
                Vec3::new(east, 5.86, south),
                0.0005,
            ),
        );
        // The one of the hall has a skylight.
        let hole = Hole::flat(2.52 - 1.0, 1.55, 2.0, 2.0);
        let lid = pierced(Vec2::new(5.04, 5.045), 0.36, &[hole]).placed(
            Affine3A::from_rotation_translation(
                Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                Vec3::new(-2.52, 5.93, -5.12),
            ),
        );
        plaster.add(s.white, lid);
        for room in [&LIVING, &KITCHEN, &STUDY, &BATH, &HALL] {
            plaster.add(s.trim, room.crown(0.09, 0.09));
        }
        site.kit.build(plaster, Affine3A::IDENTITY)?;
        // Beams below the kitchen's ceiling.
        let mut beams = Assembly::new();
        let mut dice = Dice::new(seed ^ 6);
        for i in 0..6 {
            let beam = rounded(Vec3::new(4.99, 0.19, 0.15), 0.006)
                .shifted(Vec2::new(dice.unit() * 2.4, 0.15 * dice.below(8) as f32))
                .turned_by(90.0);
            beams.add(
                s.old_oak,
                beam.at(1.05 + 0.45 + 0.91 * i as f32, 2.8 - 0.094, 2.5),
            );
        }
        site.kit.build(beams, Affine3A::IDENTITY)?;
        // Skirting.
        let g = self.gaps;
        let mut base = Assembly::new();
        let stand =
            |side: Side, from: f32, to: f32| Gap::new(side, (from + to) / 2.0, 0.0, to - from, 1.0);
        let rooms: [(&Room, &[Gap], Vec<Gap>); 4] = [
            (&LIVING, &g.living, vec![stand(Side::West, 0.08, 4.92)]),
            (
                &KITCHEN,
                &g.kitchen,
                vec![stand(Side::North, 2.30, 6.5), stand(Side::East, 0.0, 3.12)],
            ),
            (&STUDY, &g.study, vec![stand(Side::West, 0.05, 4.95)]),
            (
                &HALL,
                &g.hall,
                vec![
                    stand(Side::East, -5.0, -1.36),
                    stand(Side::North, 0.26, 2.4),
                ],
            ),
        ];
        for (room, gaps, free) in rooms {
            for mesh in room.base(0.018, 0.13, gaps, &free, 0.076) {
                base.add(s.trim, mesh);
            }
        }
        let up = Room {
            low: Vec3::new(-2.4, UP, -1.35),
            ..HALL
        };
        let shifted: Vec<Gap> = g
            .hall
            .iter()
            .filter(|gap| gap.sill > 3.0 && gap.side == Side::South)
            .map(|gap| Gap { sill: 0.0, ..*gap })
            .collect();
        for mesh in up.base(
            0.018,
            0.13,
            &shifted,
            &[stand(Side::North, -3.0, 3.0)],
            0.076,
        ) {
            base.add(s.trim, mesh);
        }
        site.kit.build(base, Affine3A::IDENTITY)?;
        // To walk on.
        site.solid(
            Vec3::new(west - 0.3, -1.0, north),
            Vec3::new(east + 0.3, 0.0, south + 0.3),
        );
        site.solid(Vec3::new(-2.75, -1.0, -5.4), Vec3::new(2.75, 0.0, north));
        site.solid(Vec3::new(west, 2.8, north), Vec3::new(east, UP, south));
        site.solid(Vec3::new(-2.4, 2.86, -1.35), Vec3::new(2.4, UP, north));
        Ok(())
    }

    fn roofs(&self, site: &mut Site) -> Result<(), LightError> {
        let s = self.s;
        // A gable along x over the main part.
        let (west, east) = (LIVING.low.x - WALL, KITCHEN.high.x + WALL);
        let (north, south) = (-0.305, 5.35);
        let middle = (north + south) / 2.0;
        let half = (south - north) / 2.0;
        let (over, pitch) = (0.48, 0.46);
        let eave = 5.86;
        let rise = |out: f32| eave + (half - out) * pitch;
        let slope = libm::sqrtf(1.0 + pitch * pitch);
        let mut roofs = Assembly::new();
        for side in [-1.0_f32, 1.0] {
            let long = (half + over) * slope;
            let slab = rounded(Vec3::new(east - west + 2.0 * 0.35, long, 0.10), 0.01);
            let turn =
                Quat::from_rotation_y(if side > 0.0 {
                    0.0
                } else {
                    std::f32::consts::PI
                }) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2 + libm::atanf(pitch));
            let at = Vec3::new(
                (west + east) / 2.0,
                (rise(0.0) + rise(half + over)) / 2.0 + 0.075,
                middle + side * (half + over) / 2.0,
            );
            roofs.add(
                s.roof,
                slab.placed(Affine3A::from_rotation_translation(turn, at)),
            );
        }
        // The ridge: half round tiles.
        let ridge: Vec<Vec3> = (0..=30)
            .map(|i| {
                Vec3::new(
                    west - 0.37 + (east - west + 0.74) * i as f32 / 30.0,
                    rise(0.0) + 0.10,
                    middle,
                )
            })
            .collect();
        for w in ridge.windows(2) {
            let cap = tube(&[w[0], w[1] + Vec3::X * 0.02], |t| 0.115 + 0.012 * t, 14);
            roofs.add(s.terracotta, cap);
        }
        site.kit.build(roofs, Affine3A::IDENTITY)?;
        // The gables, and boards at the eaves.
        let mut walls = Assembly::new();
        for x in [west + 0.115, east - 0.115] {
            let outline = [
                Vec2::new(-half, 0.0),
                Vec2::new(half, 0.0),
                Vec2::new(0.0, half * pitch),
            ];
            walls.add(
                s.render,
                extrude(&outline, 0.23, 0.1)
                    .turned_by(90.0)
                    .at(x, eave + 0.0005, middle),
            );
        }
        for side in [-1.0, 1.0] {
            let z = middle + side * (half + over - 0.02);
            let y = rise(half + over);
            walls.add(
                s.trim,
                rounded(Vec3::new(east - west + 0.66, 0.16, 0.022), 0.003).at(
                    (west + east) / 2.0,
                    y - 0.03,
                    z,
                ),
            );
            // A gutter of copper.
            let gutter = shell(
                &[
                    Vec2::new(0.0, -0.06),
                    Vec2::new(0.043, -0.043),
                    Vec2::new(0.06, 0.0),
                ],
                0.0015,
                4,
                0.1,
            );
            debug_assert!(!gutter.faces.is_empty());
            let half_round: Vec<Vec2> = bow(0.062, 180.0, 360.0, 10)
                .into_iter()
                .chain(bow(0.0605, 360.0, 180.0, 10))
                .collect();
            let path = [
                Vec3::new(west - 0.36, y - 0.02, z + side * 0.075),
                Vec3::new(east + 0.36, y - 0.02, z + side * 0.075),
            ];
            walls.add(s.copper, sweep(&path, &half_round, Vec3::Y, 0.5));
        }
        // Pipes down the corners.
        for (x, z) in [(west + 0.25, south), (east - 0.25, south)] {
            let y = rise(half + over) - 0.08;
            let path = curve(
                &[
                    Vec3::new(x, y, z + over + 0.05),
                    Vec3::new(x, y - 0.10, z + over - 0.02),
                    Vec3::new(x, y - 0.42, z + 0.12),
                    Vec3::new(x, y - 0.62, z + 0.075),
                    Vec3::new(x, 3.0, z + 0.075),
                    Vec3::new(x, 0.25, z + 0.075),
                    Vec3::new(x, 0.08, z + 0.16),
                ],
                4,
            );
            walls.add(s.copper, tube(&path, |_| 0.04, 14));
        }
        // The chimney.
        let top = rise(0.0) + 0.75;
        walls.add(
            s.render,
            rounded_between(
                Vec3::new(-6.62, 5.9, 2.0),
                Vec3::new(-6.02, top, 3.0),
                0.004,
            ),
        );
        walls.add(
            s.lime,
            rounded_between(
                Vec3::new(-6.70, top, 1.92),
                Vec3::new(-5.94, top + 0.09, 3.08),
                0.01,
            ),
        );
        for z in [2.25, 2.75] {
            let pot = [
                Vec2::new(0.11, 0.0),
                Vec2::new(0.095, 0.05),
                Vec2::new(0.085, 0.36),
                Vec2::new(0.105, 0.38),
                Vec2::new(0.105, 0.42),
            ];
            walls.add(
                s.terracotta,
                shell(&pot, 0.015, 24, 0.6).at(-6.32, top + 0.088, z),
            );
        }
        // The roof of the hall: flat, with a parapet and a house of glass over the opening.
        for (low, high) in [
            (Vec3::new(-2.80, 5.98, -5.40), Vec3::new(2.80, 6.05, -5.07)),
            (
                Vec3::new(-2.80, 5.981, -5.07),
                Vec3::new(-2.47, 6.049, -0.31),
            ),
            (Vec3::new(2.47, 5.981, -5.07), Vec3::new(2.80, 6.049, -0.31)),
        ] {
            walls.add(s.lime, rounded_between(low, high, 0.008).at(0.0, 0.51, 0.0));
        }
        let gravel = rounded_between(
            Vec3::new(-2.52, 6.111, -5.12),
            Vec3::new(2.52, 6.14, -3.62),
            0.002,
        );
        walls.add(s.gravel, gravel);
        walls.add(
            s.gravel,
            rounded_between(
                Vec3::new(-2.52, 6.111, -1.48),
                Vec3::new(2.52, 6.139, -0.31),
                0.002,
            ),
        );
        for x in [-1.0, 1.0_f32] {
            let (a, b) = if x < 0.0 {
                (-2.52, -1.05)
            } else {
                (1.05, 2.52)
            };
            walls.add(
                s.gravel,
                rounded_between(
                    Vec3::new(a, 6.111, -3.6198),
                    Vec3::new(b, 6.1385, -1.4802),
                    0.002,
                ),
            );
        }
        site.kit.build(walls, Affine3A::IDENTITY)?;
        self.skylight(site)
    }

    /// A small house of glass over the opening in the hall's ceiling.
    fn skylight(&self, site: &mut Site) -> Result<(), LightError> {
        let s = self.s;
        let mut all = Assembly::new();
        let (x, y, z) = (1.0, 6.11, 1.0);
        let middle = Vec3::new(0.0, 0.0, -2.57);
        let (wall, ridge) = (0.34, 0.86);
        // A curb of wood.
        let curb = [
            Vec2::new(0.0, 0.0),
            Vec2::new(0.06, 0.0),
            Vec2::new(0.06, 0.10),
            Vec2::new(0.0, 0.10),
        ];
        let loop_ = |half_x: f32, half_z: f32, y: f32| {
            [
                [-half_x, -half_z],
                [half_x, -half_z],
                [half_x, half_z],
                [-half_x, half_z],
                [-half_x, -half_z],
            ]
            .map(|[x, z]| Vec3::new(x, y, z) + middle)
        };
        let outward: Vec<Vec2> = curb.iter().map(|p| Vec2::new(-p.x, p.y)).collect();
        all.add(s.trim, sweep(&loop_(x, z, y), &outward, Vec3::Y, 0.2));
        let bar = |from: Vec3, to: Vec3| tube(&[from + middle, to + middle], |_| 0.016, 8);
        let (low, up) = (y + 0.08, y + wall);
        let r = 1.03;
        for (px, pz) in [(-r, -r), (r, -r), (r, r), (-r, r)] {
            all.add(s.trim, bar(Vec3::new(px, low, pz), Vec3::new(px, up, pz)));
            all.add(
                s.trim,
                bar(Vec3::new(px, up, pz), Vec3::new(px * 0.35, y + ridge, 0.0)),
            );
        }
        for i in 0..4 {
            let turn = Affine3A::from_rotation_y(i as f32 * std::f32::consts::FRAC_PI_2);
            let p = |v: Vec3| turn.transform_point3(v);
            all.add(s.trim, bar(p(Vec3::new(-r, up, r)), p(Vec3::new(r, up, r))));
            for t in [-0.34, 0.34] {
                all.add(s.trim, bar(p(Vec3::new(t, low, r)), p(Vec3::new(t, up, r))));
            }
            let pane =
                Mesh::wall(Vec2::new(2.0 * r, wall - 0.08), 1.0).at(0.0, (low + up) / 2.0, r);
            all.add(s.pane, pane.placed(turn).at(middle.x, 0.0, middle.z));
        }
        all.add(
            s.trim,
            bar(
                Vec3::new(-r * 0.35, y + ridge, 0.0),
                Vec3::new(r * 0.35, y + ridge, 0.0),
            ),
        );
        // The four slopes of its roof.
        for side in [-1.0_f32, 1.0] {
            let slope = sheet([1, 1], Vec2::new(2.0, 1.2), |p| {
                let x = (p.x * 2.0 - 1.0) * (r + (0.35 * r - r) * p.y);
                Vec3::new(
                    x * side,
                    up + (y + ridge - up) * p.y,
                    side * r * (1.0 - p.y),
                ) + middle
            });
            all.add(s.pane, slope);
            for t in [-0.34, 0.34] {
                all.add(
                    s.trim,
                    bar(
                        Vec3::new(t, up, side * r),
                        Vec3::new(t * 0.8, y + ridge, 0.0),
                    ),
                );
            }
            let end = sheet([1, 1], Vec2::new(2.0, 1.2), |p| {
                let z = -(p.x * 2.0 - 1.0) * r * (1.0 - p.y) * side;
                Vec3::new(
                    side * (r + (0.35 * r - r) * p.y),
                    up + (y + ridge - up) * p.y,
                    z,
                ) + middle
            });
            all.add(s.pane, end);
        }
        site.kit.build(all, Affine3A::IDENTITY)?;
        Ok(())
    }

    fn openings(&self, site: &mut Site) -> Result<(), LightError> {
        let s = self.s;
        let g = self.gaps;
        let skins = OpeningSkins {
            window: WindowSkins {
                wood: s.trim,
                glass: s.pane,
                metal: s.brass,
            },
            trim: s.trim,
            stone: s.lime,
            shutter: s.shutter,
            iron: s.iron,
        };
        let with =
            |shutters: bool, curtains: Option<Skin>, blind: Option<Skin>, rows: u32| Extras {
                shutters,
                curtains,
                blind,
                rows,
            };
        for (i, gap) in g.living.iter().enumerate().take(4) {
            if i < 3 {
                let name = format!("terrace window {}", i + 1);
                window(
                    site,
                    &name,
                    LIVING.gap(gap),
                    gap.size,
                    WALL,
                    &skins,
                    &with(true, Some(s.gauze), None, 4),
                )?;
            } else {
                window(
                    site,
                    "north window",
                    LIVING.gap(gap),
                    gap.size,
                    0.305,
                    &skins,
                    &with(true, None, None, 3),
                )?;
            }
        }
        let names = ["kitchen window", "kitchen garden door", "sink window"];
        for (gap, name) in g.kitchen.iter().zip(names) {
            window(
                site,
                name,
                KITCHEN.gap(gap),
                gap.size,
                WALL,
                &skins,
                &with(true, None, None, if gap.size.y > 2.0 { 4 } else { 3 }),
            )?;
        }
        for (i, gap) in g.study.iter().enumerate().take(3) {
            let blind = (i == 0).then_some(s.oak);
            window(
                site,
                &format!("study window {}", i + 1),
                STUDY.gap(gap),
                gap.size,
                WALL,
                &skins,
                &with(true, None, blind, 3),
            )?;
        }
        for (i, gap) in g.bath.iter().enumerate().take(3) {
            window(
                site,
                &format!("bathroom window {}", i + 1),
                BATH.gap(gap),
                gap.size,
                WALL,
                &skins,
                &with(true, None, None, 3),
            )?;
        }
        window(
            site,
            "stair window",
            HALL.gap(&g.hall[5]),
            g.hall[5].size,
            WALL,
            &skins,
            &with(false, None, None, 4),
        )?;
        window(
            site,
            "hall window",
            HALL.gap(&g.hall[6]),
            g.hall[6].size,
            WALL,
            &skins,
            &with(true, None, None, 3),
        )?;
        // Doors inside.
        let look = (s.trim, s.trim, s.brass);
        let deep = 0.15;
        for (name, room, gap, right) in [
            ("living room door", &LIVING, &g.living[4], true),
            ("kitchen door", &KITCHEN, &g.kitchen[3], false),
            ("study door", &STUDY, &g.study[3], true),
            ("bathroom door", &BATH, &g.bath[3], false),
        ] {
            let place = room.gap(gap);
            inner_door(site, name, place, gap.size, deep, right, look)?;
            site.kit
                .build(threshold(gap.size - 0.044, deep, s.walnut), place)?;
        }
        let gap = &g.living[5];
        site.kit
            .build(opening(gap.size, deep, s.trim), LIVING.gap(gap))?;
        site.kit
            .build(threshold(gap.size - 0.044, deep, s.walnut), LIVING.gap(gap))?;
        // The front door, with a lamp over it.
        let gap = &g.hall[4];
        let place = HALL.gap(gap);
        let mut frame = window_frame(gap.size, 0.17, false, s.trim);
        let casing = around(gap.size, &Moulding::Casing.outline(0.10, 0.024), false);
        frame.add(s.trim, casing.at(0.0, 0.0, -0.001));
        let flat = [
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 0.04),
            Vec2::new(0.17, 0.04),
            Vec2::new(0.17, 0.0),
        ];
        frame.add(
            s.lime,
            around(gap.size, &flat, false).placed(turned(0.0, 0.0, -WALL + 0.001, 180.0)),
        );
        frame.add(
            s.lime,
            rounded_between(
                Vec3::new(-0.80, -0.09, -WALL - 0.42),
                Vec3::new(0.80, 0.008, -0.13),
                0.008,
            ),
        );
        frame.add(
            s.lime,
            rounded_between(
                Vec3::new(-1.0, -0.22, -WALL - 0.80),
                Vec3::new(1.0, -0.085, -0.34),
                0.008,
            ),
        );
        site.kit.build(frame, place)?;
        let leaf = Vec2::new(gap.size.x - 0.106, gap.size.y - 0.066);
        let front = door(leaf, &[0.8, 0.5, 0.6], s.green, s.brass);
        site.hinged(
            ("front door", Kind::Door),
            front,
            None,
            place * at(-leaf.x / 2.0, 0.012, -0.17),
            (0.0, -95.0),
            Some(leaf.extend(0.05)),
        )?;
        Ok(())
    }
}

/// Stairs in the hall that turn on a landing.
fn stairs_and_gallery(site: &mut Site, s: &Skins) -> Result<(), LightError> {
    let (rise, run, wide) = (0.175, 0.28, 1.0);
    let start = -1.35;
    let end = start - 8.0 * run;
    let landing = 9.0 * rise;
    let mut all = Assembly::new();
    all.include(
        stairs(9, rise, run, wide, s.old_oak, s.trim),
        at(0.80, 0.0, start),
    );
    // The second one comes back to the gallery.
    all.include(
        stairs(9, rise, run, wide, s.old_oak, s.trim),
        turned(1.90, landing, end - 0.0, 180.0),
    );
    // The landing, on a wall below its edge.
    let [boards, _] = laid(
        Vec2::new(0.284, -5.0),
        Vec2::new(2.4, end),
        landing,
        0.034,
        Laid::Boards(0.148),
        71,
    );
    for board in boards {
        all.add(s.old_oak, board);
    }
    all.add(
        s.trim,
        rounded_between(
            Vec3::new(0.29, landing - 0.20, -5.0),
            Vec3::new(2.4, landing - 0.0345, end + 0.004),
            0.002,
        ),
    );
    // A closet below the landing, with a small door.
    all.add(
        s.red,
        rounded_between(
            Vec3::new(0.34, 0.0, -5.0),
            Vec3::new(2.4, landing - 0.20, end - 0.10),
            0.002,
        ),
    );
    all.include(
        panel_front(Vec2::new(0.62, 1.12), s.trim),
        turned(0.338, 0.60, -4.3, -90.0),
    );
    all.add(
        s.brass,
        knob(0.015).placed(turned(0.338, 0.66, -4.06, -90.0)),
    );
    site.kit.build(all, Affine3A::IDENTITY)?;
    // Railings: up the first flight, along the landing, up the second and along the gallery.
    let high = 0.90;
    let post = baluster(high - 0.02);
    let mut rails = Assembly::new();
    let left = 0.33;
    let nose = |i: f32| i * rise;
    let first = [
        Vec3::new(left, nose(1.0), start - 0.10),
        Vec3::new(left, landing - 0.02, end + 0.09),
    ];
    rails.include(
        railing(&first, high, 0.14, &post, s.trim, s.walnut),
        Affine3A::IDENTITY,
    );
    let flat = [
        Vec3::new(left, landing, end - 0.05),
        Vec3::new(left, landing, -4.955),
    ];
    rails.include(
        railing(&flat, high, 0.12, &post, s.trim, s.walnut),
        Affine3A::IDENTITY,
    );
    let second = [
        Vec3::new(1.43, landing + nose(1.0), end + 0.10),
        Vec3::new(1.43, UP - 0.02, start - 0.09),
    ];
    rails.include(
        railing(&second, high, 0.14, &post, s.trim, s.walnut),
        Affine3A::IDENTITY,
    );
    let top = [
        Vec3::new(-2.395, UP, start + 0.05),
        Vec3::new(1.38, UP, start + 0.05),
    ];
    rails.include(
        railing(&top, high, 0.12, &post, s.trim, s.walnut),
        Affine3A::IDENTITY,
    );
    for (x, y, z, high) in [
        (left, 0.0, start - 0.035, 1.16),
        (left, landing - 0.30, end - 0.005, 1.45),
        (1.38, landing, end - 0.005, 1.18),
        (1.41, UP - 0.32, start + 0.05, 1.45),
    ] {
        rails.add(s.walnut, newel(high).at(x, y, z));
    }
    site.kit.build(rails, Affine3A::IDENTITY)?;
    // The way up.
    site.walk.slopes.push(Slope {
        low: Vec2::new(0.30, end),
        high: Vec2::new(1.36, start),
        heights: [landing, 0.0],
        along_x: false,
    });
    site.walk.slopes.push(Slope {
        low: Vec2::new(1.36, end),
        high: Vec2::new(2.4, start),
        heights: [landing, UP],
        along_x: false,
    });
    site.solid(
        Vec3::new(0.29, landing - 0.2, -5.0),
        Vec3::new(2.4, landing, end),
    );
    site.solid(
        Vec3::new(0.29, 0.0, -5.0),
        Vec3::new(2.4, landing - 0.2, end - 0.05),
    );
    let rail = |site: &mut Site, a: Vec3, b: Vec3| {
        let low = a.min(b) - Vec3::new(0.02, 0.0, 0.02);
        site.solid(
            low,
            Vec3::new(
                a.x.max(b.x) + 0.02,
                a.y.max(b.y) + 0.95,
                a.z.max(b.z) + 0.02,
            ),
        );
    };
    rail(
        site,
        Vec3::new(left, 0.0, start - 0.02),
        Vec3::new(left, landing, end),
    );
    rail(site, flat[0], flat[1]);
    rail(
        site,
        Vec3::new(1.38, landing, end),
        Vec3::new(1.38, UP, start),
    );
    rail(site, top[0], Vec3::new(1.33, UP, start + 0.05));
    // Nobody walks under the second flight.
    site.solid(Vec3::new(1.42, 0.0, end), Vec3::new(2.4, 1.55, start - 0.9));
    Ok(())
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

fn living(site: &mut Site, s: &Skins, _: &Gaps, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 100);
    // The chimney breast, with bricks inside.
    let front = -6.1;
    let mut breast = Assembly::new();
    let (z0, z1) = (1.7, 3.3);
    let hole = Hole::flat(0.35, 0.03, 0.90, 0.75);
    let wall = pierced(Vec2::new(z1 - z0, 2.8), 0.12, &[hole]);
    breast.add(s.warm, wall.placed(turned(front - 0.06, 0.0, z0, -90.0)));
    for z in [z0 + 0.06, z1 - 0.06] {
        breast.add(
            s.warm,
            rounded_between(
                Vec3::new(-6.5, 0.0, z - 0.06),
                Vec3::new(front - 0.12, 2.8, z + 0.06),
                0.001,
            ),
        );
    }
    for z in [z0 + 0.235, z1 - 0.235] {
        breast.add(
            s.brick,
            rounded_between(
                Vec3::new(-6.499, 0.0, z - 0.114),
                Vec3::new(front - 0.1205, 1.0, z + 0.114),
                0.001,
            )
            .turned_by(0.0),
        );
    }
    breast.add(
        s.brick,
        rounded_between(
            Vec3::new(-6.4995, 0.0, z0 + 0.349),
            Vec3::new(-6.44, 1.0, z1 - 0.349),
            0.001,
        ),
    );
    breast.add(
        s.iron,
        rounded_between(
            Vec3::new(-6.44, 0.84, z0 + 0.349),
            Vec3::new(front - 0.1205, 0.95, z1 - 0.349),
            0.001,
        ),
    );
    breast.add(
        s.brick,
        rounded_between(
            Vec3::new(-6.44, 0.0, z0 + 0.349),
            Vec3::new(front - 0.005, 0.0305, z1 - 0.349),
            0.001,
        ),
    );
    // Skirting around it.
    let base = Moulding::Base.outline(0.018, 0.13);
    for (a, b) in [
        (
            Vec3::new(front, 0.0, z1 + 0.017),
            Vec3::new(front, 0.0, z1 - 0.03),
        ),
        (
            Vec3::new(front, 0.0, z0 + 0.03),
            Vec3::new(front, 0.0, z0 - 0.017),
        ),
    ] {
        breast.add(s.trim, sweep(&[a, b], &base, Vec3::Y, 0.6));
    }
    site.kit.build(breast, Affine3A::IDENTITY)?;
    site.kit.build(
        mantel(s.marble, s.dark_marble),
        turned(front, 0.0, 2.5, 90.0),
    )?;
    site.solid(Vec3::new(-6.5, 0.0, z0), Vec3::new(front + 0.2, 2.8, z1));
    // Iron dogs with logs, and the fire.
    let mut grate = Assembly::new();
    for z in [-0.2, 0.2] {
        let dog = curve(
            &[
                Vec3::new(-0.15, 0.09, z),
                Vec3::new(0.10, 0.09, z),
                Vec3::new(0.145, 0.10, z),
                Vec3::new(0.15, 0.2, z),
            ],
            4,
        );
        grate.add(s.iron, tube(&dog, |_| 0.009, 8));
        for x in [-0.13, 0.12] {
            grate.add(
                s.iron,
                tube(
                    &[Vec3::new(x, 0.09, z), Vec3::new(x, 0.004, z)],
                    |_| 0.008,
                    8,
                ),
            );
        }
        grate.add(s.brass, globe(0.018).at(0.15, 0.215, z));
    }
    grate.include(
        logs(5, 0.24, 0.62, s.bark, s.oak, seed ^ 7),
        at(-0.02, 0.1, 0.0),
    );
    site.kit.build(grate, at(-6.26, 0.0305, 2.5))?;
    let flames: Vec<Affine3A> = (0..9)
        .map(|i| {
            let size = dice.within(3.5, 8.0);
            let z = -0.24 + 0.06 * i as f32 + dice.about(0.02);
            at(-6.26 + dice.about(0.07), 0.24 + dice.about(0.02), 2.5 + z)
                * Affine3A::from_rotation_y(dice.unit() * 6.0)
                * Affine3A::from_scale(Vec3::new(size * 0.9, size, size * 0.9))
        })
        .collect();
    let area: f32 = flames
        .iter()
        .map(|place| flame().placed(*place).area())
        .sum();
    site.glow(
        "fire",
        (flame(), flames, area),
        (Bands::of_heat(1_900.0), 1_300.0),
        Affine3A::IDENTITY,
        Vec3::new(-6.26, 0.4, 2.5),
    )?;
    // On the mantel: a clock, candles, a vase, and a mirror above.
    let shelf = 0.03 + 0.78 + 0.25 + 0.10 - 0.03;
    let mirror = framed(Vec2::new(1.0, 1.05), 0.075, s.brass, s.silver);
    site.kit.build(mirror, turned(front, 1.93, 2.5, 90.0))?;
    for (i, z) in [2.0, 2.12, 3.02].into_iter().enumerate() {
        let high = [0.17, 0.24, 0.20][i];
        site.kit
            .build(candlestick(high, s.brass), on(front + 0.11, shelf, z, 0.0))?;
        let one = candle(
            dice.within(0.10, 0.2),
            0.0105,
            s.wax,
            s.iron,
            seed + i as u32,
        );
        site.lamp(
            &format!("mantel candle {}", i + 1),
            one,
            (flame(), Bands::of_heat(1_850.0), 12.0),
            at(front + 0.11, shelf + high - 0.005, z),
        )?;
    }
    site.loose(
        "blue vase",
        one(s.blue, vase(0.21)),
        on(front + 0.11, shelf, 2.80, 0.0),
        0.8,
        Vec3::new(0.12, 0.21, 0.12),
    )?;
    // Bookcases on both sides.
    for (i, z) in [0.86, 4.14].into_iter().enumerate() {
        let (case, rooms) = bookcase(Vec3::new(1.52, 2.35, 0.34), 7, s.walnut);
        let place = turned(-6.5 + 0.172, 0.0, z, 90.0);
        site.kit.build(case, place)?;
        site.solid(
            Vec3::new(-6.5, 0.0, z - 0.76),
            Vec3::new(-6.14, 2.4, z + 0.76),
        );
        for (j, (y, room)) in rooms.iter().enumerate() {
            let full = [0.98, 0.86, 0.97, 0.72, 0.99, 0.90, 0.80][(j + 3 * i) % 7];
            let row = books_row(
                1.46,
                *room,
                0.28,
                full,
                seed + (10 * i + j) as u32,
                s.books,
                s.paper,
            );
            site.kit.build(row, place * at(0.0, *y, 0.13))?;
        }
    }
    // Sofa, armchair, rug and tables.
    let carpet = thick_sheet([26, 18], Vec2::new(3.3, 2.4), 0.009, |p| {
        let wave = 0.0012 * libm::sinf(p.x * 9.0) * libm::sinf(p.y * 7.0);
        Vec3::new(
            (p.x - 0.5) * 3.3,
            0.0105 + wave.max(0.0),
            -(p.y - 0.5) * 2.4,
        )
    });
    site.kit.set(s.rug, carpet, turned(-4.15, 0.0, 2.5, 90.0))?;
    site.kit.build(
        sofa(2.15, s.linen, s.walnut, &[s.wool, s.ochre, s.ochre, s.wool]),
        turned(-2.65, 0.0, 2.5, -90.0),
    )?;
    site.solid(Vec3::new(-3.1, 0.0, 1.42), Vec3::new(-2.2, 0.8, 3.58));
    site.kit.build(
        armchair(s.leather, s.walnut, seed ^ 5),
        turned(-4.75, 0.009, 0.92, 18.0),
    )?;
    site.solid(Vec3::new(-5.12, 0.0, 0.58), Vec3::new(-4.38, 0.9, 1.3));
    site.kit.build(
        table(Vec3::new(1.15, 0.42, 0.62), tapered_leg(0.39, 0.045), s.oak),
        turned(-4.2, 0.0105, 2.55, 90.0),
    )?;
    site.solid(Vec3::new(-4.5, 0.0, 1.98), Vec3::new(-3.9, 0.42, 3.12));
    let y = 0.4305;
    site.loose(
        "green book",
        lying_book(Vec3::new(0.034, 0.25, 0.18), 34, s.books, s.paper),
        on(-4.27, y, 2.20, 14.0),
        0.9,
        Vec3::new(0.18, 0.034, 0.25),
    )?;
    site.loose(
        "small book",
        lying_book(Vec3::new(0.024, 0.19, 0.13), 71, s.books, s.paper),
        on(-4.26, y + 0.0345, 2.21, -8.0),
        0.4,
        Vec3::new(0.13, 0.024, 0.19),
    )?;
    site.loose(
        "teacup",
        one(
            s.clay,
            Mesh::joined([cup(0.043, 0.062), plate(0.075).at(0.0, -0.0036, 0.0)])
                .at(0.0, 0.0036, 0.0),
        ),
        on(-4.06, y, 2.72, 200.0),
        0.35,
        Vec3::new(0.15, 0.066, 0.15),
    )?;
    site.kit
        .set(s.clay, bowl(0.15, 0.075), on(-4.28, y, 2.86, 0.0))?;
    for (i, (x, z)) in [(-0.045, 0.02), (0.045, 0.03), (0.0, -0.05)]
        .into_iter()
        .enumerate()
    {
        let name = format!("apple {}", i + 1);
        site.loose(
            &name,
            one(s.apple, apple()),
            on(-4.28 + x, y + 0.0165, 2.86 + z, 70.0 * i as f32),
            0.18,
            Vec3::new(0.075, 0.075, 0.075),
        )?;
    }
    let tall = shaded_lamp(1.58, s.brass, s.shade, s.brass);
    site.lamp(
        "floor lamp",
        tall,
        (globe(0.030), Bands::of_heat(2_700.0), 800.0),
        at(-5.45, 0.0, 0.45),
    )?;
    // Behind the sofa: a narrow table with a lamp and books.
    site.kit.build(
        table(
            Vec3::new(1.45, 0.74, 0.34),
            tapered_leg(0.71, 0.04),
            s.walnut,
        ),
        turned(-1.98, 0.0, 2.5, 90.0),
    )?;
    site.solid(Vec3::new(-2.16, 0.0, 1.76), Vec3::new(-1.80, 0.75, 3.24));
    site.lamp(
        "table lamp",
        shaded_lamp(0.56, s.green, s.shade, s.brass),
        (globe(0.028), Bands::of_heat(2_700.0), 500.0),
        on(-1.98, 0.74, 2.02, 0.0),
    )?;
    let row = books_row(0.42, 0.5, 0.22, 1.0, seed ^ 0x55, s.books, s.paper);
    site.kit.build(row, turned(-1.90, 0.7403, 3.0, 90.0))?;
    // A piano at the wall in the north.
    piano(site, s, turned(-3.55, 0.0, 0.32, 0.0))?;
    site.solid(Vec3::new(-4.3, 0.0, 0.0), Vec3::new(-2.8, 1.25, 0.62));
    site.kit.build(
        framed(Vec2::new(1.3, 0.85), 0.075, s.brass, s.sea),
        at(-3.55, 1.88, 0.0),
    )?;
    // At the other end: a round table with flowers and two chairs, and a palm.
    site.kit.build(
        round_table(0.46, 0.74, s.walnut, s.iron),
        at(0.05, 0.0, 1.35),
    )?;
    site.solid(Vec3::new(-0.3, 0.0, 1.0), Vec3::new(0.4, 0.75, 1.7));
    site.kit
        .build(chair(s.oak, s.wool), turned(-0.62, 0.0, 1.62, 105.0))?;
    site.kit
        .build(chair(s.oak, s.wool), turned(0.18, 0.0, 0.62, -12.0))?;
    bouquet(site, s, on(0.05, 0.74, 1.35, 0.0), 13, s.rose, seed ^ 0x31)?;
    site.kit.set(
        s.letter,
        page(Vec2::new(0.21, 0.297), 3),
        on(-0.20, 0.74, 1.40, 24.0),
    )?;
    site.kit.build(
        flowerpot(0.19, 0.34, s.terracotta, s.earth),
        at(0.50, 0.0, 4.50),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Palm, seed ^ 3),
        at(0.50, 0.32, 4.50),
    )?;
    site.solid(Vec3::new(0.3, 0.0, 4.3), Vec3::new(0.7, 1.0, 4.7));
    site.kit.build(
        framed(Vec2::new(0.8, 1.0), 0.03, s.walnut, s.shapes),
        turned(0.9, 1.65, 1.25, -90.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.55, 0.7), 0.05, s.brass, s.flowers),
        at(-0.35, 1.62, 0.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.7, 0.5), 0.045, s.walnut, s.lake),
        turned(0.9, 1.65, 4.55, -90.0),
    )?;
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

/// An upright piano, 1.48 m wide, with its back at `z = -0.31` and its keys towards `z`.
fn piano(site: &mut Site, s: &Skins, place: Affine3A) -> Result<(), LightError> {
    let mut all = Assembly::new();
    let box_ = |low: [f32; 3], high: [f32; 3], edge: f32| {
        rounded_between(Vec3::from(low), Vec3::from(high), edge)
    };
    all.add(
        s.black,
        box_([-0.74, 0.06, -0.31], [0.74, 1.16, -0.03], 0.004),
    );
    all.add(
        s.black,
        box_([-0.76, 1.16, -0.32], [0.76, 1.19, 0.02], 0.005),
    );
    for x in [-0.72, 0.72] {
        all.add(
            s.black,
            box_([x - 0.025, 0.0, -0.305], [x + 0.025, 0.78, 0.0], 0.004),
        );
        all.add(
            s.black,
            box_([x - 0.024, 0.60, -0.02], [x + 0.024, 0.78, 0.30], 0.010),
        );
        all.add(
            s.black,
            box_([x - 0.022, 0.0, 0.19], [x + 0.022, 0.61, 0.25], 0.004),
        );
        all.add(
            s.black,
            box_([x - 0.0235, 0.0005, -0.04], [x + 0.0235, 0.06, 0.29], 0.006),
        );
    }
    all.add(
        s.black,
        box_([-0.70, 0.60, -0.04], [0.70, 0.665, 0.29], 0.004),
    );
    all.add(
        s.black,
        box_([-0.70, 0.66, 0.255], [0.70, 0.695, 0.292], 0.004),
    );
    all.add(
        s.black,
        box_([-0.70, 0.66, -0.035], [0.70, 0.83, 0.06], 0.006),
    );
    all.add(
        s.red,
        box_([-0.615, 0.70, 0.058], [0.615, 0.714, 0.066], 0.002),
    );
    let lid = rounded(Vec3::new(1.38, 0.21, 0.018), 0.004);
    all.add(
        s.black,
        lid.placed(leaning(Vec3::new(0.0, 0.915, 0.008), 0.0, -9.0)),
    );
    let rest = rounded(Vec3::new(0.66, 0.24, 0.012), 0.003);
    all.add(
        s.black,
        rest.placed(leaning(Vec3::new(0.0, 1.00, 0.055), 0.0, -14.0)),
    );
    all.add(
        s.black,
        box_([-0.33, 0.872, 0.05], [0.33, 0.886, 0.10], 0.003),
    );
    for (x, turn) in [(-0.11, 2.0), (0.108, -2.0)] {
        let sheet_ = page(Vec2::new(0.21, 0.297), 9);
        let up = leaning(Vec3::new(x, 1.030, 0.074), 0.0, 76.0)
            * Affine3A::from_rotation_y(f32::to_radians(turn));
        site.kit.set(s.print, sheet_, place * up)?;
    }
    // 52 white keys and 36 black ones.
    let wide = 0.0236;
    for i in 0..52 {
        let x = (i as f32 - 25.5) * wide;
        all.add(
            s.ivory,
            box_(
                [x - 0.0113, 0.695, 0.062],
                [x + 0.0113, 0.716, 0.250],
                0.0012,
            ),
        );
        // From A: after which white keys a black one follows.
        if matches!(i % 7, 0 | 2 | 3 | 5 | 6) && i < 51 {
            all.add(
                s.black,
                box_(
                    [x + wide / 2.0 - 0.0055, 0.70, 0.062],
                    [x + wide / 2.0 + 0.0055, 0.728, 0.155],
                    0.0015,
                ),
            );
        }
    }
    for x in [-0.09, 0.0, 0.09] {
        let pedal = curve(
            &[
                Vec3::new(x, 0.075, -0.05),
                Vec3::new(x, 0.075, 0.02),
                Vec3::new(x, 0.060, 0.07),
                Vec3::new(x, 0.062, 0.10),
            ],
            4,
        );
        all.add(
            s.brass,
            sweep(
                &pedal,
                &round_rectangle(Vec2::new(0.022, 0.007), 0.003, 2),
                Vec3::Y,
                0.8,
            ),
        );
    }
    site.kit.build(all, place)?;
    // The bench.
    let mut bench = Assembly::new();
    bench.add(
        s.green_leather,
        soft(Vec3::new(0.56, 0.07, 0.34), 0.022, 0.018, 5).at(0.0, 0.50, 0.0),
    );
    bench.add(
        s.black,
        box_([-0.27, 0.40, -0.16], [0.27, 0.472, 0.16], 0.004),
    );
    for (x, z) in [(0.24, 0.13), (-0.24, 0.13), (0.24, -0.13), (-0.24, -0.13)] {
        bench.add(s.black, tapered_leg(0.41, 0.045).at(x, 0.0, z));
    }
    site.kit
        .build(bench, place * turned(0.05, 0.0, 0.62, 8.0))?;
    Ok(())
}

fn kitchen(site: &mut Site, s: &Skins, _: &Gaps, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 200);
    // The counters: along the north, with a stove, and along the east below the window.
    let north = [
        (Unit::Door, 0.50),
        (Unit::Gap, 0.92),
        (Unit::Drawers, 0.60),
        (Unit::Door, 0.50),
        (Unit::Door, 0.905),
    ];
    site.kit.build(
        counter(&north, s.green, s.marble, s.brass),
        at(3.075, 0.0, 0.002),
    )?;
    let east = [
        (Unit::Drawers, 0.62),
        (Unit::Door, 0.20),
        (Unit::Sink, 0.60),
        (Unit::Door, 0.45),
        (Unit::Door, 0.50),
    ];
    site.kit.build(
        counter(&east, s.green, s.marble, s.brass),
        turned(6.498, 0.0, 0.616, -90.0),
    )?;
    let sink = 0.616 + 0.82 + 0.30;
    site.kit.build(
        butler_sink(s.clay, s.steel),
        turned(6.498 - 0.375, 0.8995, sink, -90.0),
    )?;
    // A strip of marble behind the sink, on which the tap stands.
    let strip = rounded_between(
        Vec3::new(-0.2995, 0.60, 0.0),
        Vec3::new(0.2995, 0.8995, 0.146),
        0.002,
    );
    site.kit
        .set(s.marble, strip, turned(6.498, 0.0, sink, -90.0))?;
    site.kit.build(
        tap(0.22, 0.31, s.brass),
        turned(6.498 - 0.07, 0.899, sink, -90.0),
    )?;
    site.solid(Vec3::new(2.33, 0.0, 0.0), Vec3::new(6.5, 0.92, 0.62));
    site.solid(Vec3::new(5.88, 0.0, 0.6), Vec3::new(6.5, 0.92, 3.0));
    // Tiles behind the counters.
    let mut wall = Assembly::new();
    wall.add(
        s.metro,
        rounded_between(
            Vec3::new(2.36, 0.88, -0.004),
            Vec3::new(6.5, 2.02, 0.012),
            0.002,
        ),
    );
    let low = rounded_between(
        Vec3::new(0.013, 0.88, -0.004),
        Vec3::new(1.18, 2.02, 0.0118),
        0.002,
    );
    wall.add(s.metro, low.placed(turned(6.5, 0.0, 0.0, -90.0)));
    let under = rounded_between(
        Vec3::new(1.1805, 0.88, -0.004),
        Vec3::new(2.98, 1.022, 0.0118),
        0.002,
    );
    wall.add(s.metro, under.placed(turned(6.5, 0.0, 0.0, -90.0)));
    let beside = rounded_between(
        Vec3::new(2.675, 1.0225, -0.004),
        Vec3::new(2.98, 2.0195, 0.0118),
        0.002,
    );
    wall.add(s.metro, beside.placed(turned(6.5, 0.0, 0.0, -90.0)));
    site.kit.build(wall, Affine3A::IDENTITY)?;
    // The refrigerator.
    fridge(site, s, at(2.71, 0.0, 0.335))?;
    site.solid(Vec3::new(2.38, 0.0, 0.0), Vec3::new(3.05, 1.6, 0.68));
    // The stove and its hood.
    let middle = 3.075 + 0.50 + 0.46;
    stove(site, s, at(middle, 0.0, 0.002))?;
    // Shelves with plates, bowls and glasses.
    for (y, from, to) in [(1.45, 4.62, 6.44), (1.83, 4.62, 6.44)] {
        site.kit.set(
            s.oak,
            rounded_between(
                Vec3::new(from, y, 0.012),
                Vec3::new(to, y + 0.032, 0.27),
                0.004,
            ),
            Affine3A::IDENTITY,
        )?;
        let mut arms = Assembly::new();
        for x in [from + 0.2, (from + to) / 2.0, to - 0.2] {
            let path = curve(
                &[
                    Vec3::new(x, y - 0.17, 0.018),
                    Vec3::new(x, y - 0.13, 0.06),
                    Vec3::new(x, y - 0.02, 0.20),
                    Vec3::new(x, y - 0.007, 0.23),
                ],
                5,
            );
            arms.add(s.brass, tube(&path, |_| 0.006, 8));
            arms.add(
                s.brass,
                rounded_between(
                    Vec3::new(x - 0.012, y - 0.20, 0.011),
                    Vec3::new(x + 0.012, y - 0.001, 0.0165),
                    0.002,
                ),
            );
        }
        site.kit.build(arms, Affine3A::IDENTITY)?;
    }
    let mut dishes = Assembly::new();
    let mut plates = vec![];
    for i in 0..9 {
        plates.push(at(4.82, 1.4823 + 0.0046 * i as f32, 0.145));
    }
    dishes.copies(s.clay, plate(0.125), plates);
    dishes.copies(
        s.clay,
        bowl(0.085, 0.055),
        (0..5)
            .map(|i| at(5.12, 1.4823 + 0.0135 * i as f32, 0.145))
            .collect(),
    );
    dishes.copies(
        s.cream,
        cup(0.041, 0.083),
        (0..4)
            .map(|i| {
                on(
                    5.37 + 0.115 * i as f32,
                    1.482,
                    0.13 + dice.about(0.02),
                    40.0 + dice.about(30.0),
                )
            })
            .collect(),
    );
    dishes.copies(
        s.cream,
        cup(0.041, 0.083),
        (0..5)
            .map(|i| {
                on(
                    4.75 + 0.112 * i as f32,
                    1.862,
                    0.14 + dice.about(0.02),
                    60.0 + dice.about(30.0),
                )
            })
            .collect(),
    );
    site.kit.build(dishes, Affine3A::IDENTITY)?;
    let mut glasses = vec![];
    for i in 0..6 {
        glasses.push(at(
            5.47 + 0.085 * (i % 3) as f32 + 0.02 * (i / 3) as f32,
            1.8623,
            0.095 + 0.09 * (i / 3) as f32,
        ));
    }
    let model = site.kit.model({
        let mut all = Assembly::new();
        all.copies(s.glass, tumbler(), glasses);
        all.copies(
            s.glass,
            wine_glass(),
            (0..4)
                .map(|i| at(5.83 + 0.095 * i as f32, 1.8623, 0.13))
                .collect(),
        );
        all
    })?;
    site.kit.put(&model, Affine3A::IDENTITY);
    // Jars at the end of the lower shelf.
    for (i, (x, high)) in [(5.92, 0.19), (6.05, 0.16), (6.17, 0.13), (6.28, 0.10)]
        .into_iter()
        .enumerate()
    {
        let skin = [s.cream, s.copper, s.copper, s.copper][i];
        let r = 0.052 - 0.004 * i as f32;
        let jar = [
            [0.0, 0.0],
            [r * 0.96, 0.0],
            [r, 0.004],
            [r, high - 0.02],
            [r * 0.98, high - 0.018],
            [r * 1.02, high - 0.016],
            [r * 1.02, high - 0.004],
            [r * 0.9, high],
            [0.012, high + 0.002],
            [0.010, high + 0.012],
            [0.0, high + 0.014],
        ]
        .map(Vec2::from);
        site.kit
            .set(skin, lathe(&jar, 36, 0.6), at(x, 1.4823, 0.14))?;
    }
    // On the counters.
    let y = 0.90;
    site.kit
        .build(kettle(s.cream, s.walnut), on(3.32, y, 0.30, 215.0))?;
    let block = rounded(Vec3::new(0.42, 0.032, 0.28), 0.006);
    site.kit
        .set(s.walnut, block.at(0.0, 0.016, 0.0), on(4.80, y, 0.33, 8.0))?;
    for (i, (x, z)) in [(4.72, 0.30), (4.80, 0.36), (4.86, 0.29)]
        .into_iter()
        .enumerate()
    {
        site.loose(
            &format!("lemon {}", i + 1),
            one(s.lemon, lemon()),
            on(x, y + 0.032, z, 50.0 * i as f32),
            0.12,
            Vec3::new(0.085, 0.057, 0.057),
        )?;
    }
    site.kit.set(s.olive, bottle(), on(5.10, y, 0.18, 0.0))?;
    site.kit.set(
        s.glass,
        bottle().placed(Affine3A::from_scale(Vec3::new(1.05, 0.82, 1.05))),
        on(5.22, y, 0.22, 0.0),
    )?;
    site.kit.set(s.clay, vase(0.17), on(5.55, y, 0.20, 0.0))?;
    for i in 0..5 {
        let lean = Quat::from_rotation_y(i as f32 * 1.4) * Quat::from_rotation_x(0.20);
        let spoon = Mesh::joined([
            tube(
                &[Vec3::new(0.0, 0.01, 0.0), Vec3::new(0.0, 0.24, 0.0)],
                |_| 0.0045,
                8,
            ),
            globe(0.02)
                .placed(at(0.0, 0.265, 0.0) * Affine3A::from_scale(Vec3::new(1.0, 1.5, 0.35))),
        ]);
        site.kit.set(
            if i % 2 == 0 { s.oak } else { s.walnut },
            spoon,
            Affine3A::from_rotation_translation(lean, Vec3::new(5.55, y + 0.02, 0.20)),
        )?;
    }
    for (i, z) in [2.35, 2.52, 2.69].into_iter().enumerate() {
        site.kit.build(
            flowerpot(0.062, 0.105, s.terracotta, s.earth),
            on(6.36, y, z, 0.0),
        )?;
        plant(
            site,
            s.stem,
            s.bright_leaves,
            potted(Pot::Herb, seed + i as u32),
            at(6.36, y + 0.098, z),
        )?;
    }
    site.kit.set(
        s.terry,
        folded(Vec3::new(0.26, 0.028, 0.18), 2),
        on(6.12, y, 2.62, 95.0),
    )?;
    // The table, laid for four.
    let (tx, tz) = (3.65, 3.35);
    site.kit.build(
        table(Vec3::new(1.9, 0.75, 0.92), turned_leg(0.72, 0.075), s.oak),
        at(tx, 0.0, tz),
    )?;
    site.solid(
        Vec3::new(tx - 0.95, 0.0, tz - 0.46),
        Vec3::new(tx + 0.95, 0.75, tz + 0.46),
    );
    for (x, z, turn) in [
        (-0.46, -0.62, 4.0),
        (0.48, -0.60, -7.0),
        (-0.44, 0.63, 176.0),
        (0.50, 0.74, 200.0),
    ] {
        site.kit
            .build(chair(s.oak, s.leather), turned(tx + x, 0.0, tz + z, turn))?;
    }
    let y = 0.75;
    for (i, (x, z)) in [(-0.46, -0.27), (0.48, -0.27), (-0.46, 0.27), (0.48, 0.27)]
        .into_iter()
        .enumerate()
    {
        let side = if z < 0.0 { 1.0 } else { -1.0 };
        site.kit
            .set(s.clay, plate(0.135), on(tx + x, y, tz + z, 0.0))?;
        site.kit
            .set(s.cream, plate(0.10), on(tx + x, y + 0.0060, tz + z, 0.0))?;
        let p = Vec2::new(tx + x - 0.185 * side, tz + z + 0.12 * side);
        site.loose(
            &format!("wine glass {}", i + 1),
            one(s.glass, wine_glass()),
            on(p.x, y, p.y, 0.0),
            0.15,
            Vec3::new(0.08, 0.21, 0.08),
        )?;
        if i % 2 == 0 {
            site.kit.set(s.wine, wine(), on(p.x, y, p.y, 0.0))?;
        }
        site.kit.set(
            s.glass,
            tumbler(),
            on(p.x - 0.09 * side, y, p.y - 0.02 * side, 0.0),
        )?;
        for (k, d) in [(0, -0.165), (1, 0.165)] {
            let knife = rounded(Vec3::new(0.014 + 0.004 * k as f32, 0.0022, 0.205), 0.0010);
            site.kit
                .set(s.steel, knife, turned(tx + x + d, y + 0.0014, tz + z, 1.5))?;
        }
    }
    site.kit
        .set(s.olive, bottle(), on(tx + 0.02, y, tz - 0.16, 0.0))?;
    bouquet(
        site,
        s,
        on(tx - 0.02, y, tz + 0.06, 0.0),
        11,
        s.lilac,
        seed ^ 0x77,
    )?;
    site.kit
        .set(s.clay, bowl(0.13, 0.075), on(tx + 0.80, y, tz + 0.02, 0.0))?;
    for (i, (x, z)) in [(-0.04, 0.0), (0.04, 0.03), (0.03, -0.045)]
        .into_iter()
        .enumerate()
    {
        site.kit.set(
            if i == 0 { s.lemon } else { s.apple },
            if i == 0 { lemon() } else { apple() },
            on(tx + 0.80 + x, y + 0.018, tz + 0.02 + z, 0.0),
        )?;
    }
    // Bulbs with wires over the table.
    for (i, x) in [-0.6, 0.0, 0.6].into_iter().enumerate() {
        let cord = [0.98, 0.90, 1.02][i];
        site.lamp(
            &format!("kitchen bulb {}", i + 1),
            bare_bulb(cord, s.pane, s.brass),
            (filament(), Bands::of_heat(2_300.0), 470.0),
            at(tx + x, 2.8, tz),
        )?;
    }
    // A clock, a calendar and hooks with a towel.
    site.kit.build(
        wall_clock(0.17, 10.15, s.black, s.enamel, s.black, s.pane),
        turned(1.05, 2.05, 1.35, 90.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.9, 0.62), 0.04, s.oak, s.hills),
        turned(1.05, 1.60, 0.95 - 0.42, 90.0),
    )?;
    site.kit.build(stool(0.62, s.oak), at(5.55, 0.0, 2.25))?;
    site.kit.build(
        flowerpot(0.17, 0.30, s.terracotta, s.earth),
        at(1.42, 0.0, 4.60),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Rubber, seed ^ 9),
        at(1.42, 0.28, 4.60),
    )?;
    Ok(())
}

fn fridge(site: &mut Site, s: &Skins, place: Affine3A) -> Result<(), LightError> {
    let mut all = Assembly::new();
    all.add(
        s.cream,
        rounded_fine(Vec3::new(0.62, 1.50, 0.56), 0.035, 4).at(0.0, 0.82, -0.03),
    );
    all.add(
        s.cream,
        rounded_fine(Vec3::new(0.60, 0.98, 0.075), 0.030, 4).at(0.0, 0.62, 0.292),
    );
    all.add(
        s.cream,
        rounded_fine(Vec3::new(0.60, 0.42, 0.075), 0.030, 4).at(0.0, 1.335, 0.292),
    );
    for (y, high) in [(0.86, 0.24), (1.27, 0.16)] {
        let grip = curve(
            &[
                Vec3::new(-0.24, y - high / 2.0, 0.325),
                Vec3::new(-0.24, y - high / 2.0 + 0.02, 0.36),
                Vec3::new(-0.24, y + high / 2.0 - 0.02, 0.36),
                Vec3::new(-0.24, y + high / 2.0, 0.325),
            ],
            5,
        );
        all.add(s.steel, tube(&grip, |_| 0.008, 12));
    }
    for (x, z) in [(0.26, 0.2), (-0.26, 0.2), (0.26, -0.25), (-0.26, -0.25)] {
        all.add(
            s.black,
            lathe(
                &[[0.0, 0.0], [0.02, 0.0], [0.016, 0.08], [0.0, 0.08]].map(Vec2::from),
                14,
                0.4,
            )
            .at(x, 0.0, z),
        );
    }
    // A bread box and a basket on top.
    all.add(
        s.copper,
        rounded_fine(Vec3::new(0.36, 0.17, 0.22), 0.05, 4).at(-0.08, 1.656, -0.04),
    );
    site.kit.build(all, place)?;
    Ok(())
}

fn stove(site: &mut Site, s: &Skins, place: Affine3A) -> Result<(), LightError> {
    let mut all = Assembly::new();
    let half = 0.455;
    let box_ = |low: [f32; 3], high: [f32; 3], edge: f32| {
        rounded_between(Vec3::from(low), Vec3::from(high), edge)
    };
    all.add(
        s.black,
        box_([-half, 0.09, 0.012], [half, 0.885, 0.60], 0.005),
    );
    all.add(
        s.black,
        box_([-half + 0.03, 0.0, 0.03], [half - 0.03, 0.095, 0.54], 0.003),
    );
    all.add(
        s.steel,
        box_(
            [-half - 0.002, 0.884, 0.013],
            [half + 0.002, 0.905, 0.63],
            0.004,
        ),
    );
    // Two ovens with windows and rails, and knobs above them.
    for (x, wide) in [(-0.145, 0.575), (0.302, 0.285)] {
        all.add(
            s.black,
            box_(
                [x - wide / 2.0, 0.15, 0.59],
                [x + wide / 2.0, 0.72, 0.622],
                0.008,
            ),
        );
        all.add(
            s.brass,
            box_(
                [x - wide / 2.0 + 0.055, 0.30, 0.612],
                [x + wide / 2.0 - 0.055, 0.60, 0.6245],
                0.003,
            ),
        );
        all.add(
            s.black,
            box_(
                [x - wide / 2.0 + 0.068, 0.313, 0.615],
                [x + wide / 2.0 - 0.068, 0.587, 0.6262],
                0.002,
            ),
        );
        let reach = wide / 2.0 - 0.035;
        all.add(
            s.brass,
            tube(
                &[
                    Vec3::new(x - reach, 0.685, 0.668),
                    Vec3::new(x + reach, 0.685, 0.668),
                ],
                |_| 0.009,
                14,
            ),
        );
        for side in [-1.0, 1.0] {
            let end = x + side * (reach - 0.03);
            all.add(
                s.brass,
                tube(
                    &[Vec3::new(end, 0.685, 0.61), Vec3::new(end, 0.685, 0.668)],
                    |_| 0.006,
                    10,
                ),
            );
        }
    }
    for i in 0..7 {
        let x = -0.39 + 0.13 * i as f32;
        all.add(s.brass, knob(0.017).at(x, 0.805, 0.599));
    }
    all.add(
        s.brass,
        tube(
            &[
                Vec3::new(-half, 0.875, 0.652),
                Vec3::new(half, 0.875, 0.652),
            ],
            |_| 0.008,
            14,
        ),
    );
    // Burners with grates.
    for (x, z, r) in [
        (-0.29, 0.19, 0.045),
        (-0.29, 0.44, 0.06),
        (0.0, 0.31, 0.07),
        (0.29, 0.19, 0.06),
        (0.29, 0.44, 0.045),
    ] {
        let burner = [
            [0.0, 0.904],
            [r + 0.012, 0.904],
            [r + 0.010, 0.912],
            [r, 0.915],
            [r, 0.924],
            [r - 0.006, 0.928],
            [0.0, 0.928],
        ]
        .map(Vec2::from);
        all.add(s.iron, lathe(&burner, 28, 0.5).at(x, 0.0, z));
    }
    for x in [-0.29, 0.0, 0.29] {
        for (dx, dz) in [(-0.13, 0.0), (0.13, 0.0)] {
            all.add(
                s.iron,
                box_(
                    [x + dx - 0.006, 0.9045, 0.075 + dz],
                    [x + dx + 0.006, 0.944, 0.575 + dz],
                    0.002,
                ),
            );
        }
        for z in [0.078, 0.19, 0.315, 0.44, 0.565] {
            all.add(
                s.iron,
                box_(
                    [x - 0.129, 0.932, z - 0.005],
                    [x + 0.129, 0.9435, z + 0.005],
                    0.002,
                ),
            );
        }
    }
    site.kit.build(all, place)?;
    let top = 0.9442;
    site.kit.build(
        pot(0.115, 0.14, s.copper, s.brass),
        place * on(-0.29, top, 0.42, 20.0),
    )?;
    site.loose(
        "copper pan",
        pan(0.12, 0.065, s.copper, s.brass),
        place * on(0.29, top, 0.42, 65.0),
        1.4,
        Vec3::new(0.24, 0.07, 0.24),
    )?;
    site.kit.build(
        kettle(s.copper, s.brass),
        place * on(0.02, top, 0.29, 150.0),
    )?;
    // A hood of plaster with a shelf of oak, and a rail with pans below it.
    let ring = |y: f32, x: f32, z: f32| Ring::new(y, x, z, 0.004).moved(0.0, z / 2.0 - 0.002);
    let hood = [
        Ring::point(1.78).moved(0.0, 0.25),
        ring(1.78, 1.06, 0.52),
        ring(1.90, 1.06, 0.52),
        ring(2.04, 0.90, 0.44),
        ring(2.30, 0.66, 0.36),
        ring(2.62, 0.52, 0.32),
        ring(2.799, 0.52, 0.32),
        Ring::point(2.799).moved(0.0, 0.16),
    ];
    let mut above = Assembly::new();
    above.add(s.white, loft(&hood, 2, 0.35));
    above.add(
        s.old_oak,
        box_([-0.56, 1.80, -0.001], [0.56, 1.875, 0.555], 0.005),
    );
    let y = 1.62;
    above.add(
        s.brass,
        tube(
            &[Vec3::new(-0.52, y, 0.055), Vec3::new(0.52, y, 0.055)],
            |_| 0.008,
            14,
        ),
    );
    for x in [-0.45, 0.45] {
        above.add(
            s.brass,
            tube(
                &[Vec3::new(x, y, 0.004), Vec3::new(x, y, 0.055)],
                |_| 0.006,
                10,
            ),
        );
    }
    site.kit.build(above, place)?;
    for (i, (x, r)) in [
        (-0.40, 0.055),
        (-0.235, 0.07),
        (-0.03, 0.085),
        (0.205, 0.10),
        (0.43, 0.065),
    ]
    .into_iter()
    .enumerate()
    {
        // They hang from the rings at the ends of their handles.
        let long = r + 0.232;
        let hang = Affine3A::from_rotation_translation(
            Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2),
            Vec3::new(x + 0.075, y - 0.012 + long, 0.045),
        );
        let turn = hang * Affine3A::from_translation(Vec3::ZERO);
        let mut one = pan(r, 0.055, s.copper, s.brass).moved_by(at(0.0, 0.0, 0.0));
        let hook = curve(
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.012, 0.010, 0.0),
                Vec3::new(0.0, 0.021, 0.0),
                Vec3::new(-0.010, 0.012, 0.0),
            ],
            4,
        );
        one.add(
            s.brass,
            tube(&hook, |_| 0.0016, 6).placed(Affine3A::from_translation(Vec3::new(
                long - 0.011,
                0.073,
                0.0,
            ))),
        );
        // Down along the wall: the handle up, the inside of the pan towards the wall.
        let down = place
            * Affine3A::from_translation(Vec3::new(x, y - 0.012, 0.068))
            * Affine3A::from_mat3(glam::Mat3::from_cols(Vec3::Y, Vec3::NEG_Z, Vec3::NEG_X))
            * at(-long + 0.011, -0.055, 0.0);
        debug_assert!(turn.is_finite());
        site.kit.build(one, down)?;
        debug_assert!(i < 5);
    }
    let strip = rounded(Vec3::new(0.5, 0.006, 0.03), 0.002).inside_out();
    debug_assert!(!strip.faces.is_empty());
    // A lamp in the hood.
    let lens = disc(0.035, 12).placed(Affine3A::from_rotation_x(std::f32::consts::PI));
    let lights = vec![at(-0.25, 1.7965, 0.27), at(0.25, 1.7965, 0.27)];
    let area = 2.0 * lens.area();
    site.glow(
        "stove light",
        (lens, lights, area),
        (Bands::of_heat(3_000.0), 500.0),
        place,
        place.transform_point3(Vec3::new(0.0, 1.78, 0.27)),
    )?;
    Ok(())
}

fn hall(site: &mut Site, s: &Skins, _: &Gaps, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 300);
    let carpet = thick_sheet([12, 24], Vec2::new(1.2, 2.6), 0.008, |p| {
        Vec3::new((p.x - 0.5) * 1.2, 0.0085, -(p.y - 0.5) * 2.6)
    });
    site.kit
        .set(s.small_rug, carpet, turned(-1.15, 0.0, -2.75, 2.0))?;
    // A chest with a mirror, a lamp and a bowl for the keys.
    let (x, z) = (-2.19, -1.72);
    let mut chest = Assembly::new();
    chest.add(
        s.walnut,
        rounded_between(
            Vec3::new(-0.52, 0.14, -0.20),
            Vec3::new(0.52, 0.80, 0.18),
            0.003,
        ),
    );
    chest.add(
        s.walnut,
        rounded_between(
            Vec3::new(-0.55, 0.80, -0.205),
            Vec3::new(0.55, 0.826, 0.215),
            0.006,
        ),
    );
    for (i, y) in [0.255, 0.475, 0.69].into_iter().enumerate() {
        chest.include(
            panel_front(Vec2::new(1.0, [0.21, 0.21, 0.20][i]), s.walnut),
            at(0.0, y, 0.196),
        );
        for x in [-0.3, 0.3] {
            chest.add(s.brass, cup_handle().at(x, y, 0.1935));
        }
    }
    for (x, z) in [(0.48, 0.14), (-0.48, 0.14), (0.48, -0.16), (-0.48, -0.16)] {
        chest.add(s.walnut, tapered_leg(0.145, 0.05).at(x, 0.0, z));
    }
    site.kit.build(chest, turned(x, 0.0, z, 90.0))?;
    site.solid(
        Vec3::new(-2.4, 0.0, z - 0.55),
        Vec3::new(-1.97, 0.83, z + 0.55),
    );
    site.kit.build(
        framed(Vec2::new(0.62, 0.95), 0.06, s.brass, s.silver),
        turned(-2.4, 1.55, z, 90.0),
    )?;
    site.lamp(
        "hall lamp",
        shaded_lamp(0.52, s.copper, s.shade, s.brass),
        (globe(0.028), Bands::of_heat(2_700.0), 450.0),
        on(x, 0.826, z - 0.33, 0.0),
    )?;
    site.kit.set(
        s.copper,
        bowl(0.095, 0.045),
        on(x + 0.02, 0.826, z + 0.12, 0.0),
    )?;
    bouquet(site, s, on(x, 0.826, z + 0.38, 0.0), 7, s.rose, seed ^ 0x3a)?;
    // A stand for umbrellas, and hooks with coats would hang here; a bench below the window.
    let mut bench = Assembly::new();
    bench.add(
        s.oak,
        rounded(Vec3::new(1.05, 0.036, 0.34), 0.006).at(0.0, 0.445, 0.0),
    );
    for (x, z) in [(0.46, 0.12), (-0.46, 0.12), (0.46, -0.12), (-0.46, -0.12)] {
        bench.add(s.oak, turned_leg(0.43, 0.045).at(x, 0.0, z));
    }
    bench.add(
        s.oak,
        rounded(Vec3::new(0.92, 0.06, 0.02), 0.002).at(0.0, 0.39, 0.12),
    );
    bench.add(
        s.oak,
        rounded(Vec3::new(0.92, 0.06, 0.02), 0.002).at(0.0, 0.39, -0.12),
    );
    bench.add(
        s.ochre,
        cushion(Vec3::new(0.40, 0.11, 0.40), 1.0, 7).at(-0.26, 0.522, 0.0),
    );
    site.kit.build(bench, turned(-2.20, 0.0, -3.2, 90.0))?;
    site.solid(Vec3::new(-2.4, 0.0, -3.75), Vec3::new(-2.02, 0.47, -2.65));
    let mut stand = Assembly::new();
    stand.add(
        s.brass,
        shell(
            &[
                Vec2::ZERO,
                Vec2::new(0.10, 0.0),
                Vec2::new(0.105, 0.01),
                Vec2::new(0.115, 0.52),
                Vec2::new(0.12, 0.53),
            ],
            0.002,
            36,
            0.6,
        ),
    );
    for (i, skin) in [s.wool, s.iron, s.leather].into_iter().enumerate() {
        let lean = Affine3A::from_rotation_y(i as f32 * 2.3)
            * leaning(Vec3::new(0.0, 0.01, 0.0), 0.0, 6.5);
        let body = [
            [0.0, 0.0],
            [0.006, 0.0],
            [0.007, 0.06],
            [0.030, 0.42],
            [0.026, 0.66],
            [0.010, 0.70],
            [0.007, 0.86],
            [0.0, 0.86],
        ]
        .map(Vec2::from);
        stand.add(skin, lathe(&body, 14, 0.9).placed(lean));
        let handle = curve(
            &[
                Vec3::new(0.0, 0.84, 0.0),
                Vec3::new(0.0, 0.92, 0.0),
                Vec3::new(0.035, 0.955, 0.0),
                Vec3::new(0.07, 0.91, 0.0),
            ],
            5,
        );
        stand.add(s.walnut, tube(&handle, |_| 0.010, 10).placed(lean));
    }
    site.kit.build(stand, at(-0.25, 0.0, -4.78))?;
    // Pictures up the stairs.
    for (i, (y, z, skin, size)) in [
        (2.25, -2.0, s.hills, Vec2::new(0.9, 0.62)),
        (3.15, -3.05, s.lake, Vec2::new(0.7, 0.5)),
        (4.85, -2.35, s.flowers, Vec2::new(0.55, 0.7)),
    ]
    .into_iter()
    .enumerate()
    {
        site.kit.build(
            framed(
                size,
                0.045 + 0.01 * i as f32,
                if i == 1 { s.walnut } else { s.brass },
                skin,
            ),
            turned(2.4, y, z, -90.0),
        )?;
    }
    site.kit.build(
        framed(Vec2::new(1.3, 0.85), 0.05, s.walnut, s.sea),
        at(-0.02, 4.75, -0.15) * Affine3A::from_rotation_y(std::f32::consts::PI),
    )?;
    // The chandelier hangs from a beam below the skylight.
    let mut beam = Assembly::new();
    beam.add(
        s.trim,
        rounded(Vec3::new(2.02, 0.07, 0.07), 0.004).at(0.0, 6.06, -2.57),
    );
    site.kit.build(beam, Affine3A::IDENTITY)?;
    let bulbs = chandelier(8, 0.42, 1.9, s.brass, s.wax, s.wax);
    site.lamp(
        "chandelier",
        bulbs,
        (flame(), Bands::of_heat(2_500.0), 1_900.0),
        at(-0.55, 6.03, -2.57),
    )?;
    // Upstairs: a small table with a paper lantern on it, and a plant.
    site.kit.build(
        round_table(0.24, 0.62, s.walnut, s.brass),
        at(-2.08, UP, -0.86),
    )?;
    site.lamp(
        "gallery lamp",
        lantern(0.17, s.washi, s.iron),
        (globe(0.028), Bands::of_heat(2_700.0), 380.0),
        at(-2.08, UP + 0.62 + 0.166, -0.86),
    )?;
    site.solid(Vec3::new(-2.3, UP, -1.1), Vec3::new(-1.86, UP + 0.7, -0.62));
    site.kit.build(
        flowerpot(0.13, 0.22, s.terracotta, s.earth),
        at(0.55, UP, -0.40),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Fern, seed ^ 4),
        at(0.55, UP + 0.205, -0.40),
    )?;
    site.solid(Vec3::new(0.40, UP, -0.55), Vec3::new(0.70, UP + 0.6, -0.25));
    site.loose(
        "letter",
        {
            let mut all = Assembly::new();
            all.add(s.letter, page(Vec2::new(0.21, 0.15), 8));
            all
        },
        on(x + 0.06, 0.8265, z - 0.08, 74.0 + dice.about(10.0)),
        0.005,
        Vec3::new(0.21, 0.004, 0.15),
    )?;
    Ok(())
}

fn study(site: &mut Site, s: &Skins, _: &Gaps, seed: u32) -> Result<(), LightError> {
    let mut dice = Dice::new(seed ^ 400);
    let floor = UP;
    // Bookcases along the west and part of the north.
    for (i, (place, wide)) in [
        (turned(-6.5 + 0.172, floor, 0.90, 90.0), 1.62),
        (turned(-6.5 + 0.172, floor, 2.52, 90.0), 1.62),
        (turned(-6.5 + 0.172, floor, 4.14, 90.0), 1.62),
        (turned(-5.32, floor, 0.172, 0.0), 1.60),
        (turned(-3.72, floor, 0.172, 0.0), 1.60),
    ]
    .into_iter()
    .enumerate()
    {
        let (case, rooms) = bookcase(Vec3::new(wide - 0.002, 2.25, 0.34), 7, s.walnut);
        site.kit.build(case, place)?;
        for (j, (y, room)) in rooms.iter().enumerate() {
            let full = [0.99, 0.97, 0.90, 0.99, 0.82, 0.96, 0.93, 0.70, 0.98][(3 * i + 2 * j) % 9];
            let row = books_row(
                wide - 0.06,
                *room,
                0.28,
                full,
                seed + 500 + (10 * i + j) as u32,
                s.books,
                s.paper,
            );
            site.kit.build(row, place * at(0.0, *y, 0.13))?;
        }
    }
    site.solid(
        Vec3::new(-6.5, floor, 0.0),
        Vec3::new(-6.14, floor + 2.3, 4.95),
    );
    site.solid(
        Vec3::new(-6.14, floor, 0.0),
        Vec3::new(-2.92, floor + 2.3, 0.36),
    );
    // The desk at the middle window.
    let (x, z) = (-2.85, 4.42);
    let place = turned(x, floor, z, 180.0);
    let mut desk = Assembly::new();
    desk.add(
        s.walnut,
        rounded_between(
            Vec3::new(-0.80, 0.725, -0.38),
            Vec3::new(0.80, 0.757, 0.38),
            0.006,
        ),
    );
    desk.add(
        s.green_leather,
        rounded_between(
            Vec3::new(-0.44, 0.75, -0.28),
            Vec3::new(0.44, 0.7585, 0.30),
            0.001,
        ),
    );
    for side in [-1.0, 1.0] {
        let x = side * 0.555;
        desk.add(
            s.walnut,
            rounded_between(
                Vec3::new(x - 0.215, 0.08, -0.35),
                Vec3::new(x + 0.215, 0.7255, 0.325),
                0.003,
            ),
        );
        desk.add(
            s.walnut,
            rounded_between(
                Vec3::new(x - 0.205, 0.0, -0.33),
                Vec3::new(x + 0.205, 0.081, 0.29),
                0.003,
            ),
        );
        for (y, high) in [(0.245, 0.30), (0.485, 0.165), (0.645, 0.135)] {
            desk.include(
                panel_front(Vec2::new(0.40, high), s.walnut),
                at(x, y, 0.3425),
            );
            desk.add(s.brass, knob(0.012).at(x, y, 0.3425));
        }
    }
    desk.add(
        s.walnut,
        rounded_between(
            Vec3::new(-0.35, 0.64, -0.33),
            Vec3::new(0.35, 0.7256, -0.31),
            0.002,
        ),
    );
    site.kit.build(desk, place)?;
    site.solid(
        Vec3::new(x - 0.8, floor, z - 0.38),
        Vec3::new(x + 0.8, floor + 0.76, 5.0),
    );
    let top = floor + 0.757;
    site.lamp(
        "desk lamp",
        desk_lamp(s.green, s.enamel, s.steel),
        (globe(0.026), Bands::of_heat(2_800.0), 600.0),
        on(x + 0.60, top, z + 0.12, 200.0),
    )?;
    // A prism on a small stand in the Sun.
    let mut stand = Assembly::new();
    stand.add(
        s.brass,
        lathe(
            &[
                [0.0, 0.0],
                [0.040, 0.0],
                [0.042, 0.004],
                [0.034, 0.010],
                [0.008, 0.016],
                [0.006, 0.11],
                [0.010, 0.118],
                [0.0, 0.119],
            ]
            .map(Vec2::from),
            32,
            0.6,
        ),
    );
    stand.add(
        s.brass,
        rounded(Vec3::new(0.085, 0.004, 0.045), 0.0015).at(0.0, 0.1205, 0.0),
    );
    site.kit.build(stand, on(x + 0.10, top, z + 0.17, 12.0))?;
    site.loose(
        "prism",
        one(s.glass, prism(0.045, 0.11)),
        on(x + 0.10, top + 0.1225, z + 0.17, 12.0),
        0.25,
        Vec3::new(0.11, 0.039, 0.045),
    )?;
    let y = top + 0.0015;
    site.kit.build(
        open_book(s.print, s.leather),
        on(x - 0.02, y, z - 0.10, 176.0),
    )?;
    for (i, (dx, dz, turn, skin)) in [
        (-0.30, -0.12, 168.0, s.letter),
        (-0.27, -0.08, 187.0, s.print),
        (0.33, -0.18, 199.0, s.letter),
    ]
    .into_iter()
    .enumerate()
    {
        site.kit.set(
            skin,
            page(Vec2::new(0.21, 0.297), i as u32),
            turned(x + dx, y + 0.0003 + 0.0016 * i as f32, z + dz, turn),
        )?;
    }
    site.loose(
        "brass weight",
        one(
            s.brass,
            lathe(
                &[
                    [0.0, 0.0],
                    [0.028, 0.0],
                    [0.030, 0.003],
                    [0.030, 0.018],
                    [0.026, 0.022],
                    [0.010, 0.024],
                    [0.008, 0.034],
                    [0.013, 0.040],
                    [0.0, 0.046],
                ]
                .map(Vec2::from),
                28,
                0.6,
            ),
        ),
        on(x - 0.33, y + 0.016, z - 0.02, 0.0),
        0.6,
        Vec3::new(0.06, 0.046, 0.06),
    )?;
    let mut inkwell = Assembly::new();
    inkwell.add(
        s.glass,
        shell(
            &[
                Vec2::ZERO,
                Vec2::new(0.026, 0.0),
                Vec2::new(0.028, 0.004),
                Vec2::new(0.028, 0.030),
                Vec2::new(0.016, 0.040),
                Vec2::new(0.016, 0.050),
            ],
            0.005,
            28,
            0.6,
        ),
    );
    site.kit.build(inkwell, on(x - 0.56, top, z + 0.14, 0.0))?;
    site.kit.build(
        earth_globe(s.lake, s.walnut, s.brass),
        on(x - 0.60, top, z - 0.14, 40.0),
    )?;
    for (i, which) in [12_u32, 88, 45].into_iter().enumerate() {
        let size = Vec3::new(
            0.030 + 0.006 * i as f32,
            0.23 - 0.02 * i as f32,
            0.16 - 0.012 * i as f32,
        );
        let y = top + [0.0, 0.0305, 0.067][i];
        site.kit.build(
            lying_book(size, which, s.books, s.paper),
            on(x + 0.56, y, z - 0.18, [8.0, -6.0, 17.0][i]),
        )?;
    }
    // A chair for the desk, and one to read in, with a lamp.
    site.kit.build(
        chair(s.walnut, s.green_leather),
        turned(x - 0.02, floor, z - 0.72, 12.0),
    )?;
    site.kit.build(
        armchair(s.leather, s.walnut, seed ^ 15),
        turned(-5.02, floor + 0.009, 1.35, 52.0),
    )?;
    site.solid(
        Vec3::new(-5.4, floor, 0.98),
        Vec3::new(-4.62, floor + 0.9, 1.74),
    );
    let round = Rug {
        size: Vec2::ZERO,
        colours: [[0; 3]; 5],
        reflects: 0.0,
    };
    debug_assert!(round.size == Vec2::ZERO);
    let carpet = thick_sheet([16, 12], Vec2::new(2.6, 1.2), 0.008, |p| {
        Vec3::new((p.x - 0.5) * 1.75, 0.0085, -(p.y - 0.5) * 2.55)
    });
    let mut carpet = carpet;
    for (place, point) in carpet.places.iter_mut().zip(&carpet.points) {
        *place = Vec2::new((point.x / 1.75 + 0.5) * 1.2, (point.z / 2.55 + 0.5) * 2.6);
    }
    site.kit
        .set(s.small_rug, carpet, turned(-4.0, floor, 2.55, 84.0))?;
    site.kit.build(
        round_table(0.25, 0.55, s.walnut, s.brass),
        at(-4.32, floor + 0.0088, 0.86),
    )?;
    site.loose(
        "cup",
        one(s.clay, cup(0.041, 0.08)),
        on(-4.36, floor + 0.559, 0.90, 130.0),
        0.3,
        Vec3::new(0.09, 0.08, 0.09),
    )?;
    site.lamp(
        "reading lamp",
        shaded_lamp(1.5, s.iron, s.shade, s.brass),
        (globe(0.030), Bands::of_heat(2_700.0), 700.0),
        at(-5.72, floor, 0.80),
    )?;
    // A lantern of paper in the middle, and pictures and a plant at the east.
    site.lamp(
        "paper lantern",
        lantern(0.26, s.washi, s.iron),
        (globe(0.032), Bands::of_heat(2_700.0), 1_000.0),
        at(-3.6, 5.10, 2.45),
    )?;
    site.kit.set(
        s.iron,
        tube(
            &[Vec3::new(-3.6, 5.36, 2.45), Vec3::new(-3.6, 5.749, 2.45)],
            |_| 0.0025,
            6,
        ),
        Affine3A::IDENTITY,
    )?;
    site.kit.build(
        framed(Vec2::new(0.8, 1.0), 0.045, s.oak, s.shapes),
        turned(-0.1, floor + 1.55, 1.6, -90.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.9, 0.62), 0.05, s.brass, s.hills),
        turned(-0.1, floor + 1.62, 3.0, -90.0),
    )?;
    let mut sideboard = Assembly::new();
    sideboard.add(
        s.oak,
        rounded_between(
            Vec3::new(-0.80, 0.12, -0.20),
            Vec3::new(0.80, 0.70, 0.19),
            0.004,
        ),
    );
    for i in 0..3 {
        let x = -0.53 + 0.53 * i as f32;
        sideboard.include(
            panel_front(Vec2::new(0.52, 0.55), s.oak),
            at(x, 0.41, 0.206),
        );
        sideboard.add(s.brass, knob(0.012).at(x + 0.20, 0.50, 0.206));
    }
    for (x, z) in [(0.74, 0.14), (-0.74, 0.14), (0.74, -0.15), (-0.74, -0.15)] {
        sideboard.add(s.oak, tapered_leg(0.125, 0.045).at(x, 0.0, z));
    }
    site.kit
        .build(sideboard, turned(-0.30, floor, 2.35, -90.0))?;
    site.solid(
        Vec3::new(-0.52, floor, 1.55),
        Vec3::new(-0.1, floor + 0.7, 3.15),
    );
    let y = floor + 0.70;
    site.kit
        .build(candlestick(0.22, s.brass), on(-0.32, y, 2.95, 0.0))?;
    site.lamp(
        "study candle",
        candle(0.16, 0.0105, s.wax, s.iron, seed ^ 8),
        (flame(), Bands::of_heat(1_850.0), 12.0),
        at(-0.32, y + 0.215, 2.95),
    )?;
    site.kit.set(s.green, vase(0.30), on(-0.31, y, 1.80, 0.0))?;
    let row = books_row(0.46, 0.4, 0.22, 1.0, seed ^ 0x66, s.books, s.paper);
    site.kit
        .build(row, turned(-0.36, y + 0.0002, 2.35, -90.0))?;
    site.kit.build(
        flowerpot(0.16, 0.28, s.terracotta, s.earth),
        at(-0.42, floor, 0.45 + dice.about(0.01)),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Sword, seed ^ 6),
        at(-0.42, floor + 0.26, 0.45),
    )?;
    site.solid(
        Vec3::new(-0.6, floor, 0.28),
        Vec3::new(-0.25, floor + 0.8, 0.62),
    );
    Ok(())
}

fn bath(site: &mut Site, s: &Skins, gaps: &Gaps, seed: u32) -> Result<(), LightError> {
    let floor = UP;
    // Tiles up to 1.25 m, with a rail of marble on them.
    let mut wall = Assembly::new();
    let high = 1.24;
    for side in Side::ALL {
        let (from, to) = match side {
            Side::North | Side::South => (BATH.low.x, BATH.high.x),
            _ => (BATH.low.z + 0.012, BATH.high.z - 0.012),
        };
        // Pieces between and below the openings.
        let mut open: Vec<(f32, f32, f32)> = gaps
            .bath
            .iter()
            .filter(|gap| gap.side == side)
            .map(|gap| {
                let margin = if gap.sill > 0.0 { 0.11 } else { 0.080 };
                (
                    gap.middle - gap.size.x / 2.0 - margin,
                    gap.middle + gap.size.x / 2.0 + margin,
                    gap.sill,
                )
            })
            .collect();
        open.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut pieces = vec![];
        let mut start = from;
        for (a, b, sill) in open {
            pieces.push((start, a, high));
            if sill > 0.0 {
                pieces.push((a, b, sill - 0.097));
            }
            start = b;
        }
        pieces.push((start, to, high));
        for (a, b, up) in pieces {
            let (p, q) = (BATH.at(side, a, 0.0), BATH.at(side, b, 0.0));
            let (p, q) = (Vec3::from(p.translation), Vec3::from(q.translation));
            let middle = (p + q) / 2.0;
            let place = turned(middle.x, floor, middle.z, side.turn());
            let long = b - a;
            let tiles = rounded_between(
                Vec3::new(-long / 2.0, 0.0, -0.004),
                Vec3::new(long / 2.0, up, 0.012),
                0.0015,
            );
            wall.add(s.metro, tiles.shifted(Vec2::new(a, 0.0)).placed(place));
            if up == high {
                let rail = rounded_between(
                    Vec3::new(-long / 2.0 + 0.0006, up, -0.003),
                    Vec3::new(long / 2.0 - 0.0006, up + 0.022, 0.024),
                    0.004,
                );
                wall.add(s.marble, rail.placed(place));
            }
        }
    }
    site.kit.build(wall, Affine3A::IDENTITY)?;
    // The tub in the light of the windows.
    let (tub, water) = bathtub(s.green, s.enamel, s.brass);
    let place = turned(4.55, floor, 3.55, 8.0);
    site.kit.build(tub, place)?;
    site.kit.set(s.water, water, place)?;
    site.solid(
        Vec3::new(3.7, floor, 3.12),
        Vec3::new(5.42, floor + 0.62, 3.98),
    );
    // Its tap stands on the floor.
    let mut stand = Assembly::new();
    for x in [-0.075, 0.075] {
        stand.add(
            s.brass,
            tube(
                &[Vec3::new(x, 0.0, 0.0), Vec3::new(x, 0.70, 0.0)],
                |_| 0.0125,
                14,
            ),
        );
        stand.add(
            s.brass,
            lathe(
                &[
                    [0.0, 0.0],
                    [0.034, 0.0],
                    [0.034, 0.005],
                    [0.016, 0.014],
                    [0.0, 0.014],
                ]
                .map(Vec2::from),
                24,
                0.5,
            )
            .at(x, 0.0, 0.0),
        );
        stand.add(
            s.brass,
            knob(0.02)
                .at(x, 0.69, 0.006)
                .placed(turned(0.0, 0.0, 0.0, 0.0)),
        );
    }
    stand.add(
        s.brass,
        tube(
            &[Vec3::new(-0.10, 0.66, 0.0), Vec3::new(0.10, 0.66, 0.0)],
            |_| 0.016,
            16,
        ),
    );
    let spout = curve(
        &[
            Vec3::new(0.0, 0.66, 0.0),
            Vec3::new(0.0, 0.72, 0.02),
            Vec3::new(0.0, 0.80, 0.06),
            Vec3::new(0.0, 0.82, 0.14),
            Vec3::new(0.0, 0.76, 0.19),
            Vec3::new(0.0, 0.73, 0.192),
        ],
        5,
    );
    stand.add(s.brass, tube(&spout, |_| 0.012, 16));
    site.kit.build(stand, turned(4.55, floor, 3.04, 0.0))?;
    // Two basins with mirrors and lamps.
    for (i, x) in [3.35, 4.35].into_iter().enumerate() {
        site.kit
            .build(washbasin(s.clay, s.brass), at(x, floor, 0.0125))?;
        site.solid(
            Vec3::new(x - 0.3, floor, 0.0),
            Vec3::new(x + 0.3, floor + 0.82, 0.5),
        );
        site.kit.build(
            framed(Vec2::new(0.56, 0.80), 0.045, s.brass, s.silver),
            at(x, floor + 1.78, 0.0),
        )?;
        let mut glass = one(s.glass, tumbler());
        for (k, skin) in [s.wool, s.apple].into_iter().enumerate() {
            let lean = leaning(Vec3::new(0.0, 0.012, 0.0), 80.0 * k as f32, 9.0);
            glass.add(
                skin,
                tube(&[Vec3::ZERO, Vec3::Y * 0.165], |_| 0.0032, 8).placed(lean),
            );
        }
        site.kit
            .build(glass, on(x + 0.235, floor + 0.8095, 0.075, 0.0))?;
        site.loose(
            &format!("soap {}", i + 1),
            one(
                s.wax,
                rounded_fine(Vec3::new(0.075, 0.026, 0.05), 0.011, 3).at(0.0, 0.013, 0.0),
            ),
            on(x - 0.235, floor + 0.8095, 0.09, 20.0),
            0.1,
            Vec3::new(0.075, 0.026, 0.05),
        )?;
    }
    for (i, x) in [2.85, 3.85, 4.85].into_iter().enumerate() {
        site.lamp(
            &format!("bathroom lamp {}", i + 1),
            sconce(s.brass, s.milk),
            (globe(0.024), Bands::of_heat(2_900.0), 420.0),
            at(x, floor + 1.68, 0.0),
        )?;
    }
    // A shower behind glass in the corner at the east.
    let mut shower = Assembly::new();
    shower.add(
        s.pane,
        Mesh::wall(Vec2::new(1.0, 2.0), 1.0).placed(turned(5.42, floor + 1.03, 0.52, 90.0)),
    );
    for (a, b) in [
        (Vec3::new(5.42, 0.03, 0.0), Vec3::new(5.42, 0.03, 1.02)),
        (Vec3::new(5.42, 2.03, 0.0), Vec3::new(5.42, 2.03, 1.02)),
        (Vec3::new(5.42, 0.03, 1.02), Vec3::new(5.42, 2.03, 1.02)),
        (Vec3::new(5.42, 2.03, 1.02), Vec3::new(6.5, 2.03, 1.02)),
    ] {
        shower.add(
            s.brass,
            tube(&[a + Vec3::Y * floor, b + Vec3::Y * floor], |_| 0.009, 10),
        );
    }
    shower.add(
        s.marble,
        rounded_between(
            Vec3::new(5.40, floor, 0.012),
            Vec3::new(6.488, floor + 0.028, 1.05),
            0.006,
        ),
    );
    let pipe = curve(
        &[
            Vec3::new(5.96, floor + 1.05, 0.045),
            Vec3::new(5.96, floor + 1.6, 0.045),
            Vec3::new(5.96, floor + 2.1, 0.045),
            Vec3::new(5.96, floor + 2.22, 0.12),
            Vec3::new(5.96, floor + 2.22, 0.36),
            Vec3::new(5.96, floor + 2.18, 0.43),
        ],
        6,
    );
    shower.add(s.brass, tube(&pipe, |_| 0.0095, 14));
    let head = [
        [0.0, 0.0],
        [0.108, 0.0],
        [0.110, 0.003],
        [0.108, 0.010],
        [0.030, 0.022],
        [0.014, 0.05],
        [0.0, 0.05],
    ]
    .map(Vec2::from);
    shower.add(s.brass, lathe(&head, 40, 0.5).at(5.96, floor + 2.125, 0.43));
    shower.add(
        s.brass,
        tube(
            &[
                Vec3::new(5.84, floor + 1.05, 0.045),
                Vec3::new(6.08, floor + 1.05, 0.045),
            ],
            |_| 0.017,
            16,
        ),
    );
    for x in [5.82, 6.10] {
        shower.add(s.brass, knob(0.02).at(x, floor + 1.05, 0.050));
        shower.add(
            s.brass,
            tube(
                &[
                    Vec3::new(x, floor + 1.05, 0.008),
                    Vec3::new(x, floor + 1.05, 0.05),
                ],
                |_| 0.012,
                14,
            ),
        );
    }
    site.kit.build(shower, Affine3A::IDENTITY)?;
    site.solid(
        Vec3::new(5.40, floor, 0.0),
        Vec3::new(5.44, floor + 2.0, 1.02),
    );
    // Towels, a stool with a candle, a plant, a rug.
    let mut rail = Assembly::new();
    let (z, y) = (1.35, floor + 1.42);
    rail.add(
        s.brass,
        tube(
            &[Vec3::new(0.12, y, z - 0.36), Vec3::new(0.12, y, z + 0.36)],
            |_| 0.009,
            14,
        ),
    );
    for dz in [-0.33, 0.33] {
        rail.add(
            s.brass,
            tube(
                &[Vec3::new(0.045, y, z + dz), Vec3::new(0.12, y, z + dz)],
                |_| 0.007,
                10,
            ),
        );
        rail.add(
            s.brass,
            rounded(Vec3::new(0.012, 0.05, 0.05), 0.004).at(0.055, y, z + dz),
        );
    }
    site.kit.build(rail, Affine3A::IDENTITY)?;
    site.kit.set(
        s.terry,
        towel(Vec2::new(0.50, 1.25), 0.0145, seed ^ 2),
        turned(0.12, y, z, 90.0),
    )?;
    let mut cabinet = Assembly::new();
    cabinet.add(
        s.oak,
        rounded_between(
            Vec3::new(-0.42, 0.10, -0.18),
            Vec3::new(0.42, 0.78, 0.17),
            0.004,
        ),
    );
    cabinet.add(
        s.marble,
        rounded_between(
            Vec3::new(-0.44, 0.78, -0.185),
            Vec3::new(0.44, 0.80, 0.205),
            0.003,
        ),
    );
    for x in [-0.21, 0.21] {
        cabinet.include(
            panel_front(Vec2::new(0.41, 0.66), s.oak),
            at(x, 0.44, 0.192),
        );
        cabinet.add(
            s.brass,
            knob(0.012).at(x - 0.16 * f32::signum(x), 0.50, 0.192),
        );
    }
    for (x, z) in [(0.38, 0.13), (-0.38, 0.13), (0.38, -0.14), (-0.38, -0.14)] {
        cabinet.add(s.oak, tapered_leg(0.105, 0.045).at(x, 0.0, z));
    }
    site.kit
        .build(cabinet, turned(0.05 + 0.20, floor, 3.2, 90.0))?;
    site.solid(
        Vec3::new(0.05, floor, 2.75),
        Vec3::new(0.46, floor + 0.8, 3.65),
    );
    let top = floor + 0.80;
    site.kit.set(
        s.terry,
        folded(Vec3::new(0.32, 0.20, 0.24), 4),
        on(0.25, top, 2.98, 90.0),
    )?;
    site.kit.set(
        s.glass,
        bottle().placed(Affine3A::from_scale(Vec3::new(1.0, 0.7, 1.0))),
        on(0.22, top, 3.32, 0.0),
    )?;
    site.kit.set(
        s.olive,
        bottle().placed(Affine3A::from_scale(Vec3::new(0.8, 0.55, 0.8))),
        on(0.29, top, 3.42, 0.0),
    )?;
    site.kit.build(
        framed(Vec2::new(0.7, 0.5), 0.04, s.oak, s.lake),
        turned(0.05, floor + 1.72, 3.2, 90.0),
    )?;
    site.kit.build(stool(0.46, s.oak), at(3.46, floor, 3.42))?;
    let y = floor + 0.4515;
    site.lamp(
        "bath candle",
        candle(0.075, 0.030, s.wax, s.iron, seed ^ 12),
        (flame(), Bands::of_heat(1_850.0), 12.0),
        on(3.42, y, 3.38, 0.0),
    )?;
    site.kit.set(
        s.terry,
        folded(Vec3::new(0.15, 0.035, 0.12), 2),
        on(3.51, y, 3.48, 30.0),
    )?;
    site.kit.build(
        flowerpot(0.16, 0.28, s.cream, s.earth),
        at(6.12, floor, 4.55),
    )?;
    plant(
        site,
        s.stem,
        s.leaves,
        potted(Pot::Fern, seed ^ 16),
        at(6.12, floor + 0.265, 4.55),
    )?;
    site.solid(
        Vec3::new(5.95, floor, 4.38),
        Vec3::new(6.3, floor + 0.5, 4.72),
    );
    let mat = soft(Vec3::new(0.85, 0.018, 0.55), 0.008, 0.003, 3).at(0.0, 0.0092, 0.0);
    site.kit.set(s.terry, mat, turned(3.85, floor, 1.15, 4.0))?;
    Ok(())
}

fn garden(site: &mut Site, s: &Skins, seed: u32) -> Result<(), LightError> {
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
            (Bands::of_heat(5_000.0), 900.0),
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
            // Flat at the house, and hollows further away.
            let away = ((Vec2::new(x, z) - Vec2::new(-0.5, 4.0)).abs() - Vec2::new(9.5, 10.5))
                .max(Vec2::ZERO)
                .length();
            let wave = libm::sinf(x * 0.31 + 0.6) * libm::sinf(z * 0.27)
                + 0.6 * libm::sinf(x * 0.83 + z * 0.6);
            Vec3::new(x, LAWN + 0.10 * wave * (away / 6.0).min(1.0), z)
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
                leaves: 15_000,
                leaf: 0.105,
            },
            s.leaves,
        ),
        (
            Growth {
                high: 6.0,
                wide: 5.2,
                bare: 1.6,
                trunk: 0.14,
                leaves: 12_000,
                leaf: 0.085,
            },
            s.bright_leaves,
        ),
        (
            Growth {
                high: 4.6,
                wide: 4.6,
                bare: 1.35,
                trunk: 0.16,
                leaves: 13_000,
                leaf: 0.062,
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
            turned(x, LAWN, z, dice.unit() * 360.0) * Affine3A::from_scale(Vec3::splat(size)),
        );
        site.solid(
            Vec3::new(x - 0.2, -1.0, z - 0.2),
            Vec3::new(x + 0.2, 2.5, z + 0.2),
        );
    }
    // A hedge around the garden.
    let (leaves, inside) = hedge(Vec3::new(1.15, 1.75, 0.8), false, 3_400, 0.055, seed ^ 81);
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
        ivy(Vec2::new(2.6, 5.2), 7, 2_600, seed ^ 84),
        turned(-6.85, LAWN, 3.9, -90.0),
    )?;
    plant(
        site,
        s.bark,
        s.bright_leaves,
        ivy(Vec2::new(0.95, 4.7), 4, 1_300, seed ^ 85),
        at(6.35, TERRACE, 5.35),
    )?;
    plant(
        site,
        s.bark,
        s.leaves,
        ivy(Vec2::new(1.7, 5.4), 5, 1_700, seed ^ 86),
        turned(1.9, LAWN, -5.35, 180.0),
    )?;
    // Grass where one comes close to it.
    let mut patches = vec![];
    for i in 0..3 {
        let mut all = Assembly::new();
        all.add(s.blades, grass(1_500, 0.065, seed + 30 + i));
        patches.push(site.kit.model(all)?);
    }
    for z in 12..21 {
        for x in -11..12 {
            let far = Vec2::new(x as f32 - 0.0, z as f32 - 12.0).length();
            if far > 13.5 {
                continue;
            }
            let turn = 90.0 * dice.below(4) as f32;
            let place = turned(x as f32 + 0.5, LAWN, z as f32 + 0.5, turn);
            site.kit.put(
                &patches[dice.below(3)],
                place * Affine3A::from_scale(Vec3::new(1.0, dice.within(0.8, 1.15), 1.0)),
            );
        }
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
    for (i, x) in [-3.92, 0.35].into_iter().enumerate() {
        site.lamp(
            &format!("terrace lamp {}", i + 1),
            sconce(s.iron, s.milk),
            (globe(0.026), Bands::of_heat(2_700.0), 500.0),
            at(x, 1.85, 5.35),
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

/// Boxes that a visitor shouldn't get stuck in when a place begins.
#[cfg(test)]
pub(super) fn free(solids: &[Solid], p: Vec3) -> bool {
    !solids.iter().any(|solid| {
        let d = (p + Vec3::Y * 0.9 - solid.middle).abs();
        d.x < solid.half.x && d.y < solid.half.y && d.z < solid.half.z
    })
}
