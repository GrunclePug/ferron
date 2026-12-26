//! The church of an abbey, as they were built in the 13th century: a nave with two aisles, 36 m long
//! and 19 m high, with an apse in the east.
//!
//! The altar is towards `-z`, which is the east, so that `x` goes to the south. The door is at
//! `z = 0`, and the floor of the nave at `y = 0`.

mod candles;
mod choir;
mod nave;
mod shell;

use glam::{IVec2, Vec2, Vec3};

use super::{EYES, Hour, Place, Site, clear_sky, moonlit_sky, skins};
use crate::craft::kit::Kit;
use crate::craft::noise::layers;
use crate::craft::paint::{Canvas, Dot, Skin, Surface, srgb};
use crate::craft::surfaces::*;
use crate::{Bands, Eye, LightError, Matter, Metal};

/// The piers stand on lines this far from the middle.
const AXIS: f32 = 5.0;
/// How thick the walls are, and where the inner face of those over the piers is.
const WALL: f32 = 1.1;
const INNER: f32 = AXIS - WALL / 2.0;
/// The inner face of the outer walls.
const SIDE: f32 = 10.0;
/// From pier to pier, and how many times.
const BAY: f32 = 6.0;
const BAYS: u32 = 6;
const LONG: f32 = BAY * BAYS as f32;
/// The windows of the aisles, and those of the nave above them.
const LOWER: Vec2 = Vec2::new(2.4, 6.0);
const LOWER_SILL: f32 = 2.3;
const UPPER: Vec2 = Vec2::new(2.4, 4.7);
const UPPER_SILL: f32 = 13.0;
/// The windows of the apse, and those at the ends of the aisles.
const PEOPLE: Vec2 = Vec2::new(1.5, 12.0);
const PEOPLE_SILL: f32 = 4.5;
const END: Vec2 = Vec2::new(1.5, 4.55);
const END_SILL: f32 = 3.2;
/// The round window: its radius and its middle.
const ROUND: f32 = 3.05;
const ROSE_Y: f32 = 14.35;
const DOOR: Vec2 = Vec2::new(2.7, 5.3);
/// The beam over the doors.
const LINTEL: f32 = 3.45;
/// The star in the floor.
const STAR_AT: f32 = -9.0;
/// The first step up to the choir, how deep each is, and how high its floor.
const STEPS_AT: f32 = -24.95;
const STEP_DEEP: f32 = 0.38;
const CHOIR: f32 = 0.45;

/// The highest point of the vault over the nave.
const NAVE_TOP: f32 = 18.8;

/// Everything that the church is made of.
struct Skins {
    wall: Skin,
    stone: Skin,
    dark_stone: Skin,
    web: Skin,
    stars: Skin,
    pale_floor: Skin,
    marble: Skin,
    black_marble: Skin,
    red_marble: Skin,
    green_marble: Skin,
    gold_marble: Skin,
    gold: Skin,
    gilding: Skin,
    brass: Skin,
    silver: Skin,
    iron: Skin,
    old_oak: Skin,
    walnut: Skin,
    linen: Skin,
    red_silk: Skin,
    carpet: Skin,
    leather: Skin,
    page: Skin,
    books: Skin,
    wax: Skin,
    wick: Skin,
    ruby_cup: Skin,
    red_glaze: Skin,
    blue_glaze: Skin,
    ivory: Skin,
    epitaphs: [Skin; 3],
    small_stars: Skin,
    tin: Skin,
    water: Skin,
    lawn: Skin,
    leaves: Skin,
    bark: Skin,
    stem: Skin,
    lily: Skin,
    stories: Skin,
    stories_north: Skin,
    pale: Skin,
    people: Skin,
    rose: Skin,
}

fn all_skins(kit: &mut Kit, seed: u32) -> Result<Skins, LightError> {
    let s = move |i: u32| seed.wrapping_mul(0x9e37).wrapping_add(600 + i);
    let glass =
        move |i: u32, kind: Window, metres: Vec2, side: u32| leaded(s(i), kind, metres, side);
    let [
        wall,
        stone_,
        marble_,
        black_marble,
        red_marble,
        green_marble,
        stars,
        gold,
        gilding,
        brass,
        silver,
        iron,
        old_oak,
        walnut,
        red_silk,
        carpet,
        leather_,
        page,
        books_,
        first,
        second,
        third,
        lawn_,
        leaves,
        bark_,
        lily,
        stories,
        stories_north,
        pale,
        people,
        rose,
    ] = skins(
        kit,
        [
            Box::new(move || ashlar(s(1), Stone::Cream, 2048)),
            Box::new(move || stone(s(2), Stone::Cream, 1024)),
            Box::new(move || marble(s(3), Marble::White, 2048)),
            Box::new(move || marble(s(4), Marble::Black, 1024)),
            Box::new(move || marble(s(5), Marble::Red, 1024)),
            Box::new(move || marble(s(6), Marble::Green, 1024)),
            Box::new(move || starry(s(7), 1024)),
            Box::new(move || polished(s(8), Metal::Gold, 0.10, 1024)),
            Box::new(move || hammered(s(9), Metal::Gold, 0.24, 1024)),
            Box::new(move || polished(s(10), Metal::Gold, 0.17, 512)),
            Box::new(move || polished(s(11), Metal::Silver, 0.12, 512)),
            Box::new(move || enamel(s(12), [38, 36, 34], 0.035, 0.42, 0.45, 512)),
            Box::new(move || boards(s(13), Wood::OldOak, 2048)),
            Box::new(move || boards(s(14), Wood::Walnut, 1024)),
            Box::new(move || brocade(s(15), [132, 14, 22], 1024)),
            Box::new(move || {
                let runner = Rug {
                    size: Vec2::new(1.7, 7.6),
                    colours: [
                        [112, 14, 20],
                        [24, 32, 74],
                        [196, 160, 88],
                        [150, 110, 52],
                        [34, 58, 50],
                    ],
                    reflects: 0.075,
                };
                rug(s(16), &runner, 2048)
            }),
            Box::new(move || leather(s(17), [92, 34, 26], 0.05, 512)),
            Box::new(move || writing(s(18), true, 1024)),
            Box::new(move || books(s(19), 1024)),
            Box::new(move || {
                epitaph(
                    s(31),
                    ["HIC IACET", "FR. JOHANNES", "ABBAS LX", "ANNO 1284"],
                )
            }),
            Box::new(move || {
                epitaph(
                    s(32),
                    ["HIC IACET", "ADELHEIDIS", "MATER BONA", "ANNO 1311"],
                )
            }),
            Box::new(move || {
                epitaph(
                    s(33),
                    ["MEMORIA", "MAGISTRI PETRI", "LAPICIDAE", "ANNO 1267"],
                )
            }),
            Box::new(move || lawn(s(27), 1024)),
            Box::new(move || foliage(s(28), [[104, 134, 50], [62, 96, 40], [138, 142, 58]], 1024)),
            Box::new(move || bark(s(29), 1024)),
            Box::new(move || petals(s(30), [[250, 248, 240], [236, 232, 214]], 0.52, 512)),
            Box::new(move || glass(20, Window::Stories, Vec2::new(4.8, 6.0), 3072)),
            Box::new(move || glass(21, Window::Stories, Vec2::new(4.8, 6.0), 2048)),
            Box::new(move || glass(22, Window::Pale, Vec2::new(4.8, 4.7), 2048)),
            Box::new(move || glass(23, Window::People, Vec2::new(4.5, 12.0), 3072)),
            Box::new(move || glass(24, Window::Rose, Vec2::splat(2.0 * ROUND), 2048)),
        ],
    )?;
    let linen = kit.skin(cloth(
        s(25),
        [[236, 232, 220], [226, 222, 208]],
        0.0009,
        0.66,
        0.0,
        512,
    ))?;
    Ok(Skins {
        wall,
        stone: stone_,
        dark_stone: kit.like(stone_, |m| Matter {
            colour: m.colour * 0.55,
            ..m
        }),
        // The stones of the vaults were cut from a lighter and softer kind.
        web: kit.like(wall, |m| Matter {
            colour: Bands(m.colour.0.map(|c| c * 1.08)),
            ..m
        }),
        stars,
        // Many feet have polished it.
        pale_floor: kit.like(stone_, |m| Matter { rough: 0.30, ..m }),
        marble: marble_,
        black_marble,
        red_marble,
        green_marble,
        gold_marble: kit.like(marble_, |m| Matter {
            colour: Bands::of_colour([0.78, 0.52, 0.22]),
            ..m
        }),
        gold,
        gilding,
        brass,
        silver,
        iron,
        old_oak,
        walnut,
        linen,
        red_silk,
        carpet,
        leather: leather_,
        page,
        books: books_,
        wax: kit.plain(Matter {
            colour: Bands::of_colour([0.72, 0.62, 0.42]),
            rough: 0.45,
            bend: 1.44,
            ..Matter::default()
        }),
        wick: kit.plain(Matter::matte(Bands([0.02; 4]))),
        ruby_cup: kit.plain(Matter {
            deep: Bands([260.0, 300.0, 60.0, 4.0]),
            ..Matter::glass()
        }),
        red_glaze: kit.plain(Matter::glossy(Bands::of_colour([0.30, 0.012, 0.018]), 0.05)),
        blue_glaze: kit.plain(Matter::glossy(Bands::of_colour([0.012, 0.035, 0.24]), 0.05)),
        ivory: kit.plain(Matter::glossy(Bands::of_colour([0.58, 0.44, 0.33]), 0.34)),
        epitaphs: [first, second, third],
        small_stars: Skin {
            metres: stars.metres * 0.4,
            ..stars
        },
        tin: kit.like(silver, |m| Matter {
            colour: m.colour * 0.78,
            rough: m.rough * 1.9,
            ..m
        }),
        water: kit.plain(Matter::water()),
        lawn: lawn_,
        leaves,
        bark: bark_,
        stem: kit.plain(Matter::matte(Bands::of_colour([0.05, 0.10, 0.03]))),
        lily,
        stories,
        stories_north,
        pale,
        people,
        rose,
    })
}

/// A tablet of slate with words that were cut into it and gilded.
fn epitaph(seed: u32, words: [&str; 4]) -> Surface {
    let slate = srgb(46, 48, 54);
    let plate = Canvas::new(1024, Vec2::new(0.80, 0.56), |p| {
        let cloud = layers(p * 5.0, IVec2::splat(5), 5, seed);
        let vein = layers(p * Vec2::new(4.0, 14.0), IVec2::new(4, 14), 5, seed ^ 7);
        Dot::new(
            slate * (1.0 + 0.30 * cloud + 0.18 * vein),
            0.34 + 0.06 * cloud,
            0.0004 * vein,
        )
    })
    .finish(Matter::default());
    let word = |text, y, high| Word {
        text,
        middle: Vec2::new(0.40, y),
        high,
        thick: 0.13,
        colour: [214, 172, 84],
    };
    let [a, b, c, d] = words;
    printed(
        plate,
        &[
            word(a, 0.09, 0.046),
            word(b, 0.215, 0.062),
            word(c, 0.335, 0.046),
            word(d, 0.455, 0.046),
        ],
    )
}

/// The church of an abbey: by day, when the Sun throws the colours of its windows on the floor, in the
/// evening, when it shines through the round window in the west along the whole nave, and at night, in
/// the light of its candles.
///
/// # Errors
///
/// Never, unless there is something wrong in this module.
pub fn hall(hour: Hour, seed: u32) -> Result<Place, LightError> {
    let mut site = Site::default();
    let s = all_skins(&mut site.kit, seed)?;
    shell::shell(&mut site, &s, seed)?;
    nave::nave(&mut site, &s, seed)?;
    choir::choir(&mut site, &s, seed)?;
    candles::candles(&mut site, &s, seed)?;
    // In the evening somebody has left a door open for the Sun.
    let doors: &[(&str, f32)] = match hour {
        Hour::Evening => &[("north door", 0.42)],
        _ => &[],
    };
    let (sky, white) = match hour {
        Hour::Day => (clear_sky(towards(-20.0, 35.0), 0.30, 1024, seed), 160.0),
        Hour::Evening => (clear_sky(towards(86.0, 17.0), 0.35, 1024, seed), 60.0),
        Hour::Night => (moonlit_sky(towards(-30.0, 40.0), 0.04, 512, seed), 8.0),
    };
    site.kit.world.set_sky(sky);
    let start = Eye {
        fov: 1.05,
        ..Eye::towards(Vec3::new(0.0, EYES, -1.6), Vec3::new(0.0, 5.0, -30.0))
    };
    let mut place = site.finish(start, white, doors);
    place.tint = Bands::of_heat(match hour {
        Hour::Day => 5_300.0,
        Hour::Evening => 6_400.0,
        Hour::Night => 2_050.0,
    });
    place.views = views();
    Ok(place)
}

/// Where the Sun is: its angle from the south towards the west, and how high it is.
fn towards(turn: f32, high: f32) -> Vec3 {
    let (sin, cos) = libm::sincosf(turn.to_radians());
    let (up, flat) = libm::sincosf(high.to_radians());
    Vec3::new(cos * flat, up, sin * flat)
}

fn views() -> Vec<(&'static str, Eye)> {
    let eye = |at: [f32; 3], to: [f32; 3], fov: f32| Eye {
        fov,
        ..Eye::towards(Vec3::from(at), Vec3::from(to))
    };
    vec![
        ("nave", eye([0.0, 1.6, -1.6], [0.0, 5.0, -30.0], 1.15)),
        ("vault", eye([0.0, 1.6, -13.0], [0.0, 15.0, -22.0], 1.25)),
        ("floor", eye([-3.4, 1.7, -3.0], [2.2, 0.0, -10.0], 1.05)),
        ("aisle", eye([-7.8, 1.6, -1.5], [-7.4, 3.2, -20.0], 1.05)),
        ("south", eye([7.6, 1.6, -22.5], [7.9, 2.4, -6.0], 1.05)),
        ("window", eye([5.9, 1.7, -11.2], [10.0, 5.0, -8.6], 1.0)),
        ("rose", eye([0.0, 1.7, -21.0], [0.0, 11.0, 0.0], 0.95)),
        ("choir", eye([0.0, 1.6, -19.5], [0.0, 5.4, -40.0], 1.0)),
        ("across", eye([-8.6, 1.6, -16.8], [6.0, 6.4, -8.0], 1.15)),
        ("altar", eye([0.5, 2.05, -31.6], [-0.1, 2.9, -38.6], 1.0)),
        ("stalls", eye([-1.6, 2.0, -26.4], [4.6, 1.7, -31.6], 1.05)),
        ("eagle", eye([0.35, 2.05, -25.2], [1.65, 1.75, -27.3], 0.9)),
        ("pulpit", eye([0.3, 1.6, -20.6], [-3.8, 2.4, -24.0], 1.0)),
        ("tomb", eye([9.1, 1.75, -13.6], [6.6, 0.8, -15.6], 1.05)),
        ("organ", eye([0.0, 1.6, -13.2], [0.0, 8.6, 0.0], 1.1)),
        ("font", eye([-5.9, 1.6, -5.4], [-8.0, 1.0, -2.4], 1.0)),
        ("mary", eye([-7.0, 1.6, -30.6], [-7.8, 1.9, -36.0], 1.0)),
    ]
}
