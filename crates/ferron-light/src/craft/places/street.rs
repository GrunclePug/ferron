//! A street in a town, at night, just after the rain.
//!
//! `x` goes across it and `z` along it. The pavements and the floors of the shops are at `y = 0`. A
//! cinema closes the street in the north, and a railway goes over it in the south.

mod fronts;
mod ground;
mod shops;
mod things;

use fronts::{House, Shop, Stock, alley, bridge, cinema, held};
use ground::ground;
use shops::{bar, books as book_shop, florist, hotel, laundry, noodles, pharmacy, radios};
use things::{garage, grand, home, things};

use glam::{Affine3A, IVec2, Vec2, Vec3};

use super::building::Laid;
use super::{EYES, Kind, Place, Site, moonlit_sky, skins};
use crate::craft::kit::{Kit, turned};
use crate::craft::noise::{layers, smooth};
use crate::craft::paint::{Canvas, Dot, Skin, Surface, bright, srgb};
use crate::craft::surfaces::*;
use crate::{Bands, Eye, LightError, Matter, Mesh, Metal, Pictures};

/// Half the width of the road.
const ROAD: f32 = 3.5;
/// The width of the kerb.
const KERB: f32 = 0.16;
/// Where the fronts are, on both sides.
const FACE: f32 = 6.3;
/// The front of the cinema, and the kerb before it.
const NORTH: f32 = -22.0;
const SHORE: f32 = -18.5;
/// The railway bridge, and the wall behind it.
const SOUTH: f32 = 22.0;
const END: f32 = 30.0;
/// The alley on the western side, along `z`.
const ALLEY: [f32; 2] = [1.8, 4.6];

/// A piece of the street for one building. As seen from the street, `x` goes to the right from its left
/// end, and `z` towards the street.
#[derive(Clone, Copy)]
struct Front {
    name: &'static str,
    place: Affine3A,
    wide: f32,
}

impl Front {
    /// On the western side, between two places along `z`.
    fn west(name: &'static str, low: f32, high: f32) -> Self {
        Self {
            name,
            place: turned(-FACE, 0.0, high, 90.0),
            wide: high - low,
        }
    }

    fn east(name: &'static str, low: f32, high: f32) -> Self {
        Self {
            name,
            place: turned(FACE, 0.0, low, -90.0),
            wide: high - low,
        }
    }

    /// A box that one can't walk through.
    fn solid(&self, site: &mut Site, low: Vec3, high: Vec3) {
        let (a, b) = (
            self.place.transform_point3(low),
            self.place.transform_point3(high),
        );
        site.solid(a.min(b), a.max(b));
    }
}

/// How long the tubes of a mesh are. For a tube, the square of its surface is 4 n tan(π/n) times its
/// volume times its length, where n is the number of its sides: 13.9 for 6 and 13.3 for 8.
fn length_of_tubes(mesh: &Mesh) -> f32 {
    let volume: f32 = mesh
        .faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.map(|i| mesh.points[i as usize]);
            a.dot(b.cross(c)) / 6.0
        })
        .sum();
    let area = mesh.area();
    area * area / (13.6 * volume.max(1e-9))
}

/// Tubes of neon in one colour, with their lumens per metre. `held` puts them on small feet of glass on
/// a wall behind them.
#[expect(clippy::too_many_arguments, reason = "each says something of its own")]
fn tubes(
    site: &mut Site,
    name: &str,
    mesh: Mesh,
    colour: Bands,
    lumens: f32,
    place: Affine3A,
    s: &Skins,
    feet: bool,
) -> Result<(), LightError> {
    if feet {
        site.kit.build(held(&[(&mesh, 0.35)], s), place)?;
    }
    let area = mesh.area();
    let lumens = lumens * length_of_tubes(&mesh);
    let middle = mesh.points.iter().sum::<Vec3>() / mesh.points.len() as f32;
    site.glow(
        name,
        (mesh, vec![Affine3A::IDENTITY], area),
        (colour, lumens),
        place,
        place.transform_point3(middle),
    )?;
    Ok(())
}

impl Site {
    /// A picture that shines, which one can switch.
    fn bright(
        &mut self,
        name: &str,
        skin: Skin,
        mesh: Mesh,
        place: Affine3A,
    ) -> Result<(), LightError> {
        let own = self.kit.like(skin, |matter| matter);
        let matter = *self.kit.world.matter(own.matter);
        let thing = self.kit.set(own, mesh, place)?;
        let part = self.part(name, Kind::Lamp, place.translation.into(), 1.0);
        part.glows.push((own.matter, matter));
        part.things.push(thing);
        Ok(())
    }
}

/// Everything that things are made of.
struct Skins {
    // The ground.
    asphalt: Skin,
    puddle: Skin,
    tar: Skin,
    line: Skin,
    cast: Skin,
    granite: Skin,
    slab: Skin,
    sand: Skin,
    cobble: Skin,
    // Walls.
    white: Skin,
    warm: Skin,
    red_wall: Skin,
    moss: Skin,
    render: Skin,
    concrete: Skin,
    stone: Skin,
    ashlar: Skin,
    red_brick: Skin,
    dark_brick: Skin,
    pale_brick: Skin,
    marble: Skin,
    black_marble: Skin,
    metro: Skin,
    terrazzo: Skin,
    // Wood and paint.
    walnut: Skin,
    oak: Skin,
    old_oak: Skin,
    white_wood: Skin,
    green: Skin,
    red: Skin,
    blue: Skin,
    teal: Skin,
    black: Skin,
    dark_paint: Skin,
    ivory: Skin,
    enamel: Skin,
    red_paint: Skin,
    gate: Skin,
    shutter: Skin,
    // Metal.
    iron: Skin,
    green_iron: Skin,
    steel: Skin,
    chrome: Skin,
    brass: Skin,
    gold: Skin,
    zinc: Skin,
    silver: Skin,
    // Glass and water.
    pane: Skin,
    dark_pane: Skin,
    glass: Skin,
    frosted: Skin,
    milk: Skin,
    milk_solid: Skin,
    olive: Skin,
    amber: Skin,
    blue_glass: Skin,
    red_glass: Skin,
    amber_pane: Skin,
    green_pane: Skin,
    red_water: Skin,
    green_water: Skin,
    blue_water: Skin,
    yellow_water: Skin,
    // Cloth and leather.
    gauze: Skin,
    drape: Skin,
    drape_solid: Skin,
    gold_cloth: Skin,
    linen: Skin,
    wool: Skin,
    terry: Skin,
    awning: Skin,
    noren: Skin,
    shade: Skin,
    carpet: Skin,
    rug: Skin,
    leather: Skin,
    red_leather: Skin,
    // Paper.
    paper: Skin,
    print: Skin,
    letter: Skin,
    books: Skin,
    menu: Skin,
    red_paper: Skin,
    sea: Skin,
    earth_map: Skin,
    posters: [Skin; 4],
    posters_lit: [Skin; 4],
    letters: Skin,
    letters_side: Skin,
    screens: [Skin; 4],
    // What grows, and the rest.
    petals: [Skin; 5],
    leaves: Skin,
    stem: Skin,
    earth: Skin,
    terracotta: Skin,
    clay: Skin,
    wax: Skin,
    rubber: Skin,
    car_red: Skin,
    car_teal: Skin,
    car_cream: Skin,
}

/// Striped cloth, 48 cm wide.
fn striped(seed: u32, colours: [[u8; 3]; 2], reflects: f32) -> Surface {
    let [a, b] = colours.map(|[r, g, b]| srgb(r, g, b));
    Canvas::new(1024, Vec2::splat(0.48), |p| {
        let thread = 0.5 + 0.25 * (libm::sinf(p.x * 2_010.0) + libm::sinf(p.y * 2_010.0));
        let edge = smooth(-0.004, 0.004, 0.25 - (p.x - 0.5).abs());
        let cloud = layers(p * 5.0, IVec2::splat(5), 5, seed);
        Dot::new(
            a.lerp(b, edge) * (1.0 + 0.08 * cloud) * (0.85 + 0.2 * thread),
            0.9,
            0.0002 * thread + 0.002 * cloud,
        )
    })
    .reflecting(reflects)
    .finish(Matter {
        bend: 1.3,
        grain: 0.4,
        ..Matter::default()
    })
}

/// The four films that run, with their pictures.
const FILMS: [(&str, &str, Scene); 4] = [
    ("LAST TRAM", "TO THE SEA", Scene::Sea),
    ("NINETEEN", "TULIPS", Scene::Flowers),
    ("THE LAKE", "OF GLASS", Scene::Lake),
    ("SQUARE", "DANCE", Scene::Shapes),
];

/// The poster of a film.
fn poster(seed: u32, film: usize, metres: Vec2, side: u32) -> Surface {
    let (one, two, scene) = FILMS[film];
    let pale = [244, 236, 214];
    let word = |text, y: f32, high: f32, colour| Word {
        text,
        middle: Vec2::new(metres.x / 2.0, metres.y * y),
        high: metres.y * high,
        thick: 0.17,
        colour,
    };
    let first = if film == 3 { [30, 30, 34] } else { pale };
    printed(
        painting(seed, scene, metres, side),
        &[
            word(one, 0.10, 0.072, first),
            word(two, 0.205, 0.072, first),
            word("A FILM IN COLOUR", 0.915, 0.022, pale),
            word("LUX PICTURES", 0.955, 0.016, pale),
        ],
    )
}

/// The letters on the roof over the entrance of the cinema: black on white glass.
fn letters(metres: Vec2, words: &[Word]) -> Surface {
    let glass = srgb(250, 244, 226);
    let sign = Canvas::new(2048, metres, |p| {
        // Rails that hold the letters.
        let y = p.y * metres.y;
        let rail = [0.16, 0.42, 0.55, 0.88]
            .iter()
            .fold(1.0_f32, |far, r| far.min((y - r).abs()));
        let on = 1.0 - smooth(0.004, 0.007, rail);
        // Tubes behind the glass.
        let tube = 0.86 + 0.14 * libm::cosf(p.y * metres.y * std::f32::consts::TAU / 0.33);
        Dot::new(glass * tube * (1.0 - 0.35 * on), 0.2, 0.0)
    })
    .finish(Matter::default());
    printed(sign, words)
}

/// What is on television: in black and white, with lines and dark corners.
fn screen(seed: u32, scene: Scene) -> Surface {
    let metres = Vec2::new(0.42, 0.32);
    let mut picture = painting(seed, scene, metres, 512);
    let side = 512.0;
    for (i, pixel) in picture.colour.pixels.iter_mut().enumerate() {
        let (x, y) = (i as f32 % side / side, libm::floorf(i as f32 / side) / side);
        let light = bright(srgb(pixel[0], pixel[1], pixel[2]));
        let far = Vec2::new(x - 0.5, y - 0.5).length();
        let line = 0.90 + 0.10 * libm::cosf(y * std::f32::consts::TAU * 128.0);
        let light = libm::powf(light, 0.85) * 1.5 * line * (1.0 - 1.1 * far * far);
        let [r, g, b] = [0.80, 0.94, 1.0].map(|c| crate::bands::to_srgb((light * c).min(1.0)));
        *pixel = [r, g, b, 255];
    }
    picture
}

fn all_skins(kit: &mut Kit, seed: u32) -> Result<Skins, LightError> {
    let s = move |i: u32| seed.wrapping_mul(0x9e37).wrapping_add(300 + i);
    let tile = |size: f32, colours: Vec<[u8; 3]>, shifted, high: f32, reflects| Tiles {
        size: Vec2::new(size, high),
        colours,
        pattern: None,
        grout: [176, 172, 162],
        shifted,
        rough: 0.10,
        uneven: 0.4,
        reflects,
    };
    let metro_ = tile(0.15, vec![[236, 234, 226]], true, 0.075, 0.70);
    let [
        asphalt_,
        puddle,
        line,
        cast,
        granite,
        slab,
        cobble,
        white,
        warm,
        red_wall,
        moss,
        render,
        concrete_,
        stone_,
        ashlar_,
        red_brick,
        dark_brick,
        pale_brick,
        marble_,
        black_marble,
        metro,
        terrazzo_,
    ] = skins(
        kit,
        [
            Box::new(move || asphalt(s(1), Asphalt::Wet, 2048)),
            Box::new(move || asphalt(s(1), Asphalt::Flooded, 1024)),
            Box::new(move || enamel(s(2), [206, 204, 196], 0.42, 0.3, 0.5, 1024)),
            Box::new(move || enamel(s(3), [52, 50, 48], 0.05, 0.28, 0.45, 512)),
            Box::new(move || stone(s(4), Stone::Granite, 1024)),
            Box::new(move || concrete(s(5), 2048)),
            Box::new(move || stone(s(6), Stone::Slate, 1024)),
            Box::new(move || plaster(s(7), [238, 236, 228], 0.76, 1024)),
            Box::new(move || plaster(s(8), [226, 206, 170], 0.55, 1024)),
            Box::new(move || plaster(s(9), [104, 44, 44], 0.09, 1024)),
            Box::new(move || plaster(s(21), [116, 132, 106], 0.22, 1024)),
            Box::new(move || plaster(s(10), [214, 204, 184], 0.42, 2048)),
            Box::new(move || concrete(s(11), 1024)),
            Box::new(move || stone(s(12), Stone::Lime, 1024)),
            Box::new(move || ashlar(s(13), Stone::Sand, 2048)),
            Box::new(move || bricks(s(14), [150, 72, 54], 0.14, 2048)),
            Box::new(move || bricks(s(15), [96, 66, 58], 0.08, 2048)),
            Box::new(move || bricks(s(16), [190, 160, 118], 0.26, 2048)),
            Box::new(move || marble(s(17), Marble::White, 1024)),
            Box::new(move || marble(s(18), Marble::Black, 1024)),
            Box::new(move || tiles(s(19), &metro_, 1024)),
            Box::new(move || {
                let chips = [
                    [232, 226, 212],
                    [150, 142, 130],
                    [92, 88, 84],
                    [168, 96, 74],
                ];
                terrazzo(s(20), &chips, 0.40, 1024)
            }),
        ],
    )?;
    let [
        walnut,
        oak,
        old_oak,
        white_wood,
        green,
        red,
        blue,
        teal,
        dark_paint,
        red_paint,
        gate,
        shutter,
        green_iron,
        steel,
        brass,
        gold,
        zinc,
    ] = skins(
        kit,
        [
            Box::new(move || boards(s(30), Wood::Walnut, 2048)),
            Box::new(move || boards(s(31), Wood::Oak, 1024)),
            Box::new(move || boards(s(32), Wood::OldOak, 1024)),
            Box::new(move || boards(s(33), Wood::White, 1024)),
            Box::new(move || enamel(s(34), [28, 70, 52], 0.05, 0.14, 0.1, 1024)),
            Box::new(move || enamel(s(35), [134, 28, 26], 0.075, 0.14, 0.1, 1024)),
            Box::new(move || enamel(s(36), [26, 50, 96], 0.05, 0.15, 0.1, 1024)),
            Box::new(move || enamel(s(37), [30, 104, 108], 0.11, 0.13, 0.08, 1024)),
            Box::new(move || enamel(s(46), [20, 24, 30], 0.03, 0.16, 0.08, 1024)),
            Box::new(move || enamel(s(38), [120, 44, 36], 0.08, 0.32, 0.55, 1024)),
            Box::new(move || enamel(s(39), [70, 88, 84], 0.10, 0.36, 0.65, 1024)),
            Box::new(move || enamel(s(40), [122, 128, 126], 0.22, 0.34, 0.45, 1024)),
            Box::new(move || enamel(s(41), [26, 48, 42], 0.035, 0.24, 0.25, 1024)),
            Box::new(move || brushed(s(42), Metal::Aluminium, 0.24, 512)),
            Box::new(move || polished(s(43), Metal::Gold, 0.13, 512)),
            Box::new(move || polished(s(44), Metal::Gold, 0.05, 512)),
            Box::new(move || polished(s(45), Metal::Aluminium, 0.42, 512)),
        ],
    )?;
    let red_rug = Rug {
        size: Vec2::new(3.0, 2.0),
        colours: [
            [122, 30, 32],
            [30, 34, 58],
            [218, 200, 164],
            [186, 128, 58],
            [90, 110, 118],
        ],
        reflects: 0.1,
    };
    let weave = move |i: u32, colours: [[u8; 3]; 2], thread: f32, reflects: f32, through: f32| {
        cloth(s(i), colours, thread, reflects, through, 512)
    };
    let [
        gauze,
        drape,
        drape_solid,
        gold_cloth,
        linen,
        wool,
        terry,
        awning,
        noren,
        shade,
        carpet,
        rug_,
        leather_,
        red_leather,
    ] = skins(
        kit,
        [
            Box::new(move || weave(50, [[236, 230, 216], [240, 234, 222]], 0.0009, 0.42, 0.36)),
            Box::new(move || weave(51, [[150, 50, 44], [170, 66, 50]], 0.0016, 0.13, 0.09)),
            Box::new(move || weave(52, [[88, 28, 36], [104, 34, 42]], 0.0014, 0.05, 0.0)),
            Box::new(move || weave(53, [[196, 150, 70], [180, 132, 58]], 0.0014, 0.28, 0.0)),
            Box::new(move || weave(54, [[196, 186, 166], [208, 198, 178]], 0.0012, 0.44, 0.0)),
            Box::new(move || weave(55, [[56, 74, 96], [70, 88, 108]], 0.0022, 0.09, 0.0)),
            Box::new(move || weave(56, [[230, 228, 222], [236, 234, 228]], 0.0030, 0.68, 0.0)),
            Box::new(move || striped(s(57), [[34, 92, 62], [232, 226, 208]], 0.32)),
            Box::new(move || weave(58, [[34, 42, 86], [40, 48, 94]], 0.0013, 0.05, 0.04)),
            Box::new(move || weave(59, [[226, 208, 172], [232, 216, 184]], 0.0011, 0.45, 0.35)),
            Box::new(move || weave(60, [[118, 30, 36], [104, 24, 30]], 0.0040, 0.055, 0.0)),
            Box::new(move || rug(s(61), &red_rug, 1024)),
            Box::new(move || leather(s(62), [94, 60, 42], 0.08, 1024)),
            Box::new(move || leather(s(63), [130, 26, 26], 0.07, 1024)),
        ],
    )?;
    let red_print = |size: Vec2| {
        move || {
            printed(
                Surface {
                    metres: size,
                    ..paper(s(75), [238, 226, 196], 0.6, 0.0, 512)
                },
                &[
                    Word {
                        text: "SOUP",
                        middle: Vec2::new(size.x / 2.0, 0.07),
                        high: 0.030,
                        thick: 0.18,
                        colour: [160, 24, 20],
                    },
                    Word {
                        text: "UDON",
                        middle: Vec2::new(size.x / 2.0, 0.17),
                        high: 0.030,
                        thick: 0.18,
                        colour: [30, 28, 28],
                    },
                    Word {
                        text: "RICE",
                        middle: Vec2::new(size.x / 2.0, 0.27),
                        high: 0.030,
                        thick: 0.18,
                        colour: [30, 28, 28],
                    },
                    Word {
                        text: "85",
                        middle: Vec2::new(size.x / 2.0, 0.355),
                        high: 0.026,
                        thick: 0.18,
                        colour: [160, 24, 20],
                    },
                ],
            )
        }
    };
    let [
        paper_,
        print,
        letter,
        books_,
        menu,
        red_paper,
        sea,
        earth_map,
        leaves,
        earth_,
        rose,
        lilac,
        yellow,
        pale,
        orange,
    ] = skins(
        kit,
        [
            Box::new(move || paper(s(70), [236, 226, 202], 0.62, 0.0, 512)),
            Box::new(move || writing(s(71), true, 1024)),
            Box::new(move || writing(s(72), false, 512)),
            Box::new(move || books(s(73), 2048)),
            Box::new(red_print(Vec2::new(0.11, 0.40))),
            Box::new(move || paper(s(76), [214, 40, 26], 0.14, 0.22, 512)),
            Box::new(move || painting(s(77), Scene::Sea, Vec2::new(0.55, 0.72), 512)),
            Box::new(move || globe_map(s(78), 0.15, 1024)),
            Box::new(move || foliage(s(79), [[104, 128, 56], [62, 90, 44], [130, 128, 62]], 1024)),
            Box::new(move || earth(s(80), 512)),
            Box::new(move || petals(s(81), [[216, 60, 66], [150, 18, 34]], 0.14, 512)),
            Box::new(move || petals(s(82), [[158, 122, 190], [108, 76, 156]], 0.2, 512)),
            Box::new(move || petals(s(83), [[246, 206, 60], [226, 150, 30]], 0.45, 512)),
            Box::new(move || petals(s(84), [[246, 240, 228], [238, 214, 200]], 0.62, 512)),
            Box::new(move || petals(s(85), [[242, 134, 70], [214, 82, 40]], 0.28, 512)),
        ],
    )?;
    // Cars after the rain.
    let [car_red, car_teal, car_cream] = skins(
        kit,
        [
            Box::new(move || beaded(s(86), [128, 16, 20], 0.05, 1024)),
            Box::new(move || beaded(s(87), [44, 116, 116], 0.14, 1024)),
            Box::new(move || beaded(s(88), [222, 208, 172], 0.60, 1024)),
        ],
    )?;
    let small = Vec2::new(0.42, 0.61);
    let large = Vec2::new(1.096, 1.596);
    let posters = skins(
        kit,
        [0, 1, 2, 3].map(|i: usize| -> Box<dyn Fn() -> Surface + Send + Sync> {
            Box::new(move || poster(s(90 + i as u32), i, small, 512))
        }),
    )?;
    let lit = skins(
        kit,
        [0, 1, 2, 3].map(|i: usize| -> Box<dyn Fn() -> Surface + Send + Sync> {
            Box::new(move || poster(s(94 + i as u32), i, large, 1024))
        }),
    )?;
    let ink = [24, 22, 24];
    let sign = |text, x, y, high, colour| Word {
        text,
        middle: Vec2::new(x, y),
        high,
        thick: 0.16,
        colour,
    };
    let (front, side) = (Vec2::new(9.01, 1.01), Vec2::new(2.58, 1.01));
    let [letters_, letters_side] = skins(
        kit,
        [
            Box::new(move || {
                letters(
                    front,
                    &[
                        sign("LAST TRAM TO THE SEA", 4.5, 0.29, 0.32, ink),
                        sign("NINETEEN TULIPS", 3.05, 0.715, 0.25, [168, 22, 20]),
                        sign("7.30 & 9.45", 6.95, 0.715, 0.25, ink),
                    ],
                )
            }),
            Box::new(move || {
                letters(
                    side,
                    &[
                        sign("TONIGHT", 1.29, 0.29, 0.30, [168, 22, 20]),
                        sign("7.30 & 9.45", 1.29, 0.715, 0.24, ink),
                    ],
                )
            }),
        ],
    )?;
    let screens = skins(
        kit,
        [
            Box::new(move || screen(s(100), Scene::Hills)),
            Box::new(move || screen(s(101), Scene::Lake)),
            Box::new(move || screen(s(102), Scene::Flowers)),
            Box::new(move || screen(s(103), Scene::Sea)),
        ],
    )?;
    // Pictures with light behind them. A sheet of light behind a poster has some hundred cd/m², and an
    // old television 150.
    let mut shining = |skin: Skin, light: Bands, luminance: f32| {
        kit.like(skin, |matter| Matter {
            glow: light * luminance,
            bend: 1.0,
            pictures: Pictures {
                glow: matter.pictures.colour,
                bumps: None,
                ..matter.pictures
            },
            ..matter
        })
    };
    let posters_lit = lit.map(|skin| shining(skin, Bands::of_heat(4_200.0), 70.0));
    let letters_ = shining(letters_, Bands::of_heat(3_800.0), 75.0);
    let letters_side = shining(letters_side, Bands::of_heat(3_800.0), 75.0);
    let screens = screens.map(|skin| shining(skin, Bands::of_heat(6_500.0), 90.0));
    // Everything that the rain has reached is darker and shines.
    let mut wet = |skin: Skin, dark: f32, rough: f32| {
        kit.like(skin, |matter| Matter {
            colour: matter.colour * dark,
            rough: matter.rough * rough,
            bend: 1.333,
            grain: 0.2,
            ..matter
        })
    };
    let granite = wet(granite, 0.6, 0.35);
    let slab = wet(slab, 0.52, 0.30);
    let cobble = wet(cobble, 0.75, 0.35);
    let srgb = Bands::of_srgb;
    let mut paint = |colour: [u8; 3], rough: f32| kit.plain(Matter::glossy(srgb(colour), rough));
    let tar = paint([26, 26, 27], 0.16);
    let sand = paint([44, 42, 40], 0.6);
    let black = paint([14, 14, 15], 0.06);
    let ivory = paint([230, 222, 200], 0.14);
    let enamel_ = paint([236, 236, 232], 0.08);
    let iron = paint([32, 32, 34], 0.30);
    let stem = paint([74, 92, 44], 0.5);
    let clay = paint([228, 226, 220], 0.06);
    let wax = paint([236, 224, 196], 0.35);
    let milk_solid = paint([226, 228, 226], 0.10);
    let rubber = paint([28, 28, 29], 0.45);
    let bottle = |deep: [f32; 4]| Matter {
        deep: Bands(deep),
        ..Matter::glass()
    };
    let sheet = |colour: [f32; 3]| Matter {
        thin: true,
        colour: Bands::of_colour(colour),
        ..Matter::glass()
    };
    let milky = |through: f32, back: f32, rough: f32| Matter {
        thin: true,
        through: Bands([through; 4]),
        ..Matter::glossy(Bands([back; 4]), rough)
    };
    Ok(Skins {
        chrome: kit.plain(Matter {
            colour: Bands([0.66, 0.66, 0.65, 0.65]),
            ..Matter::metal(Metal::Aluminium, 0.03)
        }),
        silver: kit.plain(Matter::metal(Metal::Silver, 0.0)),
        pane: kit.plain(Matter {
            thin: true,
            ..Matter::glass()
        }),
        dark_pane: kit.plain(Matter::glossy(Bands([0.01; 4]), 0.0)),
        glass: kit.plain(Matter::glass()),
        frosted: kit.plain(milky(0.72, 0.16, 0.12)),
        milk: kit.plain(milky(0.55, 0.35, 0.18)),
        olive: kit.plain(bottle([320.0, 70.0, 90.0, 170.0])),
        amber: kit.plain(bottle([900.0, 420.0, 120.0, 40.0])),
        blue_glass: kit.plain(bottle([20.0, 130.0, 420.0, 520.0])),
        red_glass: kit.plain(sheet([0.75, 0.012, 0.010])),
        amber_pane: kit.plain(sheet([0.80, 0.34, 0.01])),
        green_pane: kit.plain(sheet([0.03, 0.55, 0.26])),
        red_water: kit.plain(bottle([34.0, 26.0, 12.0, 0.6])),
        green_water: kit.plain(bottle([13.0, 1.2, 12.0, 22.0])),
        blue_water: kit.plain(bottle([0.6, 7.0, 22.0, 27.0])),
        yellow_water: kit.plain(bottle([28.0, 3.5, 0.9, 0.5])),
        terracotta: kit.plain(Matter {
            grain: 0.5,
            ..Matter::matte(srgb([184, 116, 84]))
        }),
        asphalt: asphalt_,
        puddle,
        tar,
        line,
        cast,
        granite,
        slab,
        sand,
        cobble,
        white,
        warm,
        red_wall,
        moss,
        render,
        concrete: concrete_,
        stone: stone_,
        ashlar: ashlar_,
        red_brick,
        dark_brick,
        pale_brick,
        marble: marble_,
        black_marble,
        metro,
        terrazzo: terrazzo_,
        walnut,
        oak,
        old_oak,
        white_wood,
        green,
        red,
        blue,
        teal,
        black,
        dark_paint,
        ivory,
        enamel: enamel_,
        red_paint,
        gate,
        shutter,
        iron,
        green_iron,
        steel,
        brass,
        gold,
        zinc,
        milk_solid,
        gauze,
        drape,
        drape_solid,
        gold_cloth,
        linen,
        wool,
        terry,
        awning,
        noren,
        shade,
        carpet,
        rug: rug_,
        leather: leather_,
        red_leather,
        paper: paper_,
        print,
        letter,
        books: books_,
        menu,
        red_paper,
        sea,
        earth_map,
        posters,
        posters_lit,
        letters: letters_,
        letters_side,
        screens,
        petals: [rose, yellow, pale, lilac, orange],
        leaves,
        stem,
        earth: earth_,
        clay,
        wax,
        rubber,
        car_red,
        car_teal,
        car_cream,
    })
}

/// A street in a town at night, just after the rain: wet asphalt with puddles, neon, shops with light
/// in them, street lamps, a cinema and a railway bridge. The same `seed` always makes the same street.
///
/// # Errors
///
/// Returns an error if the world can't take one of its shapes or pictures, which would be a bug.
pub fn street(seed: u32) -> Result<Place, LightError> {
    let mut site = Site::default();
    let site_ = &mut site;
    let s = all_skins(&mut site_.kit, seed)?;
    let road = ground(site_, &s, seed)?;
    let stock = Stock::new(site_, &s)?;
    buildings(site_, &s, &stock, seed)?;
    cinema(site_, &s, seed)?;
    bridge(site_, &s)?;
    alley(site_, &s)?;
    things(site_, &s, &road, seed)?;
    site.kit
        .world
        .set_sky(moonlit_sky(Vec3::new(-0.35, 0.62, -0.45), 0.7, 512, seed));
    let start = Eye {
        fov: 1.05,
        ..Eye::towards(Vec3::new(1.2, EYES, 17.0), Vec3::new(-0.6, 2.3, -6.0))
    };
    let mut place = site.finish(start, 42.0, &[]);
    place.tint = Bands::of_heat(3_300.0);
    place.views = views();
    Ok(place)
}

/// The fronts on both sides, with what is behind them.
fn buildings(site: &mut Site, s: &Skins, stock: &Stock, seed: u32) -> Result<(), LightError> {
    let house = |wall: Skin, trim: Skin, bays: u32| House {
        ground: 4.0,
        storey: 3.25,
        floors: 3,
        bays,
        wall,
        trim,
        dark: false,
        lit: &[],
    };
    let shop = |name: &'static str, door: f32, paint: Skin| Shop {
        name,
        door,
        paint,
        pier: paint,
        riser: 0.55,
        floor: s.oak,
        floor2: s.oak,
        laid: Laid::Boards(0.12),
        wall: s.warm,
        deep: 5.6,
    };
    // The western side, from the bridge to the cinema.
    let f = Front::west("books", 13.5, 22.0);
    let own = House {
        lit: &[(0, 1, 2_700.0, 700.0), (1, 3, 2_500.0, 500.0)],
        ..house(s.red_brick, s.stone, 4)
    };
    stock.upper(site, s, &f, &own, seed ^ 1)?;
    let books = shop("bookshop door", f.wide * 0.71, s.green);
    books.build(site, s, &f, &own, seed ^ 2)?;
    book_shop(site, s, &f, books.deep, seed)?;
    let f = Front::west("bar", 4.6, 13.5);
    let own = House {
        ground: 4.1,
        storey: 3.1,
        dark: true,
        lit: &[(1, 0, 2_600.0, 600.0), (2, 2, 3_000.0, 800.0)],
        ..house(s.dark_brick, s.stone, 4)
    };
    stock.upper(site, s, &f, &own, seed ^ 3)?;
    let luna = Shop {
        wall: s.red_wall,
        floor: s.old_oak,
        floor2: s.old_oak,
        riser: 0.62,
        deep: 6.0,
        ..shop("bar door", 6.55, s.dark_paint)
    };
    luna.build(site, s, &f, &own, seed ^ 4)?;
    bar(site, s, &f, luna.deep, seed)?;
    let f = Front::west("hotel", -9.0, 1.8);
    let own = House {
        ground: 4.4,
        storey: 3.4,
        lit: &[
            (0, 0, 2_600.0, 800.0),
            (1, 3, 2_800.0, 700.0),
            (2, 1, 2_500.0, 500.0),
        ],
        ..house(s.ashlar, s.stone, 5)
    };
    stock.upper(site, s, &f, &own, seed ^ 5)?;
    grand(site, s, &f, own.ground)?;
    hotel(site, s, &f, 5.6, seed)?;
    let f = Front::west("radio", -17.0, -9.0);
    let own = House {
        ground: 3.9,
        dark: true,
        lit: &[(0, 2, 2_700.0, 600.0)],
        ..house(s.pale_brick, s.stone, 4)
    };
    stock.upper(site, s, &f, &own, seed ^ 6)?;
    let radio = Shop {
        wall: s.white,
        ..shop("radio shop door", f.wide * 0.81, s.teal)
    };
    radio.build(site, s, &f, &own, seed ^ 7)?;
    radios(site, s, &f, radio.deep, seed)?;
    let f = Front::west("home", -22.0, -17.0);
    let own = House {
        ground: 4.2,
        storey: 3.2,
        lit: &[(1, 1, 2_700.0, 700.0)],
        ..house(s.red_brick, s.stone, 2)
    };
    stock.upper(site, s, &f, &own, seed ^ 8)?;
    home(site, s, &f, own.ground)?;
    // The eastern side, from the cinema to the bridge.
    let f = Front::east("pharmacy", -22.0, -11.5);
    let own = House {
        ground: 4.1,
        dark: true,
        lit: &[(1, 1, 2_800.0, 800.0), (0, 4, 2_600.0, 500.0)],
        ..house(s.pale_brick, s.stone, 5)
    };
    stock.upper(site, s, &f, &own, seed ^ 9)?;
    let chemist = Shop {
        wall: s.white,
        floor: s.marble,
        floor2: s.black_marble,
        laid: Laid::Squares(0.34),
        pier: s.black_marble,
        ..shop("pharmacy door", f.wide * 0.52, s.green)
    };
    chemist.build(site, s, &f, &own, seed ^ 10)?;
    pharmacy(site, s, &f, chemist.deep, seed)?;
    let f = Front::east("noodles", -11.5, -3.5);
    let own = House {
        ground: 3.8,
        storey: 3.15,
        lit: &[(0, 0, 2_600.0, 600.0), (2, 3, 2_700.0, 700.0)],
        ..house(s.dark_brick, s.stone, 4)
    };
    stock.upper(site, s, &f, &own, seed ^ 11)?;
    noodles(site, s, &f, own.ground, seed)?;
    let f = Front::east("laundry", -3.5, 6.0);
    let own = House {
        ground: 4.0,
        dark: true,
        lit: &[(0, 3, 3_000.0, 900.0), (1, 1, 2_500.0, 500.0)],
        ..house(s.red_brick, s.stone, 4)
    };
    stock.upper(site, s, &f, &own, seed ^ 12)?;
    let wash = Shop {
        wall: s.metro,
        floor: s.terrazzo,
        floor2: s.terrazzo,
        laid: Laid::Squares(0.50),
        deep: 5.0,
        ..shop("laundry door", f.wide * 0.80, s.blue)
    };
    wash.build(site, s, &f, &own, seed ^ 13)?;
    laundry(site, s, &f, wash.deep, seed)?;
    let f = Front::east("flowers", 6.0, 15.0);
    let own = House {
        ground: 4.0,
        storey: 3.2,
        lit: &[(1, 2, 2_600.0, 700.0)],
        ..house(s.render, s.stone, 4)
    };
    stock.upper(site, s, &f, &own, seed ^ 14)?;
    let blooms = Shop {
        wall: s.white,
        floor: s.oak,
        ..shop("flower shop door", f.wide * 0.80, s.green)
    };
    blooms.build(site, s, &f, &own, seed ^ 15)?;
    florist(site, s, &f, blooms.deep, seed)?;
    let f = Front::east("garage", 15.0, 22.0);
    let own = House {
        ground: 4.1,
        dark: true,
        lit: &[(1, 0, 2_700.0, 500.0)],
        ..house(s.dark_brick, s.stone, 3)
    };
    stock.upper(site, s, &f, &own, seed ^ 16)?;
    garage(site, s, &f, own.ground)
}

fn views() -> Vec<(&'static str, Eye)> {
    let eye = |at: [f32; 3], to: [f32; 3], fov: f32| Eye {
        fov,
        ..Eye::towards(Vec3::from(at), Vec3::from(to))
    };
    vec![
        ("street", eye([1.2, 1.65, 17.0], [-0.6, 2.3, -6.0], 1.05)),
        ("cinema", eye([-0.8, 1.6, -5.5], [0.2, 5.6, -22.0], 1.10)),
        ("puddle", eye([-0.6, 0.42, 3.0], [0.0, 1.8, -14.0], 1.0)),
        ("bar", eye([-3.2, 1.6, 11.6], [-8.6, 1.5, 7.6], 1.05)),
        ("in the bar", eye([-7.0, 1.6, 6.6], [-11.6, 1.3, 9.6], 1.1)),
        ("noodles", eye([2.6, 1.6, -4.2], [8.0, 1.5, -8.6], 1.05)),
        ("flowers", eye([2.4, 1.6, 7.6], [7.2, 1.2, 11.2], 1.05)),
        ("books", eye([-2.6, 1.6, 15.2], [-8.6, 1.4, 18.6], 1.05)),
        ("radio", eye([-2.9, 1.6, -10.4], [-7.4, 1.2, -13.6], 1.0)),
        ("pharmacy", eye([2.6, 1.6, -13.8], [8.2, 1.5, -17.6], 1.05)),
        ("laundry", eye([2.2, 1.6, 3.8], [8.4, 1.4, 0.0], 1.05)),
        ("hotel", eye([0.4, 1.6, 1.2], [-6.6, 3.4, -4.4], 1.10)),
        ("lobby", eye([-7.0, 1.6, -3.6], [-11.4, 1.4, -5.2], 1.1)),
        ("telephone", eye([2.4, 1.6, 13.4], [4.4, 1.4, 10.8], 1.0)),
        ("bus stop", eye([-1.2, 1.6, 6.4], [-4.8, 1.4, 9.8], 1.05)),
        ("car", eye([0.6, 1.35, -1.4], [-2.6, 0.5, -5.2], 0.95)),
        ("alley", eye([-4.6, 1.6, 3.4], [-14.0, 2.4, 3.2], 1.0)),
        ("bridge", eye([-1.0, 1.6, 5.0], [0.6, 3.0, 24.0], 1.05)),
        ("back", eye([1.6, 1.65, -15.8], [-0.8, 2.6, 6.0], 1.05)),
    ]
}
