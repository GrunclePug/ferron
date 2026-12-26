//! Every surface on a board, in the light of a low Sun.

use std::path::Path;

use ferron_gpu::GpuContext;
use ferron_light::craft::*;
use ferron_light::glam::{Affine3A, Quat, Vec2, Vec3};
use ferron_light::{Bands, Eye, Matter, Mesh, Metal, Sky, Stage, Sun, Way, World, daylight};

use super::film::{self, Size};
use super::{Failed, now, since};

/// Makes a surface.
type Maker = Box<dyn Fn() -> Surface>;

/// All of them, with the side of their pictures.
pub fn all() -> Vec<(&'static str, Maker)> {
    let tile = |size: [f32; 2], colours: Vec<[u8; 3]>, shifted, rough, uneven, reflects| Tiles {
        size: Vec2::from(size),
        colours,
        pattern: None,
        grout: [190, 186, 176],
        shifted,
        rough,
        uneven,
        reflects,
    };
    let metro = tile([0.15, 0.075], vec![[236, 234, 226]], true, 0.08, 0.5, 0.72);
    let green = tile(
        [0.1, 0.1],
        vec![[46, 96, 78], [38, 84, 70], [58, 108, 84]],
        false,
        0.1,
        1.0,
        0.12,
    );
    let mut star = tile(
        [0.2, 0.2],
        vec![[226, 220, 204], [44, 62, 88], [168, 96, 62]],
        false,
        0.45,
        0.4,
        0.4,
    );
    star.pattern = Some(star_pattern);
    vec![
        ("oak", Box::new(|| boards(1, Wood::Oak, 2048))),
        ("walnut", Box::new(|| boards(2, Wood::Walnut, 2048))),
        ("pine", Box::new(|| boards(3, Wood::Pine, 2048))),
        ("mahogany", Box::new(|| boards(4, Wood::Mahogany, 2048))),
        ("grey-wood", Box::new(|| boards(5, Wood::Grey, 2048))),
        ("white-wood", Box::new(|| boards(6, Wood::White, 1024))),
        ("planks", Box::new(|| planks(7, Wood::OldOak, 2048))),
        (
            "varnish",
            Box::new(|| varnished(52, Wood::Mahogany, 0.6, 2048)),
        ),
        ("parquet", Box::new(|| parquet(8, Wood::Oak, 2048))),
        (
            "plaster",
            Box::new(|| plaster(9, [240, 238, 232], 0.8, 1024)),
        ),
        (
            "red-plaster",
            Box::new(|| plaster(10, [146, 78, 64], 0.14, 1024)),
        ),
        ("bricks", Box::new(|| bricks(11, [150, 92, 74], 0.17, 2048))),
        ("concrete", Box::new(|| concrete(12, 2048))),
        ("metro-tiles", Box::new(move || tiles(13, &metro, 1024))),
        ("green-tiles", Box::new(move || tiles(14, &green, 1024))),
        ("star-tiles", Box::new(move || tiles(15, &star, 1024))),
        (
            "terrazzo",
            Box::new(|| {
                terrazzo(
                    16,
                    &[
                        [206, 200, 190],
                        [236, 232, 224],
                        [120, 112, 104],
                        [170, 96, 70],
                        [60, 62, 66],
                        [196, 160, 110],
                    ],
                    0.45,
                    2048,
                )
            }),
        ),
        ("white-marble", Box::new(|| marble(17, Marble::White, 2048))),
        ("black-marble", Box::new(|| marble(18, Marble::Black, 2048))),
        ("green-marble", Box::new(|| marble(19, Marble::Green, 1024))),
        ("red-marble", Box::new(|| marble(20, Marble::Red, 1024))),
        (
            "yellow-marble",
            Box::new(|| marble(21, Marble::Yellow, 1024)),
        ),
        ("limestone", Box::new(|| stone(22, Stone::Lime, 1024))),
        ("granite", Box::new(|| stone(23, Stone::Granite, 1024))),
        ("slate", Box::new(|| stone(24, Stone::Slate, 1024))),
        ("ashlar", Box::new(|| ashlar(25, Stone::Lime, 2048))),
        ("roof", Box::new(|| roof(26, [160, 98, 74], 1024))),
        (
            "linen",
            Box::new(|| {
                cloth(
                    27,
                    [[206, 196, 176], [222, 214, 198]],
                    0.0009,
                    0.5,
                    0.2,
                    1024,
                )
            }),
        ),
        (
            "wool",
            Box::new(|| cloth(28, [[52, 70, 92], [70, 88, 108]], 0.0022, 0.09, 0.0, 1024)),
        ),
        (
            "leather",
            Box::new(|| leather(29, [94, 62, 44], 0.08, 1024)),
        ),
        (
            "rug",
            Box::new(|| {
                rug(
                    30,
                    &Rug {
                        size: Vec2::new(2.0, 2.0),
                        colours: [
                            [128, 28, 30],
                            [24, 34, 66],
                            [222, 204, 168],
                            [190, 104, 52],
                            [92, 124, 130],
                        ],
                        reflects: 0.1,
                    },
                    2048,
                )
            }),
        ),
        (
            "steel",
            Box::new(|| brushed(31, Metal::Aluminium, 0.28, 1024)),
        ),
        ("brass", Box::new(|| polished(32, Metal::Gold, 0.12, 1024))),
        (
            "copper",
            Box::new(|| hammered(33, Metal::Copper, 0.16, 1024)),
        ),
        ("rust", Box::new(|| rust(34, 1024))),
        (
            "enamel",
            Box::new(|| enamel(35, [36, 84, 92], 0.08, 0.15, 0.55, 1024)),
        ),
        ("asphalt", Box::new(|| asphalt(36, Asphalt::Dry, 2048))),
        ("wet-asphalt", Box::new(|| asphalt(36, Asphalt::Wet, 2048))),
        ("puddles", Box::new(|| asphalt(36, Asphalt::Puddles, 2048))),
        ("earth", Box::new(|| earth(37, 1024))),
        ("gravel", Box::new(|| gravel(38, 1024))),
        ("lawn", Box::new(|| lawn(39, 1024))),
        ("bark", Box::new(|| bark(40, 1024))),
        (
            "leaves",
            Box::new(|| foliage(41, [[112, 142, 52], [62, 96, 40], [168, 140, 60]], 1024)),
        ),
        (
            "paper",
            Box::new(|| paper(42, [244, 232, 206], 0.6, 0.3, 512)),
        ),
        ("books", Box::new(|| books(43, 2048))),
        ("letter", Box::new(|| writing(44, false, 1024))),
        ("page", Box::new(|| writing(45, true, 1024))),
        (
            "sea",
            Box::new(|| painting(46, Scene::Sea, Vec2::new(1.0, 0.7), 1024)),
        ),
        (
            "hills",
            Box::new(|| painting(47, Scene::Hills, Vec2::new(1.0, 0.7), 1024)),
        ),
        (
            "shapes",
            Box::new(|| painting(48, Scene::Shapes, Vec2::new(0.9, 0.9), 1024)),
        ),
        (
            "lake",
            Box::new(|| painting(49, Scene::Lake, Vec2::new(1.0, 0.7), 1024)),
        ),
        (
            "flowers",
            Box::new(|| painting(50, Scene::Flowers, Vec2::new(0.7, 0.9), 1024)),
        ),
        ("stained", Box::new(|| stained(51, &GLASS, 1024))),
        (
            "window-stories",
            Box::new(|| leaded(53, Window::Stories, Vec2::new(4.8, 6.0), 3072)),
        ),
        (
            "window-pale",
            Box::new(|| leaded(54, Window::Pale, Vec2::new(4.8, 4.7), 2048)),
        ),
        (
            "window-people",
            Box::new(|| leaded(55, Window::People, Vec2::new(4.5, 12.0), 3072)),
        ),
        (
            "window-rose",
            Box::new(|| leaded(56, Window::Rose, Vec2::splat(6.1), 2048)),
        ),
    ]
}

fn sky() -> Sky {
    let mut sky = Sky::from_fn(32, |d| {
        let up = d.y.max(0.0);
        Bands::of_heat(9_000.0)
            * (2500.0 + 3000.0 * (1.0 - up))
            * if d.y > 0.0 { 1.0 } else { 0.15 }
    });
    sky.sun = Some(Sun {
        towards: Vec3::new(-0.75, 0.42, 0.5),
        light: Bands::of_heat(5000.0) * 60_000.0,
        radius: 0.004_65,
    });
    sky
}

/// The colours of each surface as they are, without any light.
pub fn flat(folder: &Path, names: &[String]) -> Result<(), Failed> {
    for (name, surface) in all() {
        if names.is_empty() || names.iter().any(|n| n == name) {
            let start = now();
            let colour = surface().colour;
            println!("{name}: {:.0} ms", since(start));
            let bytes: Vec<u8> = colour.pixels.iter().flatten().copied().collect();
            film::write(&folder.join(format!("{name}.png")), colour.size, &bytes)?;
        }
    }
    Ok(())
}

/// Eight boards of 1 m on each picture, and close-ups if `close`.
pub fn write(gpu: &GpuContext, folder: &Path, passes: u32, names: &[String]) -> Result<(), Failed> {
    const SIZE: Size = [1600, 900];
    let close = std::env::var_os("CLOSE").is_some();
    let some: Vec<_> = all()
        .into_iter()
        .filter(|(name, _)| names.is_empty() || names.iter().any(|n| n == name))
        .collect();
    let many = if close { 1 } else { 8 };
    for (number, group) in some.chunks(many).enumerate() {
        let mut world = World::new();
        world.set_sky(sky());
        world.add(
            Mesh::floor(Vec2::splat(40.0), 1.0),
            Matter::matte(Bands([0.25; 4])),
            Affine3A::from_translation(Vec3::new(0.0, -0.02, 0.0)),
        )?;
        for (i, (name, surface)) in group.iter().enumerate() {
            let start = now();
            let surface = surface();
            println!(
                "{name:<14} {:4} px, {:.2} x {:.2} m, reflects {:4.1}%, {:5.0} ms",
                surface.colour.size[0],
                surface.metres.x,
                surface.metres.y,
                100.0 * surface.reflects(),
                since(start),
            );
            let skin = surface.add_to(&mut world)?;
            let (x, y) = ((i % 4) as f32 - 1.5, 1.0 - (i / 4) as f32);
            let middle = if close {
                Vec3::new(0.0, 0.55, 0.0)
            } else {
                Vec3::new(1.1 * x, 0.55 + 1.1 * y, 0.0)
            };
            let mut wall = Mesh::wall(Vec2::ONE, 1.0);
            for place in &mut wall.places {
                *place /= skin.metres;
            }
            let wall = world.add_mesh(wall)?;
            world.add_thing(ferron_light::Thing {
                mesh: wall,
                matter: skin.matter,
                place: Affine3A::from_translation(middle),
            });
            let mut ball = Mesh::ball(0.16, 64);
            for place in &mut ball.places {
                *place *= Vec2::new(1.0, 0.5) / skin.metres;
            }
            let ball = world.add_mesh(ball)?;
            if !close {
                world.add_thing(ferron_light::Thing {
                    mesh: ball,
                    matter: skin.matter,
                    place: Affine3A::from_rotation_translation(
                        Quat::from_rotation_x(0.4),
                        middle + Vec3::new(0.3, -0.32, 0.18),
                    ),
                });
            }
        }
        let stage = Stage::new(gpu, &mut world, Way::best(gpu))?;
        let eye = if close {
            Eye::towards(Vec3::new(0.16, 0.6, 0.27), Vec3::new(0.0, 0.55, 0.0))
        } else {
            Eye {
                fov: 0.62,
                ..Eye::towards(Vec3::new(0.0, 1.1, 3.6), Vec3::new(0.0, 1.1, 0.0))
            }
        };
        let film = film::exact(gpu, &stage, SIZE, eye, passes)?;
        let name = if close {
            format!("close-{}", group[0].0)
        } else {
            format!("surfaces-{number}")
        };
        film::write(
            &folder.join(name + ".png"),
            SIZE,
            &film::shown(&film, 13_000.0, Bands::of_light(daylight)),
        )?;
    }
    Ok(())
}
