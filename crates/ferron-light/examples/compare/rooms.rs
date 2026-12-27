//! Places to try light in.

#[cfg(feature = "craft")]
use ferron_light::craft::places::{Hour, hall as church, house, street};
use ferron_light::glam::{Affine3A, Quat, Vec2, Vec3};
use ferron_light::{
    Bands, Eye, Film, Haze, Matter, Mesh, Metal, Sky, Smoke, Soft, Sun, ThingId, World, daylight,
};

pub struct Room {
    pub world: World,
    pub eye: Eye,
    /// The luminance that looks white, in cd/m².
    pub white: f32,
}

pub const NAMES: [&str; 12] = [
    "evening", "morning", "glass", "pool", "hall", "corner", "surfaces", "soft", "small", "living",
    "kitchen", "terrace",
];

pub fn room(name: &str) -> Option<Room> {
    Some(match name {
        "evening" => living(false),
        "morning" => living(true),
        "glass" => glass(),
        "pool" => pool(),
        "hall" => hall(),
        "corner" => corner(),
        "surfaces" => surfaces(),
        "soft" => soft(),
        "small" => {
            let (world, _, eye) = small();
            Room {
                world,
                eye,
                white: 200.0,
            }
        }
        #[cfg(feature = "craft")]
        _ => part_of_place(name)?,
        #[cfg(not(feature = "craft"))]
        _ => return None,
    })
}

/// A view of the house of the studio, with millions of leaves around it, of the church or of the street:
/// `living`, `kitchen`, `terrace`, or for example `night:pool`, `church:nave` or `street:square`.
#[cfg(feature = "craft")]
fn part_of_place(name: &str) -> Option<Room> {
    let (place, view) = match name {
        "living" => ("day", name),
        "kitchen" => ("night", name),
        "terrace" => ("evening", name),
        _ => name.split_once(':')?,
    };
    let place = match place {
        "day" => house(Hour::Day, 1),
        "evening" => house(Hour::Evening, 1),
        "night" => house(Hour::Night, 1),
        "church" => church(Hour::Day, 1),
        "street" => street(1),
        _ => return None,
    }
    .ok()?;
    let (_, eye) = place.views.iter().find(|(name, _)| *name == view)?;
    Some(Room {
        eye: *eye,
        white: place.white,
        world: place.world,
    })
}

/// The flames of a camp fire at one moment, one metre high, and thin smoke above. They are as hot and as thick as
/// those of the studio.
pub fn flames(at: Vec3) -> Smoke {
    const CELL: f32 = 1.0 / 30.0;
    const CELLS: [u32; 3] = [48, 72, 48];
    let soot = Haze::soot();
    let much = 4.0 / (soot.sends + soot.takes).luminance();
    let kind = Haze {
        sends: soot.sends * much,
        takes: soot.takes * much,
        ..soot
    };
    let corner = at - Vec3::new(0.8, 0.0, 0.8);
    let mut smoke = Smoke::new(kind, corner, CELL, CELLS, vec![]);
    for i in 0..smoke.count() as u32 {
        let [x, y, z] = [i % 48, i / 48 % 72, i / 48 / 72].map(|n| (n as f32 + 0.5) * CELL);
        // Tongues that bend more the higher they are, and get narrower.
        let bend = 0.1 * y * libm::sinf(5.0 * y + 1.0);
        let side = Vec2::new(x - 0.8 - bend, z - 0.8 + 0.7 * bend);
        let around = libm::atan2f(side.y, side.x);
        let wide = (0.2 - 0.14 * y) * (1.0 + 0.3 * libm::sinf(3.0 * around + 6.0 * y));
        let inside = (1.4 - side.length() / wide.max(0.05)).clamp(0.0, 1.0);
        let left = (1.0 - (y - 0.7).max(0.0) / 0.4).clamp(0.0, 1.0);
        smoke.much.push(inside * (0.1 + 0.9 * left));
        smoke
            .heat
            .push(293.0 + inside * left * (1_250.0 - 200.0 * y));
    }
    smoke.most = 1.0;
    smoke
}

fn put(world: &mut World, mesh: Mesh, matter: Matter, place: Affine3A) {
    world.add(mesh, matter, place).expect("the shapes are fine");
}

fn at(x: f32, y: f32, z: f32) -> Affine3A {
    Affine3A::from_translation(Vec3::new(x, y, z))
}

fn block(world: &mut World, size: [f32; 3], middle: [f32; 3], matter: Matter) {
    let [x, y, z] = middle;
    put(
        world,
        Mesh::block(Vec3::from(size), 1.0),
        matter,
        at(x, y, z),
    );
}

fn paint(r: u8, g: u8, b: u8) -> Matter {
    Matter::matte(Bands::of_srgb([r, g, b]))
}

/// A room with walls of 20 cm around 5 x 2.7 x 6 m and a window of 1.6 x 1.3 m in the wall at the
/// right.
fn shell(world: &mut World) {
    let wall = paint(228, 222, 210);
    let wood = Matter::glossy(Bands::of_srgb([134, 92, 58]), 0.35);
    block(world, [5.4, 0.2, 6.4], [0.0, -0.1, 0.0], wood);
    block(
        world,
        [5.4, 0.2, 6.4],
        [0.0, 2.8, 0.0],
        paint(240, 240, 238),
    );
    block(
        world,
        [5.4, 2.7, 0.2],
        [0.0, 1.35, -3.1],
        paint(196, 88, 62),
    );
    block(world, [5.4, 2.7, 0.2], [0.0, 1.35, 3.1], wall);
    block(
        world,
        [0.2, 2.7, 6.0],
        [-2.6, 1.35, 0.0],
        paint(92, 128, 108),
    );
    block(world, [0.2, 0.9, 6.0], [2.6, 0.45, 0.0], wall);
    block(world, [0.2, 0.5, 6.0], [2.6, 2.45, 0.0], wall);
    block(world, [0.2, 1.3, 2.7], [2.6, 1.55, -1.65], wall);
    block(world, [0.2, 1.3, 1.7], [2.6, 1.55, 2.15], wall);
}

fn furniture(world: &mut World) {
    let oak = Matter::glossy(Bands::of_srgb([172, 132, 86]), 0.45);
    block(world, [1.4, 0.05, 0.8], [0.3, 0.72, -1.0], oak);
    for (x, z) in [(-0.32, -1.32), (0.92, -1.32), (-0.32, -0.68), (0.92, -0.68)] {
        block(world, [0.06, 0.7, 0.06], [x, 0.35, z], oak);
    }
    // A shelf with boxes.
    for y in [0.3, 0.9, 1.5] {
        block(world, [0.35, 0.03, 1.6], [-2.3, y, -1.4], oak);
    }
    let colours = [
        [190, 60, 50],
        [40, 80, 140],
        [220, 180, 70],
        [70, 120, 60],
        [230, 225, 215],
    ];
    for (i, colour) in colours.into_iter().enumerate() {
        let z = -2.0 + 0.28 * i as f32;
        let [r, g, b] = colour;
        let book = Matter::glossy(Bands::of_srgb([r, g, b]), 0.5);
        block(world, [0.2, 0.26, 0.2], [-2.3, 1.045, z], book);
    }
    put(
        world,
        Mesh::ball(0.14, 48),
        Matter::metal(Metal::Copper, 0.15),
        at(0.05, 0.885, -1.05),
    );
    put(
        world,
        Mesh::cylinder(0.09, 0.25, 48),
        Matter::glossy(Bands::of_srgb([235, 235, 240]), 0.1),
        at(0.65, 0.87, -0.95),
    );
}

fn living(day: bool) -> Room {
    let mut world = World::new();
    shell(&mut world);
    furniture(&mut world);
    // A rug.
    block(
        &mut world,
        [2.2, 0.02, 1.6],
        [0.2, 0.01, 1.0],
        paint(120, 40, 48),
    );
    let warm = Bands::of_heat(2700.0);
    let radius = 0.06;
    let area = 4.0 * std::f32::consts::PI * radius * radius;
    let lumens = if day { 0.0 } else { 800.0 };
    put(
        &mut world,
        Mesh::ball(radius, 24),
        Matter::lamp(warm, lumens, area),
        at(0.2, 2.2, -0.4),
    );
    // A shelf lamp.
    put(
        &mut world,
        Mesh::ball(0.05, 24),
        Matter::lamp(warm, lumens * 0.4, 4.0 * std::f32::consts::PI * 0.0025),
        at(-2.2, 1.65, -0.9),
    );
    if day {
        let mut sky = Sky::from_fn(32, |d| {
            let up = d.y.max(0.0);
            Bands::of_heat(12_000.0)
                * (3000.0 + 5000.0 * (1.0 - up))
                * if d.y > 0.0 { 1.0 } else { 0.2 }
        });
        sky.sun = Some(Sun {
            towards: Vec3::new(0.75, 0.55, 0.25),
            light: Bands::of_heat(5400.0) * 80_000.0,
            radius: 0.004_65,
        });
        world.set_sky(sky);
    } else {
        world.set_sky(Sky::even(Bands::of_light(daylight) * 0.05));
    }
    Room {
        world,
        eye: Eye::towards(Vec3::new(-0.6, 1.5, 2.8), Vec3::new(0.1, 1.0, -1.5)),
        white: if day { 900.0 } else { 40.0 },
    }
}

/// Glass, water and metal under a spotlight.
fn glass() -> Room {
    let mut world = World::new();
    block(
        &mut world,
        [4.0, 0.1, 4.0],
        [0.0, -0.05, 0.0],
        paint(214, 208, 200),
    );
    block(
        &mut world,
        [4.0, 2.0, 0.1],
        [0.0, 1.0, -1.5],
        paint(150, 160, 175),
    );
    put(
        &mut world,
        Mesh::ball(0.3, 128),
        Matter::glass(),
        at(-0.45, 0.301, 0.0),
    );
    let green = Matter {
        deep: Bands([9.0, 1.2, 6.0, 8.0]),
        ..Matter::glass()
    };
    block(&mut world, [0.12, 0.5, 0.4], [0.35, 0.251, 0.15], green);
    let ring = Mesh::turned(
        &[
            Vec2::new(0.28, 0.0),
            Vec2::new(0.3, 0.0),
            Vec2::new(0.3, 0.12),
            Vec2::new(0.28, 0.12),
            Vec2::new(0.28, 0.0),
        ],
        128,
        0.5,
    );
    put(
        &mut world,
        ring,
        Matter::metal(Metal::Gold, 0.05),
        at(0.95, 0.001, 0.35),
    );
    let radius = 0.05;
    let turn = Quat::from_rotation_arc(Vec3::Y, Vec3::new(-0.75, -0.62, 0.2).normalize());
    put(
        &mut world,
        Mesh::floor(Vec2::splat(2.0 * radius), 1.0),
        Matter::beaming(Bands::of_heat(4000.0), 600.0, 4.0 * radius * radius, 12.0),
        Affine3A::from_rotation_translation(turn, Vec3::new(1.9, 1.7, -0.5)),
    );
    world.set_sky(Sky::even(Bands::of_light(daylight) * 1.5));
    Room {
        world,
        eye: Eye {
            fov: 0.75,
            ..Eye::towards(Vec3::new(0.2, 1.4, 2.6), Vec3::new(0.05, 0.2, 0.0))
        },
        white: 60.0,
    }
}

/// A room whose only lamp is in the water of a pool.
fn pool() -> Room {
    let mut world = World::new();
    let walls = Mesh::block(Vec3::new(6.0, 4.5, 6.0), 1.0).inside_out();
    put(&mut world, walls, paint(196, 190, 180), at(0.0, 0.75, 0.0));
    // Its sides are in the walls.
    block(
        &mut world,
        [6.2, 1.6, 6.2],
        [0.0, -0.8, 0.0],
        Matter::water(),
    );
    block(
        &mut world,
        [1.2, 1.9, 1.2],
        [1.2, -0.55, -1.0],
        paint(60, 110, 150),
    );
    let lamp = Mesh::ball(0.3, 64);
    let shine = Matter::lamp(Bands::of_heat(4000.0), 3000.0, lamp.area());
    put(&mut world, lamp, shine, at(-1.2, -0.8, -0.8));
    Room {
        world,
        eye: Eye {
            fov: 1.2,
            ..Eye::towards(Vec3::new(1.9, 1.7, 2.6), Vec3::new(-0.4, -0.3, -1.0))
        },
        white: 60.0,
    }
}

/// A long hall with pillars, whose 120 lamps have different colours.
fn hall() -> Room {
    let mut world = World::new();
    let stone = paint(190, 184, 172);
    block(
        &mut world,
        [12.0, 0.2, 60.0],
        [0.0, -0.1, -20.0],
        Matter::glossy(Bands::of_srgb([120, 116, 110]), 0.25),
    );
    block(&mut world, [12.0, 0.2, 60.0], [0.0, 6.1, -20.0], stone);
    block(&mut world, [0.2, 6.0, 60.0], [-6.1, 3.0, -20.0], stone);
    block(&mut world, [0.2, 6.0, 60.0], [6.1, 3.0, -20.0], stone);
    block(&mut world, [12.0, 6.0, 0.2], [0.0, 3.0, -50.1], stone);
    block(&mut world, [12.0, 6.0, 0.2], [0.0, 3.0, 10.1], stone);
    let pillar = world
        .add_mesh(Mesh::cylinder(0.35, 6.0, 48))
        .expect("it is fine");
    let marble = world.add_matter(Matter::glossy(Bands::of_srgb([225, 222, 214]), 0.3));
    let bulb = world.add_mesh(Mesh::ball(0.07, 12)).expect("it is fine");
    let area = 4.0 * std::f32::consts::PI * 0.0049;
    let lamps: Vec<_> = [
        Bands::of_heat(2200.0),
        Bands::of_heat(3000.0),
        Bands::of_heat(6500.0),
        Bands::of_lit_colour([1.0, 0.15, 0.1]),
        Bands::of_lit_colour([0.1, 0.35, 1.0]),
    ]
    .into_iter()
    .map(|light| world.add_matter(Matter::lamp(light, 400.0, area)))
    .collect();
    for i in 0..12 {
        let z = 6.0 - 4.5 * i as f32;
        for x in [-3.5, 3.5] {
            world.add_thing(ferron_light::Thing {
                mesh: pillar,
                matter: marble,
                place: at(x, 3.0, z),
            });
            for k in 0..5 {
                let turn = k as f32 * 1.256;
                let place = at(
                    x + 0.6 * libm::cosf(turn),
                    2.0 + 0.5 * k as f32,
                    z + 0.6 * libm::sinf(turn),
                );
                let matter = lamps[(i * 7 + k * 3 + usize::from(x > 0.0)) % lamps.len()];
                world.add_thing(ferron_light::Thing {
                    mesh: bulb,
                    matter,
                    place,
                });
            }
        }
    }
    Room {
        world,
        eye: Eye::towards(Vec3::new(-1.0, 1.7, 8.0), Vec3::new(0.5, 1.6, -10.0)),
        white: 60.0,
    }
}

/// Only light that has gone around a corner: a lamp behind a wall in a white room.
fn corner() -> Room {
    let mut world = World::new();
    let white = paint(230, 230, 230);
    block(&mut world, [6.2, 0.1, 6.2], [0.0, -0.05, 0.0], white);
    block(&mut world, [6.2, 0.1, 6.2], [0.0, 3.05, 0.0], white);
    block(
        &mut world,
        [0.1, 3.0, 6.0],
        [-3.05, 1.5, 0.0],
        paint(200, 60, 50),
    );
    block(
        &mut world,
        [0.1, 3.0, 6.0],
        [3.05, 1.5, 0.0],
        paint(60, 90, 190),
    );
    block(&mut world, [6.2, 3.0, 0.1], [0.0, 1.5, -3.05], white);
    block(&mut world, [6.2, 3.0, 0.1], [0.0, 1.5, 3.05], white);
    block(&mut world, [4.5, 3.0, 0.1], [-0.75, 1.5, -0.8], white);
    put(
        &mut world,
        Mesh::floor(Vec2::splat(0.4), 1.0),
        Matter::beaming(Bands::of_heat(3000.0), 3000.0, 0.16, 1.0),
        Affine3A::from_rotation_translation(
            Quat::from_rotation_x(std::f32::consts::PI),
            Vec3::new(-1.5, 2.99, -2.0),
        ),
    );
    Room {
        world,
        eye: Eye::towards(Vec3::new(-2.0, 1.5, 2.8), Vec3::new(1.0, 1.2, -0.5)),
        white: 60.0,
    }
}

/// Things on a table under whose surface light goes: marble and the same without that, a piece of skin 4 mm thick with
/// a lamp behind it, and a ball of wax. A narrow beam falls on both blocks.
fn soft() -> Room {
    let mut world = World::new();
    block(
        &mut world,
        [0.6, 0.02, 0.4],
        [0.0, -0.01, 0.0],
        paint(70, 66, 62),
    );
    block(
        &mut world,
        [0.6, 0.3, 0.02],
        [0.0, 0.15, -0.2],
        paint(60, 66, 76),
    );
    let marble = Matter::soft(Soft::Marble, 0.4);
    let hard = Matter {
        under: Bands::NONE,
        ..marble
    };
    for (x, matter) in [(-0.075, marble), (-0.025, hard)] {
        block(&mut world, [0.03, 0.03, 0.03], [x, 0.0151, 0.0], matter);
        let beam = Matter::beaming(Bands::of_heat(3000.0), 4.0, 1e-6, 4000.0);
        put(
            &mut world,
            Mesh::floor(Vec2::splat(0.001), 1.0),
            beam,
            Affine3A::from_rotation_translation(
                Quat::from_rotation_x(std::f32::consts::PI * 1.25),
                Vec3::new(x, 0.13, 0.1301),
            ),
        );
    }
    block(
        &mut world,
        [0.03, 0.04, 0.004],
        [0.03, 0.0201, 0.0],
        Matter::soft(Soft::Skin, 0.5),
    );
    put(
        &mut world,
        Mesh::ball(0.004, 24),
        Matter::lamp(
            Bands::of_heat(2700.0),
            12.0,
            4.0 * std::f32::consts::PI * 0.004 * 0.004,
        ),
        at(0.03, 0.02, -0.025),
    );
    let wax = Matter {
        under: Bands([0.0012, 0.0015, 0.0025, 0.003]),
        ..Matter::glossy(Bands::of_srgb([236, 214, 170]), 0.35)
    };
    put(
        &mut world,
        Mesh::ball(0.016, 96),
        wax,
        at(0.078, 0.0161, 0.0),
    );
    put(
        &mut world,
        Mesh::floor(Vec2::splat(0.05), 1.0),
        Matter::lamp(Bands::of_heat(5000.0), 60.0, 0.0025),
        Affine3A::from_rotation_translation(
            Quat::from_rotation_x(std::f32::consts::PI),
            Vec3::new(0.12, 0.2, 0.02),
        ),
    );
    Room {
        world,
        eye: Eye {
            fov: 0.45,
            ..Eye::towards(Vec3::new(0.0, 0.09, 0.3), Vec3::new(0.0, 0.015, 0.0))
        },
        white: 1500.0,
    }
}

/// Balls of everything that surfaces can be, in front of a wall, with a wide lamp and a small one.
fn surfaces() -> Room {
    let mut world = World::new();
    block(
        &mut world,
        [6.0, 0.1, 4.0],
        [0.0, -0.05, 0.0],
        paint(150, 146, 140),
    );
    block(
        &mut world,
        [6.0, 2.6, 0.1],
        [0.0, 1.3, -1.6],
        paint(92, 104, 120),
    );
    let steel = Matter {
        rough: 0.25,
        ..Matter::metal(Metal::Silver, 0.25)
    };
    let film = |thick, bend| Some(Film { thick, bend });
    let velvet = Matter::velvet(
        Bands::of_srgb([96, 12, 24]),
        Bands::of_srgb([226, 120, 130]),
    );
    let dusty = Matter {
        fuzz: Bands::of_srgb([150, 140, 128]),
        fuzz_rough: 1.0,
        ..Matter::glossy(Bands::of_srgb([30, 60, 44]), 0.2)
    };
    let brushed = Matter {
        brushed: 0.7,
        ..steel
    };
    let car = Matter {
        colour: Bands::of_srgb([190, 24, 20]),
        rough: 0.45,
        varnish: 1.0,
        ..steel
    };
    let wood = Matter {
        varnish: 1.0,
        varnish_rough: 0.12,
        ..Matter::glossy(Bands::of_srgb([150, 92, 48]), 0.6)
    };
    let hot = Matter {
        film: film(140.0, 2.2),
        ..Matter::metal(Metal::Aluminium, 0.15)
    };
    let oil = Matter {
        film: film(420.0, 1.6),
        ..Matter::glossy(Bands::of_srgb([14, 14, 16]), 0.1)
    };
    let rows = [
        [velvet, dusty, brushed, car],
        [wood, hot, oil, Matter::soap(420.0)],
    ];
    for (row, matters) in rows.into_iter().enumerate() {
        for (i, matter) in matters.into_iter().enumerate() {
            put(
                &mut world,
                Mesh::ball(0.27, 96),
                matter,
                at(
                    -0.99 + 0.66 * i as f32,
                    0.271 + 0.62 * (1 - row) as f32,
                    0.55 * row as f32 - 0.55,
                ),
            );
        }
    }
    for x in [-1.0, -0.33, 0.33, 1.0] {
        block(
            &mut world,
            [0.3, 0.6, 0.3],
            [x, 0.3, -0.55],
            paint(200, 200, 200),
        );
    }
    let lamp = |world: &mut World, side: f32, lumens, from: Vec3| {
        let turn = Quat::from_rotation_arc(Vec3::Y, (Vec3::new(0.0, 0.4, 0.0) - from).normalize());
        put(
            world,
            Mesh::floor(Vec2::splat(side), 1.0),
            Matter::lamp(Bands::of_heat(4500.0), lumens, side * side),
            Affine3A::from_rotation_translation(turn, from),
        );
    };
    lamp(&mut world, 1.0, 1500.0, Vec3::new(-2.0, 2.4, 1.2));
    lamp(&mut world, 0.08, 500.0, Vec3::new(1.8, 1.9, 1.0));
    world.set_sky(Sky::even(Bands::of_light(daylight) * 20.0));
    Room {
        world,
        eye: Eye {
            fov: 0.62,
            ..Eye::towards(Vec3::new(0.0, 1.05, 3.6), Vec3::new(0.0, 0.5, 0.0))
        },
        white: 150.0,
    }
}

const LAMP: f32 = 0.12;

/// A room with a window, and one thing of each kind in it. Returns the lamp, too.
pub fn small() -> (World, ThingId, Eye) {
    let mut world = World::new();
    let mut put = |mesh, matter, at: [f32; 3]| {
        world
            .add(mesh, matter, Affine3A::from_translation(Vec3::from(at)))
            .expect("the shapes are fine")
    };
    let block = |x, y, z| Mesh::block(Vec3::new(x, y, z), 1.0);
    let paint = |r, g, b| Matter::matte(Bands::of_srgb([r, g, b]));
    let varnish = Matter::glossy(Bands::of_srgb([150, 100, 60]), 0.35);
    put(block(4.4, 0.2, 4.4), varnish, [0.0, -0.1, 0.0]);
    put(block(4.4, 0.2, 4.4), paint(240, 240, 235), [0.0, 2.6, 0.0]);
    put(block(4.4, 2.5, 0.2), paint(200, 90, 60), [0.0, 1.25, -2.1]);
    put(block(4.4, 2.5, 0.2), paint(230, 225, 215), [0.0, 1.25, 2.1]);
    put(block(0.2, 2.5, 4.0), paint(90, 130, 110), [-2.1, 1.25, 0.0]);
    // The wall with the window, which is open.
    put(block(0.2, 0.8, 4.0), paint(230, 225, 215), [2.1, 0.4, 0.0]);
    put(block(0.2, 0.4, 4.0), paint(230, 225, 215), [2.1, 2.3, 0.0]);
    put(
        block(0.2, 1.3, 1.3),
        paint(230, 225, 215),
        [2.1, 1.45, 1.35],
    );
    put(
        block(0.2, 1.3, 1.3),
        paint(230, 225, 215),
        [2.1, 1.45, -1.35],
    );
    let sheet = Matter {
        thin: true,
        colour: Bands::of_srgb([200, 190, 170]),
        through: Bands([0.35; 4]),
        ..Matter::matte(Bands::ALL)
    };
    put(block(0.7, 0.7, 0.002), sheet, [-0.9, 0.36, -1.2]);
    put(Mesh::ball(0.3, 48), Matter::glass(), [0.75, 0.3, -0.3]);
    put(
        Mesh::ball(0.3, 48),
        Matter::metal(Metal::Copper, 0.2),
        [0.0, 0.3, -1.2],
    );
    put(
        Mesh::ball(0.3, 48),
        Matter::metal(Metal::Silver, 0.0),
        [1.2, 0.3, -1.3],
    );
    let area = Mesh::ball(LAMP, 24).area();
    let lamp = put(
        Mesh::ball(LAMP, 24),
        Matter::lamp(Bands::of_heat(2700.0), 900.0, area),
        [-0.8, 1.9, -0.6],
    );
    let mut sky = Sky::even(Bands::of_heat(9000.0) * 200.0);
    sky.sun = Some(Sun {
        towards: Vec3::new(0.8, 0.6, 0.2),
        light: Bands::of_heat(5500.0) * 1500.0,
        // Far larger than the real one: the exact tracer finds it behind glass only by chance.
        radius: 0.12,
    });
    world.set_sky(sky);
    let eye = Eye::towards(Vec3::new(-0.3, 1.3, 1.9), Vec3::new(0.1, 0.7, -1.0));
    (world, lamp, eye)
}
