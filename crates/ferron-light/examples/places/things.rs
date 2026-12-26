//! The shapes of `craft`, on a floor in the light of a large window.

use std::path::Path;

use ferron_gpu::GpuContext;
use ferron_light::craft::*;
use ferron_light::glam::{Affine3A, Vec2, Vec3};
use ferron_light::{Bands, Eye, Matter, Mesh, Metal, Sky, Stage, Sun, Way, daylight};

use super::film::{self, Size};
use super::{Failed, now, since};

fn kelvins(k: f64) -> Bands {
    Bands::of_heat(k)
}

pub fn write(gpu: &GpuContext, folder: &Path, passes: u32, names: &[String]) -> Result<(), Failed> {
    const SIZE: Size = [1600, 900];
    for name in [
        "car",
        "figures",
        "fittings",
        "furniture",
        "kitchen",
        "lamps",
        "plants",
        "table",
    ] {
        if !names.is_empty() && !names.iter().any(|n| n == name) {
            continue;
        }
        let start = now();
        let mut kit = Kit::default();
        let mut sky = Sky::from_fn(32, |d| {
            kelvins(8_000.0)
                * if d.y > 0.0 {
                    3000.0 + 3000.0 * d.z.max(0.0)
                } else {
                    400.0
                }
        });
        sky.sun = Some(Sun {
            towards: Vec3::new(-0.6, 0.6, 0.55),
            light: kelvins(5400.0) * 30_000.0,
            radius: 0.02,
        });
        if name == "lamps" {
            sky = Sky::even(Bands::of_heat(6500.0) * 4.0);
        }
        kit.world.set_sky(sky);
        let floor = kit.skin(planks(7, Wood::OldOak, 2048))?;
        let oak = kit.skin(boards(1, Wood::Oak, 2048))?;
        let walnut = kit.skin(boards(2, Wood::Walnut, 2048))?;
        let white = kit.skin(boards(3, Wood::White, 1024))?;
        let wall = kit.skin(plaster(9, [226, 222, 212], 0.7, 1024))?;
        let brass = kit.skin(polished(32, Metal::Gold, 0.14, 1024))?;
        let steel = kit.skin(brushed(31, Metal::Aluminium, 0.28, 512))?;
        let copper = kit.skin(hammered(33, Metal::Copper, 0.16, 1024))?;
        let leather = kit.skin(leather(29, [94, 62, 44], 0.08, 1024))?;
        let linen = kit.skin(cloth(
            27,
            [[176, 168, 152], [196, 188, 172]],
            0.0012,
            0.4,
            0.0,
            1024,
        ))?;
        let wool = kit.skin(cloth(
            28,
            [[52, 70, 92], [70, 88, 108]],
            0.0022,
            0.09,
            0.0,
            1024,
        ))?;
        let gauze = kit.skin(cloth(
            26,
            [[236, 232, 222], [240, 236, 228]],
            0.0009,
            0.45,
            0.4,
            1024,
        ))?;
        let clay = kit.plain(Matter::glossy(Bands::of_srgb([228, 226, 220]), 0.08));
        let marble = kit.skin(marble(17, Marble::White, 2048))?;
        let iron = kit.plain(Matter::glossy(Bands::of_srgb([38, 38, 40]), 0.35));
        let green = kit.skin(enamel(35, [36, 74, 66], 0.07, 0.25, 0.2, 1024))?;
        let pane = kit.plain(Matter {
            thin: true,
            ..Matter::glass()
        });
        let glass = kit.plain(Matter::glass());
        let backs = kit.skin(books(43, 2048))?;
        let pages = kit.skin(paper(42, [236, 224, 196], 0.6, 0.0, 512))?;
        let leaves = kit.skin(foliage(
            41,
            [[112, 142, 52], [62, 96, 40], [168, 140, 60]],
            1024,
        ))?;
        let dark = kit.plain(Matter::matte(Bands::of_srgb([30, 40, 20])));
        let bark = kit.skin(bark(40, 1024))?;
        let earth = kit.skin(earth(37, 512))?;
        let terracotta = kit.plain(Matter {
            grain: 0.5,
            ..Matter::matte(Bands::of_srgb([176, 104, 74]))
        });
        kit.set(
            floor,
            Mesh::block(Vec3::new(12.0, 0.1, 12.0), 1.0).for_metres(12.0),
            at(0.0, -0.05, 0.0),
        )?;
        kit.set(
            wall,
            Mesh::block(Vec3::new(12.0, 5.0, 0.2), 1.0).for_metres(6.0),
            at(0.0, 2.5, -1.6),
        )?;
        let mut eye = Eye {
            fov: 0.75,
            ..Eye::towards(Vec3::new(0.0, 1.55, 4.4), Vec3::new(0.0, 0.95, 0.0))
        };
        match name {
            "figures" => {
                for (i, (hands, beard)) in [
                    (Hands::Book, true),
                    (Hands::Praying, false),
                    (Hands::Blessing, true),
                    (Hands::Staff, true),
                ]
                .into_iter()
                .enumerate()
                {
                    let who = Figure {
                        hands,
                        beard,
                        seed: i as u32,
                    };
                    for part in figure(who, 0.013) {
                        kit.set(marble, part, at(i as f32 * 0.85 - 1.7, 0.0, 0.0))?;
                    }
                }
                let foot = Vec3::new(1.75, 1.0, 0.2);
                kit.set(brass, eagle(0.008), turned(foot.x, foot.y, foot.z, 150.0))?;
                kit.set(walnut, turned_leg(0.9, 0.08), at(foot.x, 0.0, foot.z))?;
            }
            "car" => {
                let plain = |kit: &mut Kit, colour, rough| {
                    kit.plain(Matter::glossy(Bands::of_srgb(colour), rough))
                };
                let own = car(&CarSkins {
                    paint: plain(&mut kit, [92, 24, 28], 0.0),
                    chrome: kit.plain(Matter::metal(Metal::Aluminium, 0.02)),
                    glass: pane,
                    red: kit.plain(Matter {
                        thin: true,
                        colour: Bands([0.01, 0.01, 0.08, 0.9]),
                        ..Matter::glass()
                    }),
                    rubber: plain(&mut kit, [44, 44, 45], 0.55),
                    white: plain(&mut kit, [226, 224, 214], 0.4),
                    leather,
                    dark: plain(&mut kit, [18, 18, 19], 0.4),
                });
                let model = kit.model(own.body)?;
                kit.put(&model, turned(-1.6, 0.0, 0.8, 50.0));
                kit.put(&model, turned(2.4, 0.0, 1.2, 215.0));
            }
            "fittings" => {
                let skins = WindowSkins {
                    wood: white,
                    glass: pane,
                    metal: brass,
                };
                let size = Vec2::new(0.62, 1.42);
                kit.build(
                    wing(size, [2, 3], 0.0, true, &skins),
                    turned(-3.0, 0.4, -0.6, 25.0),
                )?;
                kit.build(shutter(size, green, iron), turned(-2.2, 0.4, -0.6, 15.0))?;
                let mut slats = Assembly::new();
                slats.copies(
                    green,
                    slat(size.x - 0.12, 0.046, 0.007),
                    slat_places(size, 28.0),
                );
                kit.build(slats, turned(-2.2, 0.4, -0.6, 15.0))?;
                kit.build(
                    door(Vec2::new(0.82, 2.02), &[0.7, 1.0], white, brass),
                    turned(-1.35, 0.0, -0.8, 20.0),
                )?;
                kit.build(stairs(6, 0.175, 0.28, 1.0, oak, white), at(0.55, 0.0, 0.4))?;
                let path = [Vec3::new(1.05, 0.0, 0.4), Vec3::new(1.05, 0.875, -1.0)];
                kit.build(
                    railing(&path, 0.9, 0.12, &baluster(0.9), white, walnut),
                    Affine3A::IDENTITY,
                )?;
                kit.build(
                    {
                        let mut a = Assembly::new();
                        a.add(walnut, newel(1.0));
                        a
                    },
                    at(1.05, 0.0, 0.5),
                )?;
                kit.build(mantel(marble, marble), at(2.4, 0.0, -1.45))?;
                kit.set(
                    gauze,
                    curtain(Vec2::new(0.7, 2.3), 6.0, 3),
                    at(-3.1, 2.45, -1.3),
                )?;
                kit.build(rod(1.6, brass), at(-2.6, 2.46, -1.3))?;
            }
            "furniture" => {
                kit.build(
                    sofa(2.1, linen, walnut, &[wool, leather]),
                    turned(-1.6, 0.0, -0.8, 12.0),
                )?;
                kit.build(armchair(leather, walnut, 3), turned(0.75, 0.0, -0.2, -28.0))?;
                kit.build(chair(oak, wool), turned(-0.3, 0.0, 0.9, 150.0))?;
                kit.build(chair(oak, wool), turned(-2.6, 0.0, 1.0, 40.0))?;
                let (case, rooms) = bookcase(Vec3::new(1.1, 2.2, 0.32), 6, walnut);
                kit.build(case, at(2.2, 0.0, -1.3))?;
                for (i, (y, room)) in rooms.iter().enumerate() {
                    let full = if i % 2 == 0 { 0.97 } else { 0.8 };
                    kit.build(
                        books_row(1.04, *room, 0.28, full, 5 + i as u32, backs, pages),
                        at(2.2, *y, -1.18),
                    )?;
                }
                kit.build(
                    table(Vec3::new(1.0, 0.45, 0.55), tapered_leg(0.42, 0.045), oak),
                    at(-1.3, 0.0, 0.5),
                )?;
                kit.build(earth_globe(wool, walnut, brass), at(-1.5, 0.45, 0.5))?;
                kit.build(open_book(pages, leather), turned(-1.1, 0.45, 0.55, 20.0))?;
                kit.build(stool(0.62, oak), at(1.6, 0.0, 0.6))?;
                kit.build(
                    framed(Vec2::new(0.8, 0.6), 0.07, brass, wool),
                    at(-1.6, 1.75, -1.49),
                )?;
            }
            "kitchen" => {
                let units = [
                    (Unit::Door, 0.45),
                    (Unit::Sink, 0.6),
                    (Unit::Drawers, 0.6),
                    (Unit::Door, 0.45),
                    (Unit::Door, 0.45),
                ];
                kit.build(counter(&units, green, marble, brass), at(-2.3, 0.0, -1.5))?;
                kit.build(butler_sink(clay, steel), at(-1.55, 0.90, -1.21))?;
                kit.build(tap(0.2, 0.3, brass), at(-1.55, 0.90, -1.40))?;
                for (i, r) in [0.13, 0.11, 0.09].into_iter().enumerate() {
                    kit.build(
                        pan(r, 0.07, copper, brass),
                        at(-0.7 + 0.45 * i as f32, 0.90, -1.15),
                    )?;
                }
                kit.build(pot(0.11, 0.13, copper, brass), at(0.05, 0.90, -1.3))?;
                let (tub, water) = bathtub(green, clay, brass);
                kit.build(tub, turned(1.6, 0.0, 0.0, 20.0))?;
                let sea = kit.plain(Matter::water());
                kit.set(sea, water, turned(1.6, 0.0, 0.0, 20.0))?;
                kit.build(washbasin(clay, brass), at(-1.6, 0.0, 0.3))?;
                kit.set(
                    linen,
                    towel(Vec2::new(0.45, 1.1), 0.012, 1),
                    at(-0.4, 0.95, 0.4),
                )?;
                kit.build(
                    {
                        let mut a = Assembly::new();
                        a.add(
                            brass,
                            ferron_light::craft::tube(
                                &[Vec3::X * -0.35, Vec3::X * 0.35],
                                |_| 0.01,
                                16,
                            ),
                        );
                        a
                    },
                    at(-0.4, 0.95, 0.4),
                )?;
            }
            "table" => {
                kit.build(
                    table(Vec3::new(1.8, 0.75, 0.9), turned_leg(0.72, 0.07), oak),
                    at(0.0, 0.0, 0.0),
                )?;
                let y = 0.7502;
                kit.set(glass, wine_glass(), at(-0.35, y, 0.1))?;
                let red = kit.plain(Matter {
                    deep: Bands([80.0, 900.0, 1500.0, 1200.0]),
                    ..Matter::water()
                });
                kit.set(red, wine(), at(-0.35, y, 0.1))?;
                kit.set(glass, wine_glass(), at(-0.2, y, -0.1))?;
                kit.set(glass, tumbler(), at(-0.05, y, 0.2))?;
                let olive = kit.plain(Matter {
                    deep: Bands([150.0, 40.0, 150.0, 260.0]),
                    ..Matter::glass()
                });
                kit.set(olive, bottle(), at(-0.55, y, -0.15))?;
                kit.set(clay, plate(0.13), at(0.2, y, 0.15))?;
                kit.set(clay, bowl(0.13, 0.08), at(0.5, y, -0.1))?;
                kit.set(clay, cup(0.04, 0.08), turned(0.42, y, 0.25, -30.0))?;
                let red = kit.plain(Matter::glossy(Bands::of_srgb([170, 32, 24]), 0.25));
                let yellow = kit.plain(Matter::glossy(Bands::of_srgb([236, 190, 40]), 0.4));
                for (i, (x, z)) in [(0.0, 0.0), (0.075, 0.02), (0.03, 0.07)]
                    .into_iter()
                    .enumerate()
                {
                    kit.set(
                        if i == 1 { yellow } else { red },
                        if i == 1 { lemon() } else { apple() },
                        at(0.47 + x, y + 0.018, -0.13 + z),
                    )?;
                }
                kit.set(copper, vase(0.28), at(-0.75, y, 0.05))?;
                kit.set(glass, prism(0.05, 0.10), turned(0.72, y, 0.2, 30.0))?;
                kit.build(kettle(copper, brass), turned(0.75, y, -0.2, 20.0))?;
                kit.build(
                    lying_book(Vec3::new(0.035, 0.24, 0.16), 9, backs, pages),
                    turned(0.05, y, -0.25, 12.0),
                )?;
                eye = Eye {
                    fov: 0.62,
                    ..Eye::towards(Vec3::new(0.1, 1.25, 1.55), Vec3::new(0.05, 0.80, 0.0))
                };
            }
            "lamps" => {
                let shade = kit.skin(cloth(
                    25,
                    [[214, 196, 160], [222, 206, 174]],
                    0.0011,
                    0.45,
                    0.35,
                    512,
                ))?;
                let washi = kit.skin(paper(42, [250, 244, 232], 0.6, 0.35, 512))?;
                let inner = kit.plain(Matter::glossy(Bands::of_srgb([240, 238, 232]), 0.3));
                let wax = kit.plain(Matter::glossy(Bands::of_srgb([240, 228, 200]), 0.4));
                let warm = globe(0.028);
                let lit = kit.lamp(kelvins(2700.0), 600.0, &warm);
                let wire = filament();
                let hot = kit.lamp(kelvins(2200.0), 250.0, &wire);
                let fire = flame();
                let burn = kit.lamp(kelvins(1850.0), 12.0, &fire);
                let set = |kit: &mut Kit,
                           lamp: Lamp,
                           shape: &Mesh,
                           skin,
                           place: Affine3A|
                 -> Result<(), Failed> {
                    kit.build(lamp.body, place)?;
                    let mut lights = Assembly::new();
                    lights.copies(skin, shape.clone(), lamp.lights);
                    kit.build(lights, place)?;
                    Ok(())
                };
                kit.build(
                    table(Vec3::new(2.4, 0.75, 0.7), turned_leg(0.72, 0.07), oak),
                    at(-0.7, 0.0, -0.4),
                )?;
                set(
                    &mut kit,
                    desk_lamp(green, inner, steel),
                    &warm,
                    lit,
                    turned(-1.6, 0.7502, -0.4, 0.0),
                )?;
                set(
                    &mut kit,
                    shaded_lamp(0.55, clay, shade, brass),
                    &warm,
                    lit,
                    at(-0.2, 0.7502, -0.5),
                )?;
                set(
                    &mut kit,
                    candle(0.2, 0.011, wax, iron, 3),
                    &fire,
                    burn,
                    at(-0.8, 0.7502 + 0.195, -0.25),
                )?;
                kit.build(candlestick(0.2, brass), at(-0.8, 0.7502, -0.25))?;
                set(
                    &mut kit,
                    shaded_lamp(1.6, iron, shade, brass),
                    &warm,
                    lit,
                    at(2.7, 0.0, -0.8),
                )?;
                set(
                    &mut kit,
                    lantern(0.25, washi, iron),
                    &warm,
                    lit,
                    at(1.2, 1.5, -0.6),
                )?;
                set(
                    &mut kit,
                    bare_bulb(0.6, pane, brass),
                    &wire,
                    hot,
                    at(0.5, 2.5, -0.3),
                )?;
                set(
                    &mut kit,
                    pendant(0.6, copper, inner, brass),
                    &warm,
                    lit,
                    at(-2.4, 2.4, -0.5),
                )?;
                let milk = kit.plain(Matter {
                    thin: true,
                    through: Bands([0.55; 4]),
                    ..Matter::glossy(Bands([0.35; 4]), 0.3)
                });
                set(
                    &mut kit,
                    sconce(brass, milk),
                    &warm,
                    lit,
                    at(2.0, 1.6, -1.5),
                )?;
                let (_, tube) = neon("FERRON", 0.28);
                let gas = kit.lamp(Bands::of_lit_colour([1.0, 0.16, 0.05]), 900.0, &tube);
                kit.set(gas, tube, at(-0.9, 1.95, -1.44))?;
                set(
                    &mut kit,
                    chandelier(8, 0.4, 0.2, brass, wax, iron),
                    &fire,
                    burn,
                    at(-1.2, 2.6, 0.4),
                )?;
            }
            _ => {
                let tree_ = Growth {
                    high: 2.6,
                    wide: 1.8,
                    bare: 0.7,
                    trunk: 0.05,
                    leaves: 5000,
                    leaf: 0.06,
                };
                let plant = |kit: &mut Kit,
                             wood,
                             (stem, leaf): (Mesh, Mesh),
                             place|
                 -> Result<(), Failed> {
                    if !stem.faces.is_empty() {
                        kit.set(wood, stem, place)?;
                    }
                    kit.set(leaves, leaf, place)?;
                    Ok(())
                };
                plant(&mut kit, bark, tree(&tree_, 5), at(-2.6, 0.0, -0.4))?;
                for (i, (kind, x, z)) in [
                    (Pot::Rubber, -1.35, 0.0),
                    (Pot::Fern, -0.55, 0.6),
                    (Pot::Sword, 0.05, 0.0),
                    (Pot::Herb, 0.45, 0.9),
                    (Pot::Palm, 1.0, -0.3),
                ]
                .into_iter()
                .enumerate()
                {
                    let r = if kind == Pot::Herb { 0.07 } else { 0.15 };
                    kit.build(flowerpot(r, r * 1.7, terracotta, earth), at(x, 0.0, z))?;
                    plant(
                        &mut kit,
                        dark,
                        potted(kind, i as u32),
                        at(x, r * 1.7 * 0.94, z),
                    )?;
                }
                let (leaf, inside) = hedge(Vec3::new(1.0, 1.0, 0.5), false, 1500, 0.05, 3);
                plant(&mut kit, dark, (inside, leaf), at(2.3, 0.0, -0.8))?;
                plant(
                    &mut kit,
                    bark,
                    ivy(Vec2::new(1.6, 2.6), 6, 900, 4),
                    at(-0.6, 0.0, -1.5),
                )?;
                kit.set(leaves, grass(1600, 0.09, 4), at(1.9, 0.0, 0.8))?;
                let rose = kit.skin(petals(3, [[214, 60, 70], [170, 24, 44]], 0.16, 512))?;
                let [stems, leaf, petal] = flowers(9, 0.38, 0.14, 0.06, 6);
                kit.set(clay, vase(0.24), at(-0.05, 0.0, 1.3))?;
                kit.set(dark, stems, at(-0.05, 0.05, 1.3))?;
                kit.set(leaves, leaf, at(-0.05, 0.05, 1.3))?;
                kit.set(rose, petal, at(-0.05, 0.05, 1.3))?;
            }
        }
        let triangles: usize = kit.triangles();
        let made = since(start);
        let begin = now();
        let stage = Stage::new(gpu, &mut kit.world, Way::best(gpu))?;
        let staged = since(begin);
        // Other eyes: x,y,z,x,y,z,fov from where to where, with a semicolon between two.
        let mut eyes = vec![eye];
        if let Ok(all) = std::env::var("EYE") {
            eyes.clear();
            for at in all.split(';') {
                let v: Vec<f32> = at.split(',').map(str::parse).collect::<Result<_, _>>()?;
                let [a, b, c, d, e, f, fov] = v[..] else {
                    return Err("each EYE needs seven numbers".into());
                };
                let eye = Eye::towards([a, b, c].into(), [d, e, f].into());
                eyes.push(Eye { fov, ..eye });
            }
        }
        for (number, eye) in eyes.into_iter().enumerate() {
            let film = film::exact(gpu, &stage, SIZE, eye, passes)?;
            let white = film::white(&film);
            film::write(
                &folder.join(format!("things-{name}-{number}.png")),
                SIZE,
                &film::shown(&film, white, Bands::of_light(daylight)),
            )?;
        }
        println!(
            "{name:<10} {triangles:7} triangles, made in {made:.0} ms, staged in {staged:.0} ms, all in {:.0} ms",
            since(start)
        );
    }
    Ok(())
}
