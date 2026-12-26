//! Every surface on a board, in the light of a low Sun.

use std::path::Path;

use ferron_gpu::GpuContext;
use ferron_light::craft::*;
use ferron_light::glam::{Affine3A, Quat, Vec2, Vec3};
use ferron_light::{Bands, Eye, Matter, Mesh, Sky, Stage, Sun, Way, World, daylight};

use super::film::{self, Size};
use super::{Failed, now, since};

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
    for sample in one_of_each(1, 4096) {
        let name = sample.name;
        if names.is_empty() || names.iter().any(|n| n == name) {
            let start = now();
            let colour = (sample.make)().colour;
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
    let some: Vec<_> = one_of_each(1, 4096)
        .into_iter()
        .filter(|s| names.is_empty() || names.iter().any(|n| n == s.name))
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
        for (i, sample) in group.iter().enumerate() {
            let start = now();
            let (name, surface) = (sample.name, (sample.make)());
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
            format!("close-{}", group[0].name)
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
