//! Pictures of what is in a file.

use std::path::PathBuf;

use ferron_light::glam::{Affine3A, Quat, Vec2, Vec3};
use ferron_light::{
    Air, AirKind, Bands, Eye, Matter, Mesh, Model, Moment, Reading, Sky, Stage, Way, World,
    daylight,
};

use crate::{Failed, SIZE, gpu, look};

/// What was said as `name=value`.
struct Said(Vec<(String, String)>);

impl Said {
    fn text(&self, name: &str) -> Option<&str> {
        let found = self.0.iter().find(|(n, _)| n == name);
        found.map(|(_, value)| value.as_str())
    }

    fn number(&self, name: &str) -> Result<Option<f32>, Failed> {
        Ok(self.text(name).map(str::parse).transpose()?)
    }

    fn point(&self, name: &str) -> Result<Option<Vec3>, Failed> {
        let Some(text) = self.text(name) else {
            return Ok(None);
        };
        let parts: Vec<f32> = text.split(',').map(str::parse).collect::<Result<_, _>>()?;
        match parts[..] {
            [x, y, z] => Ok(Some(Vec3::new(x, y, z))),
            _ => Err(format!("{name} needs three numbers").into()),
        }
    }
}

#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn now() -> std::time::Instant {
    std::time::Instant::now()
}

#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn since(start: std::time::Instant) -> f64 {
    1000.0 * start.elapsed().as_secs_f64()
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), Failed> {
    let path = PathBuf::from(args.next().ok_or("which file?")?);
    let folder = PathBuf::from(args.next().ok_or("where should the pictures go?")?);
    let said = args
        .map(|arg| {
            let pair = arg.split_once('=').ok_or(format!("{arg} isn't name=value"));
            pair.map(|(name, value)| (name.to_owned(), value.to_owned()))
        })
        .collect::<Result<_, _>>()?;
    let said = Said(said);
    std::fs::create_dir_all(&folder)?;

    let usual = Reading::default();
    let reading = Reading {
        glow: said.number("glow")?.unwrap_or(usual.glow),
        lamp: said.number("lamp")?.unwrap_or(usual.lamp),
        picture: said.number("picture")?.map_or(usual.picture, |v| v as u32),
    };
    let start = now();
    let model = Model::open(&path, &reading)?;
    println!("{}: read in {:.0} ms", path.display(), since(start));
    for note in model.notes() {
        println!("  {note}");
    }
    for (i, motion) in model.motions().iter().enumerate() {
        println!("  motion {i}: {:?}, {} s", motion.name, motion.seconds);
    }
    let pose = match said.number("motion")? {
        Some(motion) => model.pose(motion as usize, said.number("time")?.unwrap_or(0.0)),
        None => model.rest(),
    };
    let tip = said.number("tip")?.unwrap_or(0.0).to_radians();
    let place = Affine3A::from_rotation_x(tip)
        * Affine3A::from_scale(Vec3::splat(said.number("scale")?.unwrap_or(1.0)));
    let mut world = World::new();
    let start = now();
    let placed = model.put_as(&mut world, place, &pose)?;
    println!(
        "  {} things in {:.0} ms",
        placed.things().count(),
        since(start)
    );
    let start = now();
    let shapes = placed.shapes(&model, &pose);
    if !shapes.is_empty() {
        let corners: usize = shapes.iter().map(|(_, mesh)| mesh.points.len()).sum();
        println!(
            "  {} shapes with {corners} corners move by themselves, in {:.2} ms",
            shapes.len(),
            since(start)
        );
    }
    let (low, high) = model
        .bounds(&pose, place)
        .ok_or("there is nothing in this file")?;
    println!("  from {low} to {high} m");

    let eye = eye(&said, &model, &pose, place, low, high)?;
    let size = (high - low).length();
    match said.text("light").unwrap_or("studio") {
        "none" => {}
        "day" => {
            let over = said.number("sun")?.unwrap_or(35.0).to_radians();
            let compass = said.number("compass")?.unwrap_or(200.0).to_radians();
            let air = Air::new(AirKind {
                side: 257,
                ..AirKind::default()
            });
            world.set_sky(air.sky(&Moment::sun_at(over, compass), 0.0));
        }
        "studio" => {
            world.set_sky(studio());
            let grey = Matter::matte(Bands::of_srgb([120; 3]));
            let middle = (low + high) / 2.0;
            let at = Vec3::new(middle.x, low.y - 1e-4 * size, middle.z);
            if said.text("floor") != Some("0") {
                world.add(
                    Mesh::floor(Vec2::splat(40.0 * size), 1.0),
                    grey,
                    Affine3A::from_translation(at),
                )?;
            }
        }
        other => return Err(format!("there is no light {other:?}").into()),
    }
    if let Some((_, sun)) = model.suns(&pose, place).first() {
        let mut sky = world.sky().clone();
        sky.sun.get_or_insert(*sun);
        world.set_sky(sky);
    }
    let passes = said.number("passes")?.map_or(256, |v| v as u32);
    if passes == 0 {
        return Ok(());
    }
    let gpu = gpu()?;
    let start = now();
    let mut stage = Stage::new(&gpu, &mut world, Way::best(&gpu))?;
    gpu.wait_idle()?;
    println!("  on the card in {:.0} ms", since(start));
    let bright = said.number("bright")?.unwrap_or(4.0);
    let name = match (said.text("name"), path.file_stem()) {
        (Some(name), _) => name.to_owned(),
        (None, Some(stem)) => stem.to_string_lossy().into_owned(),
        (None, None) => "file".to_owned(),
    };
    let still = |_: u32, _: &mut Stage, _: &mut wgpu::CommandEncoder| Ok(());
    look(
        &gpu,
        &mut stage,
        still,
        eye,
        passes,
        bright,
        &folder.join(name),
    )
}

fn eye(
    said: &Said,
    model: &Model,
    pose: &ferron_light::Pose,
    place: Affine3A,
    low: Vec3,
    high: Vec3,
) -> Result<Eye, Failed> {
    let fov = said.number("fov")?.map(f32::to_radians);
    if let Some(at) = said.point("eye")? {
        let to = said.point("to")?.unwrap_or((low + high) / 2.0);
        let mut eye = Eye::towards(at, to);
        eye.fov = fov.unwrap_or(eye.fov);
        return Ok(eye);
    }
    let around = [said.number("turn")?, said.number("up")?];
    if around == [None; 2]
        && let Some((_, eye)) = model.eyes(pose, place).first()
    {
        return Ok(*eye);
    }
    // From the front, a little from above and from the right.
    let [turn, up] = [around[0].unwrap_or(25.0), around[1].unwrap_or(15.0)].map(f32::to_radians);
    let fov = fov.unwrap_or(0.6);
    let middle = said.point("to")?.unwrap_or((low + high) / 2.0);
    let from = Quat::from_rotation_y(turn) * Quat::from_rotation_x(-up) * Vec3::Z;
    let half = libm::tanf(fov / 2.0);
    let aspect = SIZE[0] as f32 / SIZE[1] as f32;
    let (right, over) = (from.cross(Vec3::Y).normalize_or(Vec3::X), Vec3::Y);
    let over = (over - from * from.dot(over)).normalize_or(Vec3::Y);
    // So far away that each corner of the box fits.
    let far = (0..8)
        .map(|i| {
            let corner = |bit: u32, low: f32, high: f32| if i >> bit & 1 == 0 { low } else { high };
            let p = Vec3::new(
                corner(0, low.x, high.x),
                corner(1, low.y, high.y),
                corner(2, low.z, high.z),
            ) - middle;
            p.dot(from) + (p.dot(right).abs() / aspect).max(p.dot(over).abs()) / half
        })
        .fold(0.0, f32::max);
    let mut eye = Eye::towards(middle + from * far * 1.08, middle);
    eye.fov = fov;
    Ok(eye)
}

/// Large soft lamps in a grey room, so that metals have something to mirror.
fn studio() -> Sky {
    let white = Bands::of_light(daylight);
    let warm = Bands::of_heat(4500.0);
    Sky::from_fn(257, |d| {
        let lamp = |to: Vec3, wide: f32, high: f32| {
            let to = to.normalize();
            let right = Vec3::Y.cross(to).normalize();
            let up = to.cross(right);
            let ahead = d.dot(to).max(1e-6);
            let (x, y) = (d.dot(right) / ahead, d.dot(up) / ahead);
            let edge = |v: f32, half: f32| ((half - v.abs()) / 0.06).clamp(0.0, 1.0);
            if d.dot(to) > 0.0 {
                edge(x, wide) * edge(y, high)
            } else {
                0.0
            }
        };
        white * (160.0 + 240.0 * d.y.max(0.0))
            + white * (6000.0 * lamp(Vec3::new(-1.0, 0.9, 0.8), 0.45, 0.6))
            + warm * (2500.0 * lamp(Vec3::new(1.0, 0.5, 0.35), 0.25, 0.8))
            + white * (1800.0 * lamp(Vec3::new(0.3, 0.7, -1.0), 0.9, 0.25))
    })
}
