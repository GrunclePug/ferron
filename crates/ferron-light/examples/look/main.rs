//! Writes pictures to look at, the exact way and live.
//!
//!     look sky <folder> <passes of the exact way> <names of times ...>
//!
//! This is a place outdoors on the 6th of October 2025 in the middle of Europe, with the sky as `Air` works it
//! out: at noon, in the golden hour, in the blue hour, at full moon, and with clouds, flat ones and heaps. `make light-look` runs it.
//!
//!     look file <file> <folder> <what else ...>
//!
//! This opens a `.glb` or `.gltf`, and says what is in it. What else there is to say has the form `name=value`:
//!
//! * `name=chess` is the name of the pictures.
//! * `passes=512` is for the exact way. With 0, there are no pictures, only what is in the file and how long it
//!   takes to read.
//! * `eye=1,2,3` and `to=0,0,0` are where the camera is and to where it looks, and `fov=40` its angle in degrees.
//!   Without them, it is the first camera of the file, or one that sees everything from the front. `turn=30` and
//!   `up=20` go around by so many degrees.
//! * `light=studio` has large lamps around and a floor, `light=day` the sky with a Sun `sun=35` degrees high in the
//!   direction `compass=200`, and `light=none` only what shines in the file.
//! * `scale=0.01` makes it smaller, and `tip=-90` puts one upright that lies on its back.
//! * `motion=0` and `time=0.5` show a moment of a motion.
//! * `glow=300` is the luminance of light that is 1 in the file, and `bright=5` makes the picture darker or
//!   brighter.

mod files;
mod outdoors;

use std::path::{Path, PathBuf};

use ferron_denoise::{Denoiser, Frame};
use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::{Vec2, Vec3};
use ferron_light::{
    Air, AirKind, Bands, Clouds, Effort, Eye, Live, Moment, Place, Reference, Sky, Stage, Way,
};

const SIZE: [u32; 2] = [1280, 720];
type Failed = Box<dyn std::error::Error>;
type Film = Vec<[f32; 3]>;

/// XYZ over that of daylight.
fn to_xyz(film: Vec<Bands>) -> Film {
    film.into_iter()
        .map(|light| {
            let [x, y, z] = light.to_xyz();
            [x / 0.95047, y, z / 1.08883]
        })
        .collect()
}

/// The luminance that looks white when a camera chooses by itself: `bright` times the usual brightness of what
/// isn't black in the picture.
fn white_of(film: &Film, bright: f32) -> f32 {
    let mean = film.iter().map(|p| p[1]).sum::<f32>() / film.len() as f32;
    let lit = film.iter().map(|p| p[1]).filter(|y| *y > 1e-3 * mean);
    let (sum, count) = lit.fold((0.0, 0.0), |(sum, count), y| {
        (sum + libm::logf(y), count + 1.0)
    });
    if count > 0.0 {
        bright * libm::expf(sum / count)
    } else {
        1.0
    }
}

/// What a screen shows, with a simple curve for bright light.
fn shown(film: &Film, white: f32) -> Vec<u8> {
    let curve = |v: f32| {
        let v = (v / white).max(0.0);
        let v = (v * (1.0 + v / 16.0) / (1.0 + v) * 1.4).min(1.0);
        let v = if v < 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * libm::powf(v, 1.0 / 2.4) - 0.055
        };
        (v * 255.0 + 0.5) as u8
    };
    let mut bytes = vec![];
    for [x, y, z] in film {
        let (x, z) = (x * 0.95047, z * 1.08883);
        bytes.extend([
            curve(3.2404542 * x - 1.5371385 * y - 0.4985314 * z),
            curve(-0.969266 * x + 1.8760108 * y + 0.041556 * z),
            curve(0.0556434 * x - 0.2040259 * y + 1.0572252 * z),
            255,
        ]);
    }
    bytes
}

fn write(path: &Path, film: &Film, white: f32) -> Result<(), Failed> {
    let bytes = shown(film, white);
    Ok(ferron_view::image::write_rgba8_png(
        path, SIZE[0], SIZE[1], &bytes,
    )?)
}

/// Halton's points, which cover a pixel evenly.
fn halton(index: u32) -> [f32; 2] {
    [2, 3].map(|base| {
        let (mut part, mut left, mut at) = (1.0, index % 64 + 1, 0.0);
        while left > 0 {
            part /= base as f32;
            at += part * (left % base) as f32;
            left /= base;
        }
        at
    })
}

/// Both pictures of a world: `<name>-exact.png`, and `<name>-live.png`, which is what a game shows after half a
/// second. `before` changes the world before each picture, from the number of pictures that are still to come.
fn look(
    gpu: &GpuContext,
    stage: &mut Stage,
    mut before: impl FnMut(u32, &mut Stage, &mut wgpu::CommandEncoder) -> Result<(), Failed>,
    eye: Eye,
    passes: u32,
    bright: f32,
    path: &Path,
) -> Result<(), Failed> {
    let mut reference = Reference::new(gpu, stage, SIZE, eye, 1)?;
    reference.run(gpu, stage, passes)?;
    let film = to_xyz(reference.read(gpu)?);
    let white = white_of(&film, bright);
    let name = path.display();
    write(&PathBuf::from(format!("{name}-exact.png")), &film, white)?;
    // Without the disc of the Sun, which would be most of it.
    let mean =
        |film: &Film| film.iter().map(|p| p[1].min(20.0 * white)).sum::<f32>() / film.len() as f32;
    let exact = mean(&film);

    let mut live = Live::new(gpu, stage, SIZE, Effort::default())?;
    let mut denoiser = Denoiser::new(gpu, SIZE, SIZE)?;
    for picture in 0..40 {
        let jitter = halton(picture);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        before(39 - picture, stage, &mut encoder)?;
        live.encode(gpu, &mut encoder, stage, eye, jitter, 1.0 / white)?;
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let frame = Frame {
            light: &view(live.light()),
            knows_noise: true,
            diffuse: &view(live.diffuse()),
            specular: &view(live.specular()),
            normal: &view(live.normal()),
            motion: &view(live.motion()),
            mirrored_motion: Some(&view(live.mirrored_motion())),
            jitter,
            exposure: 1.0 / white,
        };
        denoiser.encode(gpu, &mut encoder, &frame);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
    }
    let film: Film = read_float_texture(gpu, denoiser.picture())?
        .into_iter()
        .map(|[x, y, z, _]| [x, y, z])
        .collect();
    write(&PathBuf::from(format!("{name}-live.png")), &film, white)?;
    println!(
        "{name}: {exact:.4} cd/m² on average, live {:+.1} %, white is {white:.4} cd/m²",
        100.0 * (mean(&film) / exact - 1.0)
    );
    Ok(())
}

/// When the Sun is so high in degrees, going down. The day begins at noon.
fn when(place: &Place, noon: f64, over: f32) -> f64 {
    let sine = libm::sinf(over.to_radians());
    let (mut from, mut to) = (noon, noon + 12.0 * 3600.0);
    for _ in 0..40 {
        let middle = (from + to) / 2.0;
        if Moment::at(place, middle).sun.y > sine {
            from = middle;
        } else {
            to = middle;
        }
    }
    from
}

fn sky(mut args: impl Iterator<Item = String>) -> Result<(), Failed> {
    let folder = PathBuf::from(args.next().ok_or("where should the pictures go?")?);
    let passes: u32 = args.next().map_or(Ok(256), |a| a.parse())?;
    let names: Vec<String> = args.collect();
    std::fs::create_dir_all(&folder)?;
    let gpu = gpu()?;
    let (mut world, eye) = outdoors::world();
    let air = Air::new(AirKind {
        side: 257,
        ..AirKind::default()
    });
    let place = Place {
        north: 47.5,
        east: 11.0,
    };
    // Noon there on the 6th of October 2025.
    let noon = 1_759_752_000.0 - 2640.0 - 720.0;
    let few = Clouds::default();
    let many = Clouds {
        cover: 0.95,
        depth: 18.0,
        height: 1200.0,
        ..few
    };
    let high = Clouds {
        cover: 0.6,
        depth: 1.5,
        height: 7000.0,
        size: 6000.0,
        ..few
    };
    let heaps = Clouds {
        depth: 20.0,
        tall: 700.0,
        ..few
    };
    let mut stage: Option<Stage> = None;
    for (name, time, clouds, bright) in [
        ("noon", noon, None, 5.0),
        ("golden", when(&place, noon, 4.0), None, 5.0),
        ("sunset", when(&place, noon, 0.3), None, 5.0),
        ("blue", when(&place, noon, -5.0), None, 7.0),
        ("moon", noon + 11.0 * 3600.0, None, 9.0),
        ("clouds", noon + 1.5 * 3600.0, Some(few), 5.0),
        ("grey", noon, Some(many), 5.0),
        ("red", when(&place, noon, -0.5), Some(high), 6.0),
        ("heaps", noon + 1.5 * 3600.0, Some(heaps), 5.0),
        ("heaps-wide", noon + 1.5 * 3600.0, Some(heaps), 5.0),
        ("heaps-wind", noon + 1.5 * 3600.0, Some(heaps), 5.0),
        ("heaps-low", when(&place, noon, 2.0), Some(heaps), 5.0),
        ("heaps-red", when(&place, noon, -0.7), Some(heaps), 6.0),
        ("heaps-moon", noon + 11.0 * 3600.0, Some(heaps), 9.0),
        ("heaps-evening", when(&place, noon, 6.0), Some(heaps), 5.0),
    ] {
        if !names.is_empty() && !names.iter().any(|n| n == name) {
            continue;
        }
        let moment = Moment::at(&place, time);
        let sky = air.sky_with(&moment, 0.0, clouds.as_ref());
        describe(name, &moment, &sky);
        world.set_sky(sky);
        let stage = match &mut stage {
            None => stage.insert(Stage::new(&gpu, &mut world, Way::best(&gpu))?),
            Some(stage) => {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                stage.update(&gpu, &mut encoder, &mut world)?;
                gpu.queue.submit(Some(encoder.finish()));
                stage
            }
        };
        // From a balloon one sees the shadows of the clouds.
        let eye = match name {
            "heaps-wide" | "heaps-wind" => {
                Eye::towards(Vec3::new(0.0, 500.0, 0.0), Vec3::new(-1000.0, 360.0, 500.0))
            }
            _ => eye,
        };
        // In a wind of 10 m/s, which ends where the exact picture is.
        let blow = |left: u32, stage: &mut Stage, encoder: &mut wgpu::CommandEncoder| {
            if let (Some(clouds), "heaps-wind") = (clouds, name) {
                let drift = Vec2::new(-10.0 / 60.0 * left as f32, 0.0);
                let clouds = Clouds { drift, ..clouds };
                world.set_sky(air.sky_with(&moment, 0.0, Some(&clouds)));
                stage.update(&gpu, encoder, &mut world)?;
            }
            Ok(())
        };
        look(&gpu, stage, blow, eye, passes, bright, &folder.join(name))?;
    }
    Ok(())
}

fn describe(name: &str, moment: &Moment, sky: &Sky) {
    let over = libm::asinf(moment.sun.y).to_degrees();
    let sun = sky.sun.map_or(0.0, |sun| sun.light.luminance());
    println!("{name}: the Sun is {over:.1}° high, and the lamp in the sky gives {sun:.3} lux");
}

fn gpu() -> Result<GpuContext, Failed> {
    let gpu = GpuContext::new_headless(false)?;
    println!("{} with {:?}", gpu.adapter_info.name, Way::best(&gpu));
    Ok(gpu)
}

fn main() -> Result<(), Failed> {
    env_logger::init();
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("sky") => sky(args),
        Some("file") => files::run(args),
        _ => Err("say `look sky <folder>` or `look file <file> <folder>`".into()),
    }
}
