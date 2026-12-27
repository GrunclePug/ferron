//! Compares the live light with pictures that are exactly right. `make light-compare` runs it.
//!
//!     compare <folder> <pictures> <passes of the exact way> <names of rooms ...>
//!
//! It writes both as PNG files, and prints how much the mean of all live pictures is off, how much noise
//! each has, and the milliseconds of its steps. With `FOG=60` in the environment, there is fog in which one
//! can see 60 m, and with `FIRE=0.3,0,0.5`, a camp fire burns at that place.
//!
//!     compare films <folder> <passes of the exact way> <names of rooms ...>
//!
//! This walks through the rooms, makes the pictures clear as in a game, and compares the last one with
//! the exact way.

mod films;
mod rooms;

use std::path::{Path, PathBuf};

use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::Vec3;
use ferron_light::{Bands, Effort, Eye, Haze, Live, Reference, Stage, Way};

const SIZE: [u32; 2] = [960, 540];
type Failed = Box<dyn std::error::Error>;
type Film = Vec<[f32; 3]>;

fn to_xyz(film: Vec<Bands>) -> Film {
    film.into_iter()
        .map(|light| {
            let [x, y, z] = light.to_xyz();
            [x / 0.95047, y, z / 1.08883]
        })
        .collect()
}

/// What a screen shows, with a simple curve for bright light.
fn shown(film: &Film, white: f32) -> Vec<u8> {
    let curve = |v: f32| {
        let v = (v / white).max(0.0);
        let v = v * (1.0 + v / 16.0) / (1.0 + v) * 1.4;
        let v = v.min(1.0);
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
    Ok(ferron_view::image::write_rgba8_png(
        path,
        SIZE[0],
        SIZE[1],
        &shown(film, white),
    )?)
}

/// The exact picture, kept for the next time.
fn exact(
    gpu: &GpuContext,
    stage: &Stage,
    size: [u32; 2],
    eye: Eye,
    passes: u32,
    kept: &Path,
) -> Result<Film, Failed> {
    if let Ok(bytes) = std::fs::read(kept) {
        return Ok(bytemuck::pod_collect_to_vec(&bytes));
    }
    let mut reference = Reference::new(gpu, stage, size, eye, 1)?;
    reference.run(gpu, stage, passes)?;
    let film = to_xyz(reference.read(gpu)?);
    std::fs::write(kept, bytemuck::cast_slice::<[f32; 3], u8>(&film))?;
    Ok(film)
}

/// A number from the environment.
fn number(name: &str, usual: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usual)
}

fn effort() -> Effort {
    let usual = Effort::default();
    Effort {
        photons: number("PHOTONS", usual.photons as f32) as u32,
        coarse: number("COARSE", usual.coarse),
        fine: number("FINE", usual.fine),
        remember: number("REMEMBER", usual.remember as f32) as u32,
        cells: number("CELLS", 2_097_152.0) as u32,
        learned: number("LEARNED", usual.learned),
        brightest: number("BRIGHTEST", usual.brightest),
    }
}

/// Mean of the squares of the errors as parts of the light, without the worst thousandth.
fn noise(film: &Film, truth: &Film, white: f32) -> f64 {
    let small = f64::from(white * 0.02);
    let mut all: Vec<f64> = film
        .iter()
        .zip(truth)
        .map(|(a, b)| {
            let (a, b) = (f64::from(a[1]), f64::from(b[1]));
            (a - b) * (a - b) / (b * b + small * small)
        })
        .collect();
    all.sort_by(f64::total_cmp);
    all.truncate(all.len() - all.len() / 1000);
    all.iter().sum::<f64>() / all.len() as f64
}

/// How many pixels of a picture are far too bright by chance. What makes a picture clear can't tell such
/// a spark from a lamp.
fn sparks(film: &Film, truth: &Film, white: f32) -> usize {
    let both = film.iter().zip(truth);
    both.filter(|(a, b)| a[1] > 8.0 * (b[1] + white)).count()
}

fn main() -> Result<(), Failed> {
    env_logger::init();
    let mut args = std::env::args().skip(1);
    let first = args.next().ok_or("where should the pictures go?")?;
    if first == "films" {
        return films::run(args);
    }
    let folder = PathBuf::from(first);
    let pictures: u32 = args.next().map_or(Ok(64), |a| a.parse())?;
    let passes: u32 = args.next().map_or(Ok(256), |a| a.parse())?;
    let names: Vec<String> = args.collect();
    std::fs::create_dir_all(&folder)?;
    let gpu = GpuContext::new_headless_with_rays().or_else(|_| GpuContext::new_headless(false))?;
    let way = if std::env::var("TREE").is_ok() {
        Way::Tree
    } else {
        Way::best(&gpu)
    };
    println!("{} with {way:?}", gpu.adapter_info.name);
    let names = if names.is_empty() {
        rooms::NAMES.map(str::to_owned).to_vec()
    } else {
        names
    };
    for name in &names {
        let mut room = rooms::room(name).ok_or("there is no such room")?;
        let mut name = name.clone();
        if let Ok(sight) = std::env::var("FOG") {
            room.world.set_haze(Some(Haze::fog(sight.parse()?)));
            name += &format!("-fog-{sight}");
        }
        if let Ok(place) = std::env::var("FIRE") {
            let mut sides = place.split(',').map(str::parse);
            let mut side = || sides.next().ok_or("FIRE needs three numbers");
            let at = Vec3::new(side()??, side()??, side()??);
            room.world.set_smoke(Some(rooms::flames(at)));
            name += "-fire";
        }
        let stage = Stage::new(&gpu, &mut room.world, way)?;
        let kept = folder.join(format!("{name}-{passes}.f32"));
        let truth = exact(&gpu, &stage, SIZE, room.eye, passes, &kept)?;
        write(
            &folder.join(format!("{name}-exact.png")),
            &truth,
            room.white,
        )?;

        let mut live = Live::new(&gpu, &stage, SIZE, effort())?;
        live.measure(&gpu);
        let warm = number("WARM", 48.0) as u32;
        let mut sum: Film = vec![[0.0; 3]; truth.len()];
        let mut noises = vec![];
        let mut bright = 0;
        let mut times: Vec<Vec<(&str, f64)>> = vec![];
        for picture in 0..warm + pictures {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            // Any place in the pixel, like the exact way.
            let jitter = [
                0.5 + picture as f32 * 0.754_877_7,
                0.5 + picture as f32 * 0.569_840_3,
            ]
            .map(|v| v - libm::floorf(v));
            live.encode(
                &gpu,
                &mut encoder,
                &stage,
                room.eye,
                jitter,
                1.0 / room.white,
            )?;
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle()?;
            if picture < warm && picture != 0 {
                continue;
            }
            let film: Film = read_float_texture(&gpu, live.light())?
                .into_iter()
                .map(|[x, y, z, _]| [x, y, z])
                .collect();
            if picture == 0 {
                write(&folder.join(format!("{name}-first.png")), &film, room.white)?;
                println!(
                    "{name}: noise of the very first picture {:.3}",
                    noise(&film, &truth, room.white)
                );
                continue;
            }
            times.push(live.times(&gpu)?);
            noises.push(noise(&film, &truth, room.white));
            bright += sparks(&film, &truth, room.white);
            if picture == warm {
                write(&folder.join(format!("{name}-one.png")), &film, room.white)?;
            }
            for (sum, light) in sum.iter_mut().zip(&film) {
                for (sum, light) in sum.iter_mut().zip(light) {
                    *sum += light / pictures as f32;
                }
            }
        }
        std::fs::write(
            folder.join(format!("{name}-live.f32")),
            bytemuck::cast_slice::<[f32; 3], u8>(&sum),
        )?;
        write(&folder.join(format!("{name}-live.png")), &sum, room.white)?;
        // Red where the live light is too strong, blue where it is too weak: full at 20%.
        let off: Film = sum
            .iter()
            .zip(&truth)
            .map(|(a, b)| {
                let part = (a[1] - b[1]) / (b[1] + 0.02 * room.white) * 5.0;
                [part.max(0.0), 0.0, (-part).max(0.0)]
            })
            .collect();
        let bytes: Vec<u8> = off
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], 1.0].map(|v| (v.min(1.0) * 255.0) as u8))
            .collect();
        ferron_view::image::write_rgba8_png(
            &folder.join(format!("{name}-off.png")),
            SIZE[0],
            SIZE[1],
            &bytes,
        )?;
        let mean =
            |film: &Film| film.iter().map(|p| f64::from(p[1])).sum::<f64>() / film.len() as f64;
        let mut parts: Vec<f64> = sum
            .iter()
            .zip(&truth)
            .map(|(a, b)| f64::from((a[1] - b[1]).abs() / (b[1] + 0.02 * room.white)))
            .collect();
        parts.sort_by(f64::total_cmp);
        let place = |part: f64| parts[(part * (parts.len() - 1) as f64) as usize] * 100.0;
        println!(
            "{name}: light {:.4} of the exact one, off by {:.1}% (half of the pixels), {:.1}% (90%), {:.1}% (99%)",
            mean(&sum) / mean(&truth),
            place(0.5),
            place(0.9),
            place(0.99)
        );
        noises.sort_by(f64::total_cmp);
        println!(
            "{name}: noise of a picture {:.4}, {} sparks, {} cells",
            noises[noises.len() / 2],
            bright / pictures.max(1) as usize,
            live.cells(&gpu)?
        );
        let mut whole = 0.0;
        if !times[0].is_empty() {
            for step in 0..times[0].len() {
                let mut all: Vec<f64> = times.iter().map(|t| t[step].1).collect();
                all.sort_by(f64::total_cmp);
                let middle = all[all.len() / 2];
                whole += middle;
                print!("{} {middle:.2}, ", times[0][step].0);
            }
            println!("together {whole:.2} ms");
        }
    }
    Ok(())
}
