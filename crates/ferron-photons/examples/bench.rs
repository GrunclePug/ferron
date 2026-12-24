//! How fast light in 3D settles, for each way to join paths. `make volume-bench` runs it.
//!
//! `check` as an argument compares the plain way with the fast one instead, scene by scene, and
//! names of scenes limit the run to those.

use ferron_gpu::GpuContext;
use ferron_photons::volume::Pacer;
use ferron_photons::volume::presets::PresetId;
use ferron_photons::volume::scene::{Matter, Scene};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::tracer::{Joints, Method, TraceSettings, Tracer};

const WIDTH: u32 = 480;
const HEIGHT: u32 = 270;
const PIXELS: usize = (WIDTH * HEIGHT) as usize;

type Failed = Box<dyn std::error::Error>;
type Film = Vec<[f32; 3]>;

/// Gather light until `enough` says so, from the passes and the milliseconds so far.
fn gather(
    gpu: &GpuContext,
    id: PresetId,
    method: Method,
    seed: u32,
    soft: bool,
    enough: impl Fn(u32, f64) -> bool,
) -> Result<(Film, u32, f64), Failed> {
    let mut preset = id.build();
    if soft {
        soften(&mut preset.scene);
    }
    let mut tracer = Tracer::new(gpu, WIDTH, HEIGHT, PIXELS as u32)?;
    tracer.set_scene(&preset.scene)?;
    tracer.set_eye(preset.eye());
    tracer.set_settings(TraceSettings {
        method,
        bounces: preset.bounces,
        radius: preset.radius,
        seed,
    });
    let mut pacer = Pacer::new(gpu, 10.0);
    let mut total = 0.0;
    while !enough(tracer.passes(), total) {
        total += pacer.pass(gpu, &mut tracer)?;
    }
    Ok((tracer.read(gpu)?, tracer.passes(), total))
}

/// Mean difference of the pixels from the right film, over their brightness.
fn error(film: &Film, right: &Film) -> f64 {
    let bright = mean(right);
    film.iter()
        .zip(right)
        .map(|(a, b)| {
            let off: f64 = (0..3).map(|i| f64::from((a[i] - b[i]).abs())).sum();
            let light: f64 = b.iter().map(|part| f64::from(*part)).sum();
            off / (light + 0.15 * bright)
        })
        .sum::<f64>()
        / film.len() as f64
}

fn mean(film: &Film) -> f64 {
    film.iter().map(|xyz| f64::from(xyz[1])).sum::<f64>() / film.len() as f64
}

const fn joined(aim_eye: bool, connect: bool, merge: bool) -> Method {
    Method::Joined(Joints {
        aim_eye,
        connect,
        merge,
    })
}

const METHODS: [(&str, Method); 6] = [
    ("plain", Method::Plain { aim: true }),
    ("eye", joined(true, false, false)),
    ("eye, lines", joined(true, true, false)),
    ("meeting", joined(false, false, true)),
    ("eye, meeting", joined(true, false, true)),
    ("all", joined(true, true, true)),
];

fn main() -> Result<(), Failed> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let has = |word: &str| arguments.iter().any(|argument| argument == word);
    let gpu = GpuContext::new_headless(has("--software"))?;
    let named: Vec<PresetId> = PresetId::ALL
        .into_iter()
        .filter(|id| has(id.slug()))
        .collect();
    let scenes = if named.is_empty() {
        PresetId::ALL.to_vec()
    } else {
        named
    };
    if has("check") {
        return check(&gpu, &scenes);
    }
    println!("{} | {WIDTH}x{HEIGHT}", gpu.adapter_info.name);
    println!("Error after 250 ms on the GPU (milliseconds for a pass)");
    print!("| scene |");
    for (name, _) in METHODS {
        print!(" {name} |");
    }
    println!();
    for id in scenes {
        let (right, _, _) = gather(&gpu, id, METHODS[5].1, 99, false, |_, total| total > 6000.0)?;
        print!("| {} |", id.slug());
        for (_, method) in METHODS {
            let (film, passes, total) =
                gather(&gpu, id, method, 1, false, |_, total| total > 250.0)?;
            print!(
                " {:.3} ({:.2}) |",
                error(&film, &right),
                total / f64::from(passes)
            );
        }
        println!();
    }
    Ok(())
}

/// Make lamps larger and beams wider, with the same light, so that the plain way finds them too.
fn soften(scene: &mut Scene) {
    if let Some(sun) = &mut scene.sun {
        sun.radius *= 12.0;
    }
    for thing in &mut scene.things {
        let Matter::Lamp(lamp) = &mut thing.matter else {
            continue;
        };
        if lamp.spread < 20.0 {
            let before = libm::sinf(lamp.spread.to_radians());
            lamp.spread = 35.0;
            let after = libm::sinf(lamp.spread.to_radians());
            lamp.radiance *= before * before / (after * after);
        }
        if let Shape::Ball(radius) | Shape::Disc(radius, _) = &mut thing.shape {
            let before = *radius;
            *radius = before.max(0.3);
            lamp.radiance *= before * before / (*radius * *radius);
        }
    }
}

/// Compare the light in each part of the picture. The spread of a few runs tells how much
/// chance explains.
fn check(gpu: &GpuContext, scenes: &[PresetId]) -> Result<(), Failed> {
    const RUNS: u32 = 6;
    let tile = 30;
    let columns = WIDTH as usize / tile;
    let tiles = |film: &Film| -> Vec<f64> {
        let mut sums = vec![0.0; columns * (HEIGHT as usize / tile)];
        for (index, xyz) in film.iter().enumerate() {
            let (x, y) = (index % WIDTH as usize, index / WIDTH as usize);
            sums[y / tile * columns + x / tile] += f64::from(xyz[1]) / (tile * tile) as f64;
        }
        sums
    };
    for id in scenes {
        println!("{}:", id.slug());
        let mut right: Option<(Vec<f64>, Vec<f64>)> = None;
        for (name, method) in [METHODS[0], METHODS[2], METHODS[5]] {
            let mut all = Vec::new();
            for seed in 0..RUNS {
                let film = gather(gpu, *id, method, seed, true, |passes, _| passes >= 256)?.0;
                all.push(tiles(&film));
            }
            let count = f64::from(RUNS);
            let means: Vec<f64> = (0..all[0].len())
                .map(|i| all.iter().map(|run| run[i]).sum::<f64>() / count)
                .collect();
            let spread: Vec<f64> = (0..all[0].len())
                .map(|i| {
                    let square: f64 = all
                        .iter()
                        .map(|run| {
                            let off = run[i] - means[i];
                            off * off
                        })
                        .sum();
                    square / (count - 1.0) / count
                })
                .collect();
            let whole = means.iter().sum::<f64>() / means.len() as f64;
            match &right {
                None => {
                    println!("  {name}: {whole:.5}");
                    right = Some((means, spread));
                }
                Some((other, other_spread)) => {
                    let whole_other = other.iter().sum::<f64>() / other.len() as f64;
                    let square: f64 = (0..means.len())
                        .map(|i| {
                            let off = means[i] - other[i];
                            off * off / (spread[i] + other_spread[i] + 1e-14)
                        })
                        .sum();
                    let off: f64 = (0..means.len())
                        .map(|i| (means[i] - other[i]).abs())
                        .sum::<f64>()
                        / means.len() as f64;
                    if std::env::var_os("MAP").is_some() {
                        for row in 0..means.len() / columns {
                            for column in 0..columns {
                                let i = row * columns + column;
                                print!("{:7.2}", 100.0 * (means[i] / other[i] - 1.0));
                            }
                            println!();
                        }
                    }
                    println!(
                        "  {name}: {:+.3}% light, parts off by {:.3}%, {:.2} times the spread",
                        100.0 * (whole / whole_other - 1.0),
                        100.0 * off / whole_other,
                        (square / means.len() as f64).sqrt()
                    );
                }
            }
        }
    }
    Ok(())
}
