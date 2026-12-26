//! How fast light in 3D settles, for each way to join paths. `make light-bench` runs it.
//!
//! `check` as an argument compares the plain way with the fast one instead, scene by scene, and
//! names of scenes limit the run to those. `levels` measures water whose surface is given by numbers
//! on a grid. `times` measures the time for a pass alone, also with paths that carry the polarisation
//! of their light, and prints a number made from every bit of the light, to see whether a change made a
//! scene slower or different. `waves` measures what light costs that is a wave: passes of those scenes at
//! 1600x900, the opening of a camera, the film of a bubble, and tables.

use std::time::Instant;

use ferron_gpu::{GpuContext, Pace};
use ferron_photons::volume::optics::{Bubble, Mist, Opening, Soap};
use ferron_photons::volume::presets::{Preset, PresetId};
use ferron_photons::volume::scene::{Haze, Matter, Scene, Toward};
use ferron_photons::volume::shape::{Shape, Wave};
use ferron_photons::volume::tracer::{Joints, Look, Method, TraceSettings, Tracer};
use ferron_photons::volume::{Guides, Level, LevelBuffers, Pacer};
use glam::Vec3;

const WIDTH: u32 = 480;
const HEIGHT: u32 = 270;
const PIXELS: usize = (WIDTH * HEIGHT) as usize;

type Failed = Box<dyn std::error::Error>;
type Film = Vec<[f32; 3]>;

/// Gather light with some passes. Returns the milliseconds of a pass too.
fn gather(
    gpu: &GpuContext,
    id: PresetId,
    method: Method,
    seed: u32,
    soft: bool,
    passes: u32,
) -> Result<(Film, f64), Failed> {
    let mut preset = id.build();
    if soft {
        soften(&mut preset.scene);
    }
    gather_from(gpu, &preset, method, seed, passes, false)
}

/// The same for a scene that is there, and with polarised light.
fn gather_from(
    gpu: &GpuContext,
    preset: &Preset,
    method: Method,
    seed: u32,
    passes: u32,
    polarised: bool,
) -> Result<(Film, f64), Failed> {
    let mut tracer = Tracer::new(gpu, WIDTH, HEIGHT, PIXELS as u32)?;
    preset.show(&mut tracer)?;
    tracer.set_settings(TraceSettings {
        method,
        bounces: preset.bounces,
        radius: preset.radius,
        seed,
    });
    tracer.set_polarised(polarised);
    let mut pacer = Pacer::new(gpu, 6.0);
    let mut times = Vec::new();
    for _ in 0..passes {
        times.push(pacer.pass(gpu, &mut tracer)?);
    }
    Ok((tracer.read(gpu)?, fast(times)))
}

/// Mean of the fastest quarter, because other programs use the graphics card as well.
fn fast(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    let fast = &times[..times.len().div_ceil(4)];
    fast.iter().sum::<f64>() / fast.len() as f64
}

/// Milliseconds for what a denoiser wants to know, at 1920x1080.
fn guides(gpu: &GpuContext, id: PresetId) -> Result<f64, Failed> {
    let preset = id.build();
    let mut tracer = Tracer::new(gpu, 1920, 1080, 64)?;
    preset.show(&mut tracer)?;
    let mut guides = Guides::new(gpu, 1920, 1080)?;
    let mut pace = Pace::new(gpu, 6.0, 1, 1, 1);
    let mut times = Vec::new();
    for _ in 0..24 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pace.start(&mut encoder);
        guides.encode(gpu, &mut encoder, &mut tracer)?;
        pace.stop(&mut encoder, 0, 1);
        gpu.queue.submit(Some(encoder.finish()));
        times.push(pace.wait(gpu)?);
    }
    Ok(fast(times))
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
    if has("levels") {
        return levels(&gpu);
    }
    if has("waves") {
        return waves(&gpu, &scenes);
    }
    if has("times") {
        return times(&gpu, &scenes, has("--software"));
    }
    println!("{} | {WIDTH}x{HEIGHT}", gpu.adapter_info.name);
    println!("Error after 250 ms on the GPU (milliseconds for a pass), and the milliseconds that");
    println!("`Guides` take at 1920x1080");
    print!("| scene |");
    for (name, _) in METHODS {
        print!(" {name} |");
    }
    println!(" for a denoiser |");
    for id in scenes {
        let (right, _) = gather(&gpu, id, METHODS[5].1, 99, false, 1500)?;
        print!("| {} |", id.slug());
        for (_, method) in METHODS {
            let (_, time) = gather(&gpu, id, method, 1, false, 24)?;
            let (film, _) = gather(&gpu, id, method, 1, false, (250.0 / time) as u32 + 1)?;
            print!(" {:.3} ({time:.2}) |", error(&film, &right));
        }
        println!(" {:.2} |", guides(&gpu, id)?);
    }
    Ok(())
}

/// The time for a pass, and a number from the bits of the light after a few.
fn times(gpu: &GpuContext, scenes: &[PresetId], software: bool) -> Result<(), Failed> {
    let passes = if software { 3 } else { 200 };
    println!("{} | {WIDTH}x{HEIGHT}", gpu.adapter_info.name);
    println!("| scene | plain | all | all, polarised | light |");
    for id in scenes {
        let (first, plain) = gather(gpu, *id, METHODS[0].1, 1, false, passes)?;
        let (second, all) = gather(gpu, *id, METHODS[5].1, 1, false, passes)?;
        let (_, polar) = gather_from(gpu, &id.build(), METHODS[5].1, 1, passes, true)?;
        // FNV-1a.
        let bits = (first.iter().chain(&second).flatten())
            .fold(0xcbf2_9ce4_8422_2325_u64, |sum, part| {
                (sum ^ u64::from(part.to_bits())).wrapping_mul(0x0100_0000_01b3)
            });
        println!(
            "| {} | {plain:.3} | {all:.3} | {polar:.3} | {bits:016x} |",
            id.slug()
        );
    }
    Ok(())
}

/// Milliseconds of the processor, the fastest of a few times.
#[expect(
    clippy::disallowed_methods,
    reason = "a benchmark measures how long things take"
)]
fn milliseconds(times: u32, mut work: impl FnMut() -> Result<(), Failed>) -> Result<f64, Failed> {
    let mut fastest = f64::INFINITY;
    for _ in 0..times {
        let start = Instant::now();
        work()?;
        fastest = fastest.min(1000.0 * start.elapsed().as_secs_f64());
    }
    Ok(fastest)
}

/// Milliseconds to turn a film into a picture.
fn show(gpu: &GpuContext, [width, height]: [u32; 2], laser: Option<f32>) -> Result<f64, Failed> {
    let mut tracer = Tracer::new(gpu, width, height, 64)?;
    PresetId::Laser.build().show(&mut tracer)?;
    tracer.set_laser(laser);
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench-picture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let mut pace = Pace::new(gpu, 6.0, 1, 1, 1);
    let mut times = Vec::new();
    for _ in 0..24 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pace.start(&mut encoder);
        tracer.encode_picture(gpu, &mut encoder, &view, &Look::default());
        pace.stop(&mut encoder, 0, 1);
        gpu.queue.submit(Some(encoder.finish()));
        times.push(pace.wait(gpu)?);
    }
    Ok(fast(times))
}

/// What light costs that is a wave.
fn waves(gpu: &GpuContext, scenes: &[PresetId]) -> Result<(), Failed> {
    const SIZE: [u32; 2] = [1600, 900];
    const PATHS: u32 = SIZE[0] * SIZE[1] / 3;
    println!(
        "{} | {} by {} pixels, {PATHS} paths from the lamps",
        gpu.adapter_info.name, SIZE[0], SIZE[1]
    );
    println!("| scene | ms to prepare it | ms for a pass | with an opening | for a denoiser |");
    // The scenes before the first one with polarised light.
    let first = PresetId::ALL.iter().position(|id| *id == PresetId::Sheets);
    for id in scenes {
        if PresetId::ALL.iter().position(|other| other == id) < first && scenes.len() > 11 {
            continue;
        }
        let preset = id.build();
        let mut tracer = Tracer::new(gpu, SIZE[0], SIZE[1], PATHS)?;
        let ready = milliseconds(3, || Ok(preset.show(&mut tracer)?))?;
        let mut pass = |opening: Option<Opening>| -> Result<f64, Failed> {
            tracer.set_opening(opening);
            let mut pacer = Pacer::new(gpu, 8.0);
            let mut times = Vec::new();
            for _ in 0..40 {
                times.push(pacer.pass(gpu, &mut tracer)?);
            }
            Ok(fast(times))
        };
        let without = pass(None)?;
        let with = pass(Some(Opening::default()))?;
        println!(
            "| {} | {ready:.1} | {without:.2} | {with:.2} | {:.2} |",
            id.slug(),
            guides(gpu, *id)?
        );
    }
    println!("| ms to show a picture | with a laser's grains |");
    println!(
        "| {:.2} | {:.2} |",
        show(gpu, SIZE, None)?,
        show(gpu, SIZE, Some(532.0))?
    );
    println!("| film of a bubble, rows | ms for a step of 1/60 s |");
    for rows in [64, 128, 256] {
        let mut film = Bubble::new(Soap::default(), rows, 700.0, 3);
        let time = milliseconds(20, || {
            film.step(1.0 / 60.0);
            Ok(())
        })?;
        println!("| {rows} | {time:.2} |");
    }
    println!("| drops, micrometres | ms for their table |");
    for radius in [2.0, 8.0, 20.0, 100.0, 300.0] {
        let mut scene = PresetId::Fog.build().scene;
        let cloud = (scene.things.iter_mut()).find_map(|thing| match &mut thing.matter {
            Matter::Cloud(Haze { toward, .. }) => Some(toward),
            _ => None,
        });
        let mist = Mist {
            radius,
            spread: 0.05,
        };
        *cloud.expect("fog has a cloud") = Toward::Small(mist);
        let time = milliseconds(3, || {
            // A new tracer, because this one would keep the table.
            let mut tracer = Tracer::new(gpu, 8, 8, 64)?;
            Ok(tracer.set_scene(&scene)?)
        })?;
        println!("| {radius} | {time:.0} |");
    }
    Ok(())
}

/// The numbers for waves, which are heights above the middle of a block that is `half` as large.
fn swell(level: Level, waves: &[Wave], rest: f32) -> Vec<f32> {
    let [x, y, z] = level.nodes;
    let last = Vec3::from_array(level.nodes.map(|nodes| (nodes - 1) as f32));
    (0..x * y * z)
        .map(|index| {
            let node = [index % x, index / x % y, index / x / y].map(|node| node as f32);
            let place = (2.0 * Vec3::from_array(node) / last - 1.0) * level.half;
            let height = waves.iter().map(|wave| {
                let [kx, kz] = wave.number;
                wave.height * libm::sinf(kx * place.x + kz * place.z + wave.phase)
            });
            place.y - rest - height.sum::<f32>()
        })
        .collect()
}

/// Compare the pool, whose waves the shader works out, with the same waves on grids.
fn levels(gpu: &GpuContext) -> Result<(), Failed> {
    const SIZE: [u32; 2] = [960, 540];
    const PATHS: u32 = SIZE[0] * SIZE[1] / 3;
    let preset = PresetId::Pool.build();
    println!(
        "{} | {} by {} pixels",
        gpu.adapter_info.name, SIZE[0], SIZE[1]
    );
    println!("| nodes | ms for a pass | ms for a pass with new numbers | brightness |");
    for across in [None, Some(65), Some(129), Some(257)] {
        let mut scene = preset.scene.clone();
        let mut numbers = None;
        for thing in &mut scene.things {
            let (Shape::Water { half, waves }, Some(across)) = (&thing.shape, across) else {
                continue;
            };
            // Room for the crests.
            let crest = 0.5 * waves.iter().map(|wave| wave.height).sum::<f32>();
            let tall = Vec3::new(half.x, half.y + crest, half.z);
            let step = 2.0 * half.x / (across - 1) as f32;
            let level = Level {
                half: tall,
                nodes: (tall.to_array()).map(|half| (2.0 * half / step).round() as u32 + 1),
            };
            let distances = swell(level, waves, half.y - crest);
            let buffer = gpu.storage_buffer("bench-distances", distances.len() as u32);
            gpu.queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(&distances));
            numbers = Some((level.nodes, buffer));
            thing.shape = Shape::Level(level);
            thing.place.y += crest;
        }
        let buffers = numbers.as_ref().map(|(_, distances)| LevelBuffers {
            distances,
            colours: None,
            velocities: None,
        });
        let mut tracer = Tracer::new(gpu, SIZE[0], SIZE[1], PATHS)?;
        tracer.set_scene(&scene)?;
        tracer.set_eye(preset.eye());
        tracer.set_settings(TraceSettings {
            bounces: preset.bounces,
            radius: preset.radius,
            ..Default::default()
        });
        let mut times = [const { Vec::new() }; 2];
        for (new, times) in times.iter_mut().enumerate() {
            let mut pacer = Pacer::new(gpu, 6.0);
            for pass in 0..40 {
                // Both start over, because later passes have less to do.
                tracer.restart();
                if let Some(buffers) = buffers.filter(|_| new == 1 || pass == 0) {
                    tracer.set_levels(gpu, &[buffers])?;
                }
                times.push(pacer.pass(gpu, &mut tracer)?);
            }
        }
        let [same, new] = times.map(fast);
        tracer.restart();
        let mut pacer = Pacer::new(gpu, 6.0);
        for _ in 0..100 {
            pacer.pass(gpu, &mut tracer)?;
        }
        // The Sun glitters on the crests, and a few such pixels can be brighter than all others.
        let mut light: Vec<f32> = tracer.read(gpu)?.iter().map(|xyz| xyz[1]).collect();
        light.sort_by(f32::total_cmp);
        light.truncate(light.len() - light.len() / 1000);
        let bright = light.iter().sum::<f32>() / light.len() as f32;
        let name = numbers.map_or("exact".to_owned(), |(nodes, _)| format!("{nodes:?}"));
        println!("| {name} | {same:.2} | {new:.2} | {bright:.4} |");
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
                let film = gather(gpu, *id, method, seed, true, 256)?.0;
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
