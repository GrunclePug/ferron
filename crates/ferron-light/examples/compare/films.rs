//! Short films, as a game shows them.

use std::path::PathBuf;

use ferron_denoise::dlss::{Colours, Dlss, Opening, Quality, RayReconstruction};
use ferron_denoise::{Denoiser, Frame, halton, wgpu};
use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::glam::{Quat, Vec3};
use ferron_light::{Eye, Live, Stage, Way};

use super::{Failed, Film, effort, exact, number, rooms, shown};

/// Pixels of the light, and of the picture.
const INPUT: [u32; 2] = [960, 540];
const OUTPUT: [u32; 2] = [1920, 1080];

enum Cleaner {
    Network(Box<Denoiser>),
    Dlss(Box<RayReconstruction>),
}

/// The eye some pictures before the end of a walk.
fn walk(last: Eye, left: u32) -> Eye {
    // At 60 pictures a second, 1.2 m/s to the side and 25 degrees a second.
    let time = left as f32 / 60.0;
    let side = last.ahead.cross(Vec3::Y).normalize_or(Vec3::X);
    Eye {
        at: last.at - side * 1.2 * time,
        ahead: Quat::from_rotation_y((25.0 * time).to_radians()) * last.ahead,
        ..last
    }
}

/// Means of squares of so many pixels, because even the exact picture has a little noise.
const SQUARE: usize = 4;

/// Root of the mean square of how far two pictures are apart, of 255.
fn apart(a: &[u8], b: &[u8]) -> f64 {
    let [width, height] = OUTPUT.map(|side| side as usize / SQUARE);
    let mut sum = 0.0;
    for place in 0..width * height {
        let (x, y) = (place % width * SQUARE, place / width * SQUARE);
        for band in 0..3 {
            let mut off = 0;
            for i in 0..SQUARE * SQUARE {
                let at = (y + i / SQUARE) * OUTPUT[0] as usize + x + i % SQUARE;
                off += i32::from(a[at * 4 + band]) - i32::from(b[at * 4 + band]);
            }
            let mean = f64::from(off) / (SQUARE * SQUARE) as f64;
            sum += mean * mean;
        }
    }
    (sum / (3 * width * height) as f64).sqrt()
}

struct Shot {
    /// The last two pictures.
    last: Vec<u8>,
    before: Vec<u8>,
    light: f64,
    rest: f64,
}

fn film(
    gpu: &GpuContext,
    stage: &Stage,
    white: f32,
    eye: impl Fn(u32) -> Eye,
    pictures: u32,
    cleaner: &mut Cleaner,
) -> Result<Shot, Failed> {
    let mut live = Live::new(gpu, stage, INPUT, effort())?;
    let mut shot = Shot {
        last: vec![],
        before: vec![],
        light: 0.0,
        rest: 0.0,
    };
    let (mut lights, mut rests) = (vec![], vec![]);
    for left in (0..pictures).rev() {
        let jitter = halton(pictures - left);
        let start = now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(gpu, &mut encoder, stage, eye(left), jitter, 1.0 / white)?;
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        lights.push(since(start));
        let start = now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let frame = Frame {
            light: &view(live.light()),
            diffuse: &view(live.diffuse()),
            specular: &view(live.specular()),
            normal: &view(live.normal()),
            motion: &view(live.motion()),
            jitter,
            exposure: 1.0 / white,
        };
        match cleaner {
            Cleaner::Network(denoiser) => denoiser.encode(gpu, &mut encoder, &frame),
            Cleaner::Dlss(dlss) => dlss.run(gpu, &mut encoder, &frame)?,
        }
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        rests.push(since(start));
        if left < 2 {
            let picture = match cleaner {
                Cleaner::Network(denoiser) => denoiser.picture(),
                Cleaner::Dlss(dlss) => dlss.picture(),
            };
            let film: Film = read_float_texture(gpu, picture)?
                .into_iter()
                .map(|[x, y, z, _]| [x, y, z])
                .collect();
            shot.before = std::mem::replace(&mut shot.last, shown(&film, white));
        }
    }
    lights.sort_by(f64::total_cmp);
    rests.sort_by(f64::total_cmp);
    shot.light = lights[lights.len() / 2];
    shot.rest = rests[rests.len() / 2];
    Ok(shot)
}

#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn now() -> std::time::Instant {
    std::time::Instant::now()
}

/// Milliseconds.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn since(start: std::time::Instant) -> f64 {
    1000.0 * start.elapsed().as_secs_f64()
}

fn cleaner(gpu: &GpuContext, dlss: Option<&Dlss>) -> Result<Cleaner, Failed> {
    Ok(match dlss {
        None => Cleaner::Network(Box::new(Denoiser::new(gpu, INPUT, OUTPUT)?)),
        Some(dlss) => Cleaner::Dlss(Box::new(RayReconstruction::new(
            gpu,
            dlss,
            Colours::Xyz,
            Quality::Half,
            OUTPUT,
        )?)),
    })
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), Failed> {
    let folder = PathBuf::from(args.next().ok_or("where should the pictures go?")?);
    let passes: u32 = args.next().map_or(Ok(512), |a| a.parse())?;
    let names: Vec<String> = args.collect();
    std::fs::create_dir_all(&folder)?;
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let (gpu, dlss) = match Opening::new(descriptor).open(None)? {
        (gpu, Some(dlss)) => (gpu, Some(dlss)),
        (gpu, None) => (GpuContext::new_headless_with_rays().unwrap_or(gpu), None),
    };
    let way = Way::best(&gpu);
    println!("{} with {way:?}", gpu.adapter_info.name);
    println!(
        "How far off, of 255, after a walk and at rest, and how much pictures at rest flicker:"
    );
    for name in rooms::NAMES {
        if !names.is_empty() && !names.iter().any(|n| n == name) {
            continue;
        }
        let mut room = rooms::room(name).ok_or("there is no such room")?;
        let stage = Stage::new(&gpu, &mut room.world, way)?;
        let kept = folder.join(format!("{name}-large-{passes}.f32"));
        let truth = exact(&gpu, &stage, OUTPUT, room.eye, passes, &kept)?;
        let truth = shown(&truth, room.white);
        let write = |kind: &str, picture: &[u8]| {
            let path = folder.join(format!("{name}-{kind}.png"));
            ferron_view::image::write_rgba8_png(&path, OUTPUT[0], OUTPUT[1], picture)
        };
        write("truth", &truth)?;
        let pictures = number("PICTURES", 60.0) as u32;
        for (kind, dlss) in [("network", None), ("dlss", dlss.as_ref())] {
            if kind == "dlss" && dlss.is_none() {
                continue;
            }
            let walked = film(
                &gpu,
                &stage,
                room.white,
                |left| walk(room.eye, left),
                pictures,
                &mut cleaner(&gpu, dlss)?,
            )?;
            write(kind, &walked.last)?;
            let rested = film(
                &gpu,
                &stage,
                room.white,
                |_| room.eye,
                pictures,
                &mut cleaner(&gpu, dlss)?,
            )?;
            write(&format!("{kind}-rest"), &rested.last)?;
            println!(
                "{name:<8} {kind:<8} {:5.2} {:5.2} {:5.2}   {:.1} + {:.1} ms",
                apart(&walked.last, &truth),
                apart(&rested.last, &truth),
                apart(&rested.last, &rested.before),
                walked.light,
                walked.rest,
            );
        }
    }
    Ok(())
}
