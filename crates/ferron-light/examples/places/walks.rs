//! Whole places, seen from many points.

use std::path::Path;

use ferron_denoise::dlss::{Colours, Dlss, Quality, RayReconstruction};
use ferron_denoise::{Denoiser, Frame, halton, wgpu};
use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::craft::places::{Hour, Place, house, street};
use ferron_light::{Bands, Effort, Eye, Live, Stage, Way};

use super::film::{self, Size};
use super::{Failed, now, since};

/// Pixels of a picture. `Live` counts half as many in both directions.
const SIZE: Size = [1600, 900];

/// What a place is called on the command line, and what makes it.
type Maker = fn(u32) -> Result<Place, ferron_light::LightError>;
const PLACES: [(&str, Maker); 4] = [
    ("day", |seed| house(Hour::Day, seed)),
    ("evening", |seed| house(Hour::Evening, seed)),
    ("night", |seed| house(Hour::Night, seed)),
    ("street", street),
];

fn number(name: &str, usual: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(usual)
}

enum Cleaner {
    Network(Box<Denoiser>),
    Dlss(Box<RayReconstruction>),
}

/// The last of many pictures of an eye that rests, as a game shows it, and the milliseconds that the
/// light took.
fn live(
    gpu: &GpuContext,
    dlss: Option<&Dlss>,
    stage: &Stage,
    eye: Eye,
    tint: Bands,
    white: Option<f32>,
) -> Result<(Vec<u8>, f64), Failed> {
    let input = SIZE.map(|side| side / 2);
    let mut live = Live::new(gpu, stage, input, Effort::default())?;
    let mut cleaner = match dlss {
        None => Cleaner::Network(Box::new(Denoiser::new(gpu, input, SIZE)?)),
        Some(dlss) => Cleaner::Dlss(Box::new(RayReconstruction::new(
            gpu,
            dlss,
            Colours::Xyz,
            Quality::Half,
            SIZE,
        )?)),
    };
    let bands = |texture: &wgpu::Texture| -> Result<Vec<[f32; 3]>, Failed> {
        Ok(read_float_texture(gpu, texture)?
            .into_iter()
            .map(|[x, y, z, _]| [x, y, z])
            .collect())
    };
    let mut times = vec![];
    let mut seen = white.unwrap_or(100.0);
    let pictures = number("PICTURES", 90);
    for picture in 0..pictures {
        let jitter = halton(picture);
        let start = now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        live.encode(gpu, &mut encoder, stage, eye, jitter, 1.0 / seen)?;
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        times.push(since(start));
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let frame = Frame {
            light: &view(live.light()),
            diffuse: &view(live.diffuse()),
            specular: &view(live.specular()),
            normal: &view(live.normal()),
            motion: &view(live.motion()),
            jitter,
            exposure: 1.0 / seen,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        match &mut cleaner {
            Cleaner::Network(denoiser) => denoiser.encode(gpu, &mut encoder, &frame),
            Cleaner::Dlss(dlss) => dlss.run(gpu, &mut encoder, &frame)?,
        }
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        // The eye gets used to the light.
        if white.is_none() && (picture % 8 == 4 || picture + 1 == pictures) {
            let light = bands(match &cleaner {
                Cleaner::Network(denoiser) => denoiser.picture(),
                Cleaner::Dlss(dlss) => dlss.picture(),
            })?;
            seen = film::white_of(light.iter().map(|xyz| xyz[1]));
        }
    }
    times.sort_by(f64::total_cmp);
    let film = bands(match &cleaner {
        Cleaner::Network(denoiser) => denoiser.picture(),
        Cleaner::Dlss(dlss) => dlss.picture(),
    })?;
    Ok((
        film::shown_of(film.into_iter(), seen, tint),
        times[times.len() / 2],
    ))
}

/// `names` has places, and views of them. Without a view, all are written.
pub fn write(
    gpu: &GpuContext,
    dlss: Option<&Dlss>,
    folder: &Path,
    passes: u32,
    names: &[String],
) -> Result<(), Failed> {
    let is_named = |name: &str| names.iter().any(|n| n == name);
    let seed = number("SEED", 1);
    for (name, make) in PLACES {
        if !is_named(name) {
            continue;
        }
        let start = now();
        let mut place = make(seed)?;
        let made = since(start);
        // Such as SET="desk lamp=0;study door=1".
        for change in std::env::var("SET").unwrap_or_default().split(';') {
            if let Some((name, amount)) = change.split_once('=') {
                let part = place
                    .find(name)
                    .ok_or("SET names a part that isn't there")?;
                place.set(part, amount.parse()?);
            }
        }
        let [seen, stored, things] = place.counts();
        let start = now();
        let stage = Stage::new(gpu, &mut place.world, Way::best(gpu))?;
        gpu.wait_idle()?;
        println!(
            "{name}: made in {made:.0} ms, on the card in {:.0} ms; {seen} triangles, {stored} in memory, {things} things, {} shining triangles, {} parts",
            since(start),
            stage.lamps(),
            place.parts.len(),
        );
        let mut views: Vec<(String, Eye)> = place
            .views
            .iter()
            .map(|(name, eye)| ((*name).into(), *eye))
            .collect();
        if let Ok(eyes) = std::env::var("EYE") {
            // x,y,z,x,y,z,fov: from where to where. Several with semicolons between them.
            views.clear();
            for (i, at) in eyes.split(';').enumerate() {
                let v: Vec<f32> = at.split(',').map(str::parse).collect::<Result<_, _>>()?;
                let [a, b, c, d, e, f, fov] = v[..] else {
                    return Err("EYE needs seven numbers".into());
                };
                let eye = Eye::towards([a, b, c].into(), [d, e, f].into());
                views.push((format!("eye{i}"), Eye { fov, ..eye }));
            }
        }
        let some = views.iter().any(|(view, _)| is_named(view));
        for (view, eye) in views {
            if some && !is_named(&view) {
                continue;
            }
            let path = folder.join(format!("{name}-{view}.png"));
            if number("LIVE", 0) > 0 {
                let (picture, time) = live(gpu, dlss, &stage, eye, place.tint, None)?;
                film::write(&path, SIZE, &picture)?;
                println!("{name}-{view}: {time:.1} ms for the light of a picture");
            } else {
                let start = now();
                let light: Vec<Bands> = film::exact(gpu, &stage, SIZE, eye, passes)?;
                let white = film::white(&light);
                film::write(&path, SIZE, &film::shown(&light, white, place.tint))?;
                println!(
                    "{name}-{view}: {:.1} s, white is {white:.0} cd/m²",
                    since(start) / 1e3
                );
            }
        }
    }
    Ok(())
}
