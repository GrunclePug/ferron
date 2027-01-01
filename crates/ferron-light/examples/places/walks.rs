//! Whole places, seen from many points.

use std::path::Path;

use ferron_denoise::dlss::{Colours, Dlss, Quality, RayReconstruction};
use ferron_denoise::{Denoiser, Frame, halton, wgpu};
use ferron_gpu::{GpuContext, read_float_texture};
use ferron_light::craft::places::{Hour, Place, hall, house, street};
use ferron_light::{Bands, Effort, Eye, Haze, Live, Stage, Way, World};

use super::film::{self, Size};
use super::{Failed, now, since};

/// Pixels of a picture. `Live` counts half as many in both directions.
const SIZE: Size = [1600, 900];

/// Makes a place from a seed.
pub type Maker = fn(u32) -> Result<Place, ferron_light::LightError>;

/// What each place is called on the command line.
const PLACES: [(&str, Maker); 7] = [
    ("day", |seed| house(Hour::Day, seed)),
    ("evening", |seed| house(Hour::Evening, seed)),
    ("night", |seed| house(Hour::Night, seed)),
    ("street", street),
    ("hall", |seed| hall(Hour::Day, seed)),
    ("hall-evening", |seed| hall(Hour::Evening, seed)),
    ("hall-night", |seed| hall(Hour::Night, seed)),
];

/// The place that the first name means, and the views that the others mean. Some views are called like a
/// place.
pub fn chosen(names: &[String]) -> Result<(&str, Maker, &[String]), Failed> {
    let known = PLACES.map(|(name, _)| name).join(", ");
    let (first, views) = names.split_first().ok_or(format!("which of {known}?"))?;
    let (name, make) = PLACES
        .into_iter()
        .find(|(name, _)| name == first)
        .ok_or(format!("{first} is none of {known}"))?;
    Ok((name, make, views))
}

pub fn number(name: &str, usual: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(usual)
}

/// Fills a place with fog, if the environment says how many metres one can see in it.
pub fn fill(world: &mut World) {
    let sight = number("FOG", 0);
    if sight > 0 {
        let fog = Haze::fog(sight as f32).up_to(20.0, 20.0);
        world.set_haze(Some(Haze {
            bottom: world.lowest(),
            ..fog
        }));
    }
}

/// Prints the mean light in cd/m² in parts of a picture that `MEAN="x,y,wide,high;…"` names: the
/// luminance, and how much of X and Z there is for each Y.
fn means(film: &[[f32; 3]]) {
    let Ok(parts) = std::env::var("MEAN") else {
        return;
    };
    for part in parts.split(';') {
        let v: Vec<u32> = part.split(',').filter_map(|n| n.parse().ok()).collect();
        let [x, y, wide, high] = v[..] else {
            continue;
        };
        let mut sum = [0.0_f64; 3];
        for row in y..y + high {
            for light in &film[(row * SIZE[0] + x) as usize..][..wide as usize] {
                for (all, one) in sum.iter_mut().zip(light) {
                    *all += f64::from(*one);
                }
            }
        }
        let mut each: Vec<f32> = (y..y + high)
            .flat_map(|row| &film[(row * SIZE[0] + x) as usize..][..wide as usize])
            .map(|light| light[1])
            .collect();
        each.sort_by(f32::total_cmp);
        let at = |share: f32| each[((each.len() - 1) as f32 * share) as usize];
        let top: f32 = each[each.len() * 99 / 100..].iter().sum();
        println!(
            "  half below {:.2}, 99% below {:.2}, the brightest {:.2}, 1% of the dots has {:.0}% of the light",
            at(0.5),
            at(0.99),
            at(1.0),
            100.0 * f64::from(top) / sum[1],
        );
        println!(
            "  {part}: {:.2} cd/m², X/Y {:.3}, Z/Y {:.3}",
            sum[1] / f64::from(wide * high),
            sum[0] / sum[1],
            sum[2] / sum[1],
        );
    }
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
    // `NETWORK=1` takes ferron's own network on cards with DLSS too.
    let mut cleaner = match dlss.filter(|_| number("NETWORK", 0) == 0) {
        None => Cleaner::Network(Box::new(Denoiser::new(gpu, input, SIZE)?)),
        Some(dlss) => Cleaner::Dlss(Box::new(RayReconstruction::new(
            gpu,
            dlss,
            Colours::Xyz,
            Quality::Half,
            SIZE,
        )?)),
    };
    // Each part of the light is 1 for white there.
    let bands = |texture: &wgpu::Texture| -> Result<Vec<[f32; 3]>, Failed> {
        Ok(read_float_texture(gpu, texture)?
            .into_iter()
            .map(|[x, y, z, _]| [x * 0.95047, y, z * 1.08883])
            .collect())
    };
    let mut times = vec![];
    // `PLAIN=1` shows the mean of the last half of the pictures without any cleaning.
    let plain = number("PLAIN", 0) == 1;
    let mut sum = vec![[0.0_f32; 3]; (input[0] * input[1]) as usize];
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
            knows_noise: true,
            diffuse: &view(live.diffuse()),
            specular: &view(live.specular()),
            normal: &view(live.normal()),
            motion: &view(live.motion()),
            mirrored_motion: Some(&view(live.mirrored_motion())),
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
        if plain && picture >= pictures / 2 {
            for (all, one) in sum.iter_mut().zip(bands(live.light())?) {
                *all = std::array::from_fn(|i| all[i] + one[i] / (pictures - pictures / 2) as f32);
            }
        }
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
    let mut film = bands(match &cleaner {
        Cleaner::Network(denoiser) => denoiser.picture(),
        Cleaner::Dlss(dlss) => dlss.picture(),
    })?;
    if plain {
        for (i, light) in film.iter_mut().enumerate() {
            let i = i as u32;
            *light = sum[(i / SIZE[0] / 2 * input[0] + i % SIZE[0] / 2) as usize];
        }
    }
    means(&film);
    Ok((
        film::shown_of(film.into_iter(), seen, tint),
        times[times.len() / 2],
    ))
}

/// `names` has a place, and views of it. Without a view, all are written.
pub fn write(
    gpu: &GpuContext,
    dlss: Option<&Dlss>,
    folder: &Path,
    passes: u32,
    names: &[String],
) -> Result<(), Failed> {
    let (name, make, chosen) = chosen(names)?;
    let is_named = |name: &str| chosen.iter().any(|n| n == name);
    let seed = number("SEED", 1);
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
            means(&light.iter().map(|light| light.to_xyz()).collect::<Vec<_>>());
            let white = film::white(&light);
            film::write(&path, SIZE, &film::shown(&light, white, place.tint))?;
            println!(
                "{name}-{view}: {:.1} s, white is {white:.0} cd/m²",
                since(start) / 1e3
            );
        }
    }
    Ok(())
}
