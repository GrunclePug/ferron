//! `make denoise-compare`: how close pictures come to the right ones.
//!
//! In the first table the camera goes around the scene, and in the second everything rests. With
//! names of scenes, only those are compared:
//!
//! ```sh
//! cargo run --release -p ferron-denoise --example compare -- room waves
//! ```
//!
//! With the feature `dlss`, there are two more tables for that, and `--dlss` makes them the only ones.
//!
//! The pictures end up in `target/denoise`. The right ones take 40 seconds each and are kept there,
//! so remove them when the light changes.

mod simple;

use std::path::Path;

use ferron_denoise::dlss::{Colours, Dlss, Opening, Quality, RayReconstruction};
use ferron_denoise::{Denoiser, Frame, wgpu};
use ferron_gpu::{GpuContext, GpuError};
use ferron_photons::volume::presets::{Preset, PresetId, pool};
use ferron_photons::volume::tracer::{Clear, Developer, Look, Method, TraceSettings, Tracer};
use ferron_photons::volume::{LiveFilm, Pacer};

use simple::SimpleFilter;

type Error = Box<dyn std::error::Error>;

const SIZE: [u32; 2] = [1280, 720];
/// Pictures of a film before the one that counts, and the degrees that the camera turns between two.
const PICTURES: u32 = 40;
const TURN: f32 = 0.25;
/// Milliseconds for the picture that all others are compared with.
const LONG: f64 = 40_000.0;
/// Passes of the film for the second table.
const PASSES: [u32; 5] = [16, 32, 64, 128, 256];

const SHOWN: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// A scene of which the pictures show a short film.
#[derive(Clone, Copy)]
struct Film {
    id: PresetId,
    /// Whether the water moves instead of the camera.
    waves: bool,
    /// Whether nothing moves at all.
    rests: bool,
}

impl Film {
    fn name(self) -> &'static str {
        if self.waves { "waves" } else { self.id.slug() }
    }

    /// What one sees, some pictures before the last.
    fn at(self, left: u32) -> Preset {
        let left = if self.rests { 0 } else { left };
        if self.waves {
            return pool((PICTURES - 1 - left) as f32 / 60.0);
        }
        let mut world = self.id.build();
        world.angles[0] -= TURN * left as f32;
        world
    }
}

/// How a live picture gets clear.
enum Cleaner {
    Network(Box<Denoiser>),
    Dlss(Box<RayReconstruction>),
    Simple(Box<SimpleFilter>),
}

impl Cleaner {
    fn picture(&self) -> &wgpu::Texture {
        match self {
            Self::Network(denoiser) => denoiser.picture(),
            Self::Dlss(dlss) => dlss.picture(),
            Self::Simple(filter) => filter.picture(),
        }
    }

    /// Clean the last live picture, and return the milliseconds.
    fn clean(&mut self, gpu: &GpuContext, live: &LiveFilm, exposure: f32) -> Result<f64, GpuError> {
        gpu.wait_idle()?;
        let start = now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let guides = live.guides();
        let frame = Frame {
            light: &view(live.light()),
            diffuse: &view(guides.diffuse()),
            specular: &view(guides.specular()),
            normal: &view(guides.normal()),
            motion: &view(guides.motion()),
            jitter: live.jitter(),
            exposure,
        };
        match self {
            Self::Network(denoiser) => denoiser.encode(gpu, &mut encoder, &frame),
            Self::Dlss(dlss) => dlss.run(gpu, &mut encoder, &frame)?,
            Self::Simple(filter) => filter.encode(gpu, &mut encoder, live),
        }
        gpu.queue.submit(Some(encoder.finish()));
        gpu.wait_idle()?;
        Ok(since(start))
    }
}

/// The last picture of a film, with the milliseconds for its light and for the rest.
struct Shot {
    picture: Vec<u8>,
    light: f64,
    rest: f64,
}

impl Shot {
    /// How far it is from the right picture, and the milliseconds for the light and the rest.
    fn text(&self, right: &[u8]) -> String {
        let off = apart(&self.picture, right);
        format!("{off:.1} ({:.1} + {:.1})", self.light, self.rest)
    }
}

struct Studio {
    gpu: GpuContext,
    dlss: Option<Dlss>,
    developer: Developer,
    pacer: Pacer,
}

/// Paths from the lamps for a pass over a film.
fn paths([width, height]: [u32; 2]) -> u32 {
    (width * height / 4)
        .clamp(1 << 13, 1 << 18)
        .next_multiple_of(64)
}

/// The same for a live picture.
fn live_paths([width, height]: [u32; 2]) -> u32 {
    (width * height)
        .clamp(1 << 14, 1 << 18)
        .next_multiple_of(64)
}

fn set(tracer: &mut Tracer, world: &Preset) -> Result<(), Error> {
    tracer.set_scene(&world.scene)?;
    tracer.set_settings(TraceSettings {
        method: Method::default(),
        bounces: world.bounces,
        radius: world.radius,
        seed: 0,
    });
    tracer.set_eye(world.eye());
    Ok(())
}

fn look(world: &Preset) -> Look {
    Look {
        exposure: world.exposure,
        white: world.white,
        chosen: None,
    }
}

impl Studio {
    /// What `draw` records, as it is on a screen.
    fn shown(
        &mut self,
        draw: impl FnOnce(&mut Developer, &GpuContext, &mut wgpu::CommandEncoder, &wgpu::TextureView),
    ) -> Result<Vec<u8>, Error> {
        let gpu = &self.gpu;
        let shown = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHOWN,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let view = shown.create_view(&Default::default());
        draw(&mut self.developer, gpu, &mut encoder, &view);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(ferron_gpu::read_rgba8_texture(
            gpu, &shown, SIZE[0], SIZE[1],
        )?)
    }

    /// The film as it is, after at least so many milliseconds and passes. Returns the passes, too.
    fn plain(&mut self, world: &Preset, time: f64, passes: u32) -> Result<(Vec<u8>, u32), Error> {
        let mut tracer = Tracer::new(&self.gpu, SIZE[0], SIZE[1], paths(SIZE))?;
        set(&mut tracer, world)?;
        // Other random numbers than those of the right picture.
        tracer.next_frame(if time == LONG { 0 } else { 1 << 20 });
        let mut took = 0.0;
        while tracer.passes() < passes || took < time {
            took += self.pacer.pass(&self.gpu, &mut tracer)?;
        }
        let picture = self.shown(|developer, gpu, encoder, view| {
            developer.encode(gpu, encoder, &tracer, &look(world), view, SIZE);
        })?;
        Ok((picture, tracer.passes()))
    }

    /// The last of some live pictures, made clear with the help of those before.
    fn clear(
        &mut self,
        film: Film,
        input: [u32; 2],
        pictures: u32,
        mut cleaner: Cleaner,
    ) -> Result<Shot, Error> {
        let mut live = LiveFilm::new(&self.gpu, input, live_paths(input))?;
        let mut last = (film.at(0), 0.0, 0.0);
        for left in (0..pictures).rev() {
            let world = film.at(left);
            set(live.tracer(), &world)?;
            let light = live.picture(&self.gpu, &mut self.pacer, &look(&world))?;
            let rest = cleaner.clean(&self.gpu, &live, world.exposure)?;
            last = (world, light, rest);
        }
        let (world, light, rest) = last;
        let clear = Clear {
            picture: &cleaner.picture().create_view(&Default::default()),
            live: &live,
            film: None,
        };
        let picture = self.shown(|developer, gpu, encoder, view| {
            developer.encode_clear(gpu, encoder, &clear, &look(&world), view, SIZE);
        })?;
        Ok(Shot {
            picture,
            light,
            rest,
        })
    }

    fn network(&mut self, film: Film, input: [u32; 2], pictures: u32) -> Result<Shot, Error> {
        let denoiser = Denoiser::new(&self.gpu, input, SIZE)?;
        self.clear(film, input, pictures, Cleaner::Network(Box::new(denoiser)))
    }

    /// The same with DLSS.
    fn dlss(&mut self, film: Film, quality: Quality, pictures: u32) -> Result<Shot, Error> {
        let dlss = self.dlss.as_ref().ok_or("there is no DLSS")?;
        let cleaner = RayReconstruction::new(&self.gpu, dlss, Colours::Xyz, quality, SIZE)?;
        let [input, _] = cleaner.sizes();
        self.clear(film, input, pictures, Cleaner::Dlss(Box::new(cleaner)))
    }

    /// The picture after a long time.
    fn right(&mut self, film: Film, folder: &Path) -> Result<Vec<u8>, Error> {
        let kept = folder.join(format!("{}.right", film.name()));
        if let Ok(right) = std::fs::read(&kept) {
            return Ok(right);
        }
        let (right, passes) = self.plain(&film.at(0), LONG, 1)?;
        eprintln!("{}: {passes} passes", film.name());
        std::fs::write(&kept, &right)?;
        Ok(right)
    }

    fn moving_with_dlss(&mut self, film: Film, folder: &Path) -> Result<(), Error> {
        let right = self.right(film, folder)?;
        print!("{:<10}", film.name());
        for quality in [Quality::Third, Quality::Half, Quality::All] {
            let shot = self.dlss(film, quality, PICTURES)?;
            print!(" {:>20}", shot.text(&right));
            let path = folder.join(format!("{}-dlss-{quality:?}.png", film.name()));
            ferron_view::image::write_rgba8_png(&path, SIZE[0], SIZE[1], &shot.picture)?;
        }
        println!();
        Ok(())
    }

    fn resting_with_dlss(&mut self, film: Film, folder: &Path) -> Result<(), Error> {
        let film = Film {
            rests: true,
            ..film
        };
        let right = self.right(film, folder)?;
        print!("{:<10}", film.name());
        for quality in [Quality::Half, Quality::All] {
            for pictures in [4, 16, 64] {
                let shot = self.dlss(film, quality, pictures)?;
                print!(" {:>6.1}", apart(&shot.picture, &right));
            }
            print!(
                "{}",
                if quality == Quality::Half {
                    "  |"
                } else {
                    "\n"
                }
            );
        }
        Ok(())
    }

    fn moving(&mut self, film: Film, folder: &Path) -> Result<(), Error> {
        let right = self.right(film, folder)?;
        let half = self.network(film, SIZE.map(|side| side / 2), PICTURES)?;
        let whole = self.network(film, SIZE, PICTURES)?;
        let filter = SimpleFilter::new(&self.gpu, SIZE);
        let simple = self.clear(film, SIZE, PICTURES, Cleaner::Simple(Box::new(filter)))?;
        let world = film.at(0);
        let (plain, _) = self.plain(&world, whole.light + whole.rest, 1)?;
        let (more, _) = self.plain(&world, 0.0, 32)?;
        println!(
            "{:<10} {:>20} {:>20} {:>20} {:>9.1} {:>9.1}",
            film.name(),
            half.text(&right),
            whole.text(&right),
            simple.text(&right),
            apart(&plain, &right),
            apart(&more, &right),
        );
        for (kind, picture) in [
            ("right", &right),
            ("half", &half.picture),
            ("whole", &whole.picture),
            ("simple", &simple.picture),
            ("plain", &plain),
        ] {
            let path = folder.join(format!("{}-{kind}.png", film.name()));
            ferron_view::image::write_rgba8_png(&path, SIZE[0], SIZE[1], picture)?;
        }
        Ok(())
    }

    fn resting(&mut self, film: Film, folder: &Path) -> Result<(), Error> {
        let film = Film {
            rests: true,
            ..film
        };
        let right = self.right(film, folder)?;
        print!("{:<10}", film.name());
        for pictures in [4, 16, 64] {
            let shot = self.network(film, SIZE, pictures)?;
            print!(" {:>6.1}", apart(&shot.picture, &right));
        }
        print!("  |");
        for passes in PASSES {
            let (picture, _) = self.plain(&film.at(0), 0.0, passes)?;
            print!(" {:>6.1}", apart(&picture, &right));
        }
        println!();
        Ok(())
    }
}

/// Root of the mean square of how far two pictures are apart, of 255.
fn apart(a: &[u8], b: &[u8]) -> f64 {
    let square = |(a, b): (&u8, &u8)| f64::from(u32::from(a.abs_diff(*b)).pow(2));
    // The fourth number of each pixel is always the same.
    let sum: f64 = a.iter().zip(b).map(square).sum();
    (sum / (0.75 * a.len() as f64)).sqrt()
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

fn main() -> Result<(), Error> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let (gpu, dlss) = Opening::new(descriptor).open(None)?;
    println!("{}", gpu.adapter_info.name);
    let mut studio = Studio {
        dlss,
        developer: Developer::new(&gpu, SHOWN),
        pacer: Pacer::new(&gpu, 6.0),
        gpu,
    };
    let (options, names): (Vec<String>, Vec<String>) = std::env::args()
        .skip(1)
        .partition(|name| name.starts_with("--"));
    let only_dlss = options.iter().any(|option| option == "--dlss");
    let scenes = PresetId::ALL.map(|id| Film {
        id,
        waves: false,
        rests: false,
    });
    let waves = Film {
        id: PresetId::Pool,
        waves: true,
        rests: false,
    };
    let films: Vec<Film> = scenes
        .into_iter()
        .chain([waves])
        .filter(|film| names.is_empty() || names.iter().any(|name| name == film.name()))
        .collect();
    let folder = Path::new("target/denoise");
    std::fs::create_dir_all(folder)?;

    if studio.dlss.is_some() {
        println!(
            "\nMoving, with DLSS. How far off, of 255, and milliseconds for light + the rest:"
        );
        println!(
            "{:<10} {:>20} {:>20} {:>20}",
            "", "a third of the size", "half the size", "whole"
        );
        for &film in &films {
            studio.moving_with_dlss(film, folder)?;
        }
        println!(
            "\nResting, with DLSS. How far off after 4, 16 and 64 pictures, half the size | whole:"
        );
        for &film in films.iter().filter(|film| !film.waves) {
            studio.resting_with_dlss(film, folder)?;
        }
    }
    if only_dlss {
        return Ok(());
    }
    println!("\nMoving. How far off, of 255, and milliseconds for light + the rest:");
    println!(
        "{:<10} {:>20} {:>20} {:>20} {:>9} {:>9}",
        "", "half the size", "whole", "simple filter", "raw", "32 passes"
    );
    for &film in &films {
        studio.moving(film, folder)?;
    }
    println!("\nResting. How far off after 4, 16 and 64 pictures | after so many passes, raw:");
    print!("{:<10} {:>20}  |", "", "");
    println!("{}", PASSES.map(|passes| format!(" {passes:>6}")).concat());
    for film in films.into_iter().filter(|film| !film.waves) {
        studio.resting(film, folder)?;
    }
    Ok(())
}
