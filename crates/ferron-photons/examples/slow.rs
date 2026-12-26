//! Follow a flash of light through a scene and save moments of it side by side.
//!
//! `cargo run --release -p ferron-photons --example slow -- bottle 640 360 400 bottle.png`
//!
//! The numbers are the size of each picture and the passes. After the name of the file, `eye` shows
//! light when it arrives at the eye instead of where it is, `arrival` shows only when most light
//! arrives, and `software` runs on the processor.

use std::path::Path;

use ferron_gpu::GpuContext;
use ferron_photons::volume::clock::{Clock, Moment, Pulse, Watch};
use ferron_photons::volume::presets::PresetId;
use ferron_photons::volume::tracer::{Developer, Look, TraceSettings};
use ferron_photons::volume::{Grids, Pacer, SlowFilm};

const SLICES: u32 = 192;
/// Pictures side by side, and rows of them.
const SHEET: [u32; 2] = [4, 3];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let has = |word: &str| arguments.iter().any(|argument| argument == word);
    let number = |place: usize, usual: u32| {
        arguments
            .get(place)
            .and_then(|argument| argument.parse().ok())
            .unwrap_or(usual)
    };
    let name = arguments.first().map_or("bottle", String::as_str);
    let id = PresetId::ALL
        .into_iter()
        .find(|id| id.slug() == name)
        .ok_or("no scene with that name")?;
    let (width, height, passes) = (number(1, 640), number(2, 360), number(3, 300));
    let path = arguments.get(4).map_or("slow.png", String::as_str);

    let gpu = GpuContext::new_headless(has("software"))?;
    let preset = id.build();
    let [start, end] = preset.slow.time;
    let mut film = SlowFilm::new(&gpu, [width, height], 1 << 17, SLICES, Grids::None)?;
    film.set_clock(Clock {
        watch: if has("eye") { Watch::Eye } else { Watch::There },
        start,
        step: (end - start) / f64::from(SLICES),
        white: 1.0 / preset.exposure,
    });
    let tracer = film.tracer();
    tracer.set_scene(&preset.scene)?;
    tracer.set_eye(preset.eye());
    tracer.set_settings(TraceSettings {
        bounces: preset.bounces,
        radius: preset.radius,
        ..TraceSettings::default()
    });
    let mut pacer = Pacer::new(&gpu, 6.0);
    let mut fastest = f64::INFINITY;
    for _ in 0..passes {
        fastest = pacer.pass(&gpu, film.tracer())?.min(fastest);
    }

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("moment"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let mut developer = Developer::new(&gpu, format);
    let look = |brighter: f32| Look {
        exposure: preset.exposure * brighter,
        white: preset.white,
        chosen: None,
    };
    let [across, down] = if has("arrival") { [1, 1] } else { SHEET };
    let mut sheet = vec![0; (4 * width * across * height * down) as usize];
    for picture in 0..across * down {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let look = if has("arrival") {
            film.encode_arrival(&gpu, &mut encoder, &look(1.0));
            look(1.0)
        } else {
            let part = (f64::from(picture) + 0.5) / f64::from(across * down);
            let moment = Moment {
                now: start + part * (end - start),
                pulse: Pulse::Flash(preset.slow.flash),
                still: preset.slow.still,
            };
            film.encode_moment(&gpu, &mut encoder, &moment, &look(1.0));
            look(preset.slow.brighter)
        };
        developer.encode_slow(
            &gpu,
            &mut encoder,
            &film,
            None,
            &look,
            &view,
            [width, height],
        );
        gpu.queue.submit(Some(encoder.finish()));
        let pixels = ferron_gpu::read_rgba8_texture(&gpu, &texture, width, height)?;
        let (column, row) = (picture % across, picture / across);
        for (y, line) in (0..height).zip(pixels.chunks((4 * width) as usize)) {
            let first = 4 * ((row * height + y) * across * width + column * width) as usize;
            sheet[first..first + line.len()].copy_from_slice(line);
        }
    }
    let size = [across * width, down * height];
    ferron_view::image::write_rgba8_png(Path::new(path), size[0], size[1], &sheet)?;
    println!("{name}: {passes} passes, the fastest {fastest:.1} ms, in {path}");
    Ok(())
}
