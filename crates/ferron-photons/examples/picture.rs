//! Follow light through a scene and save the picture.
//!
//! `cargo run --release -p ferron-photons --example picture -- wine 1600 900 500 wine.png`
//!
//! The numbers are the size of the picture and the passes. After the name of the file, a number sets
//! how many paths start at the lamps in each pass, `plain` uses paths from the eye only, and
//! `software` runs on the processor.

use std::path::Path;

use ferron_gpu::GpuContext;
use ferron_photons::volume::Pacer;
use ferron_photons::volume::presets::PresetId;
use ferron_photons::volume::tracer::{Developer, Look, Method, TraceSettings, Tracer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let has = |word: &str| arguments.iter().any(|argument| argument == word);
    let number = |place: usize, usual: u32| {
        arguments
            .get(place)
            .and_then(|argument| argument.parse().ok())
            .unwrap_or(usual)
    };
    let name = arguments.first().map_or("prism", String::as_str);
    let id = PresetId::ALL
        .into_iter()
        .find(|id| id.slug() == name)
        .ok_or("no scene with that name")?;
    let (width, height, passes) = (number(1, 1280), number(2, 720), number(3, 200));
    let path = arguments.get(4).map_or("picture.png", String::as_str);

    let gpu = GpuContext::new_headless(has("software"))?;
    let preset = id.build();
    let mut tracer = Tracer::new(&gpu, width, height, number(5, 1 << 18))?;
    tracer.set_scene(&preset.scene)?;
    tracer.set_eye(preset.eye());
    tracer.set_settings(TraceSettings {
        method: if has("plain") {
            Method::Plain { aim: true }
        } else {
            Method::default()
        },
        bounces: preset.bounces,
        radius: preset.radius,
        seed: 0,
    });
    let mut pacer = Pacer::new(&gpu, 6.0);
    let mut fastest = f64::INFINITY;
    for _ in 0..passes {
        fastest = pacer.pass(&gpu, &mut tracer)?.min(fastest);
    }

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("picture"),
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
    let look = Look {
        exposure: preset.exposure,
        white: preset.white,
        chosen: None,
    };
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    Developer::new(&gpu, format).encode(
        &gpu,
        &mut encoder,
        &tracer,
        &look,
        &texture.create_view(&Default::default()),
        [width, height],
    );
    gpu.queue.submit(Some(encoder.finish()));
    let pixels = ferron_gpu::read_rgba8_texture(&gpu, &texture, width, height)?;
    ferron_view::image::write_rgba8_png(Path::new(path), width, height, &pixels)?;
    println!(
        "{name}: {passes} passes, the fastest {fastest:.1} ms, the longest piece {:.1} ms, in {path}",
        pacer.longest()
    );
    Ok(())
}
