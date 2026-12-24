//! Writes pictures of the solar system without a window:
//!
//! ```text
//! cargo run --release -p ferron-space --example picture -- [options] OUT.png SCENE...
//! ```
//!
//! With more than one scene they are put next to each other.

use std::error::Error;
use std::path::PathBuf;

use ferron_gpu::{GpuContext, Pace, read_rgba8_texture, wgpu};
use ferron_space::volume::presets::presets;
use ferron_space::volume::{Almanac, Date, Moment, Picture, View};
use ferron_view::agx::AgxPresentPass;
use ferron_view::image::write_rgba8_png;

fn main() -> Result<(), Box<dyn Error>> {
    let mut size = [480_u32, 300];
    let (mut samples, mut software, mut stops) = (16, false, 0.0);
    let mut date: Option<Date> = None;
    let mut names = Vec::new();
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        let mut next = || words.next().ok_or("an option needs a value");
        match word.as_str() {
            "--size" => {
                let text = next()?;
                let (width, height) = text.split_once('x').ok_or("a size is 480x300")?;
                size = [width.parse()?, height.parse()?];
            }
            "--samples" => samples = next()?.parse()?,
            "--stops" => stops = next()?.parse()?,
            "--date" => date = Some(next()?.parse()?),
            "--software" => software = true,
            _ => names.push(word),
        }
    }
    if names.is_empty() {
        return Err("say where to write the picture, and which scenes".into());
    }
    let out = PathBuf::from(names.remove(0));
    let all = presets();
    if names.is_empty() {
        names = all.iter().map(|preset| preset.slug.to_owned()).collect();
    }

    let gpu = GpuContext::new_headless(software)?;
    let [width, height] = size;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let present = AgxPresentPass::new(&gpu, format);
    let mut picture = Picture::new(&gpu, width, height)?;
    let mut pace = Pace::new(&gpu, 6.0, 1, 1 << 14, 1 << 16);
    let mut almanac = Almanac::new();
    let mut sheets = Vec::new();
    for name in &names {
        let preset = all
            .iter()
            .find(|preset| preset.slug == name)
            .ok_or("there is no such scene")?;
        almanac.go_to(Moment::from(date.unwrap_or(preset.date)))?;
        let camera = preset.stand.camera(&almanac, preset.gaze, preset.field);
        picture.show(&View::new(&almanac, camera), &preset.look);
        pace.slow_down();
        let mut total = 0.0;
        while picture.samples() < samples {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            pace.start(&mut encoder);
            let piece = picture.encode(&gpu, &mut encoder, pace.size(0));
            pace.stop(&mut encoder, 0, piece.pixels);
            gpu.queue.submit(Some(encoder.finish()));
            total += pace.wait(&gpu)?;
        }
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
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        picture.encode_picture(&gpu, &mut encoder);
        present.encode(
            &gpu,
            &mut encoder,
            &present.create_bind_group(&gpu, picture.view()),
            &texture.create_view(&Default::default()),
            libm::exp2(preset.stops + stops) as f32,
            None,
        );
        gpu.queue.submit(Some(encoder.finish()));
        sheets.push(read_rgba8_texture(&gpu, &texture, width, height)?);
        println!(
            "{name}: {:.2} ms a sample, longest piece {:.2} ms",
            total / f64::from(samples),
            pace.longest()
        );
    }
    let columns = if sheets.len() > 2 { 2 } else { sheets.len() };
    let rows = sheets.len().div_ceil(columns);
    let (wide, tall) = (width as usize, height as usize);
    let mut sheet = vec![0_u8; wide * columns * tall * rows * 4];
    for (i, pixels) in sheets.iter().enumerate() {
        let (x, y) = (i % columns * wide, i / columns * tall);
        for (j, line) in pixels.chunks_exact(wide * 4).enumerate() {
            let start = ((y + j) * wide * columns + x) * 4;
            sheet[start..start + wide * 4].copy_from_slice(line);
        }
    }
    write_rgba8_png(&out, (wide * columns) as u32, (tall * rows) as u32, &sheet)?;
    Ok(())
}
