//! `make denoise-bench`: how long the graphics card takes to clean a picture.

use std::time::Instant;

use ferron_core::Rng;
use ferron_denoise::dlss::{Colours, Opening, Quality, RayReconstruction};
use ferron_denoise::{Denoiser, Frame, halton, wgpu};
use ferron_gpu::GpuContext;

/// Pictures that count, after as many that don't.
const PICTURES: u32 = 100;

fn main() {
    let software = std::env::args().any(|argument| argument == "--software");
    let pictures = if software { 2 } else { PICTURES };
    let (gpu, dlss) = if software {
        (GpuContext::new_headless(true).expect("lavapipe"), None)
    } else {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let opening = Opening::new(descriptor);
        opening.open(None).expect("a graphics card")
    };
    println!("{}", gpu.adapter_info.name);
    let start = now();
    let small = [64; 2];
    drop(Denoiser::new(&gpu, small, small).expect("the device has the limits"));
    println!("shaders: {:.0} ms", since(start));
    println!("{:>12} {:>12} {:>9}", "in", "out", "ms");
    for (input, output) in [
        ([1280, 720], [1280, 720]),
        ([960, 540], [1920, 1080]),
        ([1280, 720], [1920, 1080]),
        ([1920, 1080], [1920, 1080]),
        ([1280, 720], [2560, 1440]),
        ([1920, 1080], [3840, 2160]),
    ] {
        let mut denoiser = match Denoiser::new(&gpu, input, output) {
            Ok(denoiser) => denoiser,
            Err(why) => {
                println!("{input:?} {output:?} {why}");
                continue;
            }
        };
        time(&gpu, [input, output], pictures, |encoder, frame| {
            denoiser.encode(&gpu, encoder, frame);
        });
    }

    let Some(dlss) = dlss else {
        return;
    };
    println!("DLSS:");
    for output in [[1280, 720], [1920, 1080], [2560, 1440], [3840, 2160]] {
        for quality in Quality::ALL {
            let mut dlss = RayReconstruction::new(&gpu, &dlss, Colours::Xyz, quality, output)
                .expect("a size that DLSS can do");
            time(&gpu, dlss.sizes(), pictures, |encoder, frame| {
                dlss.run(&gpu, encoder, frame).expect("DLSS works");
            });
        }
    }
}

/// Print how long it takes to clean a picture.
fn time(
    gpu: &GpuContext,
    [input, output]: [[u32; 2]; 2],
    pictures: u32,
    mut clean: impl FnMut(&mut wgpu::CommandEncoder, &Frame<'_>),
) {
    let views: [_; 5] = std::array::from_fn(|which| noise(gpu, input, which as u64));
    let mut run = |count: u32| {
        for number in 0..count {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let [light, diffuse, specular, normal, motion] = &views;
            let frame = Frame {
                light,
                knows_noise: false,
                diffuse,
                specular,
                normal,
                motion,
                mirrored_motion: None,
                jitter: halton(number),
                exposure: 1.0,
            };
            clean(&mut encoder, &frame);
            gpu.queue.submit(Some(encoder.finish()));
        }
        gpu.wait_idle().expect("the graphics card answers");
    };
    run(pictures);
    let start = now();
    run(pictures);
    let each = since(start) / f64::from(pictures);
    let size = |[wide, high]: [u32; 2]| format!("{wide}x{high}");
    println!("{:>12} {:>12} {each:>9.2}", size(input), size(output));
}

#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn now() -> Instant {
    Instant::now()
}

/// Milliseconds.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn since(start: Instant) -> f64 {
    1000.0 * start.elapsed().as_secs_f64()
}

/// A texture of random numbers from 0 to 1.
fn noise(gpu: &GpuContext, size: [u32; 2], seed: u64) -> wgpu::TextureView {
    let mut rng = Rng::new(seed, 0);
    let numbers: Vec<f32> = (0..4 * size[0] * size[1]).map(|_| rng.next_f32()).collect();
    let extent = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("noise"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&numbers),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16 * size[0]),
            rows_per_image: None,
        },
        extent,
    );
    texture.create_view(&Default::default())
}
