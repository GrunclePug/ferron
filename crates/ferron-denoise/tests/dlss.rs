//! What DLSS makes of simple pictures. Needs an RTX card, so it only runs with the feature `dlss`:
//! `make dlss-test`.

use ferron_core::Rng;
use ferron_denoise::dlss::{Colours, Dlss, Opening, Quality, RayReconstruction};
use ferron_denoise::{Frame, halton};
use ferron_gpu::{GpuContext, read_float_texture};

const OUTPUT: [u32; 2] = [640, 360];
/// How bright the wall is where it is bright.
const BRIGHT: f32 = 0.6;

fn open() -> (GpuContext, Dlss) {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let (gpu, dlss) = Opening::new(descriptor)
        .open(None)
        .expect("a graphics card");
    (gpu, dlss.expect("an RTX card, and DLSS_SDK is set"))
}

fn texture(
    gpu: &GpuContext,
    size: [u32; 2],
    pixel: impl FnMut([u32; 2]) -> [f32; 4],
) -> wgpu::TextureView {
    let extent = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let numbers: Vec<[f32; 4]> = (0..size[0] * size[1])
        .map(|index| [index % size[0], index / size[0]])
        .map(pixel)
        .collect();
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

/// A wall with a bright half and a dark one. One pixel in four gets light, four times too much, and
/// it is another one in each picture.
struct Wall {
    gpu: GpuContext,
    clear: RayReconstruction,
    pictures: u32,
}

impl Wall {
    /// The next picture, with light that is `bright` times as strong, for a camera that makes it as
    /// bright as the wall.
    fn next(&mut self, bright: f32) -> Vec<[f32; 4]> {
        let gpu = &self.gpu;
        let [input, _] = self.clear.sizes();
        let mut rng = Rng::new(7, u64::from(self.pictures));
        let jitter = halton(self.pictures);
        self.pictures += 1;
        let colour = |[x, _]: [u32; 2]| {
            if (x as f32 + jitter[0]) * 2.0 < input[0] as f32 {
                BRIGHT
            } else {
                BRIGHT / 6.0
            }
        };
        let light = texture(gpu, input, |at| {
            let chance = if rng.next_f32() < 0.25 { 4.0 } else { 0.0 };
            let light = bright * colour(at) * chance;
            [light, light, light, 1.0]
        });
        let diffuse = texture(gpu, input, |at| [colour(at), colour(at), colour(at), 1.0]);
        let specular = texture(gpu, input, |_| [0.0; 4]);
        let normal = texture(gpu, input, |_| [0.0, 0.0, 1.0, 1.0]);
        let motion = texture(gpu, input, |_| [0.0, 0.0, 5.0, 0.0]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let frame = Frame {
            light: &light,
            diffuse: &diffuse,
            specular: &specular,
            normal: &normal,
            motion: &motion,
            jitter,
            exposure: if bright > 0.0 { bright.recip() } else { 1.0 },
        };
        self.clear
            .run(gpu, &mut encoder, &frame)
            .expect("DLSS makes a picture");
        gpu.queue.submit(Some(encoder.finish()));
        read_float_texture(gpu, self.clear.picture()).expect("reads it")
    }
}

/// How far a picture of the wall is off on average, as a part of how bright its bright half is.
fn off(picture: &[[f32; 4]], bright: f32) -> f32 {
    let mut sum = 0.0;
    for (index, pixel) in (0..).zip(picture) {
        let is_bright = 2 * (index % OUTPUT[0]) < OUTPUT[0];
        let right = if is_bright { BRIGHT } else { BRIGHT / 6.0 };
        sum += (pixel[1] / bright - right).abs() / BRIGHT;
    }
    sum / picture.len() as f32
}

/// The wall gets clear from any number of pixels, and as bright as its light, whatever the exposure
/// is. After a cut, nothing is left of what was there before.
#[test]
fn a_wall_in_noisy_light_gets_clear() {
    let (gpu, dlss) = open();
    for (index, quality) in Quality::ALL.into_iter().enumerate() {
        let colours = [Colours::Rec709, Colours::Xyz][index % 2];
        let clear =
            RayReconstruction::new(&gpu, &dlss, colours, quality, OUTPUT).expect("DLSS starts");
        let [input, output] = clear.sizes();
        assert_eq!(output, OUTPUT);
        let part = f64::from(input[0]) / f64::from(output[0]);
        assert!(
            (part - quality.part()).abs() < 0.01,
            "{quality:?} {input:?}"
        );
        let mut wall = Wall {
            gpu: gpu.clone(),
            clear,
            pictures: 0,
        };
        for bright in [1.0, 1000.0] {
            wall.clear.cut();
            let first = off(&wall.next(bright), bright);
            for _ in 0..22 {
                wall.next(bright);
            }
            let then = off(&wall.next(bright), bright);
            println!("{quality:?}: off by {first:.3} at first and {then:.3} after 24 pictures");
            assert!(first < 0.1 && then < 0.03 && then < first, "{quality:?}");
        }
        wall.clear.cut();
        let dark = wall.next(0.0);
        let brightest = dark.iter().map(|pixel| pixel[1]).fold(0.0, f32::max);
        println!("{quality:?}: {brightest:.4} in the dark after a cut");
        assert!(brightest < 0.01);
    }
}
