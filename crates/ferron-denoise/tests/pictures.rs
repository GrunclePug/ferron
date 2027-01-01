//! What becomes of simple pictures, how much is left of those before, and running on a device that
//! another program created.

use ferron_core::Rng;
use ferron_denoise::{Denoiser, Frame, halton, required_limits};
use ferron_gpu::{GpuContext, GpuError, block_on, read_float_texture};

const OUTPUT: [u32; 2] = [96, 64];
/// How bright the wall is where it is bright.
const BRIGHT: f32 = 0.6;

fn gpu() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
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

/// A wall with a bright half and a dark one. Only one pixel in ten gets any light, ten times too
/// much, and it is another one in each picture.
struct Wall<'a> {
    gpu: &'a GpuContext,
    denoiser: Denoiser,
    pictures: u32,
}

impl<'a> Wall<'a> {
    fn new(gpu: &'a GpuContext, input: [u32; 2]) -> Self {
        Self {
            gpu,
            denoiser: Denoiser::new(gpu, input, OUTPUT).expect("fits the limits"),
            pictures: 0,
        }
    }

    /// Record the work for the next picture, with light that is `bright` times as strong.
    fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, bright: f32) {
        let gpu = self.gpu;
        let [input, _] = self.denoiser.sizes();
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
            let chance = if rng.next_f32() < 0.1 { 10.0 } else { 0.0 };
            let light = bright * colour(at) * chance;
            [light, light, light, 1.0]
        });
        let diffuse = texture(gpu, input, |at| [colour(at), colour(at), colour(at), 1.0]);
        let specular = texture(gpu, input, |_| [0.0; 4]);
        let normal = texture(gpu, input, |_| [0.0, 0.0, 1.0, 1.0]);
        let motion = texture(gpu, input, |_| [0.0, 0.0, 5.0, 0.0]);
        self.denoiser.encode(
            gpu,
            encoder,
            &Frame {
                light: &light,
                knows_noise: false,
                diffuse: &diffuse,
                specular: &specular,
                normal: &normal,
                motion: &motion,
                mirrored_motion: None,
                jitter,
                exposure: 1.0,
            },
        );
    }

    /// Submit the work and read the last picture.
    fn read(&self, encoder: wgpu::CommandEncoder) -> Vec<[f32; 4]> {
        self.gpu.queue.submit(Some(encoder.finish()));
        read_float_texture(self.gpu, self.denoiser.picture()).expect("reads it")
    }

    fn next(&mut self, bright: f32) -> Vec<[f32; 4]> {
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.encode(&mut encoder, bright);
        self.read(encoder)
    }
}

/// How far a picture of the wall is off on average, as a part of how bright its bright half is.
fn off(picture: &[[f32; 4]]) -> f32 {
    let mut sum = 0.0;
    for (index, pixel) in (0..).zip(picture) {
        let is_bright = 2 * (index % OUTPUT[0]) < OUTPUT[0];
        let right = if is_bright { BRIGHT } else { BRIGHT / 6.0 };
        sum += (pixel[1] - right).abs() / BRIGHT;
    }
    sum / picture.len() as f32
}

/// The wall gets clear, whatever the size of the input, and stays so when that changes. After a cut,
/// nothing is left of what was there before.
#[test]
fn a_wall_in_noisy_light_gets_clear() {
    let gpu = gpu();
    let mut wall = Wall::new(&gpu, [48, 32]);
    let first = off(&wall.next(1.0));
    let mut then = first;
    for _ in 0..11 {
        then = off(&wall.next(1.0));
    }
    println!("off by {first:.3} at first and {then:.3} after 12 pictures");
    assert!(first < 0.1 && then < 0.04 && then < 0.6 * first);

    for input in [[64, 44], [96, 64], [32, 22]] {
        wall.denoiser
            .resize(&gpu, input, OUTPUT)
            .expect("fits the limits");
        let changed = off(&wall.next(1.0));
        println!("off by {changed:.3} with {input:?} pixels");
        assert!(changed < 0.7 * first, "{input:?}");
    }

    // The light goes out.
    let brightest = |picture: &[[f32; 4]]| picture.iter().map(|pixel| pixel[1]).fold(0.0, f32::max);
    let kept = brightest(&wall.next(0.0));
    wall.next(1.0);
    wall.denoiser.cut();
    let cut = brightest(&wall.next(0.0));
    println!("in the dark: {kept:.3}, and {cut:.3} after a cut");
    assert!(kept > 0.0 && cut < 1e-3);
}

#[test]
fn sizes_that_do_not_fit_are_errors() {
    let gpu = gpu();
    for (input, output) in [
        ([0, 64], [96, 64]),
        ([96, 64], [95, 64]),
        ([32, 21], [96, 64]),
        (
            [64, 64],
            [64, gpu.device.limits().max_texture_dimension_2d + 1],
        ),
    ] {
        let made = Denoiser::new(&gpu, input, output);
        assert!(
            matches!(made, Err(GpuError::Unsupported(_))),
            "{input:?} {output:?}"
        );
    }
    let mut denoiser = Denoiser::new(&gpu, [32, 22], OUTPUT).expect("fits");
    assert!(denoiser.resize(&gpu, [31, 22], OUTPUT).is_err());
    assert_eq!(denoiser.sizes(), [[32, 22], OUTPUT]);
}

#[test]
fn places_in_a_pixel_fill_it_evenly() {
    let places: Vec<[f32; 2]> = (0..144).map(halton).collect();
    for i in 0..2 {
        let mean = places.iter().map(|place| place[i]).sum::<f32>() / 144.0;
        assert!((mean - 0.5).abs() < 0.02, "{mean}");
    }
    // One sixth of them in each sixth.
    for (x, y) in (0..2).flat_map(|x| (0..3).map(move |y| (x, y))) {
        let inside = places
            .iter()
            .filter(|place| (place[0] * 2.0) as u32 == x && (place[1] * 3.0) as u32 == y)
            .count();
        assert_eq!(inside, 24);
    }
    assert_eq!(halton(5), halton(5 + 4096));
}

/// A device with the published limits gives the same, and so does one submission for two pictures.
#[test]
fn runs_on_a_device_with_only_the_published_limits() {
    let own = gpu();
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: required_limits(OUTPUT),
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    let host = GpuContext::from_wgpu(own.instance.clone(), own.adapter.clone(), device, queue);
    assert!(host.device.features().is_empty());
    let apart = |gpu| {
        let mut wall = Wall::new(gpu, [48, 32]);
        wall.next(1.0);
        wall.next(1.0)
    };
    let right = apart(&own);
    assert!(right == apart(&host), "the device matters");
    let mut wall = Wall::new(&host, [48, 32]);
    let mut encoder = host.device.create_command_encoder(&Default::default());
    wall.encode(&mut encoder, 1.0);
    wall.encode(&mut encoder, 1.0);
    assert!(right == wall.read(encoder), "the pictures mix");
}
