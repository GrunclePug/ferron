//! Our shaders against Intel's own model with the same weights.
//!
//! They can't agree exactly. The network counts in whole numbers, and when its input is off by a
//! millionth, a few of them round the other way: that alone changes the model's own pictures by 0.5%
//! on average and 6% to 10% at most. Ours are 0.6% and 6% to 12% off.
//!
//! `reference.bin` holds what the model in PyTorch makes of the pictures below. To make it again:
//!
//! ```sh
//! FERRON_WRITE_INPUTS=inputs.bin cargo test -p ferron-denoise --test reference
//! python tests/reference.py <oidn> <rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza> inputs.bin tests/reference.bin
//! ```

use ferron_core::Rng;
use ferron_denoise::{Denoiser, Frame, halton};
use ferron_gpu::{GpuContext, read_float_texture};

const INPUT: [u32; 2] = [48, 32];
const OUTPUT: [u32; 2] = [72, 48];
const FRAMES: u32 = 4;
const EXPOSURE: f32 = 0.7;

/// Numbers for each pixel: light, diffuse, specular, normal and roughness, motion and depth.
type Pixel = [[f32; 4]; 5];

/// A ball that moves to the right in front of a wall with squares and a floor, with noisy light.
fn frame(number: u32) -> Vec<Pixel> {
    let mut rng = Rng::new(3, u64::from(number));
    let [jx, jy] = halton(number);
    let mut pixels = vec![];
    for y in 0..INPUT[1] {
        for x in 0..INPUT[0] {
            let at = [x as f32 + jx, y as f32 + jy];
            let ball = [at[0] - 14.0 - 2.25 * number as f32, at[1] - 15.0];
            let square = ball[0] * ball[0] + ball[1] * ball[1];
            let floor = at[1] > 22.0;
            let checked = (at[0] as u32 / 6 + at[1] as u32 / 6).is_multiple_of(2);
            // Few bright pixels among many dark ones.
            let chance = rng.next_f32();
            let noise = if chance < 0.2 {
                5.0 * rng.next_f32() + 2.0
            } else {
                0.1
            };
            pixels.push(if square < 81.0 {
                let high = (1.0 - square / 81.0).max(0.0);
                let normal = [ball[0] / 9.0, -ball[1] / 9.0, high, 0.3];
                let light = [0.9 * noise, 0.5 * noise, 0.1 * noise, 1.0];
                [
                    light,
                    [0.2, 0.1, 0.0, 1.0],
                    [0.6, 0.5, 0.2, 1.0],
                    normal,
                    [-2.25, 0.0, 3.0 - high, 0.05],
                ]
            } else if floor {
                let depth = 60.0 / (at[1] - 12.0);
                let light = [0.4 * noise, 0.4 * noise, 0.5 * noise, 1.0];
                [
                    light,
                    [0.4, 0.4, 0.5, 1.0],
                    [0.04, 0.04, 0.04, 1.0],
                    [0.0, 1.0, 0.0, 0.8],
                    [0.0, 0.0, depth, 0.0],
                ]
            } else if at[0] > 40.0 {
                // A window to the sky.
                [
                    [30.0, 40.0, 60.0, 1.0],
                    [0.0; 4],
                    [0.0; 4],
                    [0.0; 4],
                    [0.0, 0.0, 1e30, 0.0],
                ]
            } else {
                let grey = if checked { 0.8 } else { 0.2 };
                let light = [grey * noise, grey * noise, grey * noise, 1.0];
                [
                    light,
                    [grey, grey, grey, 1.0],
                    [0.0; 4],
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 8.0, 0.0],
                ]
            });
        }
    }
    pixels
}

fn texture(gpu: &GpuContext, pixels: &[Pixel], which: usize) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: INPUT[0],
        height: INPUT[1],
        depth_or_array_layers: 1,
    };
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let numbers: Vec<[f32; 4]> = pixels.iter().map(|pixel| pixel[which]).collect();
    gpu.queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&numbers),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16 * INPUT[0]),
            rows_per_image: None,
        },
        size,
    );
    texture.create_view(&Default::default())
}

fn half(bits: u16) -> f32 {
    let (exponent, mantissa) = (bits >> 10 & 31, f32::from(bits & 1023));
    let size = match exponent {
        0 => mantissa / 16_777_216.0,
        _ => (1024.0 + mantissa) * f32::from_bits((u32::from(exponent) + 127 - 25) << 23),
    };
    if bits >> 15 == 1 { -size } else { size }
}

#[test]
fn matches_the_model_that_it_comes_from() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let frames: Vec<_> = (0..FRAMES).map(frame).collect();
    if let Some(path) = std::env::var_os("FERRON_WRITE_INPUTS") {
        let mut bytes: Vec<u8> = bytemuck::cast_slice(&[INPUT, OUTPUT, [FRAMES, 0]]).to_vec();
        for (number, frame) in (0..).zip(&frames) {
            let [x, y] = halton(number);
            bytes.extend(bytemuck::cast_slice::<f32, u8>(&[
                0.5 - x,
                0.5 - y,
                EXPOSURE,
            ]));
            bytes.extend(
                frame
                    .iter()
                    .flat_map(|pixel| bytemuck::bytes_of(pixel).to_vec()),
            );
        }
        std::fs::write(path, bytes).expect("the file can be written");
        return;
    }
    let right: Vec<u16> = bytemuck::pod_collect_to_vec(include_bytes!("reference.bin"));
    let right: Vec<[f32; 3]> = right
        .as_chunks::<3>()
        .0
        .iter()
        .map(|pixel| [0, 1, 2].map(|i| half(pixel[i])))
        .collect();
    let mut denoiser = Denoiser::new(&gpu, INPUT, OUTPUT).expect("the sizes fit");
    let count = (OUTPUT[0] * OUTPUT[1]) as usize;
    for (number, frame) in frames.iter().enumerate() {
        let views: [_; 5] = std::array::from_fn(|which| texture(&gpu, frame, which));
        let [light, diffuse, specular, normal, motion] = &views;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        denoiser.encode(
            &gpu,
            &mut encoder,
            &Frame {
                light,
                knows_noise: false,
                diffuse,
                specular,
                normal,
                motion,
                mirrored_motion: None,
                jitter: halton(number as u32),
                exposure: EXPOSURE,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        let found = read_float_texture(&gpu, denoiser.picture()).expect("reads it");
        // How far apart they are, compared with how bright it is there.
        let (mut sum, mut worst) = (0.0_f32, 0.0_f32);
        for (found, right) in found.iter().zip(&right[number * count..]) {
            let bright = right.iter().sum::<f32>() / 3.0;
            for i in 0..3 {
                let off = (found[i] - right[i]).abs() / (bright + 0.05);
                sum += off / (3 * count) as f32;
                worst = worst.max(off);
            }
        }
        println!(
            "picture {number}: off by {:.2}% on average, {:.1}% at most",
            100.0 * sum,
            100.0 * worst
        );
        assert!(sum < 0.01 && worst < 0.2, "picture {number}");
    }
}
