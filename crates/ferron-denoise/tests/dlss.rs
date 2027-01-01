//! What DLSS makes of simple pictures. Needs an RTX card, so it only runs with the feature `dlss`:
//! `make dlss-test`.

use std::sync::{Mutex, MutexGuard, PoisonError};

use ferron_core::Rng;
use ferron_denoise::dlss::{Colours, Dlss, Opening, Quality, RayReconstruction};
use ferron_denoise::{Frame, halton};
use ferron_gpu::{GpuContext, read_float_texture};

const OUTPUT: [u32; 2] = [640, 360];
/// How bright the wall is where it is bright.
const BRIGHT: f32 = 0.6;

/// NVIDIA's library knows a single device in a program. With two at a time, it fails or waits forever, so each test has it
/// for itself until it ends.
static ALONE: Mutex<()> = Mutex::new(());

fn open() -> (MutexGuard<'static, ()>, GpuContext, Dlss) {
    let alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let (gpu, dlss) = Opening::new(descriptor)
        .open(None)
        .expect("a graphics card");
    let dlss = dlss.expect("an RTX card, and DLSS_SDK is set");
    (alone, gpu, dlss)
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

/// A wall with a bright half and a dark one. Only some pixels get light, so many times too much, and
/// they are others in each picture.
struct Wall {
    gpu: GpuContext,
    clear: RayReconstruction,
    pictures: u32,
    /// The part of them that gets light.
    lit: f32,
    /// How much a single pixel in the middle of the dark half gets besides, and how much of that five
    /// others around it do.
    spark: f32,
    shared: f32,
    /// By how many pixels the wall goes to the left in each picture. It looks the same, apart from its middle.
    moves: f32,
    /// How bright the image of a neon tube is that glides over the dark half, and whether DLSS hears that it is no noise.
    tube: f32,
    knows: bool,
    /// Whether the bright half is a window. Then it shows nothing of the light on it, and all pixels
    /// of the dark half get light.
    window: bool,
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
        let glides = i64::from(input[0] * 5 / 8 + self.pictures % (input[0] / 4));
        let light = texture(gpu, input, |at| {
            let is_dark = colour(at) < BRIGHT;
            let lit = if self.window && is_dark {
                1.0
            } else {
                self.lit
            };
            let is_lit = rng.next_f32() < lit;
            let mut light = bright * colour(at) * if is_lit { lit.recip() } else { 0.0 };
            let [x, y] = [0, 1].map(|i| i64::from(at[i]));
            match [x - i64::from(input[0] * 3 / 4), y - i64::from(input[1] / 2)] {
                [0, 0] => light += self.spark,
                [-1, 1] | [0, 1] | [-1, -2] | [1, -1] | [2, 0] => light += self.spark * self.shared,
                _ => {}
            }
            let sure = if [x, y / 12] == [glides, i64::from(input[1] / 24)] {
                self.tube
            } else {
                0.0
            };
            [
                light + sure,
                light + sure,
                light + sure,
                light / (light + sure).max(1e-9),
            ]
        });
        let diffuse = texture(gpu, input, |at| {
            let is_glass = self.window && colour(at) == BRIGHT;
            let shown = if is_glass { 0.0 } else { colour(at) };
            [shown, shown, shown, 1.0]
        });
        let specular = texture(gpu, input, |_| [0.0; 4]);
        let normal = texture(gpu, input, |_| [0.0, 0.0, 1.0, 1.0]);
        let motion = texture(gpu, input, |_| [self.moves, 0.0, 5.0, 0.0]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let frame = Frame {
            light: &light,
            knows_noise: self.knows,
            diffuse: &diffuse,
            specular: &specular,
            normal: &normal,
            motion: &motion,
            mirrored_motion: None,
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
    let (_alone, gpu, dlss) = open();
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
            lit: 0.25,
            spark: 0.0,
            shared: 0.0,
            moves: 0.0,
            tube: 0.0,
            knows: false,
            window: false,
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

/// A ray that finds something very bright by chance is a dot in the noisy picture, but not in the
/// clear one. The light of many of them isn't lost.
#[test]
fn sparks_leave_no_dots_and_keep_their_light() {
    let (_alone, gpu, dlss) = open();
    let wall = |lit: f32| Wall {
        gpu: gpu.clone(),
        clear: RayReconstruction::new(&gpu, &dlss, Colours::Rec709, Quality::Half, OUTPUT)
            .expect("DLSS starts"),
        pictures: 0,
        lit,
        spark: 0.0,
        shared: 0.0,
        moves: 0.0,
        tube: 0.0,
        knows: false,
        window: false,
    };
    // The most in the middle of the dark half.
    let most = |picture: &[[f32; 4]]| {
        let mut most = 0.0_f32;
        for y in OUTPUT[1] / 2 - 20..OUTPUT[1] / 2 + 20 {
            for x in OUTPUT[0] * 3 / 4 - 20..OUTPUT[0] * 3 / 4 + 20 {
                most = most.max(picture[(y * OUTPUT[0] + x) as usize][1]);
            }
        }
        most
    };
    // On an even wall that goes by. DLSS sees noise by itself, and hardly shows any on what rests.
    let mut dark = wall(1.0);
    dark.moves = 2.5;
    // Fog hands the light of a pixel to some others. DLSS alone makes a dot of 2 to 17 out of those, and one of up to
    // 0.8 if they may be 10 times as bright as the wall.
    for (spark, shared, limit) in [
        (1.0, 0.0, 0.12),
        (30.0, 0.0, 0.12),
        (1000.0, 0.0, 0.12),
        (4.0, 0.1, 0.45),
        (30.0, 0.1, 0.45),
        (4.0, 1.0, 0.45),
    ] {
        dark.spark = 0.0;
        for _ in 0..24 {
            dark.next(1.0);
        }
        dark.spark = spark;
        dark.shared = shared;
        let after = most(&dark.next(1.0));
        println!("{after:.3} with a spark of {spark}, {shared} of it shared");
        assert!(after < limit, "{after} with {spark}, {shared} of it shared");
    }
    // Only few pixels have all of the light.
    for lit in [0.02, 0.05, 0.1] {
        let mut rare = wall(lit);
        let mut sum = [0.0; 2];
        for picture in 0..96 {
            let light = rare.next(1.0);
            if picture >= 64 {
                for (index, pixel) in (0..).zip(&light) {
                    sum[usize::from(2 * (index % OUTPUT[0]) >= OUTPUT[0])] += pixel[1];
                }
            }
        }
        let halves = (32 * OUTPUT[0] * OUTPUT[1] / 2) as f32;
        let parts = [sum[0] / halves / BRIGHT, sum[1] / halves / BRIGHT * 6.0];
        println!("{parts:?} of the light, from {lit} of the pixels");
        assert!(
            parts.iter().all(|part| (part - 1.0).abs() < 0.1),
            "{parts:?}"
        );
    }
}

/// Hardly any ray finds the way through some windows, such as those of a dark church in fog. But some do in every
/// picture, so that is no reason to put the light on the wall around it.
#[test]
fn a_window_that_few_rays_find_puts_no_light_on_the_wall() {
    let (_alone, gpu, dlss) = open();
    for lit in [0.03, 0.05, 0.1] {
        let mut wall = Wall {
            gpu: gpu.clone(),
            clear: RayReconstruction::new(&gpu, &dlss, Colours::Rec709, Quality::Half, OUTPUT)
                .expect("DLSS starts"),
            pictures: 0,
            lit,
            spark: 0.0,
            shared: 0.0,
            moves: 0.0,
            tube: 0.0,
            knows: false,
            window: true,
        };
        // Columns of 16 pixels, from the edge into the window and onto the wall.
        let mut sums = [[0.0; 4]; 2];
        for picture in 0..128 {
            let light = wall.next(1.0);
            if picture >= 64 {
                for (index, pixel) in (0..).zip(&light) {
                    let x = index % OUTPUT[0];
                    let side = usize::from(2 * x >= OUTPUT[0]);
                    let far = if side == 1 {
                        x - OUTPUT[0] / 2
                    } else {
                        OUTPUT[0] / 2 - 1 - x
                    } / 16;
                    if far < 4 {
                        sums[side][far as usize] += pixel[1];
                    }
                }
            }
        }
        let pixels = (64 * 16 * OUTPUT[1]) as f32;
        let window = sums[0].map(|sum| sum / pixels / BRIGHT);
        let dark = sums[1].map(|sum| sum / pixels / BRIGHT * 6.0);
        println!("from {lit} of the pixels: {window:?} of the window, {dark:?} of the wall");
        // DLSS alone blurs its edge: 0.68 at 3%.
        assert!(window[0] > 0.7 && window[1] > 0.9, "{window:?}");
        assert!(
            window[2..].iter().all(|part| (part - 1.0).abs() < 0.12),
            "{window:?}"
        );
        // 5.4 at 3% when each pixel of a tile got as much as the others.
        assert!(dark[0] < 1.6, "{dark:?}");
        assert!(
            dark[1..].iter().all(|part| (part - 1.0).abs() < 0.02),
            "{dark:?}"
        );
    }
}

/// The image of a neon tube in a window pane is a pixel wide, and moves over the pane. It isn't noise, so it doesn't light
/// up what is around it.
#[test]
fn the_image_of_a_lamp_has_no_halo() {
    let (_alone, gpu, dlss) = open();
    // The light beside the tube, as a part of that of the wall, and that of the tube.
    let [with, without] = [true, false].map(|knows| {
        let mut wall = Wall {
            gpu: gpu.clone(),
            clear: RayReconstruction::new(&gpu, &dlss, Colours::Rec709, Quality::Half, OUTPUT)
                .expect("DLSS starts"),
            pictures: 0,
            lit: 0.5,
            spark: 0.0,
            shared: 0.0,
            moves: 0.0,
            tube: 20.0,
            knows,
            window: false,
        };
        let mut sums = [0.0; 2];
        for picture in 0..32 {
            let light = wall.next(1.0);
            if picture < 8 {
                continue;
            }
            let tube = 2 * (OUTPUT[0] / 2 * 5 / 8 + picture);
            for y in OUTPUT[1] / 2 - 8..OUTPUT[1] / 2 + 8 {
                for x in tube - 32..tube + 32 {
                    let far = x.abs_diff(tube);
                    let pixel = light[(y * OUTPUT[0] + x) as usize][1];
                    if far > 12 {
                        sums[0] += pixel / (BRIGHT / 6.0) / (24.0 * 16.0 * 39.0);
                    } else if far < 6 {
                        sums[1] += pixel / 20.0 / (24.0 * 16.0 * 2.0);
                    }
                }
            }
        }
        sums
    });
    println!("{with:?} with what the light knows, and {without:?} without");
    assert!((with[0] - 1.0).abs() < 0.05, "{with:?}");
    // The tube glides without a motion that DLSS is told, so it shows only a part of it.
    assert!(
        with[1] > 0.3 && without[0] > 1.5,
        "{with:?} instead of {without:?}"
    );
}

/// A pane mirrors a neon sign, which glides over the wall behind the pane. It stays readable if DLSS hears how it moves.
#[test]
fn a_sign_in_a_pane_stays_readable() {
    let (_alone, gpu, dlss) = open();
    // In pixels of what comes in: from one stroke of the letters to the next, how wide one is, and how far all of it
    // moves in a picture.
    const APART: f32 = 4.0;
    const WIDE: f32 = 1.5;
    const MOVES: f32 = 1.3;
    const SIGN: f32 = 4.0;
    const WALL: f32 = 0.05;
    // How much of the contrast of the strokes is left in the end.
    let [with, without] = [true, false].map(|hears| {
        let mut clear = RayReconstruction::new(&gpu, &dlss, Colours::Rec709, Quality::Half, OUTPUT)
            .expect("DLSS starts");
        let [input, _] = clear.sizes();
        let mut left = 0.0;
        for picture in 0..40 {
            let jitter = halton(picture);
            let gone = MOVES * picture as f32;
            let light = texture(&gpu, input, |[x, _]| {
                let at = (x as f32 + jitter[0] - gone).rem_euclid(APART);
                let all = WALL + if at < WIDE { SIGN } else { 0.0 };
                [all, all, all, WALL / all]
            });
            let same = |value: [f32; 4]| texture(&gpu, input, |_| value);
            let [diffuse, specular] = [0.1, 0.04].map(|part| same([part, part, part, 1.0]));
            let normal = same([0.0, 0.0, 1.0, 0.05]);
            let motion = same([0.0, 0.0, 5.0, 0.0]);
            let mirrored = same([-MOVES, 0.0, 0.0, 0.0]);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let frame = Frame {
                light: &light,
                knows_noise: true,
                diffuse: &diffuse,
                specular: &specular,
                normal: &normal,
                motion: &motion,
                mirrored_motion: hears.then_some(&mirrored),
                jitter,
                exposure: 1.0,
            };
            clear
                .run(&gpu, &mut encoder, &frame)
                .expect("DLSS makes a picture");
            gpu.queue.submit(Some(encoder.finish()));
            if picture < 30 {
                continue;
            }
            let shown = read_float_texture(&gpu, clear.picture()).expect("reads it");
            let row = (OUTPUT[1] / 2 * OUTPUT[0]) as usize;
            let mut sums = [0.0; 4];
            for (x, pixel) in (0..).zip(&shown[row..row + OUTPUT[0] as usize]) {
                let at = ((x as f32 + 0.5) / 2.0 - gone).rem_euclid(APART);
                // The middle of a stroke, and of what is between two.
                for (i, middle) in [WIDE / 2.0, (WIDE + APART) / 2.0].into_iter().enumerate() {
                    if (at - middle).abs() < 0.5 {
                        sums[2 * i] += pixel[1];
                        sums[2 * i + 1] += 1.0;
                    }
                }
            }
            left += (sums[0] / sums[1] - sums[2] / sums[3]) / SIGN / 10.0;
        }
        left
    });
    println!("{with:.2} of the contrast, and {without:.2} without the motion");
    assert!(with > 0.9 && without < 0.8, "{with} and {without}");
}
