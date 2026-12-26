use ferron_gpu::GpuContext;

use super::pack::{Kind, Packer, Target};
use super::*;

/// The numbers of a level of a texture, as shaders get them.
fn seen(gpu: &GpuContext, texture: &wgpu::Texture, level: u32) -> Vec<[f32; 4]> {
    let side = texture.width() >> level;
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("seen"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var picture: texture_2d_array<f32>;
                @group(0) @binding(1) var<storage, read_write> found: array<vec4<f32>>;
                @compute @workgroup_size(8, 8)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let side = textureDimensions(picture).x;
                    if all(id.xy < vec2(side)) {
                        found[id.y * side + id.x] = textureLoad(picture, id.xy, 0, 0);
                    }
                }"
                .into(),
            ),
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("seen"),
            layout: None,
            module: &module,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        });
    let found = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("seen"),
        size: u64::from(side * side) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("seen"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: found.as_entire_binding(),
            },
        ],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(side.div_ceil(8), side.div_ceil(8), 1);
    drop(pass);
    gpu.queue.submit(Some(encoder.finish()));
    ferron_gpu::read_buffer(gpu, &found, (side * side) as usize).expect("the device works")
}

/// A layer from a picture, for each of the kinds that the recipe has.
fn made(
    gpu: &GpuContext,
    packer: &mut Packer,
    recipe: Recipe,
    picture: &Picture,
    packed: bool,
) -> Vec<(Kind, wgpu::Texture)> {
    let side = picture.size[0].next_power_of_two();
    let textures: Vec<_> = recipe
        .kinds()
        .iter()
        .map(|kind| (*kind, texture(gpu, *kind, packed, side, 1)))
        .collect();
    let targets: Vec<_> = textures
        .iter()
        .map(|(kind, texture)| Target {
            texture,
            layer: 0,
            kind: *kind,
            skip: 0,
        })
        .collect();
    packer
        .bring(gpu, recipe, picture, side, &targets)
        .expect("it fits");
    textures
}

/// Signal over noise in decibels, for numbers as they are stored.
fn quality(kind: Kind, packed: &[[f32; 4]], plain: &[[f32; 4]]) -> f64 {
    let stored = |p: &[f32; 4]| match kind {
        Kind::Colours => {
            let light = |v: f32| {
                if v <= 0.003_130_8 {
                    v * 12.92
                } else {
                    1.055 * libm::powf(v, 1.0 / 2.4) - 0.055
                }
            };
            [light(p[0]), light(p[1]), light(p[2]), p[3]]
        }
        _ => *p,
    };
    let count = match kind {
        Kind::Colours => 4,
        Kind::Pairs => 2,
        Kind::Singles => 1,
    };
    let sum: f64 = packed
        .iter()
        .zip(plain)
        .flat_map(|(a, b)| {
            let (a, b) = (stored(a), stored(b));
            (0..count).map(move |i| {
                let off = f64::from(a[i] - b[i]);
                off * off
            })
        })
        .sum();
    -10.0 * libm::log10((sum / (count * packed.len()) as f64).max(1e-12))
}

/// Waves with some detail in every size.
fn waves(x: f32, y: f32) -> [f32; 3] {
    let mut sum = [0.5; 3];
    for i in 1..6 {
        let often = (1 << i) as f32;
        let turn = i as f32 * 1.7;
        for (c, sum) in sum.iter_mut().enumerate() {
            let c = c as f32;
            *sum += 0.6 / often
                * libm::sinf(std::f32::consts::TAU * (often * x + c * 0.1) + turn)
                * libm::cosf(std::f32::consts::TAU * often * y + turn * 2.0 + c * 0.2);
        }
    }
    sum
}

fn byte(v: f32) -> u8 {
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[test]
fn packed_pictures_look_the_same() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    assert!(can_pack(&gpu), "lavapipe reads packed pictures");
    let mut packers = [true, false].map(|packed| Packer::new(&gpu, packed));
    let photo = Picture::from_fn([64; 2], |x, y| {
        let [r, g, b] = waves(x, y).map(byte);
        [r, g, b, byte(0.5 + 0.5 * libm::sinf(40.0 * x))]
    });
    let stripes = Picture::from_fn([64; 2], |x, y| {
        let odd = (x * 23.0 + y * 7.0) as u32 % 2 == 1;
        if odd {
            [200, 40, 30, 255]
        } else {
            [30, 60, 190, 0]
        }
    });
    let bumps = Picture::bumps(64, |x, y| 0.02 * waves(x, y)[0]);
    let even = Picture::from_fn([64; 2], |_, _| [128, 128, 255, 255]);
    let odd_size = Picture::from_fn([50, 20], |x, y| {
        let [r, g, b] = waves(x, y).map(byte);
        [r, g, b, 255]
    });
    for (name, recipe, picture, least) in [
        ("photo", Recipe::Colour, &photo, 32.0),
        ("stripes", Recipe::Colour, &stripes, 50.0),
        ("even", Recipe::Colour, &even, 60.0),
        ("another size", Recipe::Colour, &odd_size, 34.0),
        ("photo", Recipe::Surface, &photo, 39.0),
        ("photo", Recipe::Rough, &photo, 39.0),
        ("photo", Recipe::Solid, &photo, 35.0),
        ("stripes", Recipe::Solid, &stripes, 80.0),
        ("stripes", Recipe::Film, &stripes, 80.0),
        ("bumps", Recipe::Bumps, &bumps, 46.0),
        ("even", Recipe::Bumps, &even, 46.0),
        ("photo", Recipe::Brush, &photo, 37.0),
    ] {
        let [packed, plain] = [0, 1].map(|i| made(&gpu, &mut packers[i], recipe, picture, i == 0));
        for ((kind, packed), (_, plain)) in packed.iter().zip(&plain) {
            let all: Vec<_> = (0..packed.mip_level_count())
                .map(|level| {
                    let [a, b] = [packed, plain].map(|texture| seen(&gpu, texture, level));
                    quality(*kind, &a, &b)
                })
                .collect();
            println!("{name}, {recipe:?}, {kind:?}: {all:.1?}");
            assert!(all[0] > least, "{name}, {recipe:?}, {kind:?}: {}", all[0]);
        }
    }
}

/// From far away, a picture is as bright as all of it together.
#[test]
fn small_ones_are_the_mean() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let picture = Picture::from_fn([64; 2], |x, y| {
        let odd = (x * 23.0 + y * 7.0) as u32 % 2 == 1;
        if odd {
            [200, 40, 30, 250]
        } else {
            [30, 60, 190, 10]
        }
    });
    let mut mean = [0.0; 4];
    let mut rough = 0.0;
    for [r, g, b, _] in &picture.pixels {
        let light = crate::Bands::of_srgb([*r, *g, *b]).0;
        for (sum, light) in mean.iter_mut().zip(light) {
            *sum += light / 4096.0;
        }
        // This one is the mean of the squares.
        let part = f32::from(*g) / 255.0;
        rough += part * part / 4096.0;
    }
    for packed in [true, false] {
        let mut packer = Packer::new(&gpu, packed);
        let (_, colours) = &made(&gpu, &mut packer, Recipe::Colour, &picture, packed)[0];
        let [b, c, d, a] = seen(&gpu, colours, 6)[0];
        for (found, want) in [a, b, c, d].into_iter().zip(mean) {
            assert!((found - want).abs() < 0.004, "{found} instead of {want}");
        }
        let (_, singles) = &made(&gpu, &mut packer, Recipe::Rough, &picture, packed)[0];
        let found = seen(&gpu, singles, 6)[0][0];
        assert!((found * found - rough).abs() < 0.004, "{found}");
    }
}

/// How good packed pictures of real files are, and how long packing takes. `FERRON_FILES` has paths of glTF
/// files with a colon between them.
#[test]
#[ignore = "it needs files and a graphics card"]
#[expect(
    clippy::disallowed_methods,
    reason = "how long it takes is what it measures"
)]
fn report() {
    let gpu = GpuContext::new_headless(false).expect("there is a graphics card");
    println!("{}", gpu.adapter_info.name);
    let mut packers = [true, false].map(|packed| Packer::new(&gpu, packed));
    let files = std::env::var("FERRON_FILES").unwrap_or_default();
    for file in files.split(':').filter(|file| !file.is_empty()) {
        let model = crate::Model::open(file, &crate::Reading::default()).expect("it can be read");
        let mut world = crate::World::new();
        model
            .put(&mut world, glam::Affine3A::IDENTITY)
            .expect("it fits");
        let mut layers = Layers::new(&gpu);
        for matter in &world.matters {
            layers.of(matter, &world.pictures);
        }
        for order in &layers.orders {
            let picture = &world.pictures[order.picture].picture;
            if picture.size[0] < 256 {
                continue;
            }
            let [packed, plain] =
                [0, 1].map(|i| made(&gpu, &mut packers[i], order.recipe, picture, i == 0));
            for ((kind, packed), (_, plain)) in packed.iter().zip(&plain) {
                let all = [0, 2].map(|level| {
                    let [a, b] = [packed, plain].map(|texture| seen(&gpu, texture, level));
                    quality(*kind, &a, &b)
                });
                println!(
                    "{:.1} dB, a quarter as large {:.1} dB: {:?} {kind:?} of {:?}, {}",
                    all[0],
                    all[1],
                    order.recipe,
                    picture.size,
                    file.rsplit('/').next().unwrap_or_default()
                );
            }
        }
    }

    let large = std::sync::Arc::new(Picture::from_fn([4096; 2], |x, y| {
        let [r, g, b] = waves(x, y).map(byte);
        let noise = (((x * 4096.0) as u32 * 73) ^ ((y * 4096.0) as u32 * 151)) as u8 % 16;
        [r, g, b, 255].map(|v: u8| v.saturating_sub(noise))
    }));
    for recipe in [
        Recipe::Colour,
        Recipe::Surface,
        Recipe::Rough,
        Recipe::Bumps,
    ] {
        let targets = made(&gpu, &mut packers[0], recipe, &large, true);
        gpu.wait_idle().expect("the device works");
        let start = std::time::Instant::now();
        for _ in 0..8 {
            let targets: Vec<_> = targets
                .iter()
                .map(|(kind, texture)| Target {
                    texture,
                    layer: 0,
                    kind: *kind,
                    skip: 0,
                })
                .collect();
            packers[0]
                .bring(&gpu, recipe, &large, 4096, &targets)
                .expect("it fits");
        }
        gpu.wait_idle().expect("the device works");
        println!(
            "{recipe:?}: {:.1} ms",
            start.elapsed().as_secs_f64() * 125.0
        );
    }

    // As in a game: colour, surface and bumps for each material.
    let shown = Shown::new(large).expect("it is fine");
    let pictures = vec![shown; 100];
    let mut layers = Layers::new(&gpu);
    for i in 0..100 {
        let id = Some(crate::PictureId(i));
        let mut matter = Matter {
            metal: 1.0,
            ..Matter::matte(crate::Bands::ALL)
        };
        match i % 3 {
            0 => matter.pictures.colour = id,
            1 => matter.pictures.surface = id,
            _ => matter.pictures.bumps = id,
        }
        layers.of(&matter, &pictures);
    }
    let start = std::time::Instant::now();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    layers
        .bring(&gpu, &mut encoder, &pictures)
        .expect("there is room");
    gpu.queue.submit(Some(encoder.finish()));
    gpu.wait_idle().expect("the device works");
    println!(
        "100 pictures of 4096x4096: {:.2} s, {:.2} GB",
        start.elapsed().as_secs_f64(),
        layers.bytes() as f64 / 1e9
    );
}
