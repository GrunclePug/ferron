//! Running on a device that another program created.

use ferron_gpu::{GpuContext, Way, block_on, read_buffer, wgpu};
use ferron_radiation::{
    Body, Channel, Eye, Light, LightSettings, Matter, Order, Pet, PetPicture, PetPictureSettings,
    PetSettings, Pool, PoolRenderer, RadiationError, Ring, Scanner, ScannerSettings, Source, Space,
    Spectrum, Tank, Tracer, Uptake, View, XraySettings, Xrays, required_limits,
};

/// A device with the given limits and no optional features.
fn host(limits: wgpu::Limits) -> GpuContext {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    assert!(device.features().is_empty());
    GpuContext::from_wgpu(own.instance, own.adapter, device, queue)
}

/// Do work that records `parts`, each in a submission of its own or all in one.
fn record(
    gpu: &GpuContext,
    together: bool,
    parts: u32,
    mut work: impl FnMut(&mut wgpu::CommandEncoder, u32),
) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for part in 0..parts {
        work(&mut encoder, part);
        if !together {
            let next = gpu.device.create_command_encoder(&Default::default());
            gpu.queue
                .submit(Some(std::mem::replace(&mut encoder, next).finish()));
        }
    }
    gpu.queue.submit(Some(encoder.finish()));
}

/// The same on the host's device, there in one submission, and on one of our own.
fn same_everywhere<T: PartialEq>(limits: wgpu::Limits, answer: impl Fn(&GpuContext, bool) -> T) {
    let host = host(limits);
    let apart = answer(&host, false);
    assert!(
        apart == answer(&host, true),
        "passes in one submission mix settings"
    );
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    assert!(apart == answer(&own, false), "the device matters");
}

#[test]
fn photons_of_light_need_only_the_published_limits() {
    let tank = Tank {
        radius: 5.0,
        half_height: 5.0,
        ends: None,
        ..Tank::large()
    }
    .detector(Matter::water(), false);
    let sensors = tank.scenery.things.len() as u32;
    for order in [Order::AtOnce, Order::Rounds { events: 4 }] {
        let settings = LightSettings {
            order,
            piece: 1 << 14,
            ..Default::default()
        };
        same_everywhere(required_limits(&settings, sensors), |gpu, together| {
            let mut light = Light::new(gpu, Way::Tree, &tank.scenery, settings)
                .expect("the device meets the limits");
            let sources: Vec<Source> = [0.0, 1.0]
                .map(|x| Source::track(0, [x, 0.0, 0.0], [x, 0.0, 2.0], 0.0, 1.0, 20_000))
                .into();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            light
                .start(gpu, &mut encoder, &sources)
                .expect("the medium is there");
            gpu.queue.submit(Some(encoder.finish()));
            record(gpu, together, 40, |encoder, _| {
                light.encode(gpu, encoder, 1 << 14);
            });
            let tally = light.read(gpu).expect("the device works");
            assert_eq!(tally.fates.iter().sum::<u32>(), 40_000);
            (tally.fates, tally.seen)
        });
    }
}

fn water_and_light() -> (Space, Spectrum) {
    let matters = vec![Matter::air(0.001_205), Matter::water()];
    let bodies = vec![Body::ball(0, 2.0), Body::ball(1, 0.05).at([0.02, 0.0, 0.0])];
    let space = Space::new(matters, bodies).expect("two balls");
    (space, Spectrum::line(0.07, 1e4))
}

#[test]
fn pictures_and_slices_need_only_the_published_limits() {
    let (space, light) = water_and_light();
    let settings = XraySettings {
        pixels: [64, 48],
        noise: true,
        ..Default::default()
    };
    let pixels = 64 * 48;
    same_everywhere(settings.required_limits(1), |gpu, together| {
        let xrays = Xrays::new(gpu, &space, &light, &[Channel::plate()], settings)
            .expect("the device meets the limits");
        record(gpu, together, 2, |encoder, part| {
            let source = [f64::from(part) * 0.1, -1.0, 0.0];
            let view = View::new(source, [0.0, 0.5, 0.0], [0.0, 0.0, 1.0], [0.4, 0.3]);
            xrays.encode(gpu, encoder, &[view], part);
        });
        let picture: Vec<f32> =
            read_buffer(gpu, xrays.picture(), pixels).expect("the device works");
        picture
    });

    let settings = ScannerSettings {
        pixels: [64, 32],
        turn: 40,
        cells: [32, 32, 16],
        cell: 6e-3,
        ..Default::default()
    };
    same_everywhere(settings.required_limits(), |gpu, together| {
        let mut scanner = Scanner::new(gpu, &space, &light, &Channel::plate(), settings)
            .expect("the device meets the limits");
        record(gpu, together, 5, |encoder, _| {
            scanner.encode(gpu, encoder, 8);
        });
        assert_eq!(scanner.done(), 40);
        let volume: Vec<f32> =
            read_buffer(gpu, scanner.volume(), 32 * 32 * 16).expect("the device works");
        volume
    });

    // More than the host has is an error, also when it is too much for 32 bits.
    let gpu = host(settings.required_limits());
    for (cells, pixels) in [([512, 512, 512], [64, 32]), ([32, 32, 16], [2048, 1 << 21])] {
        let settings = ScannerSettings {
            cells,
            cell: 1e-4,
            pixels,
            ..settings
        };
        assert!(matches!(
            Scanner::new(&gpu, &space, &light, &Channel::plate(), settings),
            Err(RadiationError::Gpu(_))
        ));
    }
}

#[test]
fn the_glow_of_a_pool_needs_only_the_usual_limits() {
    let eye = Eye {
        at: [0.0, -1.5, 1.0],
        ahead: [0.0, 0.8, -0.6],
        right: [0.8, 0.0, 0.0],
        up: [0.0, 0.3, 0.4],
    };
    let density: Vec<f32> = (0..96 * 96 * 160 + 44 * 160)
        .map(|i| 1.0 + (i % 7) as f32)
        .collect();
    same_everywhere(wgpu::Limits::default(), |gpu, together| {
        let mut pool =
            PoolRenderer::new(gpu, Pool::triga(), |_| [1.0; 3], |sum| sum).expect("water is fine");
        let mut picture = None;
        record(gpu, together, 3, |encoder, part| {
            if part == 0 {
                pool.light(gpu, encoder, &density);
            }
            picture = Some(pool.encode(gpu, encoder, eye, [64, 36], 2).clone());
        });
        assert_eq!(pool.rays(), 6);
        halves(gpu, &picture.expect("three parts"))
    });
}

/// What is in a texture with four halves for each pixel.
fn halves(gpu: &GpuContext, texture: &wgpu::Texture) -> Vec<u8> {
    let (width, height) = (texture.width(), texture.height());
    let buffer = gpu.storage_buffer("a copy", 2 * 128 * height);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1024),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit(Some(encoder.finish()));
    let words: Vec<u32> =
        read_buffer(gpu, &buffer, (256 * height) as usize).expect("the device works");
    let rows = words
        .chunks(256)
        .flat_map(|row| &row[..2 * width as usize])
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<u8>>();
    assert!(rows.iter().any(|v| *v != 0), "the picture is black");
    rows
}

#[test]
fn decays_and_their_picture_need_only_the_published_limits() {
    let space = Space::new(vec![Matter::water()], vec![Body::tube(0, 0.05, 0.05)])
        .expect("a bottle")
        .flat();
    let uptake = Uptake {
        tracer: Tracer::FLUORINE,
        amounts: vec![1.0],
    };
    let ring = Ring::for_people().flat();
    let settings = PetSettings {
        room: 1 << 18,
        seed: 1,
    };
    let own = PetPictureSettings {
        cells: [32, 32, 1],
        cell: 4e-3,
        decays: 1 << 21,
        ..PetPictureSettings::default()
    };
    assert!(settings.required_limits() == wgpu::Limits::default());
    assert!(own.required_limits() == wgpu::Limits::default());
    same_everywhere(settings.required_limits(), |gpu, together| {
        let mut pet = Pet::new(gpu, &ring, &space, &uptake, settings).expect("there is room");
        let mut picture = PetPicture::new(gpu, &ring, &space, own, 1).expect("there is room");
        record(gpu, together, 8, |encoder, part| match part {
            0 => assert!(picture.prepare(gpu, encoder)),
            1 => picture.restart(gpu, encoder),
            2 | 3 => pet.encode(gpu, encoder, 200_000, 1.0),
            _ => picture.step(gpu, encoder, &pet, part, ring.time),
        });
        let seen: Vec<u32> = read_buffer(gpu, pet.tally(), 4).expect("the device works");
        assert!(seen[0] > 10_000);
        let values: Vec<f32> =
            read_buffer(gpu, picture.picture(), 32 * 32).expect("the device works");
        (seen, values)
    });
}
