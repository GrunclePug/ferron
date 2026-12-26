//! Running on a device that another program created.

use ferron_gpu::{GpuContext, GpuError, block_on, read_rgba8_texture};
use ferron_photons::gpu_sim::{PhotonPipeline, PhotonSettings, required_limits};
use ferron_photons::scene::{PhotonScene, PhotonSceneId};
use ferron_photons::volume::presets::{PresetId, matte};
use ferron_photons::volume::scene::{Scene, Thing};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::tracer::{self, Tracer};
use ferron_photons::volume::{Guides, Level, LevelBuffers};
use glam::Vec3;

const SIZE: (u32, u32) = (96, 54);
const PHOTONS: u32 = 4096;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// A device with the published limits and no optional features.
fn host_gpu() -> GpuContext {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: required_limits(SIZE.0, SIZE.1, PHOTONS, None),
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    GpuContext::from_wgpu(own.instance, own.adapter, device, queue)
}

/// Draw two different frames and return the second picture. With `together`, both go into one
/// submission, as in a host that records everything before it submits.
fn second_picture(gpu: &GpuContext, together: bool) -> Vec<u8> {
    let settings = PhotonSettings {
        num_photons: PHOTONS,
        ..PhotonSettings::default()
    };
    let mut pipeline = PhotonPipeline::new(gpu, SIZE.0, SIZE.1, PHOTONS, FORMAT, None)
        .expect("the device meets the limits");
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("host-target"),
        size: wgpu::Extent3d {
            width: SIZE.0,
            height: SIZE.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for id in [PhotonSceneId::Prism, PhotonSceneId::Lens] {
        let frame = PhotonScene::preset(id).frame();
        pipeline.encode_frame(gpu, &mut encoder, &view, &frame, &settings, false);
        if !together {
            let next = gpu.device.create_command_encoder(&Default::default());
            gpu.queue
                .submit(Some(std::mem::replace(&mut encoder, next).finish()));
        }
    }
    gpu.queue.submit(Some(encoder.finish()));
    read_rgba8_texture(gpu, &target, SIZE.0, SIZE.1).expect("read the picture")
}

#[test]
fn draws_on_a_device_with_only_the_published_limits() {
    let gpu = host_gpu();
    assert!(gpu.device.features().is_empty());

    let apart = second_picture(&gpu, false);
    let together = second_picture(&gpu, true);
    assert!(apart == together, "frames in one submission mix settings");
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    assert!(apart == second_picture(&own, false), "the device matters");

    // More than the host asked for is an error, and the pipeline stays usable.
    let too_wide = gpu.device.limits().max_texture_dimension_2d + 1;
    assert!(matches!(
        PhotonPipeline::new(&gpu, too_wide, 1, PHOTONS, FORMAT, None),
        Err(GpuError::Unsupported(_))
    ));
    let mut pipeline = PhotonPipeline::new(&gpu, SIZE.0, SIZE.1, PHOTONS, FORMAT, None)
        .expect("the device meets the limits");
    assert!(pipeline.ensure_size(&gpu, too_wide, 1).is_err());
    let frame = PhotonScene::preset(PhotonSceneId::Prism).frame();
    let settings = PhotonSettings::default();
    let (picture, _) = pipeline
        .render_headless(&gpu, &frame, &settings, 1)
        .expect("render after a refused resize");
    assert_eq!(picture.len(), (SIZE.0 * SIZE.1 * 4) as usize);
}

/// Paths from the lamps for light in 3D.
const PATHS: u32 = 4096;

/// A device with what light in 3D publishes.
fn host_of_light() -> GpuContext {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: tracer::required_limits(SIZE.0, SIZE.1, PATHS),
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    GpuContext::from_wgpu(own.instance, own.adapter, device, queue)
}

/// Scenes that need light to be a wave have tables for films, stress, gratings, drops and ice, and more
/// light in the film for the opening.
#[test]
fn light_as_a_wave_runs_on_a_device_with_only_the_published_limits() {
    let host = host_of_light();
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    for id in [
        PresetId::Bubble,
        PresetId::Ruler,
        PresetId::Calcite,
        PresetId::Discs,
        PresetId::Fog,
        PresetId::Halo,
        PresetId::Night,
        PresetId::Laser,
    ] {
        let [on_host, alone] = [&host, &own].map(|gpu| {
            let mut tracer =
                Tracer::new(gpu, SIZE.0, SIZE.1, PATHS).expect("the device meets the limits");
            let preset = id.build();
            preset.show(&mut tracer).expect("a scene to start from");
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for _ in 0..2 {
                tracer.encode(gpu, &mut encoder);
            }
            gpu.queue.submit(Some(encoder.finish()));
            tracer.read(gpu).expect("reads the film")
        });
        assert!(on_host == alone, "{id:?}: the device matters");
        assert!(on_host.iter().any(|xyz| xyz[1] > 0.0), "{id:?} is dark");
    }
}

/// The same for light in 3D.
#[test]
fn light_in_3d_runs_on_a_device_with_only_the_published_limits() {
    let host = host_of_light();
    assert!(host.device.features().is_empty());

    let picture = |gpu: &GpuContext, together: bool| {
        let mut tracer =
            Tracer::new(gpu, SIZE.0, SIZE.1, PATHS).expect("the device meets the limits");
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for id in [PresetId::Prism, PresetId::Balls] {
            let preset = id.build();
            tracer
                .set_scene(&preset.scene)
                .expect("a scene to start from");
            tracer.set_eye(preset.eye());
            for _ in 0..2 {
                tracer.encode(gpu, &mut encoder);
                if !together {
                    let next = gpu.device.create_command_encoder(&Default::default());
                    gpu.queue
                        .submit(Some(std::mem::replace(&mut encoder, next).finish()));
                }
            }
        }
        let mut guides = Guides::new(gpu, SIZE.0, SIZE.1).expect("the device meets the limits");
        guides
            .encode(gpu, &mut encoder, &mut tracer)
            .expect("the size is the same");
        gpu.queue.submit(Some(encoder.finish()));
        tracer.read(gpu).expect("reads the film")
    };
    let apart = picture(&host, false);
    assert!(
        apart == picture(&host, true),
        "passes in one submission mix settings"
    );
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    assert!(apart == picture(&own, false), "the device matters");

    // More than the host asked for is an error, and the tracer stays usable.
    let paths = u32::MAX / 6;
    assert!(matches!(
        Tracer::new(&host, SIZE.0, SIZE.1, paths),
        Err(GpuError::Unsupported(_))
    ));
    let mut tracer =
        Tracer::new(&host, SIZE.0, SIZE.1, PATHS).expect("the device meets the limits");
    assert!(tracer.resize(&host, SIZE.0, SIZE.1, paths).is_err());
    assert_eq!(tracer.size(), [SIZE.0, SIZE.1]);
    let level = |nodes| Scene {
        things: vec![Thing::new(
            Shape::Level(Level {
                half: Vec3::ONE,
                nodes,
            }),
            matte([0.5; 3]),
            Vec3::ZERO,
        )],
        ..Default::default()
    };
    // Below zero everywhere.
    let numbers = own.storage_buffer("numbers", 8);
    let numbers = LevelBuffers {
        distances: &numbers,
        colours: None,
        velocities: None,
    };
    tracer.set_scene(&level([512; 3])).expect("can be drawn");
    assert!(matches!(
        tracer.set_levels(&host, &[numbers]),
        Err(GpuError::Unsupported(_))
    ));
    tracer.set_scene(&level([2; 3])).expect("can be drawn");
    let small = host.storage_buffer("numbers", 8);
    let small = LevelBuffers {
        distances: &small,
        ..numbers
    };
    tracer.set_levels(&host, &[small]).expect("fits");
}
