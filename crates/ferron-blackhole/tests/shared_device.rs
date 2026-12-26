//! Running on a device that another program created.

use ferron_blackhole::gas::{FieldLines, HotFlow, Radio, Shape, SoftDisk};
use ferron_blackhole::gas_tracer::{Eye, GasError, GasKind, GasTracer, GasView, Kind, Source};
use ferron_blackhole::gpu_tracer::{BlackHolePipeline, FrameView, RenderSettings, required_limits};
use ferron_blackhole::kerr::{Camera, KerrParams};
use ferron_blackhole::merger::{Merger, Start};
use ferron_blackhole::observer::{Motion, Observer};
use ferron_blackhole::pair::Watcher;
use ferron_blackhole::pair_tracer::{PairTracer, PairView, SmallDisks};
use ferron_blackhole::radio_screen::{Drawing, Lines, RadioScreen};
use ferron_blackhole::rays::{Kerr, Place};
use ferron_blackhole::sky::{SkyLook, Star, Stars};
use ferron_blackhole::visible_tracer::{Colours, VisibleTracer, VisibleView, Writes};
use ferron_gpu::{GpuContext, GpuError, block_on, read_float_texture, read_rgba8_texture};
use glam::{DMat3, DVec3};

const SIZE: (u32, u32) = (64, 40);
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// A device with the published limits and no optional features.
fn host_gpu(limits: wgpu::Limits) -> GpuContext {
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .expect("lavapipe meets the published limits");
    GpuContext::from_wgpu(own.instance, own.adapter, device, queue)
}

fn target(gpu: &GpuContext) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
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
    })
}

/// Draw two views, one with the disk and one without, into a picture each. With `together`,
/// both go into one submission, as in a host that records everything before it submits.
fn two_pictures(gpu: &GpuContext, together: bool) -> [Vec<u8>; 2] {
    let mut pipeline =
        BlackHolePipeline::new(gpu, SIZE.0, SIZE.1, FORMAT).expect("the device meets the limits");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let targets = [(0.9, true), (-0.5, false)].map(|(spin, disk_enabled)| {
        let target = target(gpu);
        let view = FrameView {
            camera: &Camera::default(),
            params: &KerrParams::new(spin, 16.0, 1000.0),
            settings: &RenderSettings {
                disk_enabled,
                ..RenderSettings::default()
            },
            display_aspect: f64::from(SIZE.0) / f64::from(SIZE.1),
        };
        let texture_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        pipeline.encode_frame(gpu, &mut encoder, &texture_view, view, false);
        if !together {
            let next = gpu.device.create_command_encoder(&Default::default());
            gpu.queue
                .submit(Some(std::mem::replace(&mut encoder, next).finish()));
        }
        target
    });
    gpu.queue.submit(Some(encoder.finish()));
    targets.map(|t| read_rgba8_texture(gpu, &t, SIZE.0, SIZE.1).expect("read the picture"))
}

#[test]
fn draws_on_a_device_with_only_the_published_limits() {
    let gpu = host_gpu(required_limits(SIZE.0, SIZE.1));
    assert!(gpu.device.features().is_empty());

    let apart = two_pictures(&gpu, false);
    assert!(apart[0] != apart[1], "the two views look the same");
    let together = two_pictures(&gpu, true);
    assert!(apart == together, "views in one submission mix settings");
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    assert!(apart == two_pictures(&own, false), "the device matters");

    // More than the host asked for is an error.
    let too_wide = gpu.device.limits().max_texture_dimension_2d + 1;
    assert!(matches!(
        BlackHolePipeline::new(&gpu, too_wide, 1, FORMAT),
        Err(GpuError::Unsupported(_))
    ));
}

/// A device with what the tracers for gas, eyes and two holes ask for, and nothing more.
fn gas_host() -> GpuContext {
    let (width, height) = SIZE;
    host_gpu(
        GasTracer::required_limits(width, height, 0)
            .or_better_values_from(&VisibleTracer::required_limits(width, height))
            .or_better_values_from(&PairTracer::required_limits(width, height)),
    )
}

/// Draw with each of `views`, and give what `read` finds after it. With `together`, both go into
/// one submission, and only the last can be read.
fn drawn<T>(
    gpu: &GpuContext,
    together: bool,
    mut encode: impl FnMut(&mut wgpu::CommandEncoder, usize),
    read: impl Fn() -> T,
) -> Vec<T> {
    let mut found = vec![];
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for index in 0..2 {
        encode(&mut encoder, index);
        if !together || index == 1 {
            let next = gpu.device.create_command_encoder(&Default::default());
            let full = std::mem::replace(&mut encoder, next);
            gpu.queue.submit(Some(full.finish()));
            found.push(read());
        }
    }
    found
}

/// Check that both pictures are different, and that the second is the same after the first in the
/// same submission, and on a device of our own.
fn check<T: PartialEq>(name: &str, pictures: impl Fn(&GpuContext, bool) -> Vec<T>) {
    let gpu = gas_host();
    assert!(gpu.device.features().is_empty());
    let apart = pictures(&gpu, false);
    assert!(apart[0] != apart[1], "{name}: the two views look the same");
    let together = pictures(&gpu, true);
    assert!(
        apart[1] == together[0],
        "{name}: views in one submission mix settings"
    );
    let own = GpuContext::new_headless(true).expect("lavapipe is installed");
    assert!(
        apart == pictures(&own, false),
        "{name}: the device makes a difference"
    );
}

#[test]
fn radio_pictures_work_on_a_shared_device() {
    let kind = Kind {
        gas: GasKind::HotFlow,
        polarised: true,
        faraday: true,
        blobs: false,
        frozen: false,
        fine: true,
    };
    let flow = HotFlow {
        density: 2e7,
        heat: 90.0,
        height: 0.6,
        magnetism: 0.1,
        infall: 0.3,
        lines: FieldLines {
            radial: 0.6,
            vertical: 1.0,
            around: 0.4,
        },
    };
    check("radio", |gpu, together| {
        let mut tracer = GasTracer::new(gpu, SIZE.0, SIZE.1, kind).expect("the limits are enough");
        let mut screen = RadioScreen::new(gpu, FORMAT);
        let target = target(gpu);
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let encode = |encoder: &mut wgpu::CommandEncoder, index: usize| {
            let gas = GasView {
                kerr: Kerr {
                    spin: [0.9, -0.5][index],
                },
                eye: Eye::Afar {
                    theta: [1.0, 0.4][index],
                    phi: 0.0,
                    width: 24.0,
                    time: 0.0,
                    roll: 0.0,
                },
                gas: Source::Formula(Shape::HotFlow(flow)),
                blobs: &[],
                radio: Radio {
                    suns: 4.3e6,
                    frequency: 2.3e11,
                    faraday: true,
                },
                reach: 50.0,
                fineness: 1.0,
            };
            tracer
                .encode(gpu, encoder, &gas, [None, None])
                .expect("the gas is of that kind");
            let drawing = Drawing {
                size: [SIZE.0, SIZE.1],
                at: [0, 0],
                screen: [SIZE.0, SIZE.1],
                clear: true,
                white: 1e-3,
                power: 0.7,
                beam: 3.0,
                lines: Lines::Streaks,
                apart: 6.0,
                longest: 1e-4,
            };
            screen.encode(gpu, encoder, tracer.light(), &view, &drawing);
        };
        drawn(gpu, together, encode, || {
            read_rgba8_texture(gpu, &target, SIZE.0, SIZE.1).expect("read the picture")
        })
    });
}

const SKY: SkyLook = SkyLook {
    turn: DMat3::IDENTITY,
    stars: 1e-3,
    milky_way: 1e-3,
};

#[test]
fn pictures_for_eyes_work_on_a_shared_device() {
    check("visible", |gpu, together| {
        let stars = Stars::new(gpu, &Star::made_up(2000, 3));
        let size = [SIZE.0, SIZE.1];
        let mut tracer =
            VisibleTracer::new(gpu, size, stars, Colours::Eye).expect("the limits are enough");
        let picture = tracer.picture().clone();
        let encode = |encoder: &mut wgpu::CommandEncoder, index: usize| {
            let kerr = Kerr {
                spin: [0.9, 0.0][index],
            };
            let place = Place::new(0.0, [30.0, 1.5][index], 1.4, 0.0);
            let observer =
                Observer::new(kerr, place, Motion::Falling).expect("it is possible to fall");
            let view = VisibleView {
                kerr,
                eye: Eye::Near {
                    observer,
                    field: 0.9,
                },
                disk: (index == 0).then_some(SoftDisk {
                    height: 0.05,
                    outer: 18.0,
                    depth: 5.0,
                    kelvin: 6000.0,
                    roughness: 0.5,
                }),
                white: 5000.0,
                sky: Some(SKY),
                fineness: 1.0,
            };
            tracer.encode(gpu, encoder, &view, Writes::default());
        };
        drawn(gpu, together, encode, || {
            read_float_texture(gpu, &picture).expect("read the picture")
        })
    });
}

#[test]
fn pictures_of_two_holes_work_on_a_shared_device() {
    let merger = Merger::new(&Start {
        ratio: 0.7,
        spins: [0.6 * DVec3::Z; 2],
        apart: 9.0,
    })
    .expect("the start is fine");
    check("pair", |gpu, together| {
        let stars = Stars::new(gpu, &Star::made_up(2000, 3));
        let size = [SIZE.0, SIZE.1];
        let mut tracer = PairTracer::new(gpu, size, &merger, stars, Colours::Eye)
            .expect("the limits are enough");
        let picture = tracer.picture().clone();
        let encode = |encoder: &mut wgpu::CommandEncoder, index: usize| {
            let time = [0.0, merger.time + 20.0][index];
            let place = DVec3::new(30.0, 3.0, 8.0);
            let view = PairView {
                eye: Watcher::at_rest(&merger.holes(time), time, place).expect("it is far away"),
                field: 0.7,
                disks: (index == 0).then_some(SmallDisks {
                    kelvin: 6000.0,
                    roughness: 0.5,
                }),
                white: 5000.0,
                sky: Some(SKY),
                fineness: 1.0,
            };
            tracer.encode(gpu, encoder, &view, Writes::default());
        };
        drawn(gpu, together, encode, || {
            read_float_texture(gpu, &picture).expect("read the picture")
        })
    });
}

/// More pixels than the device has room for are an error, and so are none.
#[test]
fn too_much_is_an_error() {
    let gpu = gas_host();
    let kind = Kind {
        gas: GasKind::HotFlow,
        polarised: false,
        faraday: false,
        blobs: false,
        frozen: false,
        fine: false,
    };
    assert!(matches!(
        GasTracer::new(&gpu, 1 << 14, 1 << 14, kind),
        Err(GasError::Gpu(GpuError::Unsupported(_)))
    ));
    assert!(matches!(
        GasTracer::new(&gpu, 0, 10, kind),
        Err(GasError::NoPixels)
    ));
    let stars = Stars::new(&gpu, &[]);
    assert!(matches!(
        VisibleTracer::new(&gpu, [1 << 14, 1 << 14], stars, Colours::Eye),
        Err(GasError::Gpu(GpuError::Unsupported(_)))
    ));
}
