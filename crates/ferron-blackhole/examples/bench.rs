//! How long pictures of black holes take. `make hole-bench` runs it.
//! `--software` measures lavapipe instead of the graphics card, at a sixteenth of the pixels. Its
//! parts: radio eyes pair.

use ferron_blackhole::gas::{Blob, FieldLines, HotFlow, Jet, Radio, Shape, SoftDisk};
use ferron_blackhole::gas_tracer::{Eye, GasKind, GasTracer, GasView, Kind, Source};
use ferron_blackhole::merger::{Merger, Start};
use ferron_blackhole::observer::{Motion, Observer};
use ferron_blackhole::pair::Watcher;
use ferron_blackhole::pair_tracer::{PairTracer, PairView, SmallDisks};
use ferron_blackhole::radio_screen::{Drawing, Lines, RadioScreen};
use ferron_blackhole::rays::{Kerr, Place};
use ferron_blackhole::sky::{SkyLook, Star, Stars};
use ferron_blackhole::visible_tracer::{Colours, VisibleTracer, VisibleView, Writes};
use ferron_gpu::{GpuContext, GpuTimers, wgpu};
use glam::{DMat3, DVec3};

const SAMPLES: usize = 9;

/// Median milliseconds that the graphics card says each of `N` passes takes.
fn time<const N: usize>(
    gpu: &GpuContext,
    mut encode: impl FnMut(&mut wgpu::CommandEncoder, &GpuTimers),
) -> [f64; N] {
    let timers = GpuTimers::new(gpu).expect("the device has time stamps");
    let samples: Vec<Vec<f64>> = (0..SAMPLES)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encode(&mut encoder, &timers);
            timers.resolve(&mut encoder, 2 * N as u32);
            gpu.queue.submit(Some(encoder.finish()));
            timers.read_pass_ms(gpu, N).expect("the device works")
        })
        .collect();
    std::array::from_fn(|pass| {
        let mut times: Vec<f64> = samples.iter().map(|sample| sample[pass]).collect();
        times.sort_by(f64::total_cmp);
        times[SAMPLES / 2]
    })
}

/// Milliseconds on the clock until all that `submit` submits is done.
#[expect(clippy::disallowed_methods, reason = "a benchmark measures time")]
fn on_the_clock(gpu: &GpuContext, submit: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    submit();
    gpu.wait_idle().expect("the device works");
    1000.0 * start.elapsed().as_secs_f64()
}

const LINES: FieldLines = FieldLines {
    radial: 0.6,
    vertical: 1.0,
    around: 0.4,
};

const FLOW: HotFlow = HotFlow {
    density: 2e7,
    heat: 90.0,
    height: 0.6,
    magnetism: 0.1,
    infall: 0.3,
    lines: LINES,
};

fn afar(theta: f64, width: f64, time: f64) -> Eye {
    Eye::Afar {
        theta,
        phi: 0.0,
        width,
        time,
        roll: 0.0,
    }
}

fn radio(gpu: &GpuContext, size: [u32; 2]) {
    println!("Radio pictures, {} by {}:", size[0], size[1]);
    let flow = Shape::HotFlow(FLOW);
    let jet = Shape::Jet(Jet {
        density: 3e3,
        heat: 30.0,
        field: 8.0,
        opening: 2.0,
        thickness: 0.3,
        speed: 3.0,
        still: 5.0,
    });
    let blob = Blob {
        radius: 8.0,
        phase: 1.0,
        size: 1.2,
        density: 3e7,
        heat: 100.0,
        shear: 0.5,
    };
    for (name, shape, blobs) in [
        ("hot flow", flow, &[][..]),
        ("hot flow with a blob", flow, &[blob][..]),
        ("jet", jet, &[][..]),
    ] {
        for (polarised, faraday) in [(false, false), (true, false), (true, true)] {
            let kind = Kind {
                gas: match shape {
                    Shape::Jet(_) => GasKind::Jet,
                    _ => GasKind::HotFlow,
                },
                polarised,
                faraday,
                blobs: !blobs.is_empty(),
                frozen: false,
                fine: false,
            };
            let mut tracer =
                GasTracer::new(gpu, size[0], size[1], kind).expect("the device can do it");
            for fineness in [0.5, 1.0] {
                let view = GasView {
                    kerr: Kerr { spin: 0.9 },
                    eye: afar(1.0, 24.0, 0.0),
                    gas: Source::Formula(shape),
                    blobs,
                    radio: Radio {
                        suns: 4.3e6,
                        frequency: 2.3e11,
                        faraday,
                    },
                    reach: 50.0,
                    fineness,
                };
                let [milliseconds] = time(gpu, |encoder, timers| {
                    tracer
                        .encode(gpu, encoder, &view, [Some(timers.compute_writes(0)), None])
                        .expect("the gas is of that kind");
                });
                println!(
                    "  {name}, polarised {polarised}, faraday {faraday}, steps {fineness}: {milliseconds:.2} ms"
                );
            }
        }
    }
}

/// What the studio shows of M87*: a picture with fine rings, blurred and with streaks.
fn telescope(gpu: &GpuContext, side: u32) {
    let kind = Kind {
        gas: GasKind::HotFlow,
        polarised: true,
        faraday: true,
        blobs: false,
        frozen: false,
        fine: true,
    };
    let mut tracer = GasTracer::new(gpu, side, side, kind).expect("the device can do it");
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut screen = RadioScreen::new(gpu, format);
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = target.create_view(&wgpu::TextureViewDescriptor::default());
    let view = GasView {
        kerr: Kerr { spin: 0.9 },
        eye: afar(2.85, 26.0, 0.0),
        gas: Source::Formula(Shape::HotFlow(FLOW)),
        blobs: &[],
        radio: Radio {
            suns: 6.5e9,
            frequency: 2.3e11,
            faraday: true,
        },
        reach: 50.0,
        fineness: 1.0,
    };
    let [rays, fine] = time(gpu, |encoder, timers| {
        let writes = [0, 1].map(|pass| Some(timers.compute_writes(pass)));
        tracer
            .encode(gpu, encoder, &view, writes)
            .expect("the gas is of that kind");
    });
    let drawing = Drawing {
        size: [side; 2],
        at: [0; 2],
        screen: [side; 2],
        clear: true,
        white: 1e-3,
        power: 0.7,
        beam: f64::from(side) / 7.0,
        lines: Lines::Streaks,
        apart: f64::from(side) / 26.0,
        longest: 1e-4,
    };
    let mut blur: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            on_the_clock(gpu, || {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                screen.encode(gpu, &mut encoder, tracer.light(), &target, &drawing);
                gpu.queue.submit(Some(encoder.finish()));
            })
        })
        .collect();
    blur.sort_by(f64::total_cmp);
    let blur = blur[SAMPLES / 2];
    println!(
        "Hot flow with thin rings, {side} by {side}: rays {rays:.2} ms, more rays {fine:.2} ms, \
         beam and streaks {blur:.2} ms on the clock"
    );
}

/// The light of a spot through its orbits, 72 small pictures.
fn flare(gpu: &GpuContext) {
    let kind = Kind {
        gas: GasKind::HotFlow,
        polarised: true,
        faraday: false,
        blobs: true,
        frozen: false,
        fine: true,
    };
    let mut tracer = GasTracer::new(gpu, 80, 80, kind).expect("the device can do it");
    let blob = Blob {
        radius: 9.0,
        phase: 0.0,
        size: 1.2,
        density: 3e7,
        heat: 100.0,
        shear: 0.0,
    };
    let all = on_the_clock(gpu, || {
        for part in 0..6 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for moment in 0..12 {
                let time = f64::from(12 * part + moment) * 4.0;
                let view = GasView {
                    kerr: Kerr { spin: 0.0 },
                    eye: afar(2.64, 30.0, time),
                    gas: Source::Formula(Shape::HotFlow(HotFlow {
                        density: 1.0,
                        ..FLOW
                    })),
                    blobs: &[blob],
                    radio: Radio {
                        suns: 4.3e6,
                        frequency: 1.4e14,
                        faraday: false,
                    },
                    reach: 50.0,
                    fineness: 1.0,
                };
                tracer
                    .encode(gpu, &mut encoder, &view, [None, None])
                    .expect("the gas is of that kind");
            }
            gpu.queue.submit(Some(encoder.finish()));
        }
    });
    println!("Curves of a flare, 72 pictures of 80 by 80: {all:.0} ms on the clock");
}

fn passes(timers: &GpuTimers) -> Writes<'_> {
    Writes {
        rays: Some(timers.compute_writes(0)),
        refine: Some(timers.compute_writes(1)),
        stars: Some(timers.compute_writes(2)),
        compose: None,
    }
}

fn show(name: &str, [rays, fine, stars]: [f64; 3]) {
    let all = rays + fine + stars;
    println!(
        "  {name}: {all:.2} ms (rays {rays:.2}, more rays on edges {fine:.2}, stars {stars:.2})"
    );
}

const SKY: SkyLook = SkyLook {
    turn: DMat3::IDENTITY,
    stars: 1e-4,
    milky_way: 6e-4,
};

fn eyes(gpu: &GpuContext, size: [u32; 2]) {
    println!("Pictures for eyes, {} by {}:", size[0], size[1]);
    let stars = Stars::new(gpu, &Star::made_up(50_000, 1));
    let mut tracer =
        VisibleTracer::new(gpu, size, stars, Colours::Eye).expect("the device can do it");
    let disk = |roughness| {
        Some(SoftDisk {
            height: 0.03,
            outer: 18.0,
            depth: 5.0,
            kelvin: 6500.0,
            roughness,
        })
    };
    for (name, radius, motion, field, disk) in [
        ("stars alone", 40.0, Motion::AtRest, 0.8, None),
        ("smooth disk from 36", 36.0, Motion::AtRest, 0.8, disk(0.0)),
        (
            "disk with clouds from 36",
            36.0,
            Motion::AtRest,
            0.8,
            disk(0.6),
        ),
        (
            "disk with clouds from 12",
            12.0,
            Motion::Falling,
            0.8,
            disk(0.6),
        ),
        (
            "falling at 6, stars alone",
            6.0,
            Motion::Falling,
            1.66,
            None,
        ),
        ("falling at the horizon", 1.436, Motion::Falling, 1.66, None),
        ("  with a disk", 1.436, Motion::Falling, 1.66, disk(0.6)),
    ] {
        let kerr = Kerr { spin: 0.9 };
        let place = Place::new(0.0, radius, 1.43, 0.0);
        let observer = Observer::new(kerr, place, motion).expect("it is possible to be there");
        let view = VisibleView {
            kerr,
            eye: Eye::Near { observer, field },
            disk,
            white: 4500.0,
            sky: Some(SKY),
            fineness: 1.0,
        };
        let times = time(gpu, |encoder, timers| {
            tracer.encode(gpu, encoder, &view, passes(timers));
        });
        show(name, times);
    }
}

fn two_holes(gpu: &GpuContext, size: [u32; 2]) {
    println!("Two holes, {} by {}:", size[0], size[1]);
    let merger = Merger::new(&Start {
        ratio: 0.7,
        spins: [0.6 * DVec3::Z; 2],
        apart: 13.0,
    })
    .expect("the start is fine");
    let stars = Stars::new(gpu, &Star::made_up(50_000, 1));
    let mut tracer =
        PairTracer::new(gpu, size, &merger, stars, Colours::Eye).expect("the device can do it");
    let place = 34.0 * DVec3::new(0.97, 0.0, 0.24).normalize();
    for (name, time_, disks) in [
        ("13 apart, stars alone", 0.0, false),
        ("13 apart, with disks", 0.0, true),
        ("at the merger", merger.time, false),
        ("one hole, 100 later", merger.time + 100.0, false),
    ] {
        let view = PairView {
            eye: Watcher::at_rest(&merger.holes(time_), time_, place).expect("it is far away"),
            field: 0.8,
            disks: disks.then_some(SmallDisks {
                kelvin: 5000.0,
                roughness: 0.6,
            }),
            white: 4500.0,
            sky: Some(SKY),
            fineness: 1.0,
        };
        let times = time(gpu, |encoder, timers| {
            tracer.encode(gpu, encoder, &view, passes(timers));
        });
        show(name, times);
    }
}

fn main() {
    let software = std::env::args().any(|arg| arg == "--software");
    let gpu = GpuContext::new_headless(software).expect("there is a Vulkan device");
    println!("{}", gpu.adapter_info.name);
    let size = if software { [480, 270] } else { [1920, 1080] };
    let parts: Vec<String> = std::env::args()
        .skip(1)
        .filter(|arg| arg != "--software")
        .collect();
    let wanted = |part: &str| parts.is_empty() || parts.iter().any(|arg| arg == part);
    if wanted("radio") {
        radio(&gpu, size);
        telescope(&gpu, size[1]);
        flare(&gpu);
    }
    if wanted("eyes") {
        eyes(&gpu, size);
    }
    if wanted("pair") {
        two_holes(&gpu, size);
    }
}
