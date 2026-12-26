//! How long pictures of gas around a black hole take. `make hole-bench` runs it.
//! `--software` measures lavapipe instead of the graphics card, at a sixteenth of the pixels.

use ferron_blackhole::gas::{Blob, FieldLines, HotFlow, Jet, Radio, Shape};
use ferron_blackhole::gas_tracer::{Eye, GasKind, GasTracer, GasView, Kind, Source};
use ferron_blackhole::rays::Kerr;
use ferron_gpu::{GpuContext, GpuTimers, wgpu};

const SAMPLES: usize = 9;

/// Median milliseconds that the graphics card says one pass takes.
fn time(
    gpu: &GpuContext,
    mut encode: impl FnMut(&mut wgpu::CommandEncoder, Option<wgpu::ComputePassTimestampWrites<'_>>),
) -> f64 {
    let timers = GpuTimers::new(gpu).expect("the device has time stamps");
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encode(&mut encoder, Some(timers.compute_writes(0)));
            timers.resolve(&mut encoder, 2);
            gpu.queue.submit(Some(encoder.finish()));
            timers.read_pass_ms(gpu, 1).expect("the device works")[0]
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

fn main() {
    let software = std::env::args().any(|arg| arg == "--software");
    let gpu = GpuContext::new_headless(software).expect("there is a Vulkan device");
    println!("{}", gpu.adapter_info.name);
    let size = if software { [480, 270] } else { [1920, 1080] };
    println!("Radio pictures, {} by {}:", size[0], size[1]);
    let flow = Shape::HotFlow(HotFlow {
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
    });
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
                GasTracer::new(&gpu, size[0], size[1], kind).expect("the device can do it");
            for fineness in [0.5, 1.0] {
                let view = GasView {
                    kerr: Kerr { spin: 0.9 },
                    eye: Eye::Afar {
                        theta: 1.0,
                        phi: 0.0,
                        width: 24.0,
                        time: 0.0,
                        roll: 0.0,
                    },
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
                let milliseconds = time(&gpu, |encoder, writes| {
                    tracer
                        .encode(&gpu, encoder, &view, [writes, None])
                        .expect("the gas is of that kind");
                });
                println!(
                    "  {name}, polarised {polarised}, faraday {faraday}, steps {fineness}: {milliseconds:.2} ms"
                );
            }
        }
    }
}
