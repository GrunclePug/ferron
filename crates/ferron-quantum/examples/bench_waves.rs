//! How long steps of matter waves, and pictures of a photon's wave, take on the GPU.
//! `make quantum-bench` runs it. `--software` measures lavapipe instead of the graphics card.

use ferron_gpu::{GpuContext, GpuTimers};
use ferron_quantum::{
    Complex, Magnet, Photon, PhotonSettings, Plate, Splitting, Tube, Wave, WaveSettings,
};

fn main() {
    let software = std::env::args().any(|word| word == "--software");
    let gpu = GpuContext::new_headless(software).expect("there is a GPU");
    println!(
        "{} ({})",
        gpu.adapter_info.name, gpu.adapter_info.driver_info
    );
    let sizes: [([u32; 3], u32); 4] = if software {
        [
            ([256, 256, 1], 8),
            ([512, 512, 1], 4),
            ([32, 32, 32], 8),
            ([64, 64, 64], 4),
        ]
    } else {
        [
            ([1024, 1024, 1], 64),
            ([2048, 2048, 1], 32),
            ([128, 128, 128], 32),
            ([256, 256, 256], 8),
        ]
    };
    println!("\nOne step of a matter wave, in milliseconds on the GPU:\n");
    println!("| Cells | Strang | Strang, magnet | Yoshida | Chin | Blanes and Moan |");
    println!("|---|--:|--:|--:|--:|--:|");
    for (size, steps) in sizes {
        print!("| {} |", name(size));
        let start = Start::new(size);
        for (splitting, magnet) in [
            (Splitting::Strang, false),
            (Splitting::Strang, true),
            (Splitting::Yoshida, false),
            (Splitting::Chin, false),
            (Splitting::BlanesMoan, false),
        ] {
            let mut wave = start.wave(&gpu, splitting, magnet);
            let taken = fastest(&gpu, |encoder| wave.encode(&gpu, encoder, steps));
            print!(" {:.3} |", taken / f64::from(steps));
        }
        println!();
    }
    println!("\nThe wave of a photon at another time, in milliseconds on the GPU:\n");
    println!("| Cells | One picture |");
    println!("|---|--:|");
    for (size, _) in sizes {
        let taken = photon(&gpu, size);
        println!("| {} | {taken:.2} |", name(size));
    }
}

fn name(size: [u32; 3]) -> String {
    let long: Vec<String> = size
        .iter()
        .filter(|n| **n > 1)
        .map(u32::to_string)
        .collect();
    long.join(" x ")
}

/// Milliseconds on the GPU for what `record` records: the fastest of a few times. Other programs on
/// the same card can only make it slower.
fn fastest(gpu: &GpuContext, mut record: impl FnMut(&mut wgpu::CommandEncoder)) -> f64 {
    let timers = GpuTimers::new(gpu).expect("the GPU has timers");
    (0..25)
        .map(|_| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            // An empty pass before and one after, so that it doesn't matter how many are between.
            for [from, to] in [[Some(0), None], [None, Some(1)]] {
                if to.is_some() {
                    record(&mut encoder);
                }
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("timer"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        beginning_of_pass_write_index: from,
                        end_of_pass_write_index: to,
                        ..timers.compute_writes(0)
                    }),
                });
            }
            timers.resolve(&mut encoder, 2);
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle().expect("the GPU finishes");
            timers.read_pass_ms(gpu, 1).expect("the GPU has timers")[0]
        })
        .fold(f64::INFINITY, f64::min)
}

/// A packet in a bowl.
struct Start {
    settings: WaveSettings,
    field: Vec<[f32; 2]>,
    potential: Vec<f64>,
}

impl Start {
    fn new(size: [u32; 3]) -> Self {
        let settings = WaveSettings::new(size, 20.0 / f64::from(size[0]));
        let far = |[x, y, z]: [f64; 3]| (x - 1.0) * (x - 1.0) + y * y + z * z;
        Self {
            field: settings.sample(|at| {
                let amplitude = Complex::turned(libm::exp(-0.25 * far(at)), 2.0 * at[1]);
                [amplitude.re as f32, amplitude.im as f32]
            }),
            potential: settings.sample(|[x, y, z]| 0.5 * (x * x + y * y + z * z)),
            settings,
        }
    }

    fn wave(&self, gpu: &GpuContext, splitting: Splitting, magnet: bool) -> Wave {
        let mut settings = self.settings.clone();
        settings.splitting = splitting;
        if magnet {
            settings.magnet = Magnet {
                field: [0.0, 0.0, 1.0],
                tubes: vec![Tube {
                    at: [0.0; 2],
                    radius: 1.0,
                    flux: 0.5,
                }],
                ..Magnet::default()
            };
        }
        Wave::new(gpu, settings, &self.field, &self.potential).expect("the device is large enough")
    }
}

fn photon(gpu: &GpuContext, size: [u32; 3]) -> f64 {
    let settings = PhotonSettings::new(size, 0.25);
    let parts = settings.plate(|[y, z]| {
        [-3.0, 3.0].map(|at| {
            let inside = (y - at).abs() < 1.0 && z.abs() < 4.0;
            Complex::from(f64::from(u8::from(inside)))
        })
    });
    let plate = Plate::new(settings, &parts).expect("it makes sense");
    let mut photon = Photon::new(gpu, &plate).expect("the device is large enough");
    let mut time = 0.0;
    fastest(gpu, |encoder| {
        time += 0.1;
        photon.encode(gpu, encoder, time);
    })
}
