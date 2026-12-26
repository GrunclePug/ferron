//! Running on a device that another program created.
#![cfg(feature = "gpu")]

use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};
use ferron_quantum::{
    Complex, Magnet, Photon, PhotonSettings, Plate, Tube, Wave, WaveError, WaveSettings,
};

struct Host {
    own: GpuContext,
}

impl Host {
    fn new() -> Self {
        let own = GpuContext::new_headless(true).expect("lavapipe is installed");
        Self { own }
    }

    /// A device of another program with nothing but these limits.
    fn device(&self, limits: wgpu::Limits) -> GpuContext {
        let own = &self.own;
        let (device, queue) = block_on(own.adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .expect("lavapipe meets the limits");
        assert!(device.features().is_empty());
        GpuContext::from_wgpu(own.instance.clone(), own.adapter.clone(), device, queue)
    }

    /// Do the same on a device with these limits, on our own and on one that has too little.
    fn check(
        &self,
        limits: wgpu::Limits,
        run: impl Fn(&GpuContext) -> Result<Vec<f32>, WaveError>,
    ) {
        let own = run(&self.own).expect("our own device is enough");
        let host = run(&self.device(limits)).expect("the published limits are enough");
        assert!(own == host, "the device matters");
        assert!(own.iter().any(|value| *value != 0.0) && own.iter().all(|value| value.is_finite()));
        let small = self.device(wgpu::Limits::downlevel_defaults());
        let result = run(&small);
        assert!(
            matches!(result, Err(WaveError::Gpu(GpuError::Unsupported(_)))),
            "{result:?}"
        );
    }
}

#[test]
fn waves_run_with_only_the_published_limits() {
    let host = Host::new();
    for size in [[64, 128, 1], [32, 16, 32]] {
        let mut settings = WaveSettings::new(size, 0.5);
        settings.time_step = 0.05;
        settings.margins = [[2.0; 2]; 3];
        settings.magnet = Magnet {
            tubes: vec![Tube {
                at: [0.0, 1.0],
                radius: 1.0,
                flux: 0.5,
            }],
            ..Magnet::default()
        };
        let potential = settings.sample(|[x, _, _]| 0.02 * x * x);
        let field = settings.sample(|[x, y, z]| {
            let value = Complex::turned(libm::exp(-0.1 * (x * x + y * y + z * z)), x);
            [value.re as f32, value.im as f32]
        });
        host.check(Wave::required_limits(&settings), |gpu| {
            let mut wave = Wave::new(gpu, settings.clone(), &field, &potential)?;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            wave.encode(gpu, &mut encoder, 10);
            wave.encode_totals(gpu, &mut encoder);
            gpu.queue.submit(Some(encoder.finish()));
            let field = wave.read_field(gpu)?;
            Ok(field.into_iter().flatten().collect())
        });
    }
}

#[test]
fn photons_run_with_only_the_published_limits() {
    let host = Host::new();
    for (size, length) in [
        ([64, 128, 1], Some(3.0)),
        ([32, 32, 64], Some(2.0)),
        ([32, 64, 32], None),
    ] {
        let mut settings = PhotonSettings::new(size, 0.25);
        settings.length = length;
        settings.overlap = 0.5;
        let hole = settings.plate(|[y, z]| {
            let open = f64::from(u8::from(y * y + z * z < 9.0));
            [Complex::from(open), Complex::from(0.5 * open)]
        });
        let plate = Plate::new(settings.clone(), &hole).expect("it makes sense");
        host.check(Photon::required_limits(&settings), |gpu| {
            let mut photon = Photon::new(gpu, &plate)?;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            photon.encode(gpu, &mut encoder, 3.0);
            gpu.queue.submit(Some(encoder.finish()));
            let cells = settings.size.iter().product::<u32>() as usize;
            Ok(read_buffer(gpu, photon.light(), 4 * cells)?)
        });
    }
}
