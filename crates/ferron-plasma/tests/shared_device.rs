//! Running on a device that another program created.

use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};
use ferron_plasma::known::Torus;
use ferron_plasma::{
    Arrows, CellWriter, Edge, Hole, Look, Plasma, PlasmaError, Poke, Quantity, Settings, Start,
    State,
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

    /// Do the same on a device with the published limits, on our own and on one with too little.
    fn check(&self, name: &str, settings: Settings, begin: &Start<'_>) {
        let own = everything(&self.own, settings, begin).expect("our own device is enough");
        let limits = Plasma::required_limits(&settings);
        let host = everything(&self.device(limits), settings, begin);
        let host = host.expect("the published limits are enough");
        assert!(own == host, "{name}: the device matters");
        assert!(own.iter().any(|value| *value != 0.0) && own.iter().all(|value| value.is_finite()));
        let small = self.device(wgpu::Limits::downlevel_defaults());
        let result = everything(&small, settings, begin);
        assert!(
            matches!(result, Err(PlasmaError::Gpu(GpuError::Unsupported(_)))),
            "{name}: {result:?}"
        );
    }
}

/// All that gas can do, and what comes out.
fn everything(
    gpu: &GpuContext,
    settings: Settings,
    begin: &Start<'_>,
) -> Result<Vec<f32>, PlasmaError> {
    let mut plasma = Plasma::new(gpu, settings, begin)?;
    let len: u32 = plasma.cells().iter().product();
    let around = matches!(settings.world, ferron_plasma::World::Hole(_));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    if around {
        plasma.watch(gpu, 2.0, 1);
    }
    plasma.encode(gpu, &mut encoder, 5);
    let poke = Poke {
        at: [9.0, 0.5, 0.5],
        radius: 1.0,
        push: [0.1; 3],
        ring: [0.0, 0.0, 0.1],
        ..Poke::default()
    };
    plasma.poke(gpu, &mut encoder, poke);
    plasma.encode(gpu, &mut encoder, 5);
    plasma.encode_totals(gpu, &mut encoder);
    let look = Look {
        quantity: Quantity::Beta,
        arrows: Arrows::Field,
    };
    let picture = plasma.encode_look(gpu, &mut encoder, look).clone();
    let target = gpu.storage_buffer("cells", len * 8);
    if around {
        CellWriter::new(gpu, &plasma, &target).encode(gpu, &mut encoder, &mut plasma, 0);
    }
    gpu.queue.submit(Some(encoder.finish()));
    let mut found: Vec<f32> = read_buffer(gpu, &picture, len as usize * 4)?;
    found.extend(read_buffer::<f32>(gpu, &target, len as usize * 8)?);
    let totals = plasma.read_totals(gpu)?;
    found.extend([totals.mass as f32, totals.energy as f32]);
    found.extend(plasma.read_falls(gpu)?.iter().map(|fall| fall.mass as f32));
    Ok(found)
}

#[test]
fn everything_runs_on_a_foreign_device() {
    let host = Host::new();
    let wind = |[x, y, z]: [f64; 3]| State {
        density: 1.0 + 0.2 * libm::sin(x) * libm::cos(y + z),
        pressure: 1.0,
        speed: [0.5, 0.2 * libm::sin(x), 0.1],
        ..State::default()
    };
    let begin = Start::new(&wind).field([0.3, 0.2, 0.1]);
    for cells in [[24, 16, 1], [12, 10, 8]] {
        host.check("slow gas", Settings::slow(cells, 0.5), &begin);
        host.check("fast gas", Settings::fast(cells, 0.5), &begin);
    }
    let ring = |[r, theta, _]: [f64; 3]| Torus::COMPARED.at(r, theta).unwrap_or_default();
    let loops = |[r, theta, phi]: [f64; 3]| [0.0, 0.0, ring([r, theta, phi]).density];
    let begin = Start::new(&ring).potential(&loops);
    for cells in [[32, 24, 1], [24, 16, 16]] {
        let hole = Hole {
            cells,
            spin: 0.9375,
            inner: 1.2,
            outer: 30.0,
            squeeze: 0.3,
            beyond: Edge::Open,
        };
        host.check("a hole", Settings::hole(hole), &begin);
    }
}
