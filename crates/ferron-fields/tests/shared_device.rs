//! Running on a device that another program created.

use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Atoms, Beam, Cage, Change, D2, D3, Deep, DeepSettings, Dim, FieldError, Floor, Grain, Heat,
    HeatSettings, Late, Map, Matter, Maxwell, MaxwellSettings, MaxwellSource, Paraxial,
    ParaxialSettings, Pole, Rich, Shallow, ShallowSettings, Shape, Signal, Slant, Sound,
    SoundSettings, SoundSource, Substance,
};
use ferron_gpu::{GpuContext, GpuError, block_on, read_buffer};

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
        name: &str,
        limits: wgpu::Limits,
        run: impl Fn(&GpuContext) -> Result<Vec<f32>, FieldError>,
    ) {
        let own = run(&self.own).expect("our own device is enough");
        let host = run(&self.device(limits)).expect("the published limits are enough");
        assert!(own == host, "{name}: the device matters");
        assert!(own.iter().any(|value| *value != 0.0) && own.iter().all(|value| value.is_finite()));
        let small = self.device(wgpu::Limits::downlevel_defaults());
        let result = run(&small);
        assert!(
            matches!(result, Err(FieldError::Gpu(GpuError::Unsupported(_)))),
            "{name}: {result:?}"
        );
    }
}

fn encoded(
    gpu: &GpuContext,
    len: usize,
    record: impl FnOnce(&mut wgpu::CommandEncoder) -> wgpu::Buffer,
) -> Result<Vec<f32>, FieldError> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let buffer = record(&mut encoder);
    gpu.queue.submit(Some(encoder.finish()));
    Ok(read_buffer(gpu, &buffer, len)?)
}

/// Some glass and some metal in the way.
fn things<D: Dim>(size: D::PerAxis<u32>) -> Map<D> {
    let mut map = Map::new(size, 1.0);
    map.fill(
        1,
        &Shape::Ball {
            centre: D::vec(|_| 14.0),
            radius: 5.0,
        },
    );
    map
}

fn beam<D: Dim>() -> Beam<D> {
    Beam {
        at: D::vec(|_| 9.0),
        towards: D::vec(|axis| if axis == 0 { 1.0 } else { 0.2 }),
        width: 6.0,
        focus: None,
        amplitude: 1.0,
        signal: Signal::tone(0.1),
    }
}

fn sound_and_light<D: Dim>(host: &Host, size: D::PerAxis<u32>) {
    let map = things::<D>(size);
    let count = map.cells().len();
    let mut settings = SoundSettings::<D>::air(1.0);
    settings.layer.depth = 6;
    let limits = Sound::<D>::required_limits(size);
    host.check("sound", limits, |gpu| {
        let mut sound = Sound::new(gpu, settings.clone(), map.clone())?;
        sound.set_sources(gpu, &[SoundSource::Beam(beam())]);
        sound.set_microphones(gpu, &[D::vec(|_| 5.0)], 64);
        sound.set_average(gpu, Some(0.1));
        encoded(gpu, count, |encoder| {
            sound.encode(gpu, encoder, 30);
            sound.encode_totals(encoder);
            sound.values().clone()
        })
    });
    let metal = Matter::Clear {
        permittivity: 1.0,
        conductivity: 0.0,
        poles: vec![Pole::Drude {
            plasma: 0.15,
            friction: 0.01,
        }],
    };
    let mut settings = MaxwellSettings::<D>::new(vec![Matter::empty(), metal], 1.0);
    settings.layer.depth = 6;
    let limits = Maxwell::required_limits(&settings, size);
    host.check("light", limits, |gpu| {
        let mut light = Maxwell::new(gpu, settings.clone(), map.clone())?;
        let source = MaxwellSource::Beam {
            beam: beam(),
            electric: Vec3::Z,
        };
        light.set_sources(gpu, &[source]);
        light.set_antennas(gpu, &[D::vec(|_| 5.0)], 2, 64);
        light.set_average(gpu, Some(10.0));
        encoded(gpu, count, |encoder| {
            light.encode(gpu, encoder, 30);
            light.encode_totals(encoder);
            light.average().clone()
        })
    });
    let mut settings = HeatSettings::<D>::new(vec![Substance::STEEL, Substance::COPPER], 1e5);
    settings.temperature = 1.0;
    let limits = Heat::<D>::required_limits(size);
    host.check("heat", limits, |gpu| {
        let mut heat = Heat::new(gpu, settings.clone(), map.clone())?;
        heat.warm(D::vec(|_| 8.0), 4.0, 10.0);
        encoded(gpu, count, |encoder| {
            heat.encode(gpu, encoder, 3);
            heat.encode_totals(encoder);
            heat.values().clone()
        })
    });
}

#[test]
fn sound_light_and_heat_run_with_only_the_published_limits() {
    let host = Host::new();
    sound_and_light::<D2>(&host, [48, 32]);
    sound_and_light::<D3>(&host, [30, 26, 28]);
}

#[test]
fn water_runs_with_only_the_published_limits() {
    let host = Host::new();
    let size = [64, 32];
    host.check("shallow water", Shallow::required_limits(size), |gpu| {
        let floor = Floor::sea(size, 1.0, |at| 0.1 * at.x - 4.0);
        let settings = ShallowSettings::new(&floor, 5.0);
        let mut water = Shallow::new(gpu, settings, floor, |_| 0.0)?;
        water.splash(Vec2::new(12.0, 14.0), 5.0, 1.0);
        encoded(gpu, 64 * 32, |encoder| {
            water.encode(gpu, encoder, 40);
            water.encode_totals(encoder);
            water.values().clone()
        })
    });
    host.check("deep water", Deep::required_limits(size), |gpu| {
        let mut water = Deep::new(gpu, DeepSettings::new(size, 0.1))?;
        water.drop(Vec2::new(3.0, 1.0), 0.3, 0.1);
        encoded(gpu, 64 * 32, |encoder| {
            water.encode(gpu, encoder, 40);
            water.levels().clone()
        })
    });
}

/// Matter that can do everything at once.
fn everything() -> Rich {
    let slant = Slant {
        strengths: [0.3, 0.1, 0.2],
        frequency: 0.2,
        friction: 0.0,
    };
    Rich {
        poles: vec![Pole::Lorentz {
            strength: 0.2,
            frequency: 0.2,
            friction: 0.01,
        }],
        magnetic: vec![Pole::Drude {
            plasma: 0.05,
            friction: 0.0,
        }],
        atoms: Some(Atoms {
            frequency: 0.1,
            width: 0.05,
            strength: 0.02,
            energy: 1.0,
            density: 1e3,
            pump: 0.01,
            stays: [1.0, 100.0, 1.0],
            two: false,
            seed: 1,
        }),
        square: [0.01; 3],
        kerr: 0.01,
        late: Some(Late {
            strength: 0.01,
            frequency: 0.02,
            friction: 0.02,
        }),
        changes: vec![Change::jump(0.2, 3.0, 2.0)],
        grain: Grain::Along {
            first: Vec3::new(1.0, 0.4, 0.0),
            third: Vec3::Z,
        },
        electric: vec![slant],
        permeable: vec![slant],
        ..Rich::glass(1.3)
    }
}

fn rich_light<D: Dim>(host: &Host, size: D::PerAxis<u32>) {
    let map = things::<D>(size);
    let count = map.cells().len();
    let matter = vec![Matter::empty(), everything().into()];
    let mut settings = MaxwellSettings::<D>::new(matter, 1.0);
    settings.layer.depth = 6;
    let limits = Maxwell::required_limits(&settings, size);
    for what in ["field", "tones", "forces", "totals", "levels"] {
        host.check(what, limits.clone(), |gpu| {
            let mut light = Maxwell::new(gpu, settings.clone(), map.clone())?;
            let source = MaxwellSource::Beam {
                beam: beam(),
                electric: Vec3::Z,
            };
            light.set_sources(gpu, &[source]);
            light.set_tones(gpu, &[0.1], 10.0)?;
            let cage = Cage {
                lower: D::vec(|_| 7.0),
                upper: D::vec(|_| 21.0),
            };
            light.set_cages(gpu, &[cage], 16);
            let len = match what {
                "forces" => 4 * 16,
                "totals" | "levels" => 4,
                _ => count,
            };
            encoded(gpu, len, |encoder| {
                light.encode(gpu, encoder, 30);
                light.encode_totals(encoder);
                light.encode_atoms(encoder);
                let from = match what {
                    "tones" => light.tones(),
                    "forces" => light.forces(),
                    "totals" => light.totals(),
                    "levels" => light.atoms(),
                    _ => light.values(),
                };
                from.clone()
            })
        });
    }
}

#[test]
fn matter_that_does_more_runs_with_only_the_published_limits() {
    let host = Host::new();
    rich_light::<D2>(&host, [48, 32]);
    rich_light::<D3>(&host, [30, 26, 28]);
}

#[test]
fn whole_beams_run_with_only_the_published_limits() {
    let host = Host::new();
    let size = [64, 32];
    host.check("beam", Paraxial::required_limits(size), |gpu| {
        let settings = ParaxialSettings {
            bend: -0.1,
            ..ParaxialSettings::new(size, 0.5, 1.0)
        };
        let mut light = Paraxial::new(gpu, settings)?;
        let values: Vec<[f32; 2]> = (0..64 * 32)
            .map(|i| [if i % 64 < 32 { 1.0 } else { 0.5 }, 0.0])
            .collect();
        let mut sent = Ok(());
        let end = encoded(gpu, 2 * 64 * 32, |encoder| {
            sent = light.encode_values(gpu, encoder, &values);
            light.encode(gpu, encoder, 20);
            light.encode_totals(gpu, encoder);
            light.values().clone()
        });
        sent.and(end)
    });
}
