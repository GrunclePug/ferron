//! The wave of a photon in all cells of a grid, on the GPU.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, Lines};
use wgpu::util::DeviceExt as _;

use super::{PhotonSettings, Plate, SOFT};
use crate::wave::WaveError;
use crate::wave::gpu::Along;

/// `Settings` in `photon.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Uniform {
    spacing: f32,
    before: f32,
    time: f32,
    length: f32,
    reach: f32,
    soft: f32,
    _pad: [f32; 2],
}

const _: () = assert!(size_of::<Uniform>() == 32);

/// The wave of one photon around a plate, at any time.
pub struct Photon {
    settings: PhotonSettings,
    uniform: Uniform,
    buffers: Buffers,
    passes: Vec<Pass>,
    /// Whether there is something to do even if the time stays.
    changed: bool,
}

struct Buffers {
    uniform: wgpu::Buffer,
    plate: wgpu::Buffer,
    light: wgpu::Buffer,
}

struct Pass {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups: [u32; 2],
}

impl Photon {
    /// The limits that a device needs for these settings.
    pub fn required_limits(settings: &PhotonSettings) -> wgpu::Limits {
        let cells: u64 = settings.size.iter().map(|n| u64::from(*n)).product();
        // Two complex numbers for each cell.
        let most = 16 * cells;
        let base = wgpu::Limits::default();
        wgpu::Limits {
            max_buffer_size: base.max_buffer_size.max(most),
            max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(most),
            ..base
        }
    }

    /// The light around a plate.
    ///
    /// # Errors
    ///
    /// If the device doesn't meet [`Photon::required_limits`].
    pub fn new(gpu: &GpuContext, plate: &Plate) -> Result<Self, WaveError> {
        let settings = plate.settings().clone();
        gpu.require_limits(&Self::required_limits(&settings))?;
        let uniform = uniform(&settings);
        let cells = settings.size.iter().product::<u32>();
        let buffers = Buffers {
            uniform: gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("settings"),
                    contents: bytemuck::bytes_of(&uniform),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
            plate: gpu.storage_buffer("plate", 6 * settings.plate_cells() as u32),
            light: gpu.storage_buffer("light", 4 * cells),
        };
        let work = gpu.storage_buffer("work", 2 * cells);
        let steady = settings.length.is_none();
        let axes: Vec<usize> = (usize::from(steady)..3)
            .filter(|axis| settings.size[*axis] > 1)
            .collect();
        let mut passes = vec![];
        for layer in 0..3 {
            for (number, axis) in axes.iter().enumerate() {
                let along = Along::new(settings.size, *axis);
                let source = format!(
                    "{}const STEADY: bool = {steady};\nconst FIRST: bool = {};\n\
                     const LAST: bool = {};\nconst LAYER: u32 = {layer}u;\n{}{}",
                    along.wgsl(settings.size),
                    number == 0,
                    number + 1 == axes.len(),
                    along.lines.wgsl(0),
                    include_str!("../shaders/photon.wgsl")
                );
                let pipeline = gpu.compute_pipeline(&source, "add_up");
                let turns = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("turns"),
                        contents: bytemuck::cast_slice(&along.lines.turns()),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let bindings = [
                    (0, &turns),
                    (1, &buffers.uniform),
                    (2, &buffers.plate),
                    (3, &work),
                    (4, &buffers.light),
                ];
                passes.push(Pass {
                    group: gpu.bind_group(&pipeline, &bindings),
                    pipeline,
                    groups: along.groups,
                });
            }
        }
        let mut photon = Self {
            settings,
            uniform,
            buffers,
            passes,
            changed: true,
        };
        photon.write_plate(gpu, plate);
        Ok(photon)
    }

    fn write_plate(&mut self, gpu: &GpuContext, plate: &Plate) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.set_plate(gpu, &mut encoder, plate);
        gpu.queue.submit(Some(encoder.finish()));
    }

    /// Another plate, beam or mark from now on. The grid and whether the photon has a length have
    /// to stay as they are.
    ///
    /// # Panics
    ///
    /// If they don't.
    pub fn set_plate(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        plate: &Plate,
    ) {
        let settings = plate.settings();
        assert!(
            settings.size == self.settings.size
                && settings.length.is_some() == self.settings.length.is_some(),
            "the same grid"
        );
        self.settings = settings.clone();
        let time = self.uniform.time;
        self.uniform = Uniform {
            time,
            ..uniform(&self.settings)
        };
        self.changed = true;
        let [high, deep] = [self.settings.size[1], self.settings.size[2]];
        let [y, z] = [high, deep].map(|long| Lines { long, lines: 1 });
        let number = |lines: &Lines, place: u32| {
            lines.wave_in(place).rem_euclid(lines.long.cast_signed()) as usize
        };
        let mut waves = Vec::with_capacity(3 * plate.waves[0].len());
        for layer in &plate.waves {
            for b in 0..deep {
                for a in 0..high {
                    let cell = number(&z, b) * high as usize + number(&y, a);
                    let value = layer[cell];
                    waves.push([value.re as f32, value.im as f32]);
                }
            }
        }
        gpu.record_write(encoder, &self.buffers.plate, &waves);
    }

    /// The settings.
    pub fn settings(&self) -> &PhotonSettings {
        &self.settings
    }

    /// Record working out the light at a time, in periods since the middle of the photon was at the
    /// plate. For light of one colour only its phase changes with time, by `-2 pi` in each
    /// period, and that is not in here.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, time: f64) {
        let time = if self.settings.length.is_some() {
            time as f32
        } else {
            0.0
        };
        if !self.changed && time.to_bits() == self.uniform.time.to_bits() {
            return;
        }
        self.changed = false;
        self.uniform.time = time;
        gpu.record_write(encoder, &self.buffers.uniform, &[self.uniform]);
        let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("photon"),
            timestamp_writes: None,
        });
        for pass in &self.passes {
            compute.set_pipeline(&pass.pipeline);
            compute.set_bind_group(0, &pass.group, &[]);
            compute.dispatch_workgroups(pass.groups[0], pass.groups[1], 1);
        }
    }

    /// The amplitudes in all cells, as two `f32` each: first the light that comes together with what
    /// goes on behind the plate, and then the part behind it that has the other mark. The sum of
    /// both squares is the chance. In the middle of the beam that comes it is 1 at most.
    pub fn light(&self) -> &wgpu::Buffer {
        &self.buffers.light
    }
}

fn uniform(settings: &PhotonSettings) -> Uniform {
    Uniform {
        spacing: settings.spacing as f32,
        before: settings.before as f32,
        time: 0.0,
        length: settings.length.unwrap_or(0.0) as f32,
        reach: settings.reach() as f32,
        soft: SOFT as f32,
        _pad: [0.0; 2],
    }
}
