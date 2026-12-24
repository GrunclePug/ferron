//! Cloth, ropes and nets in the wind.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_fluids::air::{Air, Side};
use ferron_gpu::{GpuContext, GpuError, prelude};
use ferron_particles::{Particles, Springs};
use thiserror::Error;

use crate::steps::whole_steps;

/// Why cloth and air can't go on.
#[derive(Debug, Error)]
pub enum SailError {
    /// The steps don't fit together.
    #[error("a step of the air takes {air} s, which isn't a few steps of cloth of {cloth} s")]
    TimeStep {
        /// The time step of the air.
        air: f32,
        /// The time step of the springs.
        cloth: f32,
    },
    /// There is no place to push the air.
    #[error("`outside_push` has to be on in the settings of the air")]
    NoPush,
    /// A list of masses that doesn't fit the particles.
    #[error("there are {masses} masses for {particles} particles")]
    Masses {
        /// How many masses there are.
        masses: usize,
        /// How many particles there are.
        particles: u32,
    },
    /// The device can't do it.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// `Wind` in `sails.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Wind {
    cells: [u32; 4],
    rows: [u32; 4],
    wraps: [u32; 4],
    count: u32,
    length: f32,
    speed: f32,
    lightness: f32,
    force: f32,
    pad: [u32; 7],
}

const _: () = assert!(size_of::<Wind>() == 96);

/// The limits that this needs, apart from those of the cloth and the air.
pub fn sail_limits() -> wgpu::Limits {
    wgpu::Limits {
        max_storage_buffers_per_shader_stage: 7,
        max_compute_invocations_per_workgroup: 256,
        max_compute_workgroup_size_x: 256,
        ..wgpu::Limits::downlevel_defaults()
    }
}

/// Something made of [`Springs`] and the air around it, which push each other.
///
/// Air doesn't go through cloth, and sticks to it, as long as its particles are not farther apart
/// than about a cell of the air. Both get what the other one loses. Cloth can be as light as it
/// likes.
///
/// The cloth and the air share their coordinates. What the air does to it counts for both sides, so
/// a sheet that is one particle thick is right. In 2D, masses are for each unit of length across
/// the plane.
pub struct Sails<D: Dim> {
    wind: wgpu::Buffer,
    sums: wgpu::Buffer,
    /// `weigh` and `touch` for each particle, then `give` for each cell.
    stages: [(wgpu::ComputePipeline, wgpu::BindGroup); 3],
    settings: Wind,
    dim: std::marker::PhantomData<D>,
}

impl<D: Dim> Sails<D> {
    /// Put cloth in the air. `masses` are those of the [`Start`](ferron_particles::Start) that the
    /// particles were made from: one for each, or none if all are 1.
    pub fn new(
        gpu: &GpuContext,
        cloth: &Particles<Springs<D>>,
        masses: &[f32],
        air: &Air<D>,
    ) -> Result<Self, SailError> {
        gpu.require_limits(&sail_limits())?;
        let pushes = air.outside_push().ok_or(SailError::NoPush)?;
        let count = cloth.count();
        let lightness: Vec<f32> = match masses {
            [] => vec![1.0; count as usize],
            _ => masses.iter().map(|mass| 1.0 / mass).collect(),
        };
        if lightness.len() != count as usize {
            return Err(SailError::Masses {
                masses: masses.len(),
                particles: count,
            });
        }
        let light = gpu.storage_buffer("sail-lightness", count);
        gpu.queue
            .write_buffer(&light, 0, bytemuck::cast_slice(&lightness));
        let settings = Self::wind(cloth, air);
        let wind = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sail-wind"),
            size: size_of::<Wind>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue
            .write_buffer(&wind, 0, bytemuck::bytes_of(&settings));
        let cells: u32 = settings.cells.iter().product();
        let sums = gpu.storage_buffer("sail-sums", cells * (D::AXES as u32 + 1));
        let source = [prelude::<D>().as_str(), include_str!("shaders/sails.wgsl")].concat();
        let stages = [
            ("weigh", &[0, 1, 6, 7][..]),
            ("touch", &[0, 1, 2, 3, 4, 5, 6, 7]),
            ("give", &[0, 7, 8]),
        ]
        .map(|(entry, used)| {
            let pipeline = gpu.compute_pipeline(&source, entry);
            let buffer = |binding: u32| match binding {
                0 => &wind,
                1 => cloth.positions(),
                2 => cloth.velocities(),
                3 => cloth.labels(),
                4 => &light,
                5 => air.flow(),
                6 => air.solids(),
                7 => &sums,
                _ => pushes,
            };
            let entries: Vec<_> = used.iter().map(|b| (*b, buffer(*b))).collect();
            let group = gpu.bind_group(&pipeline, &entries);
            (pipeline, group)
        });
        Ok(Self {
            wind,
            sums,
            stages,
            settings,
            dim: std::marker::PhantomData,
        })
    }

    fn wind(cloth: &Particles<Springs<D>>, air: &Air<D>) -> Wind {
        let settings = air.settings();
        let wide = |of: &dyn Fn(usize) -> u32| {
            std::array::from_fn(|axis| if axis < D::AXES { of(axis) } else { 1 })
        };
        let wraps = |axis: usize| settings.sides[axis][0] == Side::Wrap;
        let (size, time) = (settings.cell_size, settings.time_step);
        let mass = (0..D::AXES).fold(settings.density, |mass, _| mass * size);
        Wind {
            cells: wide(&|axis| settings.cells[axis]),
            rows: wide(&|axis| settings.cells[axis] + u32::from(!wraps(axis))),
            wraps: wide(&|axis| u32::from(wraps(axis))),
            count: cloth.count(),
            length: 1.0 / size,
            speed: time / size,
            lightness: mass,
            force: settings.density * size / time / time,
            pad: [0; 7],
        }
    }

    /// Record `steps` steps of the air, with as many of the cloth as fit in them.
    ///
    /// Both have to be the ones that this was made with.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cloth: &mut Particles<Springs<D>>,
        air: &mut Air<D>,
        steps: u32,
    ) -> Result<(), SailError> {
        let (time, part) = (air.settings().time_step, cloth.rules().time_step);
        let parts = whole_steps(time, part).ok_or(SailError::TimeStep {
            air: time,
            cloth: part,
        })?;
        let settings = Self::wind(cloth, air);
        if bytemuck::bytes_of(&settings) != bytemuck::bytes_of(&self.settings) {
            gpu.record_write(encoder, &self.wind, &[settings]);
            self.settings = settings;
        }
        let cells: u32 = settings.cells.iter().product();
        let pushes = air.outside_push().ok_or(SailError::NoPush)?.clone();
        for _ in 0..steps {
            // How fast the air is without a push of the cloth.
            encoder.clear_buffer(&pushes, 0, None);
            encoder.clear_buffer(&self.sums, 0, None);
            air.encode_flow(encoder);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sails"),
                timestamp_writes: None,
            });
            let groups = settings.count.div_ceil(64);
            let rows = cells.div_ceil(256);
            for ((pipeline, group), [x, y]) in self.stages.iter().zip([
                [groups, 1],
                [groups, 1],
                [rows.min(65535), rows.div_ceil(65535)],
            ]) {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
            drop(pass);
            cloth.encode(gpu, encoder, parts);
            air.encode(encoder, 1);
        }
        Ok(())
    }
}
