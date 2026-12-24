//! Dust that goes where the air goes, like the smoke in a wind tunnel. It shows a flow, and doesn't
//! change it.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, prelude};

use crate::solids::wide;

/// Where dust starts, and how long it is there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DustSettings<D: Dim> {
    /// How many grains there are.
    pub count: u32,
    /// The ends of the line on which they start.
    pub line: [D::Vec; 2],
    /// How many places there are on it where they start, or 0 for anywhere.
    pub places: u32,
    /// How long each of them is there.
    pub life: f32,
}

/// One grain of dust, as it is in [`Dust::grains`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Grain {
    pub place: [f32; 3],
    /// How long it has been there. It is still to come if this isn't above zero.
    pub age: f32,
    pub velocity: [f32; 3],
    /// How often it has started again.
    pub starts: u32,
}

const _: () = assert!(size_of::<Grain>() == 32);

/// `Settings` in `dust.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    cells: [u32; 4],
    start: [f32; 4],
    end: [f32; 4],
    cell_size: f32,
    time: f32,
    life: f32,
    places: u32,
    count: u32,
    _pad: [u32; 3],
}

const _: () = assert!(size_of::<Uniform>() == 80);

/// Dust in a flow.
pub struct Dust<D: Dim> {
    settings: DustSettings<D>,
    cells: [u32; 4],
    cell_size: f32,
    pipelines: [wgpu::ComputePipeline; 2],
    groups: [wgpu::BindGroup; 2],
    uniform: wgpu::Buffer,
    grains: wgpu::Buffer,
    started: bool,
}

impl<D: Dim> Dust<D> {
    /// Prepare dust for a grid with this many cells. `flow` has `DIM + 1` values of `f32` for each
    /// of them, as [`Air::flow`](crate::air::Air::flow) and
    /// [`Smoke::flow`](crate::smoke::Smoke::flow) have.
    pub fn new(
        gpu: &GpuContext,
        cells: D::PerAxis<u32>,
        cell_size: f32,
        flow: &wgpu::Buffer,
        settings: DustSettings<D>,
    ) -> Self {
        let source = [&prelude::<D>(), include_str!("dust.wgsl")].concat();
        let pipelines = ["begin", "step"].map(|entry| gpu.compute_pipeline(&source, entry));
        let uniform = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dust-settings"),
            size: size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let words = settings.count.max(1) * (size_of::<Grain>() / 4) as u32;
        let grains = gpu.storage_buffer("dust", words);
        Self {
            groups: [
                gpu.bind_group(&pipelines[0], &[(0, &uniform), (2, &grains)]),
                gpu.bind_group(&pipelines[1], &[(0, &uniform), (1, flow), (2, &grains)]),
            ],
            cells: std::array::from_fn(|axis| if axis < D::AXES { cells[axis] } else { 1 }),
            cell_size,
            settings,
            pipelines,
            uniform,
            grains,
            started: false,
        }
    }

    /// Where the dust starts and how long it is there.
    pub fn settings(&self) -> &DustSettings<D> {
        &self.settings
    }

    /// Start from other places, or let it be there for another time. What is there stays. How many
    /// grains there are doesn't change.
    pub fn change(&mut self, settings: DustSettings<D>) {
        self.settings = DustSettings {
            count: self.settings.count,
            ..settings
        };
    }

    /// The dust, as an array of [`Grain`].
    pub fn grains(&self) -> &wgpu::Buffer {
        &self.grains
    }

    /// Start again without dust.
    pub fn restart(&mut self) {
        self.started = false;
    }

    /// Record going with the flow for some time.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, time: f32) {
        let [start, end] = self
            .settings
            .line
            .map(|end| wide::<D>(|axis| end[axis], 0.0));
        let uniform = Uniform {
            cells: self.cells,
            start,
            end,
            cell_size: self.cell_size,
            time,
            life: self.settings.life,
            places: self.settings.places,
            count: self.settings.count,
            _pad: [0; 3],
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let first = usize::from(self.started);
        for (pipeline, group) in self.pipelines.iter().zip(&self.groups).skip(first) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(self.settings.count.div_ceil(64), 1, 1);
        }
        self.started = true;
    }
}
