//! Sums over all of the air, worked out on the GPU: energy, momentum, and what it carries.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_gpu::{GpuContext, GpuError, prelude, read_buffer};
use wgpu::util::DeviceExt as _;

/// Numbers in a sum.
const NUMBERS: usize = 18;

/// Cells that one group of the shader adds up.
const EACH: u32 = 64 * 64;

/// Means over all cells of a grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Total<D: Dim> {
    /// Smoke, heat, fuel and burnt air.
    pub stuff: [f64; 4],
    /// Half of the square of the speed along each axis.
    pub energy: D::DVec,
    pub velocity: D::DVec,
    /// Heat times velocity.
    pub heat_flow: D::DVec,
    /// The middle of the smoke, in the units outside. Zero if there is none.
    pub smoke_place: D::DVec,
    /// The highest speed in any cell, and the most heat.
    pub fastest: f64,
    pub hottest: f64,
}

/// `Settings` in `totals.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    cells: [u32; 4],
    count: u32,
    has_stuff: u32,
    cell_size: f32,
    _pad: u32,
}

const _: () = assert!(size_of::<Uniform>() == 32);

/// Adds up the cells of a flow.
pub struct Totals<D: Dim> {
    count: u32,
    cell_size: f32,
    cells: wgpu::ComputePipeline,
    parts: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
    total: wgpu::Buffer,
    dim: std::marker::PhantomData<D>,
}

impl<D: Dim> Totals<D> {
    /// Prepare to add up the buffers of an [`Air`](crate::air::Air) or a
    /// [`Smoke`](crate::smoke::Smoke). `flow` has `DIM + 1` values of `f32` for each cell, and
    /// `stuff` a `vec4<f32>`.
    pub fn new(
        gpu: &GpuContext,
        cells: D::PerAxis<u32>,
        cell_size: f32,
        flow: &wgpu::Buffer,
        stuff: Option<&wgpu::Buffer>,
    ) -> Self {
        let source = [&prelude::<D>(), include_str!("totals.wgsl")].concat();
        let [cells_pipeline, parts_pipeline] =
            ["sum_cells", "sum_parts"].map(|entry| gpu.compute_pipeline(&source, entry));
        let count: u32 = (0..D::AXES).map(|axis| cells[axis]).product();
        let uniform = Uniform {
            cells: std::array::from_fn(|axis| if axis < D::AXES { cells[axis] } else { 1 }),
            count,
            has_stuff: u32::from(stuff.is_some()),
            cell_size,
            _pad: 0,
        };
        let settings = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("totals-settings"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let nothing = gpu.storage_buffer("totals-nothing", 4);
        let parts = gpu.storage_buffer("totals-parts", count.div_ceil(EACH) * NUMBERS as u32);
        let total = gpu.storage_buffer("totals", NUMBERS as u32);
        Self {
            count,
            cell_size,
            groups: [
                gpu.bind_group(
                    &cells_pipeline,
                    &[
                        (0, &settings),
                        (1, flow),
                        (2, stuff.unwrap_or(&nothing)),
                        (3, &parts),
                    ],
                ),
                gpu.bind_group(&parts_pipeline, &[(3, &parts), (4, &total)]),
            ],
            cells: cells_pipeline,
            parts: parts_pipeline,
            total,
            dim: std::marker::PhantomData,
        }
    }

    /// Record adding everything up. The flow must have been written before.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (pipeline, group, groups) in [
            (&self.cells, &self.groups[0], self.count.div_ceil(EACH)),
            (&self.parts, &self.groups[1], 1),
        ] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }

    /// Wait for the GPU and read what the last [`Totals::encode`] found.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read(&self, gpu: &GpuContext) -> Result<Total<D>, GpuError> {
        let sums: Vec<f32> = read_buffer(gpu, &self.total, NUMBERS)?;
        let sums: Vec<f64> = sums.into_iter().map(f64::from).collect();
        let mean = |i: usize| sums[i] / f64::from(self.count);
        let smoke = if sums[0] == 0.0 { 1.0 } else { sums[0] };
        Ok(Total {
            stuff: std::array::from_fn(mean),
            energy: D::dvec(|axis| 0.5 * mean(4 + axis)),
            velocity: D::dvec(|axis| mean(7 + axis)),
            heat_flow: D::dvec(|axis| mean(10 + axis)),
            smoke_place: D::dvec(|axis| sums[13 + axis] / smoke * f64::from(self.cell_size)),
            fastest: libm::sqrt(sums[16]),
            hottest: sums[17],
        })
    }
}
