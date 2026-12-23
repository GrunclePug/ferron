//! Sorting particles into cells.

use std::marker::PhantomData;

use ferron_core::Dim;
use ferron_gpu::{CountingSort, GpuContext, prelude};
use wgpu::util::DeviceExt as _;

use crate::layout::GridParams;
use crate::{GridError, GridSettings};

/// Functions for walking a grid from another shader. Put [`prelude`] and then this in front of
/// it, and bind [`Grid::params`] as `var<uniform> grid: GridParams`.
///
/// * `grid_coord(grid, p)`: the cell that holds a position, counted along each axis.
/// * `grid_cell(grid, coord)`: the number of that cell.
/// * `grid_range(grid, coord, k)`: the cells around it, itself included, as `RANGES` ranges of
///   consecutive numbers, from `first` up to, but not including, `end`.
/// * `grid_offset(grid, a, b)`: the way from one position to the nearest copy of another.
pub const WGSL: &str = include_str!("shaders/grid.wgsl");

/// Particles sorted by the cell of a grid they are in.
pub struct Grid<D: Dim> {
    count: u32,
    params: wgpu::Buffer,
    sort: CountingSort,
    assign: wgpu::ComputePipeline,
    dim: PhantomData<D>,
}

/// The limits a device needs for a grid of `count` particles.
pub fn required_limits<D: Dim>(count: u32) -> wgpu::Limits {
    let base = wgpu::Limits::downlevel_defaults();
    let positions = u64::from(count) * D::AXES as u64 * 4;
    wgpu::Limits {
        max_buffer_size: base.max_buffer_size.max(positions),
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size.max(positions),
        ..base
    }
}

impl<D: Dim> Grid<D> {
    /// Prepare a grid for `count` particles.
    ///
    /// Fails if the settings make no sense or the device doesn't meet [`required_limits`].
    pub fn new(
        gpu: &GpuContext,
        settings: &GridSettings<D>,
        count: u32,
    ) -> Result<Self, GridError> {
        let params = check(gpu, settings, count)?;
        let source = [&prelude::<D>(), WGSL, include_str!("shaders/assign.wgsl")].concat();
        Ok(Self {
            count,
            params: params_buffer(gpu, &params),
            sort: CountingSort::new(gpu, count, params.cell_count()),
            assign: gpu.compute_pipeline(&source, "assign_cells"),
            dim: PhantomData,
        })
    }

    /// Change the settings or the number of particles, which is much faster than starting over.
    /// All buffers are new afterwards, so bind them again. Work that is already recorded keeps
    /// using the old ones.
    ///
    /// Fails like [`Grid::new`], and changes nothing then.
    pub fn resize(
        &mut self,
        gpu: &GpuContext,
        settings: &GridSettings<D>,
        count: u32,
    ) -> Result<(), GridError> {
        let params = check(gpu, settings, count)?;
        self.count = count;
        self.params = params_buffer(gpu, &params);
        self.sort.resize(gpu, count, params.cell_count());
        Ok(())
    }

    /// Record the sorting of `positions`, which holds `D::AXES` packed `f32` for each particle
    /// and needs the `STORAGE` usage.
    pub fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        positions: &wgpu::Buffer,
    ) {
        let group = gpu.bind_group(
            &self.assign,
            &[(0, &self.params), (1, positions), (2, self.sort.keys())],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("grid-assign"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.assign);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(self.count.div_ceil(256), 1, 1);
        drop(pass);
        self.sort.encode(encoder);
    }

    /// The uniform buffer for `grid: GridParams` in [`WGSL`].
    pub fn params(&self) -> &wgpu::Buffer {
        &self.params
    }

    /// One `u32` for each cell and one more: where the cell begins in [`Grid::order`]. It ends
    /// where the next one begins.
    pub fn starts(&self) -> &wgpu::Buffer {
        self.sort.starts()
    }

    /// One `u32` for each particle: their numbers in `positions`, cell by cell. Within a cell
    /// they go up.
    pub fn order(&self) -> &wgpu::Buffer {
        self.sort.order()
    }
}

fn check<D: Dim>(
    gpu: &GpuContext,
    settings: &GridSettings<D>,
    count: u32,
) -> Result<GridParams, GridError> {
    let params = settings.params()?;
    if !(1..=CountingSort::MAX_LEN).contains(&count) {
        return Err(GridError::Particles(count));
    }
    gpu.require_limits(&required_limits::<D>(count))?;
    Ok(params)
}

fn params_buffer(gpu: &GpuContext, params: &GridParams) -> wgpu::Buffer {
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grid-params"),
            contents: bytemuck::bytes_of(params),
            usage: wgpu::BufferUsages::UNIFORM,
        })
}
