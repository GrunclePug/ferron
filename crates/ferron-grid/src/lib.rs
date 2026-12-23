//! Finds which particles are near each other, in 2D and 3D on the GPU.
//!
//! A [`Grid`] divides a box into cells at least as wide as the distance over which particles
//! affect each other, and sorts the particles by cell. Everything near a particle is then in its
//! own cell and the ones around it, next to each other in memory.
//!
//! It gives two buffers. [`Grid::order`] lists the particles cell by cell, and [`Grid::starts`]
//! says where each cell begins in that list. A simulation walks them with the functions in
//! [`WGSL`]:
//!
//! ```wgsl
//! let home = grid_coord(grid, p);
//! for (var k = 0u; k < NEIGHBOURS; k++) {
//!     let cell = grid_neighbour(grid, home, k);
//!     if cell == NO_CELL { continue; }
//!     for (var j = starts[cell]; j < starts[cell + 1u]; j++) {
//!         let offset = grid_offset(grid, p, position_of(order[j]));
//!         if dot(offset, offset) < radius * radius { /* a neighbour, or p itself */ }
//!     }
//! }
//! ```
//!
//! The grid itself is recorded into the encoder of the program:
//!
//! ```no_run
//! use ferron_core::glam::Vec2;
//! use ferron_grid::{D2, Grid, GridError, GridSettings};
//!
//! # fn step(
//! #     gpu: &ferron_gpu::GpuContext,
//! #     encoder: &mut wgpu::CommandEncoder,
//! #     positions: &wgpu::Buffer,
//! # ) -> Result<(), GridError> {
//! let settings = GridSettings::<D2> {
//!     lower: Vec2::ZERO,
//!     size: Vec2::new(200.0, 100.0),
//!     wrap: [true, false],
//!     radius: 1.5,
//! };
//! let grid = Grid::new(gpu, &settings, 100_000)?;
//! grid.encode(gpu, encoder, positions);
//! # Ok(())
//! # }
//! ```
//!
//! Two runs with the same input give the same order, whatever the GPU's threads do.

mod grid;
mod layout;

pub use ferron_core::{D2, D3, Dim};

pub use grid::{Grid, WGSL, required_limits};
pub use layout::{GridError, GridSettings};
