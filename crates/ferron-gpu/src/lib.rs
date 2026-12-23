//! The GPU device every ferron simulation runs on, with timing and readback helpers.
//!
//! A program either lets [`GpuContext`] create a device or wraps the one it already has with
//! [`GpuContext::from_wgpu`]. All crates share the `wgpu` version re-exported here.

mod context;
mod error;
mod readback;
mod timers;

pub use wgpu;

pub use context::{GpuContext, block_on};
pub use error::GpuError;
pub use readback::{read_buffer, read_mapped, read_rgba8_texture};
pub use timers::GpuTimers;
