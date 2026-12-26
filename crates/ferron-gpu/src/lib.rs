//! The GPU device every ferron simulation runs on, with helpers for timing, reading results back,
//! shaders in 2D and 3D, random numbers, prefix sums, sorting, and rays among many things.
//!
//! A program either lets [`GpuContext`] create a device or wraps the one it already has with
//! [`GpuContext::from_wgpu`]. All crates share the `wgpu` version re-exported here.

mod context;
mod error;
mod later;
mod lines;
mod loops;
mod pace;
mod prefix_sum;
mod radix_sort;
#[cfg(feature = "ray-device")]
mod ray_device;
mod rays;
mod readback;
mod shader;
mod sort;
mod timers;

pub use wgpu;

pub use context::{GpuContext, LONGEST_WAIT, block_on, plain_device};
pub use error::GpuError;
pub use later::Later;
pub use lines::Lines;
pub use loops::write_out_loops;
pub use pace::Pace;
pub use prefix_sum::PrefixSum;
pub use radix_sort::RadixSort;
#[cfg(feature = "ray-device")]
pub use ray_device::on_lavapipe_alone;
pub use rays::{Bounds, Form, Placed, Rays, Way};
pub use readback::{read_buffer, read_float_texture, read_mapped, read_rgba8_texture};
pub use shader::{RANDOM, prelude};
pub use sort::CountingSort;
pub use timers::GpuTimers;
