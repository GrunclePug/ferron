//! Clear pictures from a few paths of light for each pixel, as they come in, on the GPU.
//!
//! Paths of light need seconds for a clean picture, and something that moves only leaves
//! milliseconds. [`Denoiser`] makes up for the rest: it knows what is where in the picture, takes over
//! what the pictures before have already seen, and a small neural network says for each pixel which
//! of its neighbours belong to it. It can also make the picture larger, by up to three times.
//!
//! The method and the network are those of the temporal filter in Intel's Open Image Denoise 3
//! (alpha of 24 December 2026, Apache License 2.0). The shaders are our own, so it runs on every
//! graphics card and also without one. Nothing in here depends on what makes the light.
//!
//! ```no_run
//! use ferron_denoise::{Denoiser, Frame};
//! use ferron_gpu::GpuContext;
//!
//! # fn light(_: &GpuContext) -> [ferron_denoise::wgpu::Texture; 5] { unimplemented!() }
//! let gpu = GpuContext::new_headless(false)?;
//! // Paths for 960 x 540 pixels, and a picture of 1920 x 1080.
//! let mut denoiser = Denoiser::new(&gpu, [960, 540], [1920, 1080])?;
//! let [light, diffuse, specular, normal, motion] = light(&gpu);
//! let view = |texture: &ferron_denoise::wgpu::Texture| texture.create_view(&Default::default());
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! denoiser.encode(&gpu, &mut encoder, &Frame {
//!     light: &view(&light),
//!     knows_noise: false,
//!     diffuse: &view(&diffuse),
//!     specular: &view(&specular),
//!     normal: &view(&normal),
//!     motion: &view(&motion),
//!     mirrored_motion: None,
//!     jitter: [0.5, 0.5],
//!     exposure: 1.0,
//! });
//! gpu.queue.submit(Some(encoder.finish()));
//! let clear = denoiser.picture();
//! # Ok::<(), ferron_gpu::GpuError>(())
//! ```

mod denoiser;
pub mod dlss;
mod network;
mod unroll;

pub use denoiser::{Denoiser, Frame, halton, required_limits};
pub use wgpu;
