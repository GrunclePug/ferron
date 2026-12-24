//! Real-time forward spectral photon packet simulation module.
//!
//! Emits millions of wavelength-tagged (`380..780 nm`) photons forward in time on the GPU
//! through:
//! - Flat-space dispersive optics (editable optical bench with prisms, lenses, mirrors,
//!   blockers, real glass Cauchy dispersion, exact unpolarized Fresnel and TIR),
//! - Continuous graded-index (GRIN) eikonal optics (Luneburg lens, chromatic optical
//!   black hole, and thermal mirage), and
//! - Curved Ingoing Cartesian Kerr-Schild equatorial spacetime (`a in [-0.998, +0.998]`)
//!   with real gravitational frequency shift, frame dragging, and relativistic caustics.
//!
//! Drawing on a device that a program already has:
//!
//! ```no_run
//! use ferron_gpu::{GpuContext, GpuError};
//! use ferron_photons::gpu_sim::{PhotonPipeline, PhotonSettings};
//! use ferron_photons::scene::{PhotonScene, PhotonSceneId};
//!
//! /// Ask for `gpu_sim::required_limits(1280, 720, 1_000_000, None)` when creating the device.
//! fn draw_prism(
//!     gpu: &GpuContext,
//!     encoder: &mut wgpu::CommandEncoder,
//!     target: &wgpu::Texture,
//! ) -> Result<(), GpuError> {
//!     let mut photons = PhotonPipeline::new(gpu, 1280, 720, 1_000_000, target.format(), None)?;
//!     let prism = PhotonScene::preset(PhotonSceneId::Prism).frame();
//!     let view = target.create_view(&Default::default());
//!     photons.encode_frame(gpu, encoder, &view, &prism, &PhotonSettings::default(), false);
//!     Ok(())
//! }
//! ```

pub mod frame;
pub mod gpu_sim;
pub mod grin;
pub mod images;
pub mod ingoing_kerr;
pub mod optics;
pub mod scene;
pub mod volume;
