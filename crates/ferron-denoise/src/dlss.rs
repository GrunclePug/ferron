//! Clear pictures by NVIDIA's DLSS Ray Reconstruction, on RTX cards.
//!
//! NVIDIA's library is closed, and its license doesn't let others hand it out by itself. So it is
//! only built in with the feature `dlss`, from a copy of the SDK that the environment variable
//! `DLSS_SDK` points to. Without the feature everything here is there, too, but
//! [`Opening::open`] never finds DLSS, so that programs need no `cfg`.
//!
//! When the program runs, the library is looked for in `DLSS_SDK`, and then next to the program.
//! That only works if the program was started with a path. At the start it asks NVIDIA for a newer
//! network.
//!
//! ```no_run
//! use ferron_denoise::dlss::{Colours, Opening, Quality, RayReconstruction};
//! use ferron_denoise::wgpu;
//!
//! let descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
//! let (gpu, dlss) = Opening::new(descriptor).open(None)?;
//! if let Some(dlss) = dlss {
//!     let (colours, quality) = (Colours::Rec709, Quality::Half);
//!     let clear = RayReconstruction::new(&gpu, &dlss, colours, quality, [1920, 1080])?;
//!     assert_eq!(clear.sizes(), [[960, 540], [1920, 1080]]);
//! }
//! # Ok::<(), ferron_gpu::GpuError>(())
//! ```

#[cfg(feature = "dlss")]
mod library;
#[cfg(not(feature = "dlss"))]
#[path = "dlss/absent.rs"]
mod library;

pub use library::{Dlss, Opening, RayReconstruction};

/// The numbers that light comes in. All are linear. The colours of surfaces are always in Rec. 709.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colours {
    /// Red, green and blue as in Rec. 709 and sRGB.
    Rec709,
    /// CIE X, Y and Z, each as a part of what it is for white light, as in
    /// `ferron_photons::volume::LiveFilm::light`.
    Xyz,
}

/// How many pixels come in for a picture. There is nothing in between.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quality {
    /// A third of the pixels along each side.
    Third,
    /// Half.
    Half,
    /// About 58%.
    More,
    /// Two thirds.
    TwoThirds,
    /// All.
    All,
}

impl Quality {
    pub const ALL: [Self; 5] = [
        Self::Third,
        Self::Half,
        Self::More,
        Self::TwoThirds,
        Self::All,
    ];

    /// The part of the pixels along each side.
    pub fn part(self) -> f64 {
        match self {
            Self::Third => 1.0 / 3.0,
            Self::Half => 0.5,
            Self::More => 0.58,
            Self::TwoThirds => 2.0 / 3.0,
            Self::All => 1.0,
        }
    }
}
