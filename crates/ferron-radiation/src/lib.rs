//! Fast particles, the light they make, X-rays and gamma rays, and what detects them, in 2D and 3D.
//!
//! [`Flight`] follows particles one by one through a [`Space`] of bodies, each of some [`Matter`], and
//! [`histories`] does so with many of them on all threads. A [`Watcher`] sees every step:
//!
//! ```
//! use ferron_radiation::{Body, Cuts, Flight, Kind, Matter, Particle, Space, Step, Watcher};
//!
//! /// Adds up how far charged particles go.
//! struct Far(f64);
//!
//! impl Watcher for Far {
//!     fn step(&mut self, step: &Step) {
//!         let way: f64 = (0..3).map(|i| (step.to[i] - step.from[i]) * (step.to[i] - step.from[i])).sum();
//!         if step.kind != Kind::Photon {
//!             self.0 += way.sqrt();
//!         }
//!     }
//! }
//!
//! // A muon of 1 GeV in a ball of water with a radius of 10 m. It goes about 4.7 m.
//! let water = Space::new(vec![Matter::water()], vec![Body::ball(0, 10.0)])?;
//! let muon = Particle {
//!     kind: Kind::Muon,
//!     at: [0.0; 3],
//!     along: [1.0, 0.0, 0.0],
//!     energy: 1000.0,
//!     time: 0.0,
//! };
//! let mut far = Far(0.0);
//! let ledger = Flight::run(&water, Cuts::default(), &[muon], [1, 0], &mut far)?;
//! assert!(far.0 > 4.0);
//! // All of its energy is somewhere.
//! assert!(ledger.off().abs() < 1e-9);
//! # Ok::<(), ferron_radiation::RadiationError>(())
//! ```
//!
//! [`Neutrons`] follows neutrons instead, from fission down to the warmth of water, where a nucleus catches
//! them.
//!
//! With the feature `gpu`, `Light` follows each photon that [`Sparks`] made on the graphics card until a
//! sensor of a [`Detector`] sees it, `Xrays` takes pictures of a space, `Scanner` makes slices of them,
//! `Pet` lets an [`Uptake`] of a [`Tracer`] decay in a [`Ring`] of crystals, `PetPicture` finds out from
//! the pairs of photons where it was, and `PoolRenderer` shows the glow of a reactor.
//!
//! Lengths are in metres, energies in MeV, times in ns, wavelengths in nm, and densities in g/cm³.

mod charged;
#[cfg(feature = "gpu")]
mod ct;
mod detectors;
mod dice;
mod elements;
mod flight;
#[cfg(feature = "gpu")]
mod light;
mod matter;
mod nearby;
mod neutrons;
mod nuclei;
mod optics;
mod panel;
#[cfg(feature = "gpu")]
mod pet;
mod photons;
mod pool;
#[cfg(feature = "gpu")]
mod pool_view;
mod ring;
mod space;
mod sparks;
mod tube;
#[cfg(feature = "gpu")]
mod xray;

pub use charged::{
    Motion, annihilations, collisions, hard_hits, hard_light, highland, loss, muon_light, range,
    soft_collisions, soft_light,
};
#[cfg(feature = "gpu")]
pub use ct::{Kernel, Scanner, ScannerSettings};
pub use detectors::{Detector, Finish, Scenery, Sensor, Tank, Thing, ice_array};
pub use dice::{Dice, Vec3};
pub use flight::{Cuts, Flight, Ledger, Particle, Shower, Step, Watcher, histories};
#[cfg(feature = "gpu")]
pub use light::{End, Fate, Light, LightSettings, Order, Tally, required_limits};
pub use matter::{Matter, PHOTON_FATES, Screening};
pub use neutrons::{
    Crowd, Follower, Hop, Met, NEUTRON, Neutron, Neutrons, One, Walk, as_warm_as_water,
};
pub use optics::{Flash, Optics, Row, WAVELENGTHS, air, clean_water, clear, deep_ice, quartz};
pub use panel::{Channel, Scatter, View, scatter, water_curve};
#[cfg(feature = "gpu")]
pub use pet::{PARTS, Pet, PetPair, PetPicture, PetPictureSettings, PetSettings, PetTally};
pub use photons::{
    THOMSON, ahead, compton, compton_edge, compton_loss, compton_share, klein_nishina,
    klein_nishina_at,
};
pub use pool::{Glow, Pool, Pulse, gammas_a_second};
#[cfg(feature = "gpu")]
pub use pool_view::{Eye, PoolRenderer};
pub use ring::{APART, Hit, Pair, Ring, Tracer, Uptake};
pub use space::{Body, Shape, Space};
pub use sparks::{Source, Sparks, cherenkov, cherenkov_cosine};
pub use tube::{Spectrum, Tube};
#[cfg(feature = "gpu")]
pub use xray::{XraySettings, Xrays};

/// Rest energy of an electron \[MeV\].
pub const ELECTRON: f64 = 0.510_998_95;
/// Energy times wavelength of a photon \[MeV cm\].
pub const HC: f64 = 1.239_841_984e-10;
/// Speed of light \[m/ns\].
pub const LIGHT: f64 = 0.299_792_458;

/// Kinds of particles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Photon,
    Electron,
    Positron,
    /// The one with a negative charge.
    Muon,
    AntiMuon,
    /// The one with a positive charge.
    Pion,
    AntiPion,
    Proton,
}

impl Kind {
    /// Rest energy \[MeV\].
    pub fn mass(self) -> f64 {
        match self {
            Self::Photon => 0.0,
            Self::Electron | Self::Positron => ELECTRON,
            Self::Muon | Self::AntiMuon => 105.658_375_5,
            Self::Pion | Self::AntiPion => 139.570_39,
            Self::Proton => 938.272_088,
        }
    }

    /// In charges of a positron.
    pub fn charge(self) -> f64 {
        match self {
            Self::Photon => 0.0,
            Self::Electron | Self::Muon | Self::AntiPion => -1.0,
            Self::Positron | Self::AntiMuon | Self::Pion | Self::Proton => 1.0,
        }
    }

    /// What it can still set free besides its energy of motion: by its decay, or by ending together
    /// with an electron \[MeV\].
    pub fn hidden(self) -> f64 {
        match self {
            Self::Photon | Self::Electron | Self::Proton => 0.0,
            Self::Positron => 2.0 * ELECTRON,
            _ => self.mass() + self.charge() * ELECTRON,
        }
    }
}

/// What can be wrong.
#[derive(Debug, thiserror::Error)]
pub enum RadiationError {
    #[error("{0} has parts or a density that no matter has")]
    Matter(String),
    #[error("the optics at {0} nm are not those of anything")]
    Optics(f64),
    #[error("{0}")]
    Space(&'static str),
    #[error("{0}")]
    Settings(&'static str),
    #[cfg(feature = "gpu")]
    #[error(transparent)]
    Gpu(#[from] ferron_gpu::GpuError),
}
