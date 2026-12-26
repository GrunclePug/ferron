//! Fast particles, the light they make, X-rays and gamma rays, and what detects them.

mod charged;
mod ct;
mod detectors;
mod dice;
mod elements;
mod flight;
mod light;
mod matter;
mod optics;
mod photons;
mod pool;
mod space;
mod tube;
mod xray;

pub use charged::{
    Motion, annihilations, collisions, hard_hits, hard_light, highland, loss, muon_light, range,
    soft_collisions, soft_light,
};
pub use ct::{Kernel, Scanner, ScannerSettings, water_curve};
pub use detectors::{Detector, Tank, ice_array};
pub use dice::{Dice, Vec3};
pub use flight::{Cuts, Flight, Ledger, Particle, Shower, Step, Watcher, histories};
pub use light::{
    End, Fate, Finish, Light, LightSettings, Order, Scenery, Sensor, Source, Sparks, Tally, Thing,
    cherenkov, cherenkov_cosine, required_limits,
};
pub use matter::{Matter, PHOTON_FATES, Screening};
pub use optics::{Flash, Optics, Row, WAVELENGTHS, air, clean_water, clear, deep_ice, quartz};
pub use photons::{
    THOMSON, ahead, compton, compton_edge, compton_loss, compton_share, klein_nishina,
    klein_nishina_at,
};
pub use pool::{Eye, Glow, Pool, PoolRenderer, Pulse, gammas_a_second};
pub use space::{Body, Shape, Space};
pub use tube::{Spectrum, Tube};
pub use xray::{Channel, Scatter, View, XraySettings, Xrays, scatter};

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
    #[error(transparent)]
    Gpu(#[from] ferron_gpu::GpuError),
}
