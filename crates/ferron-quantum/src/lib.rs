//! Light and matter where it matters that they come in single pieces.
//!
//! * [`Table`] is an optical table with single photons, lasers, pairs of photons, and detectors that
//!   click with exactly the right chances. [`Fock`] writes the same states out in full.
//! * [`Plate`] is a plate with openings and the light behind it, [`Screen`] is where its photons
//!   arrive one after the other, and `Photon` has the whole wave on the GPU.
//! * [`PlainWave`] is one particle with its wave on a grid, in a potential and in magnetic fields.
//!   Two particles on a line have such a wave together, and [`schmidt_number`] says how entangled they
//!   are.
//! * [`Mixture`] is an atom with light between two mirrors, and [`Run`] is the same as a single run with
//!   its clicks. [`Light`] is one mode of light, and [`Wigner`] is a picture of it.

mod atom;
mod complex;
mod corral;
mod fock;
mod fourier;
pub mod known;
mod light;
mod permanent;
mod photon;
mod table;
mod two;
mod wave;

use ferron_core::Rng;

pub use atom::{AtomFacts, AtomSettings, Delays, Escaped, Mixture, Run};
pub use complex::Complex;
pub use corral::Corral;
pub use fock::Fock;
pub use light::{Light, LightState, Wigner};
pub use permanent::{loose_permanent, permanent, slow_permanent};
pub use photon::*;
pub use table::*;
pub use two::{each_alone, keep_first_near, look_at_first, schmidt_number};
pub use wave::*;

/// A random number from 0 to just below 1, with all bits that an `f64` has room for.
pub fn fraction(rng: &mut Rng) -> f64 {
    let high = u64::from(rng.next_u32()) << 21;
    let low = u64::from(rng.next_u32() >> 11);
    // At most 2^53, so nothing is rounded.
    (high | low) as f64 / (1_u64 << 53) as f64
}
