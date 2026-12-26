//! Heat, sound, water waves and electromagnetism on grids, in 2D and 3D on the GPU.
//!
//! * [`Heat`]: conduction through any materials, with heaters, and edges that insulate, cool or
//!   stay at a temperature. Long steps stay stable.
//! * [`Sound`]: pressure and velocity in air, water and other fluids, between walls that reflect it
//!   or take it in.
//! * [`Maxwell`]: light and radio waves in glass, metals and other [`Matter`], in 3D, and in 2D for
//!   both ways it can be polarised. [`Rich`] matter does more to it: [`Atoms`] that give it energy, an
//!   index that grows with the light, [`Change`]s in time, and matter with a direction, such as a
//!   [`Cloak`]. A [`Cage`] measures how light pushes what is in it.
//! * [`Paraxial`]: a beam that goes nearly straight ahead, step by step along its way. In matter that
//!   pushes light apart it is a fluid without drag.
//! * [`Shallow`]: water that is less deep than its waves are long, over any ground: floods, tides,
//!   tsunamis, and waves that break and run up a beach.
//! * [`Deep`]: low waves on water of any depth, where long ones go faster than short ones: the wake
//!   of a ship, swell, and rings around raindrops.
//!
//! Heat, sound and light move on a [`Map`]: cells that are filled with materials, one [`Shape`]
//! after the other. The two kinds of water are a surface with a height above each place, so their 3D
//! version has a flat grid, and their 2D version is a canal seen from the side.
//!
//! All of it is real physics, and works in any units that fit together. What it leaves out: sound
//! is so quiet that waves don't change each other, and air doesn't rub. Nothing expands when it
//! gets warm, and heat doesn't shine or flow with air. Light is a wave without quanta, and strong
//! light doesn't tear matter apart. Shallow water flows equally fast from the ground to the
//! surface. Waves on deep water never break. [`known`] has the formulas that the tests compare
//! with.
//!
//! ```
//! use ferron_core::glam::Vec2;
//! use ferron_fields::{D2, Map, Shape, Signal, Sound, SoundSettings, SoundSource};
//! use ferron_gpu::{GpuContext, read_buffer};
//!
//! // Or `GpuContext::from_wgpu`, with a device that has at least
//! // `Sound::<D2>::required_limits([200, 100])`.
//! let gpu = GpuContext::new_headless(true)?;
//!
//! // Two by one metres of air, open on all sides, with a wall in the middle.
//! let mut map = Map::<D2>::new([200, 100], 0.01);
//! let wall = Shape::Block {
//!     lower: Vec2::new(1.0, 0.0),
//!     upper: Vec2::new(1.05, 0.6),
//! };
//! map.fill(1, &wall);
//! let mut sound = Sound::new(&gpu, SoundSettings::air(map.spacing()), map)?;
//! let speaker = SoundSource::Speaker {
//!     at: Vec2::new(0.5, 0.3),
//!     radius: 0.05,
//!     flow: 0.01,
//!     signal: Signal::tone(2000.0),
//! };
//! sound.set_sources(&gpu, &[speaker]);
//! // One microphone in front of the wall, and one behind it.
//! let places = [Vec2::new(0.8, 0.3), Vec2::new(1.5, 0.3)];
//! sound.set_microphones(&gpu, &places, 1000);
//!
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! sound.encode(&gpu, &mut encoder, 1000);
//! // Draw from `sound.values()` here, in the same encoder.
//! gpu.queue.submit(Some(encoder.finish()));
//!
//! let heard: Vec<f32> = read_buffer(&gpu, sound.heard(), 2 * 1000)?;
//! let loudest = |ear: usize| {
//!     let pressures = heard.iter().skip(ear).step_by(2);
//!     pressures.fold(0.0, |most: f32, pressure| most.max(pressure.abs()))
//! };
//! assert!(loudest(0) > 2.0 * loudest(1) && loudest(1) > 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod cloak;
mod deep;
mod error;
mod fft;
mod force;
mod gauge;
mod heat;
pub mod known;
mod lattice;
mod map;
mod maxwell;
mod paraxial;
mod rich;
mod shallow;
mod shape;
mod signal;
mod sound;
mod source;
mod stencil;
mod stepping;

pub use ferron_core::{D2, D3, Dim};

pub use cloak::Cloak;
pub use deep::{Deep, DeepSettings, Hull};
pub use error::FieldError;
pub use force::Cage;
pub use gauge::Gate;
pub use heat::{Heat, HeatEdge, HeatSettings, HeatTotals, Substance};
pub use lattice::{Edge, Layer};
pub use map::Map;
pub use maxwell::{Matter, Maxwell, MaxwellSettings, MaxwellSource, Polarisation, Pole};
pub use paraxial::{Dent, Paraxial, ParaxialSettings, ParaxialTotals};
pub use rich::{Atoms, Change, Grain, Late, Rich, Slant};
pub use shallow::{Floor, Flow, Shallow, ShallowSettings, ShallowTotals, Shore};
pub use shape::Shape;
pub use signal::{Envelope, Signal};
pub use sound::{Medium, Sound, SoundSettings, SoundSource};
pub use source::Beam;
pub use stencil::{Stencil, Weights};
pub use stepping::Stepping;
