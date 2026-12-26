//! Gas that conducts, in magnetic fields: in 2D and 3D, slow or about as fast as light, and around a
//! rotating black hole. It runs on the GPU.
//!
//! * [`Plasma`] is the gas on a grid. [`Settings::slow`], [`Settings::fast`] and [`Settings::hole`]
//!   say which kind it is, and [`Start`] what it is like at the beginning. A grid with one cell along
//!   an axis is 2D. Speed and field always have three parts.
//! * [`Method`] is how it is followed. The usual one is good for turbulence and shocks, and
//!   [`Slopes::Curved`] with [`Steps::Three`] is sharper for about 1.6 times the work.
//! * [`Totals`] and [`Fall`] are what there is in all, and what falls into a hole. They can be waited
//!   for, or come some frames later.
//! * [`Look`] makes a flat buffer of any [`Quantity`] on the grid, [`Poke`] stirs, heats and
//!   magnetises gas by hand, and [`CellWriter`] writes gas around a hole for the pictures of
//!   `ferron-blackhole`.
//! * [`Plain`] is the same without a GPU, in `f32` or `f64`: slow, and the reference in the tests.
//! * [`known`] has flows whose answer is known, and rings of gas around a hole to start with.
//!
//! The field lives on the faces of cells as whole numbers. What goes into a cell also comes out of it,
//! to the last bit, so no field ever begins or ends anywhere. Mass, momentum and energy leave one cell
//! and enter the next.
//!
//! What this isn't: gas and field are one fluid that conducts perfectly, or with an even resistance if
//! it is slow. Nothing glows, conducts heat or rubs, and electrons aren't followed. Single particles,
//! and what is smaller than their circles in the field, are missing.
//!
//! ```
//! use ferron_gpu::GpuContext;
//! use ferron_plasma::{Plasma, Settings, Start, State};
//!
//! // Or `GpuContext::from_wgpu`, with a device that has at least
//! // `Plasma::required_limits(&settings)`.
//! let gpu = GpuContext::new_headless(true)?;
//!
//! // A box of 1 by 1 whose ends follow each other, with hot gas in the middle. A field of 1 has a
//! // pressure of 1/2.
//! let settings = Settings::slow([64, 64, 1], 1.0 / 64.0);
//! let gas = |[x, y, _]: [f64; 3]| {
//!     let hot = (x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5) < 0.01;
//!     State {
//!         density: 1.0,
//!         pressure: if hot { 10.0 } else { 0.1 },
//!         ..State::default()
//!     }
//! };
//! let mut plasma = Plasma::new(&gpu, settings, &Start::new(&gas).field([1.0, 0.0, 0.0]))?;
//! let before = plasma.read_totals(&gpu)?;
//!
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! plasma.stop_at(0.05);
//! plasma.encode(&gpu, &mut encoder, 100);
//! // Draw from `plasma.values()` here, in the same encoder.
//! gpu.queue.submit(Some(encoder.finish()));
//!
//! let after = plasma.read_totals(&gpu)?;
//! assert!((plasma.read_progress(&gpu)?.time - 0.05).abs() < 1e-6);
//! assert!((after.energy / before.energy - 1.0).abs() < 1e-6);
//! assert_eq!(after.divergence, 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod begin;
mod error;
mod fan;
mod gas;
mod hole;
pub mod known;
mod physics;
mod plain;
mod plan;
mod real;
mod settings;
mod stage;
mod tools;

pub use begin::Start;
pub use error::PlasmaError;
pub use gas::{Plasma, Progress};
pub use physics::State;
pub use plain::Plain;
pub use real::Real;
pub use settings::{Corners, Edge, Hole, Method, Settings, Shear, Slopes, Solver, Steps, World};
pub use tools::{Arrows, CellWriter, Fall, Look, Poke, Quantity, Totals};
