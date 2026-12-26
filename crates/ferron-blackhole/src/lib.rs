//! Pictures of rotating black holes in 3D, made by following light back from the eye on the graphics
//! card, each part with a slow version in `f64` that it is checked against.
//!
//! * [`gas_tracer`] sees glowing gas in radio waves, with their polarisation, as [`radio_screen`]
//!   and [`telescope`] then show it. The gas follows formulas ([`gas`]) or is in [`cells`] that a
//!   simulation fills.
//! * [`visible_tracer`] shows what an [`observer`] would see with their eyes, wherever they are, in
//!   front of the stars of a [`sky`].
//! * [`pair_tracer`] does the same for two holes that become one ([`merger`]).
//! * [`gpu_tracer`] is the oldest: a thin smooth [`disk`], checked against the paths of [`oracle`].

mod canvas;
pub mod cells;
pub mod disk;
pub mod gas;
pub mod gas_tracer;
pub mod gpu_tracer;
pub mod kerr;
mod kerr_fine;
pub mod merger;
pub mod observer;
pub mod oracle;
pub mod pair;
pub mod pair_tracer;
pub mod radio_screen;
pub mod rays;
pub mod reference;
mod refine;
pub mod ring;
mod settings;
pub mod sky;
pub mod sources;
pub mod stokes;
pub mod synchrotron;
pub mod telescope;
pub mod visible_tracer;
