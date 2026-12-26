//! Rotating Kerr black hole 3D backward-traced GPU renderer, its Page-Thorne
//! accretion disk model, and the CPU `f64` Boyer-Lindquist verification oracle.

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
