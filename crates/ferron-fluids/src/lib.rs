//! Liquids, airflow, smoke and fire, in 2D and 3D on the GPU.

pub mod air;
pub mod dust;
pub mod smoke;
mod solids;
pub mod totals;
pub mod liquid;

pub use ferron_core::{D2, D3, Dim};
