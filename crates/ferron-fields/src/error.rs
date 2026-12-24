use ferron_gpu::GpuError;
use thiserror::Error;

/// Why a field can't be simulated.
#[derive(Debug, Error)]
pub enum FieldError {
    /// A setting is out of range.
    #[error("{name} is {value}, but has to be {range}")]
    Setting {
        /// Which one.
        name: &'static str,
        /// What it is.
        value: f64,
        /// What it can be.
        range: &'static str,
    },
    /// Only one side of an axis wraps around.
    #[error("both ends of axis {0} have to wrap around, or none")]
    Wrap(usize),
    /// There are too few cells along an axis for the slopes, the open edges or the method.
    #[error("axis {axis} has {cells} cells, but {needs}")]
    Size {
        /// Which axis, counted from 0.
        axis: usize,
        /// How many cells it has.
        cells: u32,
        /// What it should have.
        needs: String,
    },
    /// A cell holds a material that isn't in the list.
    #[error("a cell holds material {found}, but there are only {materials}")]
    Material {
        /// The number of the material, counted from 0.
        found: u8,
        /// How many there are.
        materials: usize,
    },
    /// Waves would go further in a step than the method can follow.
    #[error("a time step of {time_step} is too long for these waves, which need {longest}")]
    TimeStep {
        /// The time step asked for.
        time_step: f64,
        /// The longest that works.
        longest: f64,
    },
    /// Another map has another size.
    #[error("the map has to have as many cells as before")]
    OtherSize,
    /// The device doesn't work, or isn't enough.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// An error that names the setting unless `ok`.
pub(crate) fn check(
    name: &'static str,
    value: impl Into<f64>,
    ok: bool,
    range: &'static str,
) -> Result<(), FieldError> {
    if ok {
        Ok(())
    } else {
        let value = value.into();
        Err(FieldError::Setting { name, value, range })
    }
}

/// An error that names the setting unless it is a finite number above 0.
pub(crate) fn check_positive(name: &'static str, value: f32) -> Result<(), FieldError> {
    let ok = value.is_finite() && value > 0.0;
    check(name, value, ok, "a number above 0")
}

/// An error that names the setting unless it is a finite number, and not below 0.
pub(crate) fn check_not_negative(name: &'static str, value: f32) -> Result<(), FieldError> {
    let ok = value.is_finite() && value >= 0.0;
    check(name, value, ok, "a number, and not below 0")
}
