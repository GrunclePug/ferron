use ferron_gpu::GpuError;
use thiserror::Error;

/// Why gas can't be followed.
#[derive(Debug, Error)]
pub enum PlasmaError {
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
    /// Settings that don't work together.
    #[error("{0}")]
    Apart(&'static str),
    /// There is something in the gas that isn't a number, or no density or pressure.
    #[error("the gas at {at:?} has a density of {density} and a pressure of {pressure}")]
    Start {
        /// Coordinates of the cell.
        at: [f64; 3],
        /// What was asked for.
        density: f64,
        /// What was asked for.
        pressure: f64,
    },
    /// The device doesn't work, or isn't enough.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// An error that names the setting unless `ok`.
pub(crate) fn check(
    name: &'static str,
    value: f64,
    ok: bool,
    range: &'static str,
) -> Result<(), PlasmaError> {
    if ok {
        Ok(())
    } else {
        Err(PlasmaError::Setting { name, value, range })
    }
}
