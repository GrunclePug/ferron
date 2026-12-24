//! Steps of two simulations that fit together.

/// How many small steps fit in a step, if it is a whole number.
pub(crate) fn whole_steps(time: f32, part: f32) -> Option<u32> {
    let steps = libm::roundf(time / part);
    (steps >= 1.0 && (steps * part / time - 1.0).abs() < 1e-4).then_some(steps as u32)
}
