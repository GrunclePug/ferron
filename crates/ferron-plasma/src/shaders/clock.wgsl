/// `Clock` in `gas.rs`.
struct Clock {
    time: f32,
    /// What the time is too much, because `f32` has so few digits.
    lost: f32,
    step: f32,
    /// How many cells the fastest wave crosses in a unit of time.
    rate: f32,
    steps: u32,
    padding: array<u32, 3>,
}
