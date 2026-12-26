// What a picture of gas needs to know. `Uniforms` in gas_tracer.rs has the same layout.

struct Settings {
    // Spin of the hole, both horizons, and one over the radius where gas begins.
    hole: vec4<f32>,
    // Where the eye is on the ball of directions, and one over its radius. Zero for far away.
    eye: vec4<f32>,
    // Four vectors of the eye with their index down: its velocity, right, up and ahead. For an eye
    // far away, ways on the picture instead: right and up.
    velocity: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    ahead: vec4<f32>,
    // Time at the eye, size of a pixel, and where the middle of the picture is in pixels.
    view: vec4<f32>,
    // Constants for synchrotron light: see `Uniforms`.
    light: vec4<f32>,
    turn: vec4<f32>,
    // Length of steps: turn of the path in radians, and part of what the gas allows. How much less
    // light has to be left for a path to end, and the time that gas is seen at if it is frozen.
    steps: vec4<f32>,
    // Pixels, the most steps, and the number of blobs.
    size: vec4<u32>,
    // What the shape of the gas is made of.
    gas: array<vec4<f32>, 6>,
    // Two for each blob.
    blobs: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> s: Settings;
// Rows of numbers that would take long to compute: see `tables` in gas_tracer.rs.
@group(0) @binding(1) var<storage, read> tables: array<vec4<f32>>;

const PI: f32 = 3.14159265358979;

/// A row of a table that starts at `first` and has `count` rows, for `at` from 0 to 1.
fn row(first: u32, count: u32, at: f32) -> vec4<f32> {
    let place = clamp(at, 0.0, 1.0) * f32(count - 1u);
    let index = min(u32(place), count - 2u);
    let low = tables[first + index];
    return low + (tables[first + index + 1u] - low) * (place - f32(index));
}
