// Tables, and how to read them.

// Rows of numbers that would take long to compute: each user of this fills its own.
@group(0) @binding(1) var<storage, read> tables: array<vec4<f32>>;

const PI: f32 = 3.14159265358979;

/// A row of a table that starts at `first` and has `count` rows, for `at` from 0 to 1.
fn row(first: u32, count: u32, at: f32) -> vec4<f32> {
    let place = clamp(at, 0.0, 1.0) * f32(count - 1u);
    let index = min(u32(place), count - 2u);
    let low = tables[first + index];
    return low + (tables[first + index + 1u] - low) * (place - f32(index));
}
