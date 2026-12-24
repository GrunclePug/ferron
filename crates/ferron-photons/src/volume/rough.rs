//! How much light a rough surface reflects in one bounce between its facets.
//!
//! The usual formula for rough metal follows light that bounces once. On a rough surface light
//! often bounces between facets more than once, and that part would be missing. The shader puts it
//! back evenly (Kulla and Conty 2017), for which it needs to know how much is missing.

use std::sync::LazyLock;

/// Rows and columns of the table, `ROUGH_ROWS` in the shader.
pub(super) const ROWS: usize = 32;

/// For each roughness (rows) and cosine (columns), the part that is reflected in one bounce by
/// a surface that absorbs nothing. The second number is the mean over all directions.
pub(super) static REFLECTED: LazyLock<Vec<[f32; 4]>> = LazyLock::new(|| {
    let step = |index: usize| index as f64 / (ROWS - 1) as f64;
    let mut table = Vec::with_capacity(ROWS * ROWS);
    for row in 0..ROWS {
        let roughness = step(row);
        let alpha = (roughness * roughness).max(1e-4);
        let parts: Vec<f64> = (0..ROWS)
            .map(|column| reflected(step(column).max(1e-3), alpha))
            .collect();
        // Mean, weighted by the cosine: ∫ 2 c E(c) dc.
        let mean: f64 = (0..ROWS - 1)
            .map(|i| {
                let (a, b) = (step(i), step(i + 1));
                // Exact for a part that changes evenly between the columns.
                let (low, high) = (parts[i], parts[i + 1]);
                let slope = (high - low) / (b - a);
                let first = low - slope * a;
                first * (b * b - a * a) + 2.0 / 3.0 * slope * (b * b * b - a * a * a)
            })
            .sum();
        table.extend(
            parts
                .iter()
                .map(|part| [*part as f32, mean as f32, 0.0, 0.0]),
        );
    }
    table
});

/// Mean of `G2 / G1` over the facets that light under a cosine sees.
fn reflected(cosine: f64, alpha: f64) -> f64 {
    const SAMPLES: u32 = 1024;
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    let masked = |c: f64| 0.5 * ((1.0 + alpha * alpha * (1.0 - c * c) / (c * c)).sqrt() - 1.0);
    let stretch = |x: f64, z: f64| {
        let length = libm::hypot(alpha * x, z);
        (alpha * x / length, z / length)
    };
    let (sx, sz) = stretch(sine, cosine);
    let mut sum = 0.0;
    for i in 0..SAMPLES {
        // An even lattice over the unit square.
        let u = (f64::from(i) + 0.5) / f64::from(SAMPLES);
        let v = (f64::from(i) * 0.618_033_988_749_895).fract();
        let (turn_sin, turn_cos) = libm::sincos(std::f64::consts::TAU * v);
        let z = (1.0 - u) * (1.0 + sz) - sz;
        let across = (1.0 - z * z).max(0.0).sqrt();
        let (x, y, z) = (across * turn_cos + sx, across * turn_sin, z + sz);
        let length = ((alpha * x) * (alpha * x) + (alpha * y) * (alpha * y) + z * z).sqrt();
        let (fx, fz) = (alpha * x / length, z / length);
        let down = 2.0 * (sine * fx + cosine * fz);
        let out = down * fz - cosine;
        if out > 0.0 {
            sum += (1.0 + masked(cosine)) / (1.0 + masked(cosine) + masked(out));
        }
    }
    sum / f64::from(SAMPLES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_smooth_surface_loses_nothing_and_a_rough_one_a_lot() {
        let at = |row: usize, column: usize| REFLECTED[row * ROWS + column][0];
        assert!(at(1, 20) > 0.999);
        // Heitz et al. (2016) show that GGX with a roughness of 1 loses about half.
        let rough = REFLECTED[(ROWS - 1) * ROWS][1];
        assert!((0.4..0.7).contains(&rough), "{rough}");
        assert!(REFLECTED.iter().all(|row| (0.0..=1.0001).contains(&row[0])));
    }
}
