//! Colours that are easy to tell apart.

/// Linear sRGB of a colour in OKLCH (Ottosson 2020, "A perceptual color space for image
/// processing"): lightness from 0 to 1, chroma from 0, and hue in turns.
///
/// Colours that a screen can't show are clipped.
pub(crate) fn from_oklch(lightness: f64, chroma: f64, hue: f64) -> [f32; 3] {
    unclipped(lightness, chroma, hue).map(|c| c.clamp(0.0, 1.0) as f32)
}

/// Whether a screen can show a colour in OKLCH.
pub(crate) fn fits(lightness: f64, chroma: f64, hue: f64) -> bool {
    unclipped(lightness, chroma, hue)
        .iter()
        .all(|c| (0.0..=1.0).contains(c))
}

fn unclipped(lightness: f64, chroma: f64, hue: f64) -> [f64; 3] {
    let (sin, cos) = libm::sincos(hue * std::f64::consts::TAU);
    let (a, b) = (chroma * cos, chroma * sin);
    let cubed = |x: f64| x * x * x;
    let l = cubed(lightness + 0.396_337_777_4 * a + 0.215_803_757_3 * b);
    let m = cubed(lightness - 0.105_561_345_8 * a - 0.063_854_172_8 * b);
    let s = cubed(lightness - 0.089_484_177_5 * a - 1.291_485_548_0 * b);
    [
        4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s,
        -1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s,
        -0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701_0 * s,
    ]
}

/// `count` colours for a dark background, in linear sRGB. Their hues are evenly spaced. With more
/// than six of them, every second one is darker, so neighbouring hues stay apart.
pub fn distinct(count: u32) -> Vec<[f32; 3]> {
    (0..count)
        .map(|i| {
            let hue = 0.07 + f64::from(i) / f64::from(count);
            let lightness = if count > 6 && i % 2 == 1 { 0.6 } else { 0.78 };
            from_oklch(lightness, 0.16, hue)
        })
        .collect()
}

/// `N` colours all the way around the colour wheel, equally bright, in linear sRGB. For
/// directions.
pub fn wheel<const N: usize>() -> [[f32; 3]; N] {
    std::array::from_fn(|i| from_oklch(0.76, 0.12, 0.07 + i as f64 / N as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_colours_come_out_right() {
        // From the definition of OKLab: white, and pure red as L, C, hue.
        for (lch, rgb) in [
            ((1.0, 0.0, 0.0), [1.0, 1.0, 1.0]),
            ((0.627_955, 0.257_683, 29.233_9 / 360.0), [1.0, 0.0, 0.0]),
        ] {
            let got = from_oklch(lch.0, lch.1, lch.2);
            for (a, b) in got.iter().zip(rgb) {
                assert!((a - b).abs() < 1e-3, "{got:?}, expected {rgb:?}");
            }
        }
    }

    #[test]
    fn colours_differ() {
        for count in 1..=16 {
            let colours = distinct(count);
            for (i, a) in colours.iter().enumerate() {
                for b in &colours[..i] {
                    let apart: f32 = a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum();
                    assert!(apart > 0.08, "{a:?} and {b:?} of {count}");
                }
            }
        }
    }
}
