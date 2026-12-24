//! Colours for numbers: how strong a wave is and which way it swings, how warm something is.
//!
//! They are made in OKLCH, so that equal steps look equally large.

use crate::palette::from_oklch;

/// How many colours a ramp has.
pub const RAMP: usize = 256;

/// Linear sRGB colours from the lowest number to the highest.
pub type Ramp = [[f32; 3]; RAMP];

/// For numbers that swing around zero: one colour below, another above, and dark in between, so
/// that still places stay dark. Hues are in turns.
pub fn swinging(below: f64, above: f64) -> Ramp {
    std::array::from_fn(|i| {
        let at = (i as f64 + 0.5) / (RAMP as f64 / 2.0) - 1.0;
        let strength = at.abs();
        let hue = if at < 0.0 { below } else { above };
        // Pale at the very end, where a screen has no stronger colour.
        let chroma = 0.012 + 0.45 * strength * (1.0 - 0.72 * strength);
        from_oklch(0.13 + 0.8 * libm::pow(strength, 0.85), chroma, hue)
    })
}

/// Blue and orange, for pressure and for water.
pub fn sound() -> Ramp {
    swinging(0.7, 0.165)
}

/// Violet and green, for electric and magnetic fields.
pub fn light() -> Ramp {
    swinging(0.83, 0.42)
}

/// From black over purple, red and orange to a pale yellow, as things get warmer.
pub fn heat() -> Ramp {
    std::array::from_fn(|i| {
        let at = (i as f64 + 0.5) / RAMP as f64;
        // Hues go up from purple, past red, to yellow.
        let hue = 0.8 + 0.49 * libm::pow(at, 1.15);
        let chroma = 0.21 * libm::pow(4.0 * at * (1.0 - at), 0.55) + 0.02;
        from_oklch(0.12 + 0.85 * at, chroma, hue)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How bright a colour is.
    fn luminance([r, g, b]: [f32; 3]) -> f32 {
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    #[test]
    fn ramps_get_brighter_all_the_way() {
        for (name, ramp) in [("sound", sound()), ("light", light()), ("heat", heat())] {
            let up = if name == "heat" {
                &ramp[..]
            } else {
                &ramp[RAMP / 2..]
            };
            for pair in up.windows(2) {
                assert!(luminance(pair[1]) > luminance(pair[0]), "{name}: {pair:?}");
            }
            assert!(
                luminance(up[0]) < 0.01 && luminance(up[up.len() - 1]) > 0.5,
                "{name}"
            );
        }
        for ramp in [sound(), light()] {
            let down = &ramp[..RAMP / 2];
            for (below, above) in down.iter().rev().zip(&ramp[RAMP / 2..]) {
                // Both sides are about as bright, so neither looks stronger.
                let [a, b] = [below, above].map(|c| luminance(*c));
                assert!((a - b).abs() < 0.03 + 0.25 * b, "{below:?} {above:?}");
            }
        }
    }
}
