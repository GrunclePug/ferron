//! Colour maps: from a number to a colour, so that equal steps of the number look equally large.
//!
//! They are paths through OKLCH (Ottosson 2020) along which the lightness changes at a constant
//! rate, with as much colour as they ask for and a screen can show.

use crate::palette::{fits, from_oklch};
use crate::spectrum::{BlackbodyLut, xyz_to_rec709_soft};

/// How many colours a [`Map`] has.
pub const MAP_LEN: usize = 256;

/// Colours from the lowest number to the highest, in linear sRGB. The last part is not used.
pub type Map = [[f32; 4]; MAP_LEN];

/// A colour on the way: lightness, chroma, and hue in turns.
type Stop = [f64; 3];

/// For amounts, such as a speed: from nearly black over blue and green to a pale yellow.
pub fn rising() -> Map {
    along(&[
        [0.13, 0.03, 0.78],
        [0.34, 0.15, 0.75],
        [0.55, 0.13, 0.62],
        [0.76, 0.17, 0.42],
        [0.97, 0.12, 0.29],
    ])
}

/// For heat: from nearly black over red and orange to a pale yellow.
pub fn embers() -> Map {
    along(&[
        [0.12, 0.03, 0.83],
        [0.33, 0.14, 0.97],
        [0.54, 0.20, 1.07],
        [0.76, 0.17, 1.17],
        [0.97, 0.10, 1.29],
    ])
}

/// For numbers with a sign, such as which way something turns: blue below zero, orange above, and
/// nearly black in the middle.
pub fn around_dark() -> Map {
    both_ways([0.13, 0.0, 0.7], [0.50, 0.17, 0.72], [0.87, 0.10, 0.57], {
        [[0.50, 0.17, 0.08], [0.87, 0.14, 0.21]]
    })
}

/// The same on a light ground: blue below the middle, red above, and nearly white in between.
pub fn around_light() -> Map {
    both_ways([0.95, 0.01, 0.2], [0.66, 0.14, 0.68], [0.36, 0.13, 0.73], {
        [[0.66, 0.17, 0.09], [0.36, 0.15, 0.06]]
    })
}

/// The light of something black that glows, from 0 kelvin to `hottest`. At `usual` kelvin it is as
/// bright as white. Hotter things are far brighter than that, and colder ones far darker.
pub fn glowing(hottest: f64, usual: f64) -> Map {
    let light = BlackbodyLut::build();
    let white = light.sample_xyz(usual)[1];
    std::array::from_fn(|i| {
        let kelvin = hottest * i as f64 / (MAP_LEN - 1) as f64;
        let [r, g, b] = xyz_to_rec709_soft(light.sample_xyz(kelvin).map(|part| part / white))
            .map(|part| part as f32);
        [r, g, b, 0.0]
    })
}

/// Half of the map leads from the middle over two stops to its low end, the other to its high end.
fn both_ways(middle: Stop, low: Stop, lowest: Stop, high: [Stop; 2]) -> Map {
    // The middle has hardly any colour, so its hue is free.
    let from = |stop: Stop| [middle[0], middle[1], stop[2]];
    let low = along(&[from(low), low, lowest]);
    let high = along(&[from(high[0]), high[0], high[1]]);
    std::array::from_fn(|i| {
        let off = 2 * i as i32 - (MAP_LEN as i32 - 1);
        (if off < 0 { &low } else { &high })[off.unsigned_abs() as usize]
    })
}

/// Colours at equal distances from the first to the last stop.
fn along(stops: &[Stop]) -> Map {
    std::array::from_fn(|i| {
        let at = i as f64 / (MAP_LEN - 1) as f64 * (stops.len() - 1) as f64;
        let before = (at as usize).min(stops.len() - 2);
        let part = at - before as f64;
        // Smooth in chroma and hue, so that the stops can't be seen.
        let [from, to] = [stops[before], stops[before + 1]];
        let between = |k: usize| from[k] + (to[k] - from[k]) * part;
        let [lightness, wanted, hue] = [between(0), between(1), between(2)];
        // Less colour if a screen can't show that much, but never another lightness.
        let mut chroma = wanted;
        if !fits(lightness, chroma, hue) {
            let mut least = 0.0;
            for _ in 0..30 {
                let half = 0.5 * (least + chroma);
                if fits(lightness, half, hue) {
                    least = half;
                } else {
                    chroma = half;
                }
            }
            chroma = least;
        }
        let [r, g, b] = from_oklch(lightness, chroma, hue);
        [r, g, b, 0.0]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lightness in OKLab, from linear sRGB.
    fn lightness([r, g, b, _]: [f32; 4]) -> f64 {
        let [r, g, b] = [r, g, b].map(f64::from);
        let l = libm::cbrt(0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_994_9 * b);
        let m = libm::cbrt(0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b);
        let s = libm::cbrt(0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b);
        0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s
    }

    #[test]
    fn equal_steps_look_equally_large() {
        for (name, map) in [("rising", rising()), ("embers", embers())] {
            let first = lightness(map[0]);
            let step = (lightness(map[MAP_LEN - 1]) - first) / (MAP_LEN - 1) as f64;
            assert!(step > 0.003, "{name}: {step}");
            for (i, colour) in map.iter().enumerate() {
                let off = lightness(*colour) - (first + step * i as f64);
                assert!(off.abs() < 0.006, "{name} at {i}: {off}");
            }
        }
    }

    #[test]
    fn hot_things_glow_red_then_yellow_then_white() {
        let map = glowing(6500.0, 1800.0);
        let at = |kelvin: f64| map[(kelvin / 6500.0 * (MAP_LEN - 1) as f64) as usize];
        // Wien's law for the red end of the light: exp(14388 / 0.6 * (1 / 1200 - 1 / 1800)) = 780
        // times as dark, with all of the light a bit less than that.
        let bright = |[r, g, b, _]: [f32; 4]| 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let ratio = bright(at(1800.0)) / bright(at(1200.0));
        assert!((400.0..1100.0).contains(&ratio), "{ratio}");
        let green = |kelvin| at(kelvin)[1] / at(kelvin)[0];
        println!("{} {} {}", green(1000.0), green(1800.0), green(6000.0));
        assert!(green(1000.0) < 0.3 && green(1800.0) < 0.5 && green(6000.0) > 0.85);
    }

    #[test]
    fn both_sides_are_as_light_as_each_other() {
        for (name, map) in [("dark", around_dark()), ("light", around_light())] {
            for i in 0..MAP_LEN / 2 {
                let [low, high] = [map[i], map[MAP_LEN - 1 - i]].map(lightness);
                assert!((low - high).abs() < 0.01, "{name} at {i}: {low} and {high}");
                let [blue, warm] = [map[i], map[MAP_LEN - 1 - i]];
                assert!(
                    blue[2] >= blue[0] && warm[0] >= warm[2],
                    "{name}: {blue:?} {warm:?}"
                );
            }
        }
    }
}
