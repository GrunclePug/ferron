//! Finding things in what was measured.

use std::f64::consts::TAU;

/// The place and height of the peak that the values around number `i` make: that of a parabola
/// through three of them.
pub fn peak_at(values: &[f32], i: usize) -> [f32; 2] {
    let middle = values[i];
    if i == 0 || i + 1 >= values.len() {
        return [i as f32, middle];
    }
    let (before, after) = (values[i - 1], values[i + 1]);
    let bend = before - 2.0 * middle + after;
    if bend >= 0.0 {
        return [i as f32, middle];
    }
    let off = 0.5 * (before - after) / bend;
    [i as f32 + off, middle - 0.25 * (before - after) * off]
}

/// The highest peak, if anything is above 0.
pub fn highest(values: &[f32]) -> Option<[f32; 2]> {
    let (i, &value) = values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    (value > 0.0).then(|| peak_at(values, i))
}

/// The places of all peaks that are higher than `part` of the highest, in order.
pub fn peaks(values: &[f32], part: f32) -> Vec<f32> {
    let least = values.iter().copied().fold(0.0, f32::max) * part;
    (1..values.len().saturating_sub(1))
        .filter(|&i| values[i] > least && values[i] >= values[i - 1] && values[i] > values[i + 1])
        .map(|i| peak_at(values, i)[0])
        .collect()
}

/// How wide the highest peak is at half its height.
pub fn width(values: &[f32]) -> Option<f32> {
    let [_, high] = highest(values)?;
    let top = values
        .iter()
        .position(|v| *v == values.iter().copied().fold(0.0, f32::max))?;
    let half = 0.5 * high;
    // Where a side goes through half the height, on the line between two values.
    let side =
        |inner: usize, outer: usize| (values[inner] - half) / (values[inner] - values[outer]);
    let right = (top..values.len() - 1).find(|&i| values[i + 1] < half)?;
    let left = (1..=top).rev().find(|&i| values[i - 1] < half)?;
    Some(right as f32 + side(right, right + 1) - (left as f32 - side(left, left - 1)))
}

/// The mean over time of something that swings, from times and values. The ends count less, so
/// that it doesn't matter how many swings there are.
pub fn steady(values: &[[f32; 2]]) -> f32 {
    let [value, _] = tone(values, 0.0);
    value
}

/// How much that mean still changes: by how much it is higher in the second half than in the first.
pub fn drift(values: &[[f32; 2]]) -> f32 {
    let (first, second) = values.split_at(values.len() / 2);
    steady(second) - steady(first)
}

/// How strong a tone is in times and values, and by how many turns it is ahead of a cosine. With a
/// frequency of 0 it is the mean.
pub fn tone(values: &[[f32; 2]], frequency: f64) -> [f32; 2] {
    let count = values.len() as f64;
    let mut sums = [0.0; 3];
    for (i, &[time, value]) in values.iter().enumerate() {
        let weight = 1.0 - libm::cos(TAU * (i as f64 + 0.5) / count);
        let (sin, cos) = libm::sincos(TAU * frequency * f64::from(time));
        sums[0] += weight * f64::from(value) * cos;
        sums[1] -= weight * f64::from(value) * sin;
        sums[2] += weight;
    }
    let [cos, sin, all] = sums;
    if all == 0.0 {
        return [0.0; 2];
    }
    if frequency == 0.0 {
        return [(cos / all) as f32, 0.0];
    }
    let strength = 2.0 * libm::hypot(cos, sin) / all;
    [strength as f32, (libm::atan2(sin, cos) / TAU) as f32]
}

/// How strong each frequency is in what an antenna or a microphone got.
#[derive(Debug, Clone)]
pub struct Spectrum {
    range: [f64; 2],
    /// Frequencies and strengths.
    pub lines: Vec<[f32; 2]>,
    pictures: u32,
}

impl Spectrum {
    /// For frequencies from the first to the second.
    pub fn new(range: [f64; 2]) -> Self {
        Self {
            range,
            lines: vec![],
            pictures: 0,
        }
    }

    /// Look again, but not for each picture.
    pub fn follow(&mut self, values: impl FnOnce() -> Vec<[f32; 2]>) {
        const LINES: u32 = 160;
        self.pictures += 1;
        if self.pictures % 24 != 1 {
            return;
        }
        let values = values();
        // Some values for each turn are enough.
        let step = values
            .first()
            .zip(values.last())
            .map_or(1.0, |(a, b)| f64::from(b[0] - a[0]) / values.len() as f64);
        let every = (0.3 / self.range[1] / step).max(1.0) as usize;
        let values: Vec<[f32; 2]> = values.into_iter().step_by(every).collect();
        self.lines = (0..LINES)
            .map(|i| {
                let part = f64::from(i) / f64::from(LINES - 1);
                let frequency = self.range[0] + part * (self.range[1] - self.range[0]);
                [frequency as f32, tone(&values, frequency)[0]]
            })
            .collect();
    }

    /// The strongest frequency, and how wide it is where it has half of its power.
    pub fn strongest(&self) -> Option<[f32; 2]> {
        let power: Vec<f32> = self.lines.iter().map(|line| line[1] * line[1]).collect();
        let [at, _] = highest(&power)?;
        let step = (self.range[1] - self.range[0]) as f32 / (self.lines.len() - 1) as f32;
        Some([self.range[0] as f32 + at * step, width(&power)? * step])
    }
}

/// The same values, but so that the highest is 1.
pub fn normalised(values: &[f32]) -> Vec<f32> {
    let highest = values.iter().copied().fold(f32::MIN_POSITIVE, f32::max);
    values.iter().map(|value| value / highest).collect()
}

/// A point on a line through which a wave goes, as Huygens saw it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wavelet {
    /// Where it is on the line.
    pub at: f64,
    /// How much of the line it stands for, times the strength of the wave there.
    pub weight: f64,
    /// How much further the wave has come than elsewhere.
    pub way: f64,
}

impl Wavelet {
    /// Points on an opening that a wave with a strength of 1 falls straight on.
    pub fn opening(from: f64, to: f64, wave: f64) -> impl Iterator<Item = Self> {
        let count = ((to - from) / wave * 16.0).ceil().max(8.0) as u32;
        let weight = (to - from) / f64::from(count);
        (0..count).map(move |i| Self {
            at: from + (f64::from(i) + 0.5) * weight,
            weight,
            way: 0.0,
        })
    }
}

/// How strong a wave in a plane is at `at`, `ahead` of a line with these points (Rayleigh's and
/// Sommerfeld's first integral, for places that are more than a wave away).
pub fn huygens(wave: f64, points: &[Wavelet], ahead: f64, at: f64) -> f64 {
    let turn = TAU / wave;
    let sum = points.iter().fold([0.0, 0.0], |[x, y], point| {
        let far = libm::hypot(ahead, at - point.at);
        let strength = point.weight * ahead / (far * far.sqrt());
        let phase = turn * (far + point.way);
        [
            x + strength * libm::cos(phase),
            y + strength * libm::sin(phase),
        ]
    });
    libm::hypot(sum[0], sum[1]) / wave.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peaks_are_found_between_cells() {
        // A hill with its top at 7.3 and a smaller one at 21.8.
        let hill = |x: f32, at: f32| libm::expf(-(x - at) * (x - at) / 18.0);
        let values: Vec<f32> = (0..32)
            .map(|x| hill(x as f32, 7.3) + 0.4 * hill(x as f32, 21.8))
            .collect();
        let [at, high] = highest(&values).unwrap();
        assert!(
            (at - 7.3).abs() < 0.02 && (high - 1.0).abs() < 1e-3,
            "{at} {high}"
        );
        let all = peaks(&values, 0.1);
        assert_eq!(all.len(), 2);
        assert!((all[1] - 21.8).abs() < 0.02, "{all:?}");
        // exp(-(x / 3)^2 / 2) is at half its height at 3 sqrt(2 ln 2).
        let wide = width(&values).unwrap();
        assert!((wide - 7.064).abs() < 0.05, "{wide}");
        assert_eq!(highest(&[0.0; 4]), None);
        assert_eq!(peaks(&[], 0.1), [0.0; 0]);
    }

    #[test]
    fn tones_are_found() {
        let wave = |i: u16| {
            let time = f32::from(i) * 0.01;
            let turns = 3.0 * f64::from(time) + 0.2;
            [time, 0.7 + 0.5 * libm::cos(TAU * turns) as f32]
        };
        // That is 12.3 turns.
        let values: Vec<_> = (0..410).map(wave).collect();
        let [strength, phase] = tone(&values, 3.0);
        assert!((strength - 0.5).abs() < 2e-3 && (phase - 0.2).abs() < 2e-3);
        assert!((steady(&values) - 0.7).abs() < 1e-3);
        assert_eq!(steady(&[]), 0.0);
        assert!(drift(&values).abs() < 1e-3);
        let more: Vec<_> = (0..100_u16).map(|i| [0.0, f32::from(i)]).collect();
        assert!((drift(&more) - 50.0).abs() < 1e-3);
    }

    #[test]
    fn a_wide_opening_lets_a_wave_through() {
        // Close behind it and far from its edges, the wave hardly notices the edges.
        let points: Vec<_> = Wavelet::opening(-400.0, 400.0, 1.0).collect();
        let strength = huygens(1.0, &points, 20.0, 0.0);
        assert!((strength - 1.0).abs() < 0.02, "{strength}");
    }
}
