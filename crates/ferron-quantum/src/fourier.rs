//! Fourier's transform on the CPU, with `f64`.

use std::f64::consts::TAU;

use crate::Complex;

/// Transforms of lines with a fixed length, which is a power of two.
#[derive(Clone, Debug)]
pub(crate) struct Fourier {
    /// `exp(-2 pi i n / length)` for half a turn.
    turns: Vec<Complex>,
}

impl Fourier {
    pub fn new(long: usize) -> Self {
        assert!(long.is_power_of_two(), "a power of two");
        let turn = |n: usize| Complex::turned(1.0, -TAU * n as f64 / long as f64);
        Self {
            turns: (0..long / 2).map(turn).collect(),
        }
    }

    /// From places to waves. The first number is their sum.
    pub fn there(&self, line: &mut [Complex]) {
        self.run(line, false);
    }

    /// The way back, so that both together change nothing.
    pub fn back(&self, line: &mut [Complex]) {
        self.run(line, true);
        let by = 1.0 / line.len() as f64;
        line.iter_mut().for_each(|value| *value = *value * by);
    }

    fn run(&self, line: &mut [Complex], back: bool) {
        let long = line.len();
        assert_eq!(long.max(2) / 2, self.turns.len().max(1), "the right length");
        if long == 1 {
            return;
        }
        let bits = long.ilog2();
        for i in 0..long {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if i < j {
                line.swap(i, j);
            }
        }
        let mut half = 1;
        while half < long {
            let apart = long / 2 / half;
            for block in line.chunks_exact_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                for (k, (a, b)) in low.iter_mut().zip(high).enumerate() {
                    let turn = self.turns[k * apart];
                    let turned = *b * if back { turn.conj() } else { turn };
                    *b = *a - turned;
                    *a += turned;
                }
            }
            half *= 2;
        }
    }
}

/// How many radians a wave with this number turns in a length. The second half goes the other way.
pub(crate) fn wave_number(k: usize, long: usize, spacing: f64) -> f64 {
    let turns = if 2 * k < long {
        k as f64
    } else {
        k as f64 - long as f64
    };
    TAU * turns / (long as f64 * spacing)
}

/// Change all lines along an axis of a grid, one after the other. The function gets the number of
/// the first cell of a line, how far apart its cells are, and its values.
pub(crate) fn each_line(
    values: &mut [Complex],
    size: [usize; 3],
    axis: usize,
    mut change: impl FnMut(usize, usize, &mut [Complex]),
) {
    let apart: usize = size[..axis].iter().product();
    let long = size[axis];
    let mut line = vec![Complex::ZERO; long];
    for first in 0..values.len() {
        if !(first / apart).is_multiple_of(long) {
            continue;
        }
        for (i, value) in line.iter_mut().enumerate() {
            *value = values[first + i * apart];
        }
        change(first, apart, &mut line);
        for (i, value) in line.iter().enumerate() {
            values[first + i * apart] = *value;
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::Rng;

    use super::*;

    #[test]
    fn agrees_with_the_sum() {
        let mut rng = Rng::new(9, 0);
        for long in [1, 2, 8, 64] {
            let start: Vec<Complex> = (0..long)
                .map(|_| Complex::new(crate::fraction(&mut rng), crate::fraction(&mut rng)))
                .collect();
            let fourier = Fourier::new(long);
            let mut line = start.clone();
            fourier.there(&mut line);
            for (k, value) in line.iter().enumerate() {
                let turn = |n: usize| -TAU * (k * n % long) as f64 / long as f64;
                let sum: Complex = (0..long)
                    .map(|n| start[n] * Complex::turned(1.0, turn(n)))
                    .sum();
                assert!((sum - *value).size() < 1e-12);
            }
            fourier.back(&mut line);
            for (a, b) in line.iter().zip(&start) {
                assert!((*a - *b).size() < 1e-14);
            }
        }
    }
}
