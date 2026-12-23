//! Random numbers that only depend on a seed.

/// PCG32 (O'Neill 2014, "PCG: A Family of Simple Fast Space-Efficient Statistically Good
/// Algorithms for Random Number Generation").
///
/// The same seed and stream give the same numbers on every machine.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    increment: u64,
}

impl Rng {
    /// Start at `seed`. Generators with a different `stream` give unrelated numbers, so each
    /// use can have its own and adding one doesn't change the others. Streams are told apart by
    /// their lower 63 bits.
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Self {
            state: 0,
            increment: (stream << 1) | 1,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        rng.next_u32();
        rng
    }

    /// Any `u32`.
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.increment);
        // Keeping the low 32 bits is part of the algorithm.
        let shuffled = ((((old >> 18) ^ old) >> 27) & 0xffff_ffff) as u32;
        shuffled.rotate_right((old >> 59) as u32)
    }

    /// A number from 0 up to, but not including, 1. All of them are multiples of 2^-24.
    pub fn next_f32(&mut self) -> f32 {
        const STEP: f32 = 1.0 / 16_777_216.0;
        (self.next_u32() >> 8) as f32 * STEP
    }

    /// A whole number below `bound`, each equally likely.
    ///
    /// # Panics
    ///
    /// If `bound` is 0.
    pub fn below(&mut self, bound: u32) -> u32 {
        assert!(bound > 0, "no number is below 0");
        // Skip the first few values, so that what is left divides evenly by `bound`.
        let skip = bound.wrapping_neg() % bound;
        loop {
            let value = self.next_u32();
            if value >= skip {
                return value % bound;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_published_numbers() {
        // `check-pcg32.out` of the reference implementation: seed 42, stream 54.
        let mut rng = Rng::new(42, 54);
        for expected in [
            0xa15c_02b7,
            0x7b47_f409,
            0xba1d_3330,
            0x83d2_f293,
            0xbfa4_784b,
            0xcbed_606e,
        ] {
            assert_eq!(rng.next_u32(), expected);
        }
    }

    #[test]
    fn fractions_fill_the_range_below_one() {
        let mut rng = Rng::new(1, 0);
        let values: Vec<f32> = (0..100_000).map(|_| rng.next_f32()).collect();
        assert!(values.iter().all(|v| (0.0..1.0).contains(v)));
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        assert!((mean - 0.5).abs() < 0.005, "mean {mean}");
    }

    #[test]
    fn whole_numbers_are_equally_likely() {
        let mut rng = Rng::new(7, 3);
        let mut counts = [0_u32; 6];
        for _ in 0..60_000 {
            counts[rng.below(6) as usize] += 1;
        }
        // Four standard deviations of a fair die.
        assert!(
            counts.iter().all(|c| c.abs_diff(10_000) < 366),
            "{counts:?}"
        );
    }
}
