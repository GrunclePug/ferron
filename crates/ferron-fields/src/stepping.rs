//! Steps in time for things that spread, such as heat, made of many stages.
//!
//! The stages of a step form a polynomial of the rates on the grid. Euler's method has the same
//! factor in all of them, and gets as far as there are stages. With those of Legendre's or
//! Gegenbauer's polynomials, a step gets as far as about a quarter of the square of their number.

/// How a step in time is taken. All three give the same for short steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stepping {
    /// As many simple steps as it takes (Euler).
    Simple,
    /// Stages after Legendre's polynomials (RKL2, Meyer, Balsara and Aslam 2014).
    Legendre,
    /// Stages after Gegenbauer's polynomials (RKG2, Skaras et al. 2021). They need a few more, and
    /// damp what is too fast for the step better.
    #[default]
    Gegenbauer,
}

/// How a stage is made of the last one, the one before it, and their rates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Part {
    pub last: f64,
    pub older: f64,
    /// In time steps.
    pub step: f64,
    pub first: f64,
}

/// The stages of a step that is `long` times as long as the longest simple one.
pub(crate) fn parts(stepping: Stepping, long: f64) -> Vec<Part> {
    // An odd number damps the shortest waves.
    let odd = |stages: f64| (stages.ceil() as u32 / 2 * 2 + 1).max(3);
    // `a` is the share of the first rate that the last stage already has.
    let part = |last: f64, older: f64, step: f64, a: f64| Part {
        last,
        older,
        step,
        first: -a * step,
    };
    match stepping {
        Stepping::Simple => {
            let many = long.ceil().max(1.0);
            // Each of them is a first stage.
            vec![part(0.0, 0.0, 1.0 / many, 0.0); many as usize]
        }
        Stepping::Legendre => {
            let stages = odd((libm::sqrt(9.0 + 16.0 * long) - 1.0) / 2.0);
            let s = f64::from(stages);
            let w = 4.0 / (s * s + s - 2.0);
            let b = |j: u32| {
                let j = f64::from(j.max(2));
                (j * j + j - 2.0) / (2.0 * j * (j + 1.0))
            };
            let mut parts = vec![part(0.0, 0.0, b(1) * w, 0.0)];
            parts.extend((2..=stages).map(|j| {
                let i = f64::from(j);
                let last = (2.0 * i - 1.0) / i * b(j) / b(j - 1);
                let older = -(i - 1.0) / i * b(j) / b(j - 2);
                part(last, older, last * w, 1.0 - b(j - 1))
            }));
            parts
        }
        Stepping::Gegenbauer => {
            let stages = odd((libm::sqrt(25.0 + 24.0 * long) - 3.0) / 2.0);
            let s = f64::from(stages);
            let w = 6.0 / ((s + 4.0) * (s - 1.0));
            let b = |j: u32| match j {
                0 => 1.0,
                1 => 1.0 / 3.0,
                _ => {
                    let j = f64::from(j);
                    4.0 * (j - 1.0) * (j + 4.0) / (3.0 * j * (j + 1.0) * (j + 2.0) * (j + 3.0))
                }
            };
            let mut parts = vec![
                part(0.0, 0.0, w, 0.0),
                // The first stage counts as the one before the last.
                part(0.5, -0.1, 0.5 * w, 0.0),
            ];
            parts.extend((3..=stages).map(|j| {
                let i = f64::from(j);
                let last = (2.0 + 1.0 / i) * b(j) / b(j - 1);
                let older = -(1.0 / i + 1.0) * b(j) / b(j - 2);
                // Gegenbauer's polynomial at 1, for the stage before.
                let end = i * (i + 1.0) / 2.0;
                part(last, older, last * w, 1.0 - end * b(j - 1))
            }));
            parts
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a step makes of something that would fade as `exp(-rate)` in it.
    fn after(parts: &[Part], simple: bool, rate: f64) -> f64 {
        if simple {
            return parts.iter().fold(1.0, |x, part| x - part.step * rate * x);
        }
        let mut last = 1.0 - parts[0].step * rate;
        let mut older = 1.0;
        for part in &parts[1..] {
            let next = 1.0 + part.last * (last - 1.0) + part.older * (older - 1.0)
                - rate * (part.step * last + part.first);
            older = last;
            last = next;
        }
        last
    }

    #[test]
    fn steps_are_exact_for_slow_and_stable_for_fast_changes() {
        for stepping in [Stepping::Simple, Stepping::Legendre, Stepping::Gegenbauer] {
            for long in [0.5, 1.0, 3.0, 40.0, 900.0, 5000.0] {
                let parts = parts(stepping, long);
                let simple = stepping == Stepping::Simple;
                // Nothing on the grid changes faster than this.
                let fastest = 2.0 * long;
                let mut worst: f64 = 0.0;
                for i in 0..=1000 {
                    let rate = fastest * f64::from(i) / 1000.0;
                    worst = worst.max(after(&parts, simple, rate).abs());
                }
                // Twice as short, eight times as exact, for a method of second order.
                let off =
                    [0.02, 0.01].map(|rate| (after(&parts, simple, rate) - libm::exp(-rate)).abs());
                println!(
                    "{stepping:?}, {long}: {} stages, at most {worst:.4}, off by {:.1e} and {:.1e}",
                    parts.len(),
                    off[0],
                    off[1]
                );
                assert!(worst < 1.0 + 1e-9);
                assert!(simple || (off[0] < 1.5e-6 && off[1] < off[0] / 6.0));
            }
        }
    }
}
