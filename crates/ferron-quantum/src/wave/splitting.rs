//! How to take a step with motion and potential one after the other.

/// How a time step is put together from motion without forces and forces without motion. Each
/// part is exact, and each keeps the total chance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Splitting {
    /// Half of the potential, the motion, and the other half (Strang, 1968). The error of a step
    /// grows with the third power of its length.
    #[default]
    Strang,
    /// Three steps of Strang's, the middle one backwards in time (Yoshida, 1990). The error grows
    /// with the fifth power.
    Yoshida,
    /// Six motions with numbers that make the error as small as possible (Blanes and Moan, 2002).
    /// Also the fifth power, and much smaller.
    BlanesMoan,
    /// Two motions, and in the middle a potential that is corrected by its own slope (Chin and
    /// Chen, 2002). Also the fifth power. The potential has to be smooth.
    Chin,
}

/// A part of a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Op {
    /// The potential for this share of a step, and this much of the correction by its slope.
    Kick { share: f64, slope: f64 },
    /// The motion for this share.
    Move(f64),
}

impl Splitting {
    /// Whether it is made of whole steps of Strang's, so that the parts can be more than two.
    pub(crate) fn is_composed(self) -> bool {
        matches!(self, Self::Strang | Self::Yoshida)
    }

    /// How many motions there are in a step. That is what takes most of the time.
    pub fn motions(self) -> u32 {
        match self {
            Self::Strang => 1,
            Self::Yoshida => 3,
            Self::BlanesMoan => 6,
            Self::Chin => 2,
        }
    }

    /// The parts of a step, from the first potential to the last one.
    pub(crate) fn ops(self) -> Vec<Op> {
        let half: Vec<[f64; 2]> = match self {
            // Pairs of potential and motion, up to the middle.
            Self::Strang => vec![[0.5, 1.0]],
            Self::Yoshida => {
                let one = 1.0 / (2.0 - libm::cbrt(2.0));
                let back = 1.0 - 2.0 * one;
                vec![[0.5 * one, one], [0.5 * (one + back), back]]
            }
            Self::BlanesMoan => {
                let b = [
                    0.082_984_406_417_405_2,
                    0.396_309_801_498_368,
                    -0.039_056_304_922_348_6,
                ];
                let a = [0.245_298_957_184_271, 0.604_872_665_711_080];
                let last = 0.5 - a[0] - a[1];
                let middle = 1.0 - 2.0 * (b[0] + b[1] + b[2]);
                return palindrome(&[[b[0], a[0]], [b[1], a[1]], [b[2], last]], middle, 0.0);
            }
            Self::Chin => return palindrome(&[[1.0 / 6.0, 0.5]], 2.0 / 3.0, 1.0 / 48.0),
        };
        // An odd number of motions, with one in the middle.
        let kick = |share| Op::Kick { share, slope: 0.0 };
        let mut ops: Vec<Op> = half
            .iter()
            .flat_map(|[b, a]| [kick(*b), Op::Move(*a)])
            .collect();
        let back: Vec<Op> = ops[..ops.len() - 1].iter().rev().copied().collect();
        ops.extend(back);
        ops
    }
}

/// The same parts forwards and backwards around a potential in the middle.
fn palindrome(half: &[[f64; 2]], middle: f64, slope: f64) -> Vec<Op> {
    let mut ops: Vec<Op> = half
        .iter()
        .flat_map(|[b, a]| {
            let share = *b;
            [Op::Kick { share, slope: 0.0 }, Op::Move(*a)]
        })
        .collect();
    let back: Vec<Op> = ops.iter().rev().copied().collect();
    let share = middle;
    ops.push(Op::Kick { share, slope });
    ops.extend(back);
    ops
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_add_up_to_a_step() {
        for splitting in [
            Splitting::Strang,
            Splitting::Yoshida,
            Splitting::BlanesMoan,
            Splitting::Chin,
        ] {
            let ops = splitting.ops();
            let [mut kicks, mut moves, mut motions] = [0.0, 0.0, 0.0];
            for op in &ops {
                match op {
                    Op::Kick { share, .. } => kicks += share,
                    Op::Move(share) => {
                        moves += share;
                        motions += 1.0;
                    }
                }
            }
            assert!((kicks - 1.0_f64).abs() < 1e-14, "{splitting:?}: {kicks}");
            assert!((moves - 1.0_f64).abs() < 1e-14, "{splitting:?}: {moves}");
            assert!(motions == f64::from(splitting.motions()));
            let back: Vec<Op> = ops.iter().rev().copied().collect();
            assert_eq!(ops, back, "the same forwards and backwards");
        }
    }
}
