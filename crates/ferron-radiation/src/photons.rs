//! What a single X-ray or gamma ray does when it meets an atom.

use crate::dice::Dice;
use crate::elements;
use crate::matter::Matter;
use crate::{ELECTRON, HC};

/// The classic cross-section of an electron for soft light, `8 pi / 3 r_e²` \[barn\].
pub const THOMSON: f64 = 0.665_245_873;

/// Klein and Nishina: how large a free electron is for a photon \[barn\].
pub fn klein_nishina(energy: f64) -> f64 {
    let k = energy / ELECTRON;
    if k < 1e-3 {
        return THOMSON * (1.0 - 2.0 * k + 5.2 * k * k);
    }
    let long = 1.0 + 2.0 * k;
    let log = libm::log(long);
    0.75 * THOMSON
        * ((1.0 + k) / (k * k * k) * (2.0 * k * (1.0 + k) / long - log) + log / (2.0 * k)
            - (1.0 + 3.0 * k) / (long * long))
}

/// The same for each unit of solid angle, by the cosine of the angle \[barn\].
pub fn klein_nishina_at(energy: f64, cos: f64) -> f64 {
    let left = compton_share(energy, cos);
    3.0 / (16.0 * std::f64::consts::PI)
        * THOMSON
        * left
        * left
        * (left + 1.0 / left - (1.0 - cos * cos))
}

/// The share of its energy that a photon keeps when an electron turns it.
pub fn compton_share(energy: f64, cos: f64) -> f64 {
    1.0 / (1.0 + energy / ELECTRON * (1.0 - cos))
}

/// The share of its energy that a photon loses on average when an electron turns it.
pub fn compton_loss(energy: f64) -> f64 {
    const STEPS: usize = 40;
    let (mut lost, mut whole) = (0.0, 0.0);
    for i in 0..STEPS {
        let cos = 2.0 * (i as f64 + 0.5) / STEPS as f64 - 1.0;
        let chance = klein_nishina_at(energy, cos);
        whole += chance;
        lost += chance * (1.0 - compton_share(energy, cos));
    }
    lost / whole
}

/// The most that a free electron can take from a photon \[MeV\]: the Compton edge.
pub fn compton_edge(energy: f64) -> f64 {
    energy * (1.0 - compton_share(energy, -1.0))
}

/// What came of a photon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    /// It goes on in another direction, with all of its energy.
    Turned { cos: f64 },
    /// It goes on with less energy, and an electron takes the rest.
    Compton { cos: f64, left: f64 },
    /// It is gone. An electron took its energy without `bound`, and an X-ray with `xray` may follow.
    /// The rest stays with the atom.
    Swallowed { bound: f64, xray: f64 },
    /// An electron and a positron, with this share of what is left after their mass for the electron.
    Pair { share: f64 },
}

/// Let a photon do one of its things: `fate` is its place in [`Matter::photon_rates`].
pub fn meet(matter: &Matter, fate: usize, energy: f64, dice: &mut Dice) -> Outcome {
    let element = elements::element(matter.choose(fate, energy, dice.roll()));
    match fate {
        0 => Outcome::Turned {
            cos: coherent(element, energy, dice),
        },
        1 => loop {
            let (cos, left) = compton(energy, dice);
            // Electrons that would get too little to leave their atom stay, and the photon goes on
            // as if nothing had happened.
            let momentum = ((1.0 - cos) / 2.0).max(0.0).sqrt() * energy / HC;
            let free = element.scattering.at(momentum.max(1e5)) / f64::from(element.number);
            if dice.roll() < free || energy > 2.0 {
                return Outcome::Compton { cos, left };
            }
        },
        2 => {
            let shell = &element.shell;
            if energy <= shell.edge || dice.roll() > shell.share {
                return Outcome::Swallowed {
                    bound: 0.0,
                    xray: 0.0,
                };
            }
            let mut xray = 0.0;
            if dice.roll() < shell.light {
                let mut left = dice.roll();
                for line in &shell.lines {
                    xray = line[0];
                    left -= line[1];
                    if left <= 0.0 {
                        break;
                    }
                }
            }
            Outcome::Swallowed {
                bound: shell.edge,
                xray,
            }
        }
        _ => {
            // The nucleus is hidden by its electrons at high energies. Just above the threshold,
            // every share is about as likely.
            let over = 1.0 - 2.0 * ELECTRON / energy;
            let hidden = over * over;
            let share = loop {
                let share = dice.roll();
                if dice.roll() < 1.0 - 4.0 / 3.0 * hidden * share * (1.0 - share) {
                    break share;
                }
            };
            Outcome::Pair { share }
        }
    }
}

/// Turn a photon at a free electron: the cosine, and the energy it keeps (Klein and Nishina, sampled
/// like Butcher and Messel did in 1960).
pub fn compton(energy: f64, dice: &mut Dice) -> (f64, f64) {
    let k = energy / ELECTRON;
    let least = 1.0 / (1.0 + 2.0 * k);
    let logs = -libm::log(least);
    let squares = 0.5 * (1.0 - least * least);
    loop {
        let share = if dice.roll() * (logs + squares) < logs {
            libm::exp(-logs * dice.roll())
        } else {
            (least * least + (1.0 - least * least) * dice.roll()).sqrt()
        };
        let t = (1.0 - share) / (k * share);
        let sin2 = t * (2.0 - t);
        if dice.roll() < 1.0 - share * sin2 / (1.0 + share * share) {
            return (1.0 - t, share * energy);
        }
    }
}

/// Turn a photon at a whole atom, whose electrons scatter together at small angles only.
fn coherent(element: &elements::Element, energy: f64, dice: &mut Dice) -> f64 {
    let largest = energy / HC;
    loop {
        let momentum = element.momentum(largest, dice.roll());
        let half = momentum / largest;
        let cos = 1.0 - 2.0 * half * half;
        if dice.roll() < 0.5 * (1.0 + cos * cos) {
            return cos;
        }
    }
}

/// The cosine for something sent out by a fast electron: evenly to all sides as the electron sees it.
/// It says well where light from braking, pairs, and electrons from the photoelectric effect go.
pub fn ahead(energy: f64, dice: &mut Dice) -> f64 {
    let whole = energy + ELECTRON;
    let beta = (energy * (energy + 2.0 * ELECTRON)).sqrt() / whole;
    let u = 2.0 * dice.roll() - 1.0;
    (u + beta) / (1.0 + u * beta)
}
