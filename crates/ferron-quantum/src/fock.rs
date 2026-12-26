//! States with a whole number of photons in each mode, written out in full. A mode is one way
//! that light can go, with one polarisation.
//!
//! Parts of an experiment act on one or two modes at a time. This is simple and exact, and it is
//! the reference for [`Table`](crate::Table), which is faster and never writes the state out.

use std::collections::BTreeMap;

use ferron_core::Rng;

use crate::Complex;

/// A sum of ways to share photons out between modes, each with its amplitude.
#[derive(Clone, Debug, PartialEq)]
pub struct Fock {
    modes: usize,
    /// How many photons are in each mode, and the amplitude for that.
    terms: BTreeMap<Vec<u8>, Complex>,
}

impl Fock {
    /// No photons in `modes` modes.
    pub fn dark(modes: usize) -> Self {
        Self {
            modes,
            terms: BTreeMap::from([(vec![0; modes], Complex::ONE)]),
        }
    }

    /// A sum of products of photons that are put into modes, each with its amplitude. The result
    /// has a total chance of one.
    ///
    /// # Panics
    ///
    /// If a mode doesn't exist, or nothing is left of the sum.
    pub fn sum(modes: usize, products: &[(Complex, &[usize])]) -> Self {
        let mut state = Self {
            modes,
            terms: BTreeMap::new(),
        };
        for (amplitude, product) in products {
            let mut photons = vec![0_u8; modes];
            let mut amplitude = *amplitude;
            for mode in *product {
                photons[*mode] += 1;
                amplitude = amplitude * libm::sqrt(f64::from(photons[*mode]));
            }
            *state.terms.entry(photons).or_default() += amplitude;
        }
        let total = state.total();
        assert!(total > 0.0, "a state with something in it");
        state.scale(1.0 / libm::sqrt(total));
        state
    }

    /// How many modes there are.
    pub fn modes(&self) -> usize {
        self.modes
    }

    /// All ways to share the photons out, with their amplitudes.
    pub fn terms(&self) -> impl Iterator<Item = (&[u8], Complex)> {
        self.terms.iter().map(|(photons, a)| (&photons[..], *a))
    }

    /// The sum of all chances.
    pub fn total(&self) -> f64 {
        self.terms.values().map(|a| a.power()).sum()
    }

    fn scale(&mut self, by: f64) {
        for amplitude in self.terms.values_mut() {
            *amplitude = *amplitude * by;
        }
    }

    /// Another mode without photons. Returns its number.
    pub fn add_mode(&mut self) -> usize {
        let old = std::mem::take(&mut self.terms);
        self.terms = old
            .into_iter()
            .map(|(mut photons, a)| {
                photons.push(0);
                (photons, a)
            })
            .collect();
        self.modes += 1;
        self.modes - 1
    }

    /// Turn the phase of a mode by an angle for each photon in it.
    pub fn shift(&mut self, mode: usize, angle: f64) {
        for (photons, amplitude) in &mut self.terms {
            *amplitude = *amplitude * Complex::turned(1.0, angle * f64::from(photons[mode]));
        }
    }

    /// Let two modes meet: a photon in `modes[0]` gets the amplitudes `by[0]` to end up in the first
    /// and in the second, and one in `modes[1]` those in `by[1]`. The matrix has to be unitary.
    ///
    /// # Panics
    ///
    /// If both modes are the same one.
    pub fn mix(&mut self, modes: [usize; 2], by: [[Complex; 2]; 2]) {
        assert_ne!(modes[0], modes[1], "two modes");
        let mut mixed: BTreeMap<Vec<u8>, Complex> = BTreeMap::new();
        for (photons, amplitude) in std::mem::take(&mut self.terms) {
            let [a, b] = modes.map(|mode| photons[mode]);
            // Each product of a's and b's becomes (u a + v b)^a (x a + y b)^b.
            for i in 0..=a {
                for j in 0..=b {
                    let mut way = amplitude * (choose(a, i) * choose(b, j));
                    for (part, count) in [
                        (by[0][0], i),
                        (by[0][1], a - i),
                        (by[1][0], j),
                        (by[1][1], b - j),
                    ] {
                        way = (0..count).fold(way, |way, _| way * part);
                    }
                    if way == Complex::ZERO {
                        continue;
                    }
                    let first = i + j;
                    let second = a + b - first;
                    let root = libm::sqrt(
                        factorial(first) * factorial(second) / (factorial(a) * factorial(b)),
                    );
                    let mut after = photons.clone();
                    after[modes[0]] = first;
                    after[modes[1]] = second;
                    *mixed.entry(after).or_default() += way * root;
                }
            }
        }
        mixed.retain(|_, amplitude| amplitude.power() > 1e-40);
        self.terms = mixed;
    }

    /// A beam splitter that sends the part `reflects` of the light on to the other mode, turned by
    /// a quarter of a wave.
    pub fn split(&mut self, modes: [usize; 2], reflects: f64) {
        let through = Complex::from(libm::sqrt(1.0 - reflects));
        let back = Complex::new(0.0, libm::sqrt(reflects));
        self.mix(modes, [[through, back], [back, through]]);
    }

    /// Let only the part `passes` of the light in a mode go on. The rest ends up in a new mode, so
    /// nothing gets lost from the state. Returns that mode.
    pub fn lose(&mut self, mode: usize, passes: f64) -> usize {
        let away = self.add_mode();
        self.split([mode, away], 1.0 - passes);
        away
    }

    /// The chance that `count` says yes to how many photons are in each mode.
    pub fn chance(&self, count: impl Fn(&[u8]) -> bool) -> f64 {
        self.terms()
            .filter(|(photons, _)| count(photons))
            .map(|(_, amplitude)| amplitude.power())
            .sum()
    }

    /// The mean number of photons in a mode.
    pub fn mean(&self, mode: usize) -> f64 {
        self.terms()
            .map(|(photons, a)| f64::from(photons[mode]) * a.power())
            .sum()
    }

    /// Count the photons in all modes once. All chances are exact.
    pub fn count(&self, rng: &mut Rng) -> Vec<u8> {
        let mut left = crate::fraction(rng) * self.total();
        let mut last = vec![0; self.modes];
        for (photons, amplitude) in self.terms() {
            left -= amplitude.power();
            last = photons.to_vec();
            if left < 0.0 {
                break;
            }
        }
        last
    }
}

/// `n!`
pub(crate) fn factorial(n: u8) -> f64 {
    (1..=n).map(f64::from).product()
}

fn choose(n: u8, k: u8) -> f64 {
    factorial(n) / (factorial(k) * factorial(n - k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permanent;

    /// Beam splitters everywhere, and how one photon from each mode is shared out by them.
    fn network(modes: usize, rng: &mut Rng, state: &mut Fock) -> Vec<Complex> {
        let mut one: Vec<Complex> = (0..modes * modes)
            .map(|i| Complex::from(f64::from(u8::from(i % (modes + 1) == 0))))
            .collect();
        for layer in 0..modes {
            for a in (layer % 2..modes - 1).step_by(2) {
                let reflects = crate::fraction(rng);
                let angle = 6.0 * crate::fraction(rng);
                state.split([a, a + 1], reflects);
                state.shift(a, angle);
                for from in 0..modes {
                    let [x, y] = [a, a + 1].map(|mode| one[from * modes + mode]);
                    let through = Complex::from(libm::sqrt(1.0 - reflects));
                    let back = Complex::new(0.0, libm::sqrt(reflects));
                    one[from * modes + a] = (x * through + y * back) * Complex::turned(1.0, angle);
                    one[from * modes + a + 1] = x * back + y * through;
                }
            }
        }
        one
    }

    #[test]
    fn amplitudes_are_permanents() {
        let mut rng = Rng::new(4, 0);
        let modes = 6;
        let from = [0, 1, 1, 4];
        let mut state = Fock::sum(modes, &[(Complex::ONE, &from)]);
        let one = network(modes, &mut rng, &mut state);
        println!(
            "{} ways to share out 4 photons, chances add up to 1 - {:e}",
            state.terms().count(),
            1.0 - state.total()
        );
        assert!((state.total() - 1.0).abs() < 1e-13);
        assert_eq!(state.terms().count(), 126);
        for (photons, amplitude) in state.terms() {
            let to: Vec<usize> = (0..modes)
                .flat_map(|mode| vec![mode; usize::from(photons[mode])])
                .collect();
            let matrix: Vec<Complex> = from
                .iter()
                .flat_map(|a| to.iter().map(move |b| a * modes + b))
                .map(|place| one[place])
                .collect();
            let several: f64 = photons.iter().map(|n| factorial(*n)).product();
            let expected = permanent(&matrix, 4) * (1.0 / libm::sqrt(2.0 * several));
            assert!((amplitude - expected).size() < 1e-14);
        }
    }

    #[test]
    fn two_photons_leave_a_splitter_together() {
        let mut state = Fock::sum(2, &[(Complex::ONE, &[0, 1])]);
        state.split([0, 1], 0.5);
        assert!(state.chance(|n| n == [1, 1]) < 1e-30);
        assert!((state.chance(|n| n == [2, 0]) - 0.5).abs() < 1e-14);
    }

    #[test]
    fn lost_photons_are_somewhere() {
        let mut state = Fock::sum(1, &[(Complex::ONE, &[0, 0, 0])]);
        let away = state.lose(0, 0.7);
        assert!((state.total() - 1.0).abs() < 1e-14);
        assert!((state.mean(0) - 2.1).abs() < 1e-13);
        assert!((state.mean(away) - 0.9).abs() < 1e-13);
        // Each of them takes its chance alone.
        assert!((state.chance(|n| n[0] == 3) - 0.343).abs() < 1e-14);
        let mut rng = Rng::new(8, 0);
        let kept: u32 = (0..20_000)
            .map(|_| u32::from(state.count(&mut rng)[0]))
            .sum();
        // Four standard deviations.
        assert!((f64::from(kept) / 20_000.0 - 2.1).abs() < 4.0 * libm::sqrt(0.63 / 20_000.0));
    }
}
