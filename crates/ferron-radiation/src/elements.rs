//! Tables for the elements: how likely photons do what, and what electrons lose to light.
//!
//! They are EPDL97, EEDL and the lines of Elam, Ravel and Sieber, thinned out by `data/elements.py`.

use std::sync::LazyLock;

/// Shares of the energy at which the shapes of spectra are given.
pub const SHARES: [f64; 9] = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0];

/// Points with straight lines between them on logarithmic scales. An edge is two points above each
/// other.
#[derive(Clone, Debug, Default)]
pub struct Curve {
    /// Logarithms.
    points: Vec<[f64; 2]>,
}

impl Curve {
    pub fn read<'a>(words: impl Iterator<Item = &'a str>) -> Self {
        let points = words
            .map(|word| {
                let (x, y) = word.split_once(':').expect("a point has two numbers");
                [x, y].map(|v| libm::log(v.parse::<f64>().expect("it is a number")))
            })
            .collect();
        Self { points }
    }

    /// The value at `x`, or 0 below the first point. Beyond the last one it goes on as before.
    pub fn at(&self, x: f64) -> f64 {
        let x = libm::log(x);
        let above = self.points.partition_point(|point| point[0] <= x);
        if above == 0 {
            return 0.0;
        }
        let above = above.min(self.points.len() - 1);
        let ([x0, y0], [x1, y1]) = (self.points[above - 1], self.points[above]);
        if x1 == x0 {
            return libm::exp(y1);
        }
        libm::exp(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    }

    /// Where its points are.
    pub fn places(&self) -> impl Iterator<Item = f64> {
        self.points.iter().map(|point| libm::exp(point[0]))
    }
}

/// The innermost shell, and the X-rays that an atom may send out when it lost an electron there.
#[derive(Clone, Debug, Default)]
pub struct InnerShell {
    /// What it takes to free an electron \[MeV\].
    pub edge: f64,
    /// How often an X-ray comes out, instead of another electron.
    pub light: f64,
    /// Share of the photoelectric effect that happens here, above the edge.
    pub share: f64,
    /// Energy \[MeV\] and share of each line.
    pub lines: Vec<[f64; 2]>,
}

/// One of the elements 1 to 92. Chances are in barn for each atom, and energies in MeV.
#[derive(Clone, Debug, Default)]
pub struct Element {
    pub number: u32,
    /// Atomic weight \[g/mol\].
    pub weight: f64,
    pub shell: InnerShell,
    /// Scattering off the whole atom, without losing energy (Rayleigh).
    pub coherent: Curve,
    /// Scattering off one electron (Compton).
    pub incoherent: Curve,
    pub photoelectric: Curve,
    /// Pairs at the nucleus, and at electrons.
    pub pairs: [Curve; 2],
    /// By the sine of half the angle over the wavelength \[1/cm\]: how much electrons scatter together,
    /// as a number of electrons.
    pub form_factor: Curve,
    /// By the same: how many electrons can be knocked out.
    pub scattering: Curve,
    /// What an electron loses to light on its way \[MeV barn\].
    pub braking: Curve,
    /// Electrons that free one from the innermost shell.
    pub freeing: Curve,
    /// Shapes of the spectrum of that light at some energies: energy times number, at [`SHARES`].
    pub spectra: Vec<(f64, [f64; 9])>,
    /// Squares of momenta, and how much of the square of the form factor is below them. The first
    /// is at [`SOFTEST`], and each is [`RISE`] times the one before.
    below: Vec<[f64; 2]>,
}

/// The form factor is flat up to here \[1/cm\].
const SOFTEST: f64 = 1e5;
const RISE: f64 = 1.12;

static ELEMENTS: LazyLock<Vec<Element>> = LazyLock::new(|| {
    let mut elements: Vec<Element> = vec![];
    for line in include_str!("../data/elements.txt").lines() {
        let mut words = line.split_ascii_whitespace();
        let kind = words.next().unwrap_or("#");
        let number = |word: Option<&str>| -> f64 {
            word.and_then(|word| word.parse().ok())
                .expect("the table is complete")
        };
        if kind == "e" {
            elements.push(Element {
                number: elements.len() as u32 + 1,
                ..Default::default()
            });
        }
        let Some(element) = elements.last_mut() else {
            continue;
        };
        match kind {
            "e" => element.weight = number(words.nth(1)),
            "k" => {
                let [edge, light, jump] = [(); 3].map(|()| number(words.next()));
                element.shell = InnerShell {
                    edge: edge * 1e-3,
                    light,
                    share: 1.0 - 1.0 / jump,
                    lines: words
                        .map(|word| {
                            let (energy, share) = word.split_once(':').expect("a line has two");
                            [number(Some(energy)) * 1e-3, number(Some(share))]
                        })
                        .collect(),
                };
            }
            "r" => element.coherent = Curve::read(words),
            "c" => element.incoherent = Curve::read(words),
            "p" => element.photoelectric = Curve::read(words),
            "n" => element.pairs[0] = Curve::read(words),
            "t" => element.pairs[1] = Curve::read(words),
            "f" => element.form_factor = Curve::read(words),
            "s" => element.scattering = Curve::read(words),
            "b" => element.braking = Curve::read(words),
            "i" => element.freeing = Curve::read(words),
            "x" => {
                let energy = number(words.next());
                let shape = std::array::from_fn(|_| number(words.next()));
                element.spectra.push((energy, shape));
            }
            _ => {}
        }
    }
    for element in &mut elements {
        element.fill_below();
    }
    elements
});

/// The element with this number.
///
/// # Panics
///
/// If it isn't one of 1 to 92.
pub fn element(number: u32) -> &'static Element {
    assert!((1..=92).contains(&number), "there is no table for {number}");
    &ELEMENTS[number as usize - 1]
}

impl Element {
    fn fill_below(&mut self) {
        let (mut square, mut sum) = (0.0, 0.0);
        self.below.push([square, sum]);
        let mut momentum = SOFTEST;
        while momentum < 1.2e10 {
            let next = momentum * momentum;
            // The middle of the squares.
            let factor = self
                .form_factor
                .at((0.5 * (square + next)).sqrt().clamp(SOFTEST, 1e10));
            sum += factor * factor * (next - square);
            square = next;
            self.below.push([square, sum]);
            momentum *= RISE;
        }
    }

    /// Choose a momentum up to `largest`, as sin(half the angle) over the wavelength \[1/cm\], for a
    /// photon that scatters off the whole atom. Its square has the square of the form factor as its
    /// weight.
    pub fn momentum(&self, largest: f64, dice: f64) -> f64 {
        let most = largest * largest;
        let last = self.below.len() - 1;
        let sum_to = |square: f64| {
            let i = self
                .below
                .partition_point(|b| b[0] <= square)
                .clamp(1, last);
            let ([x0, y0], [x1, y1]) = (self.below[i - 1], self.below[i]);
            y0 + (y1 - y0) * ((square - x0) / (x1 - x0)).min(1.0)
        };
        let wanted = dice * sum_to(most);
        let i = self
            .below
            .partition_point(|b| b[1] <= wanted)
            .clamp(1, last);
        let ([x0, y0], [x1, y1]) = (self.below[i - 1], self.below[i]);
        (x0 + (x1 - x0) * (wanted - y0) / (y1 - y0))
            .min(most)
            .sqrt()
    }

    /// The shape of the spectrum of the light that an electron with some energy makes.
    pub fn spectrum(&self, energy: f64) -> [f64; 9] {
        let above = self.spectra.partition_point(|(at, _)| *at <= energy);
        let last = self.spectra.len() - 1;
        let (low, high) = (above.saturating_sub(1), above.min(last));
        let (at_low, shape_low) = self.spectra[low];
        let (at_high, shape_high) = self.spectra[high];
        if low == high {
            return shape_low;
        }
        let along = libm::log(energy / at_low) / libm::log(at_high / at_low);
        std::array::from_fn(|i| shape_low[i] + (shape_high[i] - shape_low[i]) * along)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_element_has_all_its_tables() {
        for number in 1..=92 {
            let element = element(number);
            assert_eq!(element.number, number);
            assert!((1.0..3.0).contains(&(element.weight / f64::from(number))));
            for curve in [
                &element.coherent,
                &element.incoherent,
                &element.photoelectric,
                &element.pairs[0],
                &element.pairs[1],
                &element.form_factor,
                &element.scattering,
                &element.braking,
            ] {
                assert!(curve.points.len() > 5, "{number}");
                assert!(curve.points.is_sorted_by(|a, b| a[0] <= b[0]), "{number}");
            }
            // As many electrons as its number scatter together at small angles, and alone at large ones.
            let electrons = f64::from(number);
            assert!((element.form_factor.at(1e5) / electrons - 1.0).abs() < 0.01);
            assert!((element.scattering.at(1e10) / electrons - 1.0).abs() < 0.02);
            for (energy, shape) in &element.spectra {
                let whole: f64 = (0..8)
                    .map(|i| 0.5 * (shape[i] + shape[i + 1]) * (SHARES[i + 1] - SHARES[i]))
                    .sum();
                assert!((whole - 1.0).abs() < 0.01, "{number}, {energy}: {whole}");
            }
            let shares: f64 = element.shell.lines.iter().map(|line| line[1]).sum();
            assert!(element.shell.lines.is_empty() || (shares - 1.0).abs() < 0.01);
        }
    }
}
