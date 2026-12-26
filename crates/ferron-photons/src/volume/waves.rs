//! The four wavelengths that all paths of a pass share, and what things look like at these.

use std::sync::LazyLock;

use ferron_view::spectrum::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, cie_1931_xyz};
use glam::{DMat3, DVec3};

use super::spectrum::{SAMPLES, Spectrum, planck_parts};

/// The most that a surface may give back of the light at one wavelength, so that a pass without a
/// wavelength where the surface is bright can still show its colour.
const MOST: f64 = 1.5;

/// The four wavelengths of a pass.
///
/// All paths of a pass share them (hero wavelengths, Wilkie et al. 2014), so paths from lamps
/// and from the eye can always be joined. A path keeps all four until glass spreads them, and
/// then goes on with one. The passes fill the spectrum evenly, by the sequence of van der Corput,
/// so colours settle much faster than with random wavelengths.
pub(super) struct Waves {
    pub(super) lengths: [f64; 4],
    pub(super) to_xyz: [DVec3; 4],
    balance: Option<Balance>,
    /// All light has the same wavelength.
    laser: bool,
}

/// Makes each pass show the right colours, not only all of them together.
///
/// Four wavelengths are too few for that: one pass is off by a quarter or so. This first scales X,
/// Y and Z so that white light comes out white. Then it changes what each thing gives back at the
/// four wavelengths, by as little as possible, so that the thing has the right colour in white
/// light. After several bounces, or in light that isn't white, colours are close but not exact, as
/// in programs that follow red, green and blue. Pure colours, which light has after glass
/// spreads it, stay pure.
#[derive(Clone, Copy)]
pub(super) struct Balance {
    white: Spectrum,
    white_xyz: DVec3,
    /// X, Y and Z of light at one sample of a [`Spectrum`] only: as strong as in white light, and
    /// with a strength of one.
    in_white: [DVec3; SAMPLES],
    alone: [DVec3; SAMPLES],
}

impl Balance {
    pub(super) fn new(white: Spectrum) -> Self {
        let one = |index: usize| {
            let mut one = Spectrum([0.0; SAMPLES]);
            one.0[index] = 1.0;
            one
        };
        let both = |index: usize| {
            let one = one(index);
            Spectrum::seen(|length| one.at(length) * white.at(length))
        };
        Self {
            white,
            white_xyz: white.xyz(),
            in_white: std::array::from_fn(both),
            alone: std::array::from_fn(|index| one(index).xyz()),
        }
    }
}

/// X, Y and Z of a spectrum, from those of each sample.
fn mixed(spectrum: &Spectrum, samples: &[DVec3; SAMPLES]) -> DVec3 {
    let parts = spectrum.0.iter().zip(samples);
    parts.map(|(part, xyz)| f64::from(*part) * *xyz).sum()
}

/// The numbers closest to `start` for which the sum of them times `ways` is `wanted`, and none is
/// below zero or above `most`.
fn closest(start: [f64; 4], ways: [DVec3; 4], wanted: DVec3, most: f64) -> [f64; 4] {
    let mut found = start.map(|part| part.clamp(0.0, most));
    let mut fixed = [false; 4];
    // Each round fixes one or more that would go too far.
    for _ in 0..4 {
        let (mut left, mut square) = (wanted, DMat3::ZERO);
        for i in 0..4 {
            if fixed[i] {
                left -= found[i] * ways[i];
            } else {
                left -= start[i] * ways[i];
                square += DMat3::from_cols(
                    ways[i] * ways[i].x,
                    ways[i] * ways[i].y,
                    ways[i] * ways[i].z,
                );
            }
        }
        let size = square.x_axis.x + square.y_axis.y + square.z_axis.z;
        if size <= 0.0 {
            break;
        }
        // With fewer than three numbers left, this gets as close as it can.
        let step = (square + DMat3::from_diagonal(DVec3::splat(1e-9 * size))).inverse() * left;
        let mut done = true;
        for i in 0..4 {
            if !fixed[i] {
                let next = start[i] + ways[i].dot(step);
                found[i] = next.clamp(0.0, most);
                fixed[i] = found[i] != next;
                done &= !fixed[i];
            }
        }
        if done {
            break;
        }
    }
    found
}

/// The wavelength of light that has only one, or nearly so.
fn only_length(light: &Spectrum) -> Option<f64> {
    let most = light.0.iter().copied().fold(0.0, f32::max);
    let sum: f32 = light.0.iter().sum();
    if most <= 0.0 || sum > 3.0 * most {
        return None;
    }
    let parts = light.0.iter().enumerate();
    let mean: f64 = parts
        .map(|(index, part)| f64::from(*part) * Spectrum::wavelength(index))
        .sum();
    Some(mean / f64::from(sum))
}

impl Waves {
    pub(super) fn of_pass(pass: u32) -> Self {
        // Within the first quarter, then the same place in the other three.
        let offset = f64::from(pass.reverse_bits()) / 4_294_967_296.0;
        let offset = (offset + 0.62).fract();
        let sums = &*SUMS;
        let lengths = std::array::from_fn(|i| {
            let wanted = (i as f64 + offset) / 4.0;
            let next = sums
                .partition_point(|(sum, _)| *sum <= wanted)
                .clamp(1, sums.len() - 1);
            let (from, to) = (sums[next - 1], sums[next]);
            from.1 + (to.1 - from.1) * (wanted - from.0) / (to.0 - from.0)
        });
        Self::at(lengths)
    }

    /// The same wavelength four times, which isn't one that anybody looks at.
    pub(super) fn only(nanometres: f64) -> Self {
        Self {
            lengths: [nanometres; 4],
            to_xyz: [DVec3::ZERO; 4],
            balance: None,
            laser: false,
        }
    }

    /// The wavelength of a laser, four times.
    pub(super) fn of_laser(length: f64) -> Self {
        let xyz = DVec3::from_array(cie_1931_xyz(length));
        Self {
            lengths: [length; 4],
            to_xyz: [0.25 * xyz / xyz.y.max(1e-9); 4],
            balance: None,
            laser: true,
        }
    }

    fn at(lengths: [f64; 4]) -> Self {
        let sums = &*SUMS;
        let to_xyz = lengths.map(|length| {
            let place = (length - LAMBDA_MIN_NM).max(0.0) as usize;
            let next = (place + 1).min(sums.len() - 1).max(1);
            let density = sums[next].0 - sums[next - 1].0;
            DVec3::from_array(cie_1931_xyz(length)) / (4.0 * density * *BRIGHTNESS)
        });
        Self {
            lengths,
            to_xyz,
            balance: None,
            laser: false,
        }
    }

    /// The wavelengths of a pass that shows the right colours by itself. Lamps with only one
    /// wavelength get it, or they would be dark in most passes.
    pub(super) fn balanced<'a>(
        pass: u32,
        balance: &Balance,
        lamps: impl Iterator<Item = &'a Spectrum>,
    ) -> Self {
        let mut lengths = Self::of_pass(pass).lengths;
        let mut taken = [false; 4];
        for wanted in lamps.filter_map(only_length) {
            let off = |i: usize| (lengths[i] - wanted).abs();
            let free = (0..4).filter(|i| !taken[*i] || off(*i) < 1.0);
            if let Some(closest) = free.min_by(|a, b| off(*a).total_cmp(&off(*b))) {
                lengths[closest] = wanted;
                taken[closest] = true;
            }
        }
        let mut waves = Self::at(lengths);
        let ways = waves.ways(balance);
        let sum_of = |of_lamps: bool| -> DVec3 {
            let ways = ways.iter().zip(taken).filter(|(_, own)| *own == of_lamps);
            ways.map(|(way, _)| *way).sum()
        };
        // Lamps with one wavelength have its exact colour, and the others make up for it.
        let left = balance.white_xyz - sum_of(true);
        let keep = left.cmpgt(0.2 * balance.white_xyz).all();
        let scale = if keep {
            left / sum_of(false)
        } else {
            balance.white_xyz / (sum_of(true) + sum_of(false))
        };
        for (to_xyz, own) in waves.to_xyz.iter_mut().zip(taken) {
            if !(own && keep) {
                *to_xyz *= scale;
            }
        }
        waves.balance = Some(*balance);
        waves
    }

    /// The value of a spectrum at each of the wavelengths.
    pub(super) fn of(&self, spectrum: &Spectrum) -> [f32; 4] {
        self.lengths.map(|length| spectrum.at(length) as f32)
    }

    /// X, Y and Z of light with the same strength as white light at one of the wavelengths.
    fn ways(&self, balance: &Balance) -> [DVec3; 4] {
        std::array::from_fn(|i| balance.white.at(self.lengths[i]) * self.to_xyz[i])
    }

    /// Light of a lamp or of the sky.
    pub(super) fn light(&self, light: &Spectrum) -> [f32; 4] {
        if self.laser {
            return [light.xyz().y as f32; 4];
        }
        let Some(balance) = &self.balance else {
            return self.of(light);
        };
        let wanted = mixed(light, &balance.alone);
        if let Some(only) = only_length(light) {
            let off = |i: usize| (self.lengths[i] - only).abs();
            let own = (0..4).min_by(|a, b| off(*a).total_cmp(&off(*b)));
            return std::array::from_fn(|i| {
                if Some(i) == own {
                    (wanted.y / self.to_xyz[i].y.max(1e-9)) as f32
                } else {
                    0.0
                }
            });
        }
        let white = self.lengths.map(|length| balance.white.at(length));
        let start = std::array::from_fn(|i| light.at(self.lengths[i]) / white[i]);
        let found = closest(start, self.ways(balance), wanted, f64::INFINITY);
        std::array::from_fn(|i| (found[i] * white[i]) as f32)
    }

    /// The part of light that comes back from something or gets through it.
    pub(super) fn part(&self, part: &Spectrum) -> [f32; 4] {
        let Some(balance) = &self.balance else {
            return self.of(part);
        };
        let start = self.lengths.map(|length| part.at(length));
        let wanted = mixed(part, &balance.in_white);
        closest(start, self.ways(balance), wanted, MOST).map(|part| part as f32)
    }

    /// What a surface gives back for one unit of red and of blue in its colour, besides the same part
    /// at all wavelengths for green. Any colour is a sum of these.
    pub(super) fn primaries(&self) -> [[f32; 4]; 2] {
        PRIMARIES
            .each_ref()
            .map(|both| self.part(both).map(|part| (part - PALE) / (STRONG - PALE)))
    }

    /// The part of light that is absorbed for each metre.
    pub(super) fn absorbed(&self, absorb: &Spectrum) -> [f32; 4] {
        let sum: f32 = absorb.0.iter().sum();
        if self.balance.is_none() || sum <= 0.0 {
            return self.of(absorb);
        }
        // Right after the way that takes a third or so.
        let way = 0.4 * SAMPLES as f32 / sum;
        let left = Spectrum(absorb.0.map(|part| libm::expf(-part * way)));
        self.part(&left)
            .map(|left| -libm::logf(left.clamp(1e-4, 1.0)) / way)
    }

    /// Refractive index and absorption of a metal.
    pub(super) fn metal(&self, [index, absorb]: [&Spectrum; 2]) -> [[f32; 4]; 2] {
        let index_here = self.of(index);
        if self.balance.is_none() {
            return [index_here, self.of(absorb)];
        }
        // What it gives back straight ahead, and the absorption that belongs to the same.
        let back =
            |n: f32, k: f32| ((n - 1.0) * (n - 1.0) + k * k) / ((n + 1.0) * (n + 1.0) + k * k);
        let parts = self.part(&Spectrum(std::array::from_fn(|i| {
            back(index.0[i], absorb.0[i])
        })));
        let absorb = std::array::from_fn(|i| {
            let (n, part) = (index_here[i], parts[i].min(0.995));
            let square = (part * (n + 1.0) * (n + 1.0) - (n - 1.0) * (n - 1.0)) / (1.0 - part);
            square.max(0.0).sqrt()
        });
        [index_here, absorb]
    }

    /// The refractive index of glass, from that at a wavelength in nanometres.
    ///
    /// Glass with flat faces, such as a prism, spreads light into its colours. Waves and lenses do
    /// so as well, but there the colours fall on each other, except at the edges. A path that parts
    /// carries one wavelength instead of four and meets only paths with the same, which makes a
    /// single pass far noisier. So a balanced pass lets the colours part only where that shows.
    pub(super) fn bent(&self, index: impl Fn(f64) -> f64, flat: bool) -> [f32; 4] {
        /// Close to where the eye sees best.
        const GREEN: f64 = 555.0;
        if self.balance.is_some() && !flat {
            return [index(GREEN) as f32; 4];
        }
        self.lengths.map(|length| index(length) as f32)
    }

    /// Planck's law at the wavelengths: see [`planck_parts`].
    pub(super) fn glow(&self) -> [[f64; 2]; 4] {
        // Of the hot and of the cool parts of a fire, so that this is about right for all of it.
        const HOT: f64 = 2400.0;
        const COOL: f64 = 1400.0;
        let parts = self.lengths.map(planck_parts);
        if self.balance.is_none() {
            return parts;
        }
        // How much brighter than by Planck's law each wavelength has to be at both.
        let [hot, cool] = [HOT, COOL].map(|kelvin| {
            let fire = Spectrum::glow(kelvin);
            let [found, plain] = [self.light(&fire), self.of(&fire)];
            let more = |i: usize| f64::from(found[i] / plain[i].max(1e-12)).max(1e-3);
            std::array::from_fn::<f64, 4, _>(|i| libm::log(more(i)))
        });
        std::array::from_fn(|i| {
            let [light, kelvin] = parts[i];
            // At these temperatures, light goes as exp(-kelvin / temperature).
            let steeper = (hot[i] - cool[i]) / (COOL.recip() - HOT.recip());
            let brighter = libm::exp(hot[i] + steeper / HOT);
            [light * brighter, kelvin + steeper]
        })
    }
}

/// Not pure, because no surface can have the pure red and blue of a screen.
const STRONG: f32 = 0.8;
const PALE: f32 = 0.1;
/// Red and blue.
static PRIMARIES: LazyLock<[Spectrum; 2]> =
    LazyLock::new(|| [[STRONG, PALE, PALE], [PALE, PALE, STRONG]].map(Spectrum::colour));

/// Sum of the sensitivity of the eye over the wavelengths, so that light with equal strength
/// everywhere gets a brightness of one.
static BRIGHTNESS: LazyLock<f64> = LazyLock::new(|| {
    let steps = (LAMBDA_MAX_NM - LAMBDA_MIN_NM) as usize;
    (0..steps)
        .map(|step| cie_1931_xyz(LAMBDA_MIN_NM + step as f64 + 0.5)[1])
        .sum()
});

/// Part of the paths up to each nanometre. Wavelengths that the eye sees well come more often.
static SUMS: LazyLock<Vec<(f64, f64)>> = LazyLock::new(|| {
    let steps = (LAMBDA_MAX_NM - LAMBDA_MIN_NM) as usize;
    let weights: Vec<f64> = (0..steps)
        .map(|step| {
            cie_1931_xyz(LAMBDA_MIN_NM + step as f64 + 0.5)
                .iter()
                .sum::<f64>()
                + 0.05
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let mut sum = 0.0;
    let mut sums = vec![(0.0, LAMBDA_MIN_NM)];
    for (step, weight) in weights.iter().enumerate() {
        sum += weight / total;
        sums.push((sum, LAMBDA_MIN_NM + step as f64 + 1.0));
    }
    sums
});

#[cfg(test)]
mod tests {
    use super::super::scene::Colours;
    use super::super::spectrum::{Metal, develop};
    use super::*;

    /// Light that is equally strong everywhere is white with a brightness of one, and a few
    /// passes are enough to see that.
    #[test]
    fn the_wavelengths_of_a_few_passes_cover_the_spectrum() {
        let even = Spectrum([1.0; 32]);
        for passes in [1_u32, 4, 16, 64] {
            let mut sum = DVec3::ZERO;
            for pass in 0..passes {
                let waves = Waves::of_pass(pass);
                sum += waves.to_xyz.iter().sum::<DVec3>() / f64::from(passes);
                for pair in waves.lengths.windows(2) {
                    assert!(pair[0] < pair[1]);
                }
            }
            let off = (sum - even.xyz()).abs().max_element();
            println!("{passes} passes: X, Y, Z off by {off:.4}");
            let most = 0.35 / f64::from(passes);
            assert!(off < most.max(2e-3), "{passes} passes: {sum}");
        }
    }

    /// The colour that a pass finds, with `parts` of light left at the four wavelengths.
    fn found(waves: &Waves, light: &Spectrum, parts: [f32; 4]) -> DVec3 {
        let light = waves.light(light);
        (0..4)
            .map(|i| f64::from(light[i] * parts[i]) * waves.to_xyz[i])
            .sum()
    }

    /// Each balanced pass shows the right colours of things by day, by a lamp and at a fire, and
    /// of what is seen in the light of those.
    #[test]
    fn one_balanced_pass_shows_the_right_colours() {
        const PASSES: u32 = 64;
        let colours = [
            [0.8, 0.8, 0.8],
            [0.7, 0.05, 0.05],
            [0.1, 0.5, 0.1],
            [0.05, 0.1, 0.7],
            [0.8, 0.6, 0.1],
            [0.1, 0.6, 0.7],
            [0.6, 0.2, 0.6],
            [0.3, 0.2, 0.1],
        ]
        .map(Spectrum::colour);
        for (kelvin, most) in [
            (2100.0, [0.02, 0.05]),
            (3200.0, [0.005, 0.04]),
            (5772.0, [0.005, 0.04]),
            (12_000.0, [0.005, 0.04]),
        ] {
            let light = Spectrum::glow(kelvin);
            let balance = Balance::new(light);
            let to_rgb = develop(light.xyz());
            let (mut once, mut twice, mut worst) = (0.0, 0.0, 0.0_f64);
            for pass in 0..PASSES {
                let waves = Waves::balanced(pass, &balance, std::iter::empty());
                let white = to_rgb * (found(&waves, &light, [1.0; 4]) - light.xyz());
                assert!(white.abs().max_element() < 1e-3, "{white}");
                for (index, colour) in colours.iter().enumerate() {
                    let part = waves.part(colour);
                    let seen = Spectrum::seen(|l| light.at(l) * colour.at(l));
                    let off = to_rgb * (found(&waves, &light, part) - seen);
                    let off = off.abs().max_element();
                    once += off / f64::from(PASSES * 8);
                    worst = worst.max(off);
                    // Light from another thing.
                    let other = &colours[(index + 1) % 8];
                    let parts = waves.part(other);
                    let both = std::array::from_fn(|i| part[i] * parts[i]);
                    let seen = Spectrum::seen(|l| light.at(l) * colour.at(l) * other.at(l));
                    let off = to_rgb * (found(&waves, &light, both) - seen);
                    twice += off.abs().max_element() / f64::from(PASSES * 8);
                }
            }
            println!("{kelvin} K: off by {once:.4}, at most {worst:.3}, twice {twice:.3}");
            assert!(once < most[0] && twice < most[1]);
        }
    }

    /// Lamps of other colours, metals and tinted glass are right as well.
    #[test]
    fn balanced_lamps_and_metals_have_their_colours() {
        let white = Spectrum::glow(5772.0);
        let balance = Balance::new(white);
        let to_rgb = develop(white.xyz());
        let line = Colours::Line(532.0).spectrum();
        let mut worst = [0.0_f64; 3];
        for pass in 0..64 {
            let waves = Waves::balanced(pass, &balance, [&line].into_iter());
            for kelvin in [1800.0, 3000.0, 20_000.0] {
                let light = Spectrum::glow(kelvin);
                let off = to_rgb * (found(&waves, &light, [1.0; 4]) - light.xyz());
                worst[0] = worst[0].max(off.abs().max_element());
            }
            // A laser keeps its brightness, and has one wavelength in each pass.
            let light = waves.light(&line);
            let only = light.iter().filter(|light| **light > 0.0).count();
            assert_eq!(only, 1, "{light:?} at {:?}", waves.lengths);
            let seen = found(&waves, &line, [1.0; 4]);
            assert!((seen.y - 1.0).abs() < 0.01, "{seen}");
            let off = to_rgb * (seen - line.xyz());
            assert!(off.abs().max_element() < 0.1, "{pass}: {off}");
            assert!(waves.lengths.iter().any(|l| (l - 532.0).abs() < 3.0));

            for metal in [Metal::Gold, Metal::Copper, Metal::Silver] {
                let [n, k] = metal.index();
                let back = |n: f64, k: f64| 1.0 - 4.0 * n / ((n + 1.0) * (n + 1.0) + k * k);
                let seen = Spectrum::seen(|l| white.at(l) * back(n.at(l), k.at(l)));
                let [n, k] = waves.metal([&n, &k]);
                let parts = std::array::from_fn(|i| back(n[i].into(), k[i].into()) as f32);
                let off = to_rgb * (found(&waves, &white, parts) - seen);
                worst[1] = worst[1].max(off.abs().max_element());
            }

            let tint = Spectrum::colour([0.55, 0.9, 0.95]);
            let absorb = Spectrum(tint.0.map(|part| -libm::logf(part) / 4.0));
            let absorbed = waves.absorbed(&absorb);
            let seen = Spectrum::seen(|l| white.at(l) * tint.at(l));
            let parts = absorbed.map(|part| libm::expf(-4.0 * part));
            let off = to_rgb * (found(&waves, &white, parts) - seen);
            worst[2] = worst[2].max(off.abs().max_element());
        }
        println!("lamps, metals and glass are off by at most {worst:.3?}");
        assert!(worst[0] < 0.01 && worst[1] < 0.1 && worst[2] < 0.1);
    }

    /// Flames don't flicker, because each pass shows about the right colours for hot and for cool gas.
    #[test]
    fn balanced_flames_have_their_colours() {
        // As a camera sees fire by its own light.
        let white = Spectrum::glow(2100.0);
        let balance = Balance::new(white);
        let to_rgb = develop(white.xyz());
        for kelvin in [1100.0, 1300.0, 1500.0, 1700.0, 1900.0, 2100.0, 2400.0] {
            let seen = |waves: &Waves| {
                let parts = waves.glow().into_iter().zip(waves.to_xyz);
                let light = parts.map(|([light, own], xyz)| light * libm::exp(-own / kelvin) * xyz);
                to_rgb * light.sum::<DVec3>()
            };
            let exact = (0..256).map(|pass| seen(&Waves::of_pass(pass)));
            let exact = exact.sum::<DVec3>() / 256.0;
            let squares = (0..64).map(|pass| {
                let waves = Waves::balanced(pass, &balance, std::iter::empty());
                (seen(&waves) - exact).length_squared()
            });
            let off = (squares.sum::<f64>() / 64.0).sqrt() / exact.max_element();
            println!("{kelvin} K: off by {off:.3}");
            assert!(off < 0.065, "{kelvin} K: {off}");
        }
    }
}
