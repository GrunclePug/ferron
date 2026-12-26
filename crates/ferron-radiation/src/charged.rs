//! What slows charged particles down, and what they hit on their way.

use crate::matter::{ALPHA, Matter, shape_between};
use crate::{ELECTRON, Kind};

/// Mass and charge of a particle with its speed, worked out once.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub mass: f64,
    pub charge: f64,
    /// Total energy over the mass.
    pub gamma: f64,
    /// Speed over that of light, squared.
    pub beta2: f64,
    /// \[MeV/c\]
    pub momentum: f64,
}

impl Motion {
    pub fn new(kind: Kind, energy: f64) -> Self {
        let mass = kind.mass();
        let momentum = (energy * (energy + 2.0 * mass)).sqrt();
        let whole = energy + mass;
        Self {
            mass,
            charge: kind.charge(),
            gamma: whole / mass,
            beta2: (momentum / whole) * (momentum / whole),
            momentum,
        }
    }

    /// The most energy that it can give to an electron at rest \[MeV\].
    pub fn hardest_hit(&self, kind: Kind) -> f64 {
        let energy = (self.gamma - 1.0) * self.mass;
        match kind {
            // Nobody can tell which of two electrons was the first one.
            Kind::Electron => 0.5 * energy,
            Kind::Positron => energy,
            _ => {
                let ratio = ELECTRON / self.mass;
                2.0 * ELECTRON * self.beta2 * self.gamma * self.gamma
                    / (1.0 + 2.0 * self.gamma * ratio + ratio * ratio)
            }
        }
    }
}

/// What a charged particle loses to electrons on a metre \[MeV\], all of it.
pub fn collisions(matter: &Matter, kind: Kind, energy: f64) -> f64 {
    soft_collisions(matter, kind, energy, f64::INFINITY)
}

/// The same without those electrons that get more than `cut` \[MeV\].
///
/// Bethe's formula with the changes by Berger and Seltzer for electrons and positrons.
pub fn soft_collisions(matter: &Matter, kind: Kind, energy: f64, cut: f64) -> f64 {
    let motion = Motion::new(kind, energy);
    let Motion { gamma, beta2, .. } = motion;
    let top = motion.hardest_hit(kind).min(cut);
    let excitation = matter.excitation * 1e-6;
    let screening = matter.screening.at((gamma * gamma - 1.0).sqrt());
    let unit = matter.loss_unit() / beta2;
    match kind {
        Kind::Electron | Kind::Positron => {
            let tau = energy / ELECTRON;
            let most = top / ELECTRON;
            let start =
                libm::log(2.0 * (tau + 2.0) * (ELECTRON / excitation) * (ELECTRON / excitation));
            let rest = if kind == Kind::Electron {
                -1.0 - beta2
                    + libm::log((tau - most) * most)
                    + tau / (tau - most)
                    + (0.5 * most * most + (2.0 * tau + 1.0) * libm::log(1.0 - most / tau))
                        / (gamma * gamma)
            } else {
                let y = 1.0 / (gamma + 1.0);
                let m2 = most * most;
                libm::log(tau * most)
                    - beta2 / tau
                        * (tau + 2.0 * most
                            - 1.5 * m2 * y
                            - (most - m2 * most / 3.0) * y * y
                            - (0.5 * m2 - tau * m2 * most / 3.0 + 0.25 * m2 * m2) * y * y * y)
            };
            0.5 * unit * (start + rest - screening)
        }
        _ => {
            let hardest = motion.hardest_hit(kind);
            let inside = 2.0 * ELECTRON * beta2 * gamma * gamma * top / (excitation * excitation);
            let mut loss = 0.5 * libm::log(inside)
                - 0.5 * beta2 * (1.0 + top / hardest)
                - 0.5 * screening
                - shells(matter, motion);
            if kind != Kind::Pion && kind != Kind::AntiPion {
                // For a spin of one half.
                let part = top / ((gamma) * motion.mass);
                loss += part * part / 8.0;
            }
            if matches!(kind, Kind::Muon | Kind::AntiMuon) && top == hardest {
                // Electrons that were hit hard shine as they leave (Groom et al. 2001, formula 6).
                let log = libm::log(1.0 + 2.0 * hardest / ELECTRON);
                let more = libm::log(2.0 * gamma) - log / 3.0;
                loss += ALPHA / (4.0 * std::f64::consts::PI) * more.max(0.0) * log * log * beta2;
            }
            motion.charge * motion.charge * unit * loss.max(0.1)
        }
    }
}

/// Electrons deep in an atom are too fast for a slow particle to notice (Barkas and Berger 1964). For
/// each electron.
fn shells(matter: &Matter, motion: Motion) -> f64 {
    // The formula ends at this momentum. Below it, the correction fades like the speed.
    let real = motion.beta2 * motion.gamma * motion.gamma;
    let square = real.max(0.0169);
    let i = matter.excitation;
    let (a, b, c) = (
        1.0 / square,
        1.0 / (square * square),
        1.0 / (square * square * square),
    );
    let sum = (0.422_377 * a + 0.030_404_3 * b - 0.000_381_06 * c) * 1e-6 * i * i
        + (3.850_190 * a - 0.166_798_9 * b + 0.001_579_55 * c) * 1e-9 * i * i * i;
    // The formula is for a whole atom.
    sum / matter.mean_number() * (real / square)
}

/// Electrons that get more than `cut` \[MeV\] on a metre.
pub fn hard_hits(matter: &Matter, kind: Kind, energy: f64, cut: f64) -> f64 {
    let motion = Motion::new(kind, energy);
    let Motion { gamma, beta2, .. } = motion;
    let top = motion.hardest_hit(kind);
    if cut >= top {
        return 0.0;
    }
    let unit = 0.5 * matter.loss_unit() / beta2;
    match kind {
        Kind::Electron => {
            let x = cut / energy;
            let c1 = ((gamma - 1.0) / gamma) * ((gamma - 1.0) / gamma);
            let c2 = (2.0 * gamma - 1.0) / (gamma * gamma);
            unit / energy
                * (c1 * (0.5 - x) + 1.0 / x - 1.0 / (1.0 - x) + c2 * libm::log(x / (1.0 - x)))
        }
        Kind::Positron => {
            let x = cut / energy;
            let b = bhabha(gamma);
            unit * beta2 / energy
                * ((1.0 / x - 1.0) / beta2 + b[0] * libm::log(x) + b[1] * (1.0 - x)
                    - b[2] * (1.0 - x * x) / 2.0
                    + b[3] * (1.0 - x * x * x) / 3.0)
        }
        _ => {
            let whole = gamma * motion.mass;
            motion.charge
                * motion.charge
                * unit
                * (1.0 / cut - 1.0 / top - beta2 / top * libm::log(top / cut)
                    + (top - cut) / (2.0 * whole * whole))
        }
    }
}

fn bhabha(gamma: f64) -> [f64; 4] {
    let y = 1.0 / (gamma + 1.0);
    let z = 1.0 - 2.0 * y;
    [2.0 - y * y, z * (3.0 + y * y), z * z + z * z * z, z * z * z]
}

/// The energy of an electron that got more than `cut`, from numbers between 0 and 1 (Moller, Bhabha,
/// and Bethe).
pub fn hard_hit(kind: Kind, energy: f64, cut: f64, mut dice: impl FnMut() -> f64) -> f64 {
    let motion = Motion::new(kind, energy);
    let Motion { gamma, beta2, .. } = motion;
    let top = motion.hardest_hit(kind);
    loop {
        // One over the square of the energy, and then a part of those.
        let hit = cut * top / (top - dice() * (top - cut));
        let x = hit / energy;
        let weight = match kind {
            Kind::Electron => {
                let c1 = ((gamma - 1.0) / gamma) * ((gamma - 1.0) / gamma);
                let c2 = (2.0 * gamma - 1.0) / (gamma * gamma);
                let y = 1.0 - x;
                // At most 1 / x² + 4 + c1, where x is a half.
                (1.0 + x * x / (y * y) + c1 * x * x - c2 * x / y) / 2.25
            }
            Kind::Positron => {
                let b = bhabha(gamma);
                1.0 + beta2 * x * (-b[0] + x * (b[1] + x * (-b[2] + x * b[3])))
            }
            _ => {
                let whole = gamma * motion.mass;
                (1.0 - beta2 * hit / top + 0.5 * hit * hit / (whole * whole)) / 1.5
            }
        };
        if dice() < weight {
            return hit;
        }
    }
}

/// Light from braking with more than `cut` \[MeV\], as photons on a metre.
pub fn hard_light(matter: &Matter, energy: f64, cut: f64) -> f64 {
    if cut >= energy {
        return 0.0;
    }
    let (loss, shape) = matter.braking(energy);
    loss / energy * shape_between(&shape, cut / energy, 1.0, true)
}

/// What an electron loses on a metre to light with less than `cut` \[MeV\].
pub fn soft_light(matter: &Matter, energy: f64, cut: f64) -> f64 {
    let (loss, shape) = matter.braking(energy);
    loss * shape_between(&shape, 0.0, (cut / energy).min(1.0), false)
}

/// The energy of a photon with more than `cut`, from numbers between 0 and 1.
pub fn hard_photon(matter: &Matter, energy: f64, cut: f64, mut dice: impl FnMut() -> f64) -> f64 {
    let (_, shape) = matter.braking(energy);
    let low = cut / energy;
    let highest = shape.iter().fold(0.0, |a: f64, b| a.max(*b));
    loop {
        let share = libm::exp(libm::log(low) * dice());
        let i = crate::elements::SHARES[1..8].partition_point(|s| *s <= share);
        let (x0, x1) = (crate::elements::SHARES[i], crate::elements::SHARES[i + 1]);
        let height = shape[i] + (shape[i + 1] - shape[i]) * (share - x0) / (x1 - x0);
        if dice() * highest < height {
            return share * energy;
        }
    }
}

/// What a muon loses on a metre to its own light, to pairs and to nuclei \[MeV\]. The first of them
/// comes in large pieces, so it is apart.
///
/// The numbers are those of the Particle Data Group for water. Other matter gets them by its
/// radiation length. For lead that is right to 2% from 100 GeV on, and 20% too much at 10 GeV, where it
/// is a small part of the whole.
pub fn muon_light(matter: &Matter, energy: f64) -> [f64; 2] {
    // Logarithm of the energy, light and the others as a share of the energy [cm²/g].
    const WATER: [[f64; 3]; 9] = [
        [1.0, 0.0, 0.0],
        [2.0, 0.068e-6, 0.966e-6],
        [3.0, 0.247e-6, 0.526e-6],
        [4.0, 0.486e-6, 0.971e-6],
        [5.0, 0.784e-6, 1.497e-6],
        [6.0, 1.039e-6, 1.920e-6],
        [7.0, 1.177e-6, 2.135e-6],
        [8.0, 1.224e-6, 2.273e-6],
        [9.0, 1.224e-6, 2.273e-6],
    ];
    let x = libm::log10(energy).clamp(1.0, 9.0);
    let i = WATER.partition_point(|row| row[0] <= x).clamp(1, 8);
    let t = (x - WATER[i - 1][0]) / (WATER[i][0] - WATER[i - 1][0]);
    let scale = 100.0 * matter.density * energy * 36.08 / matter.radiation_length();
    [1, 2].map(|c| (WATER[i - 1][c] + (WATER[i][c] - WATER[i - 1][c]) * t) * scale)
}

/// Everything that a particle loses on a metre \[MeV\], on average.
pub fn loss(matter: &Matter, kind: Kind, energy: f64) -> f64 {
    let light = match kind {
        Kind::Electron | Kind::Positron => matter.braking(energy).0,
        Kind::Muon | Kind::AntiMuon => muon_light(matter, energy).iter().sum(),
        _ => 0.0,
    };
    collisions(matter, kind, energy) + light
}

/// How far a particle gets if it always loses the mean, along its way \[m\].
pub fn range(matter: &Matter, kind: Kind, energy: f64) -> f64 {
    // What is left below this is short. The loss there grows about like the square root.
    let least = 1e-3 * kind.mass() / ELECTRON;
    let steps = 400;
    let span = libm::log(energy / least);
    if span <= 0.0 {
        return energy / loss(matter, kind, energy);
    }
    let rate = |i: usize| {
        let at = least * libm::exp(span * i as f64 / steps as f64);
        at / loss(matter, kind, at)
    };
    // Simpson's rule in the logarithm of the energy.
    let sum: f64 = (0..=steps)
        .map(|i| {
            let weight = match i {
                0 => 1.0,
                i if i == steps => 1.0,
                i if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            weight * rate(i)
        })
        .sum();
    sum * span / (3.0 * steps as f64) + least / loss(matter, kind, least) / 1.5
}

/// How nuclei turn a charged particle: `strength / (half + hidden)²` for each metre, by
/// `half = (1 - cosine) / 2`.
#[derive(Clone, Copy, Debug)]
pub struct Deflection {
    pub strength: f64,
    pub hidden: f64,
}

impl Deflection {
    pub fn new(matter: &Matter, motion: Motion) -> Self {
        let [strength, size, squares] = matter.scattering;
        let z2 = motion.charge * motion.charge;
        let p2 = motion.momentum * motion.momentum;
        Self {
            strength: strength * z2 / (p2 * motion.beta2),
            hidden: size / p2 * (1.13 + 3.76 * squares * z2 / motion.beta2),
        }
    }

    /// Times it turns by more than this on a metre.
    pub fn beyond(&self, half: f64) -> f64 {
        self.strength * (1.0 / (half + self.hidden) - 1.0 / (1.0 + self.hidden))
    }

    /// Above which `half` it turns `times` times on a metre.
    pub fn where_beyond(&self, times: f64) -> f64 {
        (1.0 / (times / self.strength + 1.0 / (1.0 + self.hidden)) - self.hidden).max(0.0)
    }

    /// Mean of `1 - cosine` that turns below `half` add up to on a metre, while it is small.
    pub fn below(&self, half: f64) -> f64 {
        2.0 * self.strength
            * (libm::log((half + self.hidden) / self.hidden) - half / (half + self.hidden))
    }

    /// Choose a turn beyond `half` with a number between 0 and 1. The answer is `(1 - cosine) / 2`.
    pub fn choose(&self, half: f64, dice: f64) -> f64 {
        let (low, high) = (1.0 / (half + self.hidden), 1.0 / (1.0 + self.hidden));
        1.0 / (low - dice * (low - high)) - self.hidden
    }
}

/// Highland's formula for the angle by which a thickness turns a particle, seen from one side: the
/// standard deviation of the middle 98% \[rad\].
pub fn highland(matter: &Matter, kind: Kind, energy: f64, thickness: f64) -> f64 {
    let motion = Motion::new(kind, energy);
    let x = thickness / matter.shower_length();
    let z2 = motion.charge * motion.charge;
    13.6 / (motion.beta2.sqrt() * motion.momentum)
        * motion.charge.abs()
        * x.sqrt()
        * (1.0 + 0.038 * libm::log(x * z2 / motion.beta2))
}

/// Positrons that meet an electron while they still move, on a metre (Heitler).
pub fn annihilations(matter: &Matter, energy: f64) -> f64 {
    let gamma = energy / ELECTRON + 1.0;
    let p2 = gamma * gamma - 1.0;
    let p = p2.sqrt();
    matter.electrons() * std::f64::consts::PI / (gamma + 1.0)
        * ((gamma * gamma + 4.0 * gamma + 1.0) / p2 * libm::log(gamma + p) - (gamma + 3.0) / p)
}

impl Matter {
    /// Atomic weight, as those atoms see it that turn particles most.
    pub(crate) fn mean_weight(&self) -> f64 {
        let (mut sum, mut whole) = (0.0, 0.0);
        for &(z, share) in &self.parts {
            let weight = crate::elements::element(z).weight;
            let part = share / weight * f64::from(z) * f64::from(z);
            sum += part * weight;
            whole += part;
        }
        sum / whole
    }

    /// Mean number of electrons of an atom, by their share of the electrons.
    fn mean_number(&self) -> f64 {
        let (mut sum, mut whole) = (0.0, 0.0);
        for &(z, share) in &self.parts {
            let electrons = share / crate::elements::element(z).weight * f64::from(z);
            sum += electrons * f64::from(z);
            whole += electrons;
        }
        sum / whole
    }
}
