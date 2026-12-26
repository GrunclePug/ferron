//! X-ray tubes: electrons that are stopped in tungsten, and the light they give off.

use crate::elements::{SHARES, element};
use crate::{
    Body, Cuts, Kind, Matter, Particle, RadiationError, Space, Step, Watcher, histories, range,
};

/// Photons by their energy.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrum {
    /// How wide each bin is \[MeV\]. The first begins at 0.
    pub step: f64,
    pub photons: Vec<f64>,
}

impl Spectrum {
    /// Photons of one energy \[MeV\].
    pub fn line(energy: f64, photons: f64) -> Self {
        Self {
            step: 2.0 * energy,
            photons: vec![photons],
        }
    }

    /// The middle of a bin \[MeV\].
    pub fn energy(&self, bin: usize) -> f64 {
        (bin as f64 + 0.5) * self.step
    }

    /// The middle of each bin that has photons, and how many.
    pub fn bins(&self) -> impl Iterator<Item = (f64, f64)> {
        self.photons
            .iter()
            .enumerate()
            .filter(|(_, photons)| **photons > 0.0)
            .map(|(bin, photons)| (self.energy(bin), *photons))
    }

    /// What is left behind some matter, without what it scatters. The thickness is in m.
    pub fn behind(&self, matter: &Matter, thickness: f64) -> Self {
        let mut left = self.clone();
        for (bin, photons) in left.photons.iter_mut().enumerate() {
            let energy = self.energy(bin);
            *photons = if energy < 1e-3 {
                0.0
            } else {
                let all: f64 = matter.photon_rates(energy).iter().sum();
                *photons * libm::exp(-all * thickness)
            };
        }
        left
    }

    /// What it leaves behind in air on its way \[MeV/m\].
    pub fn kerma(&self) -> f64 {
        self.kerma_in(&Matter::air(0.001_205))
    }

    fn kerma_in(&self, air: &Matter) -> f64 {
        self.bins()
            .map(|(energy, photons)| photons * air.left_behind(energy))
            .sum()
    }

    /// The thickness that halves its [`Self::kerma`] \[m\].
    pub fn half_value(&self, matter: &Matter) -> f64 {
        let air = Matter::air(0.001_205);
        let half = 0.5 * self.kerma_in(&air);
        let (mut low, mut high) = (0.0, 1e-5);
        while self.behind(matter, high).kerma_in(&air) > half {
            high *= 2.0;
        }
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            if self.behind(matter, middle).kerma_in(&air) > half {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    }

    /// Mean energy \[MeV\].
    pub fn mean(&self) -> f64 {
        let whole: f64 = self.photons.iter().sum();
        self.bins().map(|(energy, n)| energy * n).sum::<f64>() / whole
    }

    /// The same spectrum with bins that are `count` times as wide. Each keeps its photons and, by a
    /// change of numbers of less than a bin, not quite its energy.
    pub fn coarser(&self, count: usize) -> Self {
        Self {
            step: self.step * count as f64,
            photons: self.photons.chunks(count).map(|c| c.iter().sum()).collect(),
        }
    }
}

/// An X-ray tube.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tube {
    /// What its electrons fly through \[kV\], from 20 to 300.
    pub voltage: f64,
    /// Between the surface that they hit and the way of the light \[degrees\].
    pub angle: f64,
}

/// How long the ways of electrons are, by energy and by depth.
struct Ways {
    width: f64,
    deepest: f64,
    long: Vec<[f64; DEPTHS]>,
}

const DEPTHS: usize = 60;

impl Watcher for Ways {
    fn step(&mut self, step: &Step) {
        if step.kind != Kind::Electron {
            return;
        }
        let long = (0..3)
            .map(|i| (step.to[i] - step.from[i]) * (step.to[i] - step.from[i]))
            .sum::<f64>()
            .sqrt();
        let depth = 0.5 * (step.from[0] + step.to[0]) / self.deepest;
        let energy = 0.5 * (step.energy[0] + step.energy[1]) / self.width;
        if let Some(row) = self.long.get_mut(energy as usize) {
            row[((depth * DEPTHS as f64) as usize).min(DEPTHS - 1)] += long;
        }
    }
}

impl Tube {
    /// The light that it sends along its beam, as photons for each electron and steradian in bins of
    /// `step` \[MeV\].
    ///
    /// Electrons are followed through tungsten. Where they are braked, light starts after the tables of
    /// Seltzer and Berger in EEDL, the same to all sides. Where they or this light free an electron
    /// from the innermost shell, there are X-rays of the element. On its way out the tungsten swallows
    /// a part.
    ///
    /// # Errors
    ///
    /// If the voltage, the angle or the step makes no sense.
    pub fn spectrum(&self, step: f64) -> Result<Spectrum, RadiationError> {
        if !((20.0..=300.0).contains(&self.voltage)
            && (3.0..=90.0).contains(&self.angle)
            && (1e-4..=1e-2).contains(&step))
        {
            return Err(RadiationError::Settings(
                "a tube needs 20 to 300 kV, an angle of 3 to 90 degrees, and steps of 0.1 to 10 keV",
            ));
        }
        const COUNT: u64 = 6000;
        let most = self.voltage * 1e-3;
        let target = Matter::tungsten();
        let deepest = 0.8 * range(&target, Kind::Electron, most);
        let half = 2.0 * deepest;
        // A block whose surface is at x = 0.
        let body = Body::block(0, [half, 1.0, 1.0]).at([half, 0.0, 0.0]);
        let space = Space::new(vec![target.clone()], vec![body])?;
        let (sin, cos) = libm::sincos(self.angle.to_radians());
        let cuts = Cuts {
            charged: 0.008,
            hit: 0.02,
            light: 1.0,
            ..Default::default()
        };
        let electron = Particle {
            kind: Kind::Electron,
            at: [1e-12, 0.0, 0.0],
            along: [cos, sin, 0.0],
            energy: most,
            time: 0.0,
        };
        const LEVELS: usize = 100;
        let empty = || Ways {
            width: most * 1.000_001 / LEVELS as f64,
            deepest,
            long: vec![[0.0; DEPTHS]; LEVELS],
        };
        let mut ways = empty();
        for (own, _) in histories(
            &space,
            cuts,
            |_, _| vec![electron],
            |_| empty(),
            COUNT,
            100,
            1,
        )? {
            for (sum, own) in ways.long.iter_mut().zip(own.long) {
                for (sum, own) in sum.iter_mut().zip(own) {
                    *sum += own / COUNT as f64;
                }
            }
        }

        let bins = libm::ceil(most / step) as usize;
        let mut photons = vec![0.0; bins];
        let solid = 1.0 / (4.0 * std::f64::consts::PI);
        let all = |energy: f64| -> f64 { target.photon_rates(energy).iter().sum() };
        // The share that gets out from each depth.
        let out = |energy: f64| -> [f64; DEPTHS] {
            let thickness = deepest / DEPTHS as f64 / sin;
            let rate = all(energy) * thickness;
            std::array::from_fn(|i| libm::exp(-rate * (i as f64 + 0.5)))
        };
        let atom = element(74);
        let shell = &atom.shell;
        let outs: Vec<[f64; DEPTHS]> = (0..bins)
            .map(|bin| out((bin as f64 + 0.5) * step))
            .collect();
        let lines: Vec<([f64; 2], [f64; DEPTHS], f64)> = shell
            .lines
            .iter()
            .map(|line| (*line, out(line[0]), all(line[0]) / sin))
            .collect();
        for (level, row) in ways.long.iter().enumerate() {
            let energy = (level as f64 + 0.5) * ways.width;
            let whole: f64 = row.iter().sum();
            if whole == 0.0 {
                continue;
            }
            let (loss, shape) = target.braking(energy);
            for bin in 0..bins {
                let light = (bin as f64 + 0.5) * step;
                if light >= energy {
                    break;
                }
                let share = light / energy;
                let i = SHARES.partition_point(|s| *s <= share).clamp(1, 8);
                let t = (share - SHARES[i - 1]) / (SHARES[i] - SHARES[i - 1]);
                let height = shape[i - 1] + (shape[i] - shape[i - 1]) * t;
                // Photons on a metre in this bin.
                let made = loss * height / energy * step / light;
                let through: f64 = row.iter().zip(&outs[bin]).map(|(a, b)| a * b).sum();
                photons[bin] += made * through * solid;
                if light > shell.edge {
                    // Half of it goes deeper, and some of that comes back as X-rays of the atoms. It
                    // starts so close to the surface that its depth doesn't matter.
                    let [_, _, swallowed, ..] = target.photon_rates(light);
                    let rate = all(light);
                    for ([line, share], _, back) in &lines {
                        let seen =
                            0.5 * swallowed * shell.share / back * libm::log(1.0 + back / rate);
                        let count = made * whole * seen * shell.light * share * solid;
                        photons[((line / step) as usize).min(bins - 1)] += count;
                    }
                }
            }
            let freed: f64 = target.freed(energy).map(|(_, rate)| rate).sum();
            for ([line, share], outs, _) in &lines {
                let through: f64 = row.iter().zip(outs).map(|(a, b)| a * b).sum();
                if freed > 0.0 {
                    photons[((line / step) as usize).min(bins - 1)] +=
                        freed * shell.light * share * through * solid;
                }
            }
        }
        Ok(Spectrum { step, photons })
    }
}
