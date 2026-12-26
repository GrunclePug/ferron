//! How likely each set of clicks is, and drawing clicks from that.
//!
//! Only one kind of number has to be known: the chance that none of the detectors in a set clicks.
//! For light with a known number of photons this is a sum of permanents (Bulmer and others, 2022).
//! All other chances follow by adding and subtracting. Lost photons and photons that aren't
//! alike only change the numbers in the matrices, so they cost nothing.

use std::collections::BTreeMap;

use ferron_core::Rng;

use super::{Kind, Light, MOST_DETECTORS, MOST_PHOTONS, Table, TableError, When, follow};
use crate::{Complex, fraction, loose_permanent, permanent};

/// Which side each coin shows: one bit for each of [`Table::coins`]. A one stands for the other
/// setting of its parts.
pub type Setting = u32;

/// Most additions and multiplications for one table, so that a slider stays smooth.
const MOST_WORK: f64 = 2e9;

/// How likely each set of clicks is, for each side of the coins.
#[derive(Clone, Debug, PartialEq)]
pub struct Chances {
    /// The parts that can click. A set of clicks has one bit for each.
    pub detectors: Vec<usize>,
    /// How many ways the coins can fall.
    pub settings: u32,
    /// For each setting, the chance of each set of clicks.
    each: Vec<Vec<f64>>,
    /// For each setting, the chance of all sets up to this one.
    up_to: Vec<Vec<f64>>,
}

impl Table {
    /// How likely each set of clicks is.
    ///
    /// # Errors
    ///
    /// If there is too much on the table, or a part waits for clicks that it changes itself.
    pub fn chances(&self) -> Result<Chances, TableError> {
        let detectors = self.detectors();
        if detectors.len() > MOST_DETECTORS {
            return Err(TableError::Detectors(detectors.len()));
        }
        let coins = self.coins().len();
        let listeners: Vec<usize> = (0..self.parts.len())
            .filter(|i| matches!(self.parts[*i].other, Some((_, When::Clicks { .. }))))
            .collect();
        if coins + listeners.len() > 6 {
            return Err(TableError::Switches(coins + listeners.len()));
        }
        let settings = 1_u32 << coins;
        let each = (0..settings)
            .map(|setting| self.with_listeners(setting, &listeners, &detectors))
            .collect::<Result<Vec<_>, _>>()?;
        let up_to = each
            .iter()
            .map(|chances| {
                let mut sum = 0.0;
                let add = |chance: &f64| {
                    sum += chance;
                    sum
                };
                chances.iter().map(add).collect()
            })
            .collect();
        Ok(Chances {
            detectors,
            settings,
            each,
            up_to,
        })
    }

    /// The chances for one setting of the coins, if the parts in `listeners` do what they hear.
    ///
    /// Clicks can't depend on what happens to other light later. So for each set of clicks, the
    /// chance is that of a table whose parts have been set from the start to what these clicks
    /// tell them.
    fn with_listeners(
        &self,
        setting: Setting,
        listeners: &[usize],
        detectors: &[usize],
    ) -> Result<Vec<f64>, TableError> {
        let ways: Vec<Vec<f64>> = (0..1_usize << listeners.len())
            .map(|way| {
                let mut others = self.tossed(setting);
                let on = (0..listeners.len()).filter(|i| way >> i & 1 == 1);
                others.extend(on.map(|i| listeners[i]));
                self.clicks(&self.kinds(&others), detectors)
            })
            .collect::<Result<_, _>>()?;
        if listeners
            .iter()
            .any(|part| !self.hears_in_time(*part, setting))
        {
            return Err(TableError::TooEarly);
        }
        if listeners.is_empty() {
            return Ok(ways.into_iter().next().unwrap_or_default());
        }
        let bits = |parts: &[usize]| -> usize {
            let bit = |part: &usize| detectors.iter().position(|detector| detector == part);
            parts.iter().filter_map(bit).map(|bit| 1 << bit).sum()
        };
        let heard: Vec<(usize, Vec<usize>)> = listeners
            .iter()
            .filter_map(|part| match &self.parts[*part].other {
                Some((_, When::Clicks { watched, sets })) => {
                    let sets = sets.iter().map(|set| bits(set)).collect();
                    Some((bits(watched), sets))
                }
                _ => None,
            })
            .collect();
        let chances = (0..1_usize << detectors.len())
            .map(|clicks| {
                let told = |(i, (watched, sets)): (usize, &(usize, Vec<usize>))| {
                    usize::from(sets.contains(&(clicks & watched))) << i
                };
                let way: usize = heard.iter().enumerate().map(told).sum();
                ways[way][clicks]
            })
            .collect();
        Ok(chances)
    }

    /// Whether the clicks that a part waits for come early enough for the news to get there before
    /// the light does.
    fn hears_in_time(&self, part: usize, setting: Setting) -> bool {
        let Some((_, When::Clicks { watched, .. })) = &self.parts[part].other else {
            return true;
        };
        let kinds = self.kinds(&self.tossed(setting));
        let beams = self.follow(&kinds, &self.light(&kinds));
        let here = self.parts[part].at;
        let light = beams
            .segments
            .iter()
            .filter(|segment| segment.to == here)
            .map(|segment| segment.end)
            .fold(f64::INFINITY, f64::min);
        let far = |other: usize| {
            let [x, y] = [0, 1].map(|axis| f64::from(self.parts[other].at[axis] - here[axis]));
            libm::hypot(x, y)
        };
        beams
            .landings
            .iter()
            .filter(|landing| watched.contains(&landing.part))
            .all(|landing| landing.after + far(landing.part) <= light)
    }

    /// The chance of each set of clicks if each part is what `kinds` says.
    fn clicks(&self, kinds: &[Kind], detectors: &[usize]) -> Result<Vec<f64>, TableError> {
        let light = self.light(kinds);
        let photons = light.terms.iter().map(|(_, p)| p.len()).max().unwrap_or(0);
        if photons > MOST_PHOTONS {
            return Err(TableError::Photons(photons));
        }
        let pairs = (light.terms.len() * light.terms.len()) as f64;
        let sets = (1_u64 << detectors.len()) as f64;
        let each = ((photons * photons) << photons) as f64;
        if sets * pairs * each > MOST_WORK {
            return Err(TableError::Work);
        }
        let beams = self.follow(kinds, &light);
        let takers = follow::takers(&beams, detectors, &light, [self.coherence, self.alike]);
        // How well each detector works, and the chance that it stays quiet without light.
        let quality: Vec<[f64; 2]> = detectors
            .iter()
            .map(|part| match kinds[*part] {
                Kind::Detector { efficiency, dark } => [efficiency, 1.0 - dark],
                _ => [1.0, 1.0],
            })
            .collect();
        let all = (1_usize << detectors.len()) - 1;
        // The chance that all clicks are in a set, which means that no other detector clicks.
        let mut chances: Vec<f64> = (0..=all)
            .map(|set| {
                let mut taken = vec![Complex::ZERO; light.starts.len() * light.starts.len()];
                let mut quiet = 1.0;
                for (i, matrix) in takers.iter().enumerate() {
                    if set >> i & 1 == 1 {
                        continue;
                    }
                    quiet *= quality[i][1];
                    for (sum, value) in taken.iter_mut().zip(matrix) {
                        *sum += *value * quality[i][0];
                    }
                }
                quiet * light.untouched(taken)
            })
            .collect();
        // Take away what has fewer clicks.
        for bit in 0..detectors.len() {
            for set in (0..=all).filter(|set| set >> bit & 1 == 1) {
                chances[set] -= chances[set ^ 1 << bit];
            }
        }
        // Only rounding is below 0.
        chances.iter_mut().for_each(|c| *c = c.max(0.0));
        Ok(chances)
    }
}

impl Light {
    /// The chance that nothing is taken out of the light by something with the matrix `taken`,
    /// see [`follow::takers`].
    fn untouched(&self, mut taken: Vec<Complex>) -> f64 {
        let count = self.starts.len();
        let at = |i: usize, j: usize| i * count + j;
        // Hot light is laser light of which nobody knows the amplitude. The mean over all
        // amplitudes changes the matrix for the rest.
        let mut factor = 1.0;
        for (hot, mean) in &self.heat {
            if *mean <= 0.0 {
                continue;
            }
            let pivot = taken[at(*hot, *hot)].re + 1.0 / mean;
            factor /= mean * pivot;
            let row: Vec<Complex> = (0..count).map(|j| taken[at(*hot, j)]).collect();
            for i in 0..count {
                let by = row[i].conj() * (1.0 / pivot);
                for j in 0..count {
                    taken[at(i, j)] -= by * row[j];
                }
            }
        }
        // What the lasers do alone, and together with one photon.
        let mut with_laser = vec![Complex::ZERO; count];
        let mut laser = 0.0;
        for (mode, amplitude) in &self.lasers {
            for (i, sum) in with_laser.iter_mut().enumerate() {
                *sum -= taken[at(i, *mode)] * *amplitude;
            }
        }
        for (mode, amplitude) in &self.lasers {
            laser += (amplitude.conj() * with_laser[*mode]).re;
        }
        let mut sum = 0.0;
        for (i, (a, rows)) in self.terms.iter().enumerate() {
            for (b, columns) in &self.terms[..=i] {
                if self.lasers.is_empty() && rows.len() != columns.len() {
                    continue;
                }
                let matrix: Vec<Complex> = rows
                    .iter()
                    .flat_map(|row| columns.iter().map(move |column| (*row, *column)))
                    .map(|(row, column)| {
                        let same = f64::from(u8::from(row == column));
                        Complex::from(same) - taken[at(row, column)]
                    })
                    .collect();
                let value = if self.lasers.is_empty() {
                    permanent(&matrix, rows.len())
                } else {
                    let row: Vec<Complex> = rows.iter().map(|i| with_laser[*i]).collect();
                    let column: Vec<Complex> =
                        columns.iter().map(|i| with_laser[*i].conj()).collect();
                    loose_permanent(&matrix, &row, &column)
                };
                // The other half of the sum is its mirror image.
                let twice = if std::ptr::eq(rows, columns) {
                    1.0
                } else {
                    2.0
                };
                sum += (a.conj() * *b * value).re * twice;
            }
        }
        factor * libm::exp(laser) * sum
    }
}

impl Chances {
    /// The bits of some parts in a set of clicks. Parts that can't click have none.
    pub fn bits(&self, parts: &[usize]) -> u32 {
        let bit = |part: &usize| self.detectors.iter().position(|d| d == part);
        parts.iter().filter_map(bit).map(|bit| 1 << bit).sum()
    }

    /// The chance of a set of clicks.
    pub fn of(&self, setting: Setting, clicks: u32) -> f64 {
        self.each[setting as usize][clicks as usize]
    }

    /// All sets of clicks with their chances.
    pub fn runs(&self, setting: Setting) -> impl Iterator<Item = (u32, f64)> {
        let chances = self.each[setting as usize].iter();
        (0_u32..).zip(chances.copied())
    }

    /// Send one pulse: throw the coins, and draw clicks from their chances.
    pub fn draw(&self, rng: &mut Rng) -> (Setting, u32) {
        let setting = if self.settings > 1 {
            rng.next_u32() % self.settings
        } else {
            0
        };
        let up_to = &self.up_to[setting as usize];
        let total = up_to.last().copied().unwrap_or(0.0);
        let level = fraction(rng) * total;
        let clicks = up_to.partition_point(|sum| *sum <= level);
        (setting, clicks.min(up_to.len() - 1) as u32)
    }
}

/// How often each set of clicks came.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    counts: BTreeMap<(Setting, u32), u64>,
    total: u64,
}

impl Counts {
    /// One more pulse.
    pub fn add(&mut self, (setting, clicks): (Setting, u32)) {
        *self.counts.entry((setting, clicks)).or_default() += 1;
        self.total += 1;
    }

    /// Send some pulses.
    pub fn draw(&mut self, chances: &Chances, pulses: u32, rng: &mut Rng) {
        for _ in 0..pulses {
            self.add(chances.draw(rng));
        }
    }

    /// Pulses so far.
    pub fn total(&self) -> u64 {
        self.total
    }

    /// The sets of clicks that came with a setting, with how often they did.
    pub fn runs(&self, setting: Setting) -> impl Iterator<Item = (u32, f64)> {
        self.counts
            .range((setting, 0)..=(setting, u32::MAX))
            .map(|((_, clicks), count)| (*clicks, *count as f64))
    }
}

/// A part of some pulses, with the error from counting.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Share {
    /// The value.
    pub value: f64,
    /// One standard deviation. For exact chances this is that of a single pulse.
    pub error: f64,
    /// How many pulses count.
    pub of: f64,
}

/// How many of the pulses that are `given` are also `asked`. Works for counts and for chances.
pub fn share(
    runs: impl Iterator<Item = (u32, f64)>,
    given: impl Fn(u32) -> bool,
    asked: impl Fn(u32) -> bool,
) -> Share {
    let [mut of, mut yes] = [0.0; 2];
    for (clicks, weight) in runs.filter(|(clicks, _)| given(*clicks)) {
        of += weight;
        if asked(clicks) {
            yes += weight;
        }
    }
    if of == 0.0 {
        return Share::default();
    }
    let value: f64 = yes / of;
    Share {
        value,
        error: libm::sqrt((value * (1.0 - value) / of).max(0.0)),
        of,
    }
}

/// The mean of a product of signs. Each observer has a detector for plus and one for minus, given as
/// bits, and exactly one of them has to click. So do all of `needed`.
pub fn correlation(
    runs: impl Iterator<Item = (u32, f64)>,
    observers: &[[u32; 2]],
    needed: u32,
) -> Share {
    let one_each = |clicks: u32| {
        clicks & needed == needed
            && observers
                .iter()
                .all(|[plus, minus]| (clicks & plus != 0) != (clicks & minus != 0))
    };
    let even = |clicks: u32| {
        let minus = |[_, minus]: &&[u32; 2]| clicks & minus != 0;
        observers.iter().filter(minus).count().is_multiple_of(2)
    };
    let same = share(runs, one_each, even);
    Share {
        value: if same.of > 0.0 {
            2.0 * same.value - 1.0
        } else {
            0.0
        },
        error: 2.0 * same.error,
        of: same.of,
    }
}
