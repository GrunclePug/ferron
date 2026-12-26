//! An optical table: lamps, mirrors, glass and detectors in the holes of a plate, and what the
//! detectors count.
//!
//! A [`Table`] is a list of [`Part`]s. [`Table::beams`] says how much amplitude is where, and
//! [`Table::chances`] how likely each set of clicks is. Both are exact.
//!
//! What is simpler here than on a real table:
//!
//! * The way from hole to hole is a whole number of waves. Phases only come from parts.
//! * Mirrors keep the polarisation. A real one swaps +45° and -45°, and a wave plate has to make up
//!   for that.
//! * A photon is a packet with the shape of a bell curve, and all sources send theirs at the same
//!   time. Packets that arrive at different times don't interfere.

mod chances;
mod follow;
mod ready;

use std::collections::BTreeMap;

use thiserror::Error;

use crate::Complex;

pub use chances::{Chances, Counts, Setting, Share, correlation, share};
pub use follow::{Beams, Glow, Landing, Segment};
pub use ready::{
    bell, bomb, boson_sampler, delayed_choice, dip, eraser, ghz, many_bombs, one_photon, teleport,
};

/// Steps from hole to hole in each of the eight directions, against the clock from the right.
pub const DIRECTIONS: [[i32; 2]; 8] = [
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1],
];

/// Most detectors on a table.
pub const MOST_DETECTORS: usize = 14;

/// Most photons on a table at the same time, without those of lasers and lamps.
pub const MOST_PHOTONS: usize = 10;

/// Why the chances can't be worked out.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TableError {
    /// Each detector doubles the sets of clicks.
    #[error("there are {0} detectors, but the table can only follow {MOST_DETECTORS}")]
    Detectors(usize),
    /// Each photon doubles the work.
    #[error("the sources send {0} photons at once, but the table can only follow {MOST_PHOTONS}")]
    Photons(usize),
    /// Each coin, and each part that listens to clicks, doubles the tables to work out.
    #[error("{0} settings change from pulse to pulse, but only 6 can")]
    Switches(usize),
    /// Too many photons, detectors and sources of pairs together.
    #[error("this table has too many ways to click")]
    Work,
    /// A part listens to a detector, but its light is there before the news can be.
    #[error("light reaches a part before the news it waits for could, even at the speed of light")]
    TooEarly,
}

/// How the photons of a pair are polarised.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pair {
    /// Both along the table.
    Plain,
    /// Both along the table or both upright, but it isn't settled which, with a phase in degrees
    /// between the two.
    Same(f64),
    /// One along the table and one upright, but it isn't settled which is which.
    Opposite(f64),
}

/// What a part is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Nothing at all. For parts that are only there sometimes.
    Gap,
    /// Sends one photon, polarised at an angle in degrees: 0 along the table, and 90 upright.
    Photon {
        /// The polarisation.
        angle: f64,
    },
    /// Sends laser light with a number of photons that is only known on average.
    Laser {
        /// Photons in a pulse, on average.
        mean: f64,
        /// The polarisation in degrees.
        angle: f64,
    },
    /// Sends light from something hot, through a filter for one mode.
    Lamp {
        /// Photons in a pulse, on average.
        mean: f64,
        /// The polarisation in degrees.
        angle: f64,
    },
    /// Turns light into pairs of photons. They leave in two directions.
    Crystal {
        /// How they are polarised.
        pair: Pair,
        /// Eighths of a turn from the first to the second.
        apart: u8,
        /// How hard it is pumped: about the chance of a second pair in the same pulse. Only
        /// pulses with a pair count. More than two pairs are left out.
        gain: f64,
    },
    /// Sends all light somewhere else.
    Mirror,
    /// Lets a part of the light through.
    Splitter {
        /// How much of it comes back, from 0 to 1.
        reflects: f64,
    },
    /// Lets light through that is polarised along the table, and reflects what is upright.
    PolarisingSplitter,
    /// Makes light late by a part of a wave.
    Phase {
        /// In degrees.
        angle: f64,
    },
    /// Makes light late by many whole waves.
    Delay {
        /// In lengths of a photon, see [`Table::coherence`].
        length: f64,
    },
    /// Lets one polarisation through and swallows the other.
    Polariser {
        /// In degrees.
        angle: f64,
    },
    /// Mirrors the polarisation at an axis.
    HalfWave {
        /// Of the axis, in degrees.
        angle: f64,
    },
    /// Makes one polarisation late by a quarter of a wave, which turns light at 45° to the axis
    /// into light that goes around in circles.
    QuarterWave {
        /// Of the axis, in degrees.
        angle: f64,
    },
    /// Grey glass.
    Filter {
        /// How much gets through, from 0 to 1.
        passes: f64,
    },
    /// Clicks when it catches one photon or more.
    Detector {
        /// The chance to notice a photon.
        efficiency: f64,
        /// The chance for a click without any light.
        dark: f64,
    },
    /// Goes off if a single photon hits it, unless it is a dud, which light goes through.
    Bomb {
        /// Whether it works.
        live: bool,
    },
    /// Swallows all light.
    Stop,
}

/// A slider for a part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knob {
    /// What it changes.
    pub name: &'static str,
    /// The lowest and the highest value.
    pub range: [f64; 2],
    /// What comes after the number.
    pub unit: &'static str,
}

impl Kind {
    /// What can be set, with its value now.
    pub fn knobs(&self) -> Vec<(Knob, f64)> {
        let knob = |name, range, unit, value| (Knob { name, range, unit }, value);
        let angle = |value| knob("Angle", [-90.0, 90.0], "°", value);
        match *self {
            Self::Photon { angle: a }
            | Self::Polariser { angle: a }
            | Self::HalfWave { angle: a }
            | Self::QuarterWave { angle: a } => vec![angle(a)],
            Self::Laser { mean, angle: a } | Self::Lamp { mean, angle: a } => {
                vec![knob("Photons", [0.0, 5.0], "", mean), angle(a)]
            }
            Self::Crystal { gain, .. } => vec![knob("Double pairs", [0.0, 0.5], "", gain)],
            Self::Splitter { reflects } => vec![knob("Reflects", [0.0, 1.0], "", reflects)],
            Self::Phase { angle } => vec![knob("Phase", [0.0, 360.0], "°", angle)],
            Self::Delay { length } => vec![knob("Late by", [-3.0, 3.0], " lengths", length)],
            Self::Filter { passes } => vec![knob("Lets through", [0.0, 1.0], "", passes)],
            Self::Detector { efficiency, dark } => vec![
                knob("Efficiency", [0.0, 1.0], "", efficiency),
                knob("Dark clicks", [0.0, 0.2], "", dark),
            ],
            Self::Gap
            | Self::Mirror
            | Self::PolarisingSplitter
            | Self::Bomb { .. }
            | Self::Stop => vec![],
        }
    }

    /// Set the knob with this number in [`Kind::knobs`]. Others do nothing.
    pub fn set(&mut self, knob: usize, value: f64) {
        match (self, knob) {
            (Self::Laser { mean, .. } | Self::Lamp { mean, .. }, 0) => *mean = value,
            (Self::Laser { angle, .. } | Self::Lamp { angle, .. }, 1)
            | (
                Self::Photon { angle }
                | Self::Polariser { angle }
                | Self::HalfWave { angle }
                | Self::QuarterWave { angle }
                | Self::Phase { angle },
                0,
            ) => *angle = value,
            (Self::Crystal { gain, .. }, 0) => *gain = value,
            (Self::Splitter { reflects }, 0) => *reflects = value,
            (Self::Delay { length }, 0) => *length = value,
            (Self::Filter { passes }, 0) => *passes = value,
            (Self::Detector { efficiency, .. }, 0) => *efficiency = value,
            (Self::Detector { dark, .. }, 1) => *dark = value,
            _ => {}
        }
    }

    /// Whether it says something when it catches a photon.
    pub fn clicks(&self) -> bool {
        matches!(self, Self::Detector { .. } | Self::Bomb { live: true })
    }

    /// Whether light comes from it.
    pub fn shines(&self) -> bool {
        matches!(
            self,
            Self::Photon { .. } | Self::Laser { .. } | Self::Lamp { .. } | Self::Crystal { .. }
        )
    }

    /// Whether it matters how it is turned.
    pub fn turns(&self) -> bool {
        self.shines()
            || matches!(
                self,
                Self::Mirror | Self::Splitter { .. } | Self::PolarisingSplitter
            )
    }
}

/// Who says which of its two settings a part has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum When {
    /// A coin, thrown again for each pulse. Parts with the same number share one.
    Coin(u8),
    /// Detectors that have clicked before. It has the other setting if those of the `watched` ones
    /// that clicked are one of the `sets`. All are numbers of parts.
    Clicks {
        /// The detectors that count.
        watched: Vec<usize>,
        /// The sets of clicks for the other setting.
        sets: Vec<Vec<usize>>,
    },
}

/// Something in a hole of the table.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// What to call it, or nothing. The ready tables name what their numbers are about.
    pub name: &'static str,
    /// The hole, from the lower left.
    pub at: [i32; 2],
    /// Sixteenths of a turn against the clock. For mirrors and splitters, the angle of their
    /// surface, from 0 for one along x. For what sends light, twice the [direction](DIRECTIONS).
    pub turn: u8,
    /// What it is.
    pub kind: Kind,
    /// What else it can be, and when.
    pub other: Option<(Kind, When)>,
}

impl Part {
    /// A part that isn't turned.
    pub fn new(at: [i32; 2], kind: Kind) -> Self {
        Self {
            name: "",
            at,
            turn: 0,
            kind,
            other: None,
        }
    }

    /// The same part with a name.
    pub fn named(mut self, name: &'static str) -> Self {
        self.name = name;
        self
    }

    /// The same part, turned by sixteenths.
    pub fn turned(mut self, turn: u8) -> Self {
        self.turn = turn;
        self
    }

    /// The same part, which can also be something else.
    pub fn or(mut self, kind: Kind, when: When) -> Self {
        self.other = Some((kind, when));
        self
    }
}

/// Parts in the holes of a plate.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    /// Holes along x and y.
    pub size: [i32; 2],
    /// How long a photon is, in distances between holes. If one way is longer than another by this,
    /// the two still overlap by `exp(-1/2)`.
    pub coherence: f64,
    /// How much photons from different sources overlap in everything that no part looks at, such
    /// as their colour: from 0 for photons that could be told apart to 1. The two photons of a
    /// pair count as different sources.
    pub alike: f64,
    /// What is on it. No two parts are in the same hole.
    pub parts: Vec<Part>,
}

impl Table {
    /// An empty table. Photons are a hundredth of the distance between two holes long.
    pub fn new(size: [i32; 2]) -> Self {
        Self {
            size,
            coherence: 0.01,
            alike: 1.0,
            parts: vec![],
        }
    }

    /// Put something on the table, and return its number. What was in that hole goes away.
    pub fn put(&mut self, part: Part) -> usize {
        if let Some(old) = self.part_at(part.at) {
            self.remove(old);
        }
        self.parts.push(part);
        self.parts.len() - 1
    }

    /// Take a part away. Those after it move up by one number.
    ///
    /// # Panics
    ///
    /// If there is no such part.
    pub fn remove(&mut self, part: usize) {
        self.parts.remove(part);
        for other in &mut self.parts {
            let Some((_, When::Clicks { watched, sets })) = &mut other.other else {
                continue;
            };
            for list in sets.iter_mut().chain([watched]) {
                list.retain(|number| *number != part);
                for number in list {
                    *number -= usize::from(*number > part);
                }
            }
        }
    }

    /// The first part with a name.
    pub fn named(&self, name: &str) -> Option<usize> {
        self.parts.iter().position(|part| part.name == name)
    }

    /// The part in a hole.
    pub fn part_at(&self, hole: [i32; 2]) -> Option<usize> {
        self.parts.iter().position(|part| part.at == hole)
    }

    /// Whether there is such a hole.
    pub fn has(&self, hole: [i32; 2]) -> bool {
        (0..2).all(|axis| (0..self.size[axis]).contains(&hole[axis]))
    }

    /// The parts that can click, in the order of their bits in a set of clicks.
    pub fn detectors(&self) -> Vec<usize> {
        let clicks = |part: &Part| {
            let other = part.other.as_ref().is_some_and(|(kind, _)| kind.clicks());
            part.kind.clicks() || other
        };
        (0..self.parts.len())
            .filter(|i| clicks(&self.parts[*i]))
            .collect()
    }

    /// The numbers of the coins, in the order of their bits in a [`Setting`].
    pub fn coins(&self) -> Vec<u8> {
        let mut coins: Vec<u8> = self
            .parts
            .iter()
            .filter_map(|part| match part.other {
                Some((_, When::Coin(coin))) => Some(coin),
                _ => None,
            })
            .collect();
        coins.sort_unstable();
        coins.dedup();
        coins
    }

    /// The parts that have their other setting when these coins say so, without those that listen
    /// to clicks.
    pub fn tossed(&self, setting: Setting) -> Vec<usize> {
        let coins = self.coins();
        let heads = |part: &Part| match part.other {
            Some((_, When::Coin(coin))) => {
                let bit = coins.iter().position(|other| *other == coin);
                bit.is_some_and(|bit| setting >> bit & 1 == 1)
            }
            _ => false,
        };
        (0..self.parts.len())
            .filter(|i| heads(&self.parts[*i]))
            .collect()
    }

    /// What each part is if those in `others` have their other setting.
    pub fn kinds(&self, others: &[usize]) -> Vec<Kind> {
        let kind = |(i, part): (usize, &Part)| match &part.other {
            Some((other, _)) if others.contains(&i) => *other,
            _ => part.kind,
        };
        self.parts.iter().enumerate().map(kind).collect()
    }
}

/// A way for light to start: where, in which direction, and its polarisation.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Start {
    part: usize,
    direction: u8,
    polarisation: [Complex; 2],
}

/// What all sources send together.
#[derive(Clone, Debug, Default, PartialEq)]
struct Light {
    starts: Vec<Start>,
    /// Photons that are put into starts, as a sum of products with their amplitudes.
    terms: Vec<(Complex, Vec<usize>)>,
    /// The amplitude of laser light in a start.
    lasers: Vec<(usize, Complex)>,
    /// The mean number of photons in a start, for light of hot things.
    heat: Vec<(usize, f64)>,
}

impl Table {
    fn light(&self, kinds: &[Kind]) -> Light {
        let mut light = Light {
            terms: vec![(Complex::ONE, vec![])],
            ..Light::default()
        };
        for (part, kind) in kinds.iter().enumerate() {
            let direction = self.parts[part].turn / 2 % 8;
            let mut start = |direction: u8, angle: f64| {
                let (up, along) = libm::sincos(angle.to_radians());
                let start = Start {
                    part,
                    direction: direction % 8,
                    polarisation: [along, up].map(Complex::from),
                };
                let old = light.starts.iter().position(|old| *old == start);
                old.unwrap_or_else(|| {
                    light.starts.push(start);
                    light.starts.len() - 1
                })
            };
            // What this one sends, as a sum of products.
            let sent = match *kind {
                Kind::Photon { angle } => vec![(Complex::ONE, vec![start(direction, angle)])],
                Kind::Laser { mean, angle } => {
                    let mode = start(direction, angle);
                    light.lasers.push((mode, libm::sqrt(mean).into()));
                    continue;
                }
                Kind::Lamp { mean, angle } => {
                    let mode = start(direction, angle);
                    light.heat.push((mode, mean));
                    continue;
                }
                Kind::Crystal { pair, apart, gain } => {
                    let [a, b] = [direction, direction + apart];
                    let one = match pair {
                        Pair::Plain => {
                            vec![(Complex::ONE, vec![start(a, 0.0), start(b, 0.0)])]
                        }
                        Pair::Same(phase) | Pair::Opposite(phase) => {
                            let first = [start(a, 0.0), start(a, 90.0)];
                            let mut second = [start(b, 0.0), start(b, 90.0)];
                            if matches!(pair, Pair::Opposite(_)) {
                                second.swap(0, 1);
                            }
                            let half = libm::sqrt(0.5);
                            let turned = Complex::turned(half, phase.to_radians());
                            vec![
                                (half.into(), vec![first[0], second[0]]),
                                (turned, vec![first[1], second[1]]),
                            ]
                        }
                    };
                    with_second_pair(one, gain)
                }
                _ => continue,
            };
            light.terms = light
                .terms
                .iter()
                .flat_map(|(a, photons)| {
                    sent.iter().map(move |(b, more)| {
                        let all = photons.iter().chain(more).copied().collect();
                        (*a * *b, all)
                    })
                })
                .collect();
        }
        light
    }
}

/// The state of a crystal that made one pair, or two at once with the amplitudes that follow from
/// the first.
fn with_second_pair(one: Vec<(Complex, Vec<usize>)>, gain: f64) -> Vec<(Complex, Vec<usize>)> {
    let mut all = one.clone();
    let half = 0.5 * libm::sqrt(gain.max(0.0));
    for (i, (a, first)) in one.iter().enumerate() {
        for (j, (b, second)) in one.iter().enumerate().skip(i) {
            if half == 0.0 {
                continue;
            }
            // Both orders of two different pairs are the same thing.
            let twice = if i == j { 1.0 } else { 2.0 };
            let mut photons: Vec<usize> = first.iter().chain(second).copied().collect();
            photons.sort_unstable();
            all.push((*a * *b * (half * twice), photons));
        }
    }
    // Two products can be the same photons, so add those up first.
    let mut sums: BTreeMap<Vec<usize>, Complex> = BTreeMap::new();
    for (a, mut photons) in all {
        photons.sort_unstable();
        *sums.entry(photons).or_default() += a;
    }
    let total: f64 = sums.iter().map(|(p, a)| a.power() * several(p)).sum();
    let by = 1.0 / libm::sqrt(total);
    sums.into_iter()
        .filter(|(_, a)| a.power() > 0.0)
        .map(|(photons, a)| (a * by, photons))
        .collect()
}

/// The square of the length of a product of photons: `n!` for each start with `n` of them.
fn several(photons: &[usize]) -> f64 {
    let mut sorted = photons.to_vec();
    sorted.sort_unstable();
    sorted
        .chunk_by(|a, b| a == b)
        .map(|same| crate::fock::factorial(same.len() as u8))
        .product()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn states_have_a_total_of_one() {
        for pair in [Pair::Plain, Pair::Same(0.0), Pair::Opposite(77.0)] {
            for (gain, apart) in [(0.0, 4), (0.1, 4), (0.5, 4), (0.0, 0), (0.5, 0)] {
                let mut table = Table::new([9, 9]);
                table.put(Part::new([4, 4], Kind::Crystal { pair, apart, gain }));
                let light = table.light(&table.kinds(&[]));
                let total: f64 = light
                    .terms
                    .iter()
                    .map(|(a, photons)| a.power() * several(photons))
                    .sum();
                assert!(
                    (total - 1.0).abs() < 1e-14,
                    "{pair:?} {gain} {apart}: {total}"
                );
            }
        }
    }

    #[test]
    fn numbers_of_detectors_follow_when_parts_go() {
        let detector = Kind::Detector {
            efficiency: 1.0,
            dark: 0.0,
        };
        let mut table = Table::new([9, 9]);
        table.put(Part::new([0, 0], Kind::Mirror));
        table.put(Part::new([1, 0], detector));
        table.put(Part::new([2, 0], detector));
        let when = When::Clicks {
            watched: vec![1, 2],
            sets: vec![vec![1], vec![1, 2]],
        };
        table.put(Part::new([3, 0], Kind::Gap).or(Kind::Stop, when));
        table.remove(0);
        table.remove(1);
        let Some((_, When::Clicks { watched, sets })) = &table.parts[1].other else {
            panic!("it is still there");
        };
        assert_eq!((watched, sets), (&vec![0], &vec![vec![0], vec![0]]));
    }
}
