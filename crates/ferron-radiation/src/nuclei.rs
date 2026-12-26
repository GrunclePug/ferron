//! What neutrons do to nuclei, and nuclei to them.
//!
//! The tables are those of ENDF/B-VIII.0, thinned out by `data/neutrons.py`. Energies are in eV here,
//! and speeds in roots of eV: the energy of a neutron is the square of its speed.

use std::sync::LazyLock;

use crate::dice::{Dice, Vec3, dot, length};
use crate::elements::Curve;

/// Neutrons with more energy than this know no nuclei \[eV\].
pub const FASTEST: f64 = 1e7;
/// The energy of the warmth at 293.6 K \[eV\].
pub const WARMTH: f64 = 8.617_333_262e-5 * 293.6;

/// The first energy of the grids \[eV\], and how many places they have for each decade.
const COLDEST: f64 = 1e-6;
const FINE: usize = 1000;
const PLACES: usize = 13 * FINE + 2;
/// Nuclei stand still for neutrons with so many times the energy of their warmth.
const STILL: f64 = 400.0;
/// Equally likely parts of the cosine, for fast neutrons and for slow ones.
const ANGLES: usize = 20;
const TURNS: usize = 8;

/// Values by energy, at places with equal distances on a logarithmic scale.
#[derive(Clone, Debug)]
pub struct Grid(Vec<f32>);

impl Grid {
    pub fn new(value: impl Fn(f64) -> f64) -> Self {
        let step = std::f64::consts::LN_10 / FINE as f64;
        Self(
            (0..PLACES)
                .map(|i| value(COLDEST * libm::exp(step * i as f64)) as f32)
                .collect(),
        )
    }

    /// Where an energy is on every grid.
    pub fn place(energy: f64) -> (usize, f32) {
        let place = (libm::log10(energy / COLDEST) * FINE as f64).clamp(0.0, (PLACES - 2) as f64);
        (place as usize, (place - place.floor()) as f32)
    }

    pub fn at(&self, (place, share): (usize, f32)) -> f64 {
        let (a, b) = (self.0[place], self.0[place + 1]);
        f64::from(a + (b - a) * share)
    }
}

/// How a hit ends, for the neutron.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// It bounces off, and nothing else changes.
    Elastic,
    /// It leaves the nucleus with some of its energy, that comes out as gamma rays.
    Level(usize),
    /// The nucleus keeps it, and sends out gamma rays.
    Caught,
    /// The nucleus breaks, and charged pieces take the energy.
    Broken,
}

/// One kind of nucleus. Chances are in barn.
#[derive(Clone, Debug)]
pub struct Nucleus {
    /// The number of its element.
    pub number: u32,
    /// How many times heavier than a neutron it is.
    pub ratio: f64,
    /// Its share of the atoms of the element.
    pub share: f64,
    /// By energy: bounces, and all else, one after the other.
    elastic: Grid,
    caught: Grid,
    broken: Grid,
    left: Grid,
    /// The energies of its levels \[eV\], and how likely each is.
    levels: Vec<(f64, Curve)>,
    /// By energy, where equally likely parts of the cosine end, seen from the middle of the masses.
    angles: Vec<(f64, [f64; ANGLES + 1])>,
    /// What it moves like: a gas with this energy of warmth \[eV\].
    pub warmth: f64,
}

/// How much more often a gas is hit than nuclei that stand still.
fn moving(energy: f64, ratio: f64, warmth: f64) -> f64 {
    let x = (ratio * energy / warmth).sqrt();
    if x > 30.0 {
        return 1.0 + 0.5 / (x * x);
    }
    let bell = libm::exp(-x * x) / (std::f64::consts::PI.sqrt() * x);
    (1.0 + 0.5 / (x * x)) * libm::erf(x) + bell
}

impl Nucleus {
    /// The chance of each way at a place of the grids \[barn\]: elastic, a level, caught, broken.
    pub fn chances(&self, place: (usize, f32)) -> [f64; 4] {
        [&self.elastic, &self.left, &self.caught, &self.broken].map(|grid| grid.at(place))
    }

    /// Which level a neutron leaves behind.
    fn level(&self, energy: f64, dice: &mut Dice) -> usize {
        let chances: Vec<f64> = self.levels.iter().map(|(_, c)| c.at(energy)).collect();
        let mut left = dice.roll() * chances.iter().sum::<f64>();
        let found = chances.iter().position(|chance| {
            left -= chance;
            left < 0.0
        });
        found.unwrap_or(0)
    }

    /// Choose a way from its chances.
    pub fn way(&self, place: (usize, f32), energy: f64, dice: &mut Dice) -> Way {
        let chances = self.chances(place);
        let mut left = dice.roll() * chances.iter().sum::<f64>();
        for (i, chance) in chances.into_iter().enumerate() {
            left -= chance;
            if left < 0.0 && i > 0 {
                return match i {
                    1 => Way::Level(self.level(energy, dice)),
                    2 => Way::Caught,
                    _ => Way::Broken,
                };
            } else if left < 0.0 {
                break;
            }
        }
        Way::Elastic
    }

    /// The energy of a level \[eV\].
    pub fn level_energy(&self, level: usize) -> f64 {
        self.levels[level].0
    }

    /// The cosine of a turn, seen from the middle of the masses.
    fn cosine(&self, energy: f64, dice: &mut Dice) -> f64 {
        let roll = dice.roll() * ANGLES as f64;
        let (part, share) = (roll as usize, roll.fract());
        let above = self
            .angles
            .partition_point(|(e, _)| *e <= energy)
            .clamp(1, self.angles.len() - 1);
        let ((e0, a), (e1, b)) = (&self.angles[above - 1], &self.angles[above]);
        let t = ((energy - e0) / (e1 - e0)).clamp(0.0, 1.0);
        let end = |i: usize| a[i] + (b[i] - a[i]) * t;
        end(part) + (end(part + 1) - end(part)) * share
    }

    /// The speed of a nucleus of a gas that a neutron along z hits.
    fn target(&self, energy: f64, dice: &mut Dice) -> Vec3 {
        if energy > STILL * self.warmth {
            return [0.0; 3];
        }
        let scale = (self.warmth / self.ratio).sqrt();
        let fast = energy.sqrt() / scale;
        loop {
            // The way of MCNP: nuclei by their speed times that of the neutron, then by the speed
            // between them.
            let x2 = if dice.roll() * (2.0 + std::f64::consts::PI.sqrt() * fast) < 2.0 {
                dice.far() + dice.far()
            } else {
                let cos = libm::cos(std::f64::consts::FRAC_PI_2 * dice.roll());
                dice.far() + dice.far() * cos * cos
            };
            let x = x2.sqrt();
            let direction = dice.direction(false);
            let between = (fast * fast + x2 - 2.0 * fast * x * direction[2]).max(0.0);
            if dice.roll() * (fast + x) <= between.sqrt() {
                return direction.map(|v| v * x * scale);
            }
        }
    }

    /// Hit one, and leave a level behind that takes some energy \[eV\]. The answer is the energy of the
    /// neutron after that, and the cosine of its turn.
    pub fn hit(&self, energy: f64, level: f64, dice: &mut Dice) -> (f64, f64) {
        let target = self.target(energy, dice);
        let cos = if level > 0.0 {
            2.0 * dice.roll() - 1.0
        } else {
            self.cosine(energy, dice)
        };
        let direction = dice.direction(false);
        let after = bounce(energy.sqrt(), target, self.ratio, level, cos, direction).0;
        let fast = length(after);
        ((fast * fast).max(1e-9), after[2] / fast.max(1e-9))
    }
}

/// A neutron along z with some speed hits a nucleus. The cosine of its turn is seen from the middle of
/// the masses, and `around` is any direction, that says to which side it turns. The answer has the speeds
/// of both after that.
fn bounce(
    speed: f64,
    target: Vec3,
    ratio: f64,
    level: f64,
    cos: f64,
    around: Vec3,
) -> (Vec3, Vec3) {
    let between = [-target[0], -target[1], speed - target[2]];
    let middle: Vec3 = std::array::from_fn(|i| {
        (ratio * target[i] + if i == 2 { speed } else { 0.0 }) / (ratio + 1.0)
    });
    let before = length(between).max(1e-12);
    let line = between.map(|v| v / before);
    // What stays in the nucleus is missing from the motion of both.
    let after = (before * before - level * (ratio + 1.0) / ratio)
        .max(0.0)
        .sqrt();
    let aside: Vec3 = std::array::from_fn(|i| around[i] - dot(around, line) * line[i]);
    let size = length(aside).max(1e-12);
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let way: Vec3 = std::array::from_fn(|i| line[i] * cos + aside[i] / size * sin);
    (
        std::array::from_fn(|i| middle[i] + way[i] * after * ratio / (ratio + 1.0)),
        std::array::from_fn(|i| middle[i] - way[i] * after / (ratio + 1.0)),
    )
}

/// How the hydrogen in water at 293.6 K takes hits of slow neutrons. Its atoms swing and turn in their
/// molecules, and the molecules hold on to each other.
#[derive(Clone, Debug, Default)]
pub struct Bound {
    /// \[eV\], and chances \[barn\].
    energies: Vec<f64>,
    chances: Vec<f64>,
    /// For each energy: how likely a neutron has less than some energy after a hit, and that energy
    /// \[eV\]. Between each two of them, where equally likely parts of the cosine end.
    after: Vec<Vec<[f64; 2]>>,
    turns: Vec<Vec<f64>>,
}

impl Bound {
    /// For more energy than this, a gas is close enough \[eV\].
    pub fn most(&self) -> f64 {
        self.energies[self.energies.len() - 1]
    }

    fn chance(&self, energy: f64) -> f64 {
        let last = self.energies.len() - 1;
        let above = self.energies.partition_point(|e| *e <= energy);
        if above == 0 {
            // All of them take energy from the water, as often in any time.
            return self.chances[0] * (self.energies[0] / energy).sqrt();
        }
        let above = above.min(last);
        let (e0, e1) = (self.energies[above - 1], self.energies[above]);
        let t = libm::log(energy / e0) / libm::log(e1 / e0);
        self.chances[above - 1] * libm::pow(self.chances[above] / self.chances[above - 1], t)
    }

    /// The energy after a hit, and the cosine of the turn.
    pub fn hit(&self, energy: f64, dice: &mut Dice) -> (f64, f64) {
        let above = self
            .energies
            .partition_point(|e| *e <= energy)
            .clamp(1, self.energies.len() - 1);
        let (e0, e1) = (self.energies[above - 1], self.energies[above]);
        let share = (energy - e0) / (e1 - e0);
        let row = if dice.roll() < share {
            above
        } else {
            above - 1
        };
        let roll = dice.roll();
        let ends = &self.after[row];
        let part = ends.partition_point(|end| end[0] <= roll) - 1;
        let ([p0, low], [p1, high]) = (ends[part], ends[part + 1]);
        let after = low + (high - low) * (roll - p0) / (p1 - p0);
        // The row is that of a slightly different energy. Hits that change nearly nothing have to do so
        // from here too. For others, the energy after them hardly depends on the one before, and for a
        // neutron that is colder than all rows, none does.
        let own = self.energies[row];
        let change = after / own;
        let near = if change < 1.0 {
            change * change
        } else {
            1.0 / change
        };
        let after = if energy > self.energies[0] {
            after + (energy - own) * near
        } else {
            after
        };
        let roll = dice.roll() * TURNS as f64;
        let turns = &self.turns[row][part * (TURNS + 1) + roll as usize..];
        let cos = turns[0] + (turns[1] - turns[0]) * roll.fract();
        (after.max(1e-9), cos)
    }
}

/// Everything in the tables.
#[derive(Debug, Default)]
pub struct Nuclei {
    pub all: Vec<Nucleus>,
    pub water: Bound,
}

/// One nucleus as it is in the file.
#[derive(Default)]
struct Raw {
    head: [f64; 3],
    curves: [Curve; 3],
    levels: Vec<(f64, Curve)>,
    angles: Vec<(f64, [f64; ANGLES + 1])>,
}

pub static NUCLEI: LazyLock<Nuclei> = LazyLock::new(|| {
    let mut raw: Vec<Raw> = vec![];
    let mut water = Bound::default();
    let mut warmth = 293.6;
    for line in include_str!("../data/neutrons.txt").lines() {
        let (kind, rest) = line.split_once(' ').unwrap_or(("#", ""));
        let mut words = rest.split_ascii_whitespace();
        if kind == "#" {
            continue;
        }
        if kind == "t" {
            let mut number = || {
                let word = words.next().and_then(|word| word.parse().ok());
                word.expect("two numbers come first")
            };
            water.energies.push(number());
            water.chances.push(number());
            let ends = words.map(|word| {
                let (chance, energy) = word.split_once(':').expect("an end has two numbers");
                [chance, energy].map(|v| v.parse().expect("it is a number"))
            });
            water.after.push(ends.collect());
            continue;
        }
        if kind == "s" {
            let last = raw.last_mut().expect("a nucleus comes first");
            last.curves[0] = Curve::read(words);
            continue;
        }
        if let ("c" | "v" | "l", Some(last)) = (kind, raw.last_mut()) {
            let energy: f64 = words
                .next()
                .and_then(|word| word.parse().ok())
                .expect("an energy comes first");
            let curve = Curve::read(words);
            match kind {
                "c" => last.curves[1] = curve,
                "v" => last.curves[2] = curve,
                _ => last.levels.push((1e6 * energy, curve)),
            }
            continue;
        }
        let numbers: Vec<f64> = words
            .map(|word| word.parse().expect("it is a number"))
            .collect();
        match kind {
            "n" => raw.push(Raw {
                head: [numbers[0], numbers[1], numbers[2]],
                ..Default::default()
            }),
            "a" => {
                let mut ends = [1.0; ANGLES + 1];
                ends[0] = -1.0;
                ends[1..ANGLES].copy_from_slice(&numbers[1..]);
                let last = raw.last_mut().expect("a nucleus comes first");
                last.angles.push((numbers[0], ends));
            }
            "w" => warmth = numbers[0],
            _ => water.turns.push(numbers),
        }
    }
    let all = raw
        .into_iter()
        .map(|raw| {
            let number = raw.head[0] as u32;
            let ratio = raw.head[1];
            let hydrogen = number == 1;
            let warmth = WARMTH * if hydrogen { warmth / 293.6 } else { 1.0 };
            let [elastic, caught, broken] = &raw.curves;
            let sum = |energy: f64| raw.levels.iter().map(|(_, curve)| curve.at(energy)).sum();
            Nucleus {
                number,
                ratio,
                share: raw.head[2],
                elastic: Grid::new(|energy| {
                    if hydrogen && energy < water.most() {
                        return water.chance(energy);
                    }
                    elastic.at(energy.max(1e-5)) * moving(energy, ratio, warmth)
                }),
                caught: Grid::new(|energy| slow(caught, energy)),
                broken: Grid::new(|energy| slow(broken, energy)),
                left: Grid::new(sum),
                levels: raw.levels,
                angles: raw.angles,
                warmth,
            }
        })
        .collect();
    Nuclei { all, water }
});

/// Slower neutrons are swallowed as often in any time.
fn slow(curve: &Curve, energy: f64) -> f64 {
    if energy >= 1e-5 {
        return curve.at(energy);
    }
    curve.at(1.0001e-5) * (1e-5 / energy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Energy and momentum stay the same when a neutron hits a nucleus that moves, also when some energy
    /// stays inside.
    #[test]
    fn a_hit_keeps_energy_and_momentum() {
        let mut dice = Dice::new(3, 1);
        for i in 0..2000 {
            let ratio = [0.999_167, 9.93, 15.86][i % 3];
            let speed = 0.5 + dice.roll();
            let target = dice.direction(false).map(|v| 0.2 * v);
            let level = if i % 2 == 0 { 0.0 } else { 0.03 };
            let cos = 2.0 * dice.roll() - 1.0;
            let around = dice.direction(false);
            let (a, b) = bounce(speed, target, ratio, level, cos, around);
            for k in 0..3 {
                let before = ratio * target[k] + if k == 2 { speed } else { 0.0 };
                assert!((before - a[k] - ratio * b[k]).abs() < 1e-12);
            }
            let before = speed * speed + ratio * dot(target, target);
            let after = dot(a, a) + ratio * dot(b, b) + level;
            assert!((before - after).abs() < 1e-12, "{before} {after}");
        }
    }

    /// Single values of ENDF/B-VIII.0, at 0.0253 eV and higher.
    #[test]
    fn the_tables_have_known_values() {
        let nuclei = &NUCLEI.all;
        for (which, energy, way, right) in [
            (0, 0.0253, 2, 0.3326),
            (1, 0.0253, 3, 3844.0),
            (0, 1e6, 0, 4.246),
            (4, 1e4, 0, 3.772),
        ] {
            let found = nuclei[which].chances(Grid::place(energy))[way];
            println!("{which} {way} at {energy} eV: {found:.4} barn ({right})");
            assert!((found / right - 1.0).abs() < 0.01, "{found} {right}");
        }
    }
}
