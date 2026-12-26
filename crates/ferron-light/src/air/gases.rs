//! What there is in the air at each height, and how much of it a ray meets on its way out.

use std::f64::consts::PI;
use std::num::NonZero;

use super::face::Shape;
use super::haze::Drops;
use super::orders::share;
use super::waves::{Nodes, WAVES, Waves};

/// Kilometres from the middle of the Earth to its ground.
pub(crate) const GROUND: f64 = 6371.0;
/// Height in km above which there is nothing.
pub(crate) const TOP: f64 = 100.0;
/// The radius of the Sun on the sky at its mean distance, in radians.
pub(crate) const SUN: f64 = 0.004_652_4;

/// Molecules in a cubic metre of air at the ground, at 15 °C.
const MOLECULES: f64 = 2.546_9e25;
/// How much more than empty space that air bends light.
const BENDS: f64 = 2.78e-4;
/// Of light that molecules scatter, how much more goes to the sides than for perfect balls
/// (Chandrasekhar 1960, with 0.0279 for how little it is polarised there).
const GAMMA: f64 = 0.0279 / (2.0 - 0.0279);

/// Molecules of ozone in a cubic metre, in 1e17, every 2 km from 2 to 74 km (Krueger and Minzner 1976).
/// Together, they are 345 Dobson units.
const OZONE: [f64; 37] = [
    6.8, 5.8, 5.7, 6.5, 11.3, 20.2, 23.5, 29.5, 40.4, 47.7, 48.6, 45.4, 40.3, 32.4, 25.2, 20.3,
    15.8, 12.2, 8.73, 6.07, 3.98, 2.74, 1.69, 1.03, 0.664, 0.384, 0.255, 0.161, 0.112, 0.0733,
    0.0481, 0.0317, 0.0172, 0.0075, 0.0054, 0.0022, 0.0017,
];

/// The density of the air over that at the ground, at a height in km: the U.S. Standard Atmosphere of
/// 1976, and an even fall by a factor of e every 5.6 km above 86 km.
fn air_at(height: f64) -> f64 {
    /// Kelvins that a kilometre of air weighs against.
    const WEIGHT: f64 = 34.163_2;
    /// Where each layer begins, and how much warmer it gets each km.
    const LAYERS: [(f64, f64); 7] = [
        (0.0, -6.5),
        (11.0, 0.0),
        (20.0, 1.0),
        (32.0, 2.8),
        (47.0, 0.0),
        (51.0, -2.8),
        (71.0, -2.0),
    ];
    let within = height.clamp(0.0, 86.0);
    // Heights at which gravity would have done the same work if it were the same everywhere.
    let level = 6356.766 * within / (6356.766 + within);
    let (mut warm, mut pressure) = (288.15, 1.0);
    for (i, (from, rise)) in LAYERS.iter().enumerate() {
        let to = LAYERS.get(i + 1).map_or(f64::INFINITY, |next| next.0);
        let far = level.min(to) - from;
        let then = warm + rise * far;
        pressure *= if *rise == 0.0 {
            libm::exp(-WEIGHT * far / warm)
        } else {
            libm::pow(warm / then, WEIGHT / rise)
        };
        warm = then;
        if level <= to {
            break;
        }
    }
    pressure * 288.15 / warm * libm::exp(-(height - within) / 5.6)
}

/// The cross-section of a molecule of air in m² (Bodhaine and others 1999, equation 29).
fn scatters(nanometres: f64) -> f64 {
    let two = libm::pow(nanometres * 1e-3, 2.0);
    1e-32 * (1.045_599_6 - 341.290_61 / two - 0.902_308_5 * two)
        / (1.0 + 0.002_705_988_9 / two - 85.968_563 * two)
}

/// Things in the air that light can meet.
pub(crate) const KINDS: usize = 4;
pub(crate) const AIR: usize = 0;
pub(crate) const HAZE: usize = 1;
pub(crate) const HIGH: usize = 2;
pub(crate) const OZONES: usize = 3;

/// How dense each of them is at a height, over some fixed amount: that at the ground, or at 20 km for the
/// haze high up and ozone.
type Dense = [f64; KINDS];

/// The order up to which light that was scattered more than once is known in every direction.
pub(crate) const ORDER: usize = 6;

/// The air above a place, with what is in it.
#[derive(Clone, Debug)]
pub(crate) struct Gases {
    pub nodes: Nodes,
    /// Densities every 0.1 km.
    profile: Vec<Dense>,
    /// What a beam loses in each km where the density is 1, after the sharp peak of haze straight on is
    /// taken for light that was never scattered (Wiscombe 1977).
    pub takes: [Waves; KINDS],
    /// The part of that which goes on in another direction.
    pub scatters: [Waves; KINDS],
    /// The mean of each Legendre polynomial for those directions.
    pub moments: [[Waves; ORDER + 1]; KINDS],
    /// The same without that change, for the slow way and for the light of the Sun itself.
    pub takes_all: [Waves; KINDS],
    pub scatters_all: [Waves; KINDS],
    pub haze: Drops,
    pub high: Drops,
    /// How much more than empty space the air at the ground bends light.
    bends: f64,
}

/// How light goes on from molecules, for each steradian.
#[inline]
pub(crate) fn molecule_glow(cosine: f32) -> f32 {
    const ONE: f32 = (3.0 / (16.0 * PI * (1.0 + 2.0 * GAMMA)) * (1.0 + 3.0 * GAMMA)) as f32;
    const TWO: f32 = (3.0 / (16.0 * PI * (1.0 + 2.0 * GAMMA)) * (1.0 - GAMMA)) as f32;
    ONE + TWO * cosine * cosine
}

/// What is in the air besides air.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Contents {
    /// What haze takes at the ground in each km at 550 nm, and the height over which there is less by e.
    pub haze: f64,
    pub haze_height: f64,
    /// How much of the light the haze high up takes on the way from the ground to space, as a power of e.
    pub high: f64,
    /// Dobson units.
    pub ozone: f64,
    /// Whether air bends light. Others leave it out, so this is for comparisons.
    pub bends: bool,
}

impl Gases {
    pub fn new(nodes: Nodes, contents: &Contents, haze: Drops, high: Drops) -> Self {
        // As in OPAC: a part that gets thinner like the air up to 12 km, and an even one up to 35 km. The
        // edges are soft, because nothing in the air ends all at once.
        let high_at = |height: f64| {
            let soft = |from: f64, wide: f64| 1.0 / (1.0 + libm::exp((height - from) / wide));
            let low = 0.013 / 4.44 * libm::exp(-height / 8.0) * soft(12.0, 0.7);
            low + 0.005 / 23.0 * (1.0 - soft(12.0, 0.7)) * soft(33.0, 1.5)
        };
        let ozone_at = |height: f64| {
            let at = (height / 2.0 - 1.0).clamp(0.0, 35.999);
            let i = at as usize;
            let number = OZONE[i] + (OZONE[i + 1] - OZONE[i]) * (at - i as f64);
            number * if height > 74.0 { 0.0 } else { 1.0 }
        };
        let count = (TOP * 10.0) as usize + 1;
        let profile: Vec<Dense> = (0..count)
            .map(|i| {
                let height = i as f64 / 10.0;
                [
                    air_at(height),
                    libm::exp(-height / contents.haze_height),
                    high_at(height),
                    ozone_at(height),
                ]
            })
            .collect();
        let none = [0.0; WAVES];
        // Per km: 1e3 m in each.
        let air = nodes.map(|at| scatters(at) * MOLECULES * 1e3);
        // What the profile holds in all.
        let held = |kind: usize| profile.iter().map(|dense| dense[kind]).sum::<f64>() / 10.0;
        let scale = (contents.high / held(HIGH)) as f32;
        let ozone = contents.ozone * 2.686_7e20 / held(OZONES);
        let takes_all = [
            air,
            haze.out.map(|part| part * contents.haze as f32),
            high.out.map(|part| part * scale),
            nodes.map(|at| super::waves::ozone(at) * ozone),
        ];
        let part = |takes: &Waves, goes_on: &Waves| std::array::from_fn(|i| takes[i] * goes_on[i]);
        let scatters_all = [
            air,
            part(&takes_all[HAZE], &haze.goes_on),
            part(&takes_all[HIGH], &high.goes_on),
            none,
        ];
        let (mut takes, mut scatters) = (takes_all, scatters_all);
        let mut moments = [[none; ORDER + 1]; KINDS];
        moments[AIR][0] = [1.0; WAVES];
        moments[AIR][2] = [((1.0 - GAMMA) / (10.0 * (1.0 + 2.0 * GAMMA))) as f32; WAVES];
        for (kind, drops) in [(HAZE, &haze), (HIGH, &high)] {
            for wave in 0..WAVES {
                let glow = &drops.glow[wave];
                let peak = glow.moment(ORDER + 1) as f32;
                for (order, moments) in moments[kind].iter_mut().enumerate() {
                    moments[wave] = (glow.moment(order) as f32 - peak) / (1.0 - peak);
                }
                takes[kind][wave] -= peak * scatters[kind][wave];
                scatters[kind][wave] *= 1.0 - peak;
            }
        }
        Self {
            nodes,
            profile,
            takes,
            scatters,
            moments,
            takes_all,
            scatters_all,
            haze,
            high,
            bends: if contents.bends { BENDS } else { 0.0 },
        }
    }

    /// What a beam loses at other wavelengths, in each km where the density is 1.
    pub fn takes_at(&self, nodes: &Nodes) -> [Waves; KINDS] {
        // Molecules and ozone change by formulas, and haze so slowly that a line between two nodes is right.
        let ozone = |nodes: &Nodes| nodes.map(super::waves::ozone);
        let here = ozone(&self.nodes);
        let scale = self.takes_all[OZONES].iter().sum::<f32>() / here.iter().sum::<f32>();
        let between = |kind: usize| {
            nodes.map(|at| {
                let i = self
                    .nodes
                    .at
                    .partition_point(|node| *node <= at)
                    .clamp(1, WAVES - 1);
                let (from, to) = (self.nodes.at[i - 1], self.nodes.at[i]);
                let (a, b) = (self.takes_all[kind][i - 1], self.takes_all[kind][i]);
                f64::from(a) + f64::from(b - a) * (at - from) / (to - from)
            })
        };
        [
            nodes.map(|at| scatters(at) * MOLECULES * 1e3),
            between(HAZE),
            between(HIGH),
            ozone(nodes).map(|part| part * scale),
        ]
    }

    /// Densities at a height in km.
    #[inline]
    pub fn dense(&self, height: f64) -> [f32; KINDS] {
        let at = (height * 10.0).clamp(0.0, (self.profile.len() - 1) as f64 - 1e-6);
        let i = at as usize;
        let share = at - i as f64;
        let (low, high) = (&self.profile[i], &self.profile[i + 1]);
        std::array::from_fn(|kind| (low[kind] + (high[kind] - low[kind]) * share) as f32)
    }
}

/// The height in km after a way from a height in a direction whose cosine with straight up is known.
#[inline]
pub(crate) fn height_after(height: f64, up: f64, far: f64) -> f64 {
    // Without taking the difference of two large numbers.
    let from = GROUND + height;
    let more = far * (2.0 * from * up + far) + height * (2.0 * GROUND + height);
    more / (GROUND + (GROUND * GROUND + more).max(0.0).sqrt())
}

/// How far it is from a height to the ground, or to where the air ends. The flag says that it is the ground.
pub(crate) fn way_out(height: f64, up: f64) -> (f64, bool) {
    let from = GROUND + height;
    let below = height * (2.0 * GROUND + height);
    let to_ground = from * from * up * up - below;
    if up < 0.0 && to_ground >= 0.0 {
        return (below / (-from * up + to_ground.sqrt()), true);
    }
    let above = (TOP - height) * (2.0 * GROUND + TOP + height);
    let root = (from * from * up * up + above).max(0.0).sqrt();
    let far = if up >= 0.0 {
        above / (from * up + root).max(1e-12)
    } else {
        root - from * up
    };
    (far, false)
}

/// The cosine with straight up of the lowest direction from a height that doesn't meet the ground.
pub(crate) fn horizon(height: f64) -> f64 {
    let part = GROUND / (GROUND + height);
    -(1.0 - part * part).max(0.0).sqrt()
}

/// A length for the next step along a ray: as long as the air stays nearly the same.
#[inline]
pub(crate) fn step(height: f64, up: f64, fine: f64) -> f64 {
    let rise = fine * (height + 1.0);
    ((up * up + 2.0 * rise / GROUND).sqrt() - up.abs()) * GROUND
}

const HEIGHTS: usize = 72;
const COLUMNS: usize = KINDS + 2;
const FLAT: usize = KINDS;
const LIFT: usize = KINDS + 1;
const TURNS: usize = 128;

/// How much of each thing sunlight meets on its way to any height, from any direction. Air bends light a
/// little, by half a degree at the horizon, so one sees the Sun for some minutes after it has set.
#[derive(Clone, Debug)]
pub(crate) struct Columns {
    /// Logarithms, by height and by the angle over the lowest one that still gets there: kilometres with a
    /// density of 1, how much flatter the air makes the Sun look, and by how much it lifts it.
    table: Vec<[f32; COLUMNS]>,
    /// That angle for each height, from straight up, before the air has bent the light.
    lowest: Vec<f64>,
}

impl Columns {
    pub fn new(gases: &Gases, threads: NonZero<usize>) -> Self {
        let found = share(threads, HEIGHTS, |i| {
            Self::at_height(gases, Self::height_of(i))
        });
        let lowest = found.iter().map(|(lowest, _)| *lowest).collect();
        let table = found.into_iter().flat_map(|(_, row)| row).collect();
        Self { table, lowest }
    }

    /// The lowest angle at which light gets to a height, and what it meets from there upwards.
    fn at_height(gases: &Gases, height: f64) -> (f64, Vec<[f32; COLUMNS]>) {
        let first = libm::acos(horizon(height));
        // More angles than in the table, by what they are at the end.
        const FINE: usize = 2 * TURNS;
        let mut ways: Vec<(f64, [f64; COLUMNS])> = (0..FINE)
            .map(|j| {
                let over = j as f64 / (FINE - 1) as f64;
                let angle = first * (1.0 - over * over);
                let (sums, turn) = bent(gases, height, angle);
                let mut all = [0.0; COLUMNS];
                all[..KINDS].copy_from_slice(&sums);
                all[LIFT] = turn;
                (angle + turn, all)
            })
            .collect();
        for j in 0..FINE {
            let (from, to) = (&ways[j.saturating_sub(1)], &ways[(j + 1).min(FINE - 1)]);
            let wide = from.0 - to.0;
            ways[j].1[FLAT] = (1.0 - (from.1[LIFT] - to.1[LIFT]) / wide).clamp(0.1, 1.0);
        }
        let lowest = ways[0].0;
        let mut j = 0;
        let row = (0..TURNS)
            .map(|turn| {
                let over = turn as f64 / (TURNS - 1) as f64;
                let angle = lowest * (1.0 - over * over);
                while j + 2 < FINE && ways[j + 1].0 > angle {
                    j += 1;
                }
                let (from, to) = (&ways[j], &ways[j + 1]);
                let share = ((from.0 - angle) / (from.0 - to.0)).clamp(0.0, 1.0);
                std::array::from_fn(|i| {
                    let [a, b] = [from.1[i], to.1[i]].map(|sum| libm::log(sum.max(1e-12)));
                    (a + (b - a) * share) as f32
                })
            })
            .collect();
        (lowest, row)
    }

    fn height_of(i: usize) -> f64 {
        TOP * libm::pow(i as f64 / (HEIGHTS - 1) as f64, 2.0)
    }

    /// The angle in radians of a direction over the lowest one from which light gets to a height. `up` is
    /// the cosine with straight up, without bending.
    #[inline]
    pub fn over(&self, height: f64, up: f64) -> f64 {
        let (i, share) = Self::place(height);
        let lowest = self.lowest[i] + (self.lowest[i + 1] - self.lowest[i]) * share;
        lowest - libm::acosf(up as f32) as f64
    }

    #[inline]
    fn place(height: f64) -> (usize, f64) {
        let at =
            ((height / TOP).max(0.0).sqrt() * (HEIGHTS - 1) as f64).min(HEIGHTS as f64 - 1.001);
        (at as usize, at.fract())
    }

    #[inline]
    pub fn sums(&self, height: f64, over: f64) -> [f32; COLUMNS] {
        let (i, share) = Self::place(height);
        let lowest = self.lowest[i] + (self.lowest[i + 1] - self.lowest[i]) * share;
        let at =
            ((over / lowest).clamp(0.0, 1.0).sqrt() * (TURNS - 1) as f64).min(TURNS as f64 - 1.001);
        let (j, across) = (at as usize, at.fract() as f32);
        let share = share as f32;
        let mut sums = [0.0; COLUMNS];
        for (kind, sum) in sums.iter_mut().enumerate() {
            let row = |i: usize| {
                let (a, b) = (
                    self.table[i * TURNS + j][kind],
                    self.table[i * TURNS + j + 1][kind],
                );
                a + (b - a) * across
            };
            let (low, high) = (row(i), row(i + 1));
            *sum = libm::expf(low + (high - low) * share);
        }
        sums
    }

    /// The part of the Sun that gets to a height, with its middle at a direction whose cosine with straight
    /// up is known: how much of its disc is over the horizon, and what the air leaves of it.
    #[inline]
    pub fn sun(&self, takes: &[Waves; KINDS], height: f64, up: f64) -> Option<Waves> {
        self.sun_seen(takes, height, up).map(|(sun, _)| sun)
    }

    /// That, and the angle over the flat horizon at which one sees the middle of the part that isn't hidden.
    #[inline]
    pub fn sun_seen(&self, takes: &[Waves; KINDS], height: f64, up: f64) -> Option<(Waves, f64)> {
        let over = self.over(height, up);
        if over <= -SUN {
            return None;
        }
        // The middle of what one can see.
        let middle = if over < SUN { (over + SUN) / 2.0 } else { over };
        let sums = self.sums(height, middle);
        let powers = std::array::from_fn(|wave| {
            -(0..KINDS)
                .map(|kind| sums[kind] * takes[kind][wave])
                .sum::<f32>()
        });
        // The air bends light, but doesn't change how bright it is. So the Sun is dimmer by as much as it looks
        // flatter.
        let seen = disc(over / SUN) as f32 * sums[FLAT];
        let angle = middle - over + PI / 2.0 - f64::from(libm::acosf(up as f32));
        let light = super::waves::exp(&powers).map(|part| part * seen);
        Some((light, angle + f64::from(sums[LIFT])))
    }

    /// What the air makes of the disc of the Sun, in radii of the disc: how far its middle is over that of the
    /// part one sees, how flat it is, where the horizon cuts it, and how much brighter it gets upwards.
    pub fn disc_seen(&self, gases: &Gases, height: f64, up: f64) -> Shape {
        let over = self.over(height, up);
        let middle = if over < SUN {
            (over.max(-SUN) + SUN) / 2.0
        } else {
            over
        };
        let flat = f64::from(self.sums(height, middle)[FLAT]);
        let part = |over: f64| {
            let sums = self.sums(height, over);
            gases
                .nodes
                .bands(&super::waves::exp(&std::array::from_fn(|wave| {
                    -(0..KINDS)
                        .map(|kind| sums[kind] * gases.takes_all[kind][wave])
                        .sum::<f32>()
                })))
        };
        let (low, high) = ((middle - 0.5 * SUN).max(0.0), middle + 0.5 * SUN);
        let (dim, bright) = (part(low), part(high));
        let radii = ((high - low) / SUN * flat) as f32;
        Shape {
            middle: ((over - middle) / SUN * flat) as f32,
            flat: flat as f32,
            cut: (-middle / SUN * flat) as f32,
            slope: std::array::from_fn(|band| {
                let (dim, bright) = (dim[band].max(1e-6), bright[band].max(1e-6));
                (libm::logf(bright / dim) / radii).clamp(-6.0, 6.0)
            }),
        }
    }
}

/// The part of a disc that is over a line, whose middle is so many radii above it.
pub(crate) fn disc(over: f64) -> f64 {
    if over >= 1.0 {
        return 1.0;
    }
    if over <= -1.0 {
        return 0.0;
    }
    1.0 - (libm::acos(over) - over * (1.0 - over * over).sqrt()) / PI
}

/// Follow a ray from a height until it leaves the air: what it meets, and by how much it turns downwards. An
/// angle is from straight up.
fn bent(gases: &Gases, height: f64, angle: f64) -> ([f64; KINDS], f64) {
    let bends = |height: f64| {
        let dense = |height: f64| f64::from(gases.dense(height)[AIR]);
        let from = (height - 0.05).max(0.0);
        let slope = (dense(from + 0.1) - dense(from)) / 0.1 * gases.bends;
        slope / (1.0 + gases.bends * dense(height))
    };
    let mut sums = [0.0; KINDS];
    let mut turn = 0.0;
    let (mut height, mut angle) = (height, angle);
    for _ in 0..4000 {
        let far =
            step(height, libm::cos(angle), 0.03).min(way_out(height, libm::cos(angle)).0.max(1e-6));
        // How height, angle and turn change with each km, first here, then in the middle of the step.
        let change = |height: f64, angle: f64| {
            let turn = -bends(height) * libm::sin(angle);
            (turn, turn - libm::sin(angle) / (GROUND + height))
        };
        let up = libm::cos(angle);
        let middle = height_after(height, up, far / 2.0).max(0.0);
        let (turns, turns_all) = change(middle, angle + change(height, angle).1 * far / 2.0);
        // The bend moves the end of the step, too.
        let next = height_after(height, libm::cos(angle + turns * far / 2.0), far).max(0.0);
        for (sum, dense) in sums.iter_mut().zip(gases.dense(middle)) {
            *sum += f64::from(dense) * far;
        }
        turn += turns * far;
        angle += turns_all * far;
        height = next;
        if height >= TOP - 1e-6 && libm::cos(angle) > 0.0 {
            break;
        }
    }
    (sums, turn)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::air::haze::HazeKind;
    use crate::air::orders::Detail;

    pub fn usual() -> Gases {
        let nodes = Nodes::default();
        Gases::new(
            nodes.clone(),
            &Contents {
                haze: 0.075,
                haze_height: 1.77,
                high: 0.018,
                ozone: 300.0,
                bends: true,
            },
            Drops::haze(HazeKind::Usual, &nodes),
            Drops::high(&nodes),
        )
    }

    /// The U.S. Standard Atmosphere of 1976 at some heights, in kg/m³.
    #[test]
    fn the_air_is_as_dense_as_in_the_standard() {
        for (height, want) in [
            (0.0, 1.225),
            (5.0, 0.736_43),
            (11.0, 0.364_80),
            (20.0, 0.088_910),
            (30.0, 0.018_410),
            (50.0, 1.026_9e-3),
            (70.0, 8.282_9e-5),
        ] {
            let found = air_at(height) * 1.225;
            assert!(
                (found / want - 1.0).abs() < 2e-3,
                "{height}: {found} {want}"
            );
        }
    }

    /// How much air takes on the way straight down (Bodhaine and others 1999, table 3, for 1013.25 hPa), and
    /// how much more of it there is lower on the sky (Kasten and Young 1989).
    #[test]
    fn light_meets_as_much_air_as_was_measured() {
        let gases = usual();
        let columns = Columns::new(&gases, Detail::default().threads);
        let straight = columns.sums(0.0, columns.over(0.0, 1.0));
        let depth = f64::from(straight[AIR]) * MOLECULES * 1e3;
        for (at, want) in [(400.0, 0.3603), (550.0, 0.0973), (700.0, 0.0365)] {
            let found = depth * scatters(at);
            println!("{at} nm: {found:.4}, measured {want}");
            assert!((found / want - 1.0).abs() < 0.01, "{at}: {found}");
        }
        let high = straight[HIGH] * gases.takes_all[HIGH][7];
        assert!((high / 0.018 - 1.0).abs() < 0.02, "{high}");
        for seen in [
            90.0_f64, 60.0, 30.0, 15.0, 10.0, 5.0, 3.0, 2.0, 1.0, 0.5, 0.0,
        ] {
            let (sums, turn) = bent(&gases, 0.0, (90.0 - seen).to_radians());
            let formula =
                1.0 / (libm::sin(seen.to_radians()) + 0.50572 * libm::pow(seen + 6.07995, -1.6364));
            let found = sums[AIR] / f64::from(straight[AIR]);
            // The other formula is from Bennett (1982), in minutes of arc.
            let bent = 1.0 / libm::tan((seen + 7.31 / (seen + 4.4)).to_radians());
            println!(
                "{seen}°: {found:.3} {formula:.3}, bent by {:.2}' {bent:.2}'",
                turn.to_degrees() * 60.0
            );
            assert!(
                (found / formula - 1.0).abs() < 0.02,
                "{seen}°: {found} {formula}"
            );
            assert!(
                (turn.to_degrees() * 60.0 - bent).abs() < 0.05 * bent + 0.1,
                "{seen}°"
            );
            // And by the table.
            let sums = columns.sums(
                0.0,
                columns.over(0.0, libm::cos((90.0 - seen).to_radians() + turn)),
            );
            assert!(
                (f64::from(sums[AIR]) / f64::from(straight[AIR]) / found - 1.0).abs() < 0.004,
                "{seen}°"
            );
        }
    }
}
