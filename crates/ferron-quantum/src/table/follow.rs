//! Following light from part to part.

use std::collections::BTreeMap;
use std::f64::consts::SQRT_2;

use super::{DIRECTIONS, Kind, Light, Table};
use crate::Complex;

/// Light with less of a chance than this isn't followed any further.
const FAINT: f64 = 1e-13;

/// Most pieces of beams.
const MOST: usize = 3000;

/// How far light has gone: steps along the holes, steps across them, and what delays add, in
/// lengths of a photon.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Way {
    straight: i32,
    slanted: i32,
    extra: f64,
}

impl Way {
    fn length(self, coherence: f64) -> f64 {
        f64::from(self.straight) + f64::from(self.slanted) * SQRT_2 + self.extra * coherence
    }

    /// How much two packets with these ways overlap.
    fn overlap(self, other: Self, coherence: f64) -> f64 {
        let holes = Self { extra: 0.0, ..self }.length(1.0)
            - Self {
                extra: 0.0,
                ..other
            }
            .length(1.0);
        let apart = holes / coherence + self.extra - other.extra;
        libm::exp(-0.5 * apart * apart)
    }
}

/// How light leaves a part: how far it has gone, in total and in each kind of step, the hole, and
/// the direction.
type Leaving = (u64, i32, i32, u64, [i32; 2], u8);

/// For each way to start, the amplitudes of both polarisations.
pub(super) type Amplitudes = Vec<[Complex; 2]>;

/// A straight piece of a beam, from one part to the next or to the edge of the table.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// The hole where it starts.
    pub from: [i32; 2],
    /// The hole where it ends. It can be one step off the table.
    pub to: [i32; 2],
    /// Which of the [`DIRECTIONS`] it has.
    pub direction: u8,
    /// How far light has gone from its source when it gets here, in distances between holes.
    pub start: f64,
    /// And when it leaves.
    pub end: f64,
    pub(super) amplitudes: Amplitudes,
}

/// Light that ends in something that can click.
#[derive(Clone, Debug, PartialEq)]
pub struct Landing {
    /// The number of the part.
    pub part: usize,
    /// How far light has gone until it gets there.
    pub after: f64,
    pub(super) direction: u8,
    pub(super) way: Way,
    pub(super) amplitudes: Amplitudes,
}

/// What a beam looks like in one place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Glow {
    /// How many photons there are on average. For a single one, the chance to find it.
    pub photons: f64,
    /// The angle of the amplitude in radians, from -pi to pi.
    pub phase: f64,
    /// How much of the light has that phase, from 0 for light without any to 1.
    pub sure: f64,
    /// How much more of it is polarised along the table than upright, from -1 to 1.
    pub along: f64,
}

/// All light on a table.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Beams {
    /// Pieces of beams, in the order in which light gets there.
    pub segments: Vec<Segment>,
    /// Where light ends in detectors.
    pub landings: Vec<Landing>,
    /// How each of the segments looks.
    pub glows: Vec<Glow>,
}

impl Beams {
    /// How far light goes until all of it has arrived somewhere.
    pub fn longest(&self) -> f64 {
        self.segments.iter().map(|s| s.end).fold(0.0, f64::max)
    }
}

impl Table {
    /// Where the light is, if the parts in `others` have their other setting.
    pub fn beams(&self, others: &[usize]) -> Beams {
        let kinds = self.kinds(others);
        let light = self.light(&kinds);
        let mut beams = self.follow(&kinds, &light);
        let one = light.one_photon();
        let main = main_part(&one);
        beams.glows = beams
            .segments
            .iter()
            .map(|segment| glow(&segment.amplitudes, &one, &main))
            .collect();
        beams
    }

    /// Follow the light of each way to start until it ends somewhere, or is hardly there any more.
    pub(super) fn follow(&self, kinds: &[Kind], light: &Light) -> Beams {
        let count = light.starts.len();
        let mut beams = Beams::default();
        // Light on its way out of a part, in the order of how far it has gone. Beams that leave
        // the same part at the same time in the same direction are one.
        let mut waiting: BTreeMap<Leaving, (Way, Amplitudes)> = BTreeMap::new();
        let coherence = self.coherence;
        let key = |way: Way, at: [i32; 2], direction: u8| {
            // Longer ways have more bits, because no way is below 0.
            let order = |x: f64| (x + 1e6).to_bits();
            let far = order(way.length(coherence));
            (
                far,
                way.straight,
                way.slanted,
                order(way.extra),
                at,
                direction,
            )
        };
        for (i, start) in light.starts.iter().enumerate() {
            let at = self.parts[start.part].at;
            let (_, amplitudes) = waiting
                .entry(key(Way::default(), at, start.direction))
                .or_insert_with(|| (Way::default(), vec![Default::default(); count]));
            amplitudes[i] = start.polarisation;
        }
        while let Some(((.., at, direction), (way, amplitudes))) = waiting.pop_first() {
            let faint = amplitudes.iter().flatten().all(|a| a.power() < FAINT);
            if faint || beams.segments.len() >= MOST {
                continue;
            }
            let (to, steps, next) = self.next(at, direction);
            let mut after = way;
            if direction.is_multiple_of(2) {
                after.straight += steps;
            } else {
                after.slanted += steps;
            }
            beams.segments.push(Segment {
                from: at,
                to,
                direction,
                start: way.length(coherence),
                end: after.length(coherence),
                amplitudes: amplitudes.clone(),
            });
            let Some(part) = next else {
                continue;
            };
            if kinds[part].clicks() {
                beams.landings.push(Landing {
                    part,
                    after: after.length(coherence),
                    direction,
                    way: after,
                    amplitudes,
                });
                continue;
            }
            if let Kind::Delay { length } = kinds[part] {
                after.extra += length;
            }
            for (direction, by) in through(kinds[part], self.parts[part].turn, direction)
                .into_iter()
                .flatten()
            {
                let (_, there) = waiting
                    .entry(key(after, to, direction))
                    .or_insert_with(|| (after, vec![Default::default(); count]));
                for (there, [x, y]) in there.iter_mut().zip(&amplitudes) {
                    there[0] += by[0][0] * *x + by[0][1] * *y;
                    there[1] += by[1][0] * *x + by[1][1] * *y;
                }
            }
        }
        beams
    }

    /// Where a beam ends, after how many steps, and at which part.
    fn next(&self, from: [i32; 2], direction: u8) -> ([i32; 2], i32, Option<usize>) {
        let [dx, dy] = DIRECTIONS[usize::from(direction)];
        let mut steps = 0;
        let mut at = from;
        loop {
            at = [at[0] + dx, at[1] + dy];
            steps += 1;
            let part = self.part_at(at);
            if part.is_some() || !self.has(at) {
                return (at, steps, part);
            }
        }
    }
}

type Matrix = [[Complex; 2]; 2];

fn times(by: Complex) -> Matrix {
    [[by, Complex::ZERO], [Complex::ZERO, by]]
}

/// Where light goes from a part, and what happens to its polarisation.
fn through(kind: Kind, turn: u8, direction: u8) -> [Option<(u8, Matrix)>; 2] {
    let ahead = |by| [Some((direction, by)), None];
    let real = |rows: [[f64; 2]; 2]| rows.map(|row| row.map(Complex::from));
    // A surface at an angle of `turn` halves of an eighth sends light on to the mirror image of its
    // direction.
    let back = (turn + 16 - direction) % 8;
    let edge_on = back == direction;
    match kind {
        Kind::Gap | Kind::Delay { .. } | Kind::Bomb { live: false } => ahead(times(Complex::ONE)),
        Kind::Mirror => {
            // Past a mirror that is seen from the side.
            [Some((back, times(Complex::ONE))), None]
        }
        Kind::Splitter { .. } | Kind::PolarisingSplitter if edge_on => ahead(times(Complex::ONE)),
        Kind::Splitter { reflects } => [
            Some((direction, times(libm::sqrt(1.0 - reflects).into()))),
            Some((back, times(Complex::new(0.0, libm::sqrt(reflects))))),
        ],
        Kind::PolarisingSplitter => [
            Some((direction, real([[1.0, 0.0], [0.0, 0.0]]))),
            Some((back, real([[0.0, 0.0], [0.0, 1.0]]))),
        ],
        Kind::Phase { angle } => ahead(times(Complex::turned(1.0, angle.to_radians()))),
        Kind::Polariser { angle } => {
            let (s, c) = libm::sincos(angle.to_radians());
            ahead(real([[c * c, c * s], [c * s, s * s]]))
        }
        Kind::HalfWave { angle } => {
            let (s, c) = libm::sincos(2.0 * angle.to_radians());
            ahead(real([[c, s], [s, -c]]))
        }
        Kind::QuarterWave { angle } => {
            let (s, c) = libm::sincos(angle.to_radians());
            let part = |one: f64, late: f64| Complex::new(one, late);
            ahead([
                [part(c * c, s * s), part(c * s, -c * s)],
                [part(c * s, -c * s), part(s * s, c * c)],
            ])
        }
        Kind::Filter { passes } => ahead(times(libm::sqrt(passes).into())),
        Kind::Photon { .. }
        | Kind::Laser { .. }
        | Kind::Lamp { .. }
        | Kind::Crystal { .. }
        | Kind::Detector { .. }
        | Kind::Bomb { live: true }
        | Kind::Stop => [None, None],
    }
}

impl Light {
    /// How much each pair of starts has to do with each other when only one photon is looked at:
    /// the mean of what puts a photon into the first after taking one out of the second.
    fn one_photon(&self) -> Vec<Complex> {
        let count = self.starts.len();
        let mut one = vec![Complex::ZERO; count * count];
        // Take one photon out of each product, in every way.
        let mut less: BTreeMap<Vec<usize>, Vec<Complex>> = BTreeMap::new();
        for (amplitude, photons) in &self.terms {
            for (i, start) in photons.iter().enumerate() {
                let mut rest = photons.clone();
                rest.remove(i);
                rest.sort_unstable();
                less.entry(rest)
                    .or_insert_with(|| vec![Complex::ZERO; count])[*start] += *amplitude;
            }
        }
        for (rest, amplitudes) in &less {
            for (i, a) in amplitudes.iter().enumerate() {
                for (j, b) in amplitudes.iter().enumerate() {
                    one[i * count + j] += a.conj() * *b * super::several(rest);
                }
            }
        }
        for (i, a) in &self.lasers {
            for (j, b) in &self.lasers {
                one[i * count + j] += a.conj() * *b;
            }
        }
        for (i, mean) in &self.heat {
            one[i * count + i] += (*mean).into();
        }
        one
    }
}

/// The largest part of the light that is one wave, as amplitudes for all starts, if one is larger
/// than all others. Its length says by how much.
fn main_part(one: &[Complex]) -> Vec<Complex> {
    let count = libm::sqrt(one.len() as f64).round() as usize;
    let apply = |v: &[Complex]| -> Vec<Complex> {
        (0..count)
            .map(|j| (0..count).map(|i| one[i * count + j] * v[i]).sum())
            .collect()
    };
    let strength = |v: &[Complex]| v.iter().map(|a| a.power()).sum::<f64>();
    // Two starts that are as strong have no common wave, whatever this finds.
    let mut v: Vec<Complex> = (0..count)
        .map(|i| Complex::turned(1.0, 0.7 * i as f64))
        .collect();
    let mut value = 0.0;
    for _ in 0..200 {
        let next = apply(&v);
        let size = libm::sqrt(strength(&next));
        if size == 0.0 {
            return vec![Complex::ZERO; count];
        }
        value = size;
        v = next.into_iter().map(|a| a * (1.0 / size)).collect();
    }
    let total: f64 = (0..count).map(|i| one[i * count + i].re).sum();
    // The rest can be another wave that is almost as strong.
    let squares: f64 = one.iter().map(|a| a.power()).sum();
    let second = libm::sqrt((squares - value * value).max(0.0)).min(total - value);
    let lead = ((value - second) / value).max(0.0);
    v.into_iter()
        .map(|a| a * libm::sqrt(value * lead))
        .collect()
}

fn glow(amplitudes: &Amplitudes, one: &[Complex], main: &[Complex]) -> Glow {
    let count = amplitudes.len();
    let power = |polarisation: usize| -> f64 {
        let mut sum = Complex::ZERO;
        for (i, a) in amplitudes.iter().enumerate() {
            for (j, b) in amplitudes.iter().enumerate() {
                sum += one[i * count + j] * a[polarisation].conj() * b[polarisation];
            }
        }
        sum.re
    };
    let [along, up] = [power(0), power(1)];
    let photons = along + up;
    if photons <= 0.0 {
        return Glow::default();
    }
    let wave = [0, 1].map(|p| -> Complex {
        let parts = amplitudes.iter().zip(main);
        parts.map(|(a, by)| a[p] * *by).sum()
    });
    // Both polarisations count, the stronger one more.
    let strongest = if wave[0].power() >= wave[1].power() * (1.0 - 1e-9) {
        wave[0]
    } else {
        wave[1]
    };
    let sure = (wave[0].power() + wave[1].power()) / photons;
    Glow {
        photons,
        phase: strongest.angle(),
        sure: if sure > 1e-6 { sure.min(1.0) } else { 0.0 },
        along: (along - up) / photons,
    }
}

/// How likely it is that each of the `parts` takes a photon out of each pair of starts. Each matrix
/// has the number of a photon's start for its rows and columns.
pub(super) fn takers(
    beams: &Beams,
    parts: &[usize],
    light: &Light,
    [coherence, alike]: [f64; 2],
) -> Vec<Vec<Complex>> {
    let count = light.starts.len();
    let source = |i: usize| (light.starts[i].part, light.starts[i].direction);
    let taken = |part: usize| {
        let mut matrix = vec![Complex::ZERO; count * count];
        let landings: Vec<&Landing> = beams.landings.iter().filter(|l| l.part == part).collect();
        for a in &landings {
            for b in &landings {
                // Beams from two sides don't meet in there.
                if a.direction != b.direction {
                    continue;
                }
                let same = a.way.overlap(b.way, coherence);
                if same < 1e-18 {
                    continue;
                }
                for i in 0..count {
                    for j in 0..count {
                        let [x, y] = a.amplitudes[i];
                        let [u, v] = b.amplitudes[j];
                        let same = if source(i) == source(j) {
                            same
                        } else {
                            same * alike
                        };
                        matrix[i * count + j] += (x.conj() * u + y.conj() * v) * same;
                    }
                }
            }
        }
        matrix
    };
    parts.iter().map(|part| taken(*part)).collect()
}
