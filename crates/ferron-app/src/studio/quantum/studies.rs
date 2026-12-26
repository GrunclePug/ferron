//! What each of the ready tables is about: which numbers to count, and what they should be.

use ferron_quantum::{Chances, Setting, Share, Table, correlation, share};

/// What is counted on a table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Study {
    Fringe,
    Choice,
    Eraser,
    Dip,
    Bell,
    Bomb,
    ManyBombs,
    Three,
    Teleport,
    Sampler,
}

/// One of its numbers.
#[derive(Debug, Clone, PartialEq)]
pub struct Measure {
    pub name: String,
    pub share: Share,
}

/// A knob that goes through all its values, so that a curve appears.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sweep {
    pub part: &'static str,
    pub range: [f64; 2],
    pub title: &'static str,
    /// Which of the numbers make curves.
    pub shown: &'static [usize],
}

/// For a setting, how often each set of clicks came, or how likely it is.
pub type Runs<'a> = &'a dyn Fn(Setting) -> Vec<(u32, f64)>;

impl Study {
    pub fn sweep(self) -> Option<Sweep> {
        let phase = |title, shown| Sweep {
            part: "phase",
            range: [0.0, 360.0],
            title,
            shown,
        };
        match self {
            Self::Fringe => Some(phase("SHARE OF A BY THE PHASE, 0° TO 360°", &[0])),
            Self::Choice => Some(phase("SHARE OF A BY THE PHASE, 0° TO 360°", &[0, 1])),
            Self::Eraser => Some(phase(
                "A BY THE PHASE: ALL, ERASED WITH C, WITH D",
                &[0, 3, 4],
            )),
            Self::Dip => Some(Sweep {
                part: "delay",
                range: [-3.0, 3.0],
                title: "BOTH CLICK, BY THE DELAY IN PHOTON LENGTHS",
                shown: &[0],
            }),
            _ => None,
        }
    }

    /// The lines of its history plot, and limits that others set.
    pub fn limits(self) -> &'static [f32] {
        match self {
            Self::Bell | Self::Three => &[2.0],
            _ => &[],
        }
    }

    /// The numbers for some runs, or nothing if parts that they are about are gone. The first one is
    /// the most important.
    pub fn measures(
        self,
        table: &Table,
        chances: &Chances,
        runs: Runs<'_>,
    ) -> Option<Vec<Measure>> {
        let bit = |name: &str| {
            let bits = chances.bits(&[table.named(name)?]);
            (bits != 0).then_some(bits)
        };
        let measure = |name: &str, share| Measure {
            name: name.to_owned(),
            share,
        };
        let settings = || 0..chances.settings;
        let all = || settings().flat_map(runs);
        let clicked = |setting, given: u32, asked: u32| {
            let runs = runs(setting).into_iter();
            share(runs, |c| given == 0 || c & given != 0, |c| c & asked != 0)
        };
        Some(match self {
            Self::Fringe => {
                let [a, b] = [bit("A")?, bit("B")?];
                let both = share(all(), |c| c & (a | b) != 0, |c| c & a != 0 && c & b != 0);
                vec![
                    measure("A, of all clicks", clicked(0, a | b, a)),
                    measure("B, of all clicks", clicked(0, a | b, b)),
                    measure("Both at once", both),
                ]
            }
            Self::Choice => {
                let [a, b] = [bit("A")?, bit("B")?];
                if chances.settings < 2 {
                    return None;
                }
                vec![
                    measure("A, splitter there", clicked(0, a | b, a)),
                    measure("A, splitter gone", clicked(1, a | b, a)),
                ]
            }
            Self::Eraser => {
                let [a, b, c, d] = [bit("A")?, bit("B")?, bit("C")?, bit("D")?];
                if chances.settings < 2 {
                    return None;
                }
                let sorted = |setting, partner: u32| {
                    share(
                        runs(setting).into_iter(),
                        |clicks| clicks & (a | b) != 0 && clicks & partner != 0,
                        |clicks| clicks & a != 0,
                    )
                };
                let any = share(all(), |k| k & (a | b) != 0, |k| k & a != 0);
                vec![
                    measure("A, all pulses", any),
                    measure("A with C, way asked", sorted(0, c)),
                    measure("A with D, way asked", sorted(0, d)),
                    measure("A with C, erased", sorted(1, c)),
                    measure("A with D, erased", sorted(1, d)),
                ]
            }
            Self::Dip => {
                let [a, b] = [bit("A")?, bit("B")?];
                let both = |c: u32| c & a != 0 && c & b != 0;
                vec![
                    measure("Both click", share(all(), |_| true, both)),
                    measure("Only A", share(all(), |_| true, |c| c & (a | b) == a)),
                    measure("Only B", share(all(), |_| true, |c| c & (a | b) == b)),
                ]
            }
            Self::Bell => {
                let sides = [[bit("A")?, bit("B")?], [bit("C")?, bit("D")?]];
                if chances.settings < 4 {
                    return None;
                }
                let parts = [0, 1, 2, 3].map(|s| correlation(runs(s).into_iter(), &sides, 0));
                // The right side's second angle with the left side's first one counts against it.
                let mut measures = vec![measure("Sum S", sum(&parts, &[1.0, 1.0, -1.0, 1.0]))];
                let names = ["E 0°, 22.5°", "E 45°, 22.5°", "E 0°, 67.5°", "E 45°, 67.5°"];
                measures.extend(names.iter().zip(parts).map(|(name, e)| measure(name, e)));
                measures
            }
            Self::Bomb | Self::ManyBombs => {
                let [a, b] = [bit("A")?, bit("B")?];
                if chances.settings < 2 {
                    return None;
                }
                let works = runs(0);
                let found = share(works.iter().copied(), |_| true, |c| c & b != 0);
                let boom = share(works.iter().copied(), |_| true, |c| c & (a | b) == 0);
                // The first setting is a bomb that works.
                let tagged: Vec<(u32, f64)> = settings()
                    .flat_map(|s| runs(s).into_iter().map(move |(c, w)| (c | s << 31, w)))
                    .collect();
                let sure = share(tagged.into_iter(), |c| c & b != 0, |c| c >> 31 == 0);
                vec![
                    measure("Works, found by B", found),
                    measure("Works, goes off", boom),
                    measure("Dud, but B clicks", clicked(1, 0, b)),
                    measure("Works, if B clicks", sure),
                ]
            }
            Self::Three => {
                let names = [["A", "B"], ["C", "D"], ["E", "F"]];
                let mut sides = vec![];
                for [plus, minus] in names {
                    sides.push([bit(plus)?, bit(minus)?]);
                }
                let ready = bit("T")?;
                if chances.settings < 8 {
                    return None;
                }
                let of = |s| correlation(runs(s).into_iter(), &sides, ready);
                let parts = [of(0b000), of(0b011), of(0b101), of(0b110)];
                vec![
                    measure("Mermin's sum", sum(&parts, &[1.0, -1.0, -1.0, -1.0])),
                    measure("All at 45°", parts[0]),
                    measure("First at 45°", parts[3]),
                    measure("Second at 45°", parts[2]),
                    measure("Third at 45°", parts[1]),
                ]
            }
            Self::Teleport => {
                let [a, b, c, d] = [bit("A")?, bit("B")?, bit("C")?, bit("D")?];
                let [e, f] = [bit("E")?, bit("F")?];
                let sorted = |sets: [u32; 2]| {
                    share(
                        all(),
                        |k| sets.contains(&(k & (a | b | c | d))) && k & (e | f) != 0,
                        |k| k & e != 0,
                    )
                };
                let any = |k: u32| (k & (a | b | c | d)).count_ones() == 2 && k & (e | f) != 0;
                vec![
                    measure("Arrives, any result", share(all(), any, |k| k & e != 0)),
                    measure("Arrives, A D or B C", sorted([a | d, b | c])),
                    measure("Arrives, after news", sorted([a | b, c | d])),
                    measure("Pulses that tell", share(all(), |_| true, any)),
                ]
            }
            Self::Sampler => {
                let total: f64 = all().map(|(_, weight)| weight).sum();
                let mut exact: Vec<(u32, f64)> = settings().flat_map(|s| chances.runs(s)).collect();
                exact.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                exact.truncate(BARS);
                let found = |clicks: u32| {
                    let part: f64 = all().filter(|(c, _)| *c == clicks).map(|(_, w)| w).sum();
                    let value = if total > 0.0 { part / total } else { 0.0 };
                    Share {
                        value,
                        error: libm::sqrt(value * (1.0 - value) / total.max(1.0)),
                        of: total,
                    }
                };
                exact
                    .iter()
                    .map(|(clicks, _)| Measure {
                        name: letters(table, chances, *clicks),
                        share: found(*clicks),
                    })
                    .collect()
            }
        })
    }
}

/// How many results of the sampler get a bar.
pub const BARS: usize = 36;

/// The names of the detectors that clicked.
pub fn letters(table: &Table, chances: &Chances, clicks: u32) -> String {
    let parts = chances.detectors.iter().enumerate();
    let names: String = parts
        .filter(|(bit, _)| clicks >> bit & 1 == 1)
        .map(|(_, part)| match table.parts[*part].name {
            "" => "?",
            name => name,
        })
        .collect();
    if names.is_empty() {
        "nothing".to_owned()
    } else {
        names
    }
}

/// A sum of independent numbers with signs.
fn sum(parts: &[Share], signs: &[f64]) -> Share {
    let square = |part: &Share| part.error * part.error;
    Share {
        value: parts
            .iter()
            .zip(signs)
            .map(|(p, sign)| p.value * sign)
            .sum(),
        error: libm::sqrt(parts.iter().map(square).sum()),
        of: parts.iter().map(|part| part.of).sum(),
    }
}
