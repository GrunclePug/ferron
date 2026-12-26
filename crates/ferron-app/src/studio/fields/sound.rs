//! Scenes with sound, in SI units.

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{D2, D3, Dim};
use ferron_fields::{
    Edge, Envelope, Map, Medium, Shape, Signal, Sound, SoundSettings, SoundSource,
};
use ferron_gpu::GpuContext;
use ferron_view::fields::{Look, Scale};

use super::grid::{AIR, Field, Grid, Plan, Reads, Seen, Start, Style};
use super::light::room;
use super::measure::steady;
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage};

const SPEED: f32 = 343.2;

const WALL: Look = Look {
    colour: [0.13, 0.12, 0.115],
    cover: 1.0,
};

/// Something soft, such as a sofa or a carpet.
const SOFT: Look = Look {
    colour: [0.05, 0.1, 0.15],
    cover: 1.0,
};

/// Air between walls that take in a part of the sound, with walls all around.
fn closed<D: Dim>(spacing: f32, absorption: f32) -> SoundSettings<D> {
    let mut settings = SoundSettings::air(spacing);
    settings.media[1] = Medium::Wall { absorption };
    settings.edges = D::per_axis(|_| [Edge::Wall; 2]);
    settings.absorption = D::per_axis(|_| [absorption; 2]);
    settings
}

/// A clap that comes again and again.
fn clap(pitch: f32, again: f32) -> Signal {
    let mut signal = Signal::burst(pitch, 0.8);
    if let Envelope::Burst { again: next, .. } = &mut signal.envelope {
        *next = Some(again);
    }
    signal
}

fn decibels(ratio: f32) -> String {
    format!("{:.1} dB", 10.0 * libm::log10f(ratio))
}

fn milliseconds(time: f32) -> String {
    format!("{:.1} ms", 1000.0 * time)
}

/// The size of the flat, in metres.
pub const FLAT: [f32; 2] = [12.8, 7.2];

/// Time from one clap to the next.
const AGAIN: f32 = 0.15;

/// Rooms, and the sound that finds its way through the doors.
struct Flat {
    signal: Signal,
    /// Where microphones are, and the length of the shortest way there from the speaker.
    ears: [(Vec2, f32); 3],
    absorption: f32,
}

pub fn flat(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [pitch, absorption, ..] = now.knobs;
    let mut map = room(FLAT, now.cells);
    let block = |[x, y]: [f32; 2], [x2, y2]: [f32; 2]| Shape::Block {
        lower: Vec2::new(x, y),
        upper: Vec2::new(x2, y2),
    };
    for (from, to) in [
        // Around the flat.
        ([0.0, 0.0], [12.8, 0.2]),
        ([0.0, 7.0], [12.8, 7.2]),
        ([0.0, 0.0], [0.2, 7.2]),
        ([9.8, 0.0], [12.8, 7.2]),
        // Between the living room and the hall, with a door.
        ([5.2, 0.2], [5.35, 3.0]),
        ([5.2, 3.9], [5.35, 7.0]),
        // Between the hall and the two rooms on the right.
        ([6.75, 0.2], [6.9, 1.2]),
        ([6.75, 2.1], [6.9, 5.3]),
        ([6.75, 6.2], [6.9, 7.0]),
        // Between those two.
        ([6.9, 3.5], [9.8, 3.65]),
        // A shelf and a table.
        ([0.2, 5.0], [0.6, 6.6]),
        ([2.6, 1.0], [4.0, 1.7]),
    ] {
        map.fill(1, &block(from, to));
    }
    // A sofa and two beds.
    for (from, to) in [
        ([1.6, 6.1], [3.8, 6.9]),
        ([8.3, 0.3], [9.7, 1.9]),
        ([8.3, 5.2], [9.7, 6.8]),
    ] {
        map.fill(2, &block(from, to));
    }
    let speaker = Vec2::new(1.1, 2.4);
    // The sound bends around the edges of the doors.
    let way = |stops: &[[f32; 2]]| {
        let stops = stops.iter().map(|stop| Vec2::from(*stop));
        let mut last = speaker;
        stops.fold(0.0, |sum, stop| {
            let part = (stop - last).length();
            last = stop;
            sum + part
        })
    };
    let ears = [
        (Vec2::new(4.2, 4.6), way(&[[4.2, 4.6]])),
        (
            Vec2::new(7.7, 1.1),
            way(&[[6.75, 2.1], [6.9, 2.1], [7.7, 1.1]]),
        ),
        (
            Vec2::new(8.0, 4.4),
            way(&[[5.2, 3.9], [6.75, 5.3], [6.9, 5.3], [8.0, 4.4]]),
        ),
    ];
    let mut settings = closed(map.spacing(), absorption);
    settings.media.push(Medium::Wall { absorption: 0.6 });
    let mut sound = Sound::new(gpu, settings, map)?;
    let signal = if now.pick == 0 {
        clap(pitch, AGAIN)
    } else {
        Signal::tone(pitch)
    };
    sound.set_sources(
        gpu,
        &[SoundSource::Speaker {
            at: speaker,
            radius: 0.1,
            // Louder for low tones, so that all look alike.
            flow: 1.2 / pitch,
            signal,
        }],
    );
    let samples = (AGAIN / sound.settings().time_step) as u32;
    sound.set_microphones(gpu, &ears.map(|(at, _)| at), samples);
    sound.set_average(gpu, Some(AGAIN));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Sound(sound),
            reads: Reads {
                ears: [samples, 3],
                ..Reads::default()
            },
            plan: Box::new(Flat {
                signal,
                ears,
                absorption,
            }),
            style: Style {
                scale: Scale::Swing(1.0),
                strong: 0.8,
                relief: 0.12,
                looks: vec![AIR, WALL, SOFT],
                push: 6.0,
                brush: 0.09,
                ..Style::default()
            },
        },
    ))
}

impl Flat {
    /// When a clap gets to a microphone: when the pressure is above a part of the highest for the
    /// first time.
    fn arrival(&self, seen: &Seen, ear: usize) -> Option<f32> {
        let heard = seen.heard.of(ear);
        let last = heard.last()?[0];
        // The last clap that had enough time to get everywhere.
        let claps = ((last - self.signal.start - 0.06) / AGAIN).floor();
        if claps < 0.0 {
            return None;
        }
        // It starts long before its peak.
        let from = claps * AGAIN;
        let clap = heard
            .iter()
            .filter(|[time, _]| (from..from + 0.06).contains(time));
        let first = clap.clone().map(|[_, value]| value.abs());
        let most = first.fold(0.0, f32::max);
        let early = clap
            .into_iter()
            .find(|[_, value]| value.abs() > 0.01 * most)?;
        Some(early[0] - from)
    }
}

impl Plan<D2> for Flat {
    fn tune(&mut self, _gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let absorption = now.knobs[1];
        if let Field::Sound(sound) = field
            && absorption != self.absorption
        {
            self.absorption = absorption;
            let mut media = sound.settings().media.clone();
            media[1] = Medium::Wall { absorption };
            sound.set_media(media)?;
        }
        Ok(())
    }

    fn facts(&self, _field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let loud = |ear| {
            let squares: Vec<_> = seen.heard.of(ear);
            let squares: Vec<_> = squares.iter().map(|[t, p]| [*t, p * p]).collect();
            steady(&squares)
        };
        let first = loud(0).max(f32::MIN_POSITIVE);
        let mut facts = vec![];
        if now.pick == 0 {
            let here = self.arrival(seen, 0);
            let [(_, near), others @ ..] = self.ears;
            for (i, name) in ["Later at B", "Later at C"].into_iter().enumerate() {
                let later = self.arrival(seen, i + 1).zip(here);
                facts.push(Fact::known(
                    name,
                    later.map_or("-".to_owned(), |(there, here)| milliseconds(there - here)),
                    milliseconds((others[i].1 - near) / SPEED),
                ));
            }
        }
        for (i, name) in ["Quieter at B", "Quieter at C"].into_iter().enumerate() {
            let there = loud(i + 1);
            let text = if there > 1e-6 * first {
                decibels(there / first)
            } else {
                "-".to_owned()
            };
            facts.push(Fact::new(name, text));
        }
        facts
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let names = ["A", "B", "C"].into_iter();
        names
            .zip(self.ears)
            .flat_map(|(name, (at, _))| {
                let at = at.extend(0.0);
                [Mark::Dot(at), Mark::Label(at, name.to_owned())]
            })
            .collect()
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        let heard = seen.heard.of(1);
        let most = heard
            .iter()
            .fold(1e-3_f32, |most, [_, p]| most.max(p.abs()));
        Some(Plot {
            title: "PRESSURE AT B",
            curves: vec![(heard, MEASURED)],
            range: Some([-most, most]),
        })
    }
}

/// The size of the picture with the two dishes, in metres.
pub const DISHES: [f32; 2] = [19.2, 10.8];

/// The bottoms of the dishes, how far away the focus is, and how far they reach from the axis.
const BOTTOMS: [f32; 2] = [1.2, 14.2];
const FOCUS: f32 = 1.2;
const REACH: f32 = 1.9;

/// Somebody whispers into a dish, and somebody else hears it at another one.
struct Dishes {
    signal: Signal,
    there: bool,
}

pub fn dishes(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let pitch = now.knobs[0];
    let mut map = room(DISHES, now.cells);
    let middle = 0.5 * DISHES[1];
    let there = now.pick == 0;
    let ways = [Vec2::X, -Vec2::X];
    if there {
        for (x, towards) in BOTTOMS.into_iter().zip(ways) {
            map.fill(
                1,
                &Shape::Dish {
                    bottom: Vec2::new(x, middle),
                    towards,
                    focus: FOCUS,
                    radius: REACH,
                    thickness: 0.15,
                },
            );
        }
    }
    let [mouth, ear] = [BOTTOMS[0] + FOCUS, BOTTOMS[1] - FOCUS].map(|x| Vec2::new(x, middle));
    let signal = clap(pitch, 0.1);
    let mut sound = Sound::new(gpu, SoundSettings::air(map.spacing()), map)?;
    sound.set_sources(
        gpu,
        &[SoundSource::Speaker {
            at: mouth,
            radius: 0.0,
            flow: 1.2 / pitch,
            signal,
        }],
    );
    let samples = (0.1 / sound.settings().time_step) as u32;
    sound.set_microphones(gpu, &[ear], samples);
    sound.set_average(gpu, Some(0.1));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Sound(sound),
            reads: Reads {
                ears: [samples, 1],
                ..Reads::default()
            },
            plan: Box::new(Dishes { signal, there }),
            style: Style {
                scale: Scale::Swing(0.6),
                strong: 0.5,
                relief: 0.12,
                looks: vec![AIR, WALL],
                push: 5.0,
                brush: 0.12,
                ..Style::default()
            },
        },
    ))
}

impl Dishes {
    /// When the sound gets to the ear straight ahead, and with the dishes.
    fn known(&self) -> [f32; 2] {
        let apart = BOTTOMS[1] - BOTTOMS[0];
        [apart - 2.0 * FOCUS, apart + 2.0 * FOCUS].map(|way| way / SPEED)
    }

    /// The pressure at the ear from the last clap that got there, by the time since its peak.
    fn heard(&self, seen: &Seen) -> Vec<[f32; 2]> {
        let heard = seen.heard.of(0);
        let Some([last, _]) = heard.last() else {
            return vec![];
        };
        let claps = ((last - self.signal.start - 0.06) / 0.1).floor().max(0.0);
        let sent = self.signal.start + claps * 0.1;
        heard
            .iter()
            .map(|[time, value]| [time - sent, *value])
            .filter(|[time, _]| (0.0..0.06).contains(time))
            .collect()
    }
}

impl Plan<D2> for Dishes {
    fn facts(&self, _field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let heard = self.heard(seen);
        // The highest pressure close to the time it should come.
        let peak = |time: f32| {
            let near = heard.iter().filter(|[t, _]| (t - time).abs() < 0.002);
            near.copied().max_by(|a, b| a[1].total_cmp(&b[1]))
        };
        let [straight, both] = self.known();
        let show = |peak: Option<[f32; 2]>| {
            peak.filter(|[_, p]| *p > 1e-3)
                .map_or("-".to_owned(), |[time, _]| milliseconds(time))
        };
        let first = peak(straight);
        let mut facts = vec![Fact::known(
            "Straight ahead",
            show(first),
            milliseconds(straight),
        )];
        if self.there {
            let second = peak(both);
            facts.push(Fact::known(
                "By both dishes",
                show(second),
                milliseconds(both),
            ));
            if let Some(([_, one], [_, two])) = first.zip(second)
                && one > 1e-3
            {
                let louder = two * two / (one * one);
                facts.push(Fact::new("Louder than straight", decibels(louder)));
            }
        }
        facts
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let middle = 0.5 * DISHES[1];
        let at = Vec3::new(BOTTOMS[1] - FOCUS, middle, 0.0);
        vec![Mark::Dot(at), Mark::Label(at, "Ear".to_owned())]
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        let heard = self.heard(seen);
        let most = heard
            .iter()
            .fold(1e-3_f32, |most, [_, p]| most.max(p.abs()));
        let mut curves = vec![];
        if !seen.changed {
            let known = self.known();
            for time in &known[..if self.there { 2 } else { 1 }] {
                curves.push((vec![[*time, -most], [*time, most]], KNOWN));
            }
        }
        curves.push((vec![[0.0, 0.0], [0.06, 0.0]], egui::Color32::from_gray(90)));
        curves.push((heard, MEASURED));
        Some(Plot {
            title: "PRESSURE AT THE EAR, FOR 60 MS",
            curves,
            range: Some([-most, most]),
        })
    }
}

/// The size of the room, in metres.
pub const HALL: [f32; 3] = [6.0, 2.8, 4.4];

/// A clap in a room that takes in a bit of sound each time it hits a wall.
struct Hall {
    /// How long it takes until the energy is a millionth, as Eyring has it.
    known: f64,
    /// When the clap is over and the sound is everywhere.
    mixed: f64,
}

pub fn hall(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [pitch, absorption, ..] = now.knobs;
    let [wide, high, deep] = HALL;
    let spacing = wide / now.cells as f32;
    let along = |length: f32| (length / spacing).round() as u32;
    let mut map = Map::<D3>::new([now.cells, along(high), along(deep)], spacing);
    let block = |[x, y, z]: [f32; 3], [x2, y2, z2]: [f32; 3]| Shape::Block {
        lower: Vec3::new(x, y, z),
        upper: Vec3::new(x2, y2, z2),
    };
    // A shelf, a table with four legs, and a sofa.
    let mut hard = vec![
        block([0.0, 0.0, 0.8], [0.4, 2.0, 2.4]),
        block([2.6, 0.7, 1.4], [4.2, 0.8, 2.4]),
    ];
    for (x, z) in [(2.65, 1.45), (4.05, 1.45), (2.65, 2.25), (4.05, 2.25)] {
        hard.push(block([x, 0.0, z], [x + 0.1, 0.7, z + 0.1]));
    }
    for shape in &hard {
        map.fill(1, shape);
    }
    for shape in [
        block([1.6, 0.0, 3.5], [3.8, 0.45, 4.4]),
        block([1.6, 0.0, 4.1], [3.8, 0.9, 4.4]),
    ] {
        map.fill(2, &shape);
    }

    // All hard surfaces, and the soft ones, from the faces between cells.
    let [mut hard, mut soft] = [0.0_f64; 2];
    let mut air = 0_u64;
    let size = map.size();
    let face = f64::from(spacing) * f64::from(spacing);
    for z in 0..size[2] {
        for y in 0..size[1] {
            for x in 0..size[0] {
                let at = [x, y, z];
                if map.material(map.index(at)) != 0 {
                    continue;
                }
                air += 1;
                for axis in 0..3 {
                    for up in [false, true] {
                        let mut next = at;
                        let beyond = if up {
                            next[axis] += 1;
                            next[axis] == size[axis]
                        } else {
                            let edge = next[axis] == 0;
                            next[axis] = next[axis].saturating_sub(1);
                            edge
                        };
                        match if beyond {
                            1
                        } else {
                            map.material(map.index(next))
                        } {
                            0 => {}
                            1 => hard += face,
                            _ => soft += face,
                        }
                    }
                }
            }
        }
    }
    let volume = air as f64 * face * f64::from(spacing);
    let taken = hard * all_angles(absorption.into()) + soft * all_angles(SOFA.into());
    let surface = hard + soft;
    // Between two walls, sound goes 4 V / S on average.
    let hits = f64::from(SPEED) * surface / (4.0 * volume);
    let known = -6.0 * std::f64::consts::LN_10 / (hits * libm::log1p(-taken / surface));

    let mut settings = closed(spacing, absorption);
    settings.media.push(Medium::Wall { absorption: SOFA });
    let mut sound = Sound::new(gpu, settings, map)?;
    let signal = Signal::burst(pitch, 0.8);
    sound.set_sources(
        gpu,
        &[SoundSource::Speaker {
            at: Vec3::new(1.2, 1.5, 0.7),
            radius: 0.08,
            flow: 6.0 / pitch,
            signal,
        }],
    );
    sound.set_average(gpu, Some(0.1));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Sound(sound),
            reads: Reads {
                totals: true,
                ..Reads::default()
            },
            plan: Box::new(Hall {
                known,
                mixed: f64::from(2.0 * signal.start) + 0.02,
            }),
            style: Style {
                scale: Scale::Swing(1.0),
                strong: 0.8,
                density: 0.25,
                sheet: 1,
                looks: vec![AIR, WALL, SOFT],
                push: 8.0,
                brush: 0.12,
                ..Style::default()
            },
        },
    ))
}

/// What part of the sound a sofa takes in.
const SOFA: f32 = 0.6;

/// What part of the sound from all directions a wall takes in that takes in this part of what
/// falls straight on it (Paris 1928, for a wall whose resistance is the same everywhere).
fn all_angles(straight: f64) -> f64 {
    let back = (1.0 - straight).sqrt();
    let resistance = (1.0 + back) / (1.0 - back).max(1e-12);
    8.0 / resistance * (1.0 + 1.0 / (1.0 + resistance) - 2.0 / resistance * libm::log1p(resistance))
}

impl Hall {
    /// How long it takes until the energy is a millionth, from how it falls: a line through its
    /// logarithms.
    fn measured(&self, seen: &Seen) -> Option<f64> {
        let falling: Vec<[f64; 2]> = seen
            .history
            .iter()
            .filter(|[time, energy]| *time > self.mixed && *energy > 0.0)
            .map(|[time, energy]| [*time, libm::log(*energy)])
            .collect();
        let (first, last) = (falling.first()?, falling.last()?);
        if last[0] - first[0] < 0.01 {
            return None;
        }
        let count = falling.len() as f64;
        let mean = |axis: usize| falling.iter().map(|at| at[axis]).sum::<f64>() / count;
        let (time, height) = (mean(0), mean(1));
        let slope = falling
            .iter()
            .map(|[t, h]| (t - time) * (h - height))
            .sum::<f64>()
            / falling
                .iter()
                .map(|[t, _]| (t - time) * (t - time))
                .sum::<f64>();
        (slope < 0.0).then_some(-6.0 * std::f64::consts::LN_10 / slope)
    }
}

impl Plan<D3> for Hall {
    fn facts(&self, _field: &Field<D3>, seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let show = |time: f64| format!("{time:.3} s");
        vec![Fact::known(
            "A millionth after",
            self.measured(seen).map_or("-".to_owned(), show),
            show(self.known),
        )]
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        let highest = seen.history.iter().fold(0.0, |most, [_, e]| e.max(most));
        let level = |energy: f64| (10.0 * libm::log10(energy / highest)).max(-60.0) as f32;
        let curve: Vec<[f32; 2]> = seen
            .history
            .iter()
            .filter(|[_, energy]| *energy > 0.0)
            .map(|[time, energy]| [*time as f32, level(*energy)])
            .collect();
        let end = (self.mixed + self.known) as f32;
        let mut curves = vec![(
            vec![[0.0, -60.0], [end, -60.0]],
            egui::Color32::from_gray(90),
        )];
        if !seen.changed {
            let from = curve
                .iter()
                .find(|[time, _]| f64::from(*time) > self.mixed)
                .map_or(0.0, |[_, level]| *level);
            let start = self.mixed as f32;
            curves.push((vec![[start, from], [end, from - 60.0]], KNOWN));
        }
        curves.push((curve, MEASURED));
        Some(Plot {
            title: "ENERGY, OVER 60 DB",
            curves,
            range: Some([-60.0, 0.0]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walls_take_in_more_of_slanted_sound() {
        // The mean over all directions, added up.
        let straight = 0.3;
        let back = libm::sqrt(1.0 - straight);
        let resistance = (1.0 + back) / (1.0 - back);
        let parts = 100_000;
        let sum: f64 = (0..parts)
            .map(|i| {
                let cosine = (f64::from(i) + 0.5) / f64::from(parts);
                let part = (resistance * cosine - 1.0) / (resistance * cosine + 1.0);
                2.0 * cosine * (1.0 - part * part) / f64::from(parts)
            })
            .sum();
        let formula = all_angles(straight);
        assert!((sum - formula).abs() < 1e-6, "{sum} {formula}");
        assert!(formula > straight);
    }
}
