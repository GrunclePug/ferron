//! Scenes with matter that changes while light is in it.
//!
//! What makes it change puts in energy, or takes some out. Here it only has to be asked: real matter
//! needs very strong light for this, and so far it changes less.

use std::f64::consts::{PI, TAU};

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{D2, random_at};
use ferron_fields::{
    Change, Edge, Envelope, Map, Matter, Maxwell, MaxwellSettings, Pole, Rich, Shape, Signal, known,
};
use ferron_gpu::GpuContext;
use ferron_view::fields::{Look, Scale};

use super::bends::{BLUE, CRYSTAL, GREEN, RED, beam, heading};
use super::grid::{AIR, Colour, Field, Grid, METAL, Plan, Reads, Seen, Start, Style};
use super::lasers::{femtoseconds, fraction};
use super::light::{percent, room, style};
use super::measure::{normalised, peaks};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage, Tool};

/// The size of the picture of the mirror in time, in micrometres.
pub const MIRROR: [f32; 2] = [32.0, 18.0];

/// The permittivity before and after it jumps, and how long that takes.
const THICK: f64 = 4.0;
const THIN: f64 = 1.0;
const JUMP: f64 = 0.08;

/// How long the matter stays thin, and how slowly it goes back. Slow changes send nothing back.
const STAYS: f32 = 9.0;
const RETURNS: f32 = 14.0;

/// Where the face is, and how many antennas there are on it.
const FACE: Vec2 = Vec2::new(12.8, 9.0);
const EARS: u32 = 40;
const HEARD: u32 = 1500;

/// Matter that suddenly gets thinner everywhere, so that a part of all light in it turns around.
struct Mirror {
    /// When it happens, or happened last.
    jump: f32,
    /// How long after something was drawn.
    wait: f32,
    /// Whether the user drew something.
    drawn: bool,
    /// The most that came back so far of what was there at the start.
    returned: f32,
}

/// How wide the lines of the face are.
const LINE: f64 = 0.24;

/// How far a place is from the lines of a face around the origin.
fn from_face(at: Vec2) -> f32 {
    let arc = |centre: Vec2, radius: f32, lowest: bool| {
        let away = at - centre;
        if !lowest || away.y < -0.45 * away.length() {
            (away.length() - radius).abs()
        } else {
            let end = Vec2::new(0.893 * radius * away.x.signum(), -0.45 * radius);
            (away - end).length()
        }
    };
    let eyes = [-0.95, 0.95].map(|x| arc(Vec2::new(x, 0.85), 0.24, false));
    arc(Vec2::ZERO, 2.7, false)
        .min(arc(Vec2::new(0.0, 0.1), 1.55, true))
        .min(eyes[0].min(eyes[1]))
}

/// Matter that jumps at a time, and goes back slowly after a while.
fn jumping(at: f32) -> Matter {
    let by = (THIN - THICK) as f32;
    let back = Change {
        signal: Signal {
            envelope: Envelope::Steady { rise: RETURNS },
            ..Change::jump(1.0, at + STAYS, 1.0).signal
        },
        ..Change::jump(-by, 0.0, 1.0)
    };
    Rich {
        changes: vec![Change::jump(by, at, JUMP as f32), back],
        ..Rich::glass(THICK.sqrt() as f32)
    }
    .into()
}

pub fn mirror(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let map = room(MIRROR, now.cells);
    let wait = now.knobs[0];
    let mut settings = MaxwellSettings::new(vec![jumping(wait), Matter::Metal], map.spacing());
    settings.time_step = 0.8 * settings.longest_time_step(map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    let [wide, high] = map.size();
    let count = map.cells().len();
    let mut values = vec![0.0; 3 * count];
    for y in 0..high {
        for x in 0..wide {
            // The electric field is on the edges between the cells.
            let at = Vec2::new(x as f32, y as f32) * map.spacing() - FACE;
            let far = from_face(at) / LINE as f32;
            let square = far * far;
            values[map.index([x, y])] = (1.0 - 2.0 * square) * libm::expf(-square);
        }
    }
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    light.encode_values(gpu, &mut encoder, &values)?;
    gpu.queue.submit(Some(encoder.finish()));
    let ears: Vec<Vec2> = (0..EARS)
        .map(|i| {
            let angle = std::f32::consts::TAU * i as f32 / EARS as f32;
            FACE + Vec2::from_angle(angle) * 2.7
        })
        .collect();
    light.set_antennas(gpu, &ears, 2, HEARD);
    light.set_average(gpu, Some(2.0));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Mirror {
                jump: wait,
                wait,
                drawn: false,
                returned: 0.0,
            }),
            style: Style {
                scale: Scale::Swing(0.9),
                strong: 0.5,
                relief: 0.4,
                looks: vec![AIR, METAL],
                push: 4.0,
                brush: 0.35,
                ..style()
            },
            reads: Reads {
                ears: [HEARD, EARS],
                totals: true,
                ..Reads::default()
            },
        },
    ))
}

impl Mirror {
    /// The mean field on the face, over time.
    fn on_face(seen: &Seen) -> Vec<[f32; 2]> {
        let ears: Vec<_> = (0..EARS as usize).map(|ear| seen.heard.of(ear)).collect();
        let times = ears.first().map_or(0, Vec::len);
        (0..times)
            .map(|i| {
                let sum: f32 = ears.iter().map(|ear| ear[i][1]).sum();
                [ears[0][i][0], sum / EARS as f32]
            })
            .collect()
    }
}

impl Plan<D2> for Mirror {
    fn before(
        &mut self,
        _gpu: &GpuContext,
        field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        let time = field.time() as f32;
        // Light is twice as fast in the thin matter, so it needs half as long to come back.
        let returns = self.jump + self.wait * (THIN / THICK).sqrt() as f32;
        self.returned = Self::on_face(seen)
            .iter()
            .filter(|at| (at[0] - returns).abs() < 0.3)
            .map(|at| at[1])
            .fold(self.returned, f32::max);
        if let (true, Field::Light(light)) = (self.drawn, field) {
            // Not before everything is as it was.
            if time > self.jump + STAYS + RETURNS {
                self.jump = time + self.wait;
                self.returned = 0.0;
                light.set_matter(vec![jumping(self.jump), Matter::Metal])?;
            }
            self.drawn = false;
        }
        Ok(false)
    }

    fn touch(&mut self, _at: Vec2, tool: Tool) -> bool {
        self.drawn |= tool == Tool::Push;
        false
    }

    fn facts(&self, field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let left = f64::from(self.jump) - field.time();
        let change = |time: f64| {
            let part = (time / JUMP).clamp(0.0, 1.0);
            THICK + (THIN - THICK) * part * part * (3.0 - 2.0 * part)
        };
        // Short waves notice that the jump takes a while. These are in the lines of the face, by how strong
        // they are.
        let mut sums = [0.0; 4];
        for i in 1..=30 {
            let wave = f64::from(i) / 30.0 * 5.0 / LINE;
            let part = wave * wave * libm::exp(-libm::pow(0.5 * wave * LINE, 2.0));
            let [ahead, back] = known::time_change(change, [0.0, JUMP], wave, 1.0, 60);
            sums[0] += part;
            sums[1] += part * back;
            sums[2] += part * part;
            sums[3] += part * part * (ahead * ahead + back * back);
        }
        let back = sums[1] / sums[0];
        // In thin matter the same field has less energy.
        let gain = sums[3] / sums[2] * THIN / THICK;
        let at = |time: f64| {
            let later = seen.history.iter().position(|at| at[0] > time);
            later.map(|i| seen.history[i][1])
        };
        let jump = f64::from(self.jump);
        let energy = at(jump - 1.0).zip(at(jump + JUMP + 0.1));
        vec![
            Fact::new(
                "Light turns around",
                if left > 0.0 {
                    format!("in {}", femtoseconds(left as f32))
                } else {
                    format!("{} ago", femtoseconds(-left as f32))
                },
            ),
            Fact::known(
                "Comes back",
                if self.returned > 0.0 {
                    percent(self.returned)
                } else {
                    "-".to_owned()
                },
                percent(back as f32),
            ),
            Fact::known(
                "Energy grows",
                energy
                    .filter(|_| left < 0.0)
                    .map_or("-".to_owned(), |(a, b)| format!("{:.2} ×", b / a)),
                format!("{gain:.2} ×"),
            ),
        ]
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        Some(Plot {
            title: "THE FIELD ON THE FACE, OVER TIME",
            curves: vec![(Self::on_face(seen), MEASURED)],
            range: Some([-1.0, 1.1]),
        })
    }
}

/// The size of the picture of the slits.
pub const SLITS: [f32; 2] = [32.0, 18.0];

/// Where the light meets the film, how thick the film is, and how much its permittivity grows for a
/// moment.
const FILM: Vec2 = Vec2::new(14.5, 9.0);
const FILM_THICK: f32 = 0.1;
const FILM_GROWS: f32 = 1.0;

/// How long until it all happens again, when it does so first, and the angle of the light in degrees.
const AGAIN: f32 = 42.0;
const FIRST: f32 = 16.0;
const FALLS: f32 = 30.0;

/// How far from the film a row of antennas is, where it begins above the middle, how many there are and
/// how far they are apart.
const ROW_AWAY: f32 = 8.0;
const ROW_FROM: f32 = 0.3;
const ROW_EARS: u32 = 44;
const ROW_STEP: f32 = 0.19;

/// For how long nothing should come back before that.
const QUIET: f32 = 5.0;

/// The frequencies in the plot.
const LINES: u32 = 140;

fn line(i: u32) -> f64 {
    0.5 + (f64::from(i) + 0.5) / f64::from(LINES)
}

/// A film that is a mirror only for two moments, and the colours of what it sends back.
struct Slits {
    apart: f32,
    long: f32,
    two: bool,
    samples: u32,
    /// How strong each frequency is: measured, and as it should be.
    measured: Vec<f32>,
    known: Vec<f32>,
    pictures: u32,
}

/// How strong each frequency is that a thin film sends back while its permittivity changes: what the
/// currents in it radiate, which also weakens the field that drives them.
fn sent_back(apart: f64, long: f64, two: bool) -> Vec<f32> {
    let sine = libm::sin(f64::from(FALLS).to_radians());
    let cosine = libm::sqrt(1.0 - sine * sine);
    let burst = |time: f64| libm::exp(-libm::pow(time / long, 2.0));
    let grows = |time: f64| {
        let second = if two { burst(time - apart) } else { 0.0 };
        f64::from(FILM_GROWS * FILM_THICK) * (burst(time) + second)
    };
    let step = 0.005;
    let first = -4.0 * long;
    let steps = ((apart + 8.0 * long) / step) as u32;
    let mut held = [0.0; 2];
    let mut sums = vec![[0.0; 2]; LINES as usize];
    for i in 0..steps {
        let time = first + f64::from(i) * step;
        let (sin, cos) = libm::sincos(TAU * (time + step));
        // The field in the film is what comes in without half of what the current sends away, at the end
        // of the step.
        let grows = grows(time + step);
        let next = [cos, -sin].map(|field| field * grows);
        let next: [f64; 2] = std::array::from_fn(|k| {
            (next[k] + held[k] * grows / (2.0 * cosine * step))
                / (1.0 + grows / (2.0 * cosine * step))
        });
        let current = [0, 1].map(|k| (next[k] - held[k]) / step);
        held = next;
        // Some steps can share a look at the frequencies.
        for (i, sum) in (0..LINES).zip(&mut sums) {
            let (sin, cos) = libm::sincos(TAU * line(i) * (time + 0.5 * step));
            sum[0] += current[0] * cos - current[1] * sin;
            sum[1] += current[1] * cos + current[0] * sin;
        }
    }
    let powers = (0..LINES).zip(sums).map(|(i, [re, im])| {
        // Each frequency leaves at its own angle.
        let own = sine / line(i);
        ((re * re + im * im) / (1.0 - own * own)) as f32
    });
    normalised(&powers.collect::<Vec<f32>>())
}

pub fn slits(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(SLITS, now.cells);
    let [apart, long, ..] = now.knobs.map(|time| time / 3.3356);
    let half = Vec2::new(0.5 * FILM_THICK, 6.5);
    map.fill(
        1,
        &Shape::Block {
            lower: FILM - half,
            upper: FILM + half,
        },
    );
    let two = now.pick == 0;
    let burst = |start: f32| Change {
        by: FILM_GROWS,
        signal: Signal {
            frequency: 0.0,
            phase: 0.25,
            start,
            envelope: Envelope::Burst {
                length: long,
                again: Some(AGAIN),
            },
        },
        delay: Vec3::ZERO,
    };
    let mut changes = vec![burst(FIRST)];
    if two {
        changes.push(burst(FIRST + apart));
    }
    let film = Rich {
        changes,
        ..Rich::glass(1.0)
    };
    let settings = MaxwellSettings::new(
        vec![Matter::empty(), film.into(), Matter::Metal],
        map.spacing(),
    );
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    let slope = Vec2::from_angle(FALLS.to_radians());
    light.set_sources(gpu, &[beam(FILM - slope * 11.0, FALLS, 2.4, 1.0, 1.0)]);
    light.set_average(gpu, Some(2.0));
    let samples = ((AGAIN - 1.0) / light.settings().time_step) as u32;
    let ears = (0..ROW_EARS).map(|i| FILM + Vec2::new(-ROW_AWAY, ROW_FROM + i as f32 * ROW_STEP));
    light.set_antennas(gpu, &ears.collect::<Vec<Vec2>>(), 2, samples);
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Slits {
                apart,
                long,
                two,
                samples,
                measured: vec![],
                known: sent_back(apart.into(), long.into(), two),
                pictures: 0,
            }),
            style: Style {
                scale: Scale::Swing(0.6),
                looks: vec![
                    AIR,
                    Look {
                        colour: [0.5, 0.55, 0.65],
                        cover: 0.6,
                    },
                    METAL,
                ],
                ..style()
            },
            reads: Reads {
                ears: [samples, ROW_EARS],
                ..Reads::default()
            },
        },
    ))
}

impl Slits {
    /// How strong each frequency is in the light that the last two moments sent back.
    fn look(&self, seen: &Seen) -> Vec<f32> {
        let ears: Vec<_> = (0..ROW_EARS as usize)
            .map(|ear| seen.heard.of(ear))
            .collect();
        let end = ears[0].last().map_or(0.0, |at| at[0]);
        // From some time before the first one gets there until some time after the last one.
        let there = FIRST + ROW_AWAY / libm::cosf(FALLS.to_radians());
        let (before, after) = (3.0 * self.long + 1.0, self.apart + 3.0 * self.long + 3.0);
        let times = ((end - after - there) / AGAIN).floor();
        if times < 0.0 {
            return vec![];
        }
        let at = there + times * AGAIN;
        if ears[0][0][0] > at - before - QUIET {
            return vec![];
        }
        // Along the film, all of them have as many waves as the light that comes in.
        let up = TAU * libm::sin(f64::from(FALLS).to_radians()) * f64::from(ROW_STEP);
        let turned: Vec<[f64; 2]> = (0..ROW_EARS)
            .map(|i| libm::sincos(up * f64::from(i)))
            .map(|(sin, cos)| [cos, -sin])
            .collect();
        let some = (0..ears[0].len())
            .step_by(4)
            .filter(|&i| (at - before - QUIET..at + after).contains(&ears[0][i][0]))
            .map(|i| {
                let sums = ears
                    .iter()
                    .zip(&turned)
                    .fold([0.0; 2], |sums, (ear, [re, im])| {
                        let value = f64::from(ear[i][1]);
                        [sums[0] + value * re, sums[1] + value * im]
                    });
                (f64::from(ears[0][i][0] - at), sums)
            })
            .collect::<Vec<_>>();
        // A little of the light that comes in gets here all the time. It is alone at first.
        let (alone, some) = some.split_at(some.partition_point(|at| at.0 < f64::from(-before)));
        let steady = alone.iter().fold([0.0; 2], |sums, (time, [re, im])| {
            let (sin, cos) = libm::sincos(TAU * time);
            [sums[0] + re * cos - im * sin, sums[1] + im * cos + re * sin]
        });
        let steady = steady.map(|sum| sum / alone.len().max(1) as f64);
        let some = some.iter().map(|&(time, [re, im])| {
            let (sin, cos) = libm::sincos(TAU * time);
            let there = [
                steady[0] * cos + steady[1] * sin,
                steady[1] * cos - steady[0] * sin,
            ];
            (time, [re - there[0], im - there[1]])
        });
        let some: Vec<_> = some.collect();
        let powers = (0..LINES).map(|i| {
            let sums = some.iter().fold([0.0; 2], |sums, (time, [re, im])| {
                let (sin, cos) = libm::sincos(TAU * line(i) * time);
                [sums[0] + re * cos - im * sin, sums[1] + im * cos + re * sin]
            });
            (sums[0] * sums[0] + sums[1] * sums[1]) as f32
        });
        normalised(&powers.collect::<Vec<f32>>())
    }
}

impl Plan<D2> for Slits {
    fn before(
        &mut self,
        _gpu: &GpuContext,
        _field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        self.pictures += 1;
        if self.pictures % 16 == 1 && seen.heard.of(0).len() + 1 >= self.samples as usize {
            let colours = self.look(seen);
            if !colours.is_empty() {
                self.measured = colours;
            }
        }
        Ok(false)
    }

    fn facts(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let stripes = |values: &[f32]| {
            let peaks = peaks(values, 0.15);
            let step = 1.0 / LINES as f32;
            match (peaks.first(), peaks.last()) {
                (Some(first), Some(last)) if peaks.len() > 1 => {
                    let apart = (last - first) * step / (peaks.len() - 1) as f32;
                    // Light goes 299.8 µm in a picosecond.
                    format!("{:.1} THz", apart * 299.8)
                }
                _ => "-".to_owned(),
            }
        };
        let mut facts = vec![Fact::new("Mirror for", femtoseconds(1.665 * self.long))];
        if self.two {
            facts.push(Fact::new("From one to the next", femtoseconds(self.apart)));
            facts.push(Fact::known(
                "Between two stripes",
                stripes(&self.measured),
                stripes(&self.known),
            ));
        }
        facts
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let at = FILM + Vec2::new(-0.5, -7.2);
        let faint = egui::Color32::from_rgba_unmultiplied(200, 215, 240, 90);
        let row = [0.0, (ROW_EARS - 1) as f32 * ROW_STEP]
            .map(|up| FILM + Vec2::new(-ROW_AWAY, ROW_FROM + up))
            .map(|at| at.extend(0.0));
        vec![
            Mark::Label(at.extend(0.0), "A mirror for moments".to_owned()),
            Mark::Line(row.to_vec(), faint),
        ]
    }

    fn plot(&self, _seen: &Seen, _now: &Choices) -> Option<Plot> {
        let curve = |values: &[f32]| {
            let lines = (0..LINES).zip(values);
            lines.map(|(i, value)| [line(i) as f32, *value]).collect()
        };
        Some(Plot {
            title: "THE COLOURS THAT COME BACK",
            curves: vec![
                (curve(&self.known), KNOWN),
                (curve(&self.measured), MEASURED),
            ],
            range: Some([0.0, 1.05]),
        })
    }
}

/// The size of the picture of the crystal in time. Its ends are joined.
pub const CRYSTAL_ROOM: [f32; 2] = [24.0, 13.5];

const CRYSTAL_INDEX: f64 = 1.5;

/// Matter whose permittivity swings everywhere at once. Light that swings half as fast gets stronger,
/// wherever it goes.
struct Pumped {
    growth: f64,
    /// The energy when it is weak and when the matter has had enough of it.
    range: [f64; 2],
}

pub fn crystal(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let map = room(CRYSTAL_ROOM, now.cells);
    let [part, frequency, ..] = now.knobs.map(f64::from);
    // Bound charges make light of higher frequencies slower, so that strong light can't make more and
    // more of them in step.
    let charges = Pole::Lorentz {
        strength: 0.8,
        frequency: 2.6,
        friction: 0.0,
    };
    let bound = 0.8 / (1.0 - libm::pow(0.5 * frequency / 2.6, 2.0));
    let usual = CRYSTAL_INDEX * CRYSTAL_INDEX;
    let by = usual * part / 100.0;
    let matter = Matter::from(Rich {
        poles: vec![charges],
        changes: vec![Change::swing(by as f32, frequency as f32)],
        kerr: 0.08,
        ..Rich::glass((usual - bound).sqrt() as f32)
    });
    let mut settings = MaxwellSettings::new(vec![matter, Matter::Metal], map.spacing());
    settings.edges = [[Edge::Wrap; 2]; 2];
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    // A few weak drops.
    let [wide, high] = map.size();
    let mut values = vec![0.0; 3 * map.cells().len()];
    let drops: Vec<Vec2> = (0..5)
        .map(|i| {
            let [x, y] = random_at([now.seed, 0x7469_6d65], [i, 0]).map(fraction);
            Vec2::new(x, y) * map.upper()
        })
        .collect();
    for y in 0..high {
        for x in 0..wide {
            let at = Vec2::new(x as f32, y as f32) * map.spacing();
            let value: f32 = drops
                .iter()
                .map(|drop| libm::expf(-(at - *drop).length_squared() / 0.09))
                .sum();
            values[map.index([x, y])] = 0.01 * value;
        }
    }
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    light.encode_values(gpu, &mut encoder, &values)?;
    gpu.queue.submit(Some(encoder.finish()));
    light.set_average(gpu, Some(4.0));
    let wave = PI * frequency * CRYSTAL_INDEX;
    let size = f64::from(CRYSTAL_ROOM[0] * CRYSTAL_ROOM[1]);
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Pumped {
                growth: known::time_crystal(usual, by, frequency, wave, 1.0),
                range: [1e-3 * size, 0.03 * size],
            }),
            style: Style {
                scale: Scale::Swing(1.2),
                relief: 0.5,
                looks: vec![AIR, METAL],
                push: 0.5,
                ..style()
            },
            reads: Reads {
                totals: true,
                ..Reads::default()
            },
        },
    ))
}

impl Plan<D2> for Pumped {
    fn facts(&self, _field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        // The best straight line through the logarithm of the energy while nothing stops it. The
        // field grows half as fast.
        let some: Vec<[f64; 2]> = seen
            .history
            .iter()
            .filter(|at| (self.range[0]..self.range[1]).contains(&at[1]))
            .map(|at| [at[0], libm::log(at[1])])
            .collect();
        let count = some.len() as f64;
        let mean = |i: usize| some.iter().map(|at| at[i]).sum::<f64>() / count;
        let (time, height) = (mean(0), mean(1));
        let slope = some
            .iter()
            .map(|at| (at[0] - time) * (at[1] - height))
            .sum::<f64>()
            / some
                .iter()
                .map(|at| libm::pow(at[0] - time, 2.0))
                .sum::<f64>();
        let last = seen.history.last().map_or(0.0, |at| at[1]);
        let first = seen.history.first().map_or(1.0, |at| at[1]);
        vec![
            Fact::known(
                "Field grows, in a µm",
                if some.len() > 10 {
                    percent((libm::exp(0.5 * slope) - 1.0) as f32)
                } else {
                    "-".to_owned()
                },
                format!("≤ {}", percent((libm::exp(self.growth) - 1.0) as f32)),
            ),
            Fact::new("Energy since the start", format!("{:.0} ×", last / first)),
            Fact::new(
                "Wave that grows",
                format!("{:.2} µm", 2.0 / f64::from(now.knobs[1]) / CRYSTAL_INDEX),
            ),
        ]
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        let every = seen.history.len() / 400 + 1;
        let energy = seen.history.iter().step_by(every);
        let energy: Vec<[f32; 2]> = energy
            .map(|at| [at[0] as f32, libm::log10(at[1].max(1e-9)) as f32])
            .collect();
        Some(Plot {
            title: "ENERGY OVER TIME, IN POWERS OF TEN",
            curves: vec![(energy, MEASURED)],
            range: None,
        })
    }
}

/// The size of the picture of the moving grating.
pub const GRATING: [f32; 2] = [32.0, 18.0];

/// Where it begins, how thick it is, and how far its waves are apart.
const GRATING_FROM: f32 = 7.0;
const GRATING_THICK: f32 = 0.6;
const GRATING_WAVE: f64 = 2.0;

/// Glass with waves of a higher index that run up. Light that they turn aside gets another colour.
struct Moving {
    map: Map<D2>,
    speed: f64,
}

impl Moving {
    /// The frequencies of the light that goes straight on, and that waves turned up and down.
    fn frequencies(speed: f64) -> [f64; 3] {
        let shift = speed / GRATING_WAVE;
        [1.0, 1.0 + shift, 1.0 - shift]
    }

    /// The sines of their angles outside, for light that comes in at an angle.
    fn sines(&self, angle: f64) -> [f64; 3] {
        let [one, up, down] = Self::frequencies(self.speed);
        let first = libm::sin(angle.to_radians());
        [
            first,
            (one * first + 1.0 / GRATING_WAVE) / up,
            (one * first - 1.0 / GRATING_WAVE) / down,
        ]
    }

    /// A place on the way of one of them.
    fn behind(&self, now: &Choices, tone: usize, far: f32) -> Vec2 {
        let sine = self.sines(now.knobs[1].into())[tone].clamp(-0.98, 0.98);
        let slope = sine / libm::sqrt(1.0 - sine * sine);
        let x = GRATING_FROM + GRATING_THICK + far;
        Vec2::new(x, 0.5 * GRATING[1] + far * slope as f32)
    }
}

pub fn grating(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(GRATING, now.cells);
    map.fill(
        1,
        &Shape::Block {
            lower: Vec2::new(GRATING_FROM, 0.0),
            upper: Vec2::new(GRATING_FROM + GRATING_THICK, GRATING[1]),
        },
    );
    let speed = f64::from(now.knobs[0]);
    let waves = Change::waves(
        0.6,
        (speed / GRATING_WAVE) as f32,
        Vec3::new(0.0, (1.0 / GRATING_WAVE) as f32, 0.0),
    );
    let glass = Rich {
        changes: vec![waves],
        ..Rich::glass(1.5)
    };
    let settings = MaxwellSettings::new(
        vec![Matter::empty(), glass.into(), Matter::Metal],
        map.spacing(),
    );
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    let frequencies = Moving::frequencies(speed);
    let time = (6.0 / (speed / GRATING_WAVE)).min(60.0) as f32;
    light.set_tones(gpu, &frequencies.map(|f| f as f32), time)?;
    light.set_average(gpu, Some(time));
    let colours = frequencies.into_iter().zip([GREEN, BLUE, RED]);
    let tones = 6 * map.cells().len();
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            style: Style {
                looks: vec![AIR, CRYSTAL[1], METAL],
                colours: colours
                    .map(|(frequency, colour)| Colour {
                        frequency: frequency as f32,
                        colour,
                        strong: 0.6,
                    })
                    .collect(),
                ..style()
            },
            plan: Box::new(Moving { map, speed }),
            reads: Reads {
                tones,
                ..Reads::default()
            },
        },
    ))
}

impl Plan<D2> for Moving {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        if let Field::Light(light) = field {
            let angle = now.knobs[1];
            let far = GRATING_FROM - 1.4;
            let up = far * libm::tanf(angle.to_radians());
            let at = Vec2::new(1.4, 0.5 * GRATING[1] - up);
            light.set_sources(gpu, &[beam(at, angle, 2.4, 1.0, 1.0)]);
        }
        Ok(())
    }

    fn facts(&self, field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let there = field.time() > 60.0;
        let sines = self.sines(now.knobs[1].into());
        let frequencies = Self::frequencies(self.speed);
        let mut facts = vec![];
        for (tone, angle, wave) in [
            (1, "Turned up by", "Its wave"),
            (2, "Turned down by", "Its wave "),
        ] {
            let known = libm::asin(sines[tone].clamp(-1.0, 1.0)).to_degrees();
            let place = self.behind(now, tone, 6.0);
            let measured = heading(&self.map, &seen.tones, tone, place).filter(|_| there);
            facts.push(Fact::known(
                angle,
                measured.map_or("-".to_owned(), |x| format!("{x:.1}°")),
                format!("{known:.1}°"),
            ));
            facts.push(Fact::new(
                wave,
                format!("{:.3} µm", 1.0 / frequencies[tone]),
            ));
        }
        facts
    }

    fn marks(&self, field: &Field<D2>, _seen: &Seen, now: &Choices) -> Vec<Mark> {
        // The crests of the waves in the glass.
        let phase = (self.speed * field.time() / GRATING_WAVE).fract();
        let faint = egui::Color32::from_rgba_unmultiplied(220, 230, 250, 110);
        let mut marks: Vec<Mark> = (0..10)
            .map(|i| {
                let y = ((f64::from(i) + phase) * GRATING_WAVE) as f32;
                let line = [GRATING_FROM, GRATING_FROM + GRATING_THICK];
                Mark::Line(line.map(|x| Vec3::new(x, y, 0.0)).to_vec(), faint)
            })
            .collect();
        for (tone, name) in [(1, "Pushed: more blue"), (2, "Held back: more red")] {
            let at = self.behind(now, tone, 8.0);
            marks.push(Mark::Label(at.extend(0.0), name.to_owned()));
        }
        marks
    }
}
