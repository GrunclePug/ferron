//! Scenes with light that is so strong that it changes the matter it goes through, and so itself.

use std::f64::consts::TAU;

use anyhow::Result;
use egui::Color32;
use ferron_core::D2;
use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Beam, Edge, Map, Matter, Maxwell, MaxwellSettings, MaxwellSource, Polarisation, Pole, Rich,
    Shape, Signal, known,
};
use ferron_gpu::GpuContext;
use ferron_view::fields::{Look, Scale};

use super::grid::{AIR, Colour, Field, Grid, METAL, Plan, Reads, Seen, Start, Style};
use super::light::{micrometres, percent, room, style};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage};

/// Metal plates that don't draw the eye.
const PLATE: Look = Look {
    colour: [0.010, 0.012, 0.018],
    cover: 1.0,
};

/// The sizes of the scenes, in micrometres.
pub const DOUBLER: [f32; 2] = [24.0, 13.5];
pub const MIXING: [f32; 2] = [48.0, 27.0];
pub const RING: [f32; 2] = [40.0, 22.5];

/// Colours of light, from long waves to short ones.
pub const DARK_RED: [f32; 3] = [0.75, 0.02, 0.05];
pub const RED: [f32; 3] = [1.0, 0.07, 0.02];
pub const ORANGE: [f32; 3] = [1.0, 0.30, 0.02];
pub const GREEN: [f32; 3] = [0.05, 0.85, 0.12];
pub const BLUE: [f32; 3] = [0.10, 0.28, 1.0];

/// Two kinds of glass that differ only by the way they are turned.
pub const CRYSTAL: [Look; 2] = [
    Look {
        colour: [0.05, 0.08, 0.13],
        cover: 0.12,
    },
    Look {
        colour: [0.10, 0.15, 0.23],
        cover: 0.14,
    },
];

/// The index of matter for light of a frequency, if it takes in nothing.
fn index_of(matter: &Matter, frequency: f64) -> f64 {
    matter.permittivity(frequency)[0].max(0.0).sqrt()
}

/// How strong a tone is in a cell, and its phase.
pub fn tone_at(map: &Map<D2>, tones: &[f32], tone: usize, at: Vec2) -> Option<[f64; 2]> {
    let count = map.cells().len();
    let i = map.index(map.cell_at(at)?);
    let get = |i: usize| tones.get(i).map(|x| f64::from(*x));
    let [re, im] = [get(2 * tone * count + i)?, get((2 * tone + 1) * count + i)?];
    Some([libm::hypot(re, im), libm::atan2(im, re)])
}

/// The angle in which a tone goes to the right around a place, in degrees: across its crests.
pub fn heading(map: &Map<D2>, tones: &[f32], tone: usize, place: Vec2) -> Option<f64> {
    let step = map.spacing();
    let mut slopes = [0.0; 2];
    // Where the light is, all over the beam.
    for i in -20..=20 {
        let at = place + 0.5 * step + Vec2::Y * (0.05 * i as f32);
        for (axis, slope) in slopes.iter_mut().enumerate() {
            let next = at + [Vec2::X, Vec2::Y][axis] * step;
            let [a, b] = [at, next].map(|at| tone_at(map, tones, tone, at));
            let ([size, a], [_, b]) = (a?, b?);
            let turns = (b - a) / TAU;
            *slope += size * size * (turns - turns.round());
        }
    }
    (slopes[0] > 1e-9).then(|| libm::atan(slopes[1] / slopes[0]).to_degrees())
}

/// A beam that goes to the right, and up by an angle.
pub fn beam(at: Vec2, angle: f32, width: f32, amplitude: f32, frequency: f32) -> MaxwellSource<D2> {
    let (sin, cos) = libm::sincosf(angle.to_radians());
    MaxwellSource::Beam {
        beam: Beam {
            at,
            towards: Vec2::new(cos, sin),
            width,
            focus: None,
            amplitude,
            signal: Signal::tone(frequency),
        },
        electric: Vec3::Z,
    }
}

/// The red light, and the crystal it goes through.
const RED_WAVE: f32 = 0.9;
const CRYSTAL_FROM: f32 = 2.4;
const CRYSTAL_LONG: f32 = 14.0;

/// A crystal that makes blue light from red light.
struct Doubler {
    map: Map<D2>,
    /// What red and blue light have for an index.
    index: [f64; 2],
    square: f32,
    layer: f64,
    /// How strong the red light is outside.
    red: f32,
    /// The share of the energy that is blue along the crystal, by the formula.
    known: Vec<[f32; 2]>,
}

/// Glass in which blue light is slower than red light, and that makes some of it.
fn crystal(square: f32) -> Rich {
    Rich {
        poles: vec![Pole::Lorentz {
            strength: 0.58,
            frequency: 3.2 / RED_WAVE,
            friction: 0.0,
        }],
        square: [0.0, 0.0, square],
        ..Rich::glass(libm::sqrtf(1.75))
    }
}

pub fn doubler(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(DOUBLER, now.cells);
    let [_, high] = DOUBLER;
    let layer = if now.pick == 0 {
        now.knobs[1]
    } else {
        CRYSTAL_LONG
    };
    let many = (CRYSTAL_LONG / layer).ceil() as u32;
    for i in 0..many {
        let from = CRYSTAL_FROM + i as f32 * layer;
        let to = (from + layer).min(CRYSTAL_FROM + CRYSTAL_LONG);
        map.fill(
            1 + (i % 2) as u8,
            &Shape::Block {
                lower: Vec2::new(from, 0.0),
                upper: Vec2::new(to, high),
            },
        );
    }
    let square = 0.085;
    let matter = vec![
        Matter::empty(),
        crystal(square).into(),
        crystal(-square).into(),
    ];
    let red = 1.0 / RED_WAVE;
    let index = [1.0, 2.0].map(|times| index_of(&matter[1], times * f64::from(red)));
    let settings = MaxwellSettings::new(matter, map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_tones(gpu, &[red, 2.0 * red], 6.0 * RED_WAVE)?;
    light.set_average(gpu, Some(6.0 * RED_WAVE));
    let tones = 4 * map.cells().len();
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Doubler {
                map,
                index,
                square,
                layer: if now.pick == 0 {
                    layer.into()
                } else {
                    f64::INFINITY
                },
                red: 0.0,
                known: vec![],
            }),
            style: Style {
                looks: vec![AIR, CRYSTAL[0], CRYSTAL[1], METAL],
                colours: vec![
                    Colour {
                        frequency: red,
                        colour: RED,
                        strong: 0.8,
                    },
                    Colour {
                        frequency: 2.0 * red,
                        colour: BLUE,
                        strong: 0.5,
                    },
                ],
                ..style()
            },
            reads: Reads {
                tones,
                ..Reads::default()
            },
        },
    ))
}

impl Doubler {
    /// The share of the energy on the axis that is blue, after some way through the crystal.
    fn blue(&self, seen: &Seen, far: f32) -> Option<f32> {
        // What comes back from the end makes ripples, so this is a mean over half a wave.
        let mut sums = [0.0; 2];
        for i in 0..12 {
            let x = CRYSTAL_FROM + far + (i as f32 / 11.0 - 0.5) * 0.5 * RED_WAVE / 1.5;
            let at = Vec2::new(x, 0.5 * DOUBLER[1]);
            for (tone, sum) in sums.iter_mut().enumerate() {
                let [size, _] = tone_at(&self.map, &seen.tones, tone, at)?;
                *sum += self.index[tone] * size * size;
            }
        }
        let all = sums[0] + sums[1];
        (all > 1e-9).then(|| (sums[1] / all) as f32)
    }

    fn formula(&self) -> known::Doubling {
        // Some of the light comes back from the front of the crystal.
        let goes_in = 2.0 / (1.0 + self.index[0]);
        known::Doubling {
            amplitude: f64::from(self.red) * goes_in,
            wave: TAU / f64::from(RED_WAVE),
            square: self.square.into(),
            index: self.index,
        }
    }
}

impl Plan<D2> for Doubler {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let Field::Light(light) = field else {
            return Ok(());
        };
        self.red = now.knobs[0];
        let at = Vec2::new(1.0, 0.5 * DOUBLER[1]);
        light.set_sources(gpu, &[beam(at, 0.0, 2.2, self.red, 1.0 / RED_WAVE)]);
        let parts = 90;
        let along = self.formula().along(CRYSTAL_LONG.into(), self.layer, parts);
        self.known = along
            .iter()
            .enumerate()
            .map(|(i, [red, blue])| {
                let [red, blue] = [red * red * self.index[0], blue * blue * self.index[1]];
                let far = (i as f32 + 1.0) / parts as f32 * CRYSTAL_LONG;
                [far, (blue / (red + blue)) as f32]
            })
            .collect();
        Ok(())
    }

    fn facts(&self, field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        // Light needs a while to get to the end.
        let there = field.time() > 38.0;
        let end = CRYSTAL_LONG - 0.4;
        let blue = self.blue(seen, end).filter(|_| there);
        let known = self.known.iter().find(|at| at[0] >= end);
        let best = self.formula().flip() as f32;
        let mut facts = vec![
            Fact::known(
                "Blue at the end",
                blue.map_or("-".to_owned(), percent),
                known.map_or("-".to_owned(), |at| percent(at[1])),
            ),
            Fact::new("In step for", micrometres(best)),
        ];
        if now.pick == 0 {
            facts.push(Fact::new("Layers of", micrometres(now.knobs[1])));
        }
        facts
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        let measured = (1..90)
            .filter_map(|i| {
                let far = i as f32 / 90.0 * CRYSTAL_LONG;
                Some([far, self.blue(seen, far)?])
            })
            .collect();
        let mut curves = vec![];
        if !seen.changed {
            curves.push((self.known.clone(), KNOWN));
        }
        curves.push((measured, MEASURED));
        Some(Plot {
            title: "BLUE SHARE ALONG THE CRYSTAL",
            curves,
            range: Some([0.0, 1.0]),
        })
    }
}

/// The frequencies of the orange and the green light, and where the glass begins.
const MIXED: [f32; 2] = [1.10, 1.35];
const GLASS_FROM: f32 = 10.0;
/// How wide the beams are, and how far behind the glass they are measured.
const MIXING_WIDE: f32 = 2.6;
const MIXING_FAR: f32 = 3.0;
const MIXING_INDEX: f32 = 1.5;

/// Two beams that cross in glass, and make two more.
struct Mixing {
    map: Map<D2>,
    thick: f32,
    kerr: f32,
}

/// The frequencies of all four: those that are made are as far away as the others are from each other.
fn four() -> [f32; 4] {
    let [a, b] = MIXED;
    [a, b, 2.0 * a - b, 2.0 * b - a]
}

pub fn mixing(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(MIXING, now.cells);
    let [_, high] = MIXING;
    let thick = now.knobs[3];
    map.fill(
        1,
        &Shape::Block {
            lower: Vec2::new(GLASS_FROM, 0.0),
            upper: Vec2::new(GLASS_FROM + thick, high),
        },
    );
    let kerr = 0.045;
    let matter = vec![
        Matter::empty(),
        Rich {
            kerr,
            ..Rich::glass(MIXING_INDEX)
        }
        .into(),
    ];
    let settings = MaxwellSettings::new(matter, map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    // Long enough to tell the colours apart.
    let time = 9.0 / (MIXED[1] - MIXED[0]);
    light.set_tones(gpu, &four(), time)?;
    light.set_average(gpu, Some(time));
    let [orange, green, red, blue] = [ORANGE, GREEN, DARK_RED, BLUE];
    let colours = [orange, green, red, blue].into_iter().zip(four());
    let tones = 8 * map.cells().len();
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            style: Style {
                looks: vec![AIR, CRYSTAL[0], METAL],
                colours: colours
                    .enumerate()
                    .map(|(i, (colour, frequency))| Colour {
                        frequency,
                        colour,
                        strong: if i < 2 { 0.8 } else { 0.22 },
                    })
                    .collect(),
                ..style()
            },
            plan: Box::new(Mixing { map, thick, kerr }),
            reads: Reads {
                tones,
                ..Reads::default()
            },
        },
    ))
}

impl Mixing {
    /// The sines of the angles of all four, from those of the first two: what goes up in all waves
    /// together stays.
    fn sines(now: &Choices) -> [f64; 4] {
        let [a, b, red, blue] = four().map(f64::from);
        let sine = libm::sin(f64::from(now.knobs[2]).to_radians());
        let up = [-a * sine, b * sine];
        [
            -sine,
            sine,
            (2.0 * up[0] - up[1]) / red,
            (2.0 * up[1] - up[0]) / blue,
        ]
    }

    /// Where the beams cross.
    fn crossing(&self) -> Vec2 {
        Vec2::new(GLASS_FROM + 0.5 * self.thick, 0.5 * MIXING[1])
    }

    /// A place on the way of one of them, behind the glass.
    fn behind(&self, now: &Choices, tone: usize, far: f32) -> Vec2 {
        let sine = Self::sines(now)[tone] as f32;
        let slope = sine / (1.0 - sine * sine).max(0.01).sqrt();
        let inside = sine / MIXING_INDEX;
        let within = inside / (1.0 - inside * inside).sqrt();
        let x = 0.5 * self.thick + far;
        self.crossing() + Vec2::new(x, 0.5 * self.thick * within + far * slope)
    }

    /// The angle in which one goes, in degrees.
    fn angle(&self, seen: &Seen, now: &Choices, tone: usize) -> Option<f64> {
        heading(&self.map, &seen.tones, tone, self.behind(now, tone, 4.0))
    }

    /// The highest amplitude of one behind the glass.
    fn strength(&self, seen: &Seen, now: &Choices, tone: usize) -> Option<f64> {
        let middle = self.behind(now, tone, MIXING_FAR);
        (-40..=40)
            .map(|i| {
                tone_at(
                    &self.map,
                    &seen.tones,
                    tone,
                    middle + Vec2::Y * (0.05 * i as f32),
                )
            })
            .map(|at| at.map(|[size, _]| size))
            .try_fold(0.0_f64, |most, size| Some(most.max(size?)))
    }

    /// The highest amplitude that a new one should have there, as long as it is weak: what every slice of
    /// the glass sends, as a sum of plane waves.
    fn formula(&self, now: &Choices, tone: usize) -> f64 {
        const WAYS: usize = 80;
        const SLICES: usize = 16;
        let index = f64::from(MIXING_INDEX);
        let thick = f64::from(self.thick);
        let sines = Self::sines(now);
        let swing = four().map(|frequency| TAU * f64::from(frequency));
        let up = [0, 1].map(|tone: usize| swing[tone] * sines[tone]);
        let ahead = |swing: f64, up: f64| libm::sqrt((swing * swing - up * up).max(1e-6));
        // The beams have become wider on their way to the glass.
        let far = f64::from(GLASS_FROM - 1.6);
        let wide = f64::from(MIXING_WIDE);
        let spread = |tone: usize| 1.0 + libm::pow(2.0 * far / (swing[tone] * wide * wide), 2.0);
        let wide = wide * (spread(0) * spread(1)).sqrt().sqrt();
        let pump = [0, 1].map(|tone: usize| {
            let goes_in = 2.0 / (1.0 + index);
            f64::from(now.knobs[tone]) * goes_in / spread(tone).sqrt().sqrt()
        });
        let slope = [0, 1].map(|tone: usize| up[tone] / ahead(index * swing[tone], up[tone]));
        // Which of the beams counts twice.
        let (twice, once) = if tone == 2 { (0, 1) } else { (1, 0) };
        let made = pump[twice] * pump[twice] * pump[once];
        let driven =
            2.0 * ahead(index * swing[twice], up[twice]) - ahead(index * swing[once], up[once]);
        let own = swing[tone];
        let middle = own * sines[tone];
        let step = 8.0 / wide / WAYS as f64;
        let ways: Vec<[f64; 4]> = (0..WAYS)
            .map(|i| {
                let off = (i as f64 + 0.5) * step - 4.0 / wide;
                let way = middle + off;
                if way.abs() >= own {
                    return [0.0; 4];
                }
                let [inside, outside] = [ahead(index * own, way), ahead(own, way)];
                let gain = own * own / inside * 0.75 * f64::from(self.kerr) / 2.0;
                let mut sums = [0.0; 2];
                for slice in 0..SLICES {
                    let at = (slice as f64 + 0.5) / SLICES as f64 * thick;
                    let [a, b] = [twice, once].map(|i| slope[i] * (at - 0.5 * thick));
                    let apart = libm::exp(-2.0 / 3.0 * libm::pow((a - b) / wide, 2.0));
                    let turn = driven * at + inside * (thick - at) - off * (2.0 * a + b) / 3.0;
                    let (sin, cos) = libm::sincos(turn);
                    sums = [sums[0] + apart * cos, sums[1] + apart * sin];
                }
                let shape =
                    wide * (TAU / 6.0).sqrt() * libm::exp(-libm::pow(off * wide, 2.0) / 12.0);
                let out = 2.0 * inside / (inside + outside);
                let size = gain * made * thick / SLICES as f64 * shape * out * step / TAU;
                [way, outside, size * sums[0], size * sums[1]]
            })
            .collect();
        let middle = f64::from(self.behind(now, tone, MIXING_FAR).y - self.crossing().y);
        (-40..=40)
            .map(|i| {
                let y = middle + 0.05 * f64::from(i);
                let mut sums = [0.0; 2];
                for [way, outside, re, im] in &ways {
                    let (sin, cos) = libm::sincos(way * y + outside * f64::from(MIXING_FAR));
                    sums = [sums[0] + re * cos - im * sin, sums[1] + re * sin + im * cos];
                }
                libm::hypot(sums[0], sums[1])
            })
            .fold(0.0, f64::max)
    }
}

impl Plan<D2> for Mixing {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let Field::Light(light) = field else {
            return Ok(());
        };
        let crossing = self.crossing();
        let beams = [0, 1].map(|i| {
            let angle = [-1.0, 1.0][i] * now.knobs[2];
            // Straight back from where they cross, but for how the glass bends them.
            let (outside, inside) = {
                let sine = libm::sinf(angle.to_radians());
                let within = sine / MIXING_INDEX;
                (
                    sine / (1.0 - sine * sine).sqrt(),
                    within / (1.0 - within * within).sqrt(),
                )
            };
            let far = crossing.x - 0.5 * self.thick - 1.6;
            let up = far * outside + 0.5 * self.thick * inside;
            let at = Vec2::new(1.6, crossing.y - up);
            beam(at, angle, MIXING_WIDE, now.knobs[i], MIXED[i])
        });
        light.set_sources(gpu, &beams);
        Ok(())
    }

    fn facts(&self, field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let there = field.time() > 75.0;
        let show = |value: Option<f64>, unit: &str, decimals: usize| {
            value
                .filter(|_| there)
                .map_or("-".to_owned(), |x| format!("{x:.decimals$}{unit}"))
        };
        let mut facts = vec![];
        for (tone, angle, strength) in [
            (2, "Red goes to", "Red amplitude"),
            (3, "Blue goes to", "Blue amplitude"),
        ] {
            let sine = Self::sines(now)[tone];
            let measured = self.angle(seen, now, tone);
            facts.push(Fact::known(
                angle,
                show(measured, "°", 1),
                format!("{:.1}°", libm::asin(sine.clamp(-1.0, 1.0)).to_degrees()),
            ));
            facts.push(Fact::known(
                strength,
                show(self.strength(seen, now, tone), "", 3),
                format!("{:.3}", self.formula(now, tone)),
            ));
        }
        facts
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, now: &Choices) -> Vec<Mark> {
        let names = ["f1", "f2", "2 f1 - f2", "2 f2 - f1"];
        (0..4)
            .map(|tone| {
                let far = [21.0, 21.0, 9.0, 17.0][tone];
                let at = self.behind(now, tone, far);
                Mark::Label(at.extend(0.0), names[tone].to_owned())
            })
            .collect()
    }
}

/// Glass with free charges in it, in which red light is slower than blue light.
const PLASMA: f64 = 0.8;
const RING_INDEX: f64 = 1.5;
const RING_KERR: f64 = 0.02;

/// Where the lower ends of the lanes are, and how high all of them are. In higher ones, strong light would
/// gather in spots.
const LANES: [f32; 3] = [15.4, 8.7, 2.0];
const LANE_HIGH: f32 = 2.5;

/// How high the curves over the lanes are.
const CURVE: f32 = 2.6;

/// Lanes between metal plates, each with a pulse. Both ends of a lane are joined, so that the pulses go
/// around. In the second one, light doesn't change the glass, and in the third one the pulse is stronger.
struct Soliton {
    map: Map<D2>,
    /// How strong the pulses are.
    amplitudes: [f64; 3],
    /// Over which length they fall to their sides.
    long: f64,
    /// The waves they are made of: the radians of each for each length, and how strong it is in a pulse
    /// with an amplitude of 1.
    waves: Vec<[f64; 2]>,
    /// How fast they go.
    speed: f64,
    /// How many cells half a wave has.
    half: usize,
}

/// How often a wave swings in the lanes, in radians, from its radians for each unit of length.
fn lane_swing(wave: f64) -> f64 {
    let plasma = TAU * PLASMA;
    libm::hypot(wave, plasma) / RING_INDEX
}

/// How wide something is: over which length half of its square is.
fn half_width(values: &[f32]) -> f64 {
    let power: f64 = values.iter().map(|x| f64::from(*x)).sum();
    let square: f64 = values.iter().map(|x| f64::from(x * x)).sum();
    // This is right for the square of 1 / cosh, whose half is 1.7627 wide where this gives 3.
    if square > 0.0 {
        power * power / square * 1.7627 / 3.0
    } else {
        0.0
    }
}

pub fn soliton(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [round, _] = RING;
    let mut map = room(RING, now.cells);
    let glass = |kerr: f64| Rich {
        poles: vec![Pole::Drude {
            plasma: PLASMA as f32,
            friction: 0.0,
        }],
        kerr: kerr as f32,
        ..Rich::glass(RING_INDEX as f32)
    };
    map.fill_cells(|_| Some(1));
    // Whole cells, so that the plates are flat.
    let whole = |at: f32| (at / map.spacing()).round() * map.spacing();
    let lanes = LANES.map(|low| [whole(low), whole(low + LANE_HIGH)]);
    for ([low, high], glass) in lanes.into_iter().zip([2, 3, 2]) {
        let lower = Vec2::new(-1.0, low);
        let upper = Vec2::new(round + 1.0, high);
        map.fill(glass, &Shape::Block { lower, upper });
    }
    let matter = vec![
        Matter::empty(),
        Matter::Metal,
        glass(RING_KERR).into(),
        glass(0.0).into(),
    ];
    let mut settings = MaxwellSettings::new(matter, map.spacing());
    settings.edges = [[Edge::Wrap; 2], [Edge::Wall; 2]];
    // The electric field goes from plate to plate, so light doesn't notice how far they are apart.
    settings.polarisation = Polarisation::Within;

    // A whole number of waves fits around.
    let turns = TAU / f64::from(round);
    let swing = TAU;
    let wave = libm::sqrt(RING_INDEX * RING_INDEX * swing * swing - TAU * TAU * PLASMA * PLASMA);
    let main = (wave / turns).round();
    let wave = main * turns;
    let swing = lane_swing(wave);
    let square = RING_INDEX * RING_INDEX;
    let speed = wave / (square * swing);
    // How much the speed changes with the frequency: below 0, so faster waves go faster.
    let spreads = -square * libm::pow(TAU * PLASMA, 2.0) / libm::pow(wave, 3.0);
    // From the time in which half of its energy goes by.
    let time = f64::from(now.knobs[0]) / 3.3356 / 1.7627;
    // A pulse that keeps its shape is just so strong that both effects cancel out.
    let bends = swing * swing * 0.75 * RING_KERR / (2.0 * wave);
    let keeps = libm::sqrt(-spreads / (time * time) / bends);
    let amplitudes = [keeps, keeps, keeps * f64::from(now.knobs[1])];
    let long = time * speed;

    // The pulse as a sum of waves that go around, each with its own swing.
    let count = ((round / map.spacing()) as usize / 2).min(main as usize * 2);
    let waves: Vec<[f64; 2]> = (1..count)
        .map(|n| {
            // Fourier's transform of 1 / cosh is one again.
            let off = (n as f64 - main) * turns;
            let part = TAU / 2.0 * long / f64::from(round) / libm::cosh(TAU / 4.0 * off * long);
            [n as f64 * turns, part]
        })
        .filter(|[_, part]| *part > 1e-8)
        .collect();
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    let [wide, high] = map.size().map(|n| n as usize);
    let cells = wide * high;
    let half = 0.5 * f64::from(light.settings().time_step);
    let middle = 0.3 * f64::from(round);
    let spacing = f64::from(map.spacing());
    // The electric field, the magnetic one half a step ago, and how far the charges are now and a step
    // ago.
    let row: Vec<[f64; 4]> = (0..wide)
        .map(|x| {
            let mut sums = [0.0; 4];
            for &[wave, part] in &waves {
                let swing = lane_swing(wave);
                let at = x as f64 * spacing - middle;
                let bound = -libm::pow(TAU * PLASMA / swing, 2.0) * part;
                sums[0] += part * libm::cos(wave * at);
                sums[1] +=
                    part * wave / swing * libm::cos(wave * (at + 0.5 * spacing) + swing * half);
                sums[2] += bound * libm::cos(wave * at);
                sums[3] += bound * libm::cos(wave * at + 2.0 * swing * half);
            }
            sums
        })
        .collect();
    let mut values = vec![0.0; 3 * cells];
    let mut memory = vec![0.0; 4 * cells];
    for y in 0..high {
        let at = (y as f32 + 0.5) * map.spacing();
        let lane = lanes
            .iter()
            .position(|[low, high]| (*low..*high).contains(&at));
        let Some(amplitude) = lane.map(|lane| amplitudes[lane]) else {
            continue;
        };
        for (x, [electric, magnetic, far, before]) in row.iter().enumerate() {
            let i = x + wide * y;
            values[i] = (amplitude * magnetic) as f32;
            values[2 * cells + i] = (amplitude * electric) as f32;
            memory[2 * cells + i] = (amplitude * far) as f32;
            memory[3 * cells + i] = (amplitude * (far - before)) as f32;
        }
    }
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    light.encode_values(gpu, &mut encoder, &values)?;
    gpu.record_write(&mut encoder, light.memory(), &memory);
    gpu.queue.submit(Some(encoder.finish()));
    light.set_average(gpu, Some(1.0));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            style: Style {
                scale: Scale::Swing((0.6 * keeps) as f32),
                strong: (0.7 * keeps) as f32,
                looks: vec![AIR, PLATE, AIR, AIR],
                push: 0.5,
                ..style()
            },
            plan: Box::new(Soliton {
                map,
                amplitudes,
                long,
                waves,
                speed,
                half: (0.5 * TAU / wave / spacing).round() as usize,
            }),
            reads: Reads {
                cells: 0..cells,
                ..Reads::default()
            },
        },
    ))
}

impl Soliton {
    /// How bright a lane is along its middle, compared with the first pulse at the start.
    fn seen(&self, seen: &Seen, lane: usize) -> Vec<f32> {
        let at = Vec2::new(0.0, LANES[lane] + 0.5 * LANE_HIGH);
        let Some([_, y]) = self.map.cell_at(at) else {
            return vec![];
        };
        let [wide, _] = self.map.size();
        let first = self.map.index([0, y]);
        let row = seen.cells.get(first..first + wide as usize);
        let Some(row) = row else {
            return vec![];
        };
        // The mean over half a wave, in which light swings up and down.
        let most = (0.5 * self.amplitudes[0] * self.amplitudes[0]) as f32 * self.half as f32;
        let around = |i: usize| row[(i + row.len() - self.half / 2) % row.len()];
        (0..row.len())
            .map(|i| (i..i + self.half).map(around).sum::<f32>() / most)
            .collect()
    }

    /// The same for light that doesn't change the matter, from its waves.
    fn free(&self, time: f64) -> Vec<f32> {
        const PARTS: usize = 256;
        (0..PARTS)
            .map(|i| {
                let at = i as f64 / PARTS as f64 * f64::from(RING[0]);
                let mut sums = [0.0; 2];
                for &[wave, part] in &self.waves {
                    let (sin, cos) = libm::sincos(wave * at - lane_swing(wave) * time);
                    sums = [sums[0] + part * cos, sums[1] + part * sin];
                }
                (sums[0] * sums[0] + sums[1] * sums[1]) as f32
            })
            .collect()
    }
}

/// A row that goes around, shifted so that its middle is where most of it is.
fn centred(row: &[f32]) -> Vec<f32> {
    let count = row.len();
    let mut sums = [0.0; 2];
    for (i, value) in row.iter().enumerate() {
        let (sin, cos) = libm::sincos(TAU * i as f64 / count as f64);
        sums = [
            sums[0] + f64::from(*value) * cos,
            sums[1] + f64::from(*value) * sin,
        ];
    }
    let turn = libm::atan2(sums[1], sums[0]) / TAU;
    let at = ((turn - turn.floor()) * count as f64) as usize;
    (0..count)
        .map(|i| row[(i + at + count / 2) % count])
        .collect()
}

impl Plan<D2> for Soliton {
    fn facts(&self, field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let round = f64::from(RING[0]);
        let width = |row: &[f32]| half_width(row) * round / row.len().max(1) as f64;
        let show = |x: f64| micrometres(x as f32);
        let [first, second, third] = [0, 1, 2].map(|lane| width(&self.seen(seen, lane)));
        let start = 1.7627 * self.long;
        let free = width(&self.free(field.time()));
        vec![
            Fact::known("Width, first lane", show(first), show(start)),
            Fact::known("Width, second lane", show(second), show(free)),
            Fact::new("Width, third lane", show(third)),
        ]
    }

    fn marks(&self, field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let names = [
            "Just strong enough",
            "The same in glass that stays as it is",
            "Stronger",
        ];
        let mut marks = vec![];
        for (lane, name) in names.into_iter().enumerate() {
            let base = LANES[lane] + LANE_HIGH;
            let at = Vec3::new(0.4, base + 0.8, 0.0);
            marks.push(Mark::Label(at, name.to_owned()));
            // The pulse has gone on since this was measured.
            let row = self.seen(seen, lane);
            let count = row.len().max(1);
            // A curve that would reach the next lane is drawn lower as a whole.
            let high = CURVE * 1.4 / row.iter().copied().fold(1.4, f32::max);
            let gone = (field.time() - seen.cells_at) * self.speed / f64::from(RING[0]);
            let gone = (gone * count as f64).round() as usize;
            let line = (0..count.min(row.len())).step_by(3).map(|i| {
                let x = i as f32 / count as f32 * RING[0];
                let value = row[(i + 100 * count - gone.min(100 * count)) % count];
                Vec3::new(x, base + high * value, 0.0)
            });
            marks.push(Mark::Line(line.collect(), MEASURED));
        }
        marks
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        let line = |row: Vec<f32>| -> Vec<[f32; 2]> {
            let count = row.len() as f32;
            let points = row.iter().enumerate();
            points
                .map(|(i, value)| [(i as f32 / count - 0.5) * RING[0], *value])
                .collect()
        };
        let shape = (0..256).map(|i| {
            let at = (f64::from(i) / 256.0 - 0.5) * f64::from(RING[0]);
            let part = 1.0 / libm::cosh(at / self.long);
            [at as f32, (part * part) as f32]
        });
        let pale = Color32::from_rgb(88, 118, 150);
        Some(Plot {
            title: "THE FIRST TWO LANES, BOTH MOVED TO THE MIDDLE",
            curves: vec![
                (shape.collect(), KNOWN),
                (line(centred(&self.seen(seen, 1))), pale),
                (line(centred(&self.seen(seen, 0))), MEASURED),
            ],
            range: Some([0.0, 1.2]),
        })
    }
}
