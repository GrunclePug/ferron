//! Scenes with atoms that give their energy to light.
//!
//! Real atoms stay in a level for so long that light would go kilometres in the meantime. These ones
//! are as many times faster as the lasers here are smaller, so that there is something to see.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use anyhow::Result;
use egui::Color32;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{D2, random_at};

use ferron_fields::{Atoms, Gate, Map, Matter, Maxwell, MaxwellSettings, Rich, Shape, known};
use ferron_gpu::GpuContext;
use ferron_view::fields::Look;

use super::grid::{AIR, Colour, Field, Grid, METAL, Plan, Reads, Seen, Start, Style};
use super::light::{micrometres, percent, room, style};
use super::measure::{Spectrum, normalised, peaks, steady, width};
use super::scenes::FEMTOSECONDS;
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage};

/// The colour of the light.
const RED: [f32; 3] = [1.0, 0.06, 0.03];

/// Layers that send light back.
const LAYER: Look = Look {
    colour: [0.16, 0.24, 0.36],
    cover: 0.55,
};

/// Glass that leads light.
const STRIP: Look = Look {
    cover: 0.2,
    ..LAYER
};

/// Atoms that are lifted.
const PUMPED: Look = Look {
    colour: [0.16, 0.05, 0.20],
    cover: 0.16,
};

/// Steps for which the light is written down to find out its colour.
const EAR: u32 = 16_384;

pub fn femtoseconds(time: f32) -> String {
    format!("{:.0} fs", FEMTOSECONDS.size * f64::from(time))
}

/// How wide the strongest colour is, compared with its frequency.
fn narrow(spectrum: &Spectrum) -> String {
    spectrum
        .strongest()
        .map_or("-".to_owned(), |[at, wide]| percent(wide / at))
}

/// Atoms that take light.
const ABSORBER: Look = Look {
    colour: [0.42, 0.06, 0.10],
    cover: 0.4,
};

/// The size of the picture of the laser with two mirrors, in micrometres. Its light has a wave of 1.
pub const LASER: [f32; 2] = [32.0, 18.0];

/// Where the inner side of the bent mirror is, how far away the other one is about, and the radius of
/// the circle that the first one is a part of.
const MIRROR: f64 = 3.4;
const LONG: f64 = 15.0;
const BENT: f64 = 30.0;

/// Where the pumped atoms are along the axis, and how high above and below it.
const TUBE: [f64; 2] = [5.0, 17.0];
const TUBE_HALF: f64 = 2.4;

/// Two mirrors with atoms between them.
struct Laser {
    /// The rate equations.
    rates: known::Uneven,
    /// The pump that is just enough.
    threshold: f64,
    atoms: Atoms,
    /// How many atoms there are.
    many: f64,
    /// How much energy they can give.
    energy: f64,
    /// The time that the rate equations have got to.
    at: f64,
    /// How much light comes out over time: measured, and from the rate equations.
    out: Vec<[f32; 3]>,
    axis: f32,
    mirrors: [f32; 2],
    spectrum: Spectrum,
}

/// Layers with an index and a thickness of a quarter of a wave each.
fn quarters(indices: &[f64]) -> Vec<[f64; 2]> {
    indices.iter().map(|index| [*index, 0.25 / index]).collect()
}

/// How long light of a frequency of 1 stays in layers before it comes back.
fn stays_in(layers: &[[f64; 2]]) -> f64 {
    let step = 1e-4;
    let [before, after] = [1.0 - step, 1.0 + step].map(|f| known::layers(layers, f)[1]);
    libm::remainder(before - after, TAU) / (2.0 * step * TAU)
}

/// Atoms for a laser with light of this frequency.
fn atoms(seed: u32) -> Atoms {
    Atoms {
        frequency: 1.0,
        width: 0.12,
        strength: 0.0016,
        energy: 1.0,
        density: 2e5,
        pump: 0.0,
        stays: [5.0, 1000.0, 5.0],
        two: false,
        seed,
    }
}

/// Two mirrors for light with a wave of 1.
struct Cavity {
    /// How far they are apart, and how long light needs to go there and back.
    long: f64,
    time: f64,
    /// What part of the light leaves in a unit of time.
    loss: f64,
    /// Where the inner side of the flat mirror is, and how wide the beam is there.
    far: f64,
    narrow: f64,
}

/// A block from one x to another.
fn block(x: [f64; 2], y: [f32; 2]) -> Shape<D2> {
    Shape::Block {
        lower: Vec2::new(x[0] as f32, y[0]),
        upper: Vec2::new(x[1] as f32, y[1]),
    }
}

/// Put up a bent mirror, and a flat one that lets some light through, with materials 1 and 2 for the
/// layers in them.
fn cavity(map: &mut Map<D2>) -> Cavity {
    let axis = 0.5 * LASER[1];
    let [strong, weak] = [2.0, 1.6];
    let back = quarters(&[strong, 1.0, strong, 1.0, strong, 1.0, strong]);
    let front = quarters(&[weak, 1.0, weak]);
    let [sent_back, sent_front] = [&back, &front].map(|layers| known::layers(layers, 1.0));
    // Light has to meet itself in step after going there and back. A beam that is narrow is a little
    // ahead of a wide one.
    let ahead = |long: f64| 0.5 * libm::acos(libm::sqrt(1.0 - long / BENT));
    let phases = sent_back[1] + sent_front[1];
    let turns = |long: f64| (2.0 * TAU * long - 2.0 * ahead(long) - phases) / TAU;
    let mut long = LONG;
    for _ in 0..20 {
        long -= (turns(long) - turns(LONG).round()) / 2.0;
    }
    let far = MIRROR + long;

    // The bent mirror, from its outermost layer to the empty space in it.
    let centre = Vec2::new((MIRROR + BENT) as f32, axis);
    let thick: f64 = back.iter().map(|layer| layer[1]).sum();
    let mut radius = BENT + thick;
    for (i, [_, thick]) in back.iter().enumerate().rev() {
        let shape = Shape::Ball {
            centre,
            radius: radius as f32,
        };
        map.fill(if i % 2 == 0 { 1 } else { 0 }, &shape);
        radius -= thick;
    }
    let shape = Shape::Ball {
        centre,
        radius: BENT as f32,
    };
    map.fill(0, &shape);
    // The mirrors end where hardly any light is left.
    let high = 7.2;
    map.fill(0, &block([0.0, 32.0], [-1.0, axis - high]));
    map.fill(0, &block([0.0, 32.0], [axis + high, LASER[1] + 1.0]));
    let mut x = far;
    for (i, [_, thick]) in front.iter().enumerate() {
        if i % 2 == 0 {
            map.fill(2, &block([x, x + thick], [axis - high, axis + high]));
        }
        x += thick;
    }
    let time = 2.0 * long + stays_in(&back) + stays_in(&front);
    Cavity {
        long,
        time,
        loss: -2.0 * libm::log(sent_back[0] * sent_front[0]) / time,
        far,
        narrow: libm::sqrt(libm::sqrt(long * (BENT - long)) / PI),
    }
}

pub fn laser(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(LASER, now.cells);
    let axis = 0.5 * LASER[1];
    let Cavity {
        long,
        time,
        loss,
        far,
        narrow,
    } = cavity(&mut map);
    let half = TUBE_HALF as f32;
    map.fill(3, &block(TUBE, [axis - half, axis + half]));

    // How much of the light is where the atoms are.
    let spreads = PI * narrow * narrow;
    let along = |i: u32, count: u32| (f64::from(i) + 0.5) / f64::from(count);
    let bright: Vec<f64> = (0..3 * 5 * 6)
        .map(|i| {
            let x = TUBE[0] + along(i % 3, 3) * (TUBE[1] - TUBE[0]);
            let wide = narrow * libm::hypot(1.0, (far - x) / spreads);
            let y = along(i / 3 % 5, 5) * TUBE_HALF / wide;
            // Across the beam, and in the standing wave.
            let cos = libm::cos(along(i / 15, 6) * FRAC_PI_2);
            libm::exp(-2.0 * y * y) / wide / FRAC_PI_2.sqrt() * 2.0 * cos * cos
        })
        .collect();
    let mean = bright.iter().sum::<f64>() / bright.len() as f64;
    let beside = mean * 2.0 * TUBE_HALF;
    let part = 2.0 * (TUBE[1] - TUBE[0]) * beside / time;
    let mut atoms = atoms(now.seed);
    let mut rates = known::Laser {
        gain: known::gain(&atoms, 1.0) * part,
        loss,
        width: atoms.width.into(),
        pump: 0.0,
        stays: atoms.stays.map(f64::from),
    };
    let threshold = rates.threshold();
    // So much energy that the light in the middle has an amplitude of about 1.
    let volume = (TUBE[1] - TUBE[0]) * 2.0 * TUBE_HALF;
    rates.pump = 3.0 * threshold;
    let light = 0.25 * long * narrow * FRAC_PI_2.sqrt();
    atoms.energy = (light / (rates.steady().light * volume)) as f32;

    let matter = |atoms: Atoms| {
        vec![
            Matter::empty(),
            Matter::glass(2.0),
            Matter::glass(1.6),
            Rich {
                atoms: Some(atoms),
                ..Rich::glass(1.0)
            }
            .into(),
        ]
    };
    let mut settings = MaxwellSettings::new(matter(atoms), map.spacing());
    settings.time_step = 0.9 * settings.longest_time_step(map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_tones(gpu, &[1.0], 8.0)?;
    light.set_average(gpu, Some(8.0));
    let gate = Gate {
        at: Vec2::new(far as f32 + 3.0, axis),
        axis: 0,
        width: 15.0,
    };
    let samples = (8.0 / light.settings().time_step) as u32;
    light.set_meters(gpu, &[gate], samples);
    light.set_antennas(gpu, &[gate.at], 2, EAR);
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Laser {
                rates: known::Uneven::new(rates, bright.iter().map(|x| x / mean).collect()),
                threshold,
                atoms,
                many: volume * f64::from(atoms.density),
                energy: volume * f64::from(atoms.energy),
                at: 0.0,
                out: vec![],
                axis,
                mirrors: [MIRROR as f32, far as f32],
                spectrum: Spectrum::new([0.985, 1.015]),
            }),
            style: Style {
                looks: vec![AIR, LAYER, LAYER, PUMPED, METAL],
                colours: vec![Colour {
                    frequency: 1.0,
                    colour: RED,
                    strong: 1.0,
                }],
                crests: 0.7,
                slowed: 300.0,
                ..style()
            },
            reads: Reads {
                gates: [samples, 1],
                ears: [EAR, 1],
                ..Reads::default()
            },
        },
    ))
}

impl Laser {
    /// How much light comes out for the light that there is, by the rate equations.
    fn power(&self, light: f64) -> f64 {
        self.rates.laser.loss * light * self.energy
    }
}

impl Plan<D2> for Laser {
    fn tune(&mut self, _gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let Field::Light(light) = field else {
            return Ok(());
        };
        let pump = f64::from(now.knobs[0]) * self.threshold;
        self.rates.laser.pump = pump;
        self.atoms.pump = pump as f32;
        let mut matter = light.settings().matter.clone();
        matter[3] = Rich {
            atoms: Some(self.atoms),
            ..Rich::glass(1.0)
        }
        .into();
        light.set_matter(matter)?;
        Ok(())
    }

    fn before(
        &mut self,
        _gpu: &GpuContext,
        field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        let time = field.time();
        let parts = ((time - self.at) / 0.5).ceil();
        let step = (time - self.at) / parts.max(1.0);
        for _ in 0..parts as u32 {
            self.rates.go(step);
            // Atoms that fall by themselves send a photon into the beam as often as if there was one
            // to push them.
            let lifted = self.rates.all()[1];
            self.rates.light += step * self.rates.laser.gain * lifted / self.many;
        }
        self.at = time;
        let flow = seen.flows.of(0);
        let last = self.out.last().map_or(-1.0, |at| at[0]);
        if let Some([at, _]) = flow.last().filter(|at| at[0] > last)
            && self.out.len() < 100_000
        {
            let known = self.power(self.rates.light) as f32;
            self.out.push([*at, steady(&flow), known]);
        }
        self.spectrum.follow(|| seen.heard.of(0));
        Ok(false)
    }

    fn facts(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let [_, measured, known] = self.out.last().copied().unwrap_or_default();
        let steady = self.power(self.rates.laser.steady().light);
        // The first time that it was brighter than before and after.
        let first = |i: usize| {
            let strong = 0.5 * steady as f32;
            self.out
                .windows(3)
                .find(|at| at[1][i] > strong && at[0][i] <= at[1][i] && at[1][i] > at[2][i])
                .map_or("-".to_owned(), |at| FEMTOSECONDS.show(f64::from(at[1][0])))
        };
        vec![
            Fact::known(
                "Light that comes out",
                format!("{measured:.3}"),
                format!("{known:.3}"),
            ),
            Fact::known("First spike after", first(1), first(2)),
            Fact::new("The atoms' colours", percent(self.atoms.width / TAU as f32)),
            Fact::new("Colours of the light", narrow(&self.spectrum)),
        ]
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let down = self.axis - 6.6;
        let [back, front] = self.mirrors;
        let label = |x: f32, y: f32, text: &str| Mark::Label(Vec3::new(x, y, 0.0), text.to_owned());
        vec![
            label(back + 0.9, down, "Mirror"),
            label(front + 0.9, down, "Mirror that lets some through"),
            label(10.0, self.axis - TUBE_HALF as f32 - 0.5, "Pumped atoms"),
        ]
    }

    fn plot(&self, _seen: &Seen, _now: &Choices) -> Option<Plot> {
        // A point for each pixel is enough.
        let every = self.out.len() / 400 + 1;
        let curve = |i: usize, colour: Color32| {
            let points = self.out.iter().step_by(every).map(|at| [at[0], at[i]]);
            (points.collect(), colour)
        };
        Some(Plot {
            title: "LIGHT THAT COMES OUT, OVER TIME",
            curves: vec![curve(2, KNOWN), curve(1, MEASURED)],
            range: None,
        })
    }
}

/// Matter with atoms whose pump the user turns, and the colours of its light.
struct Pumped {
    atoms: Atoms,
    index: f32,
    /// Which matter it is.
    number: usize,
    spectrum: Spectrum,
}

impl Pumped {
    fn matter(atoms: Atoms, index: f32) -> Matter {
        Rich {
            atoms: Some(atoms),
            ..Rich::glass(index)
        }
        .into()
    }

    /// Lift each atom `pump` times in the time that it stays in level 2.
    fn tune(&mut self, field: &mut Field<D2>, pump: f32) -> Result<()> {
        let Field::Light(light) = field else {
            return Ok(());
        };
        self.atoms.pump = pump / self.atoms.stays[1];
        let mut matter = light.settings().matter.clone();
        matter[self.number] = Self::matter(self.atoms, self.index);
        light.set_matter(matter)?;
        Ok(())
    }

    fn colour(&self) -> String {
        self.spectrum
            .strongest()
            .map_or("-".to_owned(), |[at, _]| format!("{:.3} µm", 1.0 / at))
    }

    /// The colours of the light, and what weak light would be like that these atoms send.
    fn plot(&self) -> Plot {
        let strengths: Vec<f32> = self.spectrum.lines.iter().map(|line| line[1]).collect();
        let lines = self.spectrum.lines.iter().zip(normalised(&strengths));
        let measured: Vec<[f32; 2]> = lines.map(|(line, strength)| [line[0], strength]).collect();
        let wide = self.atoms.width / TAU as f32;
        let own = self.spectrum.lines.iter().map(|line| {
            let off = 2.0 * (line[0] - self.atoms.frequency) / wide;
            [line[0], 1.0 / (1.0 + off * off).sqrt()]
        });
        Plot {
            title: "HOW STRONG EACH FREQUENCY IS",
            curves: vec![(own.collect(), KNOWN), (measured, MEASURED)],
            range: Some([0.0, 1.05]),
        }
    }
}

/// How a laser without mirrors looks.
fn glowing(looks: Vec<Look>, colour: [f32; 3]) -> Style {
    Style {
        looks,
        colours: vec![Colour {
            frequency: 1.0,
            colour,
            strong: 1.0,
        }],
        crests: 0.8,
        slowed: 200.0,
        ..style()
    }
}

/// The size of the picture of the disc.
pub const DISC: [f32; 2] = [20.0, 11.25];

/// How many waves go around in the disc, its index, and where its middle is.
const AROUND: u32 = 26;
const DISC_INDEX: f32 = 2.0;
const DISC_AT: Vec2 = Vec2::new(9.0, 6.4);

/// A disc of glass with atoms, in which light runs around, next to a strip that leads some of it away.
struct Disc {
    pumped: Pumped,
    map: Map<D2>,
    radius: f32,
}

pub fn disc(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(DISC, now.cells);
    let radius = (known::gallery(DISC_INDEX.into(), AROUND) / TAU) as f32;
    let apart = now.knobs[1];
    let strip = DISC_AT.y - radius - apart;
    let wide = 0.26;
    map.fill(
        1,
        &Shape::Block {
            lower: Vec2::new(0.0, strip - wide),
            upper: Vec2::new(DISC[0], strip),
        },
    );
    map.fill(
        2,
        &Shape::Ball {
            centre: DISC_AT,
            radius,
        },
    );
    let atoms = Atoms {
        frequency: 1.0,
        width: 0.12,
        strength: 0.004,
        energy: 3.0,
        density: 1e5,
        pump: 0.0,
        stays: [5.0, 400.0, 5.0],
        two: false,
        seed: now.seed,
    };
    let matter = vec![
        Matter::empty(),
        Matter::glass(DISC_INDEX),
        Pumped::matter(atoms, DISC_INDEX),
    ];
    let mut settings = MaxwellSettings::new(matter, map.spacing());
    settings.time_step = 0.9 * settings.longest_time_step(map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_tones(gpu, &[1.0], 10.0)?;
    light.set_average(gpu, Some(8.0));
    let gates = [1.5, DISC[0] - 1.5].map(|x| Gate {
        at: Vec2::new(x, strip - 0.5 * wide),
        axis: 0,
        width: 2.4,
    });
    let samples = (8.0 / light.settings().time_step) as u32;
    light.set_meters(gpu, &gates, samples);
    light.set_antennas(gpu, &[DISC_AT + Vec2::new(0.0, 0.93 * radius)], 2, EAR);
    let tones = 2 * map.cells().len();
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Disc {
                pumped: Pumped {
                    atoms,
                    index: DISC_INDEX,
                    number: 2,
                    spectrum: Spectrum::new([0.95, 1.05]),
                },
                map,
                radius,
            }),
            style: glowing(vec![AIR, STRIP, PUMPED, METAL], [1.0, 0.24, 0.02]),
            reads: Reads {
                gates: [samples, 2],
                ears: [EAR, 1],
                tones,
                ..Reads::default()
            },
        },
    ))
}

impl Disc {
    /// How many waves go around, and which part of the light goes against the clock.
    fn waves(&self, seen: &Seen) -> Option<(u32, f64)> {
        const PLACES: u32 = 256;
        let count = self.map.cells().len();
        let round: Option<Vec<[f64; 2]>> = (0..PLACES)
            .map(|i| {
                let angle = TAU * f64::from(i) / f64::from(PLACES);
                let (sin, cos) = libm::sincos(angle);
                let away = Vec2::new(cos as f32, sin as f32) * 0.93 * self.radius;
                let i = self.map.index(self.map.cell_at(DISC_AT + away)?);
                let [re, im] = [seen.tones.get(i)?, seen.tones.get(count + i)?];
                Some([f64::from(*re), f64::from(*im)])
            })
            .collect();
        let round = round?;
        let power = |waves: f64| {
            let sums = round
                .iter()
                .enumerate()
                .fold([0.0; 2], |sums, (i, [re, im])| {
                    let (sin, cos) = libm::sincos(TAU * waves * i as f64 / f64::from(PLACES));
                    [sums[0] + re * cos + im * sin, sums[1] + im * cos - re * sin]
                });
            sums[0] * sums[0] + sums[1] * sums[1]
        };
        let all = (10..50).map(|n| (n, [power(f64::from(n)), power(-f64::from(n))]));
        let (n, [with, against]) =
            all.max_by(|(_, a), (_, b)| (a[0] + a[1]).total_cmp(&(b[0] + b[1])))?;
        // The phase of a wave falls on its way.
        (with + against > 0.0).then_some((n, with / (with + against)))
    }
}

impl Plan<D2> for Disc {
    fn tune(&mut self, _gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        self.pumped.tune(field, now.knobs[0])
    }

    fn before(
        &mut self,
        _gpu: &GpuContext,
        _field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        self.pumped.spectrum.follow(|| seen.heard.of(0));
        Ok(false)
    }

    fn facts(&self, _field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let [left, right] = [-1.0, 1.0]
            .into_iter()
            .enumerate()
            .map(|(gate, way)| way * steady(&seen.flows.of(gate)))
            .collect::<Vec<f32>>()[..]
        else {
            return vec![];
        };
        let waves = self.waves(seen);
        vec![
            Fact::known(
                "Waves around the disc",
                waves.map_or("-".to_owned(), |(n, _)| n.to_string()),
                AROUND.to_string(),
            ),
            Fact::known("Wave of the light", self.pumped.colour(), "1.000 µm"),
            Fact::new(
                "Runs against the clock",
                waves.map_or("-".to_owned(), |(_, part)| percent(part as f32)),
            ),
            Fact::new("Leaves to the left", format!("{left:.4}")),
            Fact::new("Leaves to the right", format!("{right:.4}")),
        ]
    }

    fn plot(&self, _seen: &Seen, _now: &Choices) -> Option<Plot> {
        Some(self.pumped.plot())
    }
}

/// The size of the picture of the powder.
pub const POWDER: [f32; 2] = [20.0, 11.25];

/// Grains of glass in a drop with atoms. Light is thrown around in it for so long that it needs no
/// mirrors.
struct Powder {
    pumped: Pumped,
    grains: usize,
}

pub fn powder(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(POWDER, now.cells);
    let centre = Vec2::new(0.43 * POWDER[0], 0.5 * POWDER[1]);
    let drop = 4.6;
    map.fill(
        2,
        &Shape::Ball {
            centre,
            radius: drop,
        },
    );
    // Grains at random places that don't touch each other.
    let mut grains: Vec<(Vec2, f32)> = vec![];
    let mut covered = 0.0;
    for i in 0..60_000 {
        if covered > f64::from(now.knobs[1]) {
            break;
        }
        let [a, b] = random_at([now.seed, 0x7077_6472], [i, 0]).map(fraction);
        let [c, _] = random_at([now.seed, 0x7077_6472], [i, 1]).map(fraction);
        let place = (Vec2::new(a, b) * 2.0 - 1.0) * drop;
        let radius = 0.14 + 0.16 * c;
        let far = |(at, other): &(Vec2, f32)| (*at - place).length() > other + radius + 0.04;
        if place.length() < drop - radius && grains.iter().all(far) {
            covered += f64::from(radius * radius / (drop * drop));
            grains.push((place, radius));
        }
    }
    for (place, radius) in &grains {
        map.fill(
            1,
            &Shape::Ball {
                centre: centre + *place,
                radius: *radius,
            },
        );
    }
    let atoms = Atoms {
        frequency: 1.0,
        width: 0.5,
        strength: 0.02,
        energy: 12.0,
        density: 1e4,
        pump: 0.0,
        stays: [3.0, 200.0, 3.0],
        two: false,
        seed: now.seed,
    };
    let index = 1.3;
    let matter = vec![
        Matter::empty(),
        Matter::glass(2.6),
        Pumped::matter(atoms, index),
    ];
    let mut settings = MaxwellSettings::new(matter, map.spacing());
    settings.time_step = 0.9 * settings.longest_time_step(map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_tones(gpu, &[1.0], 4.0)?;
    light.set_average(gpu, Some(8.0));
    let ear = centre + Vec2::new(drop + 1.5, 0.7);
    light.set_antennas(gpu, &[ear], 2, EAR);
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Powder {
                pumped: Pumped {
                    atoms,
                    index,
                    number: 2,
                    spectrum: Spectrum::new([0.88, 1.12]),
                },
                grains: grains.len(),
            }),
            style: glowing(
                vec![
                    AIR,
                    Look {
                        colour: [0.25, 0.32, 0.42],
                        cover: 0.35,
                    },
                    PUMPED,
                    METAL,
                ],
                [1.0, 0.07, 0.06],
            ),
            reads: Reads {
                ears: [EAR, 1],
                ..Reads::default()
            },
        },
    ))
}

/// A number from 0 to 1.
pub fn fraction(bits: u32) -> f32 {
    (bits >> 8) as f32 / 16_777_216.0
}

impl Plan<D2> for Powder {
    fn tune(&mut self, _gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        self.pumped.tune(field, now.knobs[0])
    }

    fn before(
        &mut self,
        _gpu: &GpuContext,
        _field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        self.pumped.spectrum.follow(|| seen.heard.of(0));
        Ok(false)
    }

    fn facts(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let atoms = self.pumped.atoms.width / TAU as f32;
        vec![
            Fact::new("Grains", self.grains.to_string()),
            Fact::new("Strongest wave", self.pumped.colour()),
            Fact::new("The atoms' colours", percent(atoms)),
            Fact::new("Colours of that wave", narrow(&self.pumped.spectrum)),
        ]
    }

    fn plot(&self, _seen: &Seen, _now: &Choices) -> Option<Plot> {
        Some(self.pumped.plot())
    }
}

/// How far the rods of the crystal are apart, in micrometres, so that its gap has room for light with a
/// wave of 1.
const ROW: f32 = 0.386;

/// The size of the picture of the crystal.
pub const GAP: [f32; 2] = [32.0 * ROW, 18.0 * ROW];

/// A place without a rod in a crystal that light can't go through, filled with atoms, and a path
/// that leads away from it.
struct Gap(Pumped);

pub fn gap(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(GAP, now.cells);
    let (column, row) = (11, 8);
    let walls = now.knobs[1] as i32;
    let at = |x: i32, y: i32| Vec2::new(x as f32 + 0.5, y as f32 + 0.5) * ROW;
    for x in 4..25 {
        for y in 1..16 {
            let empty = y == row && (x == column || x > column + walls);
            if !empty {
                map.fill(
                    1,
                    &Shape::Ball {
                        centre: at(x, y),
                        radius: 0.18 * ROW,
                    },
                );
            }
        }
    }
    map.fill(
        2,
        &Shape::Ball {
            centre: at(column, row),
            radius: 0.4 * ROW,
        },
    );
    let atoms = Atoms {
        frequency: 1.0,
        width: 0.3,
        strength: 0.012,
        energy: 40.0,
        density: 1e5,
        pump: 0.0,
        stays: [2.0, 100.0, 2.0],
        two: false,
        seed: now.seed,
    };
    let matter = vec![
        Matter::empty(),
        Matter::glass(3.4),
        Pumped::matter(atoms, 1.0),
    ];
    let mut settings = MaxwellSettings::new(matter, map.spacing());
    settings.time_step = 0.9 * settings.longest_time_step(map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_tones(gpu, &[1.0], 4.0)?;
    light.set_average(gpu, Some(8.0));
    let gate = Gate {
        at: Vec2::new(26.0 * ROW, at(0, row).y),
        axis: 0,
        width: 8.0 * ROW,
    };
    let samples = (8.0 / light.settings().time_step) as u32;
    light.set_meters(gpu, &[gate], samples);
    light.set_antennas(gpu, &[at(column, row)], 2, EAR);
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Gap(Pumped {
                atoms,
                index: 1.0,
                number: 2,
                spectrum: Spectrum::new([0.9, 1.1]),
            })),
            style: glowing(vec![AIR, LAYER, PUMPED, METAL], [0.10, 0.55, 1.0]),
            reads: Reads {
                gates: [samples, 1],
                ears: [EAR, 1],
                ..Reads::default()
            },
        },
    ))
}

impl Plan<D2> for Gap {
    fn tune(&mut self, _gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        self.0.tune(field, now.knobs[0])
    }

    fn before(
        &mut self,
        _gpu: &GpuContext,
        _field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        self.0.spectrum.follow(|| seen.heard.of(0));
        Ok(false)
    }

    fn facts(&self, _field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Fact> {
        vec![
            Fact::new(
                "Light that comes out",
                format!("{:.4}", steady(&seen.flows.of(0))),
            ),
            Fact::new("Wave of the light", self.0.colour()),
            Fact::new("Rods apart", micrometres(ROW)),
            Fact::new("Colours of the light", narrow(&self.0.spectrum)),
        ]
    }

    fn plot(&self, _seen: &Seen, _now: &Choices) -> Option<Plot> {
        Some(self.0.plot())
    }
}

/// The size of the picture of the ring.
pub const RING: [f32; 2] = [20.0, 11.25];

/// The ring of glass: its middle, the radius of its middle line, how wide it is, and its index.
const RING_AT: Vec2 = Vec2::new(8.4, 6.15);
const RING_RADIUS: f32 = 4.0;
const RING_WIDE: f32 = 0.3;
const RING_INDEX: f32 = 2.0;

/// A ring of glass with atoms that give many colours, and in one place others that take light until
/// there is too much of it. So light does best if it comes all at once: all colours agree to be in step
/// in one place, which goes around.
struct Pulses {
    pumped: Pumped,
    /// The light that came out last, bright or dark, over time.
    out: Vec<[f32; 2]>,
}

/// How many radians a wave turns for each unit of length in a long strip of glass, for light that turns
/// by `swing` in a unit of time. The electric field points out of the plane.
fn in_strip(index: f64, wide: f64, swing: f64) -> f64 {
    let [mut low, mut high] = [swing, index * swing];
    for _ in 0..60 {
        let wave = 0.5 * (low + high);
        let across = libm::sqrt(index * index * swing * swing - wave * wave);
        let fades = libm::sqrt(wave * wave - swing * swing);
        // The faster a wave fades outside, the more it bends inside.
        if across * libm::tan(0.5 * across * wide) > fades && across * wide < PI {
            low = wave;
        } else {
            high = wave;
        }
    }
    0.5 * (low + high)
}

/// How long a pulse needs to go around the ring once.
fn around_ring() -> f64 {
    let wave = |swing: f64| in_strip(RING_INDEX.into(), RING_WIDE.into(), swing);
    let step = 0.01;
    let slow = (wave(TAU + step) - wave(TAU - step)) / (2.0 * step);
    slow * TAU * f64::from(RING_RADIUS)
}

pub fn pulses(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(RING, now.cells);
    let ball = |radius: f32| Shape::Ball {
        centre: RING_AT,
        radius,
    };
    let around = |shape: Shape<D2>| {
        Shape::All(vec![
            shape,
            ball(RING_RADIUS + 0.5 * RING_WIDE),
            Shape::Not(Box::new(ball(RING_RADIUS - 0.5 * RING_WIDE))),
        ])
    };
    map.fill(2, &around(ball(2.0 * RING_RADIUS)));
    let half = 0.5 * now.knobs[2];
    let top = RING_AT + Vec2::new(0.0, RING_RADIUS);
    map.fill(
        3,
        &around(Shape::Block {
            lower: top - Vec2::new(half, 1.0),
            upper: top + Vec2::new(half, 1.0),
        }),
    );
    let strip = RING_AT.y - RING_RADIUS - 0.5 * RING_WIDE - 0.22;
    map.fill(
        1,
        &Shape::Block {
            lower: Vec2::new(0.0, strip - RING_WIDE),
            upper: Vec2::new(RING[0], strip),
        },
    );
    let atoms = Atoms {
        frequency: 1.0,
        width: 1.2,
        strength: 0.0126,
        energy: 12.0,
        density: 1e4,
        pump: 0.0,
        stays: [3.0, 200.0, 3.0],
        two: false,
        seed: now.seed,
    };
    let absorber = Atoms {
        strength: 0.03 * now.knobs[1],
        energy: 20.0,
        density: f32::INFINITY,
        stays: [1.0, 4.0, 1.0],
        two: true,
        ..atoms
    };
    let matter = vec![
        Matter::empty(),
        Matter::glass(RING_INDEX),
        Pumped::matter(atoms, RING_INDEX),
        Pumped::matter(absorber, RING_INDEX),
    ];
    let mut settings = MaxwellSettings::new(matter, map.spacing());
    settings.time_step = 0.9 * settings.longest_time_step(map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_tones(gpu, &[1.0], 1.5)?;
    light.set_average(gpu, Some(1.5));
    let ear = Vec2::new(RING[0] - 1.5, strip - 0.5 * RING_WIDE);
    light.set_antennas(gpu, &[ear], 2, EAR);
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Pulses {
                pumped: Pumped {
                    atoms,
                    index: RING_INDEX,
                    number: 2,
                    spectrum: Spectrum::new([0.85, 1.15]),
                },
                out: vec![],
            }),
            style: Style {
                crests: 0.4,
                ..glowing(vec![AIR, STRIP, PUMPED, ABSORBER, METAL], [0.35, 1.0, 0.12])
            },
            reads: Reads {
                ears: [EAR, 1],
                ..Reads::default()
            },
        },
    ))
}

impl Plan<D2> for Pulses {
    fn tune(&mut self, _gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        self.pumped.tune(field, now.knobs[0])
    }

    fn before(
        &mut self,
        _gpu: &GpuContext,
        _field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        let heard = seen.heard.of(0);
        // The highest value in each turn of the light.
        let every = (1.0 / seen.heard.step_time()).max(1.0) as usize;
        let bright = heard.chunks(every).map(|some| {
            let most = some.iter().map(|at| at[1] * at[1]).fold(0.0, f32::max);
            [some[0][0], most]
        });
        self.out = bright.collect();
        self.pumped.spectrum.follow(|| heard);
        Ok(false)
    }

    fn facts(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let bright: Vec<f32> = self.out.iter().map(|at| at[1]).collect();
        let step = match self.out[..] {
            [first, second, ..] => second[0] - first[0],
            _ => 0.0,
        };
        let peaks = peaks(&bright, 0.5);
        let apart = match (peaks.first(), peaks.last()) {
            (Some(first), Some(last)) if peaks.len() > 1 => {
                femtoseconds((last - first) * step / (peaks.len() - 1) as f32)
            }
            _ => "-".to_owned(),
        };
        let long = width(&bright).map_or("-".to_owned(), |wide| femtoseconds(wide * step));
        vec![
            Fact::known(
                "From tick to tick",
                apart,
                femtoseconds(around_ring() as f32),
            ),
            Fact::new("Length of a pulse", long),
            Fact::new("Wave of the light", self.pumped.colour()),
        ]
    }

    fn plot(&self, _seen: &Seen, _now: &Choices) -> Option<Plot> {
        Some(Plot {
            title: "LIGHT THAT COMES OUT, OVER TIME",
            curves: vec![(self.out.clone(), MEASURED)],
            range: None,
        })
    }
}
