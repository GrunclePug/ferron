//! Scenes with matter that isn't the same in all directions, or that light goes through backwards.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, TAU};

use anyhow::Result;
use egui::Color32;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{D2, D3};
use ferron_fields::{
    Beam, Cloak, Envelope, Grain, Map, Matter, Maxwell, MaxwellSettings, MaxwellSource,
    Polarisation, Pole, Rich, Shape, Signal, Stencil, known,
};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_view::fields::{Look, Scale};

use super::bends::tone_at;
use super::grid::{AIR, Field, GLASS, Grid, METAL, Plan, Reads, Seen, Start, Style};
use super::light::{retune, room, style};
use super::measure::tone;
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Stage, Tool};

/// The size of the picture with the cloak, in centimetres.
pub const CLOAK: [f32; 2] = [48.0, 27.0];

/// Radio waves of 8.6 GHz, as for the first cloak that was built, and the radii of the thing that
/// hides and of the shell around it.
const RADIO: f32 = 3.5;
const HIDDEN: f32 = 2.8;
const SHELL: f32 = 6.3;

/// Where it is, and how far from its middle the light that it scatters is measured.
const HIDES: Vec2 = Vec2::new(19.0, 13.5);
const RING: f32 = 8.4;

/// Places on that ring.
const PLACES: usize = 180;

/// How long light takes to settle.
const SETTLES: f64 = 260.0;

/// A shell in which light goes around a metal rod.
struct Hidden {
    map: Map<D2>,
    signal: Signal,
    /// How strong the light on the ring is without the rod, as complex numbers for both parts.
    alone: Vec<[[f64; 2]; 2]>,
    cloaked: bool,
}

/// Even waves from the left.
fn waves(signal: Signal, [_, high]: [f32; 2]) -> MaxwellSource<D2> {
    MaxwellSource::Beam {
        beam: Beam {
            at: Vec2::new(1.8, 0.5 * high),
            towards: Vec2::X,
            width: f32::INFINITY,
            focus: None,
            amplitude: 1.0,
            signal,
        },
        electric: Vec3::Y,
    }
}

impl Hidden {
    /// Both parts of the electric field on the ring.
    fn ring(map: &Map<D2>, tones: &[f32]) -> Option<Vec<[[f64; 2]; 2]>> {
        let each = (0..PLACES).map(|i| {
            let way = Vec2::from_angle((i as f64 / PLACES as f64 * TAU) as f32);
            let at = HIDES + RING * way;
            let part = |part: usize| {
                let [size, turn] = tone_at(map, tones, part, at)?;
                Some([size * libm::cos(turn), size * libm::sin(turn)])
            };
            Some([part(0)?, part(1)?])
        });
        each.collect()
    }

    /// The width of a line in the waves on which as much light falls as it throws aside, in waves.
    fn shadow(&self, tones: &[f32]) -> Option<f64> {
        let now = Self::ring(&self.map, tones)?;
        let square = |[re, im]: [f64; 2]| re * re + im * im;
        let (mut thrown, mut bright) = (0.0, 0.0);
        for (now, alone) in now.iter().zip(&self.alone) {
            for part in 0..2 {
                let [a, b] = [now[part], alone[part]];
                thrown += square([a[0] - b[0], a[1] - b[1]]);
                bright += square(b);
            }
        }
        Some(TAU * f64::from(RING) * thrown / bright / f64::from(RADIO))
    }
}

pub fn cloak(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let looks = 0.5 * now.knobs[1];
    let cloaked = now.pick == 0;
    let mut map = room(CLOAK, now.cells);
    let mut matter = vec![Matter::empty(), Matter::Metal];
    if cloaked {
        Cloak::<D2> {
            centre: HIDES,
            inner: HIDDEN,
            outer: SHELL,
            looks,
            frequency: 1.0 / RADIO,
            layers: 60,
        }
        .put(&mut map, &mut matter);
    }
    map.fill(
        1,
        &Shape::Ball {
            centre: HIDES,
            radius: HIDDEN,
        },
    );
    let signal = Signal {
        envelope: Envelope::Steady { rise: 4.0 * RADIO },
        ..Signal::tone(1.0 / RADIO)
    };
    let set_up = |matter: Vec<Matter>, map: Map<D2>| -> Result<Maxwell<D2>> {
        let mut settings = MaxwellSettings::new(matter, map.spacing());
        settings.polarisation = Polarisation::Within;
        let mut light = Maxwell::new(gpu, settings, map)?;
        light.set_sources(gpu, &[waves(signal, CLOAK)]);
        light.set_tones(gpu, &[1.0 / RADIO], 8.0 * RADIO)?;
        Ok(light)
    };
    // The same waves without anything in their way, to know what is added.
    let mut empty = set_up(vec![Matter::empty()], Map::new(map.size(), map.spacing()))?;
    let steps = (SETTLES as f32 / empty.settings().time_step) as u32;
    for _ in 0..steps.div_ceil(128) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        empty.encode(gpu, &mut encoder, 128);
        gpu.queue.submit(Some(encoder.finish()));
    }
    let tones = 4 * map.cells().len();
    let alone = Hidden::ring(&map, &read_buffer(gpu, empty.tones(), tones)?);
    let mut looks = vec![AIR, METAL];
    looks.resize(
        matter.len(),
        Look {
            colour: [0.55, 0.5, 0.28],
            cover: 0.1,
        },
    );
    let light = set_up(matter, map.clone())?;
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Hidden {
                map,
                signal,
                alone: alone.unwrap_or_default(),
                cloaked,
            }),
            style: Style {
                scale: Scale::Swing(1.3),
                looks,
                push: 3.0,
                brush: 0.8,
                ..style()
            },
            reads: Reads {
                tones,
                ..Reads::default()
            },
        },
    ))
}

impl Plan<D2> for Hidden {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let time = field.time();
        if let Field::Light(light) = field {
            retune(&mut self.signal, now.knobs[0] / RADIO, time);
            light.set_sources(gpu, &[waves(self.signal, CLOAK)]);
        }
        Ok(())
    }

    fn facts(&self, field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let waves = |shadow: f64| format!("{:.1} cm", shadow * f64::from(RADIO));
        // The light without the rod was measured at the frequency of the shell.
        let own = now.knobs[0] == 1.0;
        let there = field.time() > SETTLES && own;
        let shadow = self.shadow(&seen.tones).filter(|_| there);
        let looks = if self.cloaked {
            0.5 * now.knobs[1]
        } else {
            HIDDEN
        };
        let known = known::metal_rod(f64::from(looks / RADIO))[1];
        let bare = known::metal_rod(f64::from(HIDDEN / RADIO))[1];
        let measured = shadow.map_or("-".to_owned(), waves);
        let mut facts = vec![
            if own {
                Fact::known("Throws aside as much as", measured, waves(known))
            } else {
                Fact::new("Throws aside as much as", measured)
            },
            Fact::new("Bare metal does", waves(bare)),
        ];
        if self.cloaked {
            facts.push(Fact::new(
                "Less than bare metal",
                shadow.map_or("-".to_owned(), |shadow| format!("{:.1} ×", bare / shadow)),
            ));
        }
        facts
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let label = |at: Vec2, text: &str| Mark::Label((HIDES + at).extend(0.0), text.to_owned());
        let mut marks = vec![label(Vec2::new(-1.3, 0.0), "Metal")];
        if self.cloaked {
            marks.push(label(Vec2::new(-1.4, 0.5 * (HIDDEN + SHELL)), "Cloak"));
        }
        marks
    }
}

/// The size of the picture with the lens, in centimetres.
pub const LENS: [f32; 2] = [32.0, 18.0];

/// The wave, and the two faces of the slab and its ends.
const LENS_WAVE: f32 = 1.6;
const FACES: [f32; 2] = [9.0, 15.0];
const ENDS: [f32; 2] = [1.6, 16.4];

/// A row of antennas behind it.
const LISTEN: f32 = 24.0;
const LISTENERS: u32 = 56;

/// A slab that light goes through backwards, so that it makes a picture without being round.
struct Backwards {
    at: Vec2,
    moved: bool,
    signal: Signal,
    negative: bool,
    samples: u32,
    /// Where the light behind the slab seems to come from.
    seems: Option<Vec2>,
    pictures: u32,
}

pub fn lens(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut map = room(LENS, now.cells);
    map.fill(
        1,
        &Shape::Block {
            lower: Vec2::new(FACES[0], ENDS[0]),
            upper: Vec2::new(FACES[1], ENDS[1]),
        },
    );
    let negative = now.pick == 0;
    let frequency = 1.0 / LENS_WAVE;
    let slab = if negative {
        let charges = || {
            vec![Pole::Drude {
                plasma: frequency * 2.0_f32.sqrt(),
                friction: now.knobs[1] / 100.0 * TAU as f32 * frequency / 2.0,
            }]
        };
        Rich {
            poles: charges(),
            magnetic: charges(),
            ..Rich::glass(1.0)
        }
        .into()
    } else {
        Matter::glass(1.5)
    };
    let mut settings =
        MaxwellSettings::new(vec![Matter::empty(), slab, Matter::Metal], map.spacing());
    // The slopes of the field turn around at the slab, so nothing may reach across.
    settings.stencil = Stencil::Simple;
    let mut light = Maxwell::new(gpu, settings, map)?;
    let samples = (4.0 * LENS_WAVE / light.settings().time_step) as u32;
    let row: Vec<Vec2> = (0..LISTENERS)
        .map(|i| {
            let part = (i as f32 + 0.5) / LISTENERS as f32;
            Vec2::new(LISTEN, 1.5 + part * (LENS[1] - 3.0))
        })
        .collect();
    light.set_antennas(gpu, &row, 2, samples);
    light.set_average(gpu, Some(8.0 * LENS_WAVE));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Backwards {
                at: Vec2::new(5.0, 9.0),
                moved: true,
                signal: Signal {
                    envelope: Envelope::Steady {
                        rise: 6.0 * LENS_WAVE,
                    },
                    ..Signal::tone(frequency)
                },
                negative,
                samples,
                seems: None,
                pictures: 0,
            }),
            style: Style {
                scale: Scale::Swing(0.55),
                strong: 0.8,
                looks: vec![
                    AIR,
                    Look {
                        cover: 0.06,
                        ..GLASS
                    },
                    METAL,
                ],
                draws: 2,
                ..style()
            },
            reads: Reads {
                ears: [samples, LISTENERS],
                ..Reads::default()
            },
        },
    ))
}

impl Backwards {
    /// The place from which waves would arrive as they do at the row: the one for which all of them
    /// fit together best.
    fn seems(&self, seen: &Seen) -> Option<Vec2> {
        let frequency = f64::from(self.signal.frequency);
        let heard: Vec<(Vec2, [f64; 2])> = (0..LISTENERS)
            .map(|i| {
                let [size, turns] = tone(&seen.heard.of(i as usize), frequency).map(f64::from);
                let part = (i as f32 + 0.5) / LISTENERS as f32;
                let place = Vec2::new(LISTEN, 1.5 + part * (LENS[1] - 3.0));
                let (sin, cos) = libm::sincos(TAU * turns);
                (place, [size * cos, size * sin])
            })
            .collect();
        let fits = |at: Vec2| {
            let (mut sum, mut all) = ([0.0; 2], 0.0);
            for (place, [re, im]) in &heard {
                let far = f64::from((*place - at).length());
                // Behind by the way, so it is turned back by that.
                let (sin, cos) = libm::sincos(TAU * frequency * far);
                let weight = 1.0 / far.sqrt();
                sum[0] += weight * (re * cos - im * sin);
                sum[1] += weight * (re * sin + im * cos);
                all += weight * weight;
            }
            (sum[0] * sum[0] + sum[1] * sum[1]) / all
        };
        // Everywhere behind the first face, and then closer and closer to the best place.
        let mut best = (0.0, Vec2::new(0.5 * (FACES[1] + LISTEN), 0.5 * LENS[1]));
        let mut half = Vec2::new(0.5 * (LISTEN - FACES[0]), 0.4 * LENS[1]);
        for _ in 0..7 {
            let middle = best.1;
            for i in -8..=8 {
                for j in -8..=8 {
                    let at = middle + half * Vec2::new(i as f32, j as f32) / 8.0;
                    let fits = fits(at);
                    if at.x < LISTEN - 1.0 && fits > best.0 {
                        best = (fits, at);
                    }
                }
            }
            half *= 0.35;
        }
        (best.0 > 0.0).then_some(best.1)
    }

    /// Where the picture should be.
    fn picture(&self) -> Vec2 {
        Vec2::new(self.at.x + 2.0 * (FACES[1] - FACES[0]), self.at.y)
    }
}

impl Plan<D2> for Backwards {
    fn tune(&mut self, _gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        retune(&mut self.signal, now.knobs[0] / LENS_WAVE, field.time());
        self.moved = true;
        Ok(())
    }

    fn before(
        &mut self,
        gpu: &GpuContext,
        field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        if let (Field::Light(light), true) = (field, self.moved) {
            light.set_sources(
                gpu,
                &[MaxwellSource::Dipole {
                    at: self.at,
                    towards: Vec3::Z,
                    moment: 1.0,
                    signal: self.signal,
                }],
            );
            self.moved = false;
        }
        self.pictures += 1;
        if self.pictures % 8 == 1 && seen.heard.of(0).len() == self.samples as usize {
            self.seems = self.seems(seen);
        }
        Ok(false)
    }

    fn touch(&mut self, at: Vec2, tool: Tool) -> bool {
        if tool != Tool::Push {
            return false;
        }
        let [low, high] = [Vec2::new(1.5, 3.0), Vec2::new(FACES[0] - 0.6, 15.0)];
        self.at = at.clamp(low, high);
        self.moved = true;
        true
    }

    fn facts(&self, _field: &Field<D2>, _seen: &Seen, now: &Choices) -> Vec<Fact> {
        let far = |x: f32| format!("{x:.1} cm");
        let behind = self.seems.map(|at| at.x - FACES[1]);
        let seems = behind.map_or("-".to_owned(), |behind| far(behind.abs()));
        let known = self.picture().x - FACES[1];
        vec![
            Fact::new("Source before the slab", far(FACES[0] - self.at.x)),
            if self.negative && now.knobs[0] == 1.0 {
                Fact::known("Picture behind it", seems, far(known))
            } else if behind.is_some_and(|behind| behind < 0.0) {
                Fact::new("Seems to be before its back", seems)
            } else {
                Fact::new("Picture behind it", seems)
            },
        ]
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let ring = |at: Vec2, colour| {
            let points = (0..=32).map(|i| {
                let way = Vec2::from_angle((f64::from(i) / 32.0 * TAU) as f32);
                (at + 0.35 * way).extend(0.0)
            });
            Mark::Line(points.collect(), colour)
        };
        let label = |at: Vec2, text: &str| Mark::Label(at.extend(0.0), text.to_owned());
        let mut marks = vec![label(self.at, "Source")];
        if self.negative {
            marks.push(ring(self.picture(), KNOWN));
        }
        if let Some(at) = self.seems {
            marks.push(ring(at, MEASURED));
            marks.push(label(at, "Picture"));
        }
        marks
    }
}

/// The box with the crystal, in micrometres.
pub const SPLIT: [f32; 3] = [5.4, 5.4, 9.6];

/// Red light, and the indices of calomel (mercury chloride) for it: across its axis and along it.
const LASER_WAVE: f32 = 0.633;
const CALOMEL: [f64; 2] = [1.962, 2.609];

/// Where the crystal begins and ends.
const CALOMEL_FROM: f32 = 1.3;
const CALOMEL_TO: f32 = 8.4;

/// The colour of its edges.
const EDGES: Color32 = Color32::from_rgb(70, 110, 150);

/// What is left free around it. Edges that take light in can't do it in matter that is slanted
/// against them: some of the waves in it carry their energy backwards.
const ROOM: f32 = 0.5;

/// Where the light comes in, along x and also y. The beams part along the diagonal between them, so
/// that the part of the field that the picture shows is in both.
const RAY: f32 = 1.95;
const RAY_WIDE: f32 = 0.85;
const RAY_BENDS: f32 = 4.5;

/// A crystal that makes two beams out of one.
struct Split {
    map: Map<D3>,
    signal: Signal,
    angle: f64,
}

pub fn split(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let spacing = SPLIT[2] / now.cells as f32;
    let size = SPLIT.map(|long| (long / spacing).round() as u32);
    let mut map = Map::<D3>::new(size, spacing);
    map.fill(
        1,
        &Shape::Block {
            lower: Vec3::new(ROOM, ROOM, CALOMEL_FROM),
            upper: Vec3::new(SPLIT[0] - ROOM, SPLIT[1] - ROOM, CALOMEL_TO),
        },
    );
    let angle = f64::from(now.knobs[1]).to_radians();
    let [ordinary, other] = CALOMEL.map(|index| index * index);
    let (sin, cos) = libm::sincos(angle);
    let across = (sin * FRAC_1_SQRT_2) as f32;
    let grain = Grain::Along {
        first: Vec3::new(across, across, cos as f32),
        third: Vec3::new(1.0, -1.0, 0.0),
    };
    let crystal = Rich::tensor(
        grain,
        [other, ordinary, ordinary],
        [1.0; 3],
        f64::from(1.0 / LASER_WAVE),
    );
    let settings = MaxwellSettings::new(vec![Matter::empty(), crystal.into()], spacing);
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_average(gpu, Some(8.0 * LASER_WAVE));
    // The slice where the light has just left the crystal.
    let sheet = (size[0] * size[1]) as usize;
    let slice = ((CALOMEL_TO + 0.2) / spacing) as usize * sheet;
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Split {
                map,
                signal: Signal::tone(1.0 / LASER_WAVE),
                angle,
            }),
            style: Style {
                scale: Scale::Swing(0.6),
                strong: 0.6,
                density: 1.6,
                // Matter hides the light in it, so only the edges of the crystal are drawn.
                looks: vec![AIR, AIR],
                ..style()
            },
            reads: Reads {
                cells: slice..slice + sheet,
                ..Reads::default()
            },
        },
    ))
}

impl Split {
    /// The tangent of the angle between the beams: the one with its field in the plane of the axis
    /// doesn't go where its crests go.
    fn aside(&self) -> f64 {
        let [ordinary, other] = CALOMEL.map(|index| 1.0 / (index * index));
        let (sin, cos) = libm::sincos(self.angle);
        (ordinary - other) * sin * cos / (cos * cos * ordinary + sin * sin * other)
    }

    /// How far apart two beams are in the slice, along the diagonal.
    fn apart(&self, seen: &Seen) -> Option<f64> {
        let wide = self.map.size()[0] as usize;
        let mut row = vec![0.0; 2 * wide];
        for (i, bright) in seen.cells.iter().enumerate() {
            row[i % wide + i / wide] += f64::from(*bright);
        }
        let all: f64 = row.iter().sum();
        if all <= 0.0 {
            return None;
        }
        // The middles of the light on both sides of a line, again and again with that line half-way
        // between them.
        let mut middles = [0.0, 2.0 * wide as f64];
        for _ in 0..30 {
            let between = 0.5 * (middles[0] + middles[1]);
            let mut sums = [[0.0; 2]; 2];
            for (at, bright) in row.iter().enumerate() {
                let side = usize::from(at as f64 > between);
                sums[side][0] += bright;
                sums[side][1] += bright * at as f64;
            }
            middles = sums.map(|[all, sum]| sum / f64::max(all, 1e-30));
        }
        Some((middles[1] - middles[0]) * FRAC_1_SQRT_2 * f64::from(self.map.spacing()))
    }
}

impl Plan<D3> for Split {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D3>, now: &Choices) -> Result<()> {
        if let Field::Light(light) = field {
            let angle = now.knobs[0].to_radians() + FRAC_PI_4 as f32;
            light.set_sources(
                gpu,
                &[MaxwellSource::Beam {
                    beam: Beam {
                        at: Vec3::new(RAY, RAY, 0.55),
                        towards: Vec3::Z,
                        width: RAY_WIDE,
                        focus: Some(RAY_BENDS),
                        amplitude: 1.0,
                        signal: self.signal,
                    },
                    electric: Vec3::new(libm::cosf(angle), libm::sinf(angle), 0.0),
                }],
            );
        }
        Ok(())
    }

    fn facts(&self, field: &Field<D3>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let long = f64::from(CALOMEL_TO - CALOMEL_FROM);
        let known = libm::atan(self.aside()).to_degrees();
        let there = field.time() > 45.0 && (25.0..65.0).contains(&now.knobs[0]);
        let apart = self.apart(seen).filter(|_| there);
        let measured = apart.map(|apart| libm::atan(apart / long).to_degrees());
        vec![
            Fact::known(
                "Between the beams",
                measured.map_or("-".to_owned(), |angle| format!("{angle:.1}°")),
                format!("{known:.1}°"),
            ),
            Fact::new("Index across the axis", format!("{:.3}", CALOMEL[0])),
            Fact::new("Index along it", format!("{:.3}", CALOMEL[1])),
        ]
    }

    fn marks(&self, _field: &Field<D3>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let [low, high] = [ROOM, SPLIT[0] - ROOM];
        let corners = [
            [low, low],
            [high, low],
            [high, high],
            [low, high],
            [low, low],
        ];
        let face = |z: f32| corners.map(|[x, y]| Vec3::new(x, y, z)).to_vec();
        let edges = [CALOMEL_FROM, CALOMEL_TO].map(face);
        let along = (0..4).map(|i| edges.iter().map(|face| face[i]).collect());
        let mut lines: Vec<Vec<Vec3>> = along.collect();
        lines.extend(edges.clone());
        let mut marks: Vec<Mark> = lines
            .into_iter()
            .map(|line| Mark::Line(line, EDGES))
            .collect();
        // Where the beams should go.
        let aside = (self.aside() * FRAC_1_SQRT_2) as f32;
        for aside in [0.0, aside] {
            let far = CALOMEL_TO - CALOMEL_FROM;
            let start = Vec3::new(RAY, RAY, CALOMEL_FROM);
            let end = start + far * Vec3::new(aside, aside, 1.0);
            marks.push(Mark::Line(vec![start, end], KNOWN));
        }
        marks
    }
}
