//! Scenes with radio waves, in the plane and in space. Times are in nanoseconds.

use std::f64::consts::{PI, TAU};

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{D2, D3};
use ferron_fields::{
    Edge, Envelope, Map, Matter, Maxwell, MaxwellSettings, MaxwellSource, Shape, Signal,
};
use ferron_gpu::GpuContext;
use ferron_view::fields::Scale;

use super::grid::{AIR, Field, Grid, METAL, Plan, Reads, Seen, Start, Style};
use super::light::{Screen, retune, room, style};
use super::measure::{highest, tone};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage};

/// The speed of light in metres and in centimetres for each nanosecond.
const METRES: f32 = 0.299_792_46;
const CENTIMETRES: f32 = 29.979_246;

/// Settings for light with this speed, between metal things.
fn settings<D: ferron_core::Dim>(light: f32, spacing: f32) -> MaxwellSettings<D> {
    let mut settings = MaxwellSettings::new(vec![Matter::empty(), Matter::Metal], spacing);
    settings.light = light;
    settings.time_step /= light;
    settings
}

/// The size of the picture with the row of antennas, in centimetres.
pub const ARRAY_ROOM: [f32; 2] = [96.0, 54.0];

/// Waves of 10 GHz.
const ARRAY_WAVE: f32 = 0.1 * CENTIMETRES;

/// Many small antennas in front of a wall. Together they send a beam wherever they want.
struct Array {
    places: Vec<Vec2>,
    /// How far apart they are.
    apart: f32,
    wall: f32,
    screen: Screen,
}

pub fn array(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    const WALL: f32 = 6.0;
    let [_, count, apart, _] = now.knobs;
    let (count, apart) = (count as usize, apart * ARRAY_WAVE);
    let [_, high] = ARRAY_ROOM;
    let mut map = room(ARRAY_ROOM, now.cells);
    let long = 0.5 * (count as f32 * apart + ARRAY_WAVE);
    let middle = 0.5 * high;
    map.fill(
        1,
        &Shape::Block {
            lower: Vec2::new(WALL - 0.6, middle - long),
            upper: Vec2::new(WALL, middle + long),
        },
    );
    let places = (0..count)
        .map(|i| {
            let aside = (i as f32 - 0.5 * (count - 1) as f32) * apart;
            Vec2::new(WALL + 0.25 * ARRAY_WAVE, middle + aside)
        })
        .collect();
    let mut light = Maxwell::new(gpu, settings(CENTIMETRES, map.spacing()), map.clone())?;
    light.set_average(gpu, Some(8.0 * ARRAY_WAVE / CENTIMETRES));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            reads: Reads {
                cells: 0..map.cells().len(),
                ..Reads::default()
            },
            plan: Box::new(Array {
                places,
                apart,
                wall: WALL,
                screen: Screen::new(&map, 36.0, 7.0),
            }),
            style: Style {
                scale: Scale::Swing(0.7),
                push: 1.5,
                brush: 1.0,
                ..style()
            },
        },
    ))
}

impl Array {
    /// By how many turns each antenna is ahead of the one below it, to send a beam at an angle.
    fn turns(&self, angle: f32) -> f64 {
        -f64::from(self.apart / ARRAY_WAVE) * libm::sin(f64::from(angle).to_radians())
    }

    /// The angle to the place where the screen is brightest.
    fn angle(&self, bright: &[f32]) -> Option<f32> {
        let [row, _] = highest(bright)?;
        let aside = (row + 0.5) * self.screen.map.spacing() - 0.5 * ARRAY_ROOM[1];
        let ahead = self.screen.at - self.places[0].x;
        Some(libm::atanf(aside / ahead).to_degrees())
    }
}

impl Plan<D2> for Array {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let turns = self.turns(now.knobs[0]);
        let phase = |i: usize| {
            let phase = turns * i as f64;
            (phase - phase.floor()) as f32
        };
        let sources: Vec<_> = self
            .places
            .iter()
            .enumerate()
            .map(|(i, &at)| MaxwellSource::Dipole {
                at,
                towards: Vec3::Z,
                // Enough for a beam with a strength of 1.
                moment: CENTIMETRES * self.apart,
                signal: Signal {
                    phase: phase(i),
                    ..Signal::tone(CENTIMETRES / ARRAY_WAVE)
                },
            })
            .collect();
        if let Field::Light(light) = field {
            light.set_sources(gpu, &sources);
        }
        // Every antenna sends a round wave, and the wall seems to have one behind it that swings
        // the other way.
        let wave = f64::from(ARRAY_WAVE);
        let at = self.screen.at;
        self.screen.expect(|row| {
            let mut sum = [0.0; 2];
            for (i, place) in self.places.iter().enumerate() {
                for (x, sign) in [(place.x, 1.0), (2.0 * self.wall - place.x, -1.0)] {
                    let far = libm::hypot(f64::from(at - x), f64::from(row - place.y));
                    // The signal is a sine of its phase.
                    let (sin, cos) = libm::sincos(TAU * (turns * i as f64 - far / wave));
                    sum[0] += sign * cos / far.sqrt();
                    sum[1] += sign * sin / far.sqrt();
                }
            }
            sum[0] * sum[0] + sum[1] * sum[1]
        });
        Ok(())
    }

    fn facts(&self, _field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let show = |angle: Option<f32>| angle.map_or("-".to_owned(), |a| format!("{a:.1}°"));
        vec![
            Fact::new("Aimed at", format!("{:.1}°", now.knobs[0])),
            Fact::known(
                "Brightest at",
                show(self.angle(&self.screen.seen(&seen.cells))),
                show(self.angle(&self.screen.known)),
            ),
        ]
    }

    fn marks(&self, _field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Mark> {
        self.screen.marks(seen)
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        Some(self.screen.plot("STRENGTH ALONG THE LINE", seen))
    }
}

/// The size of the picture with the radar, in metres.
pub const RADAR_ROOM: [f32; 2] = [96.0, 54.0];

/// Waves of 2 m, as early warning radars have them.
const RADAR_WAVE: f32 = 2.0;
/// Time from one pulse to the next.
const AGAIN: f32 = 640.0;
/// How far the dish reaches from its axis, and its focus from the bottom.
const DISH: [f32; 2] = [8.0, 5.0];
const FOCUS: Vec2 = Vec2::new(10.0, 27.0);

/// A pulse that hits something and comes back.
struct Radar {
    signal: Signal,
    /// How far the front of the target is from the focus.
    distance: f32,
}

/// A shape without dents, from its corners in the order against the clock.
fn polygon(corners: &[[f32; 2]]) -> Shape<D2> {
    let ends = corners.iter().cycle().skip(1);
    let sides = corners.iter().zip(ends).map(|(from, to)| {
        let (from, to) = (Vec2::from(*from), Vec2::from(*to));
        Shape::Half {
            at: from,
            normal: -(to - from).perp(),
        }
    });
    Shape::All(sides.take(corners.len()).collect())
}

/// The same shape above and below y = 27, from corners around y = 0 with y above 0.
fn both_sides(corners: &[[f32; 2]]) -> [Shape<D2>; 2] {
    let middle = FOCUS.y;
    let above: Vec<_> = corners.iter().map(|[x, y]| [*x, middle + y]).collect();
    let below: Vec<_> = corners
        .iter()
        .rev()
        .map(|[x, y]| [*x, middle - y])
        .collect();
    [polygon(&above), polygon(&below)]
}

pub fn radar(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let front = now.knobs[0] + FOCUS.x;
    let [radius, focus] = DISH;
    let mut map = room(RADAR_ROOM, now.cells);
    let mut metal = vec![Shape::Dish {
        bottom: FOCUS - Vec2::X * focus,
        towards: Vec2::X,
        focus,
        radius,
        thickness: 0.6,
    }];
    let at = |[x, y]: [f32; 2]| Vec2::new(front + x, FOCUS.y + y);
    match now.pick {
        0 => {
            metal.push(Shape::Rod {
                from: at([1.6, 0.0]),
                to: at([22.0, 0.0]),
                radius: 1.6,
            });
            metal.push(Shape::Ball {
                centre: at([1.6, 0.0]),
                radius: 1.6,
            });
            for corners in [
                [[7.0, 0.0], [12.0, 0.0], [16.5, 12.0], [14.8, 12.0]],
                [[19.0, 0.0], [22.0, 0.0], [23.5, 4.5], [22.3, 4.5]],
            ] {
                metal.extend(both_sides(&corners.map(|[x, y]| [front + x, y])));
            }
        }
        1 => {
            let corners = [[0.0, 0.0], [6.5, 0.0], [12.0, 9.0], [10.5, 13.0]];
            metal.extend(both_sides(&corners.map(|[x, y]| [front + x, y])));
        }
        _ => metal.push(Shape::Block {
            lower: at([0.0, -8.0]),
            upper: at([0.6, 8.0]),
        }),
    }
    for shape in &metal {
        map.fill(1, shape);
    }
    let mut light = Maxwell::new(gpu, settings(METRES, map.spacing()), map)?;
    let mut signal = Signal::burst(METRES / RADAR_WAVE, 1.6);
    if let Envelope::Burst { again, .. } = &mut signal.envelope {
        *again = Some(AGAIN);
    }
    // A second dipole a quarter of a wave ahead does the opposite of the first one, and later by
    // the time that a wave takes to get there. So nothing goes ahead, and all into the dish.
    let quarter = 0.25 * RADAR_WAVE;
    let later = Signal {
        start: signal.start + quarter / METRES,
        phase: signal.phase + 0.5,
        ..signal
    };
    let dipole = |ahead, signal| MaxwellSource::Dipole {
        at: FOCUS + Vec2::X * ahead,
        towards: Vec3::Z,
        moment: 1.2 * METRES * RADAR_WAVE,
        signal,
    };
    light.set_sources(gpu, &[dipole(0.0, signal), dipole(quarter, later)]);
    let samples = (AGAIN / light.settings().time_step) as u32;
    light.set_antennas(gpu, &[FOCUS], 2, samples);
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            reads: Reads {
                ears: [samples, 1],
                ..Reads::default()
            },
            plan: Box::new(Radar {
                signal,
                distance: now.knobs[0],
            }),
            style: Style {
                scale: Scale::Swing(0.22),
                push: 1.0,
                brush: 0.8,
                ..style()
            },
        },
    ))
}

impl Radar {
    /// How strong the wave at the antenna is, by the distance of what sent it back. The pulse
    /// itself is left out.
    fn echoes(&self, seen: &Seen) -> Vec<[f32; 2]> {
        let heard = seen.heard.of(0);
        let Some(&[now, _]) = heard.last() else {
            return vec![];
        };
        // Since the peak of the last pulse.
        let pulses = ((now - self.signal.start) / AGAIN).floor().max(0.0);
        let sent = self.signal.start + pulses * AGAIN;
        // Two waves long, so that its phase doesn't matter.
        let window = (2.0 / self.signal.frequency / seen.heard.step_time() as f32) as usize;
        let from = heard.partition_point(|[time, _]| *time < sent + 90.0);
        heard[from..]
            .windows(window.max(1))
            .step_by(window.div_ceil(12).max(1))
            .map(|part| {
                let time = 0.5 * (part[0][0] + part[part.len() - 1][0]) - sent;
                // From the focus to the dish, out and back, and from the dish to the focus.
                let distance = 0.5 * time * METRES - 2.0 * DISH[1];
                let [strength, _] = tone(part, f64::from(self.signal.frequency));
                [distance, strength]
            })
            .collect()
    }
}

impl Plan<D2> for Radar {
    fn facts(&self, _field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let echoes = self.echoes(seen);
        let strengths: Vec<f32> = echoes.iter().map(|[_, strength]| *strength).collect();
        let metres = |distance: f32| format!("{distance:.1} m");
        // The strongest echo, if it is one and not the start of one.
        let echo = highest(&strengths)
            .filter(|[i, strength]| *strength > 1e-3 && (*i as usize) + 3 < echoes.len());
        let measured = echo.map(|[i, strength]| {
            let step = echoes[1][0] - echoes[0][0];
            [echoes[0][0] + i * step, strength]
        });
        vec![
            Fact::known(
                "Strongest echo from",
                measured.map_or("-".to_owned(), |[distance, _]| metres(distance)),
                metres(self.distance),
            ),
            Fact::new(
                "Its strength",
                measured.map_or("-".to_owned(), |[_, strength]| {
                    format!("{:.1} dB", 20.0 * libm::log10f(strength))
                }),
            ),
        ]
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        let known = vec![[self.distance, 0.0], [self.distance, 1.0]];
        let echoes = self.echoes(seen);
        let most = echoes.iter().fold(1e-3, |most, [_, y]| y.max(most));
        let curve = echoes.iter().map(|[x, y]| [*x, y / most]).collect();
        // The whole range, also while there is nothing yet.
        let ends = vec![[0.0, 0.0], [80.0, 0.0]];
        let grey = egui::Color32::from_gray(90);
        let mut curves = vec![(ends, grey), (curve, MEASURED)];
        if !seen.changed {
            curves.insert(1, (known, KNOWN));
        }
        Some(Plot {
            title: "ECHO BY DISTANCE",
            curves,
            range: Some([0.0, 1.0]),
        })
    }
}

/// The size of the box around the antenna, in metres.
pub const ANTENNA_ROOM: [f32; 3] = [20.0, 15.0, 20.0];

/// Waves of 3 m, as for FM radio.
const ANTENNA_WAVE: f32 = 3.0;

fn space([wide, high, deep]: [f32; 3], cells: u32) -> Map<D3> {
    let spacing = wide / cells as f32;
    let along = |length: f32| (length / spacing).round() as u32;
    Map::new([cells, along(high), along(deep)], spacing)
}

/// A metal rod with a gap, in which a current goes up and down.
struct Antenna {
    map: Map<D3>,
    /// Its middle.
    at: Vec3,
    /// Half its length.
    half: f32,
}

pub fn antenna(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let half = 0.5 * now.knobs[0] * ANTENNA_WAVE;
    let mut map = space(ANTENNA_ROOM, now.cells);
    let spacing = map.spacing();
    let size = map.size();
    // The middle of a cell.
    let at = map.centre(size.map(|cells| cells / 2));
    let side = Vec3::new(0.5, 0.0, 0.5) * spacing;
    // Current flows in the gap, and metal begins on both sides of it.
    for way in [-1.0, 1.0] {
        let ends = [0.5 * spacing, half].map(|far| at.y + way * far);
        if half > spacing {
            map.fill(
                2,
                &Shape::Block {
                    lower: Vec3::new(at.x, ends[0].min(ends[1]), at.z) - side,
                    upper: Vec3::new(at.x, ends[0].max(ends[1]), at.z) + side,
                },
            );
        }
    }
    let mut settings = settings(METRES, spacing);
    settings.matter.push(Matter::Metal);
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    let frequency = METRES / ANTENNA_WAVE;
    light.set_sources(
        gpu,
        &[MaxwellSource::Dipole {
            at,
            towards: Vec3::Y,
            moment: 1.0,
            signal: Signal::tone(frequency),
        }],
    );
    light.set_average(gpu, Some(6.0 / frequency));
    let sheet = (size[0] * size[1]) as usize;
    let first = sheet * (size[2] / 2) as usize;
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            reads: Reads {
                cells: first..first + sheet,
                ..Reads::default()
            },
            plan: Box::new(Antenna { map, at, half }),
            style: Style {
                scale: Scale::Swing(0.3),
                strong: 0.2,
                // The field along the rod.
                part: 1,
                density: 0.05,
                sheet: 2,
                push: 0.2,
                brush: 0.6,
                // The rod is too thin for the picture. A line stands for it.
                looks: vec![AIR, METAL, AIR],
                ..Style::default()
            },
        },
    ))
}

/// Angles at which the strength of an antenna is measured.
const DIRECTIONS: usize = 60;

impl Antenna {
    /// The strength in all directions between the two ends of the rod, 7 m away.
    fn seen(&self, seen: &Seen) -> Vec<f32> {
        const FAR: f32 = 7.0;
        let [wide, ..] = self.map.size();
        let mut strengths = vec![0.0; DIRECTIONS];
        for (i, strength) in strengths.iter_mut().enumerate() {
            let (sin, cos) = libm::sincosf(Self::direction(i) as f32);
            for side in [-1.0, 1.0] {
                // Between the four cells around the place.
                let place = Vec2::new(self.at.x + side * FAR * sin, self.at.y + FAR * cos);
                let place = place / self.map.spacing() - 0.5;
                let low = place.floor();
                let part = place - low;
                for corner in 0..4_u32 {
                    let step = Vec2::new((corner & 1) as f32, (corner >> 1) as f32);
                    let near = (1.0 - part) * (1.0 - step) + part * step;
                    let cell = low + step;
                    let index = cell.x as usize + wide as usize * cell.y as usize;
                    let value = seen.cells.get(index).copied().unwrap_or(0.0);
                    *strength += 0.5 * near.x * near.y * value;
                }
            }
        }
        strengths
    }

    /// The angle from the upper end of the rod, in radians.
    fn direction(i: usize) -> f64 {
        PI * (i as f64 + 0.5) / DIRECTIONS as f64
    }

    /// The same for a thin rod on which the current is a standing wave.
    fn known(&self) -> Vec<f32> {
        let length = TAU * f64::from(self.half / ANTENNA_WAVE);
        (0..DIRECTIONS)
            .map(|i| {
                let (sin, cos) = libm::sincos(Self::direction(i));
                let part = (libm::cos(length * cos) - libm::cos(length)) / sin;
                (part * part) as f32
            })
            .collect()
    }

    /// How much stronger it is in its best direction than one that sends the same everywhere.
    fn gain(strengths: &[f32]) -> f32 {
        let sines: Vec<f32> = (0..DIRECTIONS)
            .map(|i| libm::sin(Self::direction(i)) as f32)
            .collect();
        let whole: f32 = strengths.iter().zip(&sines).map(|(s, sin)| s * sin).sum();
        let mean = whole / sines.iter().sum::<f32>();
        strengths.iter().copied().fold(0.0, f32::max) / mean.max(f32::MIN_POSITIVE)
    }

    fn curve(strengths: &[f32]) -> Vec<[f32; 2]> {
        let strengths = super::measure::normalised(strengths);
        let angles = (0..DIRECTIONS).map(|i| Self::direction(i) as f32);
        angles.zip(strengths).map(|(x, y)| [x, y]).collect()
    }
}

impl Plan<D3> for Antenna {
    fn facts(&self, _field: &Field<D3>, seen: &Seen, _now: &Choices) -> Vec<Fact> {
        vec![Fact::known(
            "Best direction, by mean",
            format!("{:.2}", Self::gain(&self.seen(seen))),
            format!("{:.2}", Self::gain(&self.known())),
        )]
    }

    fn marks(&self, _field: &Field<D3>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let gap = 0.5 * self.map.spacing();
        [-1.0, 1.0]
            .map(|way| {
                let ends = [gap, self.half.max(gap)];
                let ends = ends.map(|far| self.at + Vec3::Y * way * far);
                Mark::Line(ends.to_vec(), egui::Color32::WHITE)
            })
            .to_vec()
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        let mut curves = vec![(Self::curve(&self.seen(seen)), MEASURED)];
        if !seen.changed {
            curves.insert(0, (Self::curve(&self.known()), KNOWN));
        }
        Some(Plot {
            title: "STRENGTH FROM THE UPPER END TO THE LOWER",
            curves,
            range: Some([0.0, 1.0]),
        })
    }
}

/// The size of the box around the horn, in centimetres.
pub const HORN_ROOM: [f32; 3] = [20.0, 10.0, 10.0];

/// How high and how deep the pipe is, and where it ends and the horn does.
const PIPE: [f32; 2] = [1.0, 2.25];
const PIPE_END: f32 = 7.5;
const HORN_END: f32 = 13.0;

/// Places in the pipe where the phase of the wave is measured.
const PHASES: usize = 9;

/// A pipe that leads waves to a horn.
struct Horn {
    signal: Signal,
}

pub fn horn(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    const THICK: f32 = 0.4;
    const BACK: f32 = 1.5;
    let mut map = space(HORN_ROOM, now.cells);
    let middle = Vec3::from(HORN_ROOM) * 0.5;
    // A pipe and a horn that are this much larger than their insides.
    let solid = |more: f32, back: f32, front: f32| {
        let [high, deep] = PIPE.map(|size| 0.5 * size + more);
        let block = |from: f32, to: f32, high: f32, deep: f32| Shape::<D3>::Block {
            lower: Vec3::new(from, middle.y - high, middle.z - deep),
            upper: Vec3::new(to, middle.y + high, middle.z + deep),
        };
        // It gets this much higher and deeper for each length.
        let slopes = [0.42, 0.45];
        let mut horn = vec![block(PIPE_END, front, 5.0, 5.0)];
        for (axis, (size, slope)) in [high, deep].into_iter().zip(slopes).enumerate() {
            for way in [-1.0, 1.0] {
                let out = if axis == 0 { Vec3::Y } else { Vec3::Z } * way;
                horn.push(Shape::Half {
                    at: Vec3::new(PIPE_END, middle.y, middle.z) + out * size,
                    normal: out - Vec3::X * slope,
                });
            }
        }
        Shape::Any(vec![block(back, PIPE_END, high, deep), Shape::All(horn)])
    };
    let outside = solid(THICK, BACK - THICK, HORN_END);
    map.fill(1, &outside);
    // The upper half is there, but doesn't show.
    let upper = Shape::Half {
        at: middle,
        normal: -Vec3::Y,
    };
    map.fill(2, &Shape::All(vec![outside, upper]));
    map.fill(0, &solid(0.0, BACK, HORN_END + THICK));

    let spacing = map.spacing();
    let mut settings = settings(CENTIMETRES, spacing);
    settings.matter.push(Matter::Metal);
    settings.edges = [[Edge::Open; 2]; 3];
    let mut light = Maxwell::new(gpu, settings, map)?;
    let places: Vec<Vec3> = (0..PHASES)
        .map(|i| Vec3::new(3.0 + 0.5 * i as f32, middle.y, middle.z))
        .collect();
    let samples = (12.0 / now.knobs[0] / light.settings().time_step) as u32;
    light.set_antennas(gpu, &places, 1, samples);
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            reads: Reads {
                ears: [samples, PHASES as u32],
                ..Reads::default()
            },
            plan: Box::new(Horn {
                signal: Signal::tone(now.knobs[0]),
            }),
            style: Style {
                scale: Scale::Swing(0.5),
                strong: 0.6,
                part: 1,
                density: 0.0,
                sheet: 1,
                push: 1.0,
                brush: 0.4,
                looks: vec![AIR, METAL, AIR],
                ..Style::default()
            },
        },
    ))
}

impl Horn {
    /// How long a wave is in the pipe, from how its phase changes along it.
    fn wave(&self, seen: &Seen) -> Option<f64> {
        let phases: Vec<[f32; 2]> = (0..PHASES)
            .map(|ear| tone(&seen.heard.of(ear), f64::from(self.signal.frequency)))
            .collect();
        let weakest = phases
            .iter()
            .fold(f32::INFINITY, |least, [s, _]| s.min(least));
        let turns: f32 = phases
            .windows(2)
            .map(|pair| {
                let back = pair[0][1] - pair[1][1];
                back - back.round()
            })
            .sum();
        // A wave that fades instead of moving on has the same phase everywhere.
        let moves = weakest > 1e-3 && turns > 0.1;
        moves.then(|| 0.5 * (PHASES - 1) as f64 / f64::from(turns))
    }
}

impl Plan<D3> for Horn {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D3>, now: &Choices) -> Result<()> {
        let time = field.time();
        if let Field::Light(light) = field {
            retune(&mut self.signal, now.knobs[0], time);
            let [_, high, deep] = HORN_ROOM;
            light.set_sources(
                gpu,
                &[MaxwellSource::Dipole {
                    at: Vec3::new(2.4, 0.5 * high, 0.5 * deep),
                    towards: Vec3::Y,
                    // The same power at all frequencies would need more for slow ones. This is
                    // the current of a wave with a strength of about 1 in the pipe.
                    moment: CENTIMETRES * PIPE[0] * PIPE[1] * 0.7,
                    signal: self.signal,
                }],
            );
        }
        Ok(())
    }

    fn facts(&self, _field: &Field<D3>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let frequency = f64::from(now.knobs[0]);
        let light = f64::from(CENTIMETRES);
        let slowest = 0.5 * light / f64::from(PIPE[1]);
        let part = slowest / frequency;
        let outside = light / frequency;
        let centimetres = |wave: f64| format!("{wave:.2} cm");
        let known = if part < 1.0 {
            centimetres(outside / (1.0 - part * part).sqrt())
        } else {
            "None".to_owned()
        };
        let measured = self.wave(seen).map_or("None".to_owned(), centimetres);
        vec![
            Fact::new("Wave outside", centimetres(outside)),
            Fact::known("Wave in the pipe", measured, known),
            Fact::new("Pipe needs more than", format!("{slowest:.2} GHz")),
        ]
    }
}
