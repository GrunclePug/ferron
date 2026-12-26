//! Scenes with light and other electromagnetic waves.
//!
//! Lengths are in micrometres, and light goes one of them in a unit of time.

use anyhow::Result;
use egui::Color32;
use ferron_core::D2;
use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Beam, Gate, Map, Matter, Maxwell, MaxwellSettings, MaxwellSource, Pole, Shape, Signal, known,
};
use ferron_gpu::GpuContext;
use ferron_view::fields::{Look, Scale};

use super::grid::{AIR, Field, GLASS, Grid, METAL, Plan, Reads, Seen, Start, Style};
use super::measure::{Wavelet, highest, huygens, normalised, peaks, steady, width};
use super::slit::slit;
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage};

/// The size of most scenes in the plane.
pub const ROOM: [f32; 2] = [32.0, 18.0];

/// Empty space of a size, with this many cells along x.
pub fn room([wide, high]: [f32; 2], cells: u32) -> Map<D2> {
    let spacing = wide / cells as f32;
    Map::new([cells, (high / spacing).round() as u32], spacing)
}

/// Light that comes in from the left in step.
fn daylight(wave: f32, high: f32) -> MaxwellSource<D2> {
    MaxwellSource::Beam {
        beam: Beam {
            at: Vec2::new(1.0, 0.5 * high),
            towards: Vec2::X,
            width: f32::INFINITY,
            focus: None,
            amplitude: 1.0,
            signal: Signal::tone(1.0 / wave),
        },
        electric: Vec3::Z,
    }
}

/// How strong light looks, and what the pointer does.
pub fn style() -> Style {
    Style {
        scale: Scale::Swing(0.8),
        strong: 1.0,
        push: 1.5,
        brush: 0.35,
        ..Style::default()
    }
}

/// How strong the mean of all cells in column `x` is.
fn column(map: &Map<D2>, cells: &[f32], x: f32) -> Vec<f32> {
    let [wide, high] = map.size();
    let x = ((x / map.spacing()) as u32).min(wide - 1);
    let at = |y| cells.get(map.index([x, y])).copied().unwrap_or(0.0);
    (0..high).map(at).collect()
}

pub fn micrometres(length: f32) -> String {
    format!("{length:.2} µm")
}

/// A curve over the height of a scene, from 0 to 1.
fn profile(values: &[f32], spacing: f32) -> Vec<[f32; 2]> {
    let place = |i: usize| (i as f32 + 0.5) * spacing;
    let values = normalised(values);
    let points = values.iter().enumerate();
    points.map(|(i, value)| [place(i), *value]).collect()
}

/// A line across the picture where the brightness is measured.
pub struct Screen {
    pub map: Map<D2>,
    /// Where it is along x.
    pub at: f32,
    /// How bright it should be, for each cell along it.
    pub known: Vec<f32>,
    /// How wide the curves on the canvas are.
    wide: f32,
}

impl Screen {
    pub fn new(map: &Map<D2>, at: f32, wide: f32) -> Self {
        Self {
            map: map.clone(),
            at,
            known: vec![],
            wide,
        }
    }

    /// Fill in how bright it should be at each y.
    pub fn expect(&mut self, bright: impl Fn(f32) -> f64) {
        let [_, rows] = self.map.size();
        let spacing = self.map.spacing();
        let rows = (0..rows).map(|row| bright((row as f32 + 0.5) * spacing) as f32);
        self.known = rows.collect();
    }

    /// How bright it is.
    pub fn seen(&self, cells: &[f32]) -> Vec<f32> {
        column(&self.map, cells, self.at)
    }

    /// The known curve, unless the user moved things, and the measured one.
    fn curves(&self, seen: &Seen) -> Vec<(Vec<[f32; 2]>, Color32)> {
        let spacing = self.map.spacing();
        let mut curves = vec![];
        if !seen.changed {
            curves.push((profile(&self.known, spacing), KNOWN));
        }
        curves.push((profile(&self.seen(&seen.cells), spacing), MEASURED));
        curves
    }

    /// The line with the curves beside it.
    pub fn marks(&self, seen: &Seen) -> Vec<Mark> {
        let faint = Color32::from_rgba_unmultiplied(200, 215, 240, 90);
        let high = self.map.upper().y;
        let line = [0.0, high].map(|y| Vec3::new(self.at, y, 0.0));
        let mut marks = vec![Mark::Line(line.to_vec(), faint)];
        for (curve, colour) in self.curves(seen) {
            let place = |[y, value]: [f32; 2]| Vec3::new(self.at + self.wide * value, y, 0.0);
            marks.push(Mark::Line(curve.into_iter().map(place).collect(), colour));
        }
        marks
    }

    pub fn plot(&self, title: &'static str, seen: &Seen) -> Plot {
        Plot {
            title,
            curves: self.curves(seen),
            range: Some([0.0, 1.0]),
        }
    }
}

pub fn percent(part: f32) -> String {
    format!("{:.1} %", 100.0 * part)
}

/// Give a tone another frequency from now on, without a jump.
pub fn retune(signal: &mut Signal, frequency: f32, time: f64) {
    let turns = f64::from(signal.frequency - frequency) * (time - f64::from(signal.start));
    let phase = f64::from(signal.phase) + turns;
    signal.phase = (phase - phase.floor()) as f32;
    signal.frequency = frequency;
}

/// Light that falls through slits onto a screen.
struct Slits(Screen);

pub fn slits(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    const WALL: f32 = 7.0;
    const THICK: f32 = 0.3;
    let [apart, wide, wave, _] = now.knobs;
    let count = [2, 1, 5][now.pick];
    let mut map = room(ROOM, now.cells);
    let [_, high] = ROOM;
    map.fill(
        1,
        &Shape::Block {
            lower: Vec2::new(WALL, 0.0),
            upper: Vec2::new(WALL + THICK, high),
        },
    );
    // Slits can't be wider than the metal between them.
    let apart = apart.max(wide + 0.3);
    let slits: Vec<f32> = (0..count)
        .map(|i| 0.5 * high + (i as f32 - 0.5 * (count - 1) as f32) * apart)
        .collect();
    for y in &slits {
        map.fill(
            0,
            &Shape::Block {
                lower: Vec2::new(WALL - 1.0, y - 0.5 * wide),
                upper: Vec2::new(WALL + 1.0, y + 0.5 * wide),
            },
        );
    }
    let mut screen = Screen::new(&map, WALL + THICK + 14.0, 2.5);
    let long = f64::from(wave);
    let points: Vec<_> = slits
        .iter()
        .flat_map(|y| {
            let (from, to) = (y - 0.5 * wide, y + 0.5 * wide);
            slit(from.into(), to.into(), long, THICK.into())
        })
        .collect();
    screen.expect(|y| {
        let strength = huygens(long, &points, 14.0, y.into());
        strength * strength
    });

    let settings = MaxwellSettings::new(vec![Matter::empty(), Matter::Metal], map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_sources(gpu, &[daylight(wave, high)]);
    light.set_average(gpu, Some(8.0 * wave));
    Ok(Grid::stage(
        gpu,
        Start {
            reads: Reads {
                cells: 0..map.cells().len(),
                ..Reads::default()
            },
            field: Field::Light(light),
            plan: Box::new(Slits(screen)),
            style: style(),
        },
    ))
}

impl Slits {
    /// How far the bright stripes beside the middle are from each other, or how wide the only one
    /// is.
    fn stripes(&self, values: &[f32], many: bool) -> Option<f32> {
        let cells = if many {
            let middle = 0.5 * values.len() as f32;
            let all = peaks(values, 0.15);
            let nearest = (0..all.len()).min_by(|a, b| {
                (all[*a] - middle)
                    .abs()
                    .total_cmp(&(all[*b] - middle).abs())
            })?;
            let (below, above) = (all.get(nearest.checked_sub(1)?)?, all.get(nearest + 1)?);
            0.5 * (above - below)
        } else {
            width(values)?
        };
        Some(cells * self.0.map.spacing())
    }
}

impl Plan<D2> for Slits {
    fn facts(&self, _field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let measured = self.0.seen(&seen.cells);
        let many = now.pick != 1;
        let show = |stripes: Option<f32>| stripes.map_or("-".to_owned(), micrometres);
        vec![Fact::known(
            if many {
                "Stripes apart"
            } else {
                "Stripe width"
            },
            show(self.stripes(&measured, many)),
            show(self.stripes(&self.0.known, many)),
        )]
    }

    fn marks(&self, _field: &Field<D2>, seen: &Seen, _now: &Choices) -> Vec<Mark> {
        self.0.marks(seen)
    }

    fn plot(&self, seen: &Seen, _now: &Choices) -> Option<Plot> {
        Some(self.0.plot("BRIGHTNESS ALONG THE SCREEN", seen))
    }
}

/// Light that a lens brings together.
struct Lens {
    map: Map<D2>,
    tip: Vec2,
    /// Where it is brightest behind the tip, and how wide the spot is there, from Huygens.
    known: [f32; 2],
    /// The brightness along the axis, for each cell behind the tip.
    along: Vec<f32>,
}

pub fn lens(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    const RADIUS: f32 = 6.0;
    let [focus, index, wave, _] = now.knobs;
    let mut map = room(ROOM, now.cells);
    let [_, high] = ROOM;
    // How far behind the tip the round side is: light has to come as far through the glass and on
    // to the focus everywhere.
    let (n, f) = (f64::from(index), f64::from(focus));
    let sag = |y: f64| {
        let (a, b) = (n * n - 1.0, f * (n - 1.0));
        ((b * b + a * y * y).sqrt() - b) / a
    };
    let thickness = sag(RADIUS.into()) as f32 + 0.4;
    let tip = Vec2::new(4.0 + thickness, 0.5 * high);
    if now.pick == 0 {
        map.fill(
            1,
            &Shape::Lens {
                tip,
                towards: Vec2::X,
                focus,
                index,
                radius: RADIUS,
                thickness,
            },
        );
    }
    // A stop around it, so that all light goes through the glass.
    for side in [-1.0, 1.0] {
        let edge = tip.y + side * RADIUS;
        let end = tip.y + side * high;
        map.fill(
            2,
            &Shape::Block {
                lower: Vec2::new(4.0, edge.min(end)),
                upper: Vec2::new(4.3, edge.max(end)),
            },
        );
    }
    let spacing = map.spacing();
    // Light that enters at y goes from the round side straight to the focus. This is where and how
    // strong it is on the line through the tip.
    let on_line = |y: f64| y * f / (f + sag(y));
    let points: Vec<_> = Wavelet::opening((-RADIUS).into(), RADIUS.into(), wave.into())
        .map(|Wavelet { at, weight, .. }| {
            let squeezed = (on_line(at + 0.01) - on_line(at - 0.01)) / 0.02;
            let at = on_line(at);
            Wavelet {
                at,
                weight: weight * squeezed.sqrt(),
                way: -libm::hypot(f, at),
            }
        })
        .collect();
    let bright = |ahead: f32, aside: f32| {
        let strength = huygens(wave.into(), &points, ahead.into(), aside.into());
        (strength * strength) as f32
    };
    let ahead = |i: usize| (i as f32 + 0.5) * spacing;
    let count = ((ROOM[0] - tip.x) / spacing) as usize;
    let along: Vec<f32> = (0..count)
        .map(|i| {
            if ahead(i) < 1.0 {
                0.0
            } else {
                bright(ahead(i), 0.0)
            }
        })
        .collect();
    let brightest = highest(&along).map_or(focus, |[i, _]| (i + 0.5) * spacing);
    let across: Vec<f32> = (0..200)
        .map(|i| bright(brightest, (i as f32 - 99.5) * 0.02 * wave))
        .collect();
    let spot = width(&across).unwrap_or(0.0) * 0.02 * wave;

    let matter = vec![Matter::empty(), Matter::glass(index), Matter::Metal];
    let settings = MaxwellSettings::new(matter, spacing);
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    light.set_sources(gpu, &[daylight(wave, high)]);
    light.set_average(gpu, Some(8.0 * wave));
    Ok(Grid::stage(
        gpu,
        Start {
            reads: Reads {
                cells: 0..map.cells().len(),
                ..Reads::default()
            },
            field: Field::Light(light),
            plan: Box::new(Lens {
                map,
                tip,
                known: [brightest, spot],
                along,
            }),
            style: Style {
                scale: Scale::Swing(1.3),
                strong: 2.5,
                looks: vec![AIR, GLASS, METAL],
                draws: 1,
                ..style()
            },
        },
    ))
}

impl Lens {
    /// The brightness along the axis, for each cell behind the tip.
    fn seen(&self, seen: &Seen) -> Vec<f32> {
        let spacing = self.map.spacing();
        let at = |i: usize, y: f32| {
            let place = Vec2::new(self.tip.x + (i as f32 + 0.5) * spacing, y);
            let cell = self.map.cell_at(place)?;
            seen.cells.get(self.map.index(cell)).copied()
        };
        (0..self.along.len())
            .map(|i| {
                // The axis is between two cells.
                let sides = [-0.5, 0.5].map(|side| at(i, self.tip.y + side * spacing));
                sides.iter().map(|side| side.unwrap_or(0.0)).sum::<f32>() * 0.5
            })
            .collect()
    }

    /// Where it is brightest, and how wide the spot is.
    fn focus(&self, seen: &Seen) -> Option<[f32; 2]> {
        let mut along = self.seen(seen);
        // Light that bounces around at the lens doesn't count.
        let spacing = self.map.spacing();
        let near = ((1.0 / spacing) as usize).min(along.len());
        along[..near].fill(0.0);
        let [i, _] = highest(&along)?;
        let far = (i + 0.5) * spacing;
        let spot = width(&column(&self.map, &seen.cells, self.tip.x + far))?;
        Some([far, spot * spacing])
    }
}

impl Plan<D2> for Lens {
    fn facts(&self, _field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        if now.pick != 0 {
            return vec![];
        }
        let show = |focus: Option<[f32; 2]>, i: usize| {
            focus.map_or("-".to_owned(), |focus| micrometres(focus[i]))
        };
        let measured = self.focus(seen);
        vec![
            Fact::known("Brightest at", show(measured, 0), show(Some(self.known), 0)),
            Fact::known("Spot width", show(measured, 1), show(Some(self.known), 1)),
        ]
    }

    fn marks(&self, _field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Mark> {
        match self.focus(seen) {
            Some([far, _]) if now.pick == 0 => {
                let at = (self.tip + Vec2::X * far).extend(0.0);
                vec![Mark::Dot(at), Mark::Label(at, "Focus".to_owned())]
            }
            _ => vec![],
        }
    }

    fn plot(&self, seen: &Seen, now: &Choices) -> Option<Plot> {
        let spacing = self.map.spacing();
        let mut curves = vec![];
        if !seen.changed && now.pick == 0 {
            curves.push((profile(&self.along, spacing), KNOWN));
        }
        curves.push((profile(&self.seen(seen), spacing), MEASURED));
        Some(Plot {
            title: "BRIGHTNESS ALONG THE AXIS",
            curves,
            range: Some([0.0, 1.0]),
        })
    }
}

/// How wide the picture of the film is, and where the light meets the film.
pub const FILM_ROOM: [f32; 2] = [12.0, 6.75];
const FILM_AT: Vec2 = Vec2::new(5.0, 4.9);

/// How wide the beam is. A narrow one would meet the film at many angles at once.
const FILM_BEAM: f32 = 1.0;

/// The wave below which light goes through potassium, as Wood found in 1933.
const POTASSIUM: f32 = 0.315;

/// Light that falls on a thin metal film.
struct Film {
    matter: Matter,
    thick: f32,
    /// The sine of the angle at which the light comes in.
    sine: f32,
    signal: Signal,
}

pub fn film(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [wave, thick, angle, _] = now.knobs;
    let mut map = room(FILM_ROOM, now.cells);
    let [wide, _] = FILM_ROOM;
    let lower = Vec2::new(0.0, FILM_AT.y);
    let upper = Vec2::new(wide, FILM_AT.y + thick);
    map.fill(1, &Shape::Block { lower, upper });
    let matter = Matter::Clear {
        permittivity: 1.0,
        conductivity: 0.0,
        poles: vec![Pole::Drude {
            plasma: 1.0 / POTASSIUM,
            friction: 0.2,
        }],
    };
    let settings = MaxwellSettings::new(vec![Matter::empty(), matter.clone()], map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    // What goes into the film, and what comes out behind it.
    let gates = [FILM_AT.y - 0.1, FILM_AT.y + thick + 0.1].map(|y| Gate {
        at: Vec2::new(0.5 * wide, y),
        axis: 1,
        width: wide,
    });
    let samples = (12.0 * wave / light.settings().time_step) as u32;
    light.set_meters(gpu, &gates, samples);
    light.set_average(gpu, Some(8.0 * wave));
    let sine = libm::sinf(angle.to_radians());
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Film {
                matter,
                thick,
                sine,
                signal: Signal::tone(1.0 / wave),
            }),
            style: Style {
                looks: vec![
                    AIR,
                    Look {
                        colour: [0.5, 0.42, 0.3],
                        cover: 0.35,
                    },
                ],
                brush: 0.12,
                ..style()
            },
            reads: Reads {
                gates: [samples, 2],
                ..Reads::default()
            },
        },
    ))
}

impl Plan<D2> for Film {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let time = field.time();
        let Field::Light(light) = field else {
            return Ok(());
        };
        retune(&mut self.signal, 1.0 / now.knobs[0], time);
        let cosine = (1.0 - self.sine * self.sine).sqrt();
        let towards = Vec2::new(self.sine, cosine);
        // From so far from the lower edge that all of it fits.
        let far = (FILM_AT.y - 0.4 - 1.8 * FILM_BEAM * self.sine) / cosine;
        let beam = Beam {
            at: FILM_AT - towards * far,
            towards,
            width: FILM_BEAM,
            focus: None,
            amplitude: 1.0,
            signal: self.signal,
        };
        let electric = Vec3::Z;
        light.set_sources(gpu, &[MaxwellSource::Beam { beam, electric }]);
        Ok(())
    }

    fn facts(&self, field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        // The power of the beam: the integral of exp(-2 (x / width)^2) / 2.
        let power = 0.5 * FILM_BEAM * (0.5 * std::f32::consts::PI).sqrt();
        let [into, through] = [0, 1].map(|gate| steady(&seen.flows.of(gate)) / power);
        let wave = f64::from(now.knobs[0]);
        let permittivity = self.matter.permittivity(1.0 / wave);
        let known = known::film(permittivity, f64::from(self.thick) / wave, self.sine.into());
        let fact = |name, part: f32, known: f64| {
            // Light has to get to the film first.
            let there = field.time() > 18.0;
            let part = if there { percent(part) } else { "-".to_owned() };
            Fact::known(name, part, percent(known as f32))
        };
        vec![
            fact("Goes back", 1.0 - into, known[0]),
            fact("Goes through", through, known[1]),
            fact("Warms the metal", into - through, 1.0 - known[0] - known[1]),
        ]
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        let at = Vec3::new(0.35, FILM_AT.y + 0.5 * self.thick, 0.0);
        vec![Mark::Label(at, "Potassium".to_owned())]
    }
}
