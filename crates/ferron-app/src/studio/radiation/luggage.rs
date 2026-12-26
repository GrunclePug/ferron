//! The scanner at an airport: two flat fans of X-rays that things on a belt go through.

use std::fmt::Write as _;

use anyhow::Result;
use egui::{Color32, FontId, Painter, Pos2, Rect};
use ferron_radiation::{Channel, Matter, Space, Spectrum, View as Beam, XraySettings, Xrays};
use ferron_view::camera::Picture;
use ferron_view::films::{CURVE, Film, FilmRenderer, Kinds, Tone};

use super::film::{dose, light, times};
use super::plot::title;
use super::suitcase::{BELT, belt};
use super::{Choices, Facts, Show, many};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::{Hand, View};
use crate::studio::widgets::{checkbox, exact_slider, section_label, short};

/// From the tube to the middle of the belt, from there to the panel, and how long the panel is \[m\].
/// The first looks up and the second from the side.
const FANS: [[f64; 3]; 2] = [[0.50, 0.40, 0.84], [0.62, 0.45, 0.68]];

/// Of aluminium, in front of the tubes \[m\].
const FILTER: f64 = 3e-3;

/// The curves for colours go to this, as -ln of the share of soft light.
const REACH: f64 = 7.0;

/// Elements that a pure thing is compared with.
const ELEMENTS: std::ops::RangeInclusive<u32> = 4..=32;

/// The light of the tubes and what two panels make of it.
struct Eyes {
    /// How much each bin adds to the soft and to the hard signal, 1 in all.
    parts: Vec<(f64, [f64; 2])>,
    /// What a gram on each square centimetre of an element stops in each bin.
    elements: Vec<(u32, Vec<f64>)>,
}

impl Eyes {
    fn new(light: &Spectrum, channels: &[Channel; 2]) -> Result<Self> {
        let all = channels
            .each_ref()
            .map(|channel| -> f64 { light.bins().map(|(e, n)| n * channel.signal(e)).sum() });
        let parts: Vec<(f64, [f64; 2])> = light
            .bins()
            .map(|(e, n)| (e, [0, 1].map(|i| n * channels[i].signal(e) / all[i])))
            .collect();
        let elements = ELEMENTS
            .map(|z| {
                let matter = Matter::element("one of them", z, 1.0)?;
                Ok((z, Self::rates(&parts, &matter)))
            })
            .collect::<Result<_>>()?;
        Ok(Self { parts, elements })
    }

    fn rates(parts: &[(f64, [f64; 2])], matter: &Matter) -> Vec<f64> {
        let rate = |e: f64| matter.photon_rates(e).iter().sum();
        parts.iter().map(|(e, _)| rate(*e)).collect()
    }

    /// -ln of the shares of the soft and the hard signal that arrive, with this in the way for each
    /// bin.
    fn logs(&self, stopped: impl Fn(usize) -> f64) -> [f64; 2] {
        let mut sums = [0.0; 2];
        for (bin, (_, shares)) in self.parts.iter().enumerate() {
            let left = libm::exp(-stopped(bin));
            for (sum, share) in sums.iter_mut().zip(shares) {
                *sum += left * share;
            }
        }
        sums.map(|sum| -libm::log(sum))
    }

    /// The hard one, if so much of something is in the way that the soft one is as given.
    fn hard(&self, rates: &[f64], soft: f64) -> f64 {
        let (mut low, mut high) = (0.0, 1.0);
        let at = |thick: f64| self.logs(|bin| rates[bin] * thick);
        while at(high)[0] < soft && high < 1e6 {
            high *= 2.0;
        }
        for _ in 0..30 {
            let middle = 0.5 * (low + high);
            if at(middle)[0] < soft {
                low = middle;
            } else {
                high = middle;
            }
        }
        at(high)[1]
    }

    /// Which element would look the same, between two of them.
    fn element(&self, [soft, hard]: [f64; 2]) -> Option<f64> {
        let seen: Vec<(f64, f64)> = self
            .elements
            .iter()
            .map(|(z, rates)| (f64::from(*z), self.hard(rates, soft)))
            .collect();
        seen.windows(2).find_map(|pair| {
            let ((z, a), (next, b)) = (pair[0], pair[1]);
            let part = (a - hard) / (a - b);
            (0.0..=1.0).contains(&part).then_some(z + part * (next - z))
        })
    }

    /// For films. Each has its own place for the hard light.
    fn kinds(&self) -> Result<Kinds> {
        let iron = Matter::element("iron", 26, 7.87)?;
        let rates = [Matter::plastic(), Matter::aluminium(), iron]
            .map(|matter| Self::rates(&self.parts, &matter));
        let step = REACH / (CURVE - 1) as f64;
        Ok(Kinds {
            second: 0,
            reach: REACH as f32,
            curves: std::array::from_fn(|i| {
                rates
                    .each_ref()
                    .map(|rates| self.hard(rates, step * i as f64) as f32)
            }),
        })
    }
}

/// The effective atomic number of all that is on a way: the mean over its electrons, by a power of the
/// number that Spiers (1946) gave for soft X-rays.
fn mean_element(space: &Space, sums: &[f64]) -> f64 {
    const POWER: f64 = 2.94;
    let (mut electrons, mut powers) = (0.0, 0.0);
    for (matter, thick) in space.matters.iter().zip(sums) {
        for (z, own) in matter.electrons_by_element() {
            electrons += thick * own;
            powers += thick * own * libm::pow(f64::from(z), POWER);
        }
    }
    libm::pow(powers / f64::max(electrons, 1e-30), 1.0 / POWER)
}

/// Where the two pictures are, and how wide a pixel is on the belt \[m\].
struct Places {
    films: [Rect; 2],
    pixel: f64,
}

impl Places {
    fn new(now: &Choices, canvas: &Canvas) -> Self {
        let [width, height] = [canvas.width, canvas.height].map(|v| v as f32);
        let right = if now.bare {
            width - 16.0
        } else if width > 1000.0 {
            width - 330.0
        } else {
            0.51 * width
        };
        let (left, top) = if now.bare { (16.0, 16.0) } else { (22.0, 78.0) };
        let bottom = height
            - if now.bare {
                16.0
            } else if width > 1000.0 {
                84.0
            } else {
                104.0
            };
        let gap = 26.0;
        // How much of the belt's width each shows, in the middle of the things.
        let shown = FANS.map(|[near, far, long]| (long * near / (near + far)) as f32);
        let scale = ((bottom - top - gap).max(80.0)) / (shown[0] + shown[1]);
        let first = (shown[0] * scale).round();
        let second = (shown[1] * scale).round();
        let rect = |top: f32, high: f32| {
            Rect::from_min_max(Pos2::new(left, top), Pos2::new(right.round(), top + high))
        };
        Self {
            films: [rect(top, first), rect(top + first + gap, second)],
            pixel: 1.0 / f64::from(scale),
        }
    }

    fn columns(&self) -> u32 {
        self.films[0].width() as u32
    }

    fn rows(&self) -> u32 {
        self.films[0].height() as u32
    }
}

/// One flat fan through the belt at `x`.
fn beam(fan: usize, x: f64, pixel: f64) -> Beam {
    let [near, far, long] = FANS[fan];
    let right = [pixel, 0.0, 0.0];
    // The belt is at 0, and this is half as high as the things on it.
    const UP: f64 = 0.104;
    if fan == 0 {
        Beam {
            source: [x, UP - near, 0.0],
            center: [x, UP + far, 0.0],
            right,
            down: [0.0, 0.0, long],
        }
    } else {
        Beam {
            source: [x, UP, -near],
            center: [x, UP, far],
            right,
            down: [0.0, -long, 0.0],
        }
    }
}

struct Stage {
    /// Columns and rows, and the voltage.
    key: ([u32; 2], u64),
    xrays: Xrays,
    films: FilmRenderer,
    channels: [Channel; 2],
    eyes: Eyes,
    /// What a metre of each matter on the belt stops in each bin.
    rates: Vec<Vec<f64>>,
    kinds: Kinds,
    /// One photon of the light, and what it leaves in air on a square metre.
    light: (Spectrum, f64),
}

/// Things that go through a scanner on a belt.
pub struct Luggage {
    space: Option<Space>,
    stage: Option<Stage>,
    /// How far the belt went \[m\].
    moved: f64,
}

/// How far it is at the start: the suitcase is just coming.
const START: f64 = 1.16;

impl Luggage {
    pub fn new() -> Self {
        Self {
            space: None,
            stage: None,
            moved: START,
        }
    }

    /// The number of the first column.
    fn first(&self, pixel: f64) -> u32 {
        (self.moved / pixel) as u32
    }

    fn photons(now: &Choices, stage: &Stage, pixel: f64) -> f64 {
        now.dose * 1e-6 / stage.light.1 * pixel * pixel
    }

    /// What is on the way of the light to the pointer: how much of each matter, and what the panels
    /// see of it.
    fn under(&self, now: &Choices, canvas: &Canvas) -> Option<(Vec<f64>, [f64; 2])> {
        let (space, stage) = (self.space.as_ref()?, self.stage.as_ref()?);
        let places = Places::new(now, canvas);
        let (x, y) = canvas.cursor?;
        let at = Pos2::new(x as f32, y as f32);
        let fan = places.films.iter().position(|film| film.contains(at))?;
        let part = (at - places.films[fan].min) / places.films[fan].size();
        let column =
            f64::from(self.first(places.pixel)) + f64::from(at.x - places.films[fan].min.x);
        let beam = beam(fan, (column * places.pixel) % BELT, places.pixel);
        let end = beam.pixel([1, 1], [0.0, f64::from(part.y) - 0.5]);
        let way: [f64; 3] = std::array::from_fn(|i| end[i] - beam.source[i]);
        let far = way.iter().map(|v| v * v).sum::<f64>().sqrt();
        let sums = space.thickness(beam.source, way.map(|v| v / far), [0.0, far]);
        let logs = stage.eyes.logs(|bin| {
            let own = stage.rates.iter().zip(&sums);
            own.map(|(rates, thick)| rates[bin] * thick).sum()
        });
        Some((sums, logs))
    }
}

impl Show for Luggage {
    fn restart(&mut self) {
        self.moved = START;
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        if now.again {
            self.moved += dt * now.belt;
        }
    }

    /// A click stops the belt, and starts it again.
    fn aim(&mut self, now: &mut Choices, _hands: [Hand; 2]) -> bool {
        now.again = !now.again;
        false
    }

    fn paint(&self, now: &Choices, painter: &Painter, canvas: &Canvas, _view: &View) {
        let places = Places::new(now, canvas);
        title(painter, places.films[0], "Seen from below");
        title(painter, places.films[1], "Seen from the side");
        let (Some(space), Some(stage)) = (&self.space, &self.stage) else {
            return;
        };
        let Some((sums, logs)) = self.under(now, canvas) else {
            return;
        };
        let mut text = String::new();
        let mut there: Vec<(usize, f64)> = sums.iter().copied().enumerate().skip(1).collect();
        there.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (matter, thick) in there.iter().filter(|(_, thick)| *thick > 2e-4) {
            let name = &space.matters[*matter].name;
            // Writing to a String cannot fail.
            let _ = writeln!(text, "{name} {:.1} mm", thick * 1e3);
        }
        if let Some(seen) = stage.eyes.element(logs).filter(|_| logs[0] > 0.05) {
            let real = mean_element(space, &sums);
            let _ = writeln!(text, "looks like Z = {seen:.1}, really {real:.1}");
        }
        let [soft, hard] = logs.map(|v| 100.0 * libm::exp(-v));
        let _ = write!(
            text,
            "{}% of soft, {}% of hard light",
            short(soft),
            short(hard)
        );
        let white = Color32::from_rgb(230, 236, 246);
        let text = painter.layout_no_wrap(text, FontId::proportional(11.0), white);
        let Some((x, y)) = canvas.cursor else {
            return;
        };
        let last = Pos2::new(places.films[0].right(), places.films[1].bottom()) - text.size();
        let at = Pos2::new(
            (x as f32 + 16.0).min(last.x - 8.0),
            (y as f32 + 12.0).min(last.y - 8.0),
        );
        let ground = Rect::from_min_size(at, text.size()).expand(6.0);
        let dark = Color32::from_rgba_unmultiplied(10, 12, 18, 225);
        painter.rect_filled(ground, 5.0, dark);
        painter.galley(at, text, white);
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        section_label(ui, "BELT");
        checkbox(ui, &mut now.again, "Belt Moves");
        let speed = |v: f64| format!("{v:.2} m/s");
        exact_slider(ui, "Speed", &mut now.belt, 0.02..=0.5, true, speed);
        section_label(ui, "X-RAY TUBES");
        let volts = |v: f64| format!("{v:.0} kV");
        exact_slider(ui, "Voltage", &mut now.energy, 80.0..=200.0, false, volts);
        let dose = |v: f64| format!("{} µGy", short(v));
        exact_slider(ui, "Dose", &mut now.dose, 0.01..=20.0, true, dose);
        section_label(ui, "PANELS");
        checkbox(ui, &mut now.colourful, "Colours by Kind");
        checkbox(ui, &mut now.noise, "Photons One by One");
        let mut contrast = f64::from(now.exposure);
        exact_slider(ui, "Contrast", &mut contrast, 0.3..=4.0, true, short);
        now.exposure = contrast as f32;
    }

    fn facts(&self, now: &Choices) -> Facts {
        let (Some(space), Some(stage)) = (&self.space, &self.stage) else {
            return vec![];
        };
        let [columns, rows] = stage.key.0;
        let pixel = stage.xrays.settings().pixels;
        let wide = FANS[0][2] / f64::from(pixel[1]) * FANS[0][0] / (FANS[0][0] + FANS[0][1]);
        let mean = |i: usize| -> f64 {
            let parts = stage.eyes.parts.iter();
            1e3 * parts.map(|(e, shares)| e * shares[i]).sum::<f64>()
        };
        vec![
            ("Bodies on the belt", format!("{}", space.bodies.len())),
            (
                "Rays in both pictures",
                many(f64::from(columns) * f64::from(rows) * 2.0),
            ),
            (
                "Photons on an open pixel",
                many(Self::photons(now, stage, wide)),
            ),
            ("Soft light, mean", format!("{:.0} keV", mean(0))),
            ("Hard light, mean", format!("{:.0} keV", mean(1))),
        ]
    }

    fn note(&self, now: &Choices) -> String {
        let colours = if now.colourful {
            "For the eye: orange for plastic, cloth and food, green for glass and light metals, blue \
             for heavy ones. The colour comes from how much of the soft and of the hard light is \
             gone, set with plastic, aluminium and iron."
        } else {
            "For the eye: grey is the logarithm of the light, bright where little arrives."
        };
        format!(
            "Real: two flat fans of light from tungsten tubes, two layers in each panel, the noise of \
             photons. Scattered light is left out, because narrow fans let little of it through. \
             {colours}"
        )
    }

    fn draw(
        &mut self,
        now: &Choices,
        target: Target<'_>,
        canvas: &Canvas,
        _view: &View,
        _moving: bool,
    ) -> Result<()> {
        let Target {
            gpu,
            encoder,
            view: picture,
            format,
            ..
        } = target;
        if self.space.is_none() {
            self.space = Some(belt()?);
        }
        let Some(space) = &self.space else {
            return Ok(());
        };
        let places = Places::new(now, canvas);
        let [columns, rows] = [places.columns(), places.rows()];
        let key = ([columns, rows], now.energy.to_bits());
        self.stage.take_if(|stage| stage.key != key);
        let first = self.first(places.pixel);
        let stage = match &mut self.stage {
            Some(stage) => stage,
            None => {
                let channels = Channel::pair();
                let light = light(now.energy, FILTER)?;
                let each = dose(&light);
                let eyes = Eyes::new(&light, &channels)?;
                let settings = XraySettings {
                    pixels: [1, rows],
                    views: 2 * columns,
                    ..Default::default()
                };
                self.stage.insert(Stage {
                    key,
                    xrays: Xrays::new(gpu, space, &light, &channels, settings)?,
                    films: FilmRenderer::new(gpu, format),
                    kinds: eyes.kinds()?,
                    rates: space
                        .matters
                        .iter()
                        .map(|matter| Eyes::rates(&eyes.parts, matter))
                        .collect(),
                    channels,
                    eyes,
                    light: (light, each),
                })
            }
        };
        let lit = times(&stage.light.0, Self::photons(now, stage, places.pixel));
        stage
            .xrays
            .light(gpu, encoder, space, &lit, &stage.channels)?;
        stage.xrays.tune(2, 0.8e-3, now.noise, now.seed);
        let beams: Vec<Beam> = [0, 1]
            .into_iter()
            .flat_map(|fan| {
                (0..columns).map(move |i| {
                    let x = f64::from(first + i) * places.pixel;
                    beam(fan, x % BELT, places.pixel)
                })
            })
            .collect();
        // Noise belongs to a place on the belt.
        stage.xrays.encode(gpu, encoder, &beams, first);

        let whole = [canvas.width as f32, canvas.height as f32];
        let films = [0, 1].map(|fan| {
            let film = places.films[fan];
            let begin = fan as u32 * columns * 2 * rows;
            let (tone, high) = if now.colourful {
                let second = begin + rows;
                let kinds = Kinds {
                    second,
                    ..stage.kinds
                };
                (Tone::Kinds(kinds), 3.4)
            } else {
                (Tone::Light, 3.8)
            };
            Film {
                values: stage.xrays.picture(),
                first: begin,
                steps: [2 * rows, 1],
                size: [columns, rows],
                corner: [film.min.x / whole[0], film.min.y / whole[1]],
                span: [film.width() / whole[0], film.height() / whole[1]],
                tone,
                window: [0.0, high / now.exposure],
            }
        });
        stage.films.encode(
            gpu,
            encoder,
            Picture {
                view: picture,
                width: canvas.width,
                height: canvas.height,
            },
            Some([0.0035, 0.004, 0.0055]),
            &films,
        );
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "belt: {:.4} m", self.moved);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two pictures say which element a sheet is of, whatever its thickness.
    #[test]
    fn two_energies_tell_elements_apart() {
        let light = light(160.0, FILTER).unwrap();
        let eyes = Eyes::new(&light, &Channel::pair()).unwrap();
        for (z, density, thick) in [
            (6, 2.0, 0.05),
            (13, 2.7, 0.004),
            (13, 2.7, 0.03),
            (26, 7.9, 0.002),
        ] {
            let matter = Matter::element("a sheet", z, density).unwrap();
            let rates = Eyes::rates(&eyes.parts, &matter);
            let logs = eyes.logs(|bin| rates[bin] * thick);
            let seen = eyes.element(logs).unwrap();
            println!("element {z}, {:.0} mm: seen as {seen:.2}", thick * 1e3);
            assert!((seen - f64::from(z)).abs() < 0.05);
        }
        // Mixtures look like something between their elements.
        for (matter, thick) in [(Matter::water(), 0.05), (Matter::quartz(), 0.01)] {
            let rates = Eyes::rates(&eyes.parts, &matter);
            let seen = eyes.element(eyes.logs(|bin| rates[bin] * thick)).unwrap();
            let name = matter.name.clone();
            let space = Space::new(vec![matter], vec![ferron_radiation::Body::ball(0, 1.0)]);
            let real = mean_element(&space.unwrap(), &[thick]);
            println!("{name}: seen as {seen:.2}, by the rule {real:.2}");
            assert!((seen - real).abs() < 0.6);
        }
    }
}
