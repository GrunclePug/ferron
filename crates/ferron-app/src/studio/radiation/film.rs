//! A picture that an X-ray tube takes of a thing.

use std::fmt::Write as _;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

use anyhow::Result;
use egui::{Color32, Painter, Pos2, Rect, Stroke, Vec2};
use ferron_core::glam::Vec3;
use ferron_radiation::{Channel, Matter, Scatter, Space, Spectrum, Tube, XraySettings, Xrays};
use ferron_radiation::{View as Beam, scatter};
use ferron_view::camera::{Camera, Picture};
use ferron_view::films::{Film, FilmRenderer, Tone};

use super::plot::Plot;
use super::things::Thing;
use super::{Choices, Facts, Show, many};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::View;
use crate::studio::widgets::{checkbox, chip, exact_slider, section_label, short};

/// From the tube to the middle of the thing, and from there to the panel \[m\].
const FAR: [f64; 2] = [0.9, 0.12];

/// Of the camera, for a picture of a whole thing.
pub const WHOLE: f32 = 1.0;

/// Bins of energy, without the lowest tenth. Nothing of that comes through the filter.
const BINS: usize = 40;

/// Pictures that are added up at most while nothing moves.
const MOST: u32 = 240;

/// Photons for a picture of what is scattered, and its cells from side to side.
const SCATTERED: u64 = 60_000;
const CELLS: u32 = 14;

/// One MeV \[J\].
const JOULE: f64 = 1.602_176_634e-13;

/// Where the film is on the canvas, in physical pixels.
fn place(now: &Choices, canvas: &Canvas) -> Rect {
    let [width, height] = [canvas.width, canvas.height].map(|v| v as f32);
    if now.bare {
        let high = height - 32.0;
        let size = Vec2::new((0.86 * high).min(width - 32.0).round(), high);
        let corner = Pos2::new((0.5 * (width - size.x)).round(), 16.0);
        return Rect::from_min_size(corner, size);
    }
    // Between the diagrams and the controls, if there is room for that.
    let (left, right) = if width > 1000.0 {
        (430.0, width - 330.0)
    } else {
        (0.0, 0.52 * width)
    };
    // The note is below it.
    let (top, bottom) = (62.0, height - if width > 1000.0 { 80.0 } else { 100.0 });
    let high = (bottom - top).max(60.0);
    let wide = (0.86 * high).min(right - left);
    let middle = 0.5 * (left + right);
    Rect::from_min_max(
        Pos2::new((middle - 0.5 * wide).round(), top),
        Pos2::new((middle + 0.5 * wide).round(), top + high.round()),
    )
}

/// The light of a tube behind some aluminium \[m\], 1 photon in all.
pub fn light(voltage: f64, filter: f64) -> Result<Spectrum> {
    let tube = Tube {
        voltage,
        angle: 12.0,
    };
    let bare = tube.spectrum(voltage * 1e-3 / BINS as f64)?;
    let mut light = bare.behind(&Matter::aluminium(), filter);
    light.photons[..BINS / 10].fill(0.0);
    let all: f64 = light.photons.iter().sum();
    light.photons.iter_mut().for_each(|v| *v /= all);
    Ok(light)
}

/// What one photon of it on each square metre leaves in a kilogram of air \[Gy m²\].
pub fn dose(light: &Spectrum) -> f64 {
    // Kerma is the energy left on a metre, and a cubic metre of air has 1.205 kg.
    light.kerma() * JOULE / 1.205
}

pub fn times(light: &Spectrum, photons: f64) -> Spectrum {
    Spectrum {
        step: light.step,
        photons: light.photons.iter().map(|v| v * photons).collect(),
    }
}

/// What the picture is made for. Anything else takes new buffers.
type Key = (Thing, bool, [u32; 2]);

/// What comes out of the tube.
struct Light {
    voltage: f64,
    /// One photon of it.
    spectrum: Spectrum,
    /// What that leaves in a kilogram of air for a photon on each square metre \[Gy m²\].
    dose: f64,
    /// Aluminium that halves it \[m\].
    half: f64,
}

struct Stage {
    key: Key,
    channel: [Channel; 1],
    xrays: Xrays,
    films: FilmRenderer,
}

/// A thing between an X-ray tube and a panel.
pub struct XrayFilm {
    space: Option<(Thing, bool, Space)>,
    light: Option<Light>,
    stage: Option<Stage>,
    /// What was scattered, for which picture, or what is on its way.
    scattered: Option<Scatter>,
    coming: Option<Receiver<Result<Scatter>>>,
    /// What the last picture was taken of.
    last: Option<(Choices, Camera, Rect)>,
    /// How many are added up since.
    pictures: u32,
}

impl XrayFilm {
    pub fn new() -> Self {
        Self {
            space: None,
            light: None,
            stage: None,
            scattered: None,
            coming: None,
            last: None,
            pictures: 0,
        }
    }

    /// Where the tube and the panel are. The panel shows the thing as the eye sees it.
    fn beam(camera: &Camera, thing: Thing, film: Rect) -> Beam {
        let back = camera.view().inverse();
        let [right, up, behind] = [back.x_axis, back.y_axis, back.z_axis].map(|v| v.truncate());
        let zoom = match camera {
            Camera::Orbit { distance, .. } => f64::from(distance / WHOLE),
            Camera::Flat { .. } => 1.0,
        };
        // Things look larger on the panel than they are.
        let high = thing.height() * zoom * (FAR[0] + FAR[1]) / FAR[0];
        let wide = high * f64::from(film.width() / film.height());
        let along = |v: Vec3, size: f64| v.to_array().map(|v| f64::from(v) * size);
        Beam {
            source: along(behind, FAR[0]),
            center: along(behind, -FAR[1]),
            right: along(right, wide),
            down: along(up, -high),
        }
    }

    /// Photons on a pixel in one picture without a thing, and the area of the pixel \[m²\].
    fn photons(&self, now: &Choices, beam: &Beam, film: Rect) -> [f64; 2] {
        let wide = beam.right.iter().map(|v| v * v).sum::<f64>().sqrt();
        let pixel = wide / f64::from(film.width());
        let each = self.light.as_ref().map_or(1.0, |light| light.dose);
        [now.dose * 1e-6 / each * pixel * pixel, pixel * pixel]
    }

    /// The way of the light through the thing under the pointer, or in the middle: what matter it
    /// meets, and the light behind it.
    fn under(&self, canvas: &Canvas) -> Option<(Vec<f64>, Spectrum)> {
        let (_, _, space) = self.space.as_ref()?;
        let light = &self.light.as_ref()?.spectrum;
        let (now, camera, film) = self.last.as_ref()?;
        let at = canvas
            .cursor
            .map(|(x, y)| Pos2::new(x as f32, y as f32))
            .filter(|at| film.contains(*at))
            .unwrap_or(film.center());
        let at = (at - film.min) / film.size();
        let beam = Self::beam(camera, now.thing, *film);
        let end = beam.pixel([1, 1], [f64::from(at.x) - 0.5, f64::from(at.y) - 0.5]);
        let way: [f64; 3] = std::array::from_fn(|i| end[i] - beam.source[i]);
        let far = way.iter().map(|v| v * v).sum::<f64>().sqrt();
        let sums = space.thickness(beam.source, way.map(|v| v / far), [0.0, far]);
        let mut left = light.clone();
        for (matter, thick) in space.matters.iter().zip(&sums).filter(|(_, t)| **t > 0.0) {
            left = left.behind(matter, *thick);
        }
        Some((sums, left))
    }
}

impl Show for XrayFilm {
    fn restart(&mut self) {
        self.last = None;
    }

    fn step(&mut self, _now: &mut Choices, _dt: f64) {}

    fn paint(&self, now: &Choices, painter: &Painter, canvas: &Canvas, _view: &View) {
        let film = place(now, canvas);
        let edge = Stroke::new(1.0, Color32::from_rgb(52, 58, 70));
        painter.rect_stroke(film, 2.0, edge, egui::StrokeKind::Outside);
        let (Some(light), Some((sums, left))) = (&self.light, self.under(canvas)) else {
            return;
        };
        let light = &light.spectrum;
        if let Some((x, y)) = canvas.cursor
            && film.contains(Pos2::new(x as f32, y as f32))
        {
            let ring = Stroke::new(1.0, Color32::from_rgb(255, 170, 80));
            painter.circle_stroke(Pos2::new(x as f32, y as f32), 7.0, ring);
        }
        let end = now.energy * 1e-3;
        let top = light.photons.iter().copied().fold(0.0, f64::max);
        let plot = Plot::new([canvas.width, canvas.height], 0, [0.0, end], 1.1 * top);
        let places = [0.0, 0.5, 1.0].map(|v| (v * end, format!("{:.0} keV", v * end * 1e3)));
        let name = "Photons by energy: from the tube (blue), and those that get through here";
        plot.frame(painter, name, &places);
        plot.columns(painter, &light.photons, Color32::from_rgb(46, 86, 150));
        let curve = left.photons.iter().enumerate();
        let curve = curve.map(|(i, v)| [left.energy(i), *v]);
        plot.curve(painter, curve, Color32::from_rgb(255, 170, 80));

        // How much each matter takes away from the light, by thickness.
        let Some((_, _, space)) = &self.space else {
            return;
        };
        let most = sums[1..].iter().copied().fold(1e-3, f64::max);
        let shown: Vec<(usize, f64)> = sums.iter().copied().enumerate().skip(1).collect();
        let plot = Plot::new([canvas.width, canvas.height], 1, [0.0, most], 1.0);
        plot.frame(painter, "Matter on the way to that place", &[]);
        let there = shown.iter().filter(|(_, thick)| *thick > 0.0);
        for (row, (matter, thick)) in there.enumerate() {
            let text = format!("{} {:.1} mm", space.matters[*matter].name, thick * 1e3);
            plot.row(painter, row, *thick, &text, Color32::from_rgb(70, 110, 170));
        }
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        section_label(ui, "THING");
        ui.horizontal_wrapped(|ui| {
            for (thing, label) in Thing::ALL {
                if chip(ui, label, now.thing == thing) {
                    now.thing = thing;
                }
            }
        });
        if now.thing == Thing::Hand {
            checkbox(ui, &mut now.ring, "Gold Ring");
        }
        section_label(ui, "X-RAY TUBE");
        let volts = |v: f64| format!("{v:.0} kV");
        exact_slider(ui, "Voltage", &mut now.energy, 40.0..=150.0, false, volts);
        let dose = |v: f64| format!("{} µGy", short(v));
        exact_slider(ui, "Dose a Picture", &mut now.dose, 0.002..=5.0, true, dose);
        let mut spot = now.spot * 1e3;
        let wide = |v: f64| format!("{v:.1} mm");
        exact_slider(ui, "Spot", &mut spot, 0.0..=10.0, false, wide);
        now.spot = spot * 1e-3;
        section_label(ui, "PANEL");
        checkbox(ui, &mut now.noise, "Photons One by One");
        checkbox(ui, &mut now.scattered, "Scattered Light");
        let mut contrast = f64::from(now.exposure);
        exact_slider(ui, "Contrast", &mut contrast, 0.3..=4.0, true, short);
        now.exposure = contrast as f32;
    }

    fn facts(&self, now: &Choices) -> Facts {
        let (Some(light), Some((_, camera, film))) = (&self.light, &self.last) else {
            return vec![];
        };
        let beam = Self::beam(camera, now.thing, *film);
        let [photons, _] = self.photons(now, &beam, *film);
        let count = f64::from(self.pictures);
        vec![
            (
                "Mean energy",
                format!("{:.0} keV", light.spectrum.mean() * 1e3),
            ),
            (
                "Half-value layer",
                format!("{:.2} mm aluminium", light.half * 1e3),
            ),
            ("Pictures added up", format!("{}", self.pictures)),
            (
                "Dose at the panel",
                format!("{} µGy", short(count * now.dose)),
            ),
            ("Photons on an open pixel", many(photons * count)),
        ]
    }

    fn note(&self, _now: &Choices) -> String {
        "Real: the light of a tungsten tube behind 2.5 mm of aluminium, what each way through the \
         thing stops, scattered light, the noise of photons, a panel of caesium iodide. The things \
         are drawn from balls and tubes, with rounded sizes. For the eye: grey is the logarithm of \
         the light, bright where little arrives."
            .into()
    }

    fn draw(
        &mut self,
        now: &Choices,
        target: Target<'_>,
        canvas: &Canvas,
        view: &View,
        moving: bool,
    ) -> Result<()> {
        let Target {
            gpu,
            encoder,
            view: picture,
            format,
            patient,
            ..
        } = target;
        let film = place(now, canvas);
        let size = [film.width(), film.height()].map(|v| (v as u32).max(1));
        let ring = now.ring && now.thing == Thing::Hand;
        if self
            .space
            .as_ref()
            .is_none_or(|space| (space.0, space.1) != (now.thing, ring))
        {
            self.space = Some((now.thing, ring, now.thing.space(ring)?));
        }
        if self
            .light
            .as_ref()
            .is_none_or(|light| light.voltage != now.energy)
        {
            let spectrum = light(now.energy, 2.5e-3)?;
            self.light = Some(Light {
                voltage: now.energy,
                dose: dose(&spectrum),
                half: spectrum.half_value(&Matter::aluminium()),
                spectrum,
            });
        }
        let (Some((_, _, space)), Some(light)) = (&self.space, &self.light) else {
            return Ok(());
        };
        let light = &light.spectrum;
        let beam = Self::beam(&view.camera, now.thing, film);

        // Pictures of the same thing add up.
        let what = (*now, view.camera, film);
        let same = self.last.as_ref() == Some(&what);
        if !same {
            self.last = Some(what);
            self.pictures = 0;
            self.scattered = None;
            self.coming = None;
        }
        if moving || self.pictures == 0 {
            self.pictures = (self.pictures + 1).min(MOST);
        }
        // It takes a moment, so it comes when nothing moves any more.
        if now.scattered && self.scattered.is_none() && self.coming.is_none() && (same || patient) {
            let (sender, receiver) = mpsc::channel();
            let (space, light, beam) = (space.clone(), light.clone(), beam);
            let cells = [CELLS, (CELLS as f32 * film.height() / film.width()) as u32];
            // It ends with this one, and nobody may be there to take it.
            thread::spawn(move || {
                let own = [Channel::plate()];
                let found = scatter(&space, &beam, &light, &own, cells, SCATTERED, 1);
                let _ = sender.send(found.map_err(Into::into));
            });
            self.coming = Some(receiver);
        }
        let photons = self.photons(now, &beam, film)[0] * f64::from(self.pictures);

        let key = (now.thing, ring, size);
        self.stage.take_if(|stage| stage.key != key);
        let lit = times(light, photons);
        let stage = match &mut self.stage {
            Some(stage) => {
                stage
                    .xrays
                    .light(gpu, encoder, space, &lit, &stage.channel)?;
                stage
            }
            None => {
                let channel = [Channel::plate()];
                self.stage.insert(Stage {
                    key,
                    xrays: Xrays::new(
                        gpu,
                        space,
                        &lit,
                        &channel,
                        XraySettings {
                            pixels: size,
                            ..Default::default()
                        },
                    )?,
                    films: FilmRenderer::new(gpu, format),
                    channel,
                })
            }
        };
        if !same {
            let nothing = Scatter::none(1);
            stage.xrays.scattered(gpu, encoder, &nothing)?;
        }
        if let Some(coming) = &self.coming {
            let found = if patient {
                Some(coming.recv()??)
            } else {
                match coming.try_recv() {
                    Ok(found) => Some(found?),
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => None,
                }
            };
            if let Some(found) = found {
                stage.xrays.scattered(gpu, encoder, &found)?;
                self.scattered = Some(found);
                self.coming = None;
            }
        }
        stage.xrays.tune(4, now.spot, now.noise, now.seed);
        stage.xrays.encode(gpu, encoder, &[beam], 0);
        let whole = [canvas.width as f32, canvas.height as f32];
        let high = 2.1 / now.exposure;
        stage.films.encode(
            gpu,
            encoder,
            Picture {
                view: picture,
                width: canvas.width,
                height: canvas.height,
            },
            Some([0.0035, 0.004, 0.0055]),
            &[Film {
                values: stage.xrays.picture(),
                first: 0,
                steps: [1, size[0]],
                size,
                corner: [film.min.x / whole[0], film.min.y / whole[1]],
                span: [film.width() / whole[0], film.height() / whole[1]],
                tone: Tone::Light,
                window: [0.02, high],
            }],
        );
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        if let Some(scattered) = &self.scattered {
            let map = &scattered.maps[0];
            let mean = map.iter().sum::<f32>() / map.len() as f32;
            // Writing to a String cannot fail.
            let _ = writeln!(out, "scattered: {mean:.5} of the open beam");
        }
    }
}
