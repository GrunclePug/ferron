//! A CT scanner that turns around a thing, with what it knows of it so far.

use std::fmt::Write as _;

use anyhow::Result;
use egui::{Painter, Rect};
use ferron_core::glam::{Mat4, Vec3};
use ferron_gpu::Later;
use ferron_radiation::{Channel, Kernel, Scanner, ScannerSettings, Space, Spectrum, View as Beam};
use ferron_view::camera::Picture;
use ferron_view::films::{Film, FilmRenderer, Tone};
use ferron_view::flights::{FlightRenderer, FlightStyle, LIGHT, Part, SensorColours, Track};
use ferron_view::scans::{Cut, Panel, ScanBuffers, ScanRenderer, ScanStyle};

use super::film::{dose, light, times};
use super::plot::{fitted, left_side, title};
use super::things::{Thing, upright};
use super::{Choices, Facts, Show, many, small};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::View;
use crate::studio::widgets::{checkbox, chip, exact_slider, section_label, short};

/// From the axis to the tube, and from there to the panel \[m\].
pub const FAR: [f64; 2] = [0.57, 0.47];

/// Pictures on a turn, and the most in one frame.
const TURN: u32 = 400;
const TOGETHER: u32 = 8;

/// Of aluminium, in front of the tube \[m\].
const FILTER: f64 = 6e-3;

/// What things stop, where the outside of them is and where something hard begins \[1/m\].
const LEVELS: [f32; 2] = [9.0, 33.0];

/// What the scan is made for. Anything else is another scan.
type Key = (Thing, bool, u32, [u64; 3], Kernel, [bool; 3]);

struct Stage {
    key: Key,
    scanner: Scanner,
    scans: ScanRenderer,
    flights: FlightRenderer,
    films: FilmRenderer,
    /// The slice in the middle, read back.
    later: Later<f32>,
    slice: Option<(u32, Vec<f32>)>,
    /// Which matter fills the cells of that slice, where it is the only one close by.
    inside: Vec<Option<usize>>,
    /// What each matter stops, for the light of the tube \[1/m\].
    rates: Vec<f64>,
    /// How many pictures were taken the last time.
    last: u32,
    photons: f64,
}

/// The light of the scanner's tube, 1 photon in all.
pub fn scanner_light(now: &Choices) -> Result<Spectrum> {
    let tube = light(now.energy, FILTER)?;
    Ok(if now.all_energies {
        tube
    } else {
        Spectrum::line(tube.mean(), 1.0)
    })
}

/// The mean of what a metre of each matter stops, for all the light that the panel sees.
pub fn rates(space: &Space, light: &Spectrum) -> Vec<f64> {
    let panel = Channel::plate();
    let all: f64 = light.bins().map(|(e, n)| n * panel.signal(e)).sum();
    let matters = space.matters.iter().map(|matter| {
        let rate = |e: f64| matter.photon_rates(e).iter().sum::<f64>();
        light
            .bins()
            .map(|(e, n)| n * panel.signal(e) * rate(e) / all)
            .sum()
    });
    matters.collect()
}

/// A tube and a panel that turn around a thing.
pub struct Turning {
    stage: Option<Stage>,
    /// How far around it is, up to 1.
    turned: f64,
}

impl Turning {
    pub fn new() -> Self {
        Self {
            stage: None,
            turned: 0.0,
        }
    }

    fn settings(now: &Choices) -> ScannerSettings {
        let [wide, high, deep] = now.thing.size();
        let cell = high / f64::from(now.cells);
        let cells = [wide, deep, high].map(|v| libm::ceil(v / cell) as u32);
        let larger = (FAR[0] + FAR[1]) / FAR[0];
        // It has to see the thing from all sides, and from close by.
        let panel = [
            1.12 * larger * (wide * wide + deep * deep).sqrt(),
            1.2 * larger * high,
        ];
        ScannerSettings {
            distances: FAR,
            panel,
            pixels: panel.map(|v| ((v / (cell * larger)) as u32).min(1200)),
            turn: TURN,
            views: TOGETHER,
            cells,
            cell,
            kernel: now.kernel,
            water: now.water,
            samples: 1,
            spot: 0.0,
            noise: now.noise,
            seed: now.seed,
        }
    }

    fn make(now: &Choices, target: &Target<'_>, key: Key) -> Result<Stage> {
        let gpu = target.gpu;
        let space = upright(&now.thing.space(key.1)?)?;
        let one = scanner_light(now)?;
        let settings = Self::settings(now);
        let pixel = settings.panel[0] / f64::from(settings.pixels[0]);
        let photons = now.dose * 1e-6 / dose(&one) * pixel * pixel;
        let [nx, ny, nz] = settings.cells;
        let level = (f64::from(nz / 2) - 0.5 * f64::from(nz - 1)) * settings.cell;
        let inside = (0..nx * ny)
            .map(|i| {
                let [x, y] = [(i % nx, nx), (i / nx, ny)]
                    .map(|(i, n)| (f64::from(i) - 0.5 * f64::from(n - 1)) * settings.cell);
                let far = 1.6 * settings.cell;
                let around = |[a, b, c]: [f64; 3]| {
                    let place = [x + a * far, y + b * far, level + c * far];
                    space.body_at(place).map(|body| space.bodies[body].matter)
                };
                let own = around([0.0; 3])?;
                let sides = [
                    [1.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                ];
                sides
                    .iter()
                    .all(|side| around(*side) == Some(own))
                    .then_some(own)
            })
            .collect();
        Ok(Stage {
            key,
            scanner: Scanner::new(
                gpu,
                &space,
                &times(&one, photons),
                &Channel::plate(),
                settings,
            )?,
            scans: ScanRenderer::new(gpu, LIGHT),
            flights: FlightRenderer::new(gpu, target.format),
            films: FilmRenderer::new(gpu, target.format),
            later: Later::new(),
            slice: None,
            inside,
            rates: rates(&space, &one),
            last: 1,
            photons,
        })
    }

    /// Where the two small pictures are.
    fn places(canvas: &Canvas, settings: &ScannerSettings) -> [Rect; 2] {
        let size = [canvas.width, canvas.height];
        let [nx, _, nz] = settings.cells;
        [
            fitted(left_side(size, 0), settings.pixels.map(|v| v as f32)),
            fitted(left_side(size, 1), [nx as f32, nz as f32]),
        ]
    }
}

impl Show for Turning {
    fn restart(&mut self) {
        self.turned = 0.0;
        if let Some(stage) = &mut self.stage {
            // Another scan begins with the next picture.
            stage.key.2 = 0;
        }
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        self.turned = (self.turned + dt / now.turn).min(1.0);
    }

    fn paint(&self, _now: &Choices, painter: &Painter, canvas: &Canvas, _view: &View) {
        if let Some(stage) = &self.stage {
            let [panel, slice] = Self::places(canvas, stage.scanner.settings());
            title(painter, panel, "On the panel now");
            title(painter, slice, "A slice through the middle, so far");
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
        section_label(ui, "VIEW");
        ui.horizontal_wrapped(|ui| {
            let cuts = [
                (None, "Whole"),
                (Some(1), "Front"),
                (Some(0), "Side"),
                (Some(2), "Top"),
            ];
            for (cut, label) in cuts {
                if chip(ui, label, now.cut == cut) {
                    now.cut = cut;
                }
            }
        });
        if now.cut.is_some() {
            let part = |v: f64| format!("{:.0}%", v * 100.0);
            exact_slider(ui, "Cut", &mut now.cut_at, 0.0..=1.0, false, part);
        }
        scanner_controls(now, ui);
    }

    fn facts(&self, now: &Choices) -> Facts {
        let Some(stage) = &self.stage else {
            return vec![];
        };
        let settings = stage.scanner.settings();
        let done = stage.scanner.done();
        let cells: f64 = settings.cells.iter().map(|v| f64::from(*v)).product();
        let rays = settings
            .pixels
            .iter()
            .map(|v| f64::from(*v))
            .product::<f64>();
        let mut facts = vec![
            ("Pictures", format!("{done} of {TURN}")),
            ("Rays", many(f64::from(done) * rays)),
            ("Photons on an open pixel", many(stage.photons)),
            ("Cells", many(cells)),
            ("Wide", format!("{:.2} mm", settings.cell * 1e3)),
            (
                "Dose in all",
                format!("{} µGy", short(now.dose * f64::from(TURN))),
            ),
        ];
        if let Some((_, slice)) = &stage.slice {
            for (matter, name) in [(1, "Soft tissue"), (2, "Bone"), (3, "Spongy bone")] {
                let own: Vec<f64> = slice
                    .iter()
                    .zip(&stage.inside)
                    .filter(|(_, inside)| **inside == Some(matter))
                    .map(|(v, _)| f64::from(*v))
                    .collect();
                if own.len() >= 12 {
                    let mean = own.iter().sum::<f64>() / own.len() as f64;
                    let real = stage.rates[matter];
                    facts.push((name, format!("{mean:.1}, really {real:.1} 1/m")));
                }
            }
        }
        facts
    }

    fn note(&self, now: &Choices) -> String {
        let slow = now.turn / 0.3;
        format!(
            "Real: each picture is taken through the thing, and nothing but pictures makes the scan \
             (Feldkamp, Davis and Kress 1984). For the eye: skin like glass, colours, light from \
             above. The machine turns about {slow:.0} times as slowly as a fast one in a hospital."
        )
    }

    fn draw(
        &mut self,
        now: &Choices,
        target: Target<'_>,
        canvas: &Canvas,
        view: &View,
        moving: bool,
    ) -> Result<()> {
        let ring = now.ring && now.thing == Thing::Hand;
        let key = (
            now.thing,
            ring,
            now.cells,
            [now.energy, now.dose, f64::from(now.seed)].map(f64::to_bits),
            now.kernel,
            [now.noise, now.water, now.all_energies],
        );
        if self.stage.as_ref().is_none_or(|stage| stage.key != key) {
            self.stage = Some(Self::make(now, &target, key)?);
            self.turned = 0.0;
        }
        let Some(stage) = &mut self.stage else {
            return Ok(());
        };
        let Target {
            gpu,
            encoder,
            view: picture,
            patient,
            ..
        } = target;
        // At least one, so that there is something on the panel.
        let wanted = (libm::ceil(self.turned * f64::from(TURN)) as u32).clamp(1, TURN);
        let missing = wanted.saturating_sub(stage.scanner.done());
        if missing > 0 && moving {
            stage.last = stage.scanner.encode(gpu, encoder, missing).max(1);
        }
        let settings = stage.scanner.settings().clone();
        let [nx, ny, nz] = settings.cells;
        let done = stage.scanner.done().max(1);
        // A part of the turn makes a part of the numbers.
        let part = done as f32 / TURN as f32;
        if let Some(slice) = stage.later.take(gpu, patient)? {
            stage.slice = Some((done, slice));
        }
        let layer = (nx * ny) as usize;
        if done == TURN && stage.slice.as_ref().is_none_or(|slice| slice.0 != TURN) {
            let first = (nz / 2) as usize * layer;
            let volume = stage.scanner.volume();
            stage.later.encode(gpu, encoder, volume, first, layer);
        }

        let beam = stage.scanner.view(done - 1);
        let [columns, rows] = settings.pixels;
        let first = (stage.last - 1) * columns * rows;
        let half = settings.cells.map(|n| 0.5 * f64::from(n) * settings.cell);
        let (levels, colours, cover) = match now.thing {
            Thing::Hand => (LEVELS, [[0.86, 0.50, 0.36], [0.93, 0.86, 0.70]], 0.30),
            // All of it is hard.
            Thing::Nautilus => ([19.0, 20.0], [[0.0; 3], [0.95, 0.72, 0.55]], 0.0),
        };
        let bright = match now.thing {
            Thing::Hand => 62.0,
            Thing::Nautilus => 120.0,
        };
        let style = ScanStyle {
            levels: levels.map(|v| v * part),
            colours,
            cover,
            cut: now.cut.map(|axis| Cut {
                axis,
                at: ((2.0 * now.cut_at - 1.0) * half[axis]) as f32,
                // The front of a thing is at the lowest y.
                above: axis != 1,
            }),
            windows: [[4.0 * part, bright * part], [0.05, 3.0]],
        };
        let size = [canvas.width, canvas.height];
        let light = stage.flights.light(gpu, size);
        // The machine has z up, and the picture y.
        let place = Mat4::from_cols_array_2d(&[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let [width, height] = size;
        let whole = |view| Picture {
            view,
            width,
            height,
        };
        // These are only handles.
        let volume = stage.scanner.volume().clone();
        let pictures = stage.scanner.xrays().picture().clone();
        let vector = |v: [f64; 3]| Vec3::from(small(v));
        stage.scans.encode(
            gpu,
            encoder,
            whole(&light),
            (&view.camera, place),
            &style,
            ScanBuffers {
                values: &volume,
                cells: settings.cells,
                cell: settings.cell as f32,
            },
            Panel {
                values: &pictures,
                first,
                size: settings.pixels,
                center: vector(beam.center),
                right: vector(beam.right),
                down: vector(beam.down),
            },
        );
        let part_of = Part {
            camera: &view.camera,
            place,
            corner: [0.0; 2],
            size: [1.0; 2],
            tracks: &machine(&beam),
            ways: None,
            sensors: None,
            style: FlightStyle {
                time: 1.0,
                tail: 1.0,
                width: 1.0,
                bright: 1.0,
                colours: SensorColours::Count,
                times: [0.0, 1.0],
                most: 1.0,
                halo: 0.0,
                dark: 0.0,
                grow: 0.0,
            },
        };
        stage
            .flights
            .encode_over(gpu, encoder, whole(picture), 1.0, &[part_of]);

        // The panel, and a slice from side to side. Its first row is at the bottom, so go through
        // the rows backwards: numbers wrap around.
        let [panel, slice] = Self::places(canvas, &settings);
        let corner = |place: Rect| [place.min.x / width as f32, place.min.y / height as f32];
        let span = |place: Rect| [place.width() / width as f32, place.height() / height as f32];
        let films = [
            Film {
                values: &pictures,
                first,
                steps: [1, columns],
                size: settings.pixels,
                corner: corner(panel),
                span: span(panel),
                tone: Tone::Light,
                window: [0.05, 3.0],
            },
            Film {
                values: &volume,
                first: layer as u32 * (nz - 1) + ny / 2 * nx,
                steps: [1, (layer as u32).wrapping_neg()],
                size: [nx, nz],
                corner: corner(slice),
                span: span(slice),
                tone: Tone::Value,
                window: style.windows[0],
            },
        ];
        stage
            .films
            .encode(gpu, encoder, whole(picture), None, &films);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        if let Some(stage) = &self.stage {
            // Writing to a String cannot fail.
            let _ = writeln!(out, "angle: {:.4}", stage.scanner.done());
        }
    }
}

/// What the tube and the panel of a scanner can do.
pub fn scanner_controls(now: &mut Choices, ui: &mut egui::Ui) {
    section_label(ui, "SCANNER");
    let volts = |v: f64| format!("{v:.0} kV");
    exact_slider(ui, "Voltage", &mut now.energy, 60.0..=150.0, false, volts);
    ui.horizontal_wrapped(|ui| {
        for (all, label) in [(false, "Mean Energy"), (true, "All Energies")] {
            if chip(ui, label, now.all_energies == all) {
                now.all_energies = all;
            }
        }
    });
    let dose = |v: f64| format!("{} µGy", short(v));
    exact_slider(
        ui,
        "Dose a Picture",
        &mut now.dose,
        0.01..=100.0,
        true,
        dose,
    );
    let seconds = |v: f64| format!("{v:.0} s");
    exact_slider(ui, "A Turn Takes", &mut now.turn, 2.0..=60.0, true, seconds);
    ui.horizontal_wrapped(|ui| {
        for (kernel, label) in [
            (Kernel::Sharp, "Sharp"),
            (Kernel::Medium, "Medium"),
            (Kernel::Soft, "Soft"),
        ] {
            if chip(ui, label, now.kernel == kernel) {
                now.kernel = kernel;
            }
        }
    });
    checkbox(ui, &mut now.water, "Correct for Water");
    checkbox(ui, &mut now.noise, "Photons One by One");
}

/// The tube, the edges of its light, and the circle that it moves on.
fn machine(beam: &Beam) -> Vec<Track> {
    let mut lines = vec![];
    let mut line = |a: [f64; 3], b: [f64; 3], width: f32, colour: [f32; 3]| {
        lines.push(Track::still(small(a), small(b), width, colour));
    };
    let edge = [0.10, 0.20, 0.36];
    for (x, y) in [(-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)] {
        line(beam.source, beam.pixel([1, 1], [x, y]), 1.0, edge);
    }
    let [far, end] = [beam.source, beam.center].map(|v| libm::hypot(v[0], v[1]));
    for radius in [far, end] {
        let on = |i: i32| {
            let (sin, cos) = libm::sincos(f64::from(i) * std::f64::consts::TAU / 96.0);
            [radius * cos, radius * sin, beam.source[2]]
        };
        for i in 0..96 {
            line(on(i), on(i + 1), 1.0, [0.028, 0.04, 0.065]);
        }
    }
    let mut near = beam.source;
    near[2] += 1e-4;
    line(beam.source, near, 9.0, [1.6, 1.0, 0.4]);
    lines
}
