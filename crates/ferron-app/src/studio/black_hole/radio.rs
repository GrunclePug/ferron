//! Black holes as telescopes see them, sharp and through a beam, next to what was measured. And a
//! flare: a hot spot that circles, with its light and its polarisation through an orbit.

mod measure;
mod plots;

use std::f64::consts::TAU;
use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, RichText, Stroke, Vec2};
use ferron_blackhole::gas::{Blob, FieldLines, HotFlow, Jet, Radio as Telescope, Shape};
use ferron_blackhole::gas_tracer::{Eye, GasKind, GasTracer, GasView, Kind, Source};
use ferron_blackhole::kerr::{MAX_SPIN, r_isco};
use ferron_blackhole::radio_screen::{Drawing, Lines, RadioScreen};
use ferron_blackhole::rays::Kerr;
use ferron_blackhole::sources::{self, BEAM, M87, SGR_A};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use self::measure::{Curve, Lab, MOMENTS, Seen};
use self::plots::{Flare, LOOP};
use super::shared::{Facts, HoleSetup, SPEED, chips, duration, note, scene, show_facts};
use crate::studio::simulation::{Canvas, Input, Scene, Simulation, Target};
use crate::studio::widgets::{card_frame, chip, labeled_slider, section_label};

static SCENES: [Scene; 4] = [
    scene("hole-m87", "M87*", "M87*, Sharp and Blurred"),
    scene("hole-sgr-a", "Sgr A*", "Sgr A*, Sharp and Blurred"),
    scene("hole-flare", "Flare", "A Hot Spot at Sgr A*"),
    scene("hole-jet", "Jet", "The Foot of a Jet"),
];

const M87_STAR: usize = 0;
const FLARE: usize = 2;
const JET: usize = 3;

/// What the pictures that were measured were taken at.
const EHT: f64 = 230e9;
/// A wavelength of 2.2 thousandths of a millimetre, where flares were followed.
const INFRARED: f64 = 1.36e14;

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    spin: f64,
    /// Between the axis and the way to us, and from north to the axis on the sky, in degrees.
    seen_from: f64,
    roll: f64,
    /// Width of the picture in millionths of a second of arc.
    field: f64,
    /// In Hz.
    frequency: f64,
    flow: HotFlow,
    jet: Jet,
    spot: Blob,
    lines: Lines,
    /// Width of the beam in millionths of a second of arc.
    beam: f64,
    /// If light takes its time, or if the gas is the same for all of it.
    slow: bool,
    exposure: f64,
    /// The power of the brightness that is drawn.
    contrast: f64,
    /// Time that goes by in a second, in units of the mass.
    speed: f64,
}

pub struct Radio {
    setup: HoleSetup,
    scene: usize,
    now: Choices,
    /// In units of the mass.
    time: f64,
    paused: bool,
    dragging: bool,
    /// Created by the first draw.
    tracer: Option<GasTracer>,
    screen: Option<RadioScreen>,
    lab: Lab,
    /// What the picture and the numbers were made for.
    drawn: Option<(Choices, f64)>,
    measured: Option<Choices>,
    /// What the last picture wanted to have measured.
    wanted: Option<Choices>,
    /// Sharp and through the beam.
    seen: Option<[Seen; 2]>,
    /// With light that takes its time, and with light that doesn't.
    curves: Option<[Curve; 2]>,
}

/// The hole that a scene is about.
fn hole(scene: usize) -> &'static sources::Target {
    if matches!(scene, M87_STAR | JET) {
        &M87
    } else {
        &SGR_A
    }
}

/// How a scene starts.
fn choices(setup: HoleSetup, scene: usize) -> Choices {
    let setup = setup.of(&SCENES[scene]);
    let hole = hole(scene);
    let mut now = Choices {
        spin: hole.spin,
        seen_from: hole.theta,
        roll: hole.roll,
        field: hole.field,
        frequency: EHT,
        flow: hole.flow,
        jet: Jet {
            density: 100.0,
            heat: 30.0,
            field: 5.0,
            opening: 2.0,
            thickness: 0.3,
            speed: 3.0,
            still: 5.0,
        },
        spot: Blob {
            radius: 9.0,
            phase: 0.0,
            size: 0.9,
            density: 1e5,
            heat: 1000.0,
            shear: 0.0,
        },
        lines: Lines::Streaks,
        beam: BEAM,
        slow: true,
        exposure: 1.0,
        contrast: 1.0,
        speed: setup.speed.unwrap_or(14.0),
    };
    match scene {
        FLARE => {
            now.spin = 0.0;
            // GRAVITY (2023) has 154.9 ± 4.6. From 154 on, a field along the axis makes two loops of
            // polarisation in each orbit. They saw one.
            now.seen_from = 151.0;
            now.field = 170.0;
            now.frequency = INFRARED;
            // Too cold and thin to shine there. It only has the field for the spot.
            now.flow = HotFlow {
                density: 1e4,
                heat: 1.0,
                height: 0.5,
                magnetism: 1e3,
                infall: 0.0,
                lines: FieldLines {
                    radial: 0.0,
                    vertical: 1.0,
                    around: 0.0,
                },
            };
            now.lines = Lines::None;
            now.contrast = 0.5;
        }
        JET => {
            now.spin = 0.9;
            now.field = 520.0;
            now.frequency = 86e9;
            now.beam = 40.0;
            now.contrast = 0.35;
        }
        _ => {}
    }
    now.spin = setup.spin.unwrap_or(now.spin);
    now
}

/// Where the two pictures go on the canvas, in pixels: the side, and their upper left corners.
fn places(canvas: &Canvas) -> (u32, [[u32; 2]; 2]) {
    // The panel covers the right side of a wide canvas.
    let wide = canvas.width >= 900;
    let free = canvas.width - if wide { 306 } else { 0 };
    let gap = if wide { 14 } else { 4 };
    let around = if wide { 150 } else { 8 };
    let side = (free.saturating_sub(3 * gap) / 2)
        .min(canvas.height.saturating_sub(around))
        .max(16);
    let left = free.saturating_sub(2 * side + gap) / 2;
    let top = canvas.height.saturating_sub(side) / 2;
    (side, [[left, top], [left + side + gap, top]])
}

impl Radio {
    pub fn new(setup: HoleSetup) -> Self {
        let scene = setup.first_of(&SCENES);
        Self {
            setup,
            scene,
            now: choices(setup, scene),
            time: setup.of(&SCENES[scene]).at.unwrap_or(0.0),
            paused: false,
            dragging: false,
            tracer: None,
            screen: None,
            lab: Lab::default(),
            drawn: None,
            measured: None,
            wanted: None,
            seen: None,
            curves: None,
        }
    }

    /// How long the hot spot needs for an orbit, in units of the mass.
    fn period(&self) -> f64 {
        let kerr = Kerr {
            spin: self.now.spin,
        };
        TAU / kerr.turning(self.now.spot.radius)
    }

    /// How long a flare is followed: one orbit, or two if it changes from one to the next.
    fn window(&self) -> f64 {
        self.period() * if self.now.spot.shear > 0.0 { 2.0 } else { 1.0 }
    }

    fn kind(&self, slow: bool, fine: bool) -> Kind {
        let gas = if self.scene == JET {
            GasKind::Jet
        } else {
            GasKind::HotFlow
        };
        Kind {
            gas,
            polarised: true,
            faraday: self.scene != FLARE,
            blobs: self.scene == FLARE,
            frozen: !slow,
            fine,
        }
    }

    /// The gas at a time for a telescope.
    fn view<'a>(&self, now: &'a Choices, time: f64) -> GasView<'a> {
        let hole = hole(self.scene);
        let width = now.field / hole.unit();
        GasView {
            kerr: Kerr { spin: now.spin },
            eye: Eye::Afar {
                theta: now.seen_from.to_radians(),
                phi: 0.0,
                width,
                time,
                roll: now.roll.to_radians(),
            },
            gas: Source::Formula(if self.scene == JET {
                Shape::Jet(now.jet)
            } else {
                Shape::HotFlow(now.flow)
            }),
            blobs: std::slice::from_ref(&now.spot),
            radio: Telescope {
                suns: hole.suns,
                frequency: now.frequency,
                faraday: self.scene != FLARE,
            },
            reach: match self.scene {
                FLARE => 24.0,
                JET => (2.0 * width).max(100.0),
                _ => 50.0,
            },
            fineness: 1.0,
        }
    }

    /// Measure the gas again if it is another one.
    fn measure(&mut self, target: &Target<'_>) -> Result<()> {
        // Nothing else changes what a telescope measures.
        let wanted = Choices {
            lines: Lines::None,
            slow: true,
            exposure: 1.0,
            contrast: 1.0,
            speed: 1.0,
            ..self.now
        };
        let still = self.wanted == Some(wanted);
        self.wanted = Some(wanted);
        // The curves take longer than there is time for while a slider moves.
        let later = self.scene == FLARE && self.curves.is_some() && !still && !target.patient;
        if self.measured == Some(wanted) || later {
            return Ok(());
        }
        let mut lab = std::mem::take(&mut self.lab);
        let now = self.now;
        if self.scene == FLARE {
            let window = self.window();
            let mut curves = [Curve::default(), Curve::default()];
            for (curve, slow) in curves.iter_mut().zip([true, false]) {
                let kind = self.kind(slow, true);
                *curve = lab.curve(target.gpu, kind, now.field, |moment, add| {
                    let time = window * moment as f64 / MOMENTS as f64;
                    add(&self.view(&now, time))
                })?;
            }
            self.curves = Some(curves);
        } else {
            let (kind, view) = (self.kind(true, false), self.view(&now, 0.0));
            self.seen = Some(lab.look(target.gpu, kind, &view, now.field, now.beam)?);
        }
        self.lab = lab;
        self.measured = Some(wanted);
        Ok(())
    }

    fn render(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.measure(&target)?;
        let gpu = target.gpu;
        let kind = self.kind(self.now.slow, true);
        let (side, corners) = places(canvas);
        if self.tracer.as_ref().is_none_or(|made| made.kind() != kind) {
            let made = GasTracer::new(gpu, side, side, kind).context("set up the gas")?;
            self.tracer = Some(made);
            self.drawn = None;
        }
        let (now, time) = (self.now, if self.scene == FLARE { self.time } else { 0.0 });
        let view = self.view(&now, time);
        let tracer = self.tracer.as_mut().expect("made above if missing");
        if tracer.size() != [side; 2] {
            tracer.resize(gpu, side, side)?;
            self.drawn = None;
        }
        if self.drawn != Some((now, time)) {
            tracer.encode(gpu, target.encoder, &view, [None, None])?;
            self.drawn = Some((now, time));
        }
        let screen = self
            .screen
            .get_or_insert_with(|| RadioScreen::new(gpu, target.format));
        let pixel = f64::from(side) / now.field;
        // Streaks make some places brighter.
        let room = if now.lines == Lines::Streaks {
            1.25
        } else {
            1.0
        };
        for (index, beam) in [0.0, now.beam].into_iter().enumerate() {
            let (most, longest) = match (&self.curves, &self.seen) {
                (Some([curve, _]), _) if self.scene == FLARE => (curve.most, curve.most),
                (_, Some(seen)) => (seen[index].most, seen[index].longest),
                _ => (1.0, 1.0),
            };
            // The curves of a flare are there instead of a second picture.
            if index == 1 && self.scene == FLARE {
                break;
            }
            let drawing = Drawing {
                size: [side; 2],
                at: corners[index],
                screen: [side; 2],
                clear: index == 0,
                white: most * room / now.exposure,
                power: now.contrast,
                beam: beam * pixel,
                lines: now.lines,
                apart: f64::from(side) / 26.0,
                longest,
            };
            screen.encode(gpu, target.encoder, tracer.light(), target.view, &drawing);
        }
        Ok(())
    }

    /// What is seen next to what was measured: names, values, and the values of others.
    fn compared(&self) -> Vec<[String; 3]> {
        let row = |name: &str, ours: String, theirs: Option<String>| {
            [name.to_owned(), ours, theirs.unwrap_or("-".to_owned())]
        };
        let range = |[low, high]: [f64; 2]| format!("{low} to {high}");
        if self.scene == FLARE {
            let Some([curve, _]) = &self.curves else {
                return vec![];
            };
            let minutes = self.period() * SGR_A.second() / 60.0;
            let orbits = self.window() / self.period();
            let [size, off] = LOOP;
            return vec![
                row(
                    "Orbit (min)",
                    format!("{minutes:.1}"),
                    Some("60 ± 3".to_owned()),
                ),
                row(
                    "Loop on the sky (µas)",
                    format!("{:.1}", curve.track().1),
                    Some(format!("{size} ± {off}")),
                ),
                row(
                    "QU loops in an orbit",
                    format!("{:.1}", (curve.turns() / orbits).abs()),
                    Some("1".to_owned()),
                ),
                row(
                    "Brightest over faintest",
                    format!("{:.1}", curve.contrast()),
                    None,
                ),
            ];
        }
        let Some([_, seen]) = &self.seen else {
            return vec![];
        };
        // Only for the frequency that was measured.
        let same = self.now.frequency == EHT && self.scene != JET;
        let known = same.then_some(&hole(self.scene).measured);
        let summary = &seen.summary;
        let [q, u] = summary.swirl;
        let swirl = known.and_then(|known| known.swirl);
        let mut rows = vec![
            row(
                "Light (Jy)",
                format!("{:.2}", seen.light),
                known.map(|known| known.light.to_string()),
            ),
            row(
                "Polarised, all (%)",
                format!("{:.1}", 100.0 * summary.net),
                known.and_then(|known| known.net).map(range),
            ),
            row(
                "  on average (%)",
                format!("{:.1}", 100.0 * summary.average),
                known.and_then(|known| known.average).map(range),
            ),
        ];
        // A jet has no ring to measure.
        if self.scene != JET {
            rows.push(row(
                "Ring, blurred (µas)",
                format!("{:.1}", seen.ring),
                known.map(|known| range(known.ring)),
            ));
            rows.push(row(
                "Swirl |β2|",
                format!("{:.3}", libm::hypot(q, u)),
                swirl.map(|[size, _]| range(size)),
            ));
            rows.push(row(
                "  its angle (°)",
                format!("{:.0}", libm::atan2(u, q).to_degrees()),
                swirl.map(|[_, angle]| range(angle)),
            ));
        }
        rows
    }

    fn flow_controls(&mut self, ui: &mut egui::Ui) {
        let flow = &mut self.now.flow;
        let most = 100.0 * hole(self.scene).flow.density;
        labeled_slider(ui, "Electrons", &mut flow.density, most * 1e-4..=most, true);
        labeled_slider(ui, "Heat", &mut flow.heat, 5.0..=300.0, true);
        labeled_slider(ui, "Height", &mut flow.height, 0.05..=1.0, false);
        labeled_slider(ui, "Magnetism", &mut flow.magnetism, 0.001..=1.0, true);
        labeled_slider(ui, "Infall", &mut flow.infall, 0.0..=1.0, false);
        section_label(ui, "FIELD LINES");
        field_controls(ui, &mut flow.lines);
    }

    fn jet_controls(&mut self, ui: &mut egui::Ui) {
        let jet = &mut self.now.jet;
        labeled_slider(ui, "Electrons", &mut jet.density, 10.0..=1e5, true);
        labeled_slider(ui, "Heat", &mut jet.heat, 5.0..=300.0, true);
        labeled_slider(ui, "Field (G)", &mut jet.field, 0.1..=100.0, true);
        labeled_slider(ui, "Opening", &mut jet.opening, 0.5..=5.0, false);
        labeled_slider(ui, "Wall", &mut jet.thickness, 0.05..=1.0, false);
        labeled_slider(ui, "Speed", &mut jet.speed, 0.0..=10.0, false);
    }

    fn spot_controls(&mut self, ui: &mut egui::Ui) {
        let (closest, spot) = (r_isco(self.now.spin), &mut self.now.spot);
        spot.radius = spot.radius.max(closest);
        labeled_slider(ui, "Radius (M)", &mut spot.radius, closest..=16.0, false);
        labeled_slider(ui, "Size (M)", &mut spot.size, 0.4..=2.5, false);
        labeled_slider(ui, "Torn apart", &mut spot.shear, 0.0..=1.0, false);
        section_label(ui, "FIELD LINES");
        field_controls(ui, &mut self.now.flow.lines);
        section_label(ui, "LIGHT");
        chips(ui, |ui| {
            for (name, slow) in [("Takes its Time", true), ("Takes None", false)] {
                if chip(ui, name, self.now.slow == slow) {
                    self.now.slow = slow;
                }
            }
        });
        labeled_slider(ui, "Time (M/s)", &mut self.now.speed, SPEED, true);
    }
}

fn field_controls(ui: &mut egui::Ui, lines: &mut FieldLines) {
    labeled_slider(ui, "Out", &mut lines.radial, -1.0..=1.0, false);
    labeled_slider(ui, "Up", &mut lines.vertical, -1.0..=1.0, false);
    labeled_slider(ui, "Around", &mut lines.around, -1.0..=1.0, false);
}

/// A card with three columns: what it is, here, and measured where anything was.
fn show_compared(ui: &mut egui::Ui, rows: &[[String; 3]]) {
    if rows.is_empty() {
        return;
    }
    let grey = Color32::from_rgb(146, 158, 178);
    let head = ["".to_owned(), "This gas".to_owned(), "Measured".to_owned()];
    let known = rows.iter().any(|row| row[2] != "-");
    card_frame().show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 2.5;
        for (index, row) in std::iter::once(&head).chain(rows).enumerate() {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&row[0]).size(10.0).color(grey));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let columns = [(&row[2], 72.0), (&row[1], 44.0)];
                    for &(text, width) in columns.iter().skip(usize::from(!known)) {
                        let text = RichText::new(text).size(10.0);
                        let text = if index == 0 {
                            text.color(grey)
                        } else {
                            text.monospace()
                        };
                        let layout = egui::Layout::right_to_left(egui::Align::Center);
                        ui.allocate_ui_with_layout(Vec2::new(width, 12.0), layout, |ui| {
                            ui.set_min_width(width);
                            ui.label(text);
                        });
                    }
                });
            });
        }
    });
}

impl Simulation for Radio {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.dragging = false;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.measured = None;
            self.drawn = None;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = choices(self.setup, self.scene);
        self.time = self.setup.of(&SCENES[self.scene]).at.unwrap_or(0.0);
        self.paused = false;
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button { button, pressed } => {
                self.dragging = pressed && button == MouseButton::Left;
            }
            Input::Cursor(x, y) => {
                if self.dragging
                    && let Some((px, py)) = canvas.cursor
                {
                    let now = &mut self.now;
                    now.seen_from = (now.seen_from + (y - py) * 0.25).clamp(1.0, 179.0);
                    now.roll = (now.roll - (x - px) * 0.25).rem_euclid(360.0);
                }
            }
            Input::Scroll(lines) => {
                let factor = libm::exp(-0.1 * f64::from(lines));
                self.now.field = (self.now.field * factor).clamp(40.0, 3000.0);
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.paused = !self.paused,
            Input::Key(KeyCode::KeyC) => self.time = 0.0,
            _ => {}
        }
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        if !self.paused && self.scene == FLARE {
            let after = self.time + f64::from(dt) * self.now.speed;
            self.time = after.rem_euclid(self.window());
        }
    }

    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let ppp = painter.pixels_per_point();
        let (side, corners) = places(canvas);
        let squares = corners.map(|[x, y]| {
            let corner = Pos2::new(x as f32, y as f32) / ppp;
            Rect::from_min_size(corner, Vec2::splat(side as f32 / ppp))
        });
        for square in squares {
            let edge = Stroke::new(1.0, Color32::from_rgb(26, 31, 41));
            painter.rect_stroke(square, 0.0, edge, egui::StrokeKind::Outside);
        }
        let now = &self.now;
        // For a length on the sky.
        let scale = squares[0].width() / now.field as f32;
        let title = |square: Rect, text: String| {
            let at = square.min + Vec2::new(12.0, 10.0);
            let colour = Color32::from_rgb(196, 206, 222);
            painter.text(
                at,
                Align2::LEFT_TOP,
                text,
                FontId::proportional(12.0),
                colour,
            );
        };
        // A bar for the scale.
        let bar = [500.0, 200.0, 100.0, 50.0, 20.0, 10.0];
        let bar = bar.into_iter().find(|bar| bar * 4.0 < now.field);
        let bar = bar.unwrap_or(10.0);
        let from = squares[0].left_bottom() + Vec2::new(14.0, -14.0);
        let white = Color32::from_rgb(220, 226, 236);
        let to = from + Vec2::new(bar as f32 * scale, 0.0);
        painter.line_segment([from, to], Stroke::new(2.0, white));
        let font = FontId::proportional(10.5);
        let above = from + Vec2::new(0.0, -5.0);
        painter.text(
            above,
            Align2::LEFT_BOTTOM,
            format!("{bar} µas"),
            font.clone(),
            white,
        );
        if self.scene == FLARE {
            title(squares[0], "In infrared light, sharp".to_owned());
            if let Some([slow, fast]) = &self.curves {
                let [curve, other] = if now.slow { [slow, fast] } else { [fast, slow] };
                let minutes = self.window() * SGR_A.second() / 60.0;
                let part = self.time / self.window();
                let flare = Flare {
                    curve,
                    other,
                    now: part,
                    minutes,
                };
                plots::draw(painter, squares[1], &flare);
            }
            return;
        }
        let waves = format!("At {:.0} GHz, sharp", now.frequency / 1e9);
        title(squares[0], waves);
        title(squares[1], format!("Through a beam of {:.0} µas", now.beam));
        // The beam itself, as such pictures have it.
        let radius = 0.5 * now.beam as f32 * scale;
        let at = squares[1].left_bottom() + Vec2::new(14.0 + radius, -14.0 - radius);
        painter.circle_stroke(at, radius, Stroke::new(1.2, white));
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        if self.scene == FLARE {
            ui.horizontal(|ui| {
                let text = if self.paused { "Play" } else { "Pause" };
                if ui.button(text).clicked() {
                    self.paused = !self.paused;
                }
                if ui.button("Start over").clicked() {
                    self.time = 0.0;
                }
            });
        }
        show_compared(ui, &self.compared());
        let now = &mut self.now;
        labeled_slider(ui, "Spin", &mut now.spin, -MAX_SPIN..=MAX_SPIN, false);
        labeled_slider(ui, "Seen from (°)", &mut now.seen_from, 1.0..=179.0, false);
        match self.scene {
            FLARE => self.spot_controls(ui),
            JET => self.jet_controls(ui),
            _ => self.flow_controls(ui),
        }

        section_label(ui, "TELESCOPE");
        let now = &mut self.now;
        if self.scene != FLARE {
            chips(ui, |ui| {
                for giga in [43.0, 86.0, 230.0, 345.0] {
                    let name = format!("{giga} GHz");
                    if chip(ui, &name, now.frequency == giga * 1e9) {
                        now.frequency = giga * 1e9;
                    }
                }
            });
            labeled_slider(ui, "Beam (µas)", &mut now.beam, 1.0..=100.0, true);
        }
        chips(ui, |ui| {
            for (name, lines) in [
                ("Only Light", Lines::None),
                ("Lines", Lines::Short),
                ("Streaks", Lines::Streaks),
            ] {
                if chip(ui, name, now.lines == lines) {
                    now.lines = lines;
                }
            }
        });
        labeled_slider(ui, "Exposure", &mut now.exposure, 0.1..=20.0, true);
        labeled_slider(ui, "Contrast", &mut now.contrast, 0.2..=1.5, false);

        section_label(ui, "THE HOLE");
        let hole = hole(self.scene);
        let facts: Facts = vec![
            ("Mass", format!("{:.3e} suns", hole.suns)),
            ("Distance", format!("{:.3e} pc", hole.parsecs)),
            ("G M / c³", duration(hole.second())),
        ];
        show_facts(ui, &facts);
        let text = match self.scene {
            FLARE => {
                "The spot is a ball of hot electrons on an orbit. Its size and heat are chosen. \
                 Measured: GRAVITY 2023."
            }
            JET => "The shape, the heat and the field of the jet are chosen.",
            _ => {
                "The gas was chosen so that it gives what was measured. Other gas does so too, \
                 and with other spins. Measured: Event Horizon Telescope."
            }
        };
        note(ui, text);
    }

    fn hint(&self) -> &'static str {
        if self.scene == FLARE {
            "Drag Turn · Scroll Zoom · Space Pause · C Start Over · H Hide UI"
        } else {
            "Drag Turn · Scroll Zoom · H Hide UI"
        }
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas)
    }

    /// Without the numbers from the graphics card, whose last digits depend on the driver.
    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "radio: {:?}", self.now);
        let _ = writeln!(out, "time: {:?}", self.time);
        let _ = writeln!(out, "paused: {}", self.paused);
    }
}
