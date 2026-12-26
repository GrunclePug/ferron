//! Single photons, matter waves, and atoms with light.
//!
//! [`Quantum`] does what all scenes need, and there is a [`Stage`] for each kind.

mod atoms;
mod bench;
mod corral;
mod insets;
mod matter;
mod meeting;
mod models;
mod photon;
mod scenes;
mod shells;
mod strip;
mod studies;

use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::{Align2, Color32, FontId, Painter, RichText, Stroke};
use ferron_core::glam::{DVec2, Vec3};
use ferron_gpu::GpuContext;
use ferron_view::camera::Camera;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clock::Clock;
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, Hand, View};
use super::widgets::{card_frame, checkbox, chip, labeled_slider, section_label};
use scenes::{PARTS, PRESETS, Preset, SCENES};

/// Most sliders that a scene has of its own.
const KNOBS: usize = 5;

const FLAT_HINT: &str = "Left Drag Pan · Right Drag Use Tool · Scroll Zoom · Space Pause · C Start Over · R Reset · H Hide UI";
const DEEP_HINT: &str = "Left Drag Orbit · Right Drag Use Tool · Scroll Zoom · Space Pause · C Start Over · R Reset · H Hide UI";

/// What was measured and what it should be, in every table and plot.
const MEASURED: Color32 = Color32::from_rgb(138, 200, 255);
const KNOWN: Color32 = Color32::from_rgb(255, 178, 92);

/// Behind everything, in linear sRGB.
const NIGHT: [f32; 3] = [0.006, 0.008, 0.014];

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct QuantumSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub seed: Option<u32>,
    /// Cells along the longest side, for waves in space.
    pub cells: Option<u32>,
    /// How many times as fast as normal.
    pub speed: Option<f32>,
    /// How much time has passed when it opens, in seconds at normal speed.
    pub ahead: Option<f32>,
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    /// For what is random.
    seed: u32,
    /// Along the longest side, for waves in space.
    cells: u32,
    /// What the sliders of the scene say.
    knobs: [f32; KNOBS],
    /// Which of the [`Preset::picks`].
    pick: usize,
    /// Whether [`Preset::switch`] is on.
    on: bool,
    /// How many times as fast as normal.
    speed: f32,
    /// How bright weak light looks.
    bright: f32,
    /// Which of the [`Preset::tools`].
    tool: usize,
}

/// What the right mouse button does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    /// Move a thing, or lift the ground, or give light a push.
    Move,
    /// Dig a hole into the ground.
    Pull,
    /// Turn a thing.
    Turn,
    /// Take it away, or let light through.
    Remove,
    /// Put another one there, or cover something.
    Add,
    /// Look what is there.
    Look,
}

/// What the pointer did between two frames, with the right button down.
#[derive(Debug, Clone, Copy)]
struct Touch {
    at: Hand,
    /// Whether the button just went down.
    first: bool,
    /// Whether it just went up.
    last: bool,
}

/// A number in the panel.
#[derive(Debug, Clone, PartialEq)]
struct Fact {
    name: String,
    value: String,
    /// What it should be, from a formula.
    known: Option<String>,
}

impl Fact {
    fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: value.into(),
            known: None,
        }
    }

    /// Something for which there is a formula.
    fn known(name: impl Into<String>, value: impl Into<String>, known: impl Into<String>) -> Self {
        Self {
            known: Some(known.into()),
            ..Self::new(name, value)
        }
    }
}

/// Something to paint over the picture.
#[derive(Debug, Clone, PartialEq)]
enum Mark {
    /// Next to a place.
    Label(Vec3, String, Color32),
    /// Many, with this radius in pixels.
    Dots(Vec<Vec3>, f32, Color32),
    /// All between two corners.
    Sheet(Vec3, Vec3, Color32),
    /// Around a place, with this radius in pixels.
    Ring(Vec3, f32, Color32),
    /// With this width in pixels.
    Line(Vec<Vec3>, f32, Color32),
}

/// Curves for the panel.
#[derive(Debug, Clone, Default, PartialEq)]
struct Plot {
    title: String,
    curves: Vec<(Vec<[f32; 2]>, Color32)>,
    /// Points with an error to both sides: x, y and one standard deviation.
    points: Vec<([f32; 3], Color32)>,
    /// Bars from 0: x at the middle, height, and how wide they all are.
    bars: (Vec<[f32; 2]>, f32),
    /// The lowest and highest value along x and y, if that isn't what the curves need.
    across: Option<[f32; 2]>,
    range: Option<[f32; 2]>,
}

/// Something that goes on, with everything around it that a scene needs.
///
/// Before each picture it is asked to `listen` to what came back from the GPU, to follow what the
/// user chose and did, to take some steps, and after the picture to `watch` what to copy back.
trait Stage {
    /// How long a step is.
    fn step_time(&self) -> f64;

    /// How much time has passed.
    fn time(&self) -> f64;

    /// Follow the choices that don't need a new start.
    fn tune(&mut self, gpu: &GpuContext, now: &Choices) -> Result<()>;

    fn touch(&mut self, touch: Touch, tool: Tool, now: &Choices);

    /// Go on with other random numbers, if that is better than a new start.
    fn reseed(&mut self, _seed: u32) -> bool {
        false
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()>;

    fn listen(&mut self, _gpu: &GpuContext, _patient: bool) -> Result<()> {
        Ok(())
    }

    fn watch(&mut self, _gpu: &GpuContext, _encoder: &mut wgpu::CommandEncoder) {}

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas, camera: &Camera, now: &Choices);

    /// What was measured last.
    fn facts(&self, now: &Choices) -> Vec<Fact>;

    fn marks(&self, _now: &Choices) -> Vec<Mark> {
        vec![]
    }

    fn plots(&self, now: &Choices) -> Vec<Plot>;

    /// Pictures of its own in a corner of the canvas.
    fn paint(&self, _painter: &Painter, _area: egui::Rect, _now: &Choices) {}

    /// Controls that only it knows about.
    fn controls(&mut self, _ui: &mut egui::Ui, _tool: Tool, _now: &Choices) {}

    /// Numbers for tests that the facts round off.
    fn dump(&self, _out: &mut String) {}
}

/// The scenes, with a camera and a clock.
pub struct Quantum {
    setup: QuantumSetup,
    scene: usize,
    now: Choices,
    view: View,
    clock: Clock,
    /// Steps to take before the next picture.
    due: u32,
    /// Whether the right button is down, and whether it was in the last frame.
    down: [bool; 2],
    /// Where the pointer was last.
    last: DVec2,
    /// What the pointer did since the last picture.
    touches: Vec<Touch>,
    /// How many of them there were so far.
    touched: u32,
    /// Built by the first draw, and again when it has to start over.
    stage: Option<Box<dyn Stage>>,
    /// The choices that it follows.
    tuned: Option<Choices>,
}

impl Quantum {
    pub fn new(setup: QuantumSetup) -> Self {
        let own = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        let preset = &PRESETS[scene];
        Self {
            setup,
            scene,
            now: Self::choices(setup, scene),
            view: preset.view(),
            clock: Clock::new(preset.steps),
            due: 0,
            down: [false; 2],
            last: DVec2::ZERO,
            touches: vec![],
            touched: 0,
            stage: None,
            tuned: None,
        }
    }

    /// What the scene was asked to start with, if this is the one.
    fn own(setup: QuantumSetup, scene: usize) -> QuantumSetup {
        if setup.scene == Some(SCENES[scene].slug) {
            setup
        } else {
            QuantumSetup::default()
        }
    }

    /// What a scene starts with.
    fn choices(setup: QuantumSetup, scene: usize) -> Choices {
        let setup = Self::own(setup, scene);
        let preset = &PRESETS[scene];
        let cells = preset.cells.map_or(0, |[least, usual, most]| {
            let cells = setup.cells.unwrap_or(usual).clamp(least, most);
            preset.allowed(cells)
        });
        Choices {
            seed: setup.seed.unwrap_or(1),
            cells,
            knobs: std::array::from_fn(|i| preset.knobs.get(i).map_or(0.0, |knob| knob.start)),
            pick: 0,
            on: preset.switch.is_some_and(|(_, on)| on),
            speed: setup.speed.unwrap_or(1.0),
            bright: 1.0,
            tool: 0,
        }
    }

    fn preset(&self) -> &'static Preset {
        &PRESETS[self.scene]
    }

    fn restart(&mut self) {
        self.stage = None;
        self.due = 0;
        self.clock.owed = 0.0;
        self.touches.clear();
        self.touched = 0;
    }

    /// The same again with other random numbers.
    fn luck(&mut self) {
        self.now.seed = self.now.seed.wrapping_add(1);
        let seed = self.now.seed;
        if !self.stage.as_mut().is_some_and(|stage| stage.reseed(seed)) {
            self.restart();
        }
    }

    /// Set the scene up, and let time pass that should have passed when it opens.
    fn build(&self, gpu: &GpuContext) -> Result<Box<dyn Stage>> {
        let preset = self.preset();
        let mut stage = (preset.build)(gpu, &self.now)
            .with_context(|| format!("set up the scene {}", SCENES[self.scene].slug))?;
        stage.tune(gpu, &self.now)?;
        let ahead = Self::own(self.setup, self.scene).ahead.unwrap_or(0.0);
        let mut left = (f64::from(ahead * preset.pace) / stage.step_time()).round() as u32;
        while left > 0 {
            let steps = left.min(preset.steps);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            stage.encode(gpu, &mut encoder, steps)?;
            stage.watch(gpu, &mut encoder);
            gpu.queue.submit(Some(encoder.finish()));
            stage.listen(gpu, true)?;
            left -= steps;
        }
        Ok(stage)
    }

    /// Bring the scene up to date and draw it.
    fn render(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let Target {
            gpu,
            dlss,
            encoder,
            view,
            format,
            patient,
        } = target;
        if self.stage.is_none() {
            self.stage = Some(self.build(gpu)?);
            self.tuned = Some(self.now);
        }
        let stage = self.stage.as_mut().expect("built above if missing");
        stage.listen(gpu, patient)?;
        let (tool, _) = PRESETS[self.scene].tools[self.now.tool];
        for touch in self.touches.drain(..) {
            stage.touch(touch, tool, &self.now);
        }
        if self.tuned != Some(self.now) {
            stage.tune(gpu, &self.now)?;
            self.tuned = Some(self.now);
        }
        stage.encode(gpu, encoder, std::mem::take(&mut self.due))?;
        let target = Target {
            gpu,
            dlss,
            encoder,
            view,
            format,
            patient,
        };
        stage.draw(target, canvas, &self.view.camera, &self.now);
        Ok(())
    }

    /// Follow the pointer while the right button is down.
    fn follow(&mut self, canvas: &Canvas) {
        let [down, before] = self.down;
        self.down = [down, down];
        if let Some((x, y)) = canvas.cursor {
            self.last = DVec2::new(x, y);
        }
        // Frames may go by without a picture, but not for ever.
        if (down || before) && self.touches.len() < 256 {
            self.touches.push(Touch {
                at: self.view.under(canvas, Grab::still(self.last)),
                first: down && !before,
                last: !down,
            });
            self.touched += 1;
        }
    }

    fn show_facts(&self, ui: &mut egui::Ui) {
        let Some(stage) = &self.stage else {
            return;
        };
        let mut facts = vec![];
        if let Some(time) = self.preset().time {
            facts.push(Fact::new("Time", time.show(stage.time())));
        }
        facts.extend(stage.facts(&self.now));
        let grey = Color32::from_rgb(146, 158, 178);
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            let wide = ui.available_width();
            let small = |text: &str, colour| RichText::new(text).size(9.0).color(colour);
            let column = |ui: &mut egui::Ui, text: RichText, part: f32| {
                let size = egui::Vec2::new(wide * part, 11.0);
                let layout = egui::Layout::right_to_left(egui::Align::Center);
                ui.allocate_ui_with_layout(size, layout, |ui| {
                    ui.set_min_width(size.x);
                    ui.label(text);
                });
            };
            let formulas = facts.iter().any(|fact| fact.known.is_some());
            if formulas {
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        column(ui, small("Formula", KNOWN), 0.2);
                        column(ui, small("Measured", MEASURED), 0.38);
                    });
                });
            }
            for Fact { name, value, known } in &facts {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(name).size(10.0).color(grey));
                    let number = |text: &str| RichText::new(text).monospace().size(10.0);
                    let layout = egui::Layout::right_to_left(egui::Align::Center);
                    ui.with_layout(layout, |ui| {
                        if formulas {
                            column(ui, number(known.as_deref().unwrap_or_default()), 0.2);
                        }
                        column(ui, number(value), 0.38);
                    });
                });
            }
        });
        for plot in stage.plots(&self.now) {
            show_plot(ui, &plot);
        }
    }
}

/// Draw curves over each other in a small box.
fn show_plot(ui: &mut egui::Ui, plot: &Plot) {
    section_label(ui, &plot.title);
    let size = egui::Vec2::new(ui.available_width(), 82.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(255, 255, 255, 7));
    let (bars, wide) = &plot.bars;
    let places = || {
        let curves = plot.curves.iter().flat_map(|(points, _)| points).copied();
        let points = plot.points.iter().map(|([x, y, _], _)| [*x, *y]);
        let ends = bars
            .iter()
            .flat_map(|[x, y]| [[x - 0.5 * wide, 0.0], [x + 0.5 * wide, *y]]);
        curves.chain(points).chain(ends)
    };
    let ends = |axis: usize| {
        let start = [f32::INFINITY, f32::NEG_INFINITY];
        places().fold(start, |[low, high], at| {
            [low.min(at[axis]), high.max(at[axis])]
        })
    };
    let [left, right] = plot.across.unwrap_or_else(|| ends(0));
    let [low, high] = plot.range.unwrap_or_else(|| ends(1));
    if right <= left || high <= low {
        return;
    }
    let inside = rect.shrink2(egui::Vec2::new(4.0, 6.0));
    let on = |x: f32, y: f32| {
        egui::Pos2::new(
            inside.left() + inside.width() * (x - left) / (right - left),
            inside.bottom() - inside.height() * (y - low) / (high - low),
        )
    };
    for [x, y] in bars {
        let bar = egui::Rect::from_two_pos(on(x - 0.44 * wide, 0.0), on(x + 0.44 * wide, *y));
        painter.rect_filled(bar, 0.0, MEASURED.gamma_multiply(0.55));
    }
    for (points, colour) in &plot.curves {
        let line = points.iter().map(|[x, y]| on(*x, *y)).collect();
        painter.line(line, Stroke::new(1.3, *colour));
    }
    for ([x, y, error], colour) in &plot.points {
        let ends = [on(*x, y - error), on(*x, y + error)];
        painter.line_segment(ends, Stroke::new(1.0, *colour));
        painter.circle_filled(on(*x, *y), 1.8, *colour);
    }
}

impl Simulation for Quantum {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn parts(&self) -> &'static [(&'static str, &'static str)] {
        &PARTS
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.down = [false; 2];
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = Self::choices(self.setup, self.scene);
        self.view = self.preset().view();
        self.clock = Clock::new(self.preset().steps);
        self.down = [false; 2];
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Right,
                pressed,
            } => self.down[0] = pressed && canvas.cursor.is_some(),
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.clock.paused = !self.clock.paused,
            Input::Key(KeyCode::KeyN) => {
                self.luck();
            }
            Input::Key(KeyCode::KeyC) => self.restart(),
            _ => self.view.input(input, canvas),
        }
    }

    fn step(&mut self, dt: f32, canvas: &Canvas) {
        self.follow(canvas);
        let pace = self.now.speed * self.preset().pace;
        let Some(stage) = &self.stage else {
            return;
        };
        let due = self.clock.pass(dt, pace, stage.step_time() as f32);
        // Frames may go by without a picture.
        self.due = (self.due + due).min(self.clock.most);
    }

    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        // One line about what there is to see. The panel is to its right.
        let scale = painter.ctx().pixels_per_point();
        let [wide, high] = [canvas.width, canvas.height].map(|n| n as f32 / scale);
        let text = painter.layout(
            self.preset().says.to_owned(),
            FontId::proportional(12.0),
            Color32::from_rgb(206, 216, 232),
            (wide - 340.0).clamp(180.0, 620.0),
        );
        let at = egui::Pos2::new(18.0, 58.0);
        let back = egui::Rect::from_min_size(at, text.size()).expand2(egui::Vec2::new(8.0, 5.0));
        painter.rect_filled(back, 7.0, Color32::from_rgba_unmultiplied(8, 10, 15, 170));
        painter.galley(at, text, Color32::WHITE);

        let Some(stage) = &self.stage else {
            return;
        };
        let on_canvas = |place: Vec3| {
            let at = self.view.on_canvas(canvas, place)?;
            Some(egui::Pos2::new(at.x / scale, at.y / scale))
        };
        for mark in stage.marks(&self.now) {
            match mark {
                Mark::Label(place, text, colour) => {
                    let Some(at) = on_canvas(place) else {
                        continue;
                    };
                    let font = FontId::proportional(11.0);
                    for (shift, colour) in [(1.0, Color32::from_black_alpha(190)), (0.0, colour)] {
                        let at = at + egui::Vec2::splat(shift);
                        painter.text(at, Align2::CENTER_BOTTOM, &text, font.clone(), colour);
                    }
                }
                Mark::Dots(places, radius, colour) => {
                    let size = egui::Vec2::splat(2.0 * radius);
                    for at in places.into_iter().filter_map(on_canvas) {
                        painter.rect_filled(egui::Rect::from_center_size(at, size), 0.0, colour);
                    }
                }
                Mark::Sheet(from, to, colour) => {
                    if let (Some(from), Some(to)) = (on_canvas(from), on_canvas(to)) {
                        painter.rect_filled(egui::Rect::from_two_pos(from, to), 0.0, colour);
                    }
                }
                Mark::Ring(place, radius, colour) => {
                    if let Some(at) = on_canvas(place) {
                        painter.circle_stroke(at, radius, Stroke::new(1.5, colour));
                    }
                }
                Mark::Line(places, wide, colour) => {
                    let points: Vec<_> = places.into_iter().filter_map(on_canvas).collect();
                    painter.line(points, Stroke::new(wide, colour));
                }
            }
        }
        let area = egui::Rect::from_min_max(
            egui::Pos2::new(14.0, back.bottom() + 8.0),
            egui::Pos2::new(wide - 310.0, high - 44.0),
        );
        stage.paint(painter, area, &self.now);
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        let preset = self.preset();
        let mut restart = false;
        ui.horizontal(|ui| {
            let text = if self.clock.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.clock.paused = !self.clock.paused;
            }
            restart |= ui.button("Start over").clicked();
            if preset.random && ui.button("New luck").clicked() {
                self.luck();
            }
        });
        if !preset.picks.is_empty() {
            let picked = choose(ui, preset.picks.iter().copied(), &mut self.now.pick);
            restart |= picked && !preset.live_picks;
        }
        for (knob, value) in preset.knobs.iter().zip(&mut self.now.knobs) {
            let [least, most] = knob.range;
            let moved = if knob.whole {
                let mut count = *value as i32;
                let range = least as i32..=most as i32;
                let moved = labeled_slider(ui, knob.name, &mut count, range, knob.log);
                *value = count as f32;
                moved
            } else {
                labeled_slider(ui, knob.name, value, least..=most, knob.log)
            };
            restart |= moved && !knob.live;
        }
        if let Some((name, _)) = preset.switch {
            checkbox(ui, &mut self.now.on, name);
        }

        section_label(ui, preset.measures);
        self.show_facts(ui);

        section_label(ui, "RIGHT BUTTON");
        let tools = preset.tools.iter().map(|&(_, name)| name);
        choose(ui, tools, &mut self.now.tool);
        if let Some(stage) = &mut self.stage {
            stage.controls(ui, preset.tools[self.now.tool].0, &self.now);
        }

        section_label(ui, "VIEW");
        let now = &mut self.now;
        labeled_slider(ui, "Speed", &mut now.speed, 0.05..=10.0, true);
        labeled_slider(ui, "Brightness", &mut now.bright, 0.1..=10.0, true);
        if let Some([least, _, most]) = preset.cells {
            let before = now.cells;
            labeled_slider(ui, "Cells", &mut now.cells, least..=most, true);
            now.cells = preset.allowed(now.cells);
            restart |= now.cells != before;
        }
        if restart {
            self.restart();
        }
    }

    fn hint(&self) -> &'static str {
        match self.view.camera {
            Camera::Flat { .. } => FLAT_HINT,
            Camera::Orbit { .. } => DEEP_HINT,
        }
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let Target {
            gpu,
            dlss,
            encoder,
            view,
            format,
            patient,
        } = target;
        self.render(
            Target {
                gpu,
                dlss,
                encoder: &mut *encoder,
                view,
                format,
                patient,
            },
            canvas,
        )?;
        if let Some(stage) = &mut self.stage {
            stage.watch(gpu, encoder);
        }
        Ok(())
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let Some(stage) = &mut self.stage else {
            return self.render(target, canvas);
        };
        stage.draw(target, canvas, &self.view.camera, &self.now);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "quantum: {:?}", self.now);
        if let Some(stage) = &self.stage {
            let _ = writeln!(out, "time: {}", stage.time());
            stage.dump(out);
        }
        let _ = writeln!(out, "strokes: {}", self.touched);
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}

/// A row of chips, one of which is on. Returns whether that changed.
fn choose<'a>(ui: &mut egui::Ui, names: impl Iterator<Item = &'a str>, chosen: &mut usize) -> bool {
    let before = *chosen;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
        ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
        for (i, name) in names.enumerate() {
            if chip(ui, name, *chosen == i) {
                *chosen = i;
            }
        }
    });
    *chosen != before
}
