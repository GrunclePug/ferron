//! Light, sound, heat and water on grids, in 2D and in 3D.
//!
//! [`Fields`] does what they all need, and there is a [`Stage`] for each kind.

mod bends;
mod canals;
mod changing;
mod fluid;
mod grid;
mod guides;
mod heat;
mod lasers;
mod light;
mod measure;
mod radio;
mod scenes;
mod seas;
mod slanted;
mod slit;
mod sound;
mod strong;
mod tweezers;
mod water;
mod whole;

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
const KNOBS: usize = 4;

const FLAT_HINT: &str = "Left Drag Pan · Right Drag Use Tool · Scroll Zoom · Space Pause · C Start Over · R Reset · H Hide UI";
const DEEP_HINT: &str = "Left Drag Orbit · Right Drag Use Tool · Scroll Zoom · Space Pause · C Start Over · R Reset · H Hide UI";

/// What was measured and what it should be, in every table and plot.
const MEASURED: Color32 = Color32::from_rgb(138, 200, 255);
const KNOWN: Color32 = Color32::from_rgb(255, 178, 92);

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FieldSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub seed: Option<u32>,
    /// Cells along the longest side.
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
    /// Along the longest side.
    cells: u32,
    /// What the sliders of the scene say.
    knobs: [f32; KNOBS],
    /// Which of the [`Preset::picks`].
    pick: usize,
    /// How many times as fast as normal.
    speed: f32,
    /// How strong weak fields look, or how much taller than usual water is drawn.
    bright: f32,
    /// Whether to show how strong the field is on average instead of the field.
    mean: bool,
    /// Where the sheet through a volume is, from 0 to 1.
    sheet: f32,
    /// Which of the [`Preset::tools`].
    tool: usize,
}

/// What the right mouse button does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    /// Make a wave, or warm something.
    Push,
    /// The opposite.
    Pull,
    /// Put something in the way.
    Draw,
    /// Take it away.
    Erase,
}

/// What the pointer did between two frames.
#[derive(Debug, Clone, Copy)]
struct Touch {
    from: Hand,
    to: Hand,
    /// Whether it is time for another wave. They would drown in each other if every frame made one.
    tap: bool,
    /// How long it took.
    time: f32,
}

/// The right button while it is down.
#[derive(Debug, Clone, Copy)]
struct Press {
    /// Where it was in the last frame, in pixels.
    at: DVec2,
    /// Where it made the last wave.
    tapped: DVec2,
    /// Seconds since then.
    since: f32,
    /// Whether it has done anything yet.
    fresh: bool,
}

/// A number in the panel.
#[derive(Debug, Clone, PartialEq)]
struct Fact {
    name: &'static str,
    value: String,
    /// What it should be, from a formula.
    known: Option<String>,
}

impl Fact {
    fn new(name: &'static str, value: impl Into<String>) -> Self {
        Self {
            name,
            value: value.into(),
            known: None,
        }
    }

    /// Something for which there is a formula.
    fn known(name: &'static str, value: impl Into<String>, known: impl Into<String>) -> Self {
        Self {
            known: Some(known.into()),
            ..Self::new(name, value)
        }
    }
}

/// Something to paint over the picture.
#[derive(Debug, Clone, PartialEq)]
enum Mark {
    Label(Vec3, String),
    /// Where something is measured.
    Dot(Vec3),
    Line(Vec<Vec3>, Color32),
}

/// Curves for the panel.
#[derive(Debug, Clone, Default, PartialEq)]
struct Plot {
    title: &'static str,
    curves: Vec<(Vec<[f32; 2]>, Color32)>,
    /// The lowest and highest value it shows, if that isn't what the curves need.
    range: Option<[f32; 2]>,
}

/// A field, with everything around it that a scene needs.
///
/// Before each picture it is asked to `listen` to what came back from the GPU, to follow what the
/// user chose and did, to take some steps, and after the picture to `watch` what to copy back.
trait Stage {
    /// What passes, if it isn't time.
    fn clock(&self) -> &'static str {
        "Time"
    }

    /// How long a step is.
    fn step_time(&self) -> f64;

    /// How much time has passed.
    fn time(&self) -> f64;

    fn steps(&self) -> u64;

    /// Follow the choices that don't need a new start.
    fn tune(&mut self, gpu: &GpuContext, now: &Choices) -> Result<()>;

    fn touch(&mut self, touch: Touch, tool: Tool, now: &Choices) -> Result<()>;

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()>;

    fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()>;

    fn watch(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder);

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas, camera: &Camera, now: &Choices);

    /// What was measured last.
    fn facts(&self, now: &Choices) -> Vec<Fact>;

    fn marks(&self, now: &Choices) -> Vec<Mark>;

    fn plot(&self, now: &Choices) -> Option<Plot>;
}

/// The scenes, with a camera and a clock.
pub struct Fields {
    setup: FieldSetup,
    scene: usize,
    now: Choices,
    view: View,
    clock: Clock,
    /// Steps to take before the next picture.
    due: u32,
    press: Option<Press>,
    /// What the pointer did since the last picture.
    touches: Vec<Touch>,
    /// How many of them there were so far.
    touched: u32,
    /// Built by the first draw, and again when it has to start over.
    stage: Option<Box<dyn Stage>>,
    /// The choices that it follows.
    tuned: Option<Choices>,
}

impl Fields {
    pub fn new(setup: FieldSetup) -> Self {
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
            press: None,
            touches: vec![],
            touched: 0,
            stage: None,
            tuned: None,
        }
    }

    /// What the scene was asked to start with, if this is the one.
    fn own(setup: FieldSetup, scene: usize) -> FieldSetup {
        if setup.scene == Some(SCENES[scene].slug) {
            setup
        } else {
            FieldSetup::default()
        }
    }

    /// What a scene starts with.
    fn choices(setup: FieldSetup, scene: usize) -> Choices {
        let setup = Self::own(setup, scene);
        let preset = &PRESETS[scene];
        let [least, usual, most] = preset.cells;
        Choices {
            seed: setup.seed.unwrap_or(1),
            cells: preset.allowed(setup.cells.unwrap_or(usual).clamp(least, most)),
            knobs: std::array::from_fn(|i| preset.knobs.get(i).map_or(0.0, |knob| knob.start)),
            pick: 0,
            speed: setup.speed.unwrap_or(1.0),
            bright: 1.0,
            mean: preset.mean_first,
            sheet: preset.sheet.unwrap_or(0.0),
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

    /// Simulated time in a second.
    fn pace(&self) -> f32 {
        self.now.speed * self.preset().pace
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
            // Some scenes measure things that take time.
            stage.listen(gpu, true)?;
            gpu.wait_idle()?;
            left -= steps;
        }
        Ok(stage)
    }

    /// Bring the field up to date and draw it.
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
        if self.tuned != Some(self.now) {
            stage.tune(gpu, &self.now)?;
            self.tuned = Some(self.now);
        }
        let (tool, _) = PRESETS[self.scene].tools[self.now.tool];
        for touch in self.touches.drain(..) {
            stage.touch(touch, tool, &self.now)?;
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
    fn follow(&mut self, dt: f32, canvas: &Canvas) {
        let (Some(press), Some((x, y))) = (&mut self.press, canvas.cursor) else {
            return;
        };
        let at = DVec2::new(x, y);
        press.since += dt;
        // Far enough away for a wave of its own, or long enough after the last one.
        let far = (at - press.tapped).length() > f64::from(canvas.height) * 0.03;
        let tap = press.fresh || far || press.since > 0.5;
        if tap {
            (press.tapped, press.since, press.fresh) = (at, 0.0, false);
        }
        let hand = |at| self.view.under(canvas, Grab::still(at));
        // Frames may go by without a picture, but not for ever.
        if self.touches.len() < 256 {
            self.touches.push(Touch {
                from: hand(press.at),
                to: hand(at),
                tap,
                time: dt,
            });
            self.touched += 1;
        }
        press.at = at;
    }

    fn show_facts(&self, ui: &mut egui::Ui) {
        let Some(stage) = &self.stage else {
            return;
        };
        let preset = self.preset();
        let mut facts = vec![Fact::new(stage.clock(), preset.time.show(stage.time()))];
        facts.extend(stage.facts(&self.now));
        let grey = Color32::from_rgb(146, 158, 178);
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            let wide = ui.available_width();
            let small = |text: &str, colour| RichText::new(text).size(9.0).color(colour);
            let column = |ui: &mut egui::Ui, text: RichText| {
                let size = egui::Vec2::new(wide * 0.27, 11.0);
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
                        column(ui, small("Formula", KNOWN));
                        column(ui, small("Measured", MEASURED));
                    });
                });
            }
            for Fact { name, value, known } in &facts {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(*name).size(10.0).color(grey));
                    let number = |text: &str| RichText::new(text).monospace().size(10.0);
                    let layout = egui::Layout::right_to_left(egui::Align::Center);
                    ui.with_layout(layout, |ui| {
                        if formulas {
                            column(ui, number(known.as_deref().unwrap_or_default()));
                        }
                        column(ui, number(value));
                    });
                });
            }
        });
        if let Some(plot) = stage.plot(&self.now) {
            show_plot(ui, &plot);
        }
    }
}

/// Draw curves over each other in a small box.
fn show_plot(ui: &mut egui::Ui, plot: &Plot) {
    section_label(ui, plot.title);
    let size = egui::Vec2::new(ui.available_width(), 74.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(255, 255, 255, 7));
    let points = || plot.curves.iter().flat_map(|(points, _)| points);
    let ends = |axis: usize| {
        let start = [f32::INFINITY, f32::NEG_INFINITY];
        points().fold(start, |[low, high], at| {
            [low.min(at[axis]), high.max(at[axis])]
        })
    };
    let [left, right] = ends(0);
    let [low, high] = plot.range.unwrap_or_else(|| ends(1));
    if right <= left || high <= low {
        return;
    }
    let inside = rect.shrink2(egui::Vec2::new(4.0, 6.0));
    for (points, colour) in &plot.curves {
        let line = points
            .iter()
            .map(|[x, y]| {
                egui::Pos2::new(
                    inside.left() + inside.width() * (x - left) / (right - left),
                    inside.bottom() - inside.height() * (y - low) / (high - low),
                )
            })
            .collect();
        painter.line(line, Stroke::new(1.3, *colour));
    }
}

impl Simulation for Fields {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn parts(&self) -> &'static [(&'static str, &'static str)] {
        &PARTS
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.press = None;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = Self::choices(self.setup, self.scene);
        self.view = self.preset().view();
        self.clock = Clock::new(self.preset().steps);
        self.press = None;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Right,
                pressed: true,
            } => {
                self.press = canvas.cursor.map(|(x, y)| Press {
                    at: DVec2::new(x, y),
                    tapped: DVec2::new(x, y),
                    since: 0.0,
                    fresh: true,
                });
            }
            Input::Button {
                button: MouseButton::Right,
                pressed: false,
            } => self.press = None,
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.clock.paused = !self.clock.paused,
            Input::Key(KeyCode::KeyN) => {
                self.now.seed = self.now.seed.wrapping_add(1);
                self.restart();
            }
            Input::Key(KeyCode::KeyC) => self.restart(),
            _ => self.view.input(input, canvas),
        }
    }

    fn step(&mut self, dt: f32, canvas: &Canvas) {
        self.follow(dt, canvas);
        let pace = self.pace();
        let Some(stage) = &self.stage else {
            return;
        };
        let due = self.clock.pass(dt, pace, stage.step_time() as f32);
        // Frames may go by without a picture.
        self.due = (self.due + due).min(self.clock.most);
    }

    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let Some(stage) = &self.stage else {
            return;
        };
        let on_canvas = |place: Vec3| self.view.on_canvas(canvas, place);
        for mark in stage.marks(&self.now) {
            match mark {
                Mark::Label(place, text) => {
                    let Some(at) = on_canvas(place) else {
                        continue;
                    };
                    let font = FontId::proportional(11.0);
                    let at = at + egui::Vec2::new(8.0, -8.0);
                    for (shift, colour) in [
                        (1.0, Color32::from_black_alpha(190)),
                        (0.0, Color32::from_rgb(226, 234, 246)),
                    ] {
                        let at = at + egui::Vec2::splat(shift);
                        painter.text(at, Align2::LEFT_CENTER, &text, font.clone(), colour);
                    }
                }
                Mark::Dot(place) => {
                    if let Some(at) = on_canvas(place) {
                        painter.circle(
                            at,
                            3.5,
                            MEASURED,
                            Stroke::new(1.5, Color32::from_black_alpha(200)),
                        );
                    }
                }
                Mark::Line(places, colour) => {
                    let points: Vec<_> = places.into_iter().filter_map(on_canvas).collect();
                    painter.line(points, Stroke::new(1.4, colour));
                }
            }
        }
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
            if preset.random && ui.button("New start").clicked() {
                self.now.seed = self.now.seed.wrapping_add(1);
                restart = true;
            }
        });
        if !preset.picks.is_empty() {
            restart |= choose(ui, preset.picks.iter().copied(), &mut self.now.pick);
        }
        for (knob, value) in preset.knobs.iter().zip(&mut self.now.knobs) {
            let [least, most] = knob.range;
            let moved = if knob.whole {
                let mut count = *value as u32;
                let range = least as u32..=most as u32;
                let moved = labeled_slider(ui, knob.name, &mut count, range, knob.log);
                *value = count as f32;
                moved
            } else {
                labeled_slider(ui, knob.name, value, least..=most, knob.log)
            };
            restart |= moved && !knob.live;
        }

        section_label(ui, preset.measures);
        self.show_facts(ui);

        section_label(ui, "RIGHT BUTTON");
        let tools = preset.tools.iter().map(|&(_, name)| name);
        choose(ui, tools, &mut self.now.tool);

        section_label(ui, "VIEW");
        let now = &mut self.now;
        labeled_slider(ui, "Speed", &mut now.speed, 0.05..=10.0, true);
        labeled_slider(ui, preset.bright, &mut now.bright, 0.1..=10.0, true);
        if preset.sheet.is_some() {
            labeled_slider(ui, "Sheet", &mut now.sheet, 0.0..=1.0, false);
        }
        if let Some(name) = preset.mean {
            checkbox(ui, &mut now.mean, name);
        }
        let [least, _, most] = preset.cells;
        let before = now.cells;
        labeled_slider(ui, "Cells", &mut now.cells, least..=most, true);
        now.cells = preset.allowed(now.cells);
        restart |= now.cells != before;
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
        let _ = writeln!(out, "fields: {:?}", self.now);
        if let Some(stage) = &self.stage {
            let _ = writeln!(out, "steps: {}", stage.steps());
            let _ = writeln!(out, "time: {}", stage.time());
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
