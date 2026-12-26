//! Magnetised gas: in the plane and in space, slow and about as fast as light, and around a black
//! hole that turns.
//!
//! [`Plasmas`] has the panel, the camera and the clock. A [`Run`] is the gas of one scene, with
//! what was measured and what draws it.

mod boxes;
mod holes;
mod run;
mod scenes;
mod story;
mod telescope;

use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::{Align2, Color32, FontId, Painter, Pos2, RichText, Stroke, Vec2};
use ferron_core::glam::{DVec2, Vec3};
use ferron_gpu::GpuContext;
use ferron_plasma::{Hole, Poke, World};
use ferron_view::camera::Camera;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clock::Clock;
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, Hand, View};
use super::widgets::{card_frame, checkbox, chip, labeled_slider, section_label};
use run::Run;
use scenes::{PRESETS, Preset, SCENES, Sight};
use story::Curve;

/// Most sliders that a scene has of its own.
const KNOBS: usize = 5;

const FLAT_HINT: &str = "Left Drag Pan · Right Drag Use Tool · Scroll Zoom · Space Pause · C Start Over · R Reset · H Hide UI";
const DEEP_HINT: &str = "Left Drag Orbit · Right Drag Use Tool · Scroll Zoom · Space Pause · C Start Over · R Reset · H Hide UI";

/// What was measured and what it should be, in every table and plot.
const MEASURED: Color32 = Color32::from_rgb(138, 200, 255);
const KNOWN: Color32 = Color32::from_rgb(255, 178, 92);

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlasmaSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub seed: Option<u32>,
    /// Cells along the longest side, or along the radius.
    pub cells: Option<u32>,
    /// How the hole turns, from -1 to 1.
    pub spin: Option<f32>,
    /// How strong the field is, as the scene has it.
    pub field: Option<f32>,
    /// How many times as fast as normal.
    pub speed: Option<f32>,
    /// How much time has passed when it opens, in the unit of the scene.
    pub ahead: Option<f32>,
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    /// For what is random.
    seed: u32,
    /// Along the longest side, or along the radius.
    cells: u32,
    /// What the sliders of the scene say.
    knobs: [f32; KNOBS],
    /// Whether slopes in cells are curved.
    curved: bool,
    /// How many times as fast as normal.
    speed: f32,
    /// Which of the [`Preset::sights`].
    sight: usize,
    /// Which of the [`Preset::looks`].
    look: usize,
    /// Whether streaks go along the motion instead of the field.
    motion: bool,
    /// How strong the streaks are, from 0 to 1.
    streaks: f32,
    /// How much fog there is in space.
    fog: f32,
    /// Where a cut is, from 0 to 1.
    place: f32,
    /// Which of the [`Preset::tools`].
    tool: usize,
}

/// What the right mouse button does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    /// Take the gas along.
    Stir,
    Heat,
    /// Make it denser.
    Gas,
    /// Add rings of field.
    Rings,
}

/// The right button while it is down.
#[derive(Debug, Clone, Copy)]
struct Press {
    /// Where it was in the last frame, in pixels.
    at: DVec2,
    /// Where it made the last ring of field.
    ring: Option<DVec2>,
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

/// The scenes, with a camera and a clock.
pub struct Plasmas {
    setup: PlasmaSetup,
    scene: usize,
    now: Choices,
    view: View,
    clock: Clock,
    /// Steps to take before the next picture.
    due: u32,
    press: Option<Press>,
    /// What was done to the gas since the last picture, and how often so far.
    pokes: Vec<Poke>,
    poked: u32,
    /// Built by the first draw, and again when it has to start over.
    run: Option<Run>,
}

impl Plasmas {
    pub fn new(setup: PlasmaSetup) -> Self {
        let own = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        let preset = &PRESETS[scene];
        Self {
            setup,
            scene,
            now: Self::choices(setup, scene),
            view: preset.view(0),
            clock: Clock::new(preset.steps),
            due: 0,
            press: None,
            pokes: vec![],
            poked: 0,
            run: None,
        }
    }

    /// What the scene was asked to start with, if this is the one.
    fn own(setup: PlasmaSetup, scene: usize) -> PlasmaSetup {
        if setup.scene == Some(SCENES[scene].slug) {
            setup
        } else {
            PlasmaSetup::default()
        }
    }

    /// What a scene starts with.
    fn choices(setup: PlasmaSetup, scene: usize) -> Choices {
        let setup = Self::own(setup, scene);
        let preset = &PRESETS[scene];
        let [least, usual, most] = preset.cells;
        let mut knobs = [0.0; KNOBS];
        for (value, knob) in knobs.iter_mut().zip(preset.knobs) {
            let asked = match knob.name {
                scenes::SPIN => setup.spin,
                scenes::FIELD => setup.field,
                _ => None,
            };
            let [low, high] = knob.range;
            *value = asked.unwrap_or(knob.start).clamp(low, high);
        }
        Choices {
            seed: setup.seed.unwrap_or(1),
            cells: setup.cells.unwrap_or(usual).clamp(least, most),
            knobs,
            curved: false,
            speed: setup.speed.unwrap_or(1.0),
            sight: 0,
            look: 0,
            motion: false,
            streaks: preset.streaks,
            fog: 1.0,
            place: preset.place,
            tool: 0,
        }
    }

    fn preset(&self) -> &'static Preset {
        &PRESETS[self.scene]
    }

    fn restart(&mut self) {
        self.run = None;
        self.due = 0;
        self.clock.owed = 0.0;
        self.pokes.clear();
        self.poked = 0;
    }

    /// Simulated time in a second.
    fn pace(&self) -> f32 {
        self.now.speed * self.preset().pace
    }

    /// The camera, moved so that what it looks at is in the free part of the canvas.
    fn framed(&self, canvas: &Canvas) -> View {
        let mut view = self.view.clone();
        if self.preset().telescope
            && let Camera::Flat { centre, height } = &mut view.camera
        {
            let [_, right] = telescope::places(canvas).1;
            let middle = right[0] as f32 + 0.5 * telescope::places(canvas).0 as f32;
            centre.x -= (middle - 0.5 * canvas.width as f32) * *height / canvas.height as f32;
        }
        view
    }

    /// Set the scene up, and let time pass that should have passed when it opens.
    fn build(&self, gpu: &GpuContext) -> Result<Run> {
        let preset = self.preset();
        let slug = SCENES[self.scene].slug;
        let mut run =
            Run::new(gpu, preset, &self.now).with_context(|| format!("set up the scene {slug}"))?;
        let ahead = Self::own(self.setup, self.scene).ahead.unwrap_or(0.0);
        let until = f64::from(ahead) / preset.time.size;
        while run.story.time() < until {
            let left = (until - run.story.time()) / run.story.step().max(1e-12);
            let steps = libm::ceil(left).clamp(1.0, f64::from(preset.steps)) as u32;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            run.encode(gpu, &mut encoder, steps);
            run.watch(gpu, &mut encoder);
            gpu.queue.submit(Some(encoder.finish()));
            run.listen(gpu, true)?;
            gpu.wait_idle()?;
        }
        Ok(run)
    }

    /// Bring the gas up to date and draw it.
    fn render(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        if self.run.is_none() {
            self.run = Some(self.build(target.gpu)?);
        }
        let view = self.framed(canvas);
        let preset = self.preset();
        let run = self.run.as_mut().expect("built above if missing");
        run.listen(target.gpu, target.patient)?;
        run.tune(preset, &self.now);
        for poke in self.pokes.drain(..) {
            run.poke(target.gpu, target.encoder, poke);
        }
        run.encode(target.gpu, target.encoder, std::mem::take(&mut self.due));
        run.draw(target, canvas, &view.camera, preset, &self.now)
    }

    /// Where a hand is in the world: on the cut that is shown, or in space on the plane across the
    /// axis of a hole, or as deep as the middle of a box.
    fn touched(&self, hand: Hand, world: &World) -> Option<Vec3> {
        let preset = self.preset();
        let (sight, ..) = preset.sights[self.now.sight];
        let Hand { at, along, .. } = hand;
        let meets = |middle: Vec3, normal: Vec3| {
            let far = (middle - at).dot(normal) / along.dot(normal);
            (far.is_finite() && far > 0.0).then(|| at + along * far)
        };
        match (sight, *world) {
            (Sight::Plane, World::Flat { cells, spacing, .. }) => {
                let deep = self.now.place * cells[2] as f32 * spacing as f32;
                Some(at.with_z(if cells[2] > 1 { deep } else { 0.0 }))
            }
            (Sight::Side, _) => {
                let angle = self.angle();
                let (sin, cos) = (libm::sinf(angle), libm::cosf(angle));
                Some(Vec3::new(at.x * cos, at.y, -at.x * sin))
            }
            (Sight::Above, _) => Some(Vec3::new(at.x, 0.0, -at.y)),
            (_, World::Flat { cells, spacing, .. }) => {
                let size = cells.map(|cells| cells as f32 * spacing as f32);
                let inside = (0..3).all(|axis| size[axis] > 0.0);
                let middle = 0.5 * Vec3::from_array(size);
                meets(middle, along).filter(|_| inside)
            }
            (_, World::Hole(Hole { outer, .. })) => {
                let low = meets(Vec3::ZERO, Vec3::Y);
                low.filter(|at| at.length() < outer as f32)
                    .or_else(|| meets(Vec3::ZERO, along))
            }
        }
    }

    /// How far the cut through the axis of a hole is turned.
    fn angle(&self) -> f32 {
        self.now.place * std::f32::consts::PI
    }

    /// Follow the pointer while the right button is down.
    fn follow(&mut self, dt: f32, canvas: &Canvas) {
        let (Some(press), Some((x, y)), Some(run)) = (self.press, canvas.cursor, &self.run) else {
            return;
        };
        let to = DVec2::new(x, y);
        let view = self.framed(canvas);
        let world = run.world();
        let place = |at| {
            let hand = view.under(canvas, Grab::still(at));
            Some((self.touched(hand, &world)?, hand.along))
        };
        let (Some((from, _)), Some((at, along))) = (place(press.at), place(to)) else {
            return;
        };
        let preset = self.preset();
        let (tool, _) = preset.tools[self.now.tool];
        // Rings follow each other at a distance.
        let apart = f64::from(canvas.height) * 0.06;
        let ring = press.ring.is_none_or(|last| (to - last).length() > apart);
        let ring = tool == Tool::Rings && ring;
        let poke = if ring || tool != Tool::Rings {
            let across = match preset.sights[self.now.sight].0 {
                Sight::Plane => Vec3::Z,
                Sight::Side => {
                    let angle = self.angle();
                    Vec3::new(libm::sinf(angle), 0.0, libm::cosf(angle))
                }
                Sight::Above => Vec3::Y,
                Sight::Space => -along,
            };
            // As fast as the hand on the clock of the gas, but not faster than makes sense there.
            let rate = (at - from) / (dt * self.pace()).max(1e-9);
            let push = rate.clamp_length_max(preset.reach.fastest);
            Some(preset.poke(&world, tool, [at, push, across], dt))
        } else {
            None
        };
        // Frames may go by without a picture, but not for ever.
        if let Some(poke) = poke
            && self.pokes.len() < 64
        {
            self.pokes.push(poke);
            self.poked += 1;
        }
        self.press = Some(Press {
            at: to,
            ring: if ring { Some(to) } else { press.ring },
        });
    }

    fn show_facts(&self, ui: &mut egui::Ui) {
        let Some(run) = &self.run else {
            return;
        };
        let preset = self.preset();
        let mut facts = vec![Fact::new("Time", preset.time.show(run.story.time()))];
        facts.extend((preset.facts)(run, &self.now));
        let grey = Color32::from_rgb(146, 158, 178);
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            let wide = ui.available_width();
            let small = |text: &str, colour| RichText::new(text).size(9.0).color(colour);
            let column = |ui: &mut egui::Ui, text: RichText| {
                let size = Vec2::new(wide * 0.27, 11.0);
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
                        column(ui, small(preset.known, KNOWN));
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
        for (title, curves) in (preset.plots)(run, &self.now) {
            show_plot(ui, title, &curves);
        }
    }

    fn view_controls(&mut self, ui: &mut egui::Ui) {
        let preset = self.preset();
        let now = &mut self.now;
        if preset.sights.len() > 1 {
            let names = preset.sights.iter().map(|(_, name, _)| *name);
            if choose(ui, names, &mut now.sight) {
                self.view = preset.view(now.sight);
            }
        }
        choose(ui, preset.looks.iter().map(|look| look.name), &mut now.look);
        labeled_slider(ui, "Speed", &mut now.speed, 0.05..=10.0, true);
        let (sight, ..) = preset.sights[now.sight];
        if sight == Sight::Space {
            labeled_slider(ui, "Fog", &mut now.fog, 0.05..=10.0, true);
        } else {
            labeled_slider(ui, "Streaks", &mut now.streaks, 0.0..=1.0, false);
            let solid = preset.sights.len() > 1;
            if solid && sight != Sight::Above {
                labeled_slider(ui, "Cut", &mut now.place, 0.0..=1.0, false);
            }
        }
        let lines = if sight == Sight::Space {
            "Threads along the motion"
        } else {
            "Streaks along the motion"
        };
        checkbox(ui, &mut now.motion, lines);
    }
}

/// Draw curves over each other in a small box.
fn show_plot(ui: &mut egui::Ui, title: &str, curves: &[Curve]) {
    section_label(ui, title);
    let size = Vec2::new(ui.available_width(), 62.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(255, 255, 255, 7));
    let points = || curves.iter().flat_map(|curve| &curve.points);
    let ends = |axis: usize| {
        let start = [f32::INFINITY, f32::NEG_INFINITY];
        points().fold(start, |[low, high], at| {
            [low.min(at[axis]), high.max(at[axis])]
        })
    };
    let ([left, right], [low, high]) = (ends(0), ends(1));
    if right <= left || high <= low {
        return;
    }
    let inside = rect.shrink2(Vec2::new(4.0, 6.0));
    for curve in curves {
        let line = curve
            .points
            .iter()
            .map(|[x, y]| {
                Pos2::new(
                    inside.left() + inside.width() * (x - left) / (right - left),
                    inside.bottom() - inside.height() * (y - low) / (high - low),
                )
            })
            .collect();
        painter.line(line, Stroke::new(1.3, curve.colour));
    }
    let mut right = rect.right() - 5.0;
    for curve in curves.iter().rev().filter(|curve| !curve.name.is_empty()) {
        let font = FontId::proportional(9.0);
        let at = Pos2::new(right, rect.top() + 3.0);
        let place = painter.text(at, Align2::RIGHT_TOP, curve.name, font, curve.colour);
        right = place.left() - 7.0;
    }
}

impl Simulation for Plasmas {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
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
        self.view = self.preset().view(0);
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
                    ring: None,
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
        let Some(run) = &self.run else {
            return;
        };
        let step = run.story.step().max(1e-12) as f32;
        let due = self.clock.pass(dt, pace, step);
        // Frames may go by without a picture.
        self.due = (self.due + due).min(self.clock.most);
    }

    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        if let Some(run) = &self.run
            && self.preset().telescope
        {
            run.label(painter, canvas, &self.now);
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
        for (knob, value) in preset.knobs.iter().zip(&mut self.now.knobs) {
            let [least, most] = knob.range;
            let moved = labeled_slider(ui, knob.name, value, least..=most, knob.log);
            restart |= moved && !knob.live;
        }

        section_label(ui, preset.measures);
        self.show_facts(ui);

        section_label(ui, "RIGHT BUTTON");
        let tools = preset.tools.iter().map(|&(_, name)| name);
        choose(ui, tools, &mut self.now.tool);

        section_label(ui, "VIEW");
        self.view_controls(ui);
        let now = &mut self.now;
        let [least, _, most] = preset.cells;
        restart |= labeled_slider(ui, "Cells", &mut now.cells, least..=most, true);
        restart |= checkbox(ui, &mut now.curved, "Curved slopes in cells").changed();
        let note = RichText::new(preset.note)
            .size(9.5)
            .color(Color32::from_rgb(128, 140, 160));
        ui.label(note);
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
        let again = Target {
            gpu,
            dlss,
            encoder: &mut *encoder,
            view,
            format,
            patient,
        };
        self.render(again, canvas)?;
        if let Some(run) = &mut self.run {
            run.watch(gpu, encoder);
        }
        Ok(())
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        if self.run.is_none() {
            return self.render(target, canvas);
        }
        let view = self.framed(canvas);
        let preset = self.preset();
        let run = self.run.as_mut().expect("it is there");
        run.draw(target, canvas, &view.camera, preset, &self.now)
    }

    /// Without the numbers from the graphics card, whose last digits depend on the driver.
    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "plasma: {:?}", self.now);
        if let Some(run) = &self.run {
            let _ = writeln!(out, "steps: {}", run.steps());
        }
        let _ = writeln!(out, "pokes: {}", self.poked);
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}

/// A row of chips, one of which is on. Returns whether that changed.
fn choose<'a>(ui: &mut egui::Ui, names: impl Iterator<Item = &'a str>, chosen: &mut usize) -> bool {
    let before = *chosen;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(2.5);
        ui.spacing_mut().button_padding = Vec2::new(5.0, 2.2);
        for (i, name) in names.enumerate() {
            if chip(ui, name, *chosen == i) {
                *chosen = i;
            }
        }
    });
    *chosen != before
}
