//! Airflow, smoke and fire, in 2D and in 3D.
//!
//! [`Flows`] is what the user sees. Every scene has a [`Stage`] that holds the air and knows how
//! to draw it.

mod light;
mod plume;
mod scenes;
mod wind;

use std::collections::VecDeque;
use std::fmt::Write as _;

use anyhow::Result;
use egui::{Color32, Painter, Pos2, RichText, Sense, Stroke};
use ferron_core::glam::{DVec2, Vec2, Vec3, Vec3Swizzles as _};
use ferron_gpu::GpuContext;
use ferron_photons::volume::scene::Eye;
use ferron_view::camera::{Camera, Picture};
use ferron_view::flow::FlowRenderer;
use ferron_view::smoke::SmokeRenderer;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clock::Clock;
use super::follow::{Follower, Shown};
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, Hand, View};
use super::widgets::{card_frame, checkbox, chip, labeled_slider, section_label};
use light::Lit;
use scenes::{PRESETS, Preset, SCENES};

/// Most steps in a frame.
const MAX_STEPS: u32 = 200;

/// Frames that the picture of the forces goes back.
const HISTORY: usize = 600;

const ORANGE: Color32 = Color32::from_rgb(255, 170, 90);
const BLUE: Color32 = Color32::from_rgb(110, 170, 255);

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AirSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    /// Cells along the longest side of the box.
    pub cells: Option<u32>,
    pub seed: Option<u32>,
    /// Simulated time in a second, in the units of the scene.
    pub speed: Option<f32>,
    /// Draw smoke in 3D the quick way, without following light through it.
    pub quick: bool,
    /// Show followed light as it comes, without ray reconstruction.
    pub raw: bool,
}

/// What stands in the wind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Obstacle {
    Nothing,
    Round,
    Square,
    Plate,
    Wing,
    Car,
}

/// What a picture shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Look {
    Speed,
    Swirls,
    Pressure,
    Smoke,
    Heat,
}

/// What the right button does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pointer {
    Blow,
    Draw,
    Erase,
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    seed: u32,
    /// Cells along the longest side of the box.
    cells: u32,
    /// Simulated time in a second.
    speed: f32,
    /// How little the air sticks to itself: speed times size divided by viscosity.
    reynolds: f32,
    /// How much more warm air wants to rise than viscosity and spreading heat hold it back.
    rayleigh: f32,
    obstacle: Obstacle,
    /// How far the obstacle is turned against the wind, in degrees.
    angle: f32,
    /// How much heat or fuel there is, where 1 is the usual amount.
    strength: f32,
    look: Look,
    /// Whether streaks show where the air goes.
    streaks: bool,
    /// Whether there is dust in the air.
    dust: bool,
    pointer: Pointer,
}

/// Where the right button points, in the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Touch {
    hand: Hand,
    /// Whether the button went down since the last frame.
    fresh: bool,
}

/// What a stage has to know.
#[derive(Debug, Clone, PartialEq)]
struct World {
    now: Choices,
    /// The lines that the user has drawn.
    strokes: Vec<[Vec2; 2]>,
    touch: Option<Touch>,
}

/// Names and values.
type Facts = Vec<(&'static str, String)>;

/// Two numbers for each of the last frames, and what they are.
struct Lines<'a> {
    names: [&'static str; 2],
    values: &'a VecDeque<[f32; 2]>,
}

/// Draws all of the scenes the quick way.
#[derive(Default)]
struct Brushes {
    flat: Option<FlowRenderer>,
    deep: Option<SmokeRenderer>,
}

/// The air of a scene.
trait Stage {
    /// Simulated time in a step.
    fn step_time(&self) -> f32;

    /// Read what the last frame left on the GPU.
    fn read(&mut self, gpu: &GpuContext) -> Result<()>;

    /// Take over what the user has changed, and record steps.
    fn advance(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        steps: u32,
    ) -> Result<()>;

    fn draw(
        &self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
        now: &Choices,
    );

    /// What light falls on, and the smoke that it goes through, if it can be followed in this scene.
    fn lit(&self) -> Option<(Lit, &wgpu::Buffer)> {
        None
    }

    /// What it has found, as names and values.
    fn facts(&self, now: &Choices) -> Facts;

    fn lines(&self) -> Option<Lines<'_>> {
        None
    }

    /// Lines to draw over the picture: from, to, colour and a name.
    fn arrows(&self) -> Vec<(Vec3, Vec3, Color32, &'static str)> {
        vec![]
    }
}

/// The scenes, with a camera and a clock.
pub struct Flows {
    setup: AirSetup,
    scene: usize,
    world: World,
    view: View,
    clock: Clock,
    /// Steps to take in the next draw.
    due: u32,
    /// Whether the right button is down, and where the pointer was in the last frame.
    held: bool,
    fresh: bool,
    before: Option<DVec2>,
    /// Created by the first draw.
    stage: Option<Box<dyn Stage>>,
    brushes: Brushes,
    light: Follower,
    /// Whether the user wants the quick way where light could be followed.
    quick: bool,
    /// Whether the air has moved since light was last followed.
    moved: bool,
}

impl Flows {
    pub fn new(setup: AirSetup) -> Self {
        let own = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        Self {
            setup,
            scene,
            world: World {
                now: Self::choices(setup, scene),
                strokes: vec![],
                touch: None,
            },
            view: scenes::view(scene, setup.quick),
            clock: Clock::new(MAX_STEPS),
            due: 0,
            held: false,
            fresh: false,
            before: None,
            stage: None,
            brushes: Brushes::default(),
            light: Follower::new(setup.raw),
            quick: setup.quick,
            moved: false,
        }
    }

    /// What a scene starts with.
    fn choices(setup: AirSetup, scene: usize) -> Choices {
        let own = setup.scene == Some(SCENES[scene].slug);
        let setup = if own { setup } else { AirSetup::default() };
        let start = PRESETS[scene].start;
        Choices {
            seed: setup.seed.unwrap_or(start.seed),
            cells: setup.cells.unwrap_or(start.cells),
            speed: setup.speed.unwrap_or(start.speed),
            ..start
        }
    }

    fn preset(&self) -> &'static Preset {
        &PRESETS[self.scene]
    }

    /// Whether the picture is made of light that is followed. Only smoke itself can be shown like
    /// this, not what the user can't see in the real world.
    fn follows(&self) -> bool {
        !self.quick
            && self.world.now.look == Look::Smoke
            && self
                .stage
                .as_ref()
                .is_some_and(|stage| stage.lit().is_some())
    }

    /// Start the air again. What the user has drawn stays.
    fn restart(&mut self) {
        self.stage = None;
        self.due = 0;
        self.clock.owed = 0.0;
    }

    /// The place under the pointer in a flat scene.
    fn place(&self, canvas: &Canvas, at: DVec2) -> Vec2 {
        self.view.under(canvas, Grab::still(at)).at.xy()
    }

    /// Draw or erase from one place on the canvas to another.
    fn draw_or_erase(&mut self, canvas: &Canvas, from: DVec2, to: DVec2) {
        if self.preset().deep {
            return;
        }
        let [from, to] = [from, to].map(|at| self.place(canvas, at));
        match self.world.now.pointer {
            Pointer::Draw => self.world.strokes.push([from, to]),
            Pointer::Erase => {
                let near = |[a, b]: &[Vec2; 2]| scenes::distance_to_line(to, *a, *b) < 0.15;
                self.world.strokes.retain(|stroke| !near(stroke));
            }
            Pointer::Blow => {}
        }
    }

    fn render(&mut self, mut target: Target<'_>, canvas: &Canvas, go_on: bool) -> Result<()> {
        if self.stage.is_none() {
            self.light.cut();
            self.stage = Some((self.preset().build)(
                target.gpu,
                target.encoder,
                &self.world,
            )?);
        } else if go_on && let Some(stage) = &mut self.stage {
            stage.read(target.gpu)?;
        }
        let Some(stage) = &mut self.stage else {
            return Ok(());
        };
        if go_on {
            let due = std::mem::take(&mut self.due);
            stage.advance(target.gpu, target.encoder, &self.world, due)?;
            self.fresh = false;
            self.moved |= due > 0;
        }
        if self.follows() {
            return self.follow(&mut target, canvas);
        }
        let Some(stage) = &mut self.stage else {
            return Ok(());
        };
        let picture = Picture {
            view: target.view,
            width: canvas.width,
            height: canvas.height,
        };
        let (camera, now) = (&self.view.camera, &self.world.now);
        stage.draw(&mut self.brushes, &mut target, picture, camera, now);
        Ok(())
    }

    /// Follow light through the smoke, and draw that.
    fn follow(&mut self, target: &mut Target<'_>, canvas: &Canvas) -> Result<()> {
        let (Camera::Orbit { fov, .. }, Some((lit, smoke))) = (
            self.view.camera,
            self.stage.as_ref().and_then(|stage| stage.lit()),
        ) else {
            return Ok(());
        };
        let shown = Shown {
            scene: &lit.scene,
            hand_over: &|gpu, tracer| {
                tracer.set_gas(gpu, smoke);
                Ok(())
            },
            eye: Eye::from_view(self.view.camera.view(), fov),
            settings: lit.settings,
            look: lit.look,
            moved: std::mem::take(&mut self.moved),
        };
        self.light
            .draw(target, [canvas.width, canvas.height], &shown)
    }

    /// Whether to follow light, for scenes where that is possible.
    fn show_light(&mut self, ui: &mut egui::Ui) {
        if self
            .stage
            .as_ref()
            .is_none_or(|stage| stage.lit().is_none())
        {
            return;
        }
        section_label(ui, "LIGHT");
        let before = self.follows();
        let mut followed = before;
        self.light.choose(ui, &mut followed);
        if followed != before {
            self.quick = !followed;
            if followed {
                self.world.now.look = Look::Smoke;
            }
        }
    }

    /// What the stage has found, and how its picture is made.
    fn facts(&self) -> Facts {
        let Some(stage) = &self.stage else {
            return vec![];
        };
        let mut facts = stage.facts(&self.world.now);
        if self.follows() {
            facts.extend(self.light.facts());
        }
        facts
    }

    /// Two numbers in each of the last frames, as lines.
    fn show_lines(&self, ui: &mut egui::Ui) {
        let Some(Lines { names, values }) = self.stage.as_ref().and_then(|stage| stage.lines())
        else {
            return;
        };
        let colours = [ORANGE, BLUE];
        ui.horizontal(|ui| {
            let last = values.back().copied().unwrap_or_default();
            for ((name, value), colour) in names.iter().zip(last).zip(colours) {
                let text = RichText::new(format!("{name} {value:.2}")).size(10.5);
                ui.label(text.color(colour));
            }
        });
        let size = egui::Vec2::new(ui.available_width(), 52.0);
        let (space, _) = ui.allocate_exact_size(size, Sense::hover());
        let painter = ui.painter_at(space);
        painter.rect_filled(
            space,
            4.0,
            Color32::from_rgba_unmultiplied(255, 255, 255, 7),
        );
        // The first moments, when the air starts all at once, would hide everything else.
        let most = values
            .iter()
            .skip(values.len() / 4)
            .flatten()
            .fold(0.1_f32, |most, value| most.max(value.abs()))
            * 1.1;
        let middle = space.center().y;
        let faint = Color32::from_rgba_unmultiplied(255, 255, 255, 30);
        painter.hline(space.x_range(), middle, Stroke::new(1.0, faint));
        for (i, colour) in colours.into_iter().enumerate() {
            let points = values.iter().enumerate().map(|(frame, value)| {
                Pos2::new(
                    space.left() + frame as f32 / (HISTORY - 1) as f32 * space.width(),
                    middle - (value[i] / most).clamp(-1.0, 1.0) * 0.5 * space.height(),
                )
            });
            painter.line(points.collect(), Stroke::new(1.2, colour));
        }
    }
}

impl Simulation for Flows {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.held = false;
        self.world.touch = None;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.world.now = Self::choices(self.setup, self.scene);
        self.world.strokes.clear();
        self.view = scenes::view(self.scene, self.quick);
        self.clock.paused = false;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Right,
                pressed,
            } => {
                self.held = pressed;
                self.fresh = pressed;
                self.before = canvas.cursor.map(|(x, y)| DVec2::new(x, y));
                if let (true, Some(at)) = (pressed, self.before) {
                    self.draw_or_erase(canvas, at, at);
                }
            }
            Input::Button { pressed: false, .. } => {
                self.held = false;
                self.view.input(input, canvas);
            }
            Input::Cursor(x, y) if self.held => {
                if let Some((from_x, from_y)) = canvas.cursor {
                    self.draw_or_erase(canvas, DVec2::new(from_x, from_y), DVec2::new(x, y));
                }
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.clock.paused = !self.clock.paused,
            Input::Key(KeyCode::KeyN) => {
                self.world.now.seed = self.world.now.seed.wrapping_add(1);
                self.restart();
            }
            Input::Key(KeyCode::KeyC) => self.restart(),
            _ => self.view.input(input, canvas),
        }
    }

    fn step(&mut self, dt: f32, canvas: &Canvas) {
        let cursor = canvas.cursor.map(|(x, y)| DVec2::new(x, y));
        let speed = self.world.now.speed;
        self.world.touch = match cursor {
            Some(at) if self.held && self.world.now.pointer == Pointer::Blow => {
                // In simulated time.
                let time = f64::from(dt * speed).max(1e-6);
                let velocity = (at - self.before.unwrap_or(at)) / time;
                Some(Touch {
                    hand: self.view.under(canvas, Grab { at, velocity }),
                    fresh: self.fresh,
                })
            }
            _ => None,
        };
        self.before = cursor;
        if let Some(stage) = &self.stage {
            self.due += self.clock.pass(dt, speed, stage.step_time());
            self.due = self.due.min(self.clock.most);
        }
    }

    /// Arrows for what the air does to things.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let Some(stage) = &self.stage else {
            return;
        };
        for (from, to, colour, name) in stage.arrows() {
            let (Some(from), Some(to)) = (
                self.view.on_canvas(canvas, from),
                self.view.on_canvas(canvas, to),
            ) else {
                continue;
            };
            if (to - from).length() < 6.0 {
                continue;
            }
            painter.arrow(from, to - from, Stroke::new(2.2, colour));
            let at = to + (to - from).normalized() * 18.0;
            let font = egui::FontId::proportional(11.0);
            painter.text(at, egui::Align2::CENTER_CENTER, name, font, colour);
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        let paused = self.clock.paused;
        ui.horizontal(|ui| {
            if ui.button(if paused { "Play" } else { "Pause" }).clicked() {
                self.clock.paused = !paused;
            }
            if ui.button("Start over").clicked() {
                self.restart();
            }
            if !self.world.strokes.is_empty() && ui.button("Clear").clicked() {
                self.world.strokes.clear();
            }
        });
        let preset = self.preset();
        let before = self.world.now;
        (preset.controls)(&mut self.world.now, ui);
        self.show_light(ui);
        section_label(ui, "VIEW");
        let now = &mut self.world.now;
        // `--speed` may ask for more.
        let slowest = now.speed.min(preset.start.speed * 0.05);
        let fastest = now.speed.max(preset.start.speed * 4.0);
        labeled_slider(ui, "Speed", &mut now.speed, slowest..=fastest, true);
        ui.horizontal(|ui| {
            for (name, share) in [("Coarse", 2), ("Medium", 3), ("Fine", 4), ("Finest", 6)] {
                // Medium is for a fast graphics card from a few years ago.
                let cells = preset.start.cells * share / 3 / 16 * 16;
                if cells <= preset.most_cells && chip(ui, name, now.cells == cells) {
                    now.cells = cells;
                }
            }
        });
        let now = self.world.now;
        if (now.cells, now.seed) != (before.cells, before.seed) {
            self.restart();
        }
        self.show_lines(ui);
        let facts = self.facts();
        section_label(ui, "MEASURED");
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            for (name, value) in facts {
                ui.horizontal(|ui| {
                    let grey = Color32::from_rgb(146, 158, 178);
                    ui.label(RichText::new(name).size(10.0).color(grey));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new(value).monospace().size(10.0));
                    });
                });
            }
        });
    }

    fn hint(&self) -> &'static str {
        self.preset().hint
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas, true)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas, false)
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "air: {:?}", self.world.now);
        let _ = writeln!(out, "strokes: {}", self.world.strokes.len());
        if let Some(Touch { hand, .. }) = self.world.touch {
            let Hand { at, velocity, .. } = hand;
            let _ = writeln!(out, "touch: {at:.3} {velocity:.3}");
        }
        for (name, value) in self.facts() {
            let _ = writeln!(out, "{name}: {value}");
        }
        if self
            .stage
            .as_ref()
            .is_some_and(|stage| stage.lit().is_some())
        {
            let _ = writeln!(out, "quick: {}, raw: {}", self.quick, self.light.raw);
        }
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}

/// Buttons of which one is on.
fn choose<T: Copy + PartialEq>(ui: &mut egui::Ui, now: &mut T, all: &[(&str, T)]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
        ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
        for (name, one) in all {
            if chip(ui, name, *now == *one) {
                *now = *one;
            }
        }
    });
}

/// The oldest number goes when there are too many.
fn remember<T>(history: &mut VecDeque<T>, value: T) {
    if history.len() == HISTORY {
        history.pop_front();
    }
    history.push_back(value);
}

/// Two switches for how a flow is shown.
fn streaks_and_dust(now: &mut Choices, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        checkbox(ui, &mut now.streaks, "Streaks");
        checkbox(ui, &mut now.dust, "Smoke lines");
    });
}
