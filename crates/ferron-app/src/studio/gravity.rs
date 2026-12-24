//! A few bodies that attract each other, followed as exactly as `f64` allows.

mod scenes;

use std::collections::VecDeque;
use std::fmt::Write as _;

use anyhow::Result;
use egui::{Align2, Color32, FontId, Painter, RichText};
use ferron_core::glam::{DVec3, Vec3};
use ferron_gravity::{Body, D3, Orbits, THREE_BODIES};
use ferron_view::camera::Picture;
use ferron_view::glow::{Dot, GlowRenderer, GlowStyle, Line};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::View;
use super::widgets::{card_frame, checkbox, chip, labeled_slider, section_label};
use scenes::{Facts, Frame, PRESETS, Preset, SCENES, Start, Units};

/// Points that a trail gets for each step, if it bends enough.
const SAMPLES: u32 = 4;

/// A trail gets a new point after a bend of this many radians.
const BEND: f64 = 0.05;

const HINT: &str = "Drag Orbit · Scroll Zoom · Space Pause · C Start Over · H Hide UI";
const FOLLOW_HINT: &str =
    "Drag Orbit · Scroll Zoom · Click Follow · Space Pause · C Start Over · H Hide UI";

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GravitySetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub seed: Option<u32>,
    /// Simulated time in a second, in the units of the scene.
    pub speed: Option<f64>,
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    seed: u32,
    /// Which of the [`THREE_BODIES`].
    orbit: usize,
    /// Whether general relativity counts.
    relativity: bool,
    /// The speed of light, where it can be chosen.
    light: f64,
    /// Of the star that comes by, in those of the Sun.
    mass: f64,
    /// How close it comes, in astronomical units.
    distance: f64,
    /// Between two orbits, in degrees.
    tilt: f64,
    /// How many asteroids there are.
    count: u32,
    /// Simulated time in a second, in the units of the scene.
    speed: f64,
    /// Most points in a trail.
    trail: usize,
    /// The body in the middle of the picture, where one can be chosen.
    follow: usize,
}

/// What a body looks like.
#[derive(Debug, Clone, Copy)]
struct Look {
    /// Empty for those without a label.
    name: &'static str,
    /// Linear sRGB.
    colour: [f32; 3],
    /// In the units of the picture.
    radius: f32,
    /// Radius in pixels on a canvas 720 pixels high, if it would be smaller.
    smallest: f32,
}

/// Where a body has been, in the units of the picture.
#[derive(Debug, Clone, Default)]
struct Trail {
    points: VecDeque<Vec3>,
    /// The place and velocity at the last point.
    last: Option<(DVec3, DVec3)>,
}

/// The bodies of a scene and where they have been.
struct Stage {
    orbits: Orbits<D3>,
    looks: Vec<Look>,
    /// At the start.
    energy: f64,
    steps: u64,
    /// The time in the picture, which is within the last step.
    time: f64,
    trails: Vec<Trail>,
    /// When two bodies met. Nothing goes on after that.
    collision: Option<f64>,
}

impl Stage {
    fn new(Start { orbits, looks }: Start) -> Self {
        Self {
            energy: orbits.energy(),
            trails: vec![Trail::default(); looks.len()],
            orbits,
            looks,
            steps: 0,
            time: 0.0,
            collision: None,
        }
    }

    /// Let time pass until `time`, or until `most` steps are done.
    fn advance(&mut self, time: f64, mut most: u32, frame: Frame, unit: f64, trail: usize) {
        while self.orbits.time() < time && self.collision.is_none() {
            if most == 0 {
                self.time = self.orbits.time();
                return;
            }
            most -= 1;
            let start = self.orbits.time();
            if self.orbits.step().is_err() {
                self.collision = Some(start);
                break;
            }
            self.steps += 1;
            let part = (self.orbits.time() - start) / f64::from(SAMPLES);
            for i in 1..=SAMPLES {
                let bodies = self.orbits.look_back(start + part * f64::from(i));
                self.leave_trails(&bodies, frame, unit, trail);
            }
        }
        self.time = time.min(self.orbits.time());
    }

    fn leave_trails(&mut self, bodies: &[Body<D3>], frame: Frame, unit: f64, most: usize) {
        for (i, trail) in self.trails.iter_mut().enumerate() {
            let (place, velocity) = frame.see(bodies, i);
            let (place, velocity) = (place / unit, velocity / unit);
            let far = |last: DVec3| (place - last).length() > 0.05 * place.length().max(0.01);
            let bent = |last: DVec3| {
                last.dot(velocity) < libm::cos(BEND) * last.length() * velocity.length()
            };
            if trail.last.is_none_or(|(p, v)| far(p) || bent(v)) {
                trail.last = Some((place, velocity));
                trail.points.push_back(upright(place));
            }
            while trail.points.len() > most {
                trail.points.pop_front();
            }
        }
    }

    /// Where the bodies are in the picture.
    fn places(&self, frame: Frame, unit: f64) -> Vec<Vec3> {
        let bodies = self.orbits.look_back(self.time);
        (0..bodies.len())
            .map(|i| upright(frame.see(&bodies, i).0 / unit))
            .collect()
    }
}

/// Orbits have z up, and pictures y.
fn upright(place: DVec3) -> Vec3 {
    DVec3::new(place.x, place.z, -place.y).as_vec3()
}

/// The scenes, with a camera and a clock.
pub struct Gravity {
    setup: GravitySetup,
    scene: usize,
    now: Choices,
    view: View,
    /// Built when it is first needed.
    stage: Option<Stage>,
    paused: bool,
    /// Whether the last frame had to stop early.
    late: bool,
    /// Where a button went down, as long as the pointer stays there.
    click: Option<(f64, f64)>,
    /// Created by the first draw.
    renderer: Option<GlowRenderer>,
}

impl Gravity {
    pub fn new(setup: GravitySetup) -> Self {
        let own = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        Self {
            setup,
            scene,
            now: Self::choices(setup, scene),
            view: PRESETS[scene].view(),
            stage: None,
            paused: false,
            late: false,
            click: None,
            renderer: None,
        }
    }

    /// What a scene starts with.
    fn choices(setup: GravitySetup, scene: usize) -> Choices {
        let own = setup.scene == Some(SCENES[scene].slug);
        let setup = if own { setup } else { GravitySetup::default() };
        let preset = &PRESETS[scene];
        Choices {
            seed: setup.seed.unwrap_or(1),
            orbit: 0,
            relativity: true,
            light: 15.0,
            mass: 0.8,
            distance: 15.0,
            tilt: 75.0,
            count: 150,
            speed: setup.speed.unwrap_or(preset.speed),
            trail: preset.trail,
            follow: 0,
        }
    }

    fn preset(&self) -> &'static Preset {
        &PRESETS[self.scene]
    }

    fn restart(&mut self) {
        self.stage = None;
        self.click = None;
    }

    fn stage(&mut self) -> &mut Stage {
        let start = PRESETS[self.scene].start;
        self.stage
            .get_or_insert_with(|| Stage::new(start(&self.now)))
    }

    /// How the picture sees the bodies.
    fn frame(&self) -> Frame {
        let preset = self.preset();
        if preset.follow {
            Frame::Around(self.now.follow)
        } else {
            preset.frame
        }
    }

    /// Put a body in the middle of the picture.
    fn follow(&mut self, body: usize) {
        if !self.preset().follow || body == self.now.follow {
            return;
        }
        self.now.follow = body;
        // Seen from somewhere else, they have been somewhere else.
        if let Some(stage) = &mut self.stage {
            stage.trails.fill(Trail::default());
        }
    }

    fn picture(&self, canvas: &Canvas) -> (Vec<Dot>, Vec<Line>) {
        let Some(stage) = &self.stage else {
            return Default::default();
        };
        let size = (canvas.height as f32 / 720.0).max(1.0);
        let places = stage.places(self.frame(), self.preset().units.length);
        let mut dots = Vec::with_capacity(places.len());
        let mut lines = Vec::new();
        for ((look, trail), &place) in stage.looks.iter().zip(&stage.trails).zip(&places) {
            dots.push(Dot {
                place: place.to_array(),
                radius: look.radius,
                colour: look.colour.map(|part| part * 3.0),
                smallest: look.smallest * size,
            });
            let most = self.now.trail as f32;
            // Points of the last step can be ahead of the picture by a hair. They don't show.
            let points: Vec<Vec3> = trail.points.iter().copied().chain([place]).collect();
            let bright = |i: usize| {
                let age = (points.len() - 1 - i) as f32 / most.max(1.0);
                let part = (1.0 - age).max(0.0);
                look.colour.map(|c| c * part * part * 0.55)
            };
            for (i, ends) in points.windows(2).enumerate() {
                lines.push(Line {
                    from: ends[0].to_array(),
                    width: look.smallest.min(4.0) * 0.4 * size,
                    to: ends[1].to_array(),
                    _pad: 0.0,
                    from_colour: bright(i),
                    _pad2: 0.0,
                    to_colour: bright(i + 1),
                    _pad3: 0.0,
                });
            }
        }
        (dots, lines)
    }

    fn render(&mut self, target: Target<'_>, canvas: &Canvas) {
        self.stage();
        let (dots, lines) = self.picture(canvas);
        self.renderer
            .get_or_insert_with(|| GlowRenderer::new(target.gpu, target.format))
            .encode(
                target.gpu,
                target.encoder,
                Picture {
                    view: target.view,
                    width: canvas.width,
                    height: canvas.height,
                },
                &self.view.camera,
                &GlowStyle {
                    background: [0.0025, 0.003, 0.005],
                    halo: 0.05,
                    exposure: 1.0,
                },
                &dots,
                &lines,
            );
    }

    /// The body under the pointer.
    fn body_at(&self, (x, y): (f64, f64), canvas: &Canvas) -> Option<usize> {
        let stage = self.stage.as_ref()?;
        let places = stage.places(self.frame(), self.preset().units.length);
        let away = |place: Vec3| {
            let at = self.view.on_canvas(canvas, place)?;
            Some(libm::hypot(f64::from(at.x) - x, f64::from(at.y) - y))
        };
        (0..places.len())
            .filter_map(|i| Some((i, away(places[i])?)))
            .filter(|(_, away)| *away < 16.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    /// What can be said about the bodies, as names and values.
    fn facts(&self) -> Facts {
        let Some(stage) = &self.stage else {
            return vec![];
        };
        let units = &self.preset().units;
        let mut facts = vec![(units.name, units.show(stage.time))];
        facts.extend((self.preset().facts)(
            &self.now,
            &stage.orbits.look_back(stage.time),
        ));
        let off = (stage.orbits.energy() / stage.energy - 1.0).abs();
        facts.push(("Energy off by", format!("{off:.1e}")));
        facts.push(("Steps", stage.steps.to_string()));
        if let Some(time) = stage.collision {
            facts.push(("Two bodies met at", units.show(time)));
        }
        facts
    }
}

impl Simulation for Gravity {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = Self::choices(self.setup, self.scene);
        self.view = self.preset().view();
        self.paused = false;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button { pressed: true, .. } => self.click = canvas.cursor,
            Input::Button {
                button: MouseButton::Left,
                pressed: false,
            } => {
                let body = self.click.take().and_then(|at| self.body_at(at, canvas));
                if let Some(body) = body {
                    self.follow(body);
                }
            }
            Input::Cursor(x, y) => {
                if let Some((from_x, from_y)) = self.click
                    && libm::hypot(x - from_x, y - from_y) > 4.0
                {
                    self.click = None;
                }
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.paused = !self.paused,
            Input::Key(KeyCode::KeyN) => {
                self.now.seed = self.now.seed.wrapping_add(1);
                self.restart();
            }
            Input::Key(KeyCode::KeyC) => self.restart(),
            _ => {}
        }
        self.view.input(input, canvas);
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        if self.paused {
            return;
        }
        let Units { length, time, .. } = self.preset().units;
        let (frame, trail) = (self.frame(), self.now.trail);
        // A second of the wall clock is this much for the bodies.
        let speed = self.now.speed * time;
        let relativity = self.preset().light.is_some() && self.now.relativity;
        let stage = self.stage();
        // About 8 ms of work, which grows with the square of the number of heavy bodies.
        let heavy = stage
            .orbits
            .bodies()
            .iter()
            .filter(|b| b.mass > 0.0)
            .count() as u32;
        let work = (8 + heavy * stage.looks.len() as u32) * if relativity { 4 } else { 1 };
        let until = stage.time + f64::from(dt) * speed;
        stage.advance(until, (60_000 / work).max(1), frame, length, trail);
        self.late = stage.time < until && stage.collision.is_none();
    }

    /// The names of the bodies.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let Some(stage) = &self.stage else {
            return;
        };
        let places = stage.places(self.frame(), self.preset().units.length);
        let mut labels: Vec<egui::Pos2> = vec![];
        for (look, place) in stage.looks.iter().zip(places) {
            let Some(at) = self.view.on_canvas(canvas, place) else {
                continue;
            };
            // Those that come later are smaller, or belong to the one before.
            let free = labels.iter().all(|label| {
                let away = *label - at;
                away.x.abs() > 45.0 || away.y.abs() > 12.0
            });
            if look.name.is_empty() || !free {
                continue;
            }
            labels.push(at);
            painter.text(
                at + egui::Vec2::new(look.smallest + 6.0, -5.0),
                Align2::LEFT_CENTER,
                look.name,
                FontId::proportional(10.5),
                Color32::from_rgba_unmultiplied(215, 224, 240, 150),
            );
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        self.stage();
        let preset = self.preset();
        ui.horizontal(|ui| {
            let text = if self.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.paused = !self.paused;
            }
            if ui.button("Start over").clicked() {
                self.restart();
            }
            if preset.random && ui.button("New start").clicked() {
                self.now.seed = self.now.seed.wrapping_add(1);
                self.restart();
            }
        });
        let before = self.now;
        (preset.controls)(&mut self.now, ui);
        if self.now != before {
            self.restart();
        }

        section_label(ui, "VIEW");
        let (slow, fast) = (preset.speed * 0.02, preset.speed * 20.0);
        labeled_slider(ui, preset.pace, &mut self.now.speed, slow..=fast, true);
        labeled_slider(ui, "Trails", &mut self.now.trail, 0..=2000, false);
        if self.late {
            let text = "The orbits need more steps than there is time for, so they go slower.";
            ui.label(RichText::new(text).size(10.5));
        }
        if preset.follow {
            section_label(ui, "FOLLOW");
            let looks = self.stage().looks.clone();
            let mut chosen = None;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
                ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
                for (i, look) in looks.iter().enumerate() {
                    if chip(ui, look.name, self.now.follow == i) {
                        chosen = Some(i);
                    }
                }
            });
            if let Some(body) = chosen {
                self.follow(body);
            }
        }

        section_label(ui, "ORBITS");
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            for (name, value) in self.facts() {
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
        if self.preset().follow {
            FOLLOW_HINT
        } else {
            HINT
        }
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas);
        Ok(())
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "gravity: {:?}", self.now);
        for (name, value) in self.facts() {
            let _ = writeln!(out, "{name}: {value}");
        }
        if let Some(stage) = &self.stage {
            for body in stage.orbits.bodies().iter().take(12) {
                let _ = writeln!(out, "body: {:?} {:?}", body.place, body.velocity);
            }
            let points: Vec<_> = stage.trails.iter().map(|t| t.points.len()).collect();
            let _ = writeln!(out, "trails: {points:?}");
        }
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "paused: {}", self.paused);
    }
}

/// Which of the known orbits of three bodies to show.
fn choose_orbit(now: &mut Choices, ui: &mut egui::Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
        ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
        for (i, known) in THREE_BODIES.iter().enumerate() {
            if chip(ui, known.name, now.orbit == i) {
                now.orbit = i;
            }
        }
    });
}

fn choose_relativity(now: &mut Choices, ui: &mut egui::Ui) {
    checkbox(ui, &mut now.relativity, "Relativity");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scene_keeps_its_energy() {
        assert_eq!(SCENES.len(), PRESETS.len());
        for (scene, preset) in SCENES.iter().zip(&PRESETS) {
            let mut gravity = Gravity::new(GravitySetup {
                scene: Some(scene.slug),
                ..GravitySetup::default()
            });
            let (frame, trail, light) = (gravity.frame(), gravity.now.trail, gravity.now.light);
            let time = 5.0 * preset.speed * preset.units.time;
            let stage = gravity.stage();
            stage.advance(time, u32::MAX, frame, preset.units.length, trail);
            assert_eq!(stage.time, time, "{}", scene.slug);
            assert!(stage.collision.is_none(), "{}", scene.slug);
            let off = (stage.orbits.energy() / stage.energy - 1.0).abs();
            println!("{}: {} steps, {off:e}", scene.slug, stage.steps);
            // What relativity changes is only right to first order, so this shrinks with the
            // fourth power of the speed of light.
            let limit = if scene.slug == "relativity" {
                1000.0 / libm::pow(light, 4.0)
            } else {
                1e-11
            };
            assert!(off < limit, "{}: {off:e}", scene.slug);
            assert!(stage.trails.iter().all(|t| !t.points.is_empty()));
        }
    }
}
