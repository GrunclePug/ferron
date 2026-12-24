//! Very many stars that attract each other, in 2D and in 3D.

mod scenes;

use std::fmt::Write as _;
use std::marker::PhantomData;

use anyhow::{Context, Result};
use egui::{Color32, RichText};
use ferron_core::{D2, D3, Dim};
use ferron_gravity::{ManyBodies, ManySettings, Method, Totals};
use ferron_view::camera::Picture;
use ferron_view::stars::{StarRenderer, Stars};
use winit::keyboard::KeyCode;

use super::clock::Clock;
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::View;
use super::widgets::{card_frame, checkbox, labeled_slider, section_label};
use scenes::{Facts, Preset, Scenes, Start};

/// Most stars the slider offers.
pub const MAX_STARS: u32 = 4_000_000;

/// Most steps in one frame. The more stars there are, the fewer it can be, because graphics cards
/// give up on work that takes too long.
fn most_steps(count: u32) -> u32 {
    (2_000_000 / count).clamp(1, 8)
}

/// Up to this many stars, their energy is added up now and then. More would take too long.
const COUNTABLE: u32 = 300_000;

/// How many frames go by before that happens again.
const COUNTING: u64 = 60;

const PAN_HINT: &str =
    "Drag Pan · Scroll Zoom · Space Pause · N New Start · C Start Over · H Hide UI";
const ORBIT_HINT: &str =
    "Drag Orbit · Scroll Zoom · Space Pause · N New Start · C Start Over · H Hide UI";

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StarSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub count: Option<u32>,
    pub seed: Option<u32>,
    /// Simulated time in a second, in the units of the scene.
    pub speed: Option<f32>,
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::studio) struct Choices {
    count: u32,
    seed: u32,
    /// What is special about the scene.
    knob: f64,
    /// Simulated time in a second, in the units of the scene.
    speed: f32,
    /// In stops.
    exposure: f32,
    /// Whether dark matter shines.
    dark: bool,
    order: u32,
    opening: f32,
}

/// The stars on the GPU, and how it is going.
struct Stage<D: Dim> {
    start: Start<D>,
    many: ManyBodies<D>,
    /// What is recorded, but not known to have happened yet: the time step.
    under_way: f64,
    /// The energy at the start and now, if it is known.
    totals: Option<[Totals; 2]>,
    frames: u64,
}

/// The scenes with stars in 2D or in 3D, with a camera and a clock.
struct ManyStars<D: Dim> {
    setup: StarSetup,
    scene: usize,
    now: Choices,
    view: View,
    clock: Clock,
    /// Steps to take before the next picture.
    due: u32,
    steps: u64,
    /// Since the start, in the units of the simulation.
    time: f64,
    /// Whether there are new stars before the next picture.
    restart: bool,
    /// Created by the first draw.
    stage: Option<Stage<D>>,
    renderer: Option<StarRenderer>,
}

/// How much energy has come from nowhere, by the energy of motion. The energy of a universe is 0
/// in all, so that is nothing to compare with.
fn off_by(start: &Totals, now: &Totals) -> f64 {
    (now.energy() - start.energy()).abs() / now.kinetic.max(start.kinetic)
}

/// Both of them, for the list of simulations.
pub fn worlds(setup: StarSetup) -> Vec<Box<dyn Simulation>> {
    vec![
        Box::new(ManyStars::<D3>::new(setup)),
        Box::new(ManyStars::<D2>::new(setup)),
    ]
}

/// Whether a scene has very many stars.
pub fn is_many(slug: &str) -> bool {
    let has = |scenes: &[Scene]| scenes.iter().any(|scene| scene.slug == slug);
    has(D3::SCENES) || has(D2::SCENES)
}

impl<D: Scenes> ManyStars<D> {
    fn new(setup: StarSetup) -> Self {
        let own = D::SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        let now = Self::choices(setup, scene);
        Self {
            setup,
            scene,
            now,
            view: D::PRESETS[scene].view(),
            clock: Clock::new(most_steps(now.count)),
            due: 0,
            steps: 0,
            time: 0.0,
            restart: false,
            stage: None,
            renderer: None,
        }
    }

    /// What a scene starts with.
    fn choices(setup: StarSetup, scene: usize) -> Choices {
        let own = setup.scene == Some(D::SCENES[scene].slug);
        let setup = if own { setup } else { StarSetup::default() };
        let preset = &D::PRESETS[scene];
        let Method::Multipoles { order, opening } = Method::default() else {
            unreachable!("multipoles are the default");
        };
        Choices {
            count: setup.count.unwrap_or(preset.count),
            seed: setup.seed.unwrap_or(1),
            knob: preset.knob.start,
            speed: setup.speed.unwrap_or(preset.speed),
            exposure: 0.0,
            dark: preset.dark == Some(true),
            order,
            opening,
        }
    }

    fn preset(&self) -> &'static Preset<D> {
        &D::PRESETS[self.scene]
    }

    fn start_over(&mut self) {
        self.restart = true;
        self.due = 0;
        self.steps = 0;
        self.time = 0.0;
        self.clock.restart(most_steps(self.now.count));
    }

    /// The time step, in the units of the simulation.
    fn time_step(&self) -> f64 {
        let preset = self.preset();
        match &self.stage {
            Some(stage) if !self.restart => (preset.step)(&stage.start, self.time),
            // It only matters once there are stars.
            _ => preset.units,
        }
    }

    fn many_settings(&self, start: &Start<D>, time_step: f64) -> ManySettings {
        ManySettings {
            gravity: start.gravity as f32,
            softening: start.softening as f32,
            time_step: time_step as f32,
            method: Method::Multipoles {
                order: self.now.order,
                opening: self.now.opening,
            },
        }
    }

    /// Bring the simulation up to date and draw it.
    fn render(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        if self.restart || self.stage.is_none() {
            let start = (self.preset().start)(&self.now);
            let step = (self.preset().step)(&start, 0.0);
            let many = ManyBodies::new(target.gpu, self.many_settings(&start, step), &start.bodies)
                .context("set up the stars")?;
            self.stage = Some(Stage {
                start,
                many,
                under_way: 0.0,
                totals: None,
                frames: 0,
            });
            self.restart = false;
        }
        let mut stage = self.stage.take().expect("created above if missing");
        let result = self.draw_stage(&mut stage, target, canvas);
        self.stage = Some(stage);
        result
    }

    fn draw_stage(
        &mut self,
        stage: &mut Stage<D>,
        target: Target<'_>,
        canvas: &Canvas,
    ) -> Result<()> {
        let Target {
            gpu, encoder, view, ..
        } = target;
        let many = &mut stage.many;
        // Now the last frame is done, and it is known whether all its steps had enough room.
        let done = many.make_room(gpu).context("make room for the stars")?;
        self.steps += u64::from(done);
        self.time += f64::from(done) * stage.under_way;
        if many.count() <= COUNTABLE && stage.frames.is_multiple_of(COUNTING) {
            let now = many.totals(gpu).context("add up the energy")?;
            let start = stage.totals.map_or(now, |[start, _]| start);
            stage.totals = Some([start, now]);
        }
        stage.frames += 1;

        let step = (self.preset().step)(&stage.start, self.time);
        let settings = self.many_settings(&stage.start, step);
        if *many.settings() != settings {
            many.set_settings(gpu, settings).context("new settings")?;
        }
        if self.due > 0 {
            many.encode(gpu, encoder, self.due);
            self.due = 0;
        }
        stage.under_way = step;

        let preset = self.preset();
        let look = (preset.look)(&stage.start, &self.now, self.time);
        let renderer = self
            .renderer
            .get_or_insert_with(|| StarRenderer::new(gpu, target.format));
        renderer.encode(
            gpu,
            encoder,
            Picture {
                view,
                width: canvas.width,
                height: canvas.height,
            },
            &self.view.camera,
            &Stars::<D> {
                places: many.places(),
                velocities: many.velocities(),
                groups: &look.groups,
                to_picture: look.to_picture,
                ahead: self.clock.owed * preset.units as f32,
                flow: look.flow,
                background: [0.001, 0.0012, 0.002],
                exposure: libm::exp2f(self.now.exposure),
                dim: PhantomData,
            },
        );
        Ok(())
    }

    /// What can be said about the stars, as names and values.
    fn facts(&self) -> Facts {
        let preset = self.preset();
        let mut facts = vec![(preset.clock, format!("{:.0}", self.time / preset.units))];
        if preset.units == 1.0 {
            facts[0].1 = format!("{:.2}", self.time);
        }
        if let Some(stage) = &self.stage {
            facts.extend((preset.facts)(&stage.start, self.time));
            facts.push(("Stars", stage.start.bodies.len().to_string()));
        }
        facts.push(("Steps", self.steps.to_string()));
        facts
    }
}

impl<D: Scenes> Simulation for ManyStars<D> {
    fn scenes(&self) -> &'static [Scene] {
        D::SCENES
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
        self.clock.paused = false;
        self.start_over();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.clock.paused = !self.clock.paused,
            Input::Key(KeyCode::KeyN) => {
                self.now.seed = self.now.seed.wrapping_add(1);
                self.start_over();
            }
            Input::Key(KeyCode::KeyC) => self.start_over(),
            _ => self.view.input(input, canvas),
        }
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        let step = self.time_step() / self.preset().units;
        let due = self.clock.pass(dt, self.now.speed, step as f32);
        // Frames may go by without a picture.
        self.due = (self.due + due).min(self.clock.most);
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        let preset = self.preset();
        ui.horizontal(|ui| {
            let text = if self.clock.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.clock.paused = !self.clock.paused;
            }
            if ui.button("Start over").clicked() {
                self.start_over();
            }
            if ui.button("New start").clicked() {
                self.now.seed = self.now.seed.wrapping_add(1);
                self.start_over();
            }
        });
        let knob = &preset.knob;
        let mut restart = labeled_slider(ui, "Stars", &mut self.now.count, 1000..=MAX_STARS, true);
        restart |= labeled_slider(
            ui,
            knob.name,
            &mut self.now.knob,
            knob.least..=knob.most,
            false,
        );
        if restart {
            self.start_over();
        }

        section_label(ui, "EXACTNESS");
        labeled_slider(ui, "Order", &mut self.now.order, 1..=6, false);
        labeled_slider(ui, "Opening", &mut self.now.opening, 0.4..=0.9, false);

        section_label(ui, "VIEW");
        let (slow, fast) = (preset.speed * 0.1, preset.speed * 10.0);
        labeled_slider(ui, preset.pace, &mut self.now.speed, slow..=fast, true);
        labeled_slider(ui, "Exposure", &mut self.now.exposure, -4.0..=4.0, false);
        if preset.dark.is_some() {
            checkbox(ui, &mut self.now.dark, "Dark matter");
        }

        section_label(ui, "STARS");
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            let mut facts = self.facts();
            if let Some([start, now]) = self.stage.as_ref().and_then(|stage| stage.totals) {
                facts.push(("Energy off by", format!("{:.1e}", off_by(&start, &now))));
            }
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
        if D::AXES == 2 { PAN_HINT } else { ORBIT_HINT }
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let due = std::mem::take(&mut self.due);
        let result = self.render(target, canvas);
        self.due = due;
        result
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "stars: {:?}", self.now);
        for (name, value) in self.facts() {
            let _ = writeln!(out, "{name}: {value}");
        }
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::GpuContext;

    use super::*;

    /// Whether a scene starts, and keeps its energy, with the least, the usual and the most of
    /// what can be changed about it.
    fn check<D: Scenes>(gpu: &GpuContext, scene: usize) {
        let slug = D::SCENES[scene].slug;
        let preset = &D::PRESETS[scene];
        let mut stars = ManyStars::<D>::new(StarSetup {
            scene: Some(slug),
            count: Some(2000),
            ..StarSetup::default()
        });
        for knob in [preset.knob.least, preset.knob.most, preset.knob.start] {
            stars.now.knob = knob;
            let start = (preset.start)(&stars.now);
            assert_eq!(start.counts.iter().sum::<usize>(), start.bodies.len());
            assert!(start.bodies.len().abs_diff(2000) < 100, "{slug}");
            let look = (preset.look)(&start, &stars.now, 0.0);
            let drawn: u32 = look.groups.iter().map(|group| group.count).sum();
            assert_eq!(drawn as usize, start.bodies.len(), "{slug}");

            let mut time = 0.0;
            let settings = |time| stars.many_settings(&start, (preset.step)(&start, time));
            let mut many =
                ManyBodies::new(gpu, settings(time), &start.bodies).expect("a proper start");
            let before = many.totals(gpu).expect("read the stars");
            // Two seconds in the studio, or as much as fits in a few steps.
            let end = 2.0 * f64::from(preset.speed) * preset.units;
            let mut steps = 0;
            while time < end && steps < 100 {
                many.set_settings(gpu, settings(time))
                    .expect("a proper time step");
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                many.encode(gpu, &mut encoder, 10);
                gpu.queue.submit(Some(encoder.finish()));
                let done = many.make_room(gpu).expect("make room");
                time += f64::from(done) * f64::from(many.settings().time_step);
                steps += done;
            }
            let after = many.totals(gpu).expect("read the stars");
            let off = off_by(&before, &after);
            println!("{slug} with {knob}: {off:.1e} after {steps} steps");
            assert!(off < 0.01, "{slug} with {knob}: {off}");
        }
    }

    #[test]
    fn scenes_in_3d_keep_their_energy() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        assert_eq!(D3::SCENES.len(), D3::PRESETS.len());
        std::thread::scope(|scope| {
            for scene in 0..D3::SCENES.len() {
                let gpu = &gpu;
                scope.spawn(move || check::<D3>(gpu, scene));
            }
        });
    }

    #[test]
    fn scenes_in_2d_keep_their_energy() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        assert_eq!(D2::SCENES.len(), D2::PRESETS.len());
        for scene in 0..D2::SCENES.len() {
            check::<D2>(&gpu, scene);
        }
    }
}
