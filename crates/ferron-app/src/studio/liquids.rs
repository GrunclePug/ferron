//! Liquids in 2D and in 3D: tanks, taps, drops and things that get wet.

mod scenes;

use std::f32::consts::TAU;
use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::{Color32, Painter, RichText, Stroke};
use ferron_core::glam::{DVec2, Quat, Vec3};
use ferron_core::{D2, D3, Dim, Rng};
use ferron_fluids::liquid::{Hand, Liquid, LiquidSettings, Motion, Tap};
use ferron_grid::surface::Particles;
use ferron_view::camera::{Camera, Picture};
use ferron_view::liquid::{LiquidBuffers, LiquidRenderer, LiquidStyle};
use ferron_view::points::{COLOURS, ColourBy, PointBuffers, PointRenderer, PointShape, PointStyle};
use ferron_view::solids;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clock::Clock;
use super::lit::{Light, Matters};
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, View};
use super::widgets::{checkbox, chip, labeled_slider, section_label};
use scenes::{Drive, Preset, Scenes, Stage};

pub(super) use scenes::{WATER, frame, view};

const PAN_HINT: &str =
    "Drag Pan · Right Drag Hand · Scroll Zoom · Space Pause · C Start Over · H Hide UI";
const ORBIT_HINT: &str =
    "Drag Orbit · Right Drag Hand · Scroll Zoom · Space Pause · C Start Over · H Hide UI";

/// Most particles the slider offers.
pub const MOST_PARTICLES: u32 = 1_000_000;

/// Fewest particles that still make a liquid.
pub const FEWEST_PARTICLES: u32 = 500;

/// Particles that wait to be poured, as a part of those in the scene.
const SPARE: f32 = 0.1;

/// How far particles are from their places in a grid at first, as a part of the distance between
/// them.
const UNEVEN: f32 = 0.03;

/// Most steps in one frame.
const MAX_STEPS: u32 = 16;

/// Steps between two looks at where moving solids should be.
const STRIDE: u32 = 4;

/// How fast the hand follows the pointer, in heights of the canvas per second. Any faster, and it
/// would slip out of the liquid.
const HAND_SPEED: f64 = 1.5;

const BACKGROUND: [f32; 3] = [0.006, 0.008, 0.013];

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiquidSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub count: Option<u32>,
    pub seed: Option<u32>,
    /// Viscosity of the first liquid, in pascal seconds.
    pub viscosity: Option<f32>,
    /// Draw liquids in 3D the quick way, without following light through them.
    pub quick: bool,
    /// Show followed light as it comes, without ray reconstruction.
    pub raw: bool,
}

/// What the hand does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Touch {
    /// Take the liquid along.
    Stir,
    Pull,
    Push,
    Pour,
}

impl Touch {
    const ALL: [(Self, &'static str); 4] = [
        (Self::Stir, "Stir"),
        (Self::Pull, "Pull"),
        (Self::Push, "Push"),
        (Self::Pour, "Pour"),
    ];
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    count: u32,
    seed: u32,
    /// Of the first liquid, in pascal seconds.
    viscosity: f32,
    /// In metres per second squared.
    gravity: f32,
    /// Whether surface tension counts.
    tension: bool,
    /// How strong the drive of the scene is.
    strength: f32,
    /// Simulated seconds in a second.
    speed: f32,
    touch: Touch,
    /// How far the hand reaches, as a part of the height of the tank.
    reach: f32,
    /// Show the particles instead of the surface.
    dots: bool,
}

/// What is kept on the GPU.
struct Drawn<D: Dim> {
    liquid: Liquid<D>,
    surface: LiquidRenderer<D>,
    dots: PointRenderer<D>,
}

/// The scenes for 2D or for 3D, with a camera and a clock.
struct World<D: Scenes> {
    setup: LiquidSetup,
    scene: usize,
    now: Choices,
    stage: Stage<D>,
    view: View,
    /// Where the pointer holds the liquid.
    grab: Option<Grab>,
    clock: Clock,
    /// Steps to take before the next picture.
    due: u32,
    steps: u64,
    /// Simulated seconds since the start.
    time: f64,
    /// Fill the tank again before the next picture.
    refill: bool,
    /// Created by the first draw.
    gpu: Option<Drawn<D>>,
    /// Draw liquids in 3D the quick way.
    quick: bool,
    light: Light,
}

/// The liquids for the list of simulations.
pub fn worlds(setup: LiquidSetup) -> Vec<Box<dyn Simulation>> {
    vec![
        Box::new(World::<D2>::new(setup)),
        Box::new(World::<D3>::new(setup)),
    ]
}

fn wide<D: Dim>(v: D::Vec) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|axis| {
        if axis < D::AXES { v[axis] } else { 0.0 }
    }))
}

fn narrow<D: Dim>(v: Vec3) -> D::Vec {
    D::vec(|axis| v[axis])
}

/// The corners of the space for a liquid.
fn corners<D: Dim>(settings: &LiquidSettings<D>) -> [Vec3; 2] {
    let lower = wide::<D>(settings.lower);
    [lower, lower + wide::<D>(settings.size)]
}

impl<D: Scenes> World<D> {
    fn new(setup: LiquidSetup) -> Self {
        let own = D::SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        let now = Self::choices(setup, scene);
        let stage = Self::build(&D::PRESETS[scene], &now);
        let [lower, upper] = corners::<D>(&stage.settings);
        Self {
            setup,
            scene,
            now,
            stage,
            view: view::<D>(lower, upper),
            grab: None,
            clock: Clock::new(MAX_STEPS),
            due: 0,
            steps: 0,
            time: 0.0,
            refill: false,
            gpu: None,
            quick: setup.quick,
            light: Light::new(setup.raw),
        }
    }

    /// Whether the picture is made of light that is followed.
    fn follows(&self) -> bool {
        D::AXES == 3 && !self.quick && !self.now.dots
    }

    fn choices(setup: LiquidSetup, scene: usize) -> Choices {
        let setup = if setup.scene == Some(D::SCENES[scene].slug) {
            setup
        } else {
            LiquidSetup::default()
        };
        let preset = &D::PRESETS[scene];
        let mut now = Choices {
            count: setup.count.unwrap_or(preset.count),
            seed: setup.seed.unwrap_or(1),
            viscosity: 0.0,
            gravity: 0.0,
            tension: true,
            strength: preset.strength.map_or(0.0, |s| s.usual),
            speed: preset.speed,
            touch: Touch::Stir,
            reach: 0.18,
            dots: false,
        };
        let usual = (preset.build)(&Choices { count: 500, ..now }).settings;
        now.viscosity = setup.viscosity.unwrap_or(usual.liquids[0].viscosity);
        now.gravity = -usual.gravity[1];
        now
    }

    fn build(preset: &Preset<D>, now: &Choices) -> Stage<D> {
        let mut stage = (preset.build)(now);
        // Nothing real is as neat as a grid, and this makes every splash another one.
        let mut rng = Rng::new(u64::from(now.seed), 3);
        let off = UNEVEN * stage.settings.spacing;
        for place in &mut stage.fill.positions {
            *place = *place + D::vec(|_| off * (2.0 * rng.next_f32() - 1.0));
        }
        let spare = SPARE * now.count as f32;
        for _ in 0..spare as u32 {
            stage
                .fill
                .push(D::vec(|_| 0.0), ferron_fluids::liquid::PARKED);
        }
        stage
    }

    fn preset(&self) -> &'static Preset<D> {
        &D::PRESETS[self.scene]
    }

    fn restart(&mut self) {
        self.stage = Self::build(self.preset(), &self.now);
        self.light.cut();
        self.refill = true;
        self.steps = 0;
        self.time = 0.0;
        self.due = 0;
        self.clock.owed = 0.0;
    }

    /// The settings for what the user has chosen.
    fn settings(&self, canvas: &Canvas) -> LiquidSettings<D> {
        let now = &self.now;
        let mut settings = self.stage.settings.clone();
        settings.gravity = D::vec(|axis| if axis == 1 { -now.gravity } else { 0.0 });
        settings.liquids[0].viscosity = now.viscosity;
        if !now.tension {
            for liquid in &mut settings.liquids {
                liquid.tension = 0.0;
            }
        }
        if self.stage.drive == Drive::Flow
            && let Some(tap) = settings.taps.first_mut()
        {
            let velocity = wide::<D>(tap.velocity).normalize_or_zero() * now.strength.max(0.01);
            tap.velocity = narrow::<D>(velocity);
        }
        settings.time_step = Self::time_step(&settings);
        if let Some(grab) = self.grab {
            self.touch(&mut settings, grab, canvas);
        }
        settings
    }

    /// One and a half times what is most exact, which looks the same.
    fn time_step(settings: &LiquidSettings<D>) -> f32 {
        let high = settings.size[1];
        let pull = settings.gravity[1].abs().max(0.1);
        settings.good_time_step(libm::sqrtf(pull * high).max(0.3) / 1.5)
    }

    /// Let the pointer do something to the liquid.
    fn touch(&self, settings: &mut LiquidSettings<D>, mut grab: Grab, canvas: &Canvas) {
        // A second in the simulation isn't one for the pointer.
        grab.velocity /= f64::from(self.now.speed);
        let hand = self.view.under(canvas, grab);
        let [lower, upper] = corners::<D>(settings);
        let size = upper - lower;
        let radius = (self.now.reach * size.y).max(2.0 * settings.spacing);
        // What moves a liquid as much in a small tank as in a large one.
        let pull = 3.0 * self.now.gravity.max(1.0);
        if self.now.touch == Touch::Pour {
            let spacing = settings.spacing;
            let radius = (radius / 5.0).max(1.5 * spacing);
            let at = if D::AXES == 3 {
                self.view.beside(canvas, grab.at, (lower + upper) / 2.0)
            } else {
                hand.at
            };
            let room = (radius + 2.0 * spacing) * wide::<D>(D::vec(|_| 1.0));
            let at = at.clamp(lower + room, upper - room);
            // It must not come out faster than a particle at a time.
            let speed = libm::sqrtf(size.y).min(0.5 * spacing / settings.time_step);
            settings.taps.push(Tap {
                at: narrow::<D>(at),
                velocity: narrow::<D>(Vec3::new(0.0, -speed, 0.0)),
                radius,
                kind: 0,
            });
            return;
        }
        let (grip, pull) = match self.now.touch {
            Touch::Pull => (4.0, pull),
            Touch::Push => (0.0, -pull),
            _ => (25.0, 0.0),
        };
        settings.hand = Some(Hand {
            at: narrow::<D>(hand.at),
            along: narrow::<D>(hand.along),
            velocity: narrow::<D>(hand.velocity),
            radius,
            grip,
            pull,
        });
    }

    /// Where a solid that moves back and forth is at a time.
    fn motion(&self, time: f64, rest: Motion<D>, rate: f32) -> Motion<D> {
        // It starts at one end, slowly.
        let turn = f64::from(TAU * rate);
        let (sin, cos) = libm::sincos(turn * time);
        let half = f64::from(self.now.strength);
        let shift = (half * (1.0 - cos)) as f32;
        let speed = (half * turn * sin) as f32;
        let along = |x: f32| D::vec(|axis| if axis == 0 { x } else { 0.0 });
        Motion {
            place: rest.place + along(shift),
            velocity: along(speed),
            ..rest
        }
    }

    /// Bring the simulation up to date and draw it.
    fn render(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let (gpu, format) = (target.gpu, target.format);
        let encoder = &mut *target.encoder;
        let settings = self.settings(canvas);
        let time_step = f64::from(settings.time_step);
        if self.refill || self.gpu.is_none() {
            let Stage { fill, solids, .. } = &self.stage;
            let mut start = settings.clone();
            start.hand = None;
            let liquid = Liquid::new(gpu, start, fill, solids).context("fill the tank")?;
            self.gpu = Some(match self.gpu.take() {
                Some(old) => Drawn { liquid, ..old },
                None => Drawn {
                    liquid,
                    surface: LiquidRenderer::new(gpu, format),
                    dots: PointRenderer::new(gpu, format),
                },
            });
            self.refill = false;
        }
        let mut drawn = self.gpu.take().expect("created above if missing");
        let liquid = &mut drawn.liquid;
        if *liquid.settings() != settings {
            liquid.set_settings(settings)?;
        }
        while self.due > 0 {
            let mut steps = self.due;
            if let Drive::Push { solid, rate } = self.stage.drive {
                steps = steps.min(STRIDE);
                let rest = self.stage.solids[solid].motion;
                liquid.set_motion(solid, self.motion(self.time, rest, rate))?;
            }
            liquid.encode(gpu, encoder, steps);
            self.steps += u64::from(steps);
            self.time += f64::from(steps) * time_step;
            self.due -= steps;
        }

        let ahead = if self.clock.paused {
            0.0
        } else {
            self.clock.owed
        };
        if self.follows() {
            let result = self.follow(&mut target, canvas, &drawn.liquid, ahead);
            self.gpu = Some(drawn);
            return result;
        }
        self.light.cut();
        let encoder = target.encoder;
        let picture = Picture {
            view: target.view,
            width: canvas.width,
            height: canvas.height,
        };
        let [lower, upper] = corners::<D>(&self.stage.settings);
        let spacing = self.stage.settings.spacing;
        if self.now.dots {
            // The last one is for particles that wait.
            let mut colours = [BACKGROUND; COLOURS];
            colours[..self.stage.colours.len()].copy_from_slice(&self.stage.colours);
            let away = match self.view.camera {
                Camera::Flat { .. } => [1e6, 2e6],
                Camera::Orbit { distance, .. } => {
                    let half = (upper - lower).length() / 2.0;
                    [distance - half, distance + 2.0 * half]
                }
            };
            let style = PointStyle {
                radius: 0.5 * spacing,
                shape: PointShape::Round,
                colours,
                colour_by: ColourBy::Label,
                background: BACKGROUND,
                fade: away,
            };
            let points = PointBuffers {
                positions: liquid.positions(),
                velocities: liquid.velocities(),
                labels: liquid.labels(),
                count: liquid.count(),
                ahead,
            };
            drawn
                .dots
                .encode(gpu, encoder, picture, &self.view.camera, &style, points);
        } else {
            let things = things(&self.stage, liquid, ahead);
            let size = upper - lower;
            let style = LiquidStyle {
                spacing,
                colours: self.stage.colours,
                deep: 0.45 * size.y,
                haze: self.stage.haze,
                fast: 1.2 * libm::sqrtf(9.81 * size.y),
                background: BACKGROUND,
                floor: Some(-0.006 * size.max_element()),
                tile: size.max_element() / 10.0,
                stage: ((lower + upper) / 2.0, 0.6 * size.length()),
            };
            let buffers = LiquidBuffers {
                positions: liquid.positions(),
                velocities: liquid.velocities(),
                labels: liquid.labels(),
                count: liquid.count(),
                ahead,
            };
            let camera = &self.view.camera;
            drawn
                .surface
                .encode(gpu, encoder, picture, camera, &style, buffers, &things);
        }
        self.gpu = Some(drawn);
        Ok(())
    }

    /// Follow light through the liquid, and draw that.
    fn follow(
        &mut self,
        target: &mut Target<'_>,
        canvas: &Canvas,
        liquid: &Liquid<D>,
        ahead: f32,
    ) -> Result<()> {
        let solids = things(&self.stage, liquid, ahead);
        let (lit, kinds) = scenes::lit(&self.stage, &solids);
        let tank = liquid.solids()[0].motion.after(ahead);
        let lower = wide::<D>(tank.place);
        let matters = Matters {
            grid: scenes::grid(&self.stage),
            spacing: self.stage.settings.spacing,
            walls: [lower, lower + wide::<D>(self.stage.tank)],
            solids: &scenes::wet(&self.stage, &solids),
            particles: Particles {
                positions: liquid.positions(),
                velocities: liquid.velocities(),
                labels: liquid.labels(),
                colours: None,
                count: liquid.count(),
            },
            calm: 1.0,
            ahead,
            kind_bits: 0xff,
            kinds,
            colours: None,
            stained: false,
        };
        let time = self.time + f64::from(ahead);
        let camera = &self.view.camera;
        self.light
            .draw(target, canvas, camera, &lit, &matters, time)
    }

    /// Whether there is no time for all the steps that it takes to keep up.
    fn late(&self, canvas: &Canvas) -> bool {
        let needed = self.now.speed / 60.0 / self.settings(canvas).time_step;
        needed > self.clock.most as f32 + 1.0
    }
}

/// The things of a scene, where they are now.
fn things<D: Dim>(stage: &Stage<D>, liquid: &Liquid<D>, ahead: f32) -> Vec<solids::Solid> {
    stage
        .things
        .iter()
        .map(|thing| {
            let mut look = thing.look;
            if let Some(solid) = thing.solid {
                let motion = liquid.solids()[solid].motion.after(ahead);
                let place = motion.turn * Vec3::from_array(look.position);
                look.position = (wide::<D>(motion.place) + place).to_array();
                look.rotation = (motion.turn * Quat::from_array(look.rotation)).to_array();
            }
            look
        })
        .collect()
}

impl<D: Scenes> Simulation for World<D> {
    fn scenes(&self) -> &'static [Scene] {
        D::SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.grab = None;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = Self::choices(self.setup, self.scene);
        self.clock.paused = false;
        self.grab = None;
        self.restart();
        let [lower, upper] = corners::<D>(&self.stage.settings);
        self.view = view::<D>(lower, upper);
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Right,
                pressed: true,
            } => self.grab = canvas.cursor.map(|(x, y)| Grab::still(DVec2::new(x, y))),
            Input::Button { pressed: false, .. } => {
                self.view.input(input, canvas);
                self.grab = None;
            }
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
        if let (Some(grab), Some((x, y))) = (&mut self.grab, canvas.cursor)
            && dt > 0.0
        {
            let dt = f64::from(dt);
            let most = HAND_SPEED * f64::from(canvas.height);
            grab.velocity = ((DVec2::new(x, y) - grab.at) / dt).clamp_length_max(most);
            grab.at += grab.velocity * dt;
        }
        let step = self.settings(canvas).time_step;
        let due = self.clock.pass(dt, self.now.speed, step);
        // Frames may go by without a picture.
        self.due = (self.due + due).min(self.clock.most);
    }

    /// Where the hand is and how far it reaches.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let Some(grab) = self.grab else {
            return;
        };
        let high = self.stage.settings.size[1];
        let tall = match self.view.camera {
            Camera::Flat { height, .. } => height,
            Camera::Orbit { distance, fov, .. } => 2.0 * distance * libm::tanf(fov / 2.0),
        };
        let part = if self.now.touch == Touch::Pour {
            0.2
        } else {
            1.0
        };
        let radius = part * self.now.reach * high / tall * canvas.height as f32;
        painter.circle_stroke(
            egui::Pos2::new(grab.at.x as f32, grab.at.y as f32),
            radius,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(200, 220, 255, 90)),
        );
    }

    fn controls(&mut self, ui: &mut egui::Ui, canvas: &Canvas) {
        let late = self.late(canvas);
        let preset = self.preset();
        ui.horizontal(|ui| {
            let text = if self.clock.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.clock.paused = !self.clock.paused;
            }
            if ui.button("Start over").clicked() {
                self.restart();
            }
        });
        let now = &mut self.now;
        let range = FEWEST_PARTICLES..=MOST_PARTICLES;
        let restart = labeled_slider(ui, "Particles", &mut now.count, range, true);
        if let Some(strength) = preset.strength {
            let range = 0.0..=strength.most;
            labeled_slider(ui, strength.name, &mut now.strength, range, false);
        }
        if preset.thickness {
            labeled_slider(ui, "Viscosity", &mut now.viscosity, 0.0005..=50.0, true);
        }
        labeled_slider(ui, "Gravity", &mut now.gravity, 0.0..=20.0, false);
        checkbox(ui, &mut now.tension, "Surface tension");

        section_label(ui, "HAND");
        ui.horizontal(|ui| {
            for (touch, name) in Touch::ALL {
                if chip(ui, name, now.touch == touch) {
                    now.touch = touch;
                }
            }
        });
        labeled_slider(ui, "Reach", &mut now.reach, 0.05..=0.5, false);

        section_label(ui, "VIEW");
        labeled_slider(ui, "Speed", &mut now.speed, 0.01..=2.0, true);
        checkbox(ui, &mut now.dots, "Show particles");
        if D::AXES == 3 {
            section_label(ui, "LIGHT");
            let mut followed = self.follows();
            let before = followed;
            self.light.follower.choose(ui, &mut followed);
            if followed != before {
                self.quick = !followed;
                self.now.dots &= !followed;
            }
        }
        if late {
            let text = "The liquid needs more steps than there is time for, so it goes slower.";
            ui.label(RichText::new(text).size(10.5));
        }
        if restart {
            self.restart();
        }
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
        let _ = writeln!(out, "liquid: {:?}", self.now);
        let _ = writeln!(out, "particles: {}", self.stage.fill.len());
        let _ = writeln!(out, "spacing: {}", self.stage.settings.spacing);
        if let Some(drawn) = &self.gpu {
            let settings = drawn.liquid.settings();
            let _ = writeln!(out, "step: {}", settings.time_step);
            let _ = writeln!(out, "hand: {:?}", settings.hand);
            let _ = writeln!(out, "taps: {:?}", settings.taps);
        }
        if D::AXES == 3 {
            let raw = self.light.follower.raw;
            let _ = writeln!(out, "quick: {}, raw: {raw}", self.quick);
            if self.follows() {
                for (name, value) in self.light.follower.facts() {
                    let _ = writeln!(out, "{name}: {value}");
                }
            }
        }
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "steps: {}", self.steps);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}
