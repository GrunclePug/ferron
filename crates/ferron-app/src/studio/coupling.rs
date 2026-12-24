//! Things that need more than one kind of physics: boats, flags, falling cards, wheels in sand and
//! a fire that lights up what is around it.

mod dim2;
mod dim3;
mod fire;
mod flag;

use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::{Color32, Painter, RichText, Stroke};
use ferron_core::glam::{DVec2, Vec2, Vec3};
use ferron_core::{D2, D3};
use ferron_gpu::GpuContext;
use ferron_view::camera::{Camera, Picture};
use ferron_view::flow::FlowRenderer;
use ferron_view::liquid::LiquidRenderer;
use ferron_view::matter::MatterRenderer;
use ferron_view::smoke::SmokeRenderer;
use ferron_view::solids::SolidRenderer;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clear::ClearLater;
use super::clock::Clock;
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, Hand, View};
use super::widgets::{card_frame, checkbox, labeled_slider, section_label};

/// Linear sRGB colour behind everything.
const BACKGROUND: [f32; 3] = [0.006, 0.0075, 0.011];

/// Most steps in one frame.
const MAX_STEPS: u32 = 64;

const FLAT_HINT: &str =
    "Drag Pan · Right-Drag Pull · Scroll Zoom · Space Pause · C Start Over · H Hide UI";
const DEEP_HINT: &str =
    "Drag Orbit · Right-Drag Pull · Scroll Zoom · Space Pause · C Start Over · H Hide UI";
const FIRE_HINT: &str = "Drag Orbit · Scroll Zoom · Space Pause · C Start Over · H Hide UI";

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CouplingSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    /// How many particles, grains or cells there are.
    pub detail: Option<u32>,
    /// Simulated seconds in a second.
    pub speed: Option<f32>,
    /// Show light as it comes, without ray reconstruction.
    pub raw: bool,
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    /// What this is depends on the scene.
    strength: f32,
    /// How many particles, grains or cells there are.
    detail: u32,
    /// Simulated seconds in a second.
    speed: f32,
}

/// Names and values.
type Facts = Vec<(&'static str, String)>;

/// Draws all of the scenes.
#[derive(Default)]
struct Brushes {
    flow: Option<FlowRenderer>,
    smoke: Option<SmokeRenderer>,
    solids: Option<SolidRenderer>,
    flat_liquid: Option<LiquidRenderer<D2>>,
    deep_liquid: Option<LiquidRenderer<D3>>,
    flat_matter: Option<MatterRenderer<D2>>,
    deep_matter: Option<MatterRenderer<D3>>,
    /// Makes the light of a fire clear, unless it is wanted as it comes.
    clear: ClearLater,
    raw: bool,
}

/// A scene while it runs.
trait Stage {
    /// Simulated seconds in a step.
    fn step_time(&self) -> f32;

    /// Take steps, and wait for the GPU.
    fn step(&mut self, gpu: &GpuContext, steps: u32, now: &Choices) -> Result<()>;

    /// Hold on to what is under a hand, and say where.
    fn grab(&mut self, _hand: Hand) -> Option<Vec3> {
        None
    }

    /// Pull what is held to a place.
    fn pull(&mut self, _to: Vec3) {}

    fn release(&mut self) {}

    fn draw(
        &mut self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    ) -> Result<()>;

    /// What it has found, as names and values.
    fn facts(&self) -> Facts;

    /// Whether its pictures are made of a few paths of light, so that they have grain.
    fn has_grain(&self) -> bool {
        false
    }
}

/// A slider, with what it starts with and how far it goes.
struct Slider<T> {
    name: &'static str,
    usual: T,
    range: [T; 2],
}

/// How a scene starts, and what the user can change.
struct Preset {
    build: fn(&GpuContext, &Choices) -> Result<Box<dyn Stage>>,
    view: fn() -> View,
    strength: Slider<f32>,
    detail: Slider<u32>,
    /// Simulated seconds in a second.
    speed: f32,
    hint: &'static str,
}

const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
) -> Scene {
    Scene {
        slug,
        tab: "Coupling",
        label,
        title,
        badge,
        keys: &[],
    }
}

const SCENES: &[Scene] = &[
    scene("float-2d", "What Floats 2D", "What Floats", "2D"),
    scene("float-3d", "What Floats 3D", "What Floats", "3D"),
    scene("barge-2d", "Barge 2D", "A Barge with a Load", "2D"),
    scene("barge-3d", "Barge 3D", "A Barge with a Load", "3D"),
    scene("flag-2d", "Flag 2D", "A Flag in the Wind", "2D"),
    scene("flag-3d", "Flag 3D", "A Flag in the Wind", "3D"),
    scene("cards-2d", "Cards 2D", "Cards Fall through Air", "2D"),
    scene("cards-3d", "Cards 3D", "Cards Fall through Air", "3D"),
    scene("buggy-2d", "Buggy 2D", "A Buggy in the Dunes", "2D"),
    scene("buggy-3d", "Buggy 3D", "A Buggy in the Dunes", "3D"),
    scene("firelight", "Firelight", "A Fire Lights Up a Camp", "3D"),
];

const PARTICLES: [u32; 2] = [500, 500_000];

const PRESETS: &[Preset] = &[
    Preset {
        build: dim2::floating,
        view: || super::liquids::view::<D2>(Vec3::ZERO, dim2::FLOATING),
        strength: Slider {
            name: "Weight",
            usual: 1.0,
            range: [0.1, 4.0],
        },
        detail: Slider {
            name: "Particles",
            usual: 8_000,
            range: PARTICLES,
        },
        speed: 1.0,
        hint: FLAT_HINT,
    },
    Preset {
        build: dim3::floating,
        view: || super::liquids::view::<D3>(Vec3::ZERO, dim3::FLOATING),
        strength: Slider {
            name: "Weight",
            usual: 1.0,
            range: [0.1, 4.0],
        },
        detail: Slider {
            name: "Particles",
            usual: 50_000,
            range: PARTICLES,
        },
        speed: 1.0,
        hint: DEEP_HINT,
    },
    Preset {
        build: dim2::barge,
        view: || super::liquids::view::<D2>(Vec3::ZERO, dim2::BARGE),
        strength: LOAD,
        detail: Slider {
            name: "Particles",
            usual: 8_000,
            range: PARTICLES,
        },
        speed: 1.0,
        hint: FLAT_HINT,
    },
    Preset {
        build: dim3::barge,
        view: || super::liquids::view::<D3>(Vec3::ZERO, dim3::BARGE),
        strength: LOAD,
        detail: Slider {
            name: "Particles",
            usual: 50_000,
            range: PARTICLES,
        },
        speed: 1.0,
        hint: DEEP_HINT,
    },
    Preset {
        build: flag::stage::<D2>,
        view: || flat(flag::size::<D2>()),
        strength: WIND,
        detail: Slider {
            name: "Cells along the flag",
            usual: 40,
            range: [12, 100],
        },
        speed: 1.0,
        hint: FLAT_HINT,
    },
    Preset {
        build: flag::stage::<D3>,
        view: || {
            deep(
                flag::middle::<D3>() + Vec3::new(0.5, 0.0, 0.0),
                4.2,
                -0.5,
                0.2,
            )
        },
        strength: WIND,
        detail: Slider {
            name: "Cells along the flag",
            usual: 20,
            range: [12, 40],
        },
        speed: 1.0,
        hint: DEEP_HINT,
    },
    Preset {
        build: dim2::cards,
        view: || flat(dim2::CARDS),
        strength: CARDS,
        detail: Slider {
            name: "Cells across",
            usual: 384,
            range: [128, 1024],
        },
        speed: 0.2,
        hint: FLAT_HINT,
    },
    Preset {
        build: dim3::cards,
        view: || deep(0.5 * dim3::CARDS, 3.4, 0.5, 0.15),
        strength: CARDS,
        detail: Slider {
            name: "Cells across",
            usual: 72,
            range: [40, 160],
        },
        speed: 0.3,
        hint: DEEP_HINT,
    },
    Preset {
        build: dim2::buggy,
        view: || flat(dim2::DUNES),
        strength: MOTOR,
        detail: Slider {
            name: "Grains",
            usual: 9_000,
            range: PARTICLES,
        },
        speed: 1.0,
        hint: FLAT_HINT,
    },
    Preset {
        build: dim3::buggy,
        view: || deep(Vec3::new(1.2, 0.2, 0.5), 3.4, 0.45, 0.4),
        strength: MOTOR,
        detail: Slider {
            name: "Grains",
            usual: 60_000,
            range: PARTICLES,
        },
        speed: 1.0,
        hint: DEEP_HINT,
    },
    Preset {
        build: fire::stage,
        view: || deep(Vec3::new(0.0, 0.55, 0.0), 4.0, 0.6, 0.22),
        strength: Slider {
            name: "Fuel",
            usual: 1.0,
            range: [0.0, 2.0],
        },
        detail: Slider {
            name: "Cells up",
            usual: 96,
            range: [32, 256],
        },
        speed: 1.0,
        hint: FIRE_HINT,
    },
];

const LOAD: Slider<f32> = Slider {
    name: "Load, kg/m³",
    usual: 700.0,
    range: [50.0, 5000.0],
};

const WIND: Slider<f32> = Slider {
    name: "Wind",
    usual: 1.0,
    range: [0.0, 1.5],
};

const CARDS: Slider<f32> = Slider {
    name: "Cards, kg/m³",
    usual: 25.0,
    range: [0.2, 100.0],
};

const MOTOR: Slider<f32> = Slider {
    name: "Motor, rad/s",
    usual: 6.0,
    range: [0.0, 20.0],
};

const _: () = assert!(SCENES.len() == PRESETS.len());

/// Look at a flat box from zero to `size`, a bit to the left of the panel.
fn flat(size: Vec3) -> View {
    let height = (size.y * 1.22).max(size.x * 0.86);
    let camera = Camera::Flat {
        centre: 0.5 * size.truncate() + Vec2::new(0.19, 0.03) * height,
        height,
    };
    View::new(camera, 0.02 * size.y..=4.0 * size.y)
}

/// Look at a place in space, a bit to the left of the panel.
fn deep(target: Vec3, distance: f32, azimuth: f32, elevation: f32) -> View {
    let (sin, cos) = libm::sincosf(azimuth);
    let camera = Camera::Orbit {
        target: target + Vec3::new(cos, 0.0, -sin) * 0.1 * distance,
        distance,
        azimuth: azimuth.rem_euclid(std::f32::consts::TAU),
        elevation,
        fov: 0.6,
    };
    View::new(camera, 0.2 * distance..=4.0 * distance).above_floor()
}

/// The scenes, with a camera and a clock.
pub struct Joins {
    setup: CouplingSetup,
    scene: usize,
    now: Choices,
    view: View,
    clock: Clock,
    /// Steps to take before the next picture.
    due: u32,
    /// Steps since the start.
    steps: u64,
    /// The place in the scene that the pointer holds.
    held: Option<Vec3>,
    /// Created by the first draw.
    stage: Option<Box<dyn Stage>>,
    brushes: Brushes,
}

impl Joins {
    pub fn new(setup: CouplingSetup) -> Self {
        let own = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        Self {
            setup,
            scene,
            now: Self::choices(setup, scene),
            view: (PRESETS[scene].view)(),
            clock: Clock::new(MAX_STEPS),
            due: 0,
            steps: 0,
            held: None,
            stage: None,
            brushes: Brushes {
                raw: setup.raw,
                ..Brushes::default()
            },
        }
    }

    /// What a scene starts with.
    fn choices(setup: CouplingSetup, scene: usize) -> Choices {
        let own = setup.scene == Some(SCENES[scene].slug);
        let setup = if own { setup } else { CouplingSetup::default() };
        let preset = &PRESETS[scene];
        Choices {
            strength: preset.strength.usual,
            detail: setup.detail.unwrap_or(preset.detail.usual),
            speed: setup.speed.unwrap_or(preset.speed),
        }
    }

    fn restart(&mut self) {
        self.stage = None;
        self.held = None;
        self.due = 0;
        self.steps = 0;
        self.clock.owed = 0.0;
    }

    fn release(&mut self) {
        self.held = None;
        if let Some(stage) = &mut self.stage {
            stage.release();
        }
    }

    fn render(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let title = SCENES[self.scene].title;
        let stage = match &mut self.stage {
            Some(stage) => stage,
            None => {
                let build = PRESETS[self.scene].build;
                let stage = build(target.gpu, &self.now).with_context(|| format!("build {title}"));
                self.stage.insert(stage?)
            }
        };
        let due = std::mem::take(&mut self.due);
        if due > 0 {
            stage
                .step(target.gpu, due, &self.now)
                .with_context(|| format!("go on with {title}"))?;
            self.steps += u64::from(due);
        }
        let picture = Picture {
            view: target.view,
            width: canvas.width,
            height: canvas.height,
        };
        stage.draw(&mut self.brushes, &mut target, picture, &self.view.camera)
    }

    /// Whether there is no time for all the steps that it takes to keep up.
    fn late(&self) -> bool {
        self.stage.as_ref().is_some_and(|stage| {
            self.now.speed / 60.0 / stage.step_time() > self.clock.most as f32 + 1.0
        })
    }
}

impl Simulation for Joins {
    fn scenes(&self) -> &'static [Scene] {
        SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.release();
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = Self::choices(self.setup, self.scene);
        self.view = (PRESETS[self.scene].view)();
        self.clock.paused = false;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Right,
                pressed: true,
            } => {
                if let (Some(stage), Some((x, y))) = (&mut self.stage, canvas.cursor) {
                    let hand = self.view.under(canvas, Grab::still(DVec2::new(x, y)));
                    self.held = stage.grab(hand);
                }
            }
            Input::Button { pressed: false, .. } => {
                self.view.input(input, canvas);
                self.release();
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.clock.paused = !self.clock.paused,
            Input::Key(KeyCode::KeyC) => self.restart(),
            _ => self.view.input(input, canvas),
        }
    }

    fn step(&mut self, dt: f32, canvas: &Canvas) {
        let Some(stage) = &mut self.stage else {
            return;
        };
        if let (Some(held), Some((x, y))) = (&mut self.held, canvas.cursor) {
            *held = self.view.beside(canvas, DVec2::new(x, y), *held);
            stage.pull(*held);
        }
        let due = self.clock.pass(dt, self.now.speed, stage.step_time());
        // Frames may go by without a picture.
        self.due = (self.due + due).min(self.clock.most);
    }

    /// Where the hand pulls to.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        if let Some(at) = self.held.and_then(|at| self.view.on_canvas(canvas, at)) {
            let colour = Color32::from_rgba_unmultiplied(200, 220, 255, 150);
            painter.circle_stroke(at, 7.0, Stroke::new(1.5, colour));
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        ui.horizontal(|ui| {
            let text = if self.clock.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.clock.paused = !self.clock.paused;
            }
            if ui.button("Start over").clicked() {
                self.restart();
            }
        });
        let Preset {
            strength, detail, ..
        } = &PRESETS[self.scene];
        let now = &mut self.now;
        let [low, high] = strength.range;
        // Sliders for weights go over several powers of ten.
        let wide = low > 0.0;
        labeled_slider(ui, strength.name, &mut now.strength, low..=high, wide);
        let [low, high] = detail.range;
        let restart = labeled_slider(ui, detail.name, &mut now.detail, low..=high, true);
        labeled_slider(ui, "Speed", &mut now.speed, 0.01..=2.0, true);
        if self.stage.as_ref().is_some_and(|stage| stage.has_grain()) {
            let mut clear = !self.brushes.raw;
            checkbox(ui, &mut clear, "Ray reconstruction");
            self.brushes.raw = !clear;
        }

        let facts = self.stage.as_ref().map(|stage| stage.facts());
        section_label(ui, "MEASURED");
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            for (name, value) in facts.unwrap_or_default() {
                ui.horizontal(|ui| {
                    let grey = Color32::from_rgb(146, 158, 178);
                    ui.label(RichText::new(name).size(10.0).color(grey));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new(value).monospace().size(10.0));
                    });
                });
            }
        });
        if self.late() {
            let text = "There are more steps than there is time for, so it goes slower.";
            ui.label(RichText::new(text).size(10.5));
        }
        if restart {
            self.restart();
        }
    }

    fn hint(&self) -> &'static str {
        PRESETS[self.scene].hint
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
        let _ = writeln!(out, "coupling: {:?}", self.now);
        if let Some(stage) = &self.stage {
            for (name, value) in stage.facts() {
                let _ = writeln!(out, "{name}: {value}");
            }
            if stage.has_grain() {
                let _ = writeln!(out, "raw: {}", self.brushes.raw);
            }
        }
        let _ = writeln!(out, "held: {:?}", self.held);
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "steps: {}", self.steps);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}
