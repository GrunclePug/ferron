//! Rigid and soft bodies, in 2D and in 3D.
//!
//! [`Bodies`] is what the user sees, and there is a [`Space`] with its own scenes for 2D and for
//! 3D.

mod dim2;
mod dim3;

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::Result;
use egui::{Color32, Painter, Pos2, RichText, Sense, Stroke};
use ferron_core::Rng;
use ferron_core::glam::{DVec2, Vec3};
use ferron_gpu::GpuContext;
use ferron_view::camera::{Camera, Picture};
use ferron_view::solids::{Batch, Mesh, Shape, Solid, SolidRenderer, SolidStyle};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clock::Clock;
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, Hand, View};
use super::widgets::{checkbox, labeled_slider, section_label};

/// Frames in a second for a simulation: a step takes one of them, or a part of one.
const FRAME: f32 = 1.0 / 60.0;

/// Most steps in a frame.
const MAX_STEPS: u32 = 32;

/// Frames that the picture of the energy goes back.
const HISTORY: usize = 300;

/// Radius and speed of a ball that is thrown.
const THROW: [f32; 2] = [0.35, 22.0];

/// Colours to choose from for things.
const WHEEL: usize = 24;

/// Linear sRGB colour of what can't move.
const GREY: [f32; 3] = [0.17, 0.19, 0.24];

const BACKGROUND: [f32; 3] = [0.006, 0.0075, 0.011];

/// `user_data` of a collider that isn't drawn.
const HIDDEN: u128 = 1;

const FLAT_HINT: &str =
    "Drag Pan · Right-Drag Grab · W Throw · Space Pause · N New Start · C Start Over · H Hide UI";
const DEEP_HINT: &str =
    "Drag Orbit · Right-Drag Grab · W Throw · Space Pause · N New Start · C Start Over · H Hide UI";

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BodySetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub count: Option<u32>,
    pub seed: Option<u32>,
    /// Whether the scene runs on the GPU, if it can.
    pub gpu: bool,
}

/// What a scene starts with.
struct Preset<S: Space> {
    /// Put this many things in an empty world.
    build: fn(&mut S::World, u32, &mut Rng),
    view: fn() -> View,
    count: u32,
    /// The largest `count` that the slider offers.
    most: u32,
    /// The same if it runs on the GPU. 0 for a scene that only Rapier can do.
    most_on_gpu: u32,
    /// With `n` times as many things as usual, the scene is `n` to this power times as large.
    growth: f32,
    /// What the slider for the count says.
    things: &'static str,
    gravity: f32,
    friction: f32,
    bounciness: f32,
    /// Steps in a sixtieth of a second.
    steps: u32,
    /// Height of the floor that the studio draws. 3D only.
    floor: Option<f32>,
    /// How far from the target of the camera things cast shadows. 3D only.
    reach: f32,
}

impl<S: Space> Preset<S> {
    const PLAIN: Self = Self {
        build: |_, _, _| {},
        view: || View::new(NOWHERE, 1.0..=1.0),
        count: 1,
        most: 1,
        most_on_gpu: 0,
        growth: 0.0,
        things: "Things",
        gravity: 9.81,
        friction: 0.5,
        bounciness: 0.0,
        steps: 1,
        floor: None,
        reach: 1.0,
    };

    /// How large the scene is with this many things, where 1 is the usual size. It isn't smaller
    /// than that.
    fn size(&self, count: u32) -> f32 {
        libm::powf(count as f32 / self.count as f32, self.growth).max(1.0)
    }

    /// Where to look from.
    fn view(&self, count: u32) -> View {
        let mut view = (self.view)();
        view.scale(self.size(count));
        view
    }
}

const NOWHERE: Camera = Camera::Flat {
    centre: ferron_core::glam::Vec2::ZERO,
    height: 1.0,
};

/// A scene in the Bodies tab.
const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
) -> Scene {
    Scene {
        slug,
        tab: "Bodies",
        label,
        title,
        badge,
        keys: &[],
    }
}

/// How to draw a shape: where on its body it is, and the numbers for a [`Solid`].
struct Look<P> {
    own: P,
    half: [f32; 3],
    radius: f32,
    border: f32,
}

/// Everything to draw.
struct Drawing {
    /// Things for each of the [`Space::meshes`].
    solids: Vec<Vec<Solid>>,
    /// Soft bodies, whose meshes change all the time, with their colours.
    soft: Vec<(Mesh, [f32; 3])>,
}

/// Rapier's world in 2D or in 3D.
trait Space: Sized + 'static {
    type World;
    /// What the GPU needs to move things.
    type Programs: Send + Sync + 'static;

    const SCENES: &'static [Scene];
    /// One for each of the scenes.
    const PRESETS: &'static [Preset<Self>];

    fn build(build: impl FnOnce(&mut Self::World)) -> Self;

    /// The meshes of everything but soft bodies. There may be new ones after [`Space::draw`].
    fn meshes(&self) -> &[Mesh];

    /// What to draw, `part` of the way from the state before the last step to the one after it.
    fn draw(&mut self, part: f32, dim_sleeping: bool) -> Drawing;

    fn step(&mut self, dt: f32);

    /// Build the programs for the GPU, which can take seconds.
    fn programs(gpu: &GpuContext) -> Result<Self::Programs, String>;

    /// Take steps on the GPU instead. Their result is there after the next call that takes some.
    /// The error says what the GPU can't do.
    fn step_on_gpu(
        &mut self,
        gpu: &GpuContext,
        programs: &Arc<Self::Programs>,
        steps: u32,
        dt: f32,
    ) -> Result<(), String>;

    /// Go on with Rapier.
    fn leave_gpu(&mut self);

    fn set_gravity(&mut self, gravity: f32);

    fn set_surface(&mut self, friction: f32, bounciness: f32);

    /// Kinetic and potential energy.
    fn energy(&self) -> [f32; 2];

    /// How many bodies there are, and how many of them are awake.
    fn count(&self) -> [usize; 2];

    /// Grab what is under a hand. Returns the place where it is held.
    fn grab(&mut self, hand: Hand) -> Option<Vec3>;

    /// Move what is held towards a place.
    fn pull(&mut self, to: Vec3);

    fn release(&mut self);

    /// Throw a heavy ball, with the friction and bounciness of everything else.
    fn throw(&mut self, from: Vec3, velocity: Vec3, radius: f32, surface: [f32; 2]);

    /// A number that changes if any bit of where things are and how they move does.
    fn digest(&self) -> u64;
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    count: u32,
    seed: u32,
    gravity: f32,
    friction: f32,
    bounciness: f32,
    /// Steps in a sixtieth of a second.
    steps: u32,
    /// Seconds of simulation in a second.
    speed: f32,
    /// Whether things that came to rest are darker.
    dim_sleeping: bool,
    /// Whether the GPU moves things.
    gpu: bool,
}

/// The programs for the GPU, which a thread builds when they are first needed.
enum Programs<S: Space> {
    Missing,
    Coming(JoinHandle<Result<S::Programs, String>>),
    Ready(Arc<S::Programs>),
}

/// The scenes of one [`Space`], with a camera and a clock.
struct Bodies<S: Space> {
    setup: BodySetup,
    scene: usize,
    now: Choices,
    view: View,
    /// Built when it is first needed.
    stage: Option<S>,
    clock: Clock,
    /// Steps since the start.
    steps: u64,
    /// Steps for the GPU to take when it draws.
    due: u32,
    programs: Programs<S>,
    /// Why the GPU stopped.
    refused: Option<String>,
    /// The place in the scene where a hand holds something.
    held: Option<Vec3>,
    /// Kinetic and potential energy after each of the last frames.
    energy: VecDeque<[f32; 2]>,
    /// Created by the first draw, with a shape for each mesh of the stage.
    gpu: Option<(SolidRenderer, Vec<Shape>)>,
}

/// The scenes in 2D and in 3D, for the list of simulations.
pub fn worlds(setup: BodySetup) -> [Box<dyn Simulation>; 2] {
    [
        Box::new(Bodies::<dim2::Stage>::new(setup)),
        Box::new(Bodies::<dim3::Stage>::new(setup)),
    ]
}

/// The largest number of things that any scene offers.
pub fn most_things() -> u32 {
    let flat = dim2::PRESETS
        .iter()
        .map(|preset| preset.most.max(preset.most_on_gpu));
    let deep = dim3::PRESETS
        .iter()
        .map(|preset| preset.most.max(preset.most_on_gpu));
    flat.chain(deep).max().unwrap_or(1)
}

impl<S: Space> Bodies<S> {
    fn new(setup: BodySetup) -> Self {
        let own = S::SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        let now = Self::choices(setup, scene);
        Self {
            setup,
            scene,
            now,
            view: S::PRESETS[scene].view(now.count),
            stage: None,
            clock: Clock::new(4 * MAX_STEPS),
            steps: 0,
            due: 0,
            programs: Programs::Missing,
            refused: None,
            held: None,
            energy: VecDeque::new(),
            gpu: None,
        }
    }

    /// What a scene starts with.
    fn choices(setup: BodySetup, scene: usize) -> Choices {
        let preset = &S::PRESETS[scene];
        let own = setup.scene == Some(S::SCENES[scene].slug);
        let setup = if own { setup } else { BodySetup::default() };
        let gpu = setup.gpu && preset.most_on_gpu > 0;
        let most = if gpu { preset.most_on_gpu } else { preset.most };
        Choices {
            count: setup.count.unwrap_or(preset.count).min(most),
            seed: setup.seed.unwrap_or(1),
            gravity: preset.gravity,
            friction: preset.friction,
            bounciness: preset.bounciness,
            steps: preset.steps,
            speed: 1.0,
            dim_sleeping: false,
            gpu,
        }
    }

    fn restart(&mut self) {
        self.stage = None;
        self.held = None;
        self.steps = 0;
        self.due = 0;
        self.refused = None;
        self.clock.owed = 0.0;
        self.energy.clear();
        if let Some((_, shapes)) = &mut self.gpu {
            shapes.clear();
        }
    }

    fn stage(&mut self) -> &mut S {
        let Choices {
            count,
            seed,
            gravity,
            friction,
            bounciness,
            ..
        } = self.now;
        let build = S::PRESETS[self.scene].build;
        self.stage.get_or_insert_with(|| {
            let mut rng = Rng::new(u64::from(seed), 2);
            let mut stage = S::build(|world| build(world, count, &mut rng));
            stage.set_gravity(gravity);
            stage.set_surface(friction, bounciness);
            stage
        })
    }

    /// Seconds that a step takes.
    fn step_time(&self) -> f32 {
        FRAME / self.now.steps as f32
    }

    /// Throw a ball at what is under the pointer.
    fn throw(&mut self, canvas: &Canvas) {
        // Larger scenes get a larger ball, as fast as if it had fallen from their height.
        let size = S::PRESETS[self.scene].size(self.now.count);
        let [radius, speed] = [THROW[0] * size, THROW[1] * size.sqrt()];
        let middle = DVec2::new(f64::from(canvas.width), f64::from(canvas.height)) / 2.0;
        let at = canvas.cursor.map_or(middle, |(x, y)| DVec2::new(x, y));
        let hand = self.view.under(canvas, Grab::still(at));
        let (from, along) = match self.view.camera {
            // From a little above the middle of the left edge.
            Camera::Flat { centre, height } => {
                let edge = centre.x - height * canvas.aspect() as f32 / 2.0;
                let from = Vec3::new(edge, centre.y + height * 0.15, 0.0);
                (from, (hand.at - from).normalize_or(Vec3::X))
            }
            Camera::Orbit { .. } => (hand.at + hand.along, hand.along),
        };
        let surface = [self.now.friction, self.now.bounciness];
        self.stage().throw(from, along * speed, radius, surface);
    }

    /// Count steps, and remember the energy after them.
    fn moved(&mut self, steps: u32) {
        self.steps += u64::from(steps);
        if steps > 0 || self.energy.is_empty() {
            let energy = self.stage().energy();
            if self.energy.len() == HISTORY {
                self.energy.pop_front();
            }
            self.energy.push_back(energy);
        }
    }

    /// The programs for the GPU, or nothing yet if a thread still builds them and there is no time
    /// to wait.
    fn programs(
        &mut self,
        gpu: &GpuContext,
        wait: bool,
    ) -> Result<Option<Arc<S::Programs>>, String> {
        let thread = match std::mem::replace(&mut self.programs, Programs::Missing) {
            Programs::Missing => {
                let gpu = gpu.clone();
                std::thread::spawn(move || S::programs(&gpu))
            }
            Programs::Coming(thread) => thread,
            Programs::Ready(programs) => {
                self.programs = Programs::Ready(programs.clone());
                return Ok(Some(programs));
            }
        };
        if !wait && !thread.is_finished() {
            self.programs = Programs::Coming(thread);
            return Ok(None);
        }
        let built = thread.join().map_err(|_| "its programs can't be built")?;
        let programs = Arc::new(built?);
        self.programs = Programs::Ready(programs.clone());
        Ok(Some(programs))
    }

    /// Let the GPU take the steps that are due, or go on without it if it can't.
    fn step_on_gpu(&mut self, gpu: &GpuContext, wait: bool) {
        let (steps, step) = (std::mem::take(&mut self.due), self.step_time());
        let done = match self.programs(gpu, wait) {
            Ok(None) => return,
            Ok(Some(programs)) => self.stage().step_on_gpu(gpu, &programs, steps, step),
            Err(why) => Err(why),
        };
        match done {
            Ok(()) => self.moved(steps),
            Err(why) => self.leave_gpu(Some(why)),
        }
    }

    /// Go on with Rapier, or start over if there are too many things for it.
    fn leave_gpu(&mut self, why: Option<String>) {
        let most = S::PRESETS[self.scene].most;
        self.now.gpu = false;
        self.held = None;
        self.due = 0;
        if self.now.count > most {
            let preset = &S::PRESETS[self.scene];
            self.view
                .scale(preset.size(most) / preset.size(self.now.count));
            self.now.count = most;
            self.restart();
        } else {
            self.stage().leave_gpu();
        }
        self.refused = why;
    }

    fn render(&mut self, target: Target<'_>, canvas: &Canvas) {
        let part = (self.clock.owed / self.step_time()).clamp(0.0, 1.0);
        let dim_sleeping = self.now.dim_sleeping;
        let drawing = self.stage().draw(part, dim_sleeping);
        let Preset { floor, reach, .. } = S::PRESETS[self.scene];
        let reach = reach * S::PRESETS[self.scene].size(self.now.count);
        let gpu = target.gpu;
        let (renderer, shapes) = self
            .gpu
            .get_or_insert_with(|| (SolidRenderer::new(gpu, target.format), vec![]));
        let meshes = self.stage.as_ref().map_or(&[][..], S::meshes);
        for mesh in &meshes[shapes.len()..] {
            shapes.push(Shape::new(gpu, mesh));
        }
        let soft: Vec<_> = drawing
            .soft
            .iter()
            .map(|(mesh, colour)| {
                let solid = Solid {
                    position: [0.0; 3],
                    radius: 0.0,
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    half: [1.0; 3],
                    border: 0.035,
                    colour: *colour,
                    _pad: 0.0,
                };
                (Shape::new(gpu, mesh), [solid])
            })
            .collect();
        let soft = soft.iter().map(|(shape, solid)| Batch {
            shape,
            solids: solid,
        });
        // Balls come last, so that in 2D they cover the rods that they hang from.
        let solids = shapes.iter().zip(&drawing.solids).rev();
        let batches: Vec<_> = soft
            .chain(solids.map(|(shape, solids)| Batch { shape, solids }))
            .collect();
        let centre = match self.view.camera {
            Camera::Flat { .. } => Vec3::ZERO,
            Camera::Orbit { target, .. } => target,
        };
        renderer.encode(
            gpu,
            target.encoder,
            Picture {
                view: target.view,
                width: canvas.width,
                height: canvas.height,
            },
            &self.view.camera,
            &SolidStyle {
                background: BACKGROUND,
                floor,
                stage: (centre, reach),
            },
            &batches,
        );
    }

    /// The energy after each of the last frames, as lines.
    fn show_energy(&self, ui: &mut egui::Ui) {
        const KINETIC: Color32 = Color32::from_rgb(255, 170, 90);
        const POTENTIAL: Color32 = Color32::from_rgb(110, 170, 255);
        const TOTAL: Color32 = Color32::from_rgb(225, 230, 240);
        let [kinetic, potential] = self.energy.back().copied().unwrap_or_default();
        ui.horizontal(|ui| {
            for (name, value, colour) in [
                ("Moving", kinetic, KINETIC),
                ("Height", potential, POTENTIAL),
                ("Sum", kinetic + potential, TOTAL),
            ] {
                ui.label(
                    RichText::new(format!("{name} {value:.1}"))
                        .size(10.5)
                        .color(colour),
                );
            }
        });
        let size = egui::Vec2::new(ui.available_width(), 46.0);
        let (space, _) = ui.allocate_exact_size(size, Sense::hover());
        let painter = ui.painter_at(space);
        painter.rect_filled(
            space,
            4.0,
            Color32::from_rgba_unmultiplied(255, 255, 255, 7),
        );
        let lines: [fn(&[f32; 2]) -> f32; 3] = [|e| e[1], |e| e[0], |e| e[0] + e[1]];
        let all = || self.energy.iter().flat_map(|e| lines.map(|line| line(e)));
        let low = all().fold(0.0, f32::min);
        let high = all().fold(1e-6, f32::max);
        for (line, colour) in lines.iter().zip([POTENTIAL, KINETIC, TOTAL]) {
            let points: Vec<_> = self
                .energy
                .iter()
                .enumerate()
                .map(|(i, energy)| {
                    let up = (line(energy) - low) / (high - low);
                    Pos2::new(
                        space.left() + i as f32 / (HISTORY - 1) as f32 * space.width(),
                        space.bottom() - 3.0 - up * (space.height() - 6.0),
                    )
                })
                .collect();
            painter.line(points, Stroke::new(1.2, colour));
        }
    }
}

impl<S: Space> Simulation for Bodies<S> {
    fn scenes(&self) -> &'static [Scene] {
        S::SCENES
    }

    /// Choosing a scene starts it over.
    fn open(&mut self, scene: usize, fresh: bool, _canvas: &Canvas) {
        self.view.release();
        if let Some(stage) = &mut self.stage {
            stage.release();
        }
        self.held = None;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.now = Self::choices(self.setup, scene);
            self.view = S::PRESETS[scene].view(self.now.count);
            self.clock.paused = false;
            self.restart();
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = Self::choices(self.setup, self.scene);
        self.view = S::PRESETS[self.scene].view(self.now.count);
        self.clock.paused = false;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Right,
                pressed: true,
            } => {
                if let Some((x, y)) = canvas.cursor {
                    let hand = self.view.under(canvas, Grab::still(DVec2::new(x, y)));
                    self.held = self.stage().grab(hand);
                }
            }
            Input::Button { pressed: false, .. } => {
                self.view.input(input, canvas);
                self.stage().release();
                self.held = None;
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.clock.paused = !self.clock.paused,
            Input::Key(KeyCode::KeyN) => {
                self.now.seed = self.now.seed.wrapping_add(1);
                self.restart();
            }
            Input::Key(KeyCode::KeyC) => self.restart(),
            Input::Key(KeyCode::KeyW) => self.throw(canvas),
            _ => self.view.input(input, canvas),
        }
    }

    fn step(&mut self, dt: f32, canvas: &Canvas) {
        if let (Some(held), Some((x, y))) = (self.held, canvas.cursor) {
            let to = self.view.beside(canvas, DVec2::new(x, y), held);
            self.held = Some(to);
            self.stage().pull(to);
        }
        let step = self.step_time();
        let due = self.clock.pass(dt, self.now.speed, step);
        // Until the GPU is ready, the processor moves things if there aren't too many.
        let early = matches!(self.programs, Programs::Coming(_))
            && self.now.count <= S::PRESETS[self.scene].most;
        if self.now.gpu && !early {
            self.due += due;
            return;
        }
        let stage = self.stage();
        for _ in 0..due {
            stage.step(step);
        }
        self.moved(due);
    }

    /// The place where something is held.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        if let Some(at) = self.held.and_then(|at| self.view.on_canvas(canvas, at)) {
            let stroke = Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 255, 255, 160));
            painter.circle_stroke(at, 6.0, stroke);
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, canvas: &Canvas) {
        let paused = self.clock.paused;
        ui.horizontal(|ui| {
            if ui.button(if paused { "Play" } else { "Pause" }).clicked() {
                self.clock.paused = !paused;
            }
            if ui.button("Throw").clicked() {
                // At the middle, because the pointer is on the button.
                let canvas = Canvas {
                    cursor: None,
                    ..*canvas
                };
                self.throw(&canvas);
            }
            if ui.button("Start over").clicked() {
                self.restart();
            }
        });
        let preset = &S::PRESETS[self.scene];
        let before = self.now;
        let Choices {
            count,
            gravity,
            friction,
            bounciness,
            steps,
            speed,
            dim_sleeping,
            gpu,
            ..
        } = &mut self.now;
        let most = if *gpu {
            preset.most_on_gpu
        } else {
            preset.most
        };
        let restart = labeled_slider(ui, preset.things, count, 1..=most, true);
        labeled_slider(ui, "Gravity", gravity, 0.0..=20.0, false);
        labeled_slider(ui, "Friction", friction, 0.0..=1.5, false);
        ui.add_enabled_ui(!*gpu, |ui| {
            labeled_slider(ui, "Bounciness", bounciness, 0.0..=1.0, false);
        });
        labeled_slider(ui, "Accuracy", steps, 1..=MAX_STEPS, true);

        if preset.most_on_gpu > 0 {
            let text = "For tens of thousands of things. Nothing bounces there.";
            checkbox(ui, gpu, "Run on the GPU").on_hover_text(text);
            if *gpu {
                *bounciness = 0.0;
            }
        }
        if let Some(why) = &self.refused {
            ui.label(RichText::new(format!("Back on the processor: {why}")).size(10.5));
        }
        if *gpu && matches!(self.programs, Programs::Coming(_)) {
            let text = "Getting the GPU ready. The first time takes up to half a minute.";
            ui.label(RichText::new(text).size(10.5));
        }

        section_label(ui, "VIEW");
        labeled_slider(ui, "Speed", speed, 0.05..=2.0, true);
        checkbox(ui, dim_sleeping, "Darken what is at rest");

        section_label(ui, "ENERGY");
        self.show_energy(ui);
        let [all, awake] = self.stage().count();
        let text = format!("{all} bodies, {awake} awake");
        ui.label(RichText::new(text).size(10.5));

        let now = self.now;
        if now.gpu {
            self.refused = None;
        } else if before.gpu {
            self.leave_gpu(None);
        }
        if restart {
            let size = preset.size(self.now.count) / preset.size(before.count);
            self.view.scale(size);
            self.restart();
        } else {
            if now.gravity != before.gravity {
                self.stage().set_gravity(now.gravity);
            }
            if [now.friction, now.bounciness] != [before.friction, before.bounciness] {
                self.stage().set_surface(now.friction, now.bounciness);
            }
        }
    }

    fn hint(&self) -> &'static str {
        match self.view.camera {
            Camera::Flat { .. } => FLAT_HINT,
            Camera::Orbit { .. } => DEEP_HINT,
        }
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        if self.now.gpu {
            self.step_on_gpu(target.gpu, target.patient);
        }
        self.render(target, canvas);
        Ok(())
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "bodies: {:?}", self.now);
        if let Some(stage) = &self.stage {
            let _ = writeln!(out, "count: {:?}", stage.count());
            // The GPU of another machine may round in another way.
            if !self.now.gpu {
                let _ = writeln!(out, "energy: {:?}", stage.energy());
                let _ = writeln!(out, "state: {:016x}", stage.digest());
            }
        }
        if let Some(at) = self.held {
            let digits = if self.now.gpu { 1 } else { 3 };
            let _ = writeln!(out, "hand: {at:.digits$}");
        }
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "steps: {}", self.steps);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage<S: Space>(scene: usize, count: Option<u32>) -> Bodies<S> {
        Bodies::new(BodySetup {
            scene: Some(S::SCENES[scene].slug),
            count,
            seed: None,
            gpu: false,
        })
    }

    /// The smallest and the largest number of things in every scene.
    fn check<S: Space>() {
        assert_eq!(S::SCENES.len(), S::PRESETS.len());
        for (i, preset) in S::PRESETS.iter().enumerate() {
            let slug = S::SCENES[i].slug;
            for count in [1, preset.most] {
                let mut bodies = stage::<S>(i, Some(count));
                let step = bodies.step_time();
                let stage = bodies.stage();
                let [all, _] = stage.count();
                assert!(all >= count as usize, "{slug} has {all} instead of {count}");
                stage.step(step);
                let energy = stage.energy();
                assert!(energy.iter().all(|e| e.is_finite()), "{slug}: {energy:?}");
                let drawing = stage.draw(0.5, true);
                let drawn: usize = drawing.solids.iter().map(Vec::len).sum();
                assert!(drawn + drawing.soft.len() >= count as usize, "{slug}");
                assert!(drawing.solids.len() <= stage.meshes().len(), "{slug}");
            }
        }
    }

    #[test]
    fn scenes_work_with_any_number_of_things() {
        std::thread::scope(|s| {
            s.spawn(check::<dim2::Stage>);
            s.spawn(check::<dim3::Stage>);
        });
    }

    /// Energy that is left after some seconds, as a part of what there was above the lowest
    /// point, which is `lowest` for all bodies together.
    fn kept(slug: &str, seconds: u32, lowest: f32) -> f32 {
        let scene = dim2::SCENES.iter().position(|scene| scene.slug == slug);
        let mut bodies = stage::<dim2::Stage>(scene.expect("a scene in 2D"), None);
        let (step, steps) = (bodies.step_time(), bodies.now.steps);
        let stage = bodies.stage();
        let energy = |stage: &dim2::Stage| stage.energy().iter().sum::<f32>() - lowest;
        let before = energy(stage);
        for _ in 0..seconds * 60 * steps {
            stage.step(step);
        }
        energy(stage) / before
    }

    #[test]
    fn swinging_things_keep_their_energy() {
        // Five balls of 1 kg, 5 m below a beam at 6.5 m.
        let cradle = kept("cradle-2d", 20, 5.0 * 1.5 * 9.81);
        // 60 times two balls of 1 kg, 1.8 and 3.6 m below the hook.
        let pendulums = kept("pendulums-2d", 20, -60.0 * 5.4 * 9.81);
        println!("cradle x{cradle:.4}, pendulums x{pendulums:.4}");
        assert!((cradle - 1.0).abs() < 0.02);
        assert!((pendulums - 1.0).abs() < 0.02);
    }
}
