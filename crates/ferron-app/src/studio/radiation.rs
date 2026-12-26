//! Fast particles, the light they make, X-rays, and what detects them.

mod burst;
mod chamber;
mod coming;
mod crystal;
mod events;
mod film;
mod luggage;
mod pet;
mod phantoms;
mod plot;
mod reactor;
mod scanner;
mod scenes;
mod shower;
mod slice;
mod suitcase;
mod things;

use std::fmt::Write as _;

use anyhow::Result;
use egui::{Color32, FontId, Painter, RichText};
use ferron_core::glam::DVec2;
use ferron_gpu::GpuContext;
use ferron_radiation::{Kernel, Kind, Tracer};
use ferron_view::flights::{Disc, SensorColours};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, Hand, View};
use super::widgets::{card_frame, section_label};
use scenes::{PRESETS, Preset, SCENES};

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RadiationSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub seed: Option<u32>,
    /// What flies.
    pub particle: Option<Kind>,
    /// Of the particle \[MeV\], or what an X-ray tube has \[kV\].
    pub energy: Option<f64>,
    /// How much of its own time a scene shows in a second \[ns\].
    pub speed: Option<f64>,
    /// Of a scan, from top to bottom.
    pub cells: Option<u32>,
    /// How long a scanner takes to go around \[s\].
    pub turn: Option<f64>,
    /// What decays in a PET scanner.
    pub tracer: Option<Tracer>,
    /// How many seconds of a PET scan pass in one.
    pub quick: Option<f64>,
    /// Boron in the water around neutrons, in millionths of its mass.
    pub boron: Option<f64>,
}

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    seed: u32,
    particle: Kind,
    /// \[MeV\]
    energy: f64,
    /// Where it starts \[m\], and which way it flies.
    start: [f64; 3],
    along: [f64; 3],
    /// \[ns\] in a second.
    speed: f64,
    colours: SensorColours,
    /// Whether the walls are also shown rolled out flat.
    unrolled: bool,
    /// Whether another event comes when one is over.
    again: bool,
    /// \[T\]
    field: f64,
    /// Whether there is a plate of lead.
    plate: bool,
    /// How many particles come in next to each other.
    count: u32,
    /// Of a reactor \[W\], and by how much one is above what it needs for a pulse, or 0 if it is steady.
    power: f64,
    pulse: f64,
    exposure: f32,
    /// What a shower goes through.
    block: shower::Block,
    /// What X-rays look through, and whether there is a gold ring on it.
    thing: things::Thing,
    ring: bool,
    /// Of X-rays, in one picture \[µGy\].
    dose: f64,
    /// How wide the place is that they come from \[m\].
    spot: f64,
    /// Whether a panel gets photons one by one, and whether also those that something turned.
    noise: bool,
    scattered: bool,
    /// How long a scanner takes to go around \[s\], and how many cells a scan has from top to bottom.
    turn: f64,
    cells: u32,
    kernel: Kernel,
    /// Whether light is taken for what water makes of it.
    water: bool,
    /// Whether X-rays have all energies that a tube makes, and not only the mean one.
    all_energies: bool,
    /// How fast a belt moves \[m/s\], and whether kinds of matter have colours.
    belt: f64,
    colourful: bool,
    /// Which axis a scan is cut across, and where, from 0 to 1.
    cut: Option<usize>,
    cut_at: f64,
    /// What a PET scan is of, and how it becomes a picture.
    pet: pet::Wish,
    /// How neutrons begin, and in what.
    burst: burst::Wish,
    /// Whether the controls are hidden, so that a picture can take their place too.
    bare: bool,
}

impl Choices {
    /// These with everything that doesn't change what a particle does as it is at first.
    fn event(&self) -> Self {
        Self {
            seed: self.seed,
            particle: self.particle,
            energy: self.energy,
            start: self.start,
            along: self.along,
            block: self.block,
            ..scenes::PLAIN
        }
    }
}

/// Names and values.
type Facts = Vec<(&'static str, String)>;

/// A kind of scene.
trait Show {
    /// Begin again after something was changed.
    fn restart(&mut self);

    fn step(&mut self, now: &mut Choices, dt: f64);

    /// The pointer went down at one place and up at another, in the scene. They are the same for a
    /// click.
    fn aim(&mut self, _now: &mut Choices, _hands: [Hand; 2]) -> bool {
        false
    }

    fn paint(&self, _now: &Choices, _painter: &Painter, _canvas: &Canvas, _view: &View) {}

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui);

    fn facts(&self, now: &Choices) -> Facts;

    /// What is real in the picture, and what is drawn for the eye.
    fn note(&self, now: &Choices) -> String;

    /// `moving` is false for a picture of the same moment once more.
    fn draw(
        &mut self,
        now: &Choices,
        target: Target<'_>,
        canvas: &Canvas,
        view: &View,
        moving: bool,
    ) -> Result<()>;

    fn dump(&self, out: &mut String);
}

/// The scenes, with a camera and a clock.
pub struct Radiation {
    setup: RadiationSetup,
    scene: usize,
    now: Choices,
    view: View,
    show: Box<dyn Show>,
    paused: bool,
    /// Where the left button went down.
    press: Option<(f64, f64)>,
    /// Whether the controls were shown since the last picture.
    shown: bool,
}

impl Radiation {
    pub fn new(setup: RadiationSetup) -> Self {
        let own = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        Self {
            setup,
            scene,
            now: Self::choices(setup, scene),
            view: PRESETS[scene].view(),
            show: (PRESETS[scene].show)(),
            paused: false,
            press: None,
            shown: false,
        }
    }

    /// What a scene starts with.
    fn choices(setup: RadiationSetup, scene: usize) -> Choices {
        let own = setup.scene == Some(SCENES[scene].slug);
        let setup = if own {
            setup
        } else {
            RadiationSetup::default()
        };
        let first = PRESETS[scene].choices;
        Choices {
            seed: setup.seed.unwrap_or(first.seed),
            particle: setup.particle.unwrap_or(first.particle),
            energy: setup.energy.unwrap_or(first.energy),
            speed: setup.speed.unwrap_or(first.speed),
            cells: setup.cells.unwrap_or(first.cells),
            turn: setup.turn.unwrap_or(first.turn),
            pet: pet::Wish {
                tracer: setup.tracer.unwrap_or(first.pet.tracer),
                quick: setup.quick.unwrap_or(first.pet.quick),
                ..first.pet
            },
            burst: burst::Wish {
                boron: setup.boron.unwrap_or(first.burst.boron),
                ..first.burst
            },
            ..first
        }
    }

    fn preset(&self) -> &'static Preset {
        &PRESETS[self.scene]
    }

    /// Another event of the same kind.
    fn next(&mut self) {
        self.now.seed = self.now.seed.wrapping_add(1);
        self.show.restart();
    }
}

impl Simulation for Radiation {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        if fresh || scene != self.scene {
            if scene != self.scene {
                self.show = (PRESETS[scene].show)();
            }
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = Self::choices(self.setup, self.scene);
        self.view = self.preset().view();
        self.paused = false;
        self.press = None;
        self.show.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        let left = MouseButton::Left;
        match input {
            Input::Button { button, pressed } if button == left && pressed => {
                self.press = canvas.cursor;
                // In a flat scene the left button draws a line.
                if self.preset().flat {
                    return;
                }
            }
            Input::Button { button, .. } if button == left => {
                if let (Some(from), Some(to)) = (self.press.take(), canvas.cursor) {
                    let far = libm::hypot(to.0 - from.0, to.1 - from.1);
                    let hands = [from, to]
                        .map(|(x, y)| self.view.under(canvas, Grab::still(DVec2::new(x, y))));
                    if (self.preset().flat || far < 4.0) && self.show.aim(&mut self.now, hands) {
                        self.next();
                    }
                }
            }
            Input::Cursor(..) if self.press.is_some() && self.preset().flat => return,
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.paused = !self.paused,
            Input::Key(KeyCode::KeyN) => self.next(),
            Input::Key(KeyCode::KeyC) => self.show.restart(),
            _ => {}
        }
        self.view.input(input, canvas);
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        let dt = if self.paused { 0.0 } else { f64::from(dt) };
        self.show.step(&mut self.now, dt);
    }

    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        self.show.paint(&self.now, painter, canvas, &self.view);
        if let (Some(from), Some(to), true) = (self.press, canvas.cursor, self.preset().flat) {
            let ends = [from, to].map(|(x, y)| egui::Pos2::new(x as f32, y as f32));
            let grey = Color32::from_rgba_unmultiplied(215, 224, 240, 150);
            painter.line_segment(ends, egui::Stroke::new(1.0, grey));
        }
        // Above the line with what the mouse does, and beside the controls.
        let grey = Color32::from_rgba_unmultiplied(190, 202, 222, 170);
        let wide = (canvas.width as f32 - 345.0).max(280.0);
        let note = self.show.note(&self.now);
        let note = painter.layout(note, FontId::proportional(10.5), grey, wide);
        let at = egui::Pos2::new(22.0, canvas.height as f32 - 40.0 - note.size().y);
        painter.galley(at, note, grey);
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        self.shown = true;
        ui.horizontal(|ui| {
            let text = if self.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.paused = !self.paused;
            }
            if ui.button("Start over").clicked() {
                self.show.restart();
            }
            if self.preset().random && ui.button("Another one").clicked() {
                self.next();
            }
        });
        self.show.controls(&mut self.now, ui);
        section_label(ui, "MEASURED HERE");
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            for (name, value) in self.show.facts(&self.now) {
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
        self.now.bare = !std::mem::take(&mut self.shown);
        self.show.draw(&self.now, target, canvas, &self.view, true)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.now.bare = !std::mem::take(&mut self.shown);
        self.show.draw(&self.now, target, canvas, &self.view, false)
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "radiation: {:?}", self.now);
        for (name, value) in self.show.facts(&self.now) {
            let _ = writeln!(out, "{name}: {value}");
        }
        self.show.dump(out);
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "paused: {}", self.paused);
    }
}

/// The name of a particle for the user.
fn name(kind: Kind) -> &'static str {
    match kind {
        Kind::Photon => "Gamma",
        Kind::Electron => "Electron",
        Kind::Positron => "Positron",
        Kind::Muon => "Muon",
        Kind::AntiMuon => "Antimuon",
        Kind::Pion => "Pion",
        Kind::AntiPion => "Antipion",
        Kind::Proton => "Proton",
    }
}

/// Linear sRGB for the track of a particle.
fn colour(kind: Kind) -> [f32; 3] {
    match kind {
        Kind::Photon => [0.12, 0.35, 0.12],
        Kind::Electron => [0.15, 0.75, 1.0],
        Kind::Positron => [1.0, 0.2, 0.55],
        Kind::Muon | Kind::AntiMuon => [1.0, 0.55, 0.12],
        Kind::Pion | Kind::AntiPion => [1.0, 0.85, 0.3],
        Kind::Proton => [0.9, 0.9, 0.9],
    }
}

/// An energy \[MeV\] for the user.
fn energy(value: f64) -> String {
    let (value, unit) = match value {
        v if v < 1e-3 => (v * 1e6, "eV"),
        v if v < 1.0 => (v * 1e3, "keV"),
        v if v < 1e3 => (v, "MeV"),
        v if v < 1e6 => (v * 1e-3, "GeV"),
        v if v < 1e9 => (v * 1e-6, "TeV"),
        v => (v * 1e-9, "PeV"),
    };
    if value < 9.995 {
        format!("{value:.2} {unit}")
    } else {
        format!("{value:.0} {unit}")
    }
}

/// A large number for the user.
fn many(value: f64) -> String {
    match value {
        v if v < 1e4 => format!("{v:.0}"),
        v if v < 1e6 => format!("{:.1} thousand", v * 1e-3),
        v if v < 1e9 => format!("{:.2} million", v * 1e-6),
        v => format!("{:.2} billion", v * 1e-9),
    }
}

/// How much slower than in reality, if a scene shows `speed` ns in a second.
fn slowed(speed: f64) -> String {
    format!("slowed down {} times", many(1e9 / speed))
}

fn small(v: [f64; 3]) -> [f32; 3] {
    v.map(|v| v as f32)
}

/// Sensors on the graphics card.
fn stored(gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, discs: &[Disc]) -> wgpu::Buffer {
    let buffer = gpu.storage_buffer("discs", size_of_val(discs) as u32 / 4);
    gpu.record_write(encoder, &buffer, discs);
    buffer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_short() {
        assert_eq!(energy(0.662), "662 keV");
        assert_eq!(energy(1000.0), "1.00 GeV");
        assert_eq!(energy(3.5e8), "350 TeV");
        assert_eq!(many(162_345.0), "162.3 thousand");
        assert_eq!(slowed(25.0), "slowed down 40.00 million times");
        assert_eq!(SCENES.len(), PRESETS.len());
    }
}
