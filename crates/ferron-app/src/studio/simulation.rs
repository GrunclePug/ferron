//! What the studio asks of a simulation.
//!
//! A simulation is a module that implements [`Simulation`], plus one line in
//! [`simulations`](super::simulations). It owns its state and its GPU resources. The studio
//! owns the window, the panels around the controls, the clock and the scene menu.

use std::time::Instant;

use anyhow::Result;
use egui::Painter;
use ferron_denoise::dlss::Dlss;
use ferron_gpu::GpuContext;
use winit::event::MouseButton;
use winit::keyboard::{KeyCode, ModifiersState};

/// One entry in the scene menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scene {
    /// Name for the command line, screenshots and state dumps.
    pub slug: &'static str,
    /// Tab that lists it. A name that no other scene uses adds a tab.
    pub tab: &'static str,
    /// Short name in the menu.
    pub label: &'static str,
    /// Full name above the controls.
    pub title: &'static str,
    /// Kind of scene, next to the title.
    pub badge: &'static str,
    /// Keys that open it.
    pub keys: &'static [KeyCode],
}

/// One piece of user input, from the window or from a headless script.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Input {
    /// Handled by the studio. Simulations read [`Canvas::shift`] instead.
    Modifiers(ModifiersState),
    /// Pointer position in physical pixels.
    Cursor(f64, f64),
    Button {
        button: MouseButton,
        pressed: bool,
    },
    /// Scroll wheel lines, positive away from the user.
    Scroll(f32),
    /// Key press, again and again while it is held.
    Key(KeyCode),
    /// A key is up again.
    KeyUp(KeyCode),
    /// How far the mouse went to the right and down while the simulation holds the pointer.
    Turn(f64, f64),
    /// The window isn't in front any more, so nobody will say which keys and buttons go up.
    Away,
}

/// The canvas and the clock at the time of a call.
#[derive(Debug, Clone, Copy)]
pub struct Canvas {
    /// Size in physical pixels, at least 1.
    pub width: u32,
    pub height: u32,
    /// Where the pointer was before the current input, in physical pixels.
    pub cursor: Option<(f64, f64)>,
    pub shift: bool,
    /// Wall clock in the window, a fixed step per frame when headless. For telling when the
    /// user has stopped dragging, never for physics.
    pub now: Instant,
}

impl Canvas {
    /// Width over height.
    pub fn aspect(&self) -> f64 {
        f64::from(self.width) / f64::from(self.height)
    }
}

/// Where a simulation draws.
pub struct Target<'a> {
    pub gpu: &'a GpuContext,
    /// To make pictures clear, if the graphics card has it and it is wanted.
    pub dlss: Option<&'a Dlss>,
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// Covers the whole canvas. Nothing has been drawn to it yet.
    pub view: &'a wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    /// Wait for work in other threads, so that a headless run does the same every time.
    pub patient: bool,
}

/// A simulation the studio can show.
///
/// Each frame the studio passes on the input, then calls `step`, `paint`, `controls` and
/// `draw` in that order. It leaves a simulation alone while another one is open. GPU
/// resources are created by the first `draw`, so a simulation nobody opens costs nothing.
pub trait Simulation {
    /// Its entries in the scene menu, always the same ones. At least one.
    fn scenes(&self) -> &'static [Scene];

    /// Parts of a long menu, each with its name and the slug of its first scene, in the order of
    /// [`Self::scenes`]. The first part starts with the first scene. Without any, the menu shows
    /// all scenes at once.
    fn parts(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }

    /// Show `scenes()[scene]`. `fresh` is false when the user returns to a tab instead of
    /// picking the scene, so a simulation can carry on where it was.
    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas);

    /// Put the open scene back to how it started.
    fn reset(&mut self, canvas: &Canvas);

    /// Handle an input that neither the studio nor its panels wanted.
    fn input(&mut self, input: Input, canvas: &Canvas);

    /// Whether it wants the pointer for itself, to look around. Then the pointer is hidden, and all input
    /// goes to the simulation, also what the studio has keys for.
    fn holds_pointer(&self) -> bool {
        false
    }

    /// Let `dt` seconds pass.
    fn step(&mut self, dt: f32, canvas: &Canvas);

    /// Paint handles and labels over the picture. Skipped while the UI is hidden.
    fn paint(&self, _painter: &Painter, _canvas: &Canvas) {}

    /// Show its controls and apply what the user changes.
    fn controls(&mut self, ui: &mut egui::Ui, canvas: &Canvas);

    /// What the mouse and keys do, in one line.
    fn hint(&self) -> &'static str;

    /// Draw the next frame.
    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()>;

    /// Draw the current picture again without moving on, at full quality, for a screenshot.
    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()>;

    /// Keep the number of pixels that light gets from now on, so that one can compare how long it takes.
    fn hold_size(&mut self) {}

    /// Milliseconds that the graphics card took for each step of a recent picture, if it is known.
    fn steps(&self) -> &[(&'static str, f64)] {
        &[]
    }

    /// Write its state as `name: value` lines, for tests. Two runs with the same input have
    /// to write the same bytes.
    fn dump(&self, out: &mut String);
}
