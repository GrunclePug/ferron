//! The rotating black hole, seen by a camera in orbit around it. The modules below have all the
//! other scenes with black holes.

mod merger;
mod near;
mod radio;
mod shared;

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferron_blackhole::gpu_tracer::{BlackHolePipeline, DebugView, FrameView, RenderSettings};
use ferron_blackhole::kerr::{
    Camera, KerrParams, MAX_CAMERA_RADIUS, MAX_SPIN, MIN_CAMERA_HORIZON_MARGIN, r_plus,
};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::widgets::{checkbox, chip, labeled_slider, section_label};

pub use shared::{APART, HoleSetup, SPEED};

/// All scenes with black holes but the first one.
pub fn worlds(setup: HoleSetup) -> Vec<Box<dyn Simulation>> {
    vec![
        Box::new(near::Near::new(setup)),
        Box::new(radio::Radio::new(setup)),
        Box::new(merger::Pair::new(setup)),
    ]
}

static SCENES: [Scene; 1] = [Scene {
    slug: "blackhole-3d",
    tab: "Space",
    label: "Black Hole 3D",
    title: "Kerr Black Hole",
    badge: "3D RELATIVITY",
    keys: &[KeyCode::Digit0, KeyCode::Backquote],
}];

/// How long after the last move the picture goes back to full resolution.
const SETTLE: Duration = Duration::from_millis(120);

/// A black hole and how to look at it.
#[derive(Debug, Clone, Copy)]
pub struct BlackHoleView {
    pub camera: Camera,
    pub params: KerrParams,
    pub settings: RenderSettings,
}

impl Default for BlackHoleView {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            params: KerrParams::new(0.95, 16.0, 1000.0),
            settings: RenderSettings::default(),
        }
    }
}

pub struct BlackHole {
    start: BlackHoleView,
    view: BlackHoleView,
    orbiting: bool,
    /// When the view last moved. Drawn at half resolution until it has settled.
    moved: Option<Instant>,
    /// Created by the first draw.
    pipeline: Option<BlackHolePipeline>,
}

impl BlackHole {
    pub fn new(start: BlackHoleView) -> Self {
        Self {
            start,
            view: start,
            orbiting: false,
            moved: None,
            pipeline: None,
        }
    }

    fn key(&mut self, code: KeyCode) {
        let BlackHoleView {
            params, settings, ..
        } = &mut self.view;
        match code {
            KeyCode::Equal => settings.exposure = (settings.exposure * 1.2).min(16.0),
            KeyCode::Minus => settings.exposure = (settings.exposure / 1.2).max(0.05),
            KeyCode::BracketRight => params.spin = (params.spin + 0.05).clamp(-MAX_SPIN, MAX_SPIN),
            KeyCode::BracketLeft => params.spin = (params.spin - 0.05).clamp(-MAX_SPIN, MAX_SPIN),
            KeyCode::KeyD => settings.disk_enabled = !settings.disk_enabled,
            _ => {}
        }
    }

    /// Trace `width` x `height` pixels and stretch them over the canvas.
    fn trace(
        &mut self,
        (width, height): (u32, u32),
        target: Target<'_>,
        canvas: &Canvas,
    ) -> Result<()> {
        if self.pipeline.is_none() {
            let pipeline = BlackHolePipeline::new(target.gpu, width, height, target.format)
                .context("set up the black hole")?;
            self.pipeline = Some(pipeline);
        }
        let pipeline = self.pipeline.as_mut().expect("created above if missing");
        pipeline.ensure_size(target.gpu, width, height)?;
        pipeline.encode_frame(
            target.gpu,
            target.encoder,
            target.view,
            FrameView {
                camera: &self.view.camera,
                params: &self.view.params,
                settings: &self.view.settings,
                display_aspect: canvas.aspect(),
            },
            false,
        );
        Ok(())
    }
}

impl Simulation for BlackHole {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    /// The view stays as it was, even when the scene is picked again. Only a reset moves it.
    fn open(&mut self, _scene: usize, _fresh: bool, _canvas: &Canvas) {
        self.orbiting = false;
        self.moved = None;
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.view = self.start;
        self.moved = None;
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button { pressed: false, .. } => self.orbiting = false,
            Input::Button {
                button: MouseButton::Left,
                ..
            } => self.orbiting = true,
            Input::Cursor(x, y) => {
                if self.orbiting
                    && let Some((px, py)) = canvas.cursor
                {
                    let camera = &mut self.view.camera;
                    camera.azimuth =
                        (camera.azimuth - (x - px) * 0.006).rem_euclid(std::f64::consts::TAU);
                    camera.inclination = (camera.inclination - (y - py) * 0.006)
                        .clamp(0.01, std::f64::consts::PI - 0.01);
                    self.moved = Some(canvas.now);
                }
            }
            Input::Scroll(lines) => {
                let closest = r_plus(self.view.params.spin) + MIN_CAMERA_HORIZON_MARGIN;
                let factor = libm::exp(-f64::from(lines) * 0.1);
                let camera = &mut self.view.camera;
                camera.radius = (camera.radius * factor).clamp(closest, MAX_CAMERA_RADIUS);
                self.moved = Some(canvas.now);
            }
            Input::Key(code) => self.key(code),
            _ => {}
        }
    }

    fn step(&mut self, _dt: f32, canvas: &Canvas) {
        if !self.orbiting
            && self
                .moved
                .is_some_and(|t| canvas.now.saturating_duration_since(t) >= SETTLE)
        {
            self.moved = None;
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, canvas: &Canvas) {
        let BlackHoleView {
            params, settings, ..
        } = &mut self.view;
        let mut moved = false;

        let mut spin = params.spin as f32;
        if labeled_slider(ui, "Spin a", &mut spin, -0.998..=0.998, false) {
            params.spin = f64::from(spin);
            moved = true;
        }
        moved |= checkbox(ui, &mut settings.disk_enabled, "Accretion Disk").changed();
        if settings.disk_enabled {
            labeled_slider(
                ui,
                "Peak Temp (K)",
                &mut settings.disk_peak_temp_k,
                2500.0..=12000.0,
                false,
            );
        }
        labeled_slider(ui, "Exposure", &mut settings.exposure, 0.15..=6.0, true);

        section_label(ui, "VIEW");
        ui.horizontal_wrapped(|ui| {
            for (label, view) in [
                ("Beauty", DebugView::Beauty),
                ("Steps", DebugView::StepHeatmap),
                ("Redshift", DebugView::Redshift),
                ("Hits", DebugView::HitClass),
            ] {
                if chip(ui, label, settings.debug_view == view) {
                    settings.debug_view = view;
                }
            }
        });
        if moved {
            self.moved = Some(canvas.now);
        }
    }

    fn hint(&self) -> &'static str {
        "LMB Orbit · Scroll Zoom · H Hide UI"
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let size = if self.moved.is_none() {
            (canvas.width, canvas.height)
        } else {
            ((canvas.width / 2).max(1), (canvas.height / 2).max(1))
        };
        self.trace(size, target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.trace((canvas.width, canvas.height), target, canvas)
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "params: {:?}", self.view.params);
        let _ = writeln!(out, "settings: {:?}", self.view.settings);
        let _ = writeln!(out, "full_res: {}", self.moved.is_none());
    }
}
