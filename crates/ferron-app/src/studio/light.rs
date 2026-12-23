//! The photon pipeline as the light simulations use it: exposure, transport mode and the
//! light, quick frames shown while something is being dragged.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use egui::{Color32, Pos2, RichText};
use ferron_photons::frame::PhotonFrame;
use ferron_photons::gpu_sim::{PhotonPipeline, PhotonSettings};
use ferron_photons::scene::PhotonMode;
use ferron_space::planets;
use winit::keyboard::KeyCode;

use super::simulation::{Canvas, Target};
use super::widgets::{chip, labeled_slider, section_label};

/// Stop adding photons to a steady picture after this many frames, to save power.
const MAX_CONVERGED_FRAMES: u64 = 256;

/// How long after the last edit the picture counts as being edited.
const SETTLE: Duration = Duration::from_millis(120);

/// The part of the flat world that the canvas shows.
#[derive(Debug, Clone, Copy)]
pub struct FlatView {
    /// World position in the middle.
    pub center: [f32; 2],
    /// World distance from the middle to the top edge.
    pub half_height: f32,
}

impl FlatView {
    /// World position of a pixel.
    pub fn to_world(self, (x, y): (f64, f64), canvas: &Canvas) -> [f32; 2] {
        let half_w = self.half_height * canvas.aspect() as f32;
        let u = (x / f64::from(canvas.width)) as f32;
        let v = (y / f64::from(canvas.height)) as f32;
        [
            self.center[0] + (u * 2.0 - 1.0) * half_w,
            self.center[1] + (1.0 - v * 2.0) * self.half_height,
        ]
    }

    /// UI position of a world position.
    pub fn to_egui(self, world: [f32; 2], canvas: &Canvas, pixels_per_point: f32) -> Pos2 {
        let fw = canvas.width as f32;
        let fh = canvas.height as f32;
        let half_w = self.half_height * (fw / fh);
        let u = (world[0] - self.center[0]) / half_w * 0.5 + 0.5;
        let v = 0.5 - (world[1] - self.center[1]) / self.half_height * 0.5;
        Pos2::new((u * fw) / pixels_per_point, (v * fh) / pixels_per_point)
    }
}

/// A picture made of photons, and how to expose it.
pub struct Light {
    /// Created by the first draw.
    pipeline: Option<PhotonPipeline>,
    settings: PhotonSettings,
    last_edit: Option<Instant>,
}

impl Light {
    pub fn new(settings: PhotonSettings) -> Self {
        Self {
            pipeline: None,
            settings,
            last_edit: None,
        }
    }

    /// Start over with an empty picture and a new pulse.
    pub fn restart(&mut self) {
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.reset_accumulation();
        }
    }

    /// Forget the steady picture, because what it shows has changed.
    pub fn clear(&mut self) {
        if let Some(pipeline) = &mut self.pipeline
            && self.settings.mode == PhotonMode::Accumulate
        {
            pipeline.clear_accumulation();
        }
    }

    /// Fade the steady picture into the next frame, because the scene moved a little.
    pub fn blend(&mut self) {
        if let Some(pipeline) = &mut self.pipeline
            && self.settings.mode == PhotonMode::Accumulate
        {
            pipeline.blend_accumulation();
        }
    }

    /// The user is changing things by hand: draw quick frames until a moment after `now`.
    pub fn touch(&mut self, now: Instant) {
        self.last_edit = Some(now);
    }

    /// Handle the keys that every light simulation has.
    pub fn key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Equal => {
                self.settings.exposure = (self.settings.exposure * 1.2).min(16.0);
                self.clear();
            }
            KeyCode::Minus => {
                self.settings.exposure = (self.settings.exposure / 1.2).max(0.05);
                self.clear();
            }
            KeyCode::KeyC => self.clear(),
            KeyCode::KeyM => {
                self.settings.mode = match self.settings.mode {
                    PhotonMode::Accumulate => PhotonMode::Pulse,
                    PhotonMode::Pulse => PhotonMode::Accumulate,
                };
                self.restart();
            }
            KeyCode::Space => match self.settings.mode {
                PhotonMode::Pulse => self.pulse(),
                PhotonMode::Accumulate => self.clear(),
            },
            _ => {}
        }
    }

    fn pulse(&mut self) {
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.trigger_pulse();
        }
    }

    /// Controls for a steady picture or a travelling wavefront.
    pub fn transport_controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "TRANSPORT");
        let mut restart = false;
        ui.horizontal(|ui| {
            for (label, mode) in [
                ("Steady", PhotonMode::Accumulate),
                ("Wavefront", PhotonMode::Pulse),
            ] {
                if chip(ui, label, self.settings.mode == mode) && self.settings.mode != mode {
                    self.settings.mode = mode;
                    restart = true;
                }
            }
            if self.settings.mode == PhotonMode::Pulse {
                if ui.button("Pulse").clicked() {
                    self.pulse();
                }
            } else {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let frames = self.frames().min(MAX_CONVERGED_FRAMES);
                    ui.label(
                        RichText::new(format!("{}%", frames * 100 / MAX_CONVERGED_FRAMES))
                            .monospace()
                            .size(10.5)
                            .color(Color32::from_rgb(122, 134, 152)),
                    );
                });
            }
        });
        if restart {
            self.restart();
        }

        if self.settings.mode == PhotonMode::Pulse {
            labeled_slider(
                ui,
                "Trail",
                &mut self.settings.pulse_decay,
                0.65..=0.96,
                false,
            );
        }
    }

    /// Exposure slider. Returns whether it was moved.
    pub fn exposure_control(&mut self, ui: &mut egui::Ui) -> bool {
        labeled_slider(
            ui,
            "Exposure",
            &mut self.settings.exposure,
            0.15..=4.0,
            true,
        )
    }

    /// Frames in the steady picture so far.
    fn frames(&self) -> u64 {
        self.pipeline.as_ref().map_or(0, |p| p.accum_frames())
    }

    /// Draw the next frame of `frame`. `dragging` keeps the quick frames going.
    pub fn draw(
        &mut self,
        frame: &PhotonFrame,
        dragging: bool,
        target: Target<'_>,
        canvas: &Canvas,
    ) -> Result<()> {
        let edited_just_now = self
            .last_edit
            .is_some_and(|t| canvas.now.saturating_duration_since(t) < SETTLE);
        let quick = dragging || edited_just_now;
        if self.settings.interactive_drag && !quick {
            // Quick frames are noisier, so they don't count towards the settled picture.
            self.clear();
        }
        self.settings.interactive_drag = quick;

        let settings = self.settings;
        let pipeline = self.sized_pipeline(&target, canvas)?;
        let converged = settings.mode == PhotonMode::Accumulate
            && !quick
            && pipeline.is_converged(MAX_CONVERGED_FRAMES);
        if converged {
            pipeline.encode_present_only(target.gpu, target.encoder, target.view);
        } else {
            pipeline.encode_frame(
                target.gpu,
                target.encoder,
                target.view,
                frame,
                &settings,
                false,
            );
        }
        Ok(())
    }

    /// Draw the picture as it is.
    pub fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let pipeline = self.sized_pipeline(&target, canvas)?;
        pipeline.encode_present_only(target.gpu, target.encoder, target.view);
        Ok(())
    }

    /// The pipeline, created or resized to fit the canvas.
    fn sized_pipeline(
        &mut self,
        target: &Target<'_>,
        canvas: &Canvas,
    ) -> Result<&mut PhotonPipeline> {
        let (width, height) = (canvas.width, canvas.height);
        if self.pipeline.is_none() {
            let mut pipeline = PhotonPipeline::new(
                target.gpu,
                width,
                height,
                self.settings.num_photons,
                target.format,
                Some(planets::images()),
            )
            .context("set up the light simulation")?;
            pipeline.reset_accumulation();
            self.pipeline = Some(pipeline);
        }
        let pipeline = self.pipeline.as_mut().expect("created above if missing");
        pipeline.ensure_size(target.gpu, width, height)?;
        Ok(pipeline)
    }

    pub fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "photon_settings: {:?}", self.settings);
        let _ = writeln!(out, "photon_accum_frames: {}", self.frames());
    }
}
