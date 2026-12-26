//! The gas of a scene, with what was measured and what draws it.

use anyhow::Result;
use egui::Painter;
use ferron_gpu::GpuContext;
use ferron_plasma::{
    Arrows, Hole, Look, Method, Plasma, Poke, Progress, Settings, Slopes, State, Steps, Totals,
    World,
};
use ferron_view::camera::{Camera, Picture};
use ferron_view::magnetic::{Cut, MagneticGrid, MagneticRenderer, MagneticStyle};

use super::Choices;
use super::scenes::{Preset, Sight};
use super::story::Story;
use super::telescope::Telescope;
use crate::studio::simulation::{Canvas, Target};

/// Every one of so many steps is measured around a hole.
const EVERY: u32 = 8;

/// Gas that moves.
pub struct Run {
    plasma: Plasma,
    grid: MagneticGrid,
    /// Built by the first picture.
    renderer: Option<MagneticRenderer>,
    pub telescope: Option<Telescope>,
    seeds: Vec<[f32; 3]>,
    pub story: Story,
    /// What is made of a row of cells.
    follow: Option<fn(&[State<f32>]) -> f64>,
    /// The parts of the next numbers that have come back, and whether some are on their way.
    arrived: (Option<Progress>, Option<Totals>, Option<Vec<State<f32>>>),
    asked: bool,
    /// What it follows already.
    tuned: Option<Choices>,
}

/// How gas is followed in all scenes.
pub fn method(now: &Choices) -> Method {
    if now.curved {
        Method {
            slopes: Slopes::Curved,
            steps: Steps::Three,
            ..Method::default()
        }
    } else {
        Method::default()
    }
}

impl Run {
    pub fn new(gpu: &GpuContext, preset: &Preset, now: &Choices) -> Result<Self> {
        let mut plasma = (preset.start)(gpu, now)?;
        let first = plasma.read_totals(gpu)?;
        let grid = match plasma.settings().world {
            World::Flat { cells, spacing, .. } => MagneticGrid::Box {
                cells,
                spacing: spacing as f32,
            },
            World::Hole(hole) => {
                plasma.watch(gpu, hole.horizon(), EVERY);
                MagneticGrid::Ball {
                    cells: hole.cells,
                    inner: hole.inner as f32,
                    outer: hole.outer as f32,
                    squeeze: hole.squeeze as f32,
                    hole: hole.horizon() as f32,
                }
            }
        };
        // How long a step is shows after the first one.
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        plasma.encode(gpu, &mut encoder, 1);
        gpu.queue.submit(Some(encoder.finish()));
        let progress = plasma.read_progress(gpu)?;
        let telescope = preset.telescope.then(|| Telescope::new(gpu, &plasma));
        Ok(Self {
            seeds: (preset.seeds)(now),
            grid,
            renderer: None,
            telescope,
            story: Story::new(progress, first),
            follow: preset.follow,
            arrived: (None, None, None),
            asked: false,
            tuned: None,
            plasma,
        })
    }

    pub fn world(&self) -> World {
        self.plasma.settings().world
    }

    pub fn settings(&self) -> &Settings {
        self.plasma.settings()
    }

    /// The hole that it is around.
    pub fn hole(&self) -> Option<Hole> {
        match self.world() {
            World::Hole(hole) => Some(hole),
            World::Flat { .. } => None,
        }
    }

    /// How many steps were asked for.
    pub fn steps(&self) -> u64 {
        self.plasma.steps()
    }

    /// Follow the choices that don't need a new start.
    pub fn tune(&mut self, preset: &Preset, now: &Choices) {
        if self.tuned != Some(*now) {
            (preset.tune)(&mut self.plasma, now);
            self.tuned = Some(*now);
        }
    }

    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        self.plasma.encode(gpu, encoder, steps);
    }

    pub fn poke(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, poke: Poke) {
        self.plasma.poke(gpu, encoder, poke);
    }

    /// Ask for the numbers after the last step.
    pub fn watch(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if !self.asked {
            self.plasma.encode_progress(gpu, encoder);
            self.plasma.encode_totals(gpu, encoder);
            self.plasma.encode_falls(gpu, encoder);
            if self.follow.is_some() {
                let [_, y, z] = self.plasma.cells();
                self.plasma.encode_row(gpu, encoder, [y / 2, z / 2]);
            }
            self.asked = true;
        }
    }

    /// Take what has come back.
    pub fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()> {
        let (progress, totals, row) = &mut self.arrived;
        if let Some(new) = self.plasma.take_progress(gpu, patient)? {
            *progress = Some(new);
        }
        if let Some(new) = self.plasma.take_totals(gpu, patient)? {
            *totals = Some(new);
        }
        if let Some(new) = self.plasma.take_row(gpu, patient)? {
            *row = Some(new);
        }
        if let Some(falls) = self.plasma.take_falls(gpu, patient)? {
            self.story.add_falls(&falls);
        }
        if let (Some(at), Some(all)) = (*progress, *totals)
            && (row.is_some() || self.follow.is_none())
        {
            let row = row.as_ref().zip(self.follow);
            let followed = row.map(|(row, follow)| follow(row));
            self.story.add(at, all, followed);
            self.arrived = (None, None, None);
            self.asked = false;
        }
        if let Some(telescope) = &mut self.telescope {
            telescope.listen(gpu, patient)?;
        }
        Ok(())
    }

    pub fn draw(
        &mut self,
        target: Target<'_>,
        canvas: &Canvas,
        camera: &Camera,
        preset: &Preset,
        now: &Choices,
    ) -> Result<()> {
        let Target {
            gpu,
            encoder,
            view,
            format,
            ..
        } = target;
        let shown = &preset.looks[now.look];
        let look = Look {
            quantity: shown.quantity,
            arrows: if now.motion {
                Arrows::Speed
            } else {
                Arrows::Field
            },
        };
        let time = self.story.time();
        let values = self.plasma.encode_look(gpu, encoder, look);
        let style = MagneticStyle {
            colours: shown.colours,
            range: shown.range,
            logarithms: shown.logarithms,
            strongest: preset.strongest[usize::from(now.motion)],
            background: [0.004, 0.005, 0.008],
            cut: match preset.sights[now.sight].0 {
                Sight::Side => Cut::Axis(now.place * std::f32::consts::PI),
                Sight::Above => Cut::Equator,
                Sight::Plane | Sight::Space => Cut::Layer(now.place),
            },
            streaks: now.streaks,
            // Only the motion goes anywhere.
            phase: if now.motion {
                (0.7 * time / f64::from(preset.pace)).rem_euclid(1.0) as f32
            } else {
                0.0
            },
            fog: preset.fog * now.fog,
            seeds: &self.seeds,
            part: preset.part,
            width: canvas.height as f32 / 500.0,
            threads: preset.threads,
        };
        let renderer = self
            .renderer
            .get_or_insert_with(|| MagneticRenderer::new(gpu, format));
        let picture = Picture {
            view,
            width: canvas.width,
            height: canvas.height,
        };
        renderer.encode(gpu, encoder, picture, camera, self.grid, values, &style);
        if let Some(telescope) = &mut self.telescope {
            let target = Target {
                gpu,
                dlss: None,
                encoder,
                view,
                format,
                patient: target.patient,
            };
            telescope.draw(target, canvas, &mut self.plasma, time, now)?;
        }
        Ok(())
    }

    /// Write over the picture.
    pub fn label(&self, painter: &Painter, canvas: &Canvas, now: &Choices) {
        if let Some(telescope) = &self.telescope {
            telescope.label(painter, canvas, now);
        }
    }
}
