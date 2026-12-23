//! The Vicsek model in the studio.

use ferron_core::Dim;
use ferron_particles::{GridSettings, Noise, Vicsek};
use ferron_view::points::PointShape;
use winit::keyboard::KeyCode;

use super::{Hand, Model, Preset, scene};
use crate::studio::simulation::Scene;
use crate::studio::widgets::{chip, labeled_slider, section_label};

/// Seconds for one step, which has no length of its own.
const STEP: f32 = 1.0 / 60.0;

impl<D: Dim> Model for Vicsek<D> {
    type Dim = D;
    type Rules = Self;

    const SCENES: [&'static [Scene]; 2] = [
        &[scene(
            "vicsek-2d",
            "Vicsek 2D",
            "Vicsek Model",
            "2D",
            &[KeyCode::KeyV],
        )],
        &[scene(
            "vicsek-3d",
            "Vicsek 3D",
            "Vicsek Model",
            "3D",
            &[KeyCode::KeyX],
        )],
    ];
    const HINTS: [&'static str; 2] = [
        "Drag Pan · Scroll Zoom · Space Pause · N New Noise · C Scatter · H Hide UI",
        "Drag Orbit · Scroll Zoom · Space Pause · N New Noise · C Scatter · H Hide UI",
    ];
    // Just below the noise at which they stop agreeing, where they travel in bands.
    const PRESETS: [Preset; 2] = [
        Preset {
            count: 32_000,
            species: 1,
            radius: 0.01,
            seed: 1,
            size: 0.4,
            by_direction: true,
        },
        Preset {
            count: 32_000,
            species: 1,
            radius: 0.025,
            seed: 1,
            size: 0.25,
            by_direction: true,
        },
    ];
    const RENEW: &'static str = "New noise";
    const MAX_SPECIES: u32 = 1;
    const SHAPE: PointShape = PointShape::Dart;

    fn new(grid: GridSettings<D>, _species: u32, seed: u32) -> Self {
        Self {
            grid,
            speed: 0.5,
            noise: Noise::Vectorial(0.58),
            seed,
        }
    }

    fn rules(&self, _hand: Option<Hand>) -> Self {
        self.clone()
    }

    fn grid(&self) -> &GridSettings<D> {
        &self.grid
    }

    fn grid_mut(&mut self) -> &mut GridSettings<D> {
        &mut self.grid
    }

    fn renew(&mut self, seed: u32) {
        self.seed = seed;
    }

    fn step_time(&self) -> f32 {
        STEP
    }

    /// Velocities are for a whole step, and lead exactly from the last position to this one.
    fn ahead(&self, owed: f32) -> f32 {
        owed / STEP - 1.0
    }

    fn start_speed(&self) -> f32 {
        self.speed * self.grid.radius
    }

    fn apart(&self) -> f32 {
        self.grid.radius
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "NOISE");
        let mut amount = self.noise.amount();
        let mut vectorial = matches!(self.noise, Noise::Vectorial(_));
        ui.horizontal(|ui| {
            if chip(ui, "In what they see", vectorial) {
                vectorial = true;
            }
            if chip(ui, "In how they turn", !vectorial) {
                vectorial = false;
            }
        });
        labeled_slider(ui, "Amount", &mut amount, 0.0..=1.0, false);
        self.noise = if vectorial {
            Noise::Vectorial(amount)
        } else {
            Noise::Angular(amount)
        };
        labeled_slider(ui, "Way per step", &mut self.speed, 0.01..=1.0, true);
    }
}
