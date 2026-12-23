//! Particle Lenia in the studio.

use ferron_core::{Dim, Rng};
use ferron_particles::{GridSettings, Lenia};
use ferron_view::points::PointShape;
use winit::keyboard::KeyCode;

use super::{Hand, Model, ORBIT_HINT, PAN_HINT, Preset, pick, scene};
use crate::studio::simulation::Scene;
use crate::studio::widgets::{labeled_slider, section_label};

/// Seconds for one step.
const STEP: f32 = 1.0 / 240.0;

impl<D: Dim> Model for Lenia<D> {
    type Dim = D;
    type Rules = Self;

    const SCENES: [&'static [Scene]; 2] = [
        &[scene(
            "lenia-2d",
            "Lenia 2D",
            "Particle Lenia",
            "2D",
            &[KeyCode::KeyU],
        )],
        &[scene(
            "lenia-3d",
            "Lenia 3D",
            "Particle Lenia",
            "3D",
            &[KeyCode::KeyI],
        )],
    ];
    const HINTS: [&'static str; 2] = [PAN_HINT, ORBIT_HINT];
    const PRESETS: [Preset; 2] = [
        Preset {
            count: 4500,
            species: 1,
            radius: 0.1,
            seed: 1,
            size: 0.4,
            by_direction: true,
        },
        Preset {
            count: 4000,
            species: 1,
            radius: 0.25,
            seed: 1,
            size: 0.4,
            by_direction: true,
        },
    ];
    const RENEW: &'static str = "New rules";
    const MAX_SPECIES: u32 = 1;
    const SHAPE: PointShape = PointShape::Round;

    /// The values from the article that introduced it.
    fn new(grid: GridSettings<D>, _species: u32, _seed: u32) -> Self {
        let (ring, width) = pick::<D, _>([(4.0, 1.0), (4.3, 1.1)]);
        let (density, tolerance) = pick::<D, _>([(0.6, 0.15), (0.23, 0.06)]);
        Self {
            grid,
            ring,
            width,
            density,
            tolerance,
            repulsion: 1.0,
            time_step: 0.1,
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
        let mut rng = Rng::new(u64::from(seed), 0);
        let mut between = |low: f32, high: f32| low + (high - low) * rng.next_f32();
        let usual = Self::new(self.grid, 1, seed);
        self.ring = between(2.0, 6.0);
        self.width = between(0.5, 1.5);
        self.density = usual.density * between(0.5, 1.3);
        self.tolerance = self.density * between(0.1, 0.4);
        self.repulsion = between(0.6, 2.0);
    }

    fn step_time(&self) -> f32 {
        STEP
    }

    /// Velocities are for the time of the model, and lead exactly from the last position to this
    /// one.
    fn ahead(&self, owed: f32) -> f32 {
        (owed / STEP - 1.0) * self.time_step
    }

    fn apart(&self) -> f32 {
        self.unit()
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "RULES");
        labeled_slider(ui, "Ring distance", &mut self.ring, 1.0..=10.0, false);
        labeled_slider(ui, "Ring width", &mut self.width, 0.2..=3.0, false);
        labeled_slider(ui, "Wanted density", &mut self.density, 0.0..=1.5, false);
        labeled_slider(ui, "Tolerance", &mut self.tolerance, 0.01..=0.5, true);
        labeled_slider(ui, "Keep apart", &mut self.repulsion, 0.0..=4.0, false);
    }
}
