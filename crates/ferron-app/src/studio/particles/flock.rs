//! Flocks in the studio.

use std::f32::consts::{PI, TAU};

use ferron_core::{Dim, Rng};
use ferron_particles::{Flock, GridSettings};
use ferron_view::points::PointShape;
use winit::keyboard::KeyCode;

use super::{Hand, Model, ORBIT_HINT, PAN_HINT, Preset, scene};
use crate::studio::simulation::Scene;
use crate::studio::widgets::{labeled_slider, section_label};

impl<D: Dim> Model for Flock<D> {
    type Dim = D;
    type Rules = Self;

    const SCENES: [&'static [Scene]; 2] = [
        &[scene(
            "flock-2d",
            "Flock 2D",
            "Flocks",
            "2D",
            &[KeyCode::KeyB],
        )],
        &[scene(
            "flock-3d",
            "Flock 3D",
            "Flocks",
            "3D",
            &[KeyCode::KeyF],
        )],
    ];
    const HINTS: [&'static str; 2] = [PAN_HINT, ORBIT_HINT];
    const PRESETS: [Preset; 2] = [
        Preset {
            count: 4000,
            species: 3,
            radius: 0.05,
            seed: 1,
            size: 0.4,
            by_direction: false,
        },
        Preset {
            count: 8000,
            species: 3,
            radius: 0.1,
            seed: 1,
            size: 0.3,
            by_direction: false,
        },
    ];
    const RENEW: &'static str = "New rules";
    const MAX_SPECIES: u32 = 16;
    const SHAPE: PointShape = PointShape::Dart;

    fn new(grid: GridSettings<D>, _species: u32, _seed: u32) -> Self {
        Self {
            grid,
            space: 0.4,
            separation: 6.0,
            alignment: 3.0,
            cohesion: 4.0,
            limit: 20.0,
            speed: 4.0,
            half_life: 0.3,
            view: 1.5 * PI,
            time_step: 0.01,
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
        self.space = between(0.2, 0.7);
        self.separation = between(2.0, 12.0);
        self.alignment = between(0.5, 6.0);
        self.cohesion = between(0.0, 10.0);
        self.speed = between(2.0, 7.0);
        self.view = between(PI, TAU);
    }

    fn step_time(&self) -> f32 {
        self.time_step
    }

    fn start_speed(&self) -> f32 {
        self.speed * self.grid.radius
    }

    fn apart(&self) -> f32 {
        // Not `space`, or darts would shrink to nothing without it.
        0.5 * self.grid.radius
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "RULES");
        labeled_slider(ui, "Personal space", &mut self.space, 0.0..=1.0, false);
        labeled_slider(ui, "Keep apart", &mut self.separation, 0.0..=20.0, false);
        labeled_slider(
            ui,
            "Go the same way",
            &mut self.alignment,
            0.0..=10.0,
            false,
        );
        labeled_slider(ui, "Stay together", &mut self.cohesion, 0.0..=20.0, false);
        let mut degrees = self.view.to_degrees();
        if labeled_slider(ui, "Field of view", &mut degrees, 30.0..=360.0, false) {
            self.view = degrees.to_radians().min(TAU);
        }
        labeled_slider(ui, "Flying speed", &mut self.speed, 0.0..=12.0, false);
        labeled_slider(ui, "Agility", &mut self.limit, 1.0..=60.0, true);
    }
}
