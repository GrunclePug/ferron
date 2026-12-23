//! Particle life in the studio.

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind};
use ferron_core::{Dim, Rng};
use ferron_particles::{Attraction, GridSettings, MAX_SPECIES, ParticleLife};
use ferron_view::palette;
use ferron_view::points::PointShape;
use winit::keyboard::KeyCode;

use super::{Hand, Model, ORBIT_HINT, PAN_HINT, Preset, scene};
use crate::studio::simulation::Scene;
use crate::studio::widgets::{labeled_slider, section_label};

impl<D: Dim> Model for ParticleLife<D> {
    type Dim = D;
    type Rules = Self;

    const SCENES: [&'static [Scene]; 2] = [
        &[scene(
            "life-2d",
            "Life 2D",
            "Particle Life",
            "2D",
            &[KeyCode::KeyL],
        )],
        &[scene(
            "life-3d",
            "Life 3D",
            "Particle Life",
            "3D",
            &[KeyCode::KeyK],
        )],
    ];
    const HINTS: [&'static str; 2] = [PAN_HINT, ORBIT_HINT];
    // These rules make cells with rings around them.
    const PRESETS: [Preset; 2] = [
        Preset {
            count: 20_000,
            species: 6,
            radius: 0.03,
            seed: 8,
            size: 0.25,
            by_direction: false,
        },
        Preset {
            count: 20_000,
            species: 6,
            radius: 0.09,
            seed: 8,
            size: 0.25,
            by_direction: false,
        },
    ];
    const RENEW: &'static str = "New rules";
    const MAX_SPECIES: u32 = MAX_SPECIES;
    const SHAPE: PointShape = PointShape::Round;

    fn new(grid: GridSettings<D>, species: u32, seed: u32) -> Self {
        Self {
            grid,
            core: 0.3,
            attraction: attraction(species, seed),
            strength: 10.0,
            half_life: 0.04,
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

    fn set_species(&mut self, species: u32, seed: u32) {
        self.attraction = resized(&self.attraction, species, seed);
    }

    fn renew(&mut self, seed: u32) {
        self.attraction = attraction(self.attraction.species(), seed);
    }

    fn step_time(&self) -> f32 {
        self.time_step
    }

    fn apart(&self) -> f32 {
        self.core * self.grid.radius
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "RULES: ROWS ARE DRAWN TO COLUMNS, DRAG TO CHANGE");
        matrix(ui, &mut self.attraction);
        labeled_slider(ui, "Core", &mut self.core, 0.05..=0.8, false);
        labeled_slider(ui, "Strength", &mut self.strength, 0.0..=40.0, false);
        labeled_slider(
            ui,
            "Friction half-life",
            &mut self.half_life,
            0.005..=1.0,
            true,
        );
    }
}

/// The rules that belong to a seed.
fn attraction(species: u32, seed: u32) -> Attraction {
    Attraction::random(species, &mut Rng::new(u64::from(seed), 0))
}

/// `old` for a different number of species. New ones get rules that belong to the seed.
fn resized(old: &Attraction, species: u32, seed: u32) -> Attraction {
    let mut new = attraction(species, seed);
    let both = species.min(old.species());
    for who in 0..both {
        for whom in 0..both {
            new.set(who, whom, old.get(who, whom));
        }
    }
    new
}

/// A table of who is drawn to whom. Dragging a cell up or down changes it.
fn matrix(ui: &mut egui::Ui, attraction: &mut Attraction) {
    let species = attraction.species();
    let colours: Vec<Color32> = palette::distinct(species)
        .into_iter()
        .map(|[r, g, b]| egui::Rgba::from_rgb(r, g, b).into())
        .collect();
    let cell = (ui.available_width() / (species + 1) as f32).min(24.0);
    let side = cell * (species + 1) as f32;
    let (area, _) = ui.allocate_exact_size(egui::Vec2::splat(side), Sense::hover());
    let place = |row: u32, column: u32| {
        Rect::from_min_size(
            area.min + egui::Vec2::new(column as f32, row as f32) * cell,
            egui::Vec2::splat(cell),
        )
        .shrink(1.0)
    };
    for (i, colour) in (0..species).zip(&colours) {
        for at in [place(i + 1, 0), place(0, i + 1)] {
            ui.painter()
                .circle_filled(at.center(), cell * 0.22, *colour);
        }
    }
    let mut pointed = None;
    for who in 0..species {
        for whom in 0..species {
            let at = place(who + 1, whom + 1);
            let id = ui.scope_id().with(("attraction", who, whom));
            let cell = ui.interact(at, id, Sense::click_and_drag());
            let mut value = attraction.get(who, whom);
            if cell.dragged() {
                value = (value - cell.drag_delta().y * 0.02).clamp(-1.0, 1.0);
                attraction.set(who, whom, value);
            }
            ui.painter().rect_filled(at, 2.0, attraction_colour(value));
            if cell.hovered() || cell.dragged() {
                pointed = Some((at, value));
            }
        }
    }
    if let Some((at, value)) = pointed {
        let painter = ui.painter();
        painter.rect_stroke(
            at,
            2.0,
            Stroke::new(1.0, Color32::WHITE),
            StrokeKind::Outside,
        );
        painter.text(
            Pos2::new(area.right() + 6.0, at.center().y),
            Align2::LEFT_CENTER,
            format!("{value:+.2}"),
            FontId::monospace(10.0),
            Color32::from_rgb(212, 220, 232),
        );
    }
}

/// Blue for attraction, orange for repulsion, dark in between.
fn attraction_colour(value: f32) -> Color32 {
    let strongest = if value > 0.0 {
        [86.0, 168.0, 255.0]
    } else {
        [255.0, 140.0, 56.0]
    };
    let neutral = [30.0, 34.0, 44.0];
    let [r, g, b] = std::array::from_fn(|i| {
        let amount = value.abs().min(1.0);
        (neutral[i] + (strongest[i] - neutral[i]) * amount) as u8
    });
    Color32::from_rgb(r, g, b)
}
