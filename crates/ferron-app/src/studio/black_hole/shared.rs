//! What all scenes of black holes share: how they start, the sky behind them, and the way of a
//! picture to the screen.

use std::ops::RangeInclusive;

use egui::{Color32, RichText};
use ferron_blackhole::sky::{SkyLook, Star, Stars};
use ferron_core::glam::{DMat3, DVec3, Vec3};
use ferron_gpu::{GpuContext, wgpu};
use ferron_space::volume::catalogue;
use ferron_view::agx::AgxPresentPass;
use ferron_view::camera::Camera;

use crate::studio::simulation::{Scene, Target};
use crate::studio::view::View;
use crate::studio::widgets::card_frame;

/// How much time may go by in a second, in units of the mass.
pub const SPEED: RangeInclusive<f64> = 0.02..=400.0;
/// How far apart two holes may start, in units of their mass.
pub const APART: RangeInclusive<f64> = 6.0..=30.0;

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HoleSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    /// Chooses the faint stars, and the clouds in the gas.
    pub seed: Option<u32>,
    /// Spins of the holes, from -1 to 1.
    pub spin: Option<f64>,
    /// How much time goes by in a second, in units of the mass.
    pub speed: Option<f64>,
    /// When to start, in units of the mass.
    pub at: Option<f64>,
    /// Mass of the lighter hole over that of the heavier one, where there are two.
    pub ratio: Option<f64>,
    /// How far apart two holes start, in units of their mass.
    pub apart: Option<f64>,
}

impl HoleSetup {
    /// The number of its scene if it is one of these, or else of the first one.
    pub fn first_of(&self, scenes: &[Scene]) -> usize {
        let mut slugs = scenes.iter().map(|scene| scene.slug);
        slugs
            .position(|slug| self.scene == Some(slug))
            .unwrap_or_default()
    }

    /// What it says about this scene.
    pub fn of(&self, scene: &Scene) -> Self {
        if self.scene == Some(scene.slug) {
            *self
        } else {
            Self::default()
        }
    }
}

/// A scene in the tab for space.
pub const fn scene(slug: &'static str, label: &'static str, title: &'static str) -> Scene {
    Scene {
        slug,
        tab: "Space",
        label,
        title,
        badge: "RELATIVITY",
        keys: &[],
    }
}

/// Faint stars that are made up, next to those of the catalogue.
const FAINT: usize = 40_000;

/// The stars of the catalogue, and faint ones by chance that fill the sky between them.
pub fn stars(gpu: &GpuContext, seed: u32) -> Stars {
    let mut stars: Vec<Star> = catalogue::stars()
        .iter()
        .map(|star| {
            let (place, light) = ((star.ascension, star.declination), star.magnitude);
            Star::new(place.0, place.1, light, star.kelvin)
        })
        .collect();
    stars.extend(Star::made_up(FAINT, u64::from(seed)));
    Stars::new(gpu, &stars)
}

/// Light of this many kelvin is drawn as white.
pub const WHITE: f64 = 4500.0;

/// The sky, turned so that the middle of the Milky Way is behind a hole for the first look. How
/// bright it is next to a disk is chosen: a real disk would outshine all of it.
pub fn sky(light: f64) -> SkyLook {
    SkyLook {
        turn: DMat3::from_rotation_x(0.8) * DMat3::from_rotation_z(std::f64::consts::PI),
        stars: 1e-4 * light,
        milky_way: 6e-4 * light,
    }
}

/// A camera around a hole, with angles in radians.
pub fn orbit(distance: f32, azimuth: f32, elevation: f32, field: f32) -> Camera {
    Camera::Orbit {
        target: Vec3::ZERO,
        distance,
        azimuth,
        elevation,
        fov: field.to_radians(),
    }
}

impl View {
    /// How far away it is from what it looks at.
    pub fn away(&self) -> f64 {
        match self.camera {
            Camera::Orbit { distance, .. } => f64::from(distance),
            Camera::Flat { height, .. } => f64::from(height),
        }
    }

    /// Go around what it looks at by an angle in radians.
    pub fn go_around(&mut self, by: f32) {
        if let Camera::Orbit { azimuth, .. } = &mut self.camera {
            *azimuth = (*azimuth + by).rem_euclid(std::f32::consts::TAU);
        }
    }

    /// The direction from a hole to the camera, for one whose axis points up.
    pub fn on_the_ball(&self) -> DVec3 {
        let Camera::Orbit {
            azimuth, elevation, ..
        } = self.camera
        else {
            return DVec3::Z;
        };
        let (up, out) = libm::sincos(f64::from(elevation));
        let (east, ahead) = libm::sincos(f64::from(azimuth));
        DVec3::new(out * ahead, out * east, up)
    }
}

/// Brings pictures with a wide range of light to the screen.
#[derive(Default)]
pub struct Film {
    pass: Option<AgxPresentPass>,
}

impl Film {
    /// Stretch a picture over the canvas.
    pub fn show(&mut self, target: &mut Target<'_>, picture: &wgpu::Texture, exposure: f32) {
        let gpu = target.gpu;
        let pass = self
            .pass
            .get_or_insert_with(|| AgxPresentPass::new(gpu, target.format));
        let group = pass.create_bind_group(gpu, &picture.create_view(&Default::default()));
        pass.encode(gpu, target.encoder, &group, target.view, exposure, None);
    }
}

/// What can be said about a scene, as names and values.
pub type Facts = Vec<(&'static str, String)>;

/// A card with a row for each.
pub fn show_facts(ui: &mut egui::Ui, facts: &Facts) {
    let grey = Color32::from_rgb(146, 158, 178);
    card_frame().show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 2.5;
        for (name, value) in facts {
            ui.horizontal(|ui| {
                ui.label(RichText::new(*name).size(10.0).color(grey));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(value).monospace().size(10.0));
                });
            });
        }
    });
}

/// Some words below the controls.
pub fn note(ui: &mut egui::Ui, text: &str) {
    let colour = Color32::from_rgb(160, 171, 190);
    ui.label(RichText::new(text).size(10.5).color(colour));
}

/// Seconds in words.
pub fn duration(seconds: f64) -> String {
    let (value, unit) = match seconds.abs() {
        size if size < 1e-3 => (seconds * 1e6, "µs"),
        size if size < 1.0 => (seconds * 1e3, "ms"),
        size if size < 120.0 => (seconds, "s"),
        size if size < 7200.0 => (seconds / 60.0, "min"),
        size if size < 172_800.0 => (seconds / 3600.0, "h"),
        size if size < 6.3e7 => (seconds / 86_400.0, "days"),
        _ => (seconds / 3.155_76e7, "years"),
    };
    format!("{value:.1} {unit}")
}

/// A row of small buttons.
pub fn chips(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
        ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
        add(ui);
    });
}
