//! What there is to see in the Radiation tab.

use ferron_core::glam::{Vec2, Vec3};
use ferron_radiation::Kind;
use ferron_view::camera::Camera;
use ferron_view::flights::SensorColours;

use super::chamber::Chamber;
use super::events::{Events, Place};
use super::{Choices, Show};
use crate::studio::simulation::Scene;
use crate::studio::view::View;

const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
) -> Scene {
    Scene {
        slug,
        tab: "Radiation",
        label,
        title,
        badge,
        keys: &[],
    }
}

pub static SCENES: [Scene; 4] = [
    scene("tank", "Water Tank", "A Tank for Neutrinos", "3D PHOTONS"),
    scene("ice", "Deep Ice", "A Cubic Kilometre of Ice", "3D PHOTONS"),
    scene(
        "chamber-2d",
        "Bubble Chamber",
        "Bubble Chamber",
        "2D PARTICLES",
    ),
    scene("tank-2d", "Flat Tank", "A Slice of the Tank", "2D PHOTONS"),
];

/// What a scene begins with.
pub struct Preset {
    camera: Camera,
    zoom: [f32; 2],
    /// Whether everything is in a plane, and the pointer aims by drawing a line.
    pub flat: bool,
    /// Whether other seeds look different.
    pub random: bool,
    pub choices: Choices,
    pub show: fn() -> Box<dyn Show>,
    pub hint: &'static str,
}

impl Preset {
    pub fn view(&self) -> View {
        View::new(self.camera, self.zoom[0]..=self.zoom[1])
    }
}

const fn from_far(distance: f32, azimuth: f32, elevation: f32) -> Camera {
    Camera::Orbit {
        target: Vec3::ZERO,
        distance,
        azimuth,
        elevation,
        fov: 0.75,
    }
}

const fn flat(height: f32) -> Camera {
    Camera::Flat {
        centre: Vec2::ZERO,
        height,
    }
}

const PLAIN: Choices = Choices {
    seed: 1,
    particle: Kind::Muon,
    energy: 1000.0,
    start: [0.0; 3],
    along: [1.0, 0.0, 0.0],
    speed: 20.0,
    colours: SensorColours::Time,
    unrolled: false,
    again: true,
    field: 0.0,
    plate: false,
    count: 1,
};

const SHOOT: &str =
    "Drag Orbit · Scroll Zoom · Click Shoot There · N Another One · Space Pause · H Hide UI";
const DRAW: &str =
    "Drag Shoot · Right Drag Move · Scroll Zoom · N Another One · Space Pause · H Hide UI";

pub static PRESETS: [Preset; 4] = [
    Preset {
        camera: from_far(58.0, 0.9, 0.32),
        zoom: [6.0, 200.0],
        flat: false,
        random: true,
        choices: Choices {
            energy: 700.0,
            start: [-7.0, 2.0, -2.0],
            along: [1.0, 0.1, 0.12],
            speed: 18.0,
            unrolled: true,
            ..PLAIN
        },
        show: || Box::new(Events::new(Place::Tank)),
        hint: SHOOT,
    },
    Preset {
        camera: from_far(1900.0, 0.7, 0.22),
        zoom: [100.0, 6000.0],
        flat: false,
        random: true,
        choices: Choices {
            energy: 5e7,
            start: [-520.0, -190.0, 330.0],
            along: [1.0, 0.32, -0.42],
            speed: 600.0,
            ..PLAIN
        },
        show: || Box::new(Events::new(Place::Ice)),
        hint: SHOOT,
    },
    Preset {
        camera: flat(1.7),
        zoom: [0.05, 4.0],
        flat: true,
        random: true,
        choices: Choices {
            particle: Kind::Pion,
            energy: 70.0,
            start: [-1.0, 0.24, 0.0],
            speed: 2.0,
            field: 0.6,
            count: 6,
            ..PLAIN
        },
        show: || Box::new(Chamber::new()),
        hint: DRAW,
    },
    Preset {
        camera: flat(39.0),
        zoom: [2.0, 120.0],
        flat: true,
        random: true,
        choices: Choices {
            energy: 1000.0,
            start: [-9.0, -3.0, 0.0],
            along: [1.0, 0.2, 0.0],
            speed: 14.0,
            ..PLAIN
        },
        show: || Box::new(Events::new(Place::FlatTank)),
        hint: DRAW,
    },
];
