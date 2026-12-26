//! What there is to see in the Radiation tab.

use ferron_core::glam::{Vec2, Vec3};
use ferron_radiation::{Kernel, Kind, Tracer};
use ferron_view::camera::Camera;
use ferron_view::flights::SensorColours;

use super::burst::{self, Burst};
use super::chamber::Chamber;
use super::crystal::Crystal;
use super::events::{Events, Place};
use super::film::{WHOLE, XrayFilm};
use super::luggage::Luggage;
use super::pet::{Scan, Wish};
use super::phantoms::Phantom;
use super::reactor::Reactor;
use super::scanner::Turning;
use super::shower::{Block, Shower};
use super::slice::Slice;
use super::things::Thing;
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

pub static SCENES: [Scene; 15] = [
    scene("tank", "Tank", "A Tank for Neutrinos", "3D PHOTONS"),
    scene("ice", "Ice", "A Cubic Kilometre of Ice", "3D PHOTONS"),
    scene("crystal", "Crystal", "A Crystal That Flashes", "3D PHOTONS"),
    scene("shower", "Shower", "A Shower in Crystals", "3D PARTICLES"),
    scene("pool", "Pool", "The Glow of a Reactor", "3D LIGHT"),
    scene("x-ray", "X-Ray", "An X-Ray Picture", "3D X-RAYS"),
    scene("luggage", "Luggage", "A Suitcase on a Belt", "3D X-RAYS"),
    scene("scanner", "CT", "Seen from All Sides", "3D X-RAYS"),
    scene("pet", "PET", "Light from Within", "3D GAMMA RAYS"),
    scene("neutrons", "Neutrons", "A Burst in Water", "3D NEUTRONS"),
    scene("chamber-2d", "Bubbles", "Bubble Chamber", "2D PARTICLES"),
    scene("tank-2d", "Flat Tank", "A Slice of the Tank", "2D PHOTONS"),
    scene("scanner-2d", "Slice", "How a Slice Is Made", "2D X-RAYS"),
    scene("pet-2d", "Flat PET", "Pairs of Photons", "2D GAMMA RAYS"),
    scene(
        "neutrons-2d",
        "Shield",
        "What Stops Neutrons",
        "2D NEUTRONS",
    ),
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

pub const PLAIN: Choices = Choices {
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
    power: 250e3,
    pulse: 0.0,
    exposure: 1.0,
    block: Block::LeadTungstate,
    thing: Thing::Hand,
    ring: true,
    dose: 0.05,
    spot: 0.6e-3,
    noise: true,
    scattered: true,
    turn: 10.0,
    cells: 320,
    kernel: Kernel::Medium,
    water: true,
    all_energies: true,
    belt: 0.15,
    colourful: true,
    cut: None,
    cut_at: 0.5,
    pet: Wish {
        phantom: Phantom::Head,
        tracer: Tracer::FLUORINE,
        amount: 20.0,
        quick: 5.0,
        times: true,
        correct: true,
        fine: 4.0,
        pairs: true,
    },
    burst: burst::Wish {
        count: 60_000,
        boron: 0.0,
        sheet: false,
        ways: true,
        rays: true,
        beam: false,
    },
    bare: false,
};

const SHOOT: &str =
    "Drag Orbit · Scroll Zoom · Click Shoot There · N Another One · Space Pause · H Hide UI";
const LOOK: &str = "Drag Orbit · Scroll Zoom · N Another One · Space Pause · H Hide UI";
const SCAN: &str =
    "Drag Orbit · Scroll Zoom · N Another One · C Scan Again · Space Pause · H Hide UI";
const DRAW: &str =
    "Drag Shoot · Right Drag Move · Scroll Zoom · N Another One · Space Pause · H Hide UI";

pub static PRESETS: [Preset; 15] = [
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
        camera: Camera::Orbit {
            target: Vec3::new(-0.015, 0.0, 0.0),
            distance: 0.24,
            azimuth: 5.6,
            elevation: 0.3,
            fov: 0.75,
        },
        zoom: [0.05, 1.0],
        flat: false,
        random: true,
        choices: Choices {
            particle: Kind::Photon,
            energy: 0.661_66,
            speed: 30.0,
            colours: SensorColours::Count,
            ..PLAIN
        },
        show: || Box::new(Crystal::new()),
        hint: LOOK,
    },
    Preset {
        camera: Camera::Orbit {
            target: Vec3::new(0.15, 0.0, 0.0),
            distance: 0.42,
            azimuth: 0.62,
            elevation: 0.3,
            fov: 0.75,
        },
        zoom: [0.05, 2.0],
        flat: false,
        random: true,
        choices: Choices {
            particle: Kind::Electron,
            energy: 2e4,
            start: [-0.05, 0.0, 0.0],
            speed: 0.25,
            ..PLAIN
        },
        show: || Box::new(Shower::new()),
        hint: "Drag Orbit · Scroll Zoom · Click Aim · N Another One · Space Pause · H Hide UI",
    },
    Preset {
        camera: Camera::Orbit {
            target: Vec3::new(0.0, 0.25, 0.0),
            distance: 2.3,
            azimuth: 0.6,
            elevation: 0.42,
            fov: 0.75,
        },
        zoom: [0.35, 14.0],
        flat: false,
        random: false,
        choices: Choices {
            speed: 1.2e7,
            ..PLAIN
        },
        show: || Box::new(Reactor::new()),
        hint: "Drag Orbit · Scroll Zoom · Click Fire a Pulse · Space Pause · H Hide UI",
    },
    Preset {
        camera: from_far(WHOLE, 0.0, 0.0),
        zoom: [0.15, 1.6],
        flat: false,
        random: false,
        choices: Choices {
            energy: 55.0,
            ..PLAIN
        },
        show: || Box::new(XrayFilm::new()),
        hint: "Drag Turn · Scroll Zoom · Point Measure · Space Pause · H Hide UI",
    },
    Preset {
        camera: from_far(1.0, 0.0, 0.0),
        zoom: [1.0, 1.0],
        flat: false,
        random: false,
        choices: Choices {
            energy: 160.0,
            dose: 1.0,
            ..PLAIN
        },
        show: || Box::new(Luggage::new()),
        hint: "Point Measure · Click Stop the Belt · Space Pause · H Hide UI",
    },
    Preset {
        camera: Camera::Orbit {
            target: Vec3::ZERO,
            distance: 0.74,
            azimuth: 0.62,
            elevation: 0.24,
            fov: 0.55,
        },
        zoom: [0.2, 4.0],
        flat: false,
        random: false,
        choices: Choices {
            energy: 100.0,
            dose: 2.0,
            ring: false,
            ..PLAIN
        },
        show: || Box::new(Turning::new()),
        hint: "Drag Orbit · Scroll Zoom · C Scan Again · Space Pause · H Hide UI",
    },
    Preset {
        camera: Camera::Orbit {
            target: Vec3::new(0.0, -0.015, 0.0),
            distance: 0.78,
            azimuth: 2.5,
            elevation: 0.44,
            fov: 0.75,
        },
        zoom: [0.2, 4.0],
        flat: false,
        random: true,
        choices: Choices {
            speed: 1.0,
            cells: 120,
            cut_at: 0.63,
            ..PLAIN
        },
        show: || Box::new(Scan::new(false)),
        hint: SCAN,
    },
    Preset {
        camera: from_far(0.92, 0.62, 0.3),
        zoom: [0.1, 4.0],
        flat: false,
        random: true,
        choices: Choices {
            energy: 0.0,
            speed: 0.3,
            ..PLAIN
        },
        show: || Box::new(Burst::new(false)),
        hint: LOOK,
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
    Preset {
        camera: flat(0.29),
        zoom: [0.02, 1.5],
        flat: true,
        random: false,
        choices: Choices {
            energy: 120.0,
            dose: 4.0,
            cells: 512,
            all_energies: false,
            ..PLAIN
        },
        show: || Box::new(Slice::new()),
        hint: "Drag Move a Disc · Right Drag Move · Scroll Zoom · Space Pause · H Hide UI",
    },
    Preset {
        camera: flat(0.95),
        zoom: [0.05, 4.0],
        flat: false,
        random: true,
        choices: Choices {
            speed: 1.0,
            cells: 212,
            pet: Wish {
                phantom: Phantom::Rods,
                fine: 3.0,
                amount: 50.0,
                quick: 10.0,
                ..PLAIN.pet
            },
            ..PLAIN
        },
        show: || Box::new(Scan::new(true)),
        hint: "Drag Move · Scroll Zoom · N Another One · C Scan Again · Space Pause · H Hide UI",
    },
    Preset {
        camera: flat(0.62),
        zoom: [0.02, 2.0],
        flat: true,
        random: true,
        choices: Choices {
            energy: 0.0,
            speed: 0.3,
            burst: burst::Wish {
                sheet: true,
                count: 40_000,
                ..PLAIN.burst
            },
            ..PLAIN
        },
        show: || Box::new(Burst::new(true)),
        hint: DRAW,
    },
];
