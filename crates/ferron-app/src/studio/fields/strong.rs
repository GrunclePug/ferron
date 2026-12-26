//! What there is to see of strong and fast light.

use super::bends;
use super::scenes::{Knob, LIGHT, Preset, WAVES, flat, scene};
use crate::studio::simulation::Scene;

const LOOK_ONLY: &[(super::Tool, &str)] = &[(super::Tool::Push, "Make waves")];

pub const SCENES: [Scene; 3] = [
    scene(
        "doubler-2d",
        "Red to Blue",
        "Red Light Turns Blue",
        "MAXWELL 2D",
    ),
    scene("mixing-2d", "Mixing", "Two Colours Make Four", "MAXWELL 2D"),
    scene(
        "soliton-2d",
        "Soliton",
        "A Pulse That Keeps Its Shape",
        "MAXWELL 2D",
    ),
];

pub const PRESETS: [Preset; 3] = [
    Preset {
        build: bends::doubler,
        camera: flat(bends::DOUBLER, 0.45),
        picks: &["Flipped layers", "One piece"],
        knobs: &[
            Knob::new("Red light", [0.05, 2.0], 1.0).live(),
            Knob::new("Layers (µm)", [0.5, 5.0], 2.33),
        ],
        cells: [480, 960, 1920],
        pace: 5.0,
        tools: WAVES,
        ..LIGHT
    },
    Preset {
        build: bends::mixing,
        camera: flat(bends::MIXING, 0.45),
        knobs: &[
            Knob::new("Orange light", [0.0, 1.5], 1.0).live(),
            Knob::new("Green light", [0.0, 1.5], 1.0).live(),
            Knob::new("Angle (°)", [2.0, 13.0], 10.0).live(),
            Knob::new("Glass (µm)", [0.5, 6.0], 4.0),
        ],
        cells: [480, 960, 1920],
        pace: 5.0,
        tools: WAVES,
        ..LIGHT
    },
    Preset {
        build: bends::soliton,
        camera: flat(bends::RING, 0.0),
        knobs: &[
            Knob::new("Length (fs)", [15.0, 40.0], 20.0),
            Knob::new("Third pulse", [0.2, 2.5], 1.6),
        ],
        cells: [640, 1280, 1920],
        pace: 40.0,
        steps: 96,
        tools: LOOK_ONLY,
        ..LIGHT
    },
];
