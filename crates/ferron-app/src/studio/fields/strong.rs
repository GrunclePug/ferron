//! What there is to see of strong and fast light.

use super::scenes::{Knob, LIGHT, Preset, Unit, WAVES, flat, orbit, scene};
use super::{bends, changing, fluid, lasers, slanted, tweezers, whole};
use crate::studio::simulation::Scene;

/// Light goes a centimetre in 33.4 picoseconds.
const PICOSECONDS: Unit = Unit {
    name: "ps",
    size: 33.356,
    decimals: 0,
};

/// What fluids of light share.
const FLUID: Preset = Preset {
    build: fluid::stir,
    doubles: true,
    steps: 96,
    time: Unit {
        name: "cm",
        size: 1e-4,
        decimals: 1,
    },
    measures: "A FLUID OF LIGHT",
    tools: &[(super::Tool::Push, "Hold light back")],
    mean: Some("Show the phase"),
    ..LIGHT
};

const LOOK_ONLY: &[(super::Tool, &str)] = &[(super::Tool::Push, "Make waves")];

pub const SCENES: [Scene; 23] = [
    scene("laser-2d", "Laser", "Two Mirrors and Atoms", "MAXWELL 2D"),
    scene("pulses-2d", "Pulses", "A Laser That Ticks", "MAXWELL 2D"),
    scene(
        "microdisc-2d",
        "Disc Laser",
        "A Laser That Runs in Circles",
        "MAXWELL 2D",
    ),
    scene(
        "powder-2d",
        "Powder",
        "A Laser without Mirrors",
        "MAXWELL 2D",
    ),
    scene("gap-2d", "Gap Laser", "A Laser in a Crystal", "MAXWELL 2D"),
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
    scene(
        "timemirror-2d",
        "Mirror in Time",
        "Light That Turns Around",
        "MAXWELL 2D",
    ),
    scene(
        "timeslits-2d",
        "Slits in Time",
        "Two Slits in Time",
        "MAXWELL 2D",
    ),
    scene(
        "timecrystal-2d",
        "Crystal in Time",
        "Light That Grows by Itself",
        "MAXWELL 2D",
    ),
    scene(
        "grating-2d",
        "Moving Waves",
        "A Grating on the Move",
        "MAXWELL 2D",
    ),
    scene("stir-2d", "Superfluid", "Light Without Drag", "PARAXIAL 2D"),
    scene(
        "leapfrog-2d",
        "Leapfrog",
        "Vortices That Leapfrog",
        "PARAXIAL 2D",
    ),
    scene(
        "snake-2d",
        "Dark Lines",
        "Dark Lines That Break Up",
        "PARAXIAL 2D",
    ),
    scene(
        "horizon-2d",
        "Horizon",
        "The Edge of a Black Hole",
        "PARAXIAL 2D",
    ),
    scene(
        "tank-3d",
        "Vortex Lines",
        "Inside a Fluid of Light",
        "PARAXIAL 3D",
    ),
    scene("braid-3d", "Braid", "A Braid of Vortices", "PARAXIAL 3D"),
    scene(
        "filament-3d",
        "Filament",
        "A Beam That Holds Itself",
        "PARAXIAL 3D",
    ),
    scene("cloak-2d", "Cloak", "Light Goes around It", "MAXWELL 2D"),
    scene(
        "backwards-2d",
        "Negative Lens",
        "A Lens That Is Flat",
        "MAXWELL 2D",
    ),
    scene(
        "split-3d",
        "Two Beams",
        "A Crystal Splits a Beam",
        "MAXWELL 3D",
    ),
    scene("tweezers-2d", "Tweezers", "Held by Light", "MAXWELL 2D"),
];

pub const PRESETS: [Preset; 23] = [
    Preset {
        build: lasers::laser,
        camera: flat(lasers::LASER, 0.6),
        knobs: &[Knob::new("Pump (× threshold)", [0.0, 6.0], 3.0).live()],
        cells: [320, 800, 1280],
        pace: 400.0,
        steps: 192,
        random: true,
        ..LIGHT
    },
    Preset {
        build: lasers::pulses,
        camera: flat(lasers::RING, 0.4),
        knobs: &[
            Knob::new("Pump", [0.0, 6.0], 3.0).live(),
            Knob::new("Absorber", [0.0, 1.5], 1.0),
            Knob::new("Absorber (µm)", [0.5, 5.0], 3.0),
        ],
        cells: [320, 640, 1280],
        pace: 150.0,
        steps: 192,
        random: true,
        ..LIGHT
    },
    Preset {
        build: lasers::disc,
        camera: flat(lasers::DISC, 0.4),
        knobs: &[
            Knob::new("Pump", [0.0, 3.0], 1.0).live(),
            Knob::new("Strip away (µm)", [0.05, 1.0], 0.3),
        ],
        cells: [320, 720, 1280],
        pace: 250.0,
        steps: 192,
        random: true,
        ..LIGHT
    },
    Preset {
        build: lasers::powder,
        camera: flat(lasers::POWDER, 0.4),
        knobs: &[
            Knob::new("Pump", [0.0, 3.0], 1.5).live(),
            Knob::new("Grains (share)", [0.0, 0.45], 0.4),
        ],
        cells: [320, 720, 1280],
        pace: 100.0,
        steps: 192,
        random: true,
        ..LIGHT
    },
    Preset {
        build: lasers::gap,
        camera: flat(lasers::GAP, 0.3),
        knobs: &[
            Knob::new("Pump", [0.0, 3.0], 1.0).live(),
            Knob::new("Rods to the path", [1.0, 5.0], 2.0).whole(),
        ],
        cells: [320, 800, 1280],
        pace: 60.0,
        steps: 192,
        random: true,
        ..LIGHT
    },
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
    Preset {
        build: changing::mirror,
        camera: flat(changing::MIRROR, 0.6),
        knobs: &[Knob::new("Waits for (µm)", [3.0, 14.0], 8.4)],
        cells: [320, 960, 1920],
        pace: 4.0,
        tools: LOOK_ONLY,
        ..LIGHT
    },
    Preset {
        build: changing::slits,
        camera: flat(changing::SLITS, 0.6),
        picks: &["Two moments", "One moment"],
        knobs: &[
            Knob::new("Apart (fs)", [8.0, 40.0], 20.0),
            Knob::new("Each lasts (fs)", [2.0, 10.0], 4.0),
        ],
        cells: [320, 960, 1920],
        pace: 6.0,
        ..LIGHT
    },
    Preset {
        build: changing::crystal,
        camera: flat(changing::CRYSTAL_ROOM, 0.0),
        knobs: &[
            Knob::new("Swings by (%)", [1.0, 30.0], 15.0),
            Knob::new("How often (per µm)", [0.6, 1.6], 1.1),
        ],
        cells: [320, 720, 1440],
        pace: 8.0,
        random: true,
        ..LIGHT
    },
    Preset {
        build: changing::grating,
        camera: flat(changing::GRATING, 0.6),
        knobs: &[
            Knob::new("Speed (of light's)", [0.1, 0.6], 0.35),
            Knob::new("Angle (°)", [-15.0, 15.0], 0.0).live(),
        ],
        cells: [320, 960, 1920],
        pace: 6.0,
        ..LIGHT
    },
    Preset {
        build: fluid::stir,
        camera: flat(fluid::STIR, 90.0),
        picks: &["Round and round", "Faster and faster"],
        knobs: &[
            Knob::new("Speed (× sound)", [0.0, 1.6], 0.6).live(),
            Knob::new("Size (µm)", [16.0, 200.0], 80.0).live(),
        ],
        cells: [256, 1024, 2048],
        pace: 40_000.0,
        tools: &[(super::Tool::Push, "Lead it")],
        ..FLUID
    },
    Preset {
        build: fluid::frogs,
        camera: flat(fluid::FROGS, 60.0),
        knobs: &[
            Knob::new("Pairs' width (µm)", [160.0, 480.0], 256.0),
            Knob::new("Apart (µm)", [80.0, 480.0], 160.0),
        ],
        cells: [128, 512, 1024],
        pace: 150_000.0,
        ..FLUID
    },
    Preset {
        build: fluid::snake,
        camera: flat(fluid::SNAKE, 40.0),
        knobs: &[Knob::new("One bend (µm)", [60.0, 500.0], 256.0)],
        cells: [256, 1024, 2048],
        pace: 10_000.0,
        random: true,
        ..FLUID
    },
    Preset {
        build: fluid::horizon,
        camera: flat(fluid::FALL, 90.0),
        knobs: &[Knob::new("Flow (× sound)", [0.4, 0.9], 0.6)],
        cells: [512, 1024, 2048],
        pace: 25_000.0,
        ..FLUID
    },
    Preset {
        build: whole::tank,
        camera: orbit([0.36, 0.45, 1.0], 3.2, 1.05, 0.3),
        knobs: &[
            Knob::new("Rod leans (× sound)", [0.0, 0.75], 0.7).live(),
            Knob::new("Rod (µm)", [16.0, 90.0], 45.0).live(),
        ],
        cells: [64, 128, 256],
        pace: 200_000.0,
        sheet: Some(1.0),
        mean: None,
        tools: &[(super::Tool::Push, "Move it")],
        ..FLUID
    },
    Preset {
        build: whole::braid,
        camera: orbit([0.36, 0.45, 1.0], 3.2, 1.05, 0.3),
        knobs: &[
            Knob::new("Vortices", [2.0, 6.0], 3.0).live().whole(),
            Knob::new("From the middle (µm)", [30.0, 160.0], 60.0).live(),
        ],
        cells: [64, 128, 256],
        pace: 500_000.0,
        sheet: Some(1.0),
        mean: None,
        tools: &[(super::Tool::Push, "Move them")],
        ..FLUID
    },
    Preset {
        build: whole::focus,
        camera: orbit([0.36, 0.45, 1.0], 3.2, 1.05, 0.3),
        knobs: &[
            Knob::new("Power (× critical)", [0.05, 40.0], 12.0)
                .live()
                .log(),
            Knob::new("Roughness (%)", [0.0, 60.0], 20.0).live(),
        ],
        cells: [64, 256, 512],
        pace: 9_000.0,
        steps: 192,
        time: Unit {
            name: "mm",
            size: 1e-3,
            decimals: 1,
        },
        measures: "LIGHT",
        random: true,
        sheet: Some(1.0),
        mean: None,
        tools: &[(super::Tool::Push, "Move the beam")],
        ..FLUID
    },
    Preset {
        build: slanted::cloak,
        camera: flat(slanted::CLOAK, 1.0),
        picks: &["With the cloak", "Bare metal"],
        knobs: &[
            Knob::new("Frequency (× its own)", [0.8, 1.2], 1.0).live(),
            Knob::new("Looks as wide as (cm)", [0.2, 4.0], 1.0),
        ],
        cells: [240, 960, 1440],
        pace: 25.0,
        time: PICOSECONDS,
        measures: "RADIO WAVES",
        ..LIGHT
    },
    Preset {
        build: slanted::lens,
        camera: flat(slanted::LENS, 0.7),
        picks: &["Negative index", "Glass"],
        knobs: &[
            Knob::new("Frequency (× its own)", [0.9, 1.1], 1.0).live(),
            Knob::new("Loses (%)", [0.0, 20.0], 1.0),
        ],
        cells: [240, 960, 1440],
        pace: 12.0,
        time: PICOSECONDS,
        measures: "RADIO WAVES",
        tools: &[
            (super::Tool::Push, "Move the source"),
            (super::Tool::Draw, "Draw metal"),
            (super::Tool::Erase, "Erase"),
        ],
        ..LIGHT
    },
    Preset {
        build: slanted::split,
        camera: orbit([2.7, 2.4, 5.9], 11.5, 4.2, 0.35),
        knobs: &[
            Knob::new("Light points to (°)", [0.0, 90.0], 45.0).live(),
            Knob::new("Axis of the crystal (°)", [0.0, 90.0], 53.0),
        ],
        cells: [96, 288, 384],
        pace: 2.0,
        steps: 2,
        mean_first: true,
        tools: LOOK_ONLY,
        ..LIGHT
    },
    Preset {
        build: tweezers::tweezers,
        camera: flat(tweezers::DISH, 0.35),
        picks: &["Glass", "Polystyrene", "Bubble"],
        knobs: &[
            Knob::new("Power (mW/µm)", [0.0, 20.0], 10.0).live(),
            Knob::new("Radius (µm)", [0.15, 1.0], 0.5),
            Knob::new("How tight", [0.3, 1.0], 0.8),
        ],
        cells: [240, 640, 1280],
        pace: 16.0,
        steps: 32,
        time: Unit {
            name: "fs",
            size: 3.3356 * 1.33,
            decimals: 0,
        },
        tools: &[(super::Tool::Push, "Move the beam")],
        ..LIGHT
    },
];
