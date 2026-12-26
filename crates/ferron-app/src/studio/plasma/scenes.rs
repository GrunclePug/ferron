//! What there is to see in the Plasma tab.

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_gpu::GpuContext;
use ferron_plasma::{Plasma, Poke, Quantity, World};
use ferron_view::camera::Camera;
use ferron_view::magnetic::Colours;

use super::run::Run;
use super::story::{Follow, Plots};
use super::{Choices, Fact, Tool, boxes, holes};
use crate::studio::simulation::Scene;
use crate::studio::view::View;

/// Sliders that can also be set on the command line.
pub const SPIN: &str = "Spin";
pub const FIELD: &str = "Field";

/// Which of the sliders say what the telescope does.
pub const TILT: usize = 2;
pub const DENSITY: usize = 3;
pub const BEAM: usize = 4;

/// A scene in the Plasma tab.
const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
) -> Scene {
    Scene {
        slug,
        tab: "Plasma",
        label,
        title,
        badge,
        keys: &[],
    }
}

/// A slider that only one scene has.
#[derive(Debug, Clone, Copy)]
pub struct Knob {
    pub name: &'static str,
    pub range: [f32; 2],
    pub start: f32,
    /// Whether it has more room for small values.
    pub log: bool,
    /// Whether the scene goes on when it moves.
    pub live: bool,
}

impl Knob {
    const fn new(name: &'static str, range: [f32; 2], start: f32) -> Self {
        Self {
            name,
            range,
            start,
            log: false,
            live: false,
        }
    }

    const fn live(self) -> Self {
        Self { live: true, ..self }
    }

    const fn log(self) -> Self {
        Self { log: true, ..self }
    }
}

/// How to show a time.
#[derive(Debug, Clone, Copy)]
pub struct Unit {
    pub name: &'static str,
    /// How many of them a unit of time in the solver is.
    pub size: f64,
    pub decimals: usize,
}

impl Unit {
    pub fn show(&self, time: f64) -> String {
        format!("{:.*} {}", self.decimals, time * self.size, self.name)
    }
}

/// From where gas is seen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sight {
    /// A layer of a box.
    Plane,
    /// A cut through the axis of a hole.
    Side,
    /// A cut across it.
    Above,
    /// Fog and threads.
    Space,
}

/// A number that can be shown as colours.
#[derive(Debug, Clone, Copy)]
pub struct Shown {
    pub name: &'static str,
    pub quantity: Quantity,
    pub colours: Colours,
    /// The first and the last colour, as logarithms to base 10 if that is chosen.
    pub range: [f32; 2],
    pub logarithms: bool,
}

const fn even(name: &'static str, quantity: Quantity, colours: Colours, range: [f32; 2]) -> Shown {
    Shown {
        name,
        quantity,
        colours,
        range,
        logarithms: false,
    }
}

const fn logs(name: &'static str, quantity: Quantity, colours: Colours, range: [f32; 2]) -> Shown {
    Shown {
        logarithms: true,
        ..even(name, quantity, colours, range)
    }
}

/// How strong the tools are.
#[derive(Debug, Clone, Copy)]
pub struct Reach {
    /// The radius that they reach, or this times the distance from the middle of a hole.
    pub size: f32,
    /// How fast gas can be stirred.
    pub fastest: f32,
    /// How strong new rings of field are.
    pub field: f32,
}

/// What is special about a scene.
pub struct Preset {
    pub start: fn(&GpuContext, &Choices) -> Result<Plasma>,
    /// Follow the sliders that need no new start.
    pub tune: fn(&mut Plasma, &Choices),
    /// From where it can be seen, and what that is called.
    pub sights: &'static [(Sight, &'static str, Camera)],
    pub knobs: &'static [Knob],
    /// The fewest cells along the longest side, how many there are at first, and the most.
    pub cells: [u32; 3],
    /// Simulated time in a second.
    pub pace: f32,
    /// Most steps in a frame.
    pub steps: u32,
    pub time: Unit,
    /// The heading over the numbers, and over what they should be.
    pub measures: &'static str,
    pub known: &'static str,
    pub facts: fn(&Run, &Choices) -> Vec<Fact>,
    pub plots: fn(&Run, &Choices) -> Plots,
    /// What to make of a row of cells through the middle.
    pub follow: Option<Follow>,
    pub looks: &'static [Shown],
    /// Field and speed that are as strong as can be told apart.
    pub strongest: [f32; 2],
    pub streaks: f32,
    /// Where a cut is at first, from 0 to 1.
    pub place: f32,
    pub fog: f32,
    /// Where threads begin, and how long a part of them is.
    pub seeds: fn(&Choices) -> Vec<[f32; 3]>,
    pub part: f32,
    /// Colours of threads where the field is weak and where it is strong.
    pub threads: [[f32; 3]; 2],
    /// What the right button does, and what that is called.
    pub tools: &'static [(Tool, &'static str)],
    pub reach: Reach,
    /// Whether the seed counts.
    pub random: bool,
    /// Whether radio pictures are shown next to the gas.
    pub telescope: bool,
    /// What is true about it and what isn't.
    pub note: &'static str,
}

impl Preset {
    pub fn view(&self, sight: usize) -> View {
        let (_, _, camera) = self.sights[sight];
        match camera {
            Camera::Flat { height, .. } => View::new(camera, 0.01 * height..=4.0 * height),
            Camera::Orbit { distance, .. } => View::new(camera, 0.05 * distance..=4.0 * distance),
        }
    }

    /// What a tool does to the gas in a frame, at a place in the world, with a speed, and for rings
    /// of field with the way that they turn around.
    pub fn poke(&self, world: &World, tool: Tool, [at, speed, turn]: [Vec3; 3], time: f32) -> Poke {
        let wide = |v: Vec3| v.to_array().map(f64::from);
        let (at, speed, turn, radius) = match world {
            World::Flat { .. } => (at, speed, turn, self.reach.size),
            World::Hole(hole) => {
                let radius = self.reach.size * at.length().max(2.0);
                // The axis of the hole is y in the world.
                let along = |v: Vec3| Vec3::new(v.x, -v.z, v.y);
                if hole.cells[2] == 1 {
                    // All sides are the same, and x is the distance from the axis.
                    let side = if at.x < 0.0 { -1.0 } else { 1.0 };
                    let flat = |v: Vec3| Vec3::new(side * v.x, 0.0, v.y);
                    (flat(at), flat(speed), Vec3::Y * side, radius)
                } else {
                    (along(at), along(speed), along(turn), radius)
                }
            }
        };
        let still = Poke {
            at: wide(at),
            radius: radius.into(),
            ..Poke::default()
        };
        let time = f64::from(time);
        match tool {
            // It gets as fast as the hand after a while.
            Tool::Stir => Poke {
                push: wide(speed).map(|part| part * (6.0 * time).min(1.0)),
                ..still
            },
            Tool::Heat => Poke {
                heat: 6.0 * time,
                ..still
            },
            Tool::Gas => Poke {
                mass: 5.0 * time,
                ..still
            },
            Tool::Rings => Poke {
                ring: wide(turn * self.reach.field),
                ..still
            },
        }
    }
}

const fn flat(centre: [f32; 2], height: f32) -> Camera {
    Camera::Flat {
        centre: Vec2::from_array(centre),
        height,
    }
}

const fn orbit(target: [f32; 3], distance: f32, azimuth: f32, elevation: f32) -> Camera {
    Camera::Orbit {
        target: Vec3::from_array(target),
        distance,
        azimuth,
        elevation,
        fov: 0.6,
    }
}

const TOOLS: &[(Tool, &str)] = &[
    (Tool::Stir, "Stir"),
    (Tool::Heat, "Heat"),
    (Tool::Gas, "Add gas"),
    (Tool::Rings, "Add rings of field"),
];

const PLAIN: Unit = Unit {
    name: "",
    size: 1.0,
    decimals: 2,
};

/// Units of the mass of a hole: 4.9 millionths of a second for each sun.
const MASSES: Unit = Unit {
    name: "GM/c³",
    size: 1.0,
    decimals: 0,
};

const BLUE: [[f32; 3]; 2] = [[0.02, 0.10, 0.30], [0.35, 0.75, 1.4]];

/// Colours that suit slow gas in the plane.
const SLOW: &[Shown] = &[
    even("Density", Quantity::Density, Colours::Rising, [0.05, 0.5]),
    even("Heat", Quantity::Temperature, Colours::Embers, [0.2, 1.4]),
    even("Field", Quantity::Field, Colours::Rising, [0.0, 0.8]),
    even(
        "Current",
        Quantity::Current,
        Colours::AroundDark,
        [-25.0, 25.0],
    ),
    even(
        "Turning",
        Quantity::Turning,
        Colours::AroundDark,
        [-40.0, 40.0],
    ),
];

/// What scenes in a box share: the vortices.
const BOX: Preset = Preset {
    start: boxes::vortices,
    tune: boxes::leave,
    sights: &[(Sight::Plane, "Plane", flat([0.5, 0.5], 1.12))],
    knobs: &[
        Knob::new(FIELD, [0.0, 3.0], 1.0),
        Knob::new("Motion", [0.0, 3.0], 1.0),
    ],
    cells: [64, 512, 1536],
    pace: 0.05,
    steps: 32,
    time: PLAIN,
    measures: "ENERGY",
    known: "Should be",
    facts: boxes::shares,
    plots: boxes::shares_plot,
    follow: None,
    looks: SLOW,
    strongest: [0.6, 1.5],
    streaks: 0.55,
    place: 0.5,
    fog: 1.0,
    seeds: boxes::no_seeds,
    part: 0.01,
    threads: BLUE,
    tools: TOOLS,
    reach: Reach {
        size: 0.05,
        fastest: 2.0,
        field: 1.5,
    },
    random: false,
    telescope: false,
    note: "Gas without friction that conducts perfectly. What the grid can't show gets lost as heat, \
           so the field joins where currents are thin.",
};

const BLAST: Preset = Preset {
    start: boxes::blast_flat,
    knobs: &[
        Knob::new(FIELD, [0.0, 3.0], 1.0),
        Knob::new("Pressure inside", [1.0, 1000.0], 100.0).log(),
    ],
    pace: 0.03,
    facts: boxes::open_shares,
    looks: &[
        even("Density", Quantity::Density, Colours::Rising, [0.0, 3.0]),
        logs("Pressure", Quantity::Pressure, Colours::Embers, [-1.3, 0.8]),
        even("Field", Quantity::Field, Colours::Rising, [0.0, 2.0]),
        even("Speed", Quantity::Speed, Colours::Embers, [0.0, 3.0]),
        even(
            "Current",
            Quantity::Current,
            Colours::AroundDark,
            [-60.0, 60.0],
        ),
    ],
    strongest: [1.6, 3.0],
    note: "The wave runs ahead along the field and pushes it aside across it.",
    ..BOX
};

const JET: Preset = Preset {
    start: boxes::jet_flat,
    sights: &[(
        Sight::Plane,
        "Plane",
        flat([0.5 * boxes::JET[0], 0.5 * boxes::JET[1]], 19.0),
    )],
    knobs: &[
        Knob::new(FIELD, [0.0, 5.0], 1.0),
        Knob::new("Lorentz factor", [1.1, 20.0], 7.0).log(),
        Knob::new("Its density", [0.001, 10.0], 0.1).log(),
    ],
    cells: [120, 720, 1440],
    pace: 4.0,
    steps: 24,
    measures: "THE JET",
    known: "If straight",
    facts: boxes::jet_facts,
    plots: boxes::jet_plot,
    follow: Some(boxes::head),
    looks: &[
        logs("Density", Quantity::Density, Colours::Rising, [-1.6, 0.9]),
        logs("Pressure", Quantity::Pressure, Colours::Embers, [-2.2, 0.4]),
        even("Speed", Quantity::Speed, Colours::Embers, [0.0, 7.0]),
        logs("Field", Quantity::Field, Colours::Rising, [-1.8, 0.3]),
    ],
    strongest: [0.4, 4.0],
    streaks: 0.35,
    reach: Reach {
        size: 0.8,
        fastest: 1.0,
        field: 0.5,
    },
    random: true,
    note: "About as fast as light, with special relativity. The speed is shown as γv/c, lengths in \
           radii of the nozzle. At a field of 1 it presses as much as the gas.",
    ..BOX
};

const DEEP_RING: &[(Sight, &str, Camera)] = &[
    (Sight::Space, "Space", orbit([0.0; 3], 72.0, 0.5, 0.42)),
    (Sight::Side, "Side", flat([0.0, 0.0], 44.0)),
    (Sight::Above, "Above", flat([0.0, 0.0], 60.0)),
];

/// Colours for gas around a hole.
const RING_LOOKS: &[Shown] = &[
    logs("Density", Quantity::Density, Colours::Embers, [-3.5, 0.2]),
    logs(
        "Field by mass",
        Quantity::Magnetisation,
        Colours::Rising,
        [-4.0, 1.5],
    ),
    logs(
        "Pressure",
        Quantity::Pressure,
        Colours::Embers,
        [-6.0, -1.5],
    ),
    logs(
        "Pressure by field",
        Quantity::Beta,
        Colours::AroundDark,
        [-3.0, 3.0],
    ),
    even("Speed", Quantity::Speed, Colours::Rising, [0.0, 2.0]),
];

/// The same with the jets first.
const JET_LOOKS: &[Shown] = &[
    logs(
        "Field by mass",
        Quantity::Magnetisation,
        Colours::Rising,
        [-3.0, 1.8],
    ),
    logs("Density", Quantity::Density, Colours::Embers, [-4.0, 0.2]),
    even("Speed", Quantity::Speed, Colours::Embers, [0.0, 4.0]),
    even(
        "Field around the axis",
        Quantity::Across,
        Colours::AroundDark,
        [-0.02, 0.02],
    ),
];

/// What scenes around a hole share: the ring in the plane.
const RING: Preset = Preset {
    start: holes::ring_flat,
    sights: &[(Sight::Side, "Side", flat([0.0, 0.0], 44.0))],
    knobs: &[
        Knob::new(SPIN, [-0.95, 0.97], 0.9375),
        Knob::new(FIELD, [0.0, 3.0], 1.0),
    ],
    cells: [48, 256, 768],
    pace: 25.0,
    steps: 64,
    time: MASSES,
    measures: "WHAT THE HOLE GETS",
    known: "Thin disk",
    facts: holes::ring_facts,
    plots: holes::falls_plot,
    looks: RING_LOOKS,
    strongest: [0.05, 1.0],
    streaks: 0.4,
    place: 0.0,
    fog: 1.0,
    seeds: holes::no_threads,
    part: 0.02,
    reach: Reach {
        size: 0.18,
        fastest: 0.6,
        field: 0.03,
    },
    random: true,
    note: "General relativity, for a hole of mass 1. Light goes straight here. In the plane the \
           field can't renew itself, so the turbulence dies down after a while: that needs space. \
           Gas is added where the field leaves hardly any.",
    ..BOX
};

const DEEP: Preset = Preset {
    start: holes::ring_deep,
    sights: DEEP_RING,
    cells: [24, 80, 192],
    pace: 10.0,
    steps: 16,
    fog: 0.3,
    seeds: holes::threads,
    note: "General relativity, for a hole of mass 1. Light goes straight here. The setup of Porth et \
           al. (2019). Gas is added where the field leaves hardly any.",
    ..RING
};

pub static SCENES: [Scene; 15] = [
    scene(
        "vortices-2d",
        "Vortices",
        "Vortices of Orszag and Tang",
        "2D",
    ),
    scene("rotor-2d", "Rotor", "A Heavy Disk in a Field", "2D"),
    scene("blast-2d", "Blast", "A Blast in a Field", "2D"),
    scene("blast-3d", "Blast 3D", "A Blast in a Field", "3D"),
    scene("fast-jet-2d", "Jet", "A Jet as Fast as Light", "2D"),
    scene("fast-jet-3d", "Jet 3D", "A Jet as Fast as Light", "3D"),
    scene("islands-2d", "Islands", "Fields That Join", "2D"),
    scene("arch-3d", "Arch 3D", "An Arch on the Sun", "3D"),
    scene(
        "shear-2d",
        "Piece of a disk",
        "A Weak Field in a Disk",
        "2D",
    ),
    scene("ring-2d", "Ring", "A Ring Falls into a Hole", "2D"),
    scene("ring-3d", "Ring 3D", "A Ring Falls into a Hole", "3D"),
    scene("spokes-2d", "Spin", "What a Hole Pays With", "2D"),
    scene("jets-2d", "Jets", "Jets from the Spin of a Hole", "2D"),
    scene(
        "strong-ring-3d",
        "Held back 3D",
        "A Field Holds the Gas",
        "3D",
    ),
    scene(
        "gas-telescope-3d",
        "Telescope",
        "Moving Gas at Sgr A*",
        "3D",
    ),
];

pub static PRESETS: [Preset; 15] = [
    BOX,
    Preset {
        start: boxes::rotor,
        knobs: &[
            Knob::new(FIELD, [0.0, 20.0], 5.0),
            Knob::new("Motion", [0.0, 5.0], 2.0),
            Knob::new("Density", [1.0, 100.0], 10.0).log(),
        ],
        pace: 0.02,
        facts: boxes::open_shares,
        looks: &[
            even("Density", Quantity::Density, Colours::Rising, [0.4, 8.0]),
            even("Pressure", Quantity::Pressure, Colours::Embers, [0.0, 2.0]),
            even("Field", Quantity::Field, Colours::Rising, [0.4, 2.4]),
            even("Speed", Quantity::Speed, Colours::Embers, [0.0, 2.0]),
        ],
        strongest: [2.2, 2.0],
        reach: Reach {
            size: 0.04,
            fastest: 3.0,
            field: 4.0,
        },
        note: "The disk winds the field up, and the field slows it down.",
        ..BOX
    },
    BLAST,
    Preset {
        start: boxes::blast_deep,
        sights: &[
            (Sight::Space, "Space", orbit([0.5; 3], 2.3, 0.6, 0.35)),
            (Sight::Plane, "Layer", flat([0.5, 0.5], 1.12)),
        ],
        knobs: &[
            Knob::new(FIELD, [0.0, 3.0], 1.0),
            Knob::new("Pressure inside", [1.0, 10000.0], 1000.0).log(),
        ],
        cells: [24, 112, 192],
        pace: 0.02,
        steps: 8,
        fog: 7.0,
        seeds: boxes::across,
        part: 0.006,
        looks: &[
            even("Density", Quantity::Density, Colours::Embers, [1.1, 2.6]),
            logs("Pressure", Quantity::Pressure, Colours::Embers, [-0.7, 1.0]),
            even("Speed", Quantity::Speed, Colours::Embers, [0.3, 6.0]),
            even("Field", Quantity::Field, Colours::Rising, [1.1, 2.2]),
        ],
        ..BLAST
    },
    JET,
    Preset {
        start: boxes::jet_deep,
        sights: &[
            (
                Sight::Space,
                "Space",
                orbit([13.5, 4.5, 4.5], 34.0, 0.35, 0.3),
            ),
            (Sight::Plane, "Layer", flat([13.5, 4.5], 15.0)),
        ],
        cells: [54, 162, 324],
        steps: 8,
        fog: 0.9,
        seeds: boxes::around,
        part: 0.08,
        looks: &[
            logs("Pressure", Quantity::Pressure, Colours::Embers, [-1.9, 0.1]),
            even("Speed", Quantity::Speed, Colours::Embers, [0.3, 6.0]),
            logs("Density", Quantity::Density, Colours::Rising, [0.1, 0.9]),
            logs("Field", Quantity::Field, Colours::Rising, [-0.8, 0.3]),
        ],
        ..JET
    },
    Preset {
        start: boxes::islands,
        tune: boxes::slip,
        sights: &[(
            Sight::Plane,
            "Plane",
            flat([0.5 * boxes::ISLANDS[0], 0.5 * boxes::ISLANDS[1]], 1.25),
        )],
        knobs: &[Knob::new("Resistance × 10⁴", [0.2, 100.0], 1.0)
            .log()
            .live()],
        cells: [128, 768, 2048],
        pace: 0.25,
        measures: "HOW THE FIELDS JOIN",
        known: "About",
        facts: boxes::islands_facts,
        plots: boxes::islands_plot,
        follow: Some(boxes::joined),
        looks: &[
            even(
                "Current",
                Quantity::Current,
                Colours::AroundDark,
                [-60.0, 60.0],
            ),
            even("Heat", Quantity::Temperature, Colours::Embers, [0.4, 1.4]),
            even("Density", Quantity::Density, Colours::Rising, [0.4, 1.8]),
            even("Speed", Quantity::Speed, Colours::Embers, [0.0, 1.2]),
        ],
        strongest: [1.0, 1.0],
        reach: Reach {
            size: 0.04,
            fastest: 1.5,
            field: 2.0,
        },
        random: true,
        note: "Resistance lets the fields join, and the sheet between them falls into islands that \
               swallow each other. A sheet needs some cells across it: below that, the grid joins \
               fields too.",
        ..BOX
    },
    Preset {
        start: boxes::arch,
        tune: boxes::drive,
        sights: &[
            (
                Sight::Space,
                "Space",
                orbit([1.5, 0.6, 1.0], 4.6, 0.5, 0.25),
            ),
            (Sight::Plane, "Layer", flat([1.5, 1.0], 2.2)),
        ],
        knobs: &[
            Knob::new("Ground turns", [-3.0, 3.0], 1.0).live(),
            Knob::new("Cool cloud", [1.0, 50.0], 12.0).log(),
        ],
        cells: [48, 96, 240],
        pace: 1.5,
        steps: 12,
        time: Unit {
            decimals: 1,
            ..PLAIN
        },
        measures: "THE ARCH",
        known: "It rises at",
        facts: boxes::arch_facts,
        plots: boxes::shares_plot,
        looks: &[
            logs("Density", Quantity::Density, Colours::Embers, [0.2, 1.1]),
            even("Current", Quantity::Current, Colours::Rising, [0.2, 3.0]),
            even("Speed", Quantity::Speed, Colours::Rising, [0.01, 0.15]),
        ],
        strongest: [0.5, 0.1],
        fog: 5.0,
        seeds: boxes::feet,
        part: 0.02,
        reach: Reach {
            size: 0.12,
            fastest: 0.2,
            field: 0.3,
        },
        note: "The ground holds the ends of the field and turns them slowly, until the arch can't \
               bear it. A cloud of cool gas rests on it. Gas keeps its warmth, almost as if heat flowed \
               along the field, and nothing glows here, as it would on the Sun.",
        ..BOX
    },
    Preset {
        start: boxes::shear,
        knobs: &[Knob::new(FIELD, [0.02, 0.4], 0.08).log()],
        cells: [32, 256, 1024],
        pace: 1.5,
        measures: "HOW IT FALLS APART",
        known: "Formula",
        facts: boxes::shear_facts,
        plots: boxes::shear_plot,
        looks: &[
            even(
                "Field along the way",
                Quantity::Across,
                Colours::AroundDark,
                [-0.6, 0.6],
            ),
            even("Density", Quantity::Density, Colours::Rising, [0.4, 1.6]),
            even("Speed", Quantity::Speed, Colours::Embers, [0.0, 1.0]),
            even(
                "Current",
                Quantity::Current,
                Colours::AroundDark,
                [-15.0, 15.0],
            ),
        ],
        strongest: [0.8, 0.8],
        reach: Reach {
            size: 0.08,
            fastest: 1.0,
            field: 0.8,
        },
        random: true,
        note: "A cut through a disk that turns once in 6.28, seen along its way, with the middle of \
               the disk on the left. The weak field makes it fall apart (Balbus and Hawley 1991). \
               All is the same along the way.",
        ..BOX
    },
    RING,
    DEEP,
    Preset {
        start: holes::spokes,
        sights: &[(Sight::Side, "Side", flat([0.0, 0.0], 40.0))],
        knobs: &[Knob::new(SPIN, [-0.97, 0.97], 0.9)],
        cells: [48, 160, 512],
        pace: 8.0,
        known: "Formula",
        measures: "WHAT THE FIELD TAKES",
        facts: holes::spokes_facts,
        plots: holes::power_plot,
        looks: &[
            even(
                "Field around the axis",
                Quantity::Across,
                Colours::AroundDark,
                [-0.2, 0.2],
            ),
            even("Speed", Quantity::Speed, Colours::Embers, [0.0, 6.0]),
            logs(
                "Field by mass",
                Quantity::Magnetisation,
                Colours::Rising,
                [0.0, 3.2],
            ),
        ],
        strongest: [0.5, 3.0],
        random: false,
        note: "A field that leaves the hole on all sides, and hardly any gas. The hole winds it up \
               and pays for that with its spin (Blandford and Znajek 1977). No such field is known \
               to exist, but there is a formula for it.",
        ..RING
    },
    Preset {
        start: holes::strong_flat,
        sights: &[(Sight::Side, "Side", flat([0.0, 0.0], 120.0))],
        cells: [48, 192, 512],
        pace: 50.0,
        steps: 64,
        known: "Known",
        facts: holes::strong_facts,
        looks: JET_LOOKS,
        note: "A ring with so much field that the hole can't take all of it. With spin, the field at \
               the axis carries energy away in two jets, and without it there are none. Known: 15 for \
               a field that holds gas back (Tchekhovskoy et al. 2011), and what the field should take \
               from the spin alone (Blandford and Znajek 1977).",
        ..RING
    },
    Preset {
        start: holes::strong_deep,
        sights: &[
            (Sight::Space, "Space", orbit([0.0; 3], 100.0, 0.5, 0.3)),
            (Sight::Side, "Side", flat([0.0, 0.0], 80.0)),
            (Sight::Above, "Above", flat([0.0, 0.0], 80.0)),
        ],
        pace: 15.0,
        fog: 1.0,
        strongest: [0.01, 1.0],
        known: "Known",
        facts: holes::strong_facts,
        looks: &[
            logs(
                "Field by mass",
                Quantity::Magnetisation,
                Colours::Rising,
                [-2.5, 1.5],
            ),
            logs("Density", Quantity::Density, Colours::Embers, [-2.4, 0.8]),
            logs(
                "Pressure by field",
                Quantity::Beta,
                Colours::AroundDark,
                [-3.0, 3.0],
            ),
            even("Speed", Quantity::Speed, Colours::Rising, [0.0, 4.0]),
        ],
        note: "So much field gathers at the hole that it holds the gas back, and jets take more \
               energy away than falls in. That takes a few thousand units of time. Known: 15 for a \
               field that holds gas back (Tchekhovskoy et al. 2011), and what the field should take \
               from the spin alone (Blandford and Znajek 1977).",
        ..DEEP
    },
    Preset {
        sights: &[
            (Sight::Side, "Side", flat([0.0, 0.0], 40.0)),
            (Sight::Above, "Above", flat([0.0, 0.0], 40.0)),
        ],
        knobs: &[
            Knob::new(SPIN, [-0.95, 0.97], 0.9375),
            Knob::new(FIELD, [0.0, 3.0], 1.0),
            Knob::new("Seen from (°)", [1.0, 179.0], 40.0).live(),
            Knob::new("Density", [0.1, 10000.0], 80.0).log().live(),
            Knob::new("Beam (µas)", [0.0, 30.0], 0.0).live(),
        ],
        cells: [24, 72, 128],
        pace: 8.0,
        measures: "WHAT A TELESCOPE SEES",
        known: "Sgr A*",
        facts: holes::telescope_facts,
        plots: holes::light_plot,
        telescope: true,
        note: "Radio waves bend and shift on their way through the gas on the right, as it is at one \
               moment. The density is chosen, in 1e-17 g/cm³. Electrons are up to 40 times cooler \
               than the rest. Measured: Event Horizon Telescope.",
        ..DEEP
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// What a hand does lands where it points, also around a hole.
    #[test]
    fn hands_reach_the_gas() {
        let hole = |around| {
            World::Hole(ferron_plasma::Hole {
                cells: [32, 16, around],
                spin: 0.0,
                inner: 1.8,
                outer: 50.0,
                squeeze: 0.0,
                beyond: ferron_plasma::Edge::Open,
            })
        };
        let hand = [
            Vec3::new(-8.0, 3.0, 4.0),
            Vec3::new(0.5, 0.25, 0.0),
            Vec3::Z,
        ];
        let poke = RING.poke(&hole(1), Tool::Stir, hand, 1.0);
        // On the other side of the axis, away is the other way.
        assert_eq!((poke.at, poke.push), ([8.0, 0.0, 3.0], [-0.5, 0.0, 0.25]));
        let poke = RING.poke(&hole(16), Tool::Rings, hand, 1.0);
        assert_eq!(poke.at, [-8.0, -4.0, 3.0]);
        assert!(poke.ring[1] < 0.0 && poke.push == [0.0; 3] && poke.heat == 0.0);
        assert!((poke.radius - 0.18 * 89.0_f64.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn sliders_fit() {
        for (preset, scene) in PRESETS.iter().zip(&SCENES) {
            let slug = scene.slug;
            assert!(preset.knobs.len() <= super::super::KNOBS, "{slug}");
            for knob in preset.knobs {
                let [least, most] = knob.range;
                assert!(
                    (least..=most).contains(&knob.start),
                    "{slug}: {}",
                    knob.name
                );
            }
            let [least, usual, most] = preset.cells;
            assert!(least <= usual && usual <= most, "{slug}");
            let names = preset.looks.iter().map(|look| look.name);
            assert!(names.count() >= 3, "{slug}");
        }
        let telescope = &PRESETS[14];
        assert!(telescope.telescope && telescope.knobs[DENSITY].name == "Density");
        assert!(telescope.knobs[TILT].range[1] == 179.0 && telescope.knobs[BEAM].start == 0.0);
    }
}
