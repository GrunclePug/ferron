//! What there is to see in the Fields tab.

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_gpu::GpuContext;
use ferron_view::camera::Camera;

use super::{Choices, Stage, Tool, canals, guides, heat, light, radio, seas, sound, strong};
use crate::studio::simulation::Scene;
use crate::studio::view::View;

/// A scene in the Fields tab.
pub const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
) -> Scene {
    Scene {
        slug,
        tab: "Fields",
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
    /// Whether it counts something.
    pub whole: bool,
}

impl Knob {
    pub const fn new(name: &'static str, range: [f32; 2], start: f32) -> Self {
        Self {
            name,
            range,
            start,
            log: false,
            live: false,
            whole: false,
        }
    }

    pub const fn live(self) -> Self {
        Self { live: true, ..self }
    }

    pub const fn whole(self) -> Self {
        Self {
            whole: true,
            ..self
        }
    }

    pub const fn log(self) -> Self {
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

/// What is special about a scene.
#[derive(Clone, Copy)]
pub struct Preset {
    pub build: fn(&GpuContext, &Choices) -> Result<Box<dyn Stage>>,
    pub camera: Camera,
    /// Things to choose from, of which each needs a new start.
    pub picks: &'static [&'static str],
    pub knobs: &'static [Knob],
    /// The fewest cells along the longest side, how many there are at first, and the most.
    pub cells: [u32; 3],
    /// Whether their number has to be a power of two.
    pub doubles: bool,
    /// Simulated time in a second.
    pub pace: f32,
    /// Most steps in a frame.
    pub steps: u32,
    pub time: Unit,
    /// The heading over the numbers.
    pub measures: &'static str,
    /// What the right button does, and what that is called.
    pub tools: &'static [(Tool, &'static str)],
    /// What the slider for [`Choices::bright`] is called.
    pub bright: &'static str,
    /// What the mean strength is called, if it can be shown.
    pub mean: Option<&'static str>,
    /// Whether that shows from the start.
    pub mean_first: bool,
    /// Where the sheet through a volume is at first, from 0 to 1.
    pub sheet: Option<f32>,
    /// Whether the seed counts.
    pub random: bool,
    /// Whether nobody should look at it from below.
    pub floor: bool,
}

impl Preset {
    pub fn view(&self) -> View {
        match self.camera {
            Camera::Flat { height, .. } => View::new(self.camera, 0.03 * height..=4.0 * height),
            Camera::Orbit { distance, .. } => {
                let view = View::new(self.camera, 0.1 * distance..=4.0 * distance);
                if self.floor { view.above_floor() } else { view }
            }
        }
    }

    /// The closest number of cells that the scene can have.
    pub fn allowed(&self, cells: u32) -> u32 {
        if !self.doubles {
            return cells;
        }
        let below = 1 << cells.max(1).ilog2();
        if cells * 2 > below * 3 {
            2 * below
        } else {
            below
        }
    }
}

/// A camera that shows a box of this size, without the `rim` where open edges take in waves.
pub const fn flat([wide, high]: [f32; 2], rim: f32) -> Camera {
    Camera::Flat {
        centre: Vec2::new(0.5 * wide, 0.5 * high),
        height: high - 2.0 * rim,
    }
}

pub const fn orbit(target: [f32; 3], distance: f32, azimuth: f32, elevation: f32) -> Camera {
    Camera::Orbit {
        target: Vec3::from_array(target),
        distance,
        azimuth,
        elevation,
        fov: 0.6,
    }
}

pub const WAVES: &[(Tool, &str)] = &[
    (Tool::Push, "Make waves"),
    (Tool::Draw, "Draw metal"),
    (Tool::Erase, "Erase"),
];

/// Light goes a micrometre in 3.34 femtoseconds.
pub const FEMTOSECONDS: Unit = Unit {
    name: "fs",
    size: 3.3356,
    decimals: 0,
};

const NANOSECONDS: Unit = Unit {
    name: "ns",
    size: 1.0,
    decimals: 1,
};

/// What scenes with sound share.
const SOUND: Preset = Preset {
    build: sound::flat,
    pace: 0.006,
    time: Unit {
        name: "ms",
        size: 1000.0,
        decimals: 1,
    },
    measures: "SOUND",
    tools: &[
        (Tool::Push, "Clap"),
        (Tool::Draw, "Draw walls"),
        (Tool::Erase, "Erase"),
    ],
    mean: Some("Show mean loudness"),
    ..LIGHT
};

/// What scenes with heat share.
const HEAT: Preset = Preset {
    build: heat::slice,
    pace: 10.0,
    steps: 8,
    time: Unit {
        name: "s",
        size: 1.0,
        decimals: 1,
    },
    measures: "HEAT",
    tools: &[
        (Tool::Push, "Warm"),
        (Tool::Pull, "Cool"),
        (Tool::Draw, "Draw aluminium"),
        (Tool::Erase, "Erase"),
    ],
    mean: None,
    ..LIGHT
};

/// What most scenes with light in the plane share.
pub const LIGHT: Preset = Preset {
    build: light::slits,
    camera: flat(light::ROOM, 0.6),
    picks: &[],
    knobs: &[],
    cells: [160, 640, 1920],
    pace: 6.0,
    steps: 48,
    time: FEMTOSECONDS,
    measures: "LIGHT",
    tools: WAVES,
    bright: "Brightness",
    mean: Some("Show mean brightness"),
    mean_first: false,
    sheet: None,
    random: false,
    doubles: false,
    floor: false,
};

/// What scenes with water share.
const WATER: Preset = Preset {
    build: canals::flood,
    pace: 1.0,
    steps: 32,
    time: Unit {
        name: "s",
        size: 1.0,
        decimals: 1,
    },
    measures: "WATER",
    tools: &[
        (Tool::Push, "Make waves"),
        (Tool::Draw, "Raise the ground"),
        (Tool::Erase, "Dig"),
    ],
    bright: "Tall",
    mean: None,
    floor: true,
    ..LIGHT
};

const STONES: &[(Tool, &str)] = &[(Tool::Push, "Throw stones")];

const SHAPE_GLASS: &[(Tool, &str)] = &[
    (Tool::Push, "Make waves"),
    (Tool::Draw, "Draw glass"),
    (Tool::Erase, "Erase"),
];

/// Two lists after each other.
const fn joined<T: Copy, const A: usize, const B: usize, const N: usize>(
    first: [T; A],
    second: [T; B],
) -> [T; N] {
    assert!(A + B == N);
    let mut all = [first[0]; N];
    let mut i = 0;
    while i < N {
        all[i] = if i < A { first[i] } else { second[i - A] };
        i += 1;
    }
    all
}

/// Parts of the menu, each with its first scene.
pub const PARTS: [(&str, &str); 10] = [
    ("Light", "slits-2d"),
    ("Radio", "array-2d"),
    ("Sound", "flat-2d"),
    ("Heat", "cooler-2d"),
    ("Water", "flood-2d"),
    ("Lasers", "laser-2d"),
    ("Strong light", "doubler-2d"),
    ("Light in time", "timemirror-2d"),
    ("Fluids of light", "stir-2d"),
    ("Cloaks and tweezers", "cloak-2d"),
];

/// How many scenes there are.
const COUNT: usize = 20 + strong::SCENES.len();

pub static SCENES: [Scene; COUNT] = joined(USUAL, strong::SCENES);

pub static PRESETS: [Preset; COUNT] = joined(USUAL_PRESETS, strong::PRESETS);

const USUAL: [Scene; 20] = [
    scene("slits-2d", "Slits", "Light through Slits", "MAXWELL 2D"),
    scene("lens-2d", "Lens", "A Glass Lens", "MAXWELL 2D"),
    scene(
        "film-2d",
        "Metal Film",
        "Metal That Light Goes through",
        "MAXWELL 2D",
    ),
    scene(
        "crystal-2d",
        "Crystal",
        "Light around a Corner",
        "MAXWELL 2D",
    ),
    scene(
        "disc-2d",
        "Disc",
        "Light That Runs in Circles",
        "MAXWELL 2D",
    ),
    scene(
        "array-2d",
        "Antenna Array",
        "A Beam without a Dish",
        "MAXWELL 2D",
    ),
    scene("radar-2d", "Radar", "Radar", "MAXWELL 2D"),
    scene(
        "antenna-3d",
        "Antenna",
        "What an Antenna Sends",
        "MAXWELL 3D",
    ),
    scene("horn-3d", "Horn", "A Pipe and a Horn", "MAXWELL 3D"),
    scene("flat-2d", "Flat", "Sound in a Flat", "SOUND 2D"),
    scene("dishes-2d", "Whispering", "Whispering Dishes", "SOUND 2D"),
    scene("room-3d", "Room", "How Long a Room Sounds", "SOUND 3D"),
    scene("cooler-2d", "Cooler", "A Slice through a Cooler", "HEAT 2D"),
    scene("cooler-3d", "Cooler 3D", "A Chip and Its Cooler", "HEAT 3D"),
    scene("flood-2d", "Flood", "A Dam Breaks", "SHALLOW WATER 2D"),
    scene("beach-2d", "Beach", "Waves on a Beach", "SHALLOW WATER 2D"),
    scene(
        "group-2d",
        "Wave Group",
        "A Group of Waves",
        "DEEP WATER 2D",
    ),
    scene(
        "tsunami-3d",
        "Tsunami",
        "An Island and a Tsunami",
        "SHALLOW WATER 3D",
    ),
    scene("pond-3d", "Pond", "Rain on a Pond", "DEEP WATER 3D"),
    scene("boat-3d", "Boat", "A Boat and Its Wake", "DEEP WATER 3D"),
];

const USUAL_PRESETS: [Preset; 20] = [
    Preset {
        picks: &["Two slits", "One", "Five"],
        knobs: &[
            Knob::new("Apart (µm)", [2.0, 6.0], 4.0),
            Knob::new("Width (µm)", [0.5, 3.0], 1.0),
            Knob::new("Wave (µm)", [0.5, 2.0], 1.0),
        ],
        ..LIGHT
    },
    Preset {
        build: light::lens,
        picks: &["With the lens", "Without"],
        tools: SHAPE_GLASS,
        knobs: &[
            Knob::new("Focus (µm)", [5.0, 20.0], 10.0),
            Knob::new("Index", [1.3, 2.5], 1.5),
            Knob::new("Wave (µm)", [0.5, 2.0], 1.0),
        ],
        ..LIGHT
    },
    Preset {
        build: light::film,
        camera: flat(light::FILM_ROOM, 0.13),
        cells: [480, 960, 1920],
        knobs: &[
            Knob::new("Wave (µm)", [0.15, 0.6], 0.4),
            Knob::new("Thickness (µm)", [0.02, 0.5], 0.25),
            Knob::new("Angle (°)", [0.0, 60.0], 45.0),
        ],
        pace: 2.0,
        time: Unit {
            decimals: 1,
            ..FEMTOSECONDS
        },
        tools: &[
            (Tool::Push, "Make waves"),
            (Tool::Draw, "Draw potassium"),
            (Tool::Erase, "Erase"),
        ],
        ..LIGHT
    },
    Preset {
        build: guides::crystal,
        camera: flat(guides::CRYSTAL_ROOM, 0.6),
        picks: &["Crystal", "Strip of silicon"],
        knobs: &[
            Knob::new("Frequency", [0.25, 0.5], 0.353).live(),
            Knob::new("Rod radius", [0.1, 0.3], 0.18),
        ],
        // The unit of length is 0.547 µm.
        time: Unit {
            size: 0.547 * FEMTOSECONDS.size,
            ..FEMTOSECONDS
        },
        tools: &[
            (Tool::Push, "Make waves"),
            (Tool::Draw, "Draw silicon"),
            (Tool::Erase, "Erase"),
        ],
        ..LIGHT
    },
    Preset {
        build: guides::disc,
        camera: flat(guides::DISC_ROOM, 0.25),
        knobs: &[
            Knob::new("Wave (µm)", [1.4, 1.7], 1.55).live(),
            Knob::new("Gap (µm)", [0.05, 0.5], 0.12),
        ],
        pace: 10.0,
        steps: 96,
        tools: SHAPE_GLASS,
        ..LIGHT
    },
    Preset {
        build: radio::array,
        camera: flat(radio::ARRAY_ROOM, 1.6),
        knobs: &[
            Knob::new("Angle (°)", [-40.0, 40.0], 25.0).live(),
            Knob::new("Antennas", [1.0, 32.0], 16.0).whole(),
            Knob::new("Apart (waves)", [0.25, 1.0], 0.5),
        ],
        pace: 0.6,
        time: NANOSECONDS,
        measures: "RADIO WAVES OF 10 GHZ",
        mean: Some("Show mean strength"),
        ..LIGHT
    },
    Preset {
        build: radio::radar,
        camera: flat(radio::RADAR_ROOM, 1.6),
        picks: &["Airliner", "Flying wing", "Plate"],
        knobs: &[Knob::new("Distance (m)", [20.0, 45.0], 40.0)],
        pace: 60.0,
        time: Unit {
            decimals: 0,
            ..NANOSECONDS
        },
        measures: "RADIO WAVES OF 150 MHZ",
        mean: None,
        ..LIGHT
    },
    Preset {
        build: radio::antenna,
        camera: orbit([12.0, 7.0, 9.0], 30.0, 0.4, 0.25),
        knobs: &[Knob::new("Length (waves)", [0.1, 2.0], 0.5)],
        cells: [48, 128, 256],
        pace: 10.0,
        steps: 24,
        measures: "RADIO WAVES OF 100 MHZ",
        mean: Some("Show mean strength"),
        sheet: Some(0.5),
        time: NANOSECONDS,
        ..LIGHT
    },
    Preset {
        build: radio::horn,
        camera: orbit([10.0, 4.5, 5.5], 22.0, 0.35, 0.75),
        knobs: &[Knob::new("Frequency (GHz)", [5.0, 15.0], 10.0).live()],
        cells: [80, 160, 320],
        pace: 0.1,
        steps: 24,
        measures: "MICROWAVES",
        mean: Some("Show mean strength"),
        sheet: Some(0.5),
        time: Unit {
            decimals: 2,
            ..NANOSECONDS
        },
        ..LIGHT
    },
    Preset {
        build: sound::flat,
        camera: flat(sound::FLAT, 0.0),
        picks: &["Clap", "Tone"],
        knobs: &[
            Knob::new("Pitch (Hz)", [100.0, 2000.0], 700.0).log(),
            Knob::new("Walls take in", [0.0, 1.0], 0.1).live(),
        ],
        ..SOUND
    },
    Preset {
        build: sound::dishes,
        camera: flat(sound::DISHES, 0.35),
        picks: &["With dishes", "Without"],
        knobs: &[Knob::new("Pitch (Hz)", [300.0, 2000.0], 1000.0).log()],
        ..SOUND
    },
    Preset {
        build: sound::hall,
        camera: orbit([3.6, 1.1, 2.4], 11.0, 0.5, 0.55),
        knobs: &[
            Knob::new("Pitch (Hz)", [200.0, 1500.0], 700.0).log(),
            Knob::new("Walls take in", [0.02, 0.9], 0.25),
        ],
        cells: [60, 120, 240],
        pace: 0.004,
        steps: 32,
        sheet: Some(0.4),
        ..SOUND
    },
    Preset {
        build: heat::slice,
        camera: flat(heat::SLICE, 0.0),
        knobs: &[
            Knob::new("Power (W/m)", [0.0, 6000.0], 2500.0).live(),
            Knob::new("Air flow (W/m²K)", [5.0, 200.0], 50.0)
                .log()
                .live(),
            Knob::new("Fins", [2.0, 30.0], 15.0).whole(),
        ],
        ..HEAT
    },
    Preset {
        build: heat::cooler,
        camera: orbit([0.052, 0.016, 0.034], 0.17, 0.5, 0.3),
        picks: &["Cut open", "Whole"],
        knobs: &[
            Knob::new("Power (W)", [0.0, 200.0], 80.0).live(),
            Knob::new("Air flow (W/m²K)", [5.0, 200.0], 50.0)
                .log()
                .live(),
            Knob::new("Fins", [2.0, 20.0], 15.0).whole(),
        ],
        cells: [45, 90, 180],
        ..HEAT
    },
    Preset {
        camera: Camera::Flat {
            centre: Vec2::new(0.5 * canals::FLOOD, 62.0),
            height: 215.0,
        },
        knobs: &[
            Knob::new("Behind the dam (m)", [2.0, 15.0], 10.0),
            Knob::new("Before it (m)", [0.0, 8.0], 0.0),
        ],
        cells: [250, 1000, 4000],
        mean: Some("Show how it flows"),
        ..WATER
    },
    Preset {
        build: canals::beach,
        camera: Camera::Flat {
            centre: Vec2::new(0.57 * canals::BEACH, 8.0),
            height: 108.0,
        },
        picks: &["One wave", "Swell"],
        knobs: &[
            Knob::new("Height (m)", [0.05, 2.0], 0.3),
            Knob::new("Beach is 1 in", [3.0, 12.0], 5.0),
        ],
        cells: [250, 1000, 4000],
        pace: 2.0,
        mean: Some("Show how it flows"),
        ..WATER
    },
    Preset {
        build: canals::group,
        camera: Camera::Flat {
            centre: Vec2::new(0.5 * canals::GROUP, 0.0),
            height: 110.0,
        },
        knobs: &[
            Knob::new("Crest to crest (m)", [2.0, 40.0], 10.0).log(),
            Knob::new("Depth (m)", [0.2, 100.0], 100.0).log(),
        ],
        cells: [256, 1024, 2048],
        doubles: true,
        pace: 2.0,
        steps: 16,
        tools: &[(Tool::Push, "Make waves")],
        ..WATER
    },
    Preset {
        build: seas::tsunami,
        camera: orbit([25_000.0, -1500.0, 14_000.0], 50_000.0, 5.9, 0.5),
        knobs: &[
            Knob::new("Height (m)", [2.0, 60.0], 20.0),
            Knob::new("Length (km)", [3.0, 20.0], 8.0),
        ],
        cells: [128, 512, 1024],
        pace: 60.0,
        time: Unit {
            name: "min",
            size: 1.0 / 60.0,
            decimals: 1,
        },
        random: true,
        ..WATER
    },
    Preset {
        build: seas::pond,
        camera: orbit([1.0, -0.05, 1.0], 2.6, 0.6, 0.55),
        picks: &["Rain", "Finger"],
        knobs: &[
            Knob::new("Drops a second", [0.0, 200.0], 12.0).live(),
            Knob::new("Finger (Hz)", [2.0, 15.0], 6.0).live(),
        ],
        cells: [128, 512, 1024],
        doubles: true,
        steps: 16,
        time: Unit {
            decimals: 2,
            ..WATER.time
        },
        tools: STONES,
        random: true,
        ..WATER
    },
    Preset {
        build: seas::boat,
        camera: orbit([78.0, -2.0, 99.0], 105.0, 5.5, 0.38),
        knobs: &[
            Knob::new("Speed (m/s)", [0.0, 12.0], 5.0).live(),
            Knob::new("Turn (°/s)", [-30.0, 30.0], 0.0).live(),
            Knob::new("Depth (m)", [1.0, 50.0], 50.0).log().live(),
        ],
        cells: [256, 1024, 2048],
        doubles: true,
        steps: 16,
        tools: STONES,
        ..WATER
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_make_sense() {
        for (scene, preset) in SCENES.iter().zip(&PRESETS) {
            let [least, usual, most] = preset.cells;
            assert!(least <= usual && usual <= most, "{}", scene.slug);
            assert!(preset.knobs.len() <= super::super::KNOBS, "{}", scene.slug);
            assert!(!preset.tools.is_empty(), "{}", scene.slug);
            for cells in preset.cells {
                assert_eq!(preset.allowed(cells), cells, "{}", scene.slug);
            }
            for Knob {
                range, start, name, ..
            } in preset.knobs
            {
                assert!(
                    (range[0]..=range[1]).contains(start),
                    "{} {name}",
                    scene.slug
                );
            }
        }
    }
}
