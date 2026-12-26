//! What there is to see in the Quantum tab.

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_gpu::GpuContext;
use ferron_view::camera::Camera;

use super::{Choices, Stage, Tool, bench, photon};
use crate::studio::simulation::Scene;
use crate::studio::view::View;

/// A scene in the Quantum tab.
const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
) -> Scene {
    Scene {
        slug,
        tab: "Quantum",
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
    const fn new(name: &'static str, range: [f32; 2], start: f32) -> Self {
        Self {
            name,
            range,
            start,
            log: false,
            live: false,
            whole: false,
        }
    }

    const fn live(self) -> Self {
        Self { live: true, ..self }
    }

    const fn whole(self) -> Self {
        Self {
            whole: true,
            ..self
        }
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

/// What is special about a scene.
pub struct Preset {
    pub build: fn(&GpuContext, &Choices) -> Result<Box<dyn Stage>>,
    pub camera: Camera,
    /// What it shows and what it doesn't, in one line.
    pub says: &'static str,
    /// Things to choose from.
    pub picks: &'static [&'static str],
    /// Whether the scene goes on when another one is chosen.
    pub live_picks: bool,
    pub knobs: &'static [Knob],
    /// What the switch is called, and whether it is on at first.
    pub switch: Option<(&'static str, bool)>,
    /// The fewest cells along the longest side, how many there are at first, and the most. They are
    /// all powers of two.
    pub cells: Option<[u32; 3]>,
    /// Simulated time in a second.
    pub pace: f32,
    /// Most steps in a frame.
    pub steps: u32,
    /// How to show the time, if it means something.
    pub time: Option<Unit>,
    /// The heading over the numbers.
    pub measures: &'static str,
    /// What the right button does, and what that is called.
    pub tools: &'static [(Tool, &'static str)],
    /// Whether the seed counts.
    pub random: bool,
}

impl Preset {
    pub fn view(&self) -> View {
        match self.camera {
            Camera::Flat { height, .. } => View::new(self.camera, 0.03 * height..=4.0 * height),
            Camera::Orbit { distance, .. } => {
                View::new(self.camera, 0.1 * distance..=4.0 * distance)
            }
        }
    }

    /// The closest number of cells that the scene can have.
    pub fn allowed(&self, cells: u32) -> u32 {
        let below = 1 << cells.max(1).ilog2();
        if cells * 2 > below * 3 {
            2 * below
        } else {
            below
        }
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

/// A camera that shows a table of this size beside the panel.
const fn above([wide, high]: [f32; 2]) -> Camera {
    let deep = if 0.62 * wide > high {
        0.62 * wide
    } else {
        high
    };
    orbit([0.13 * wide, 0.0, 0.04 * high], 1.95 * deep, 0.0, 1.02)
}

/// Pulses in a second, for a scene that starts with single ones or with many.
const fn pulses(start: f32) -> Knob {
    Knob::new("Pulses a second", [0.2, 20000.0], start)
        .log()
        .live()
}

/// What all optical tables share.
const TABLE: Preset = Preset {
    build: bench::fringe,
    camera: above([24.0, 14.0]),
    says: "",
    picks: &[],
    live_picks: false,
    knobs: &[pulses(300.0)],
    switch: None,
    cells: None,
    pace: 1.0,
    steps: 24,
    time: None,
    measures: "CLICKS",
    tools: &[
        (Tool::Move, "Move"),
        (Tool::Turn, "Turn"),
        (Tool::Remove, "Take away"),
        (Tool::Add, "Add"),
    ],
    random: true,
};

/// What photons in space share. They are in wavelengths.
const PHOTON: Preset = Preset {
    build: photon::slits,
    camera: Camera::Flat {
        centre: Vec2::new(44.5, 0.0),
        height: 66.0,
    },
    picks: &[],
    knobs: &[photons(100.0)],
    cells: Some([256, 1024, 2048]),
    measures: "LIGHT AND DOTS",
    tools: &[(Tool::Add, "Cover the plate"), (Tool::Remove, "Open it")],
    ..TABLE
};

/// Photons in a second, for a scene that starts with single ones or with many.
const fn photons(start: f32) -> Knob {
    Knob::new("Photons a second", [0.2, 20000.0], start)
        .log()
        .live()
}

const SWEEP: Option<(&str, bool)> = Some(("Count at every value of the curve", true));

pub const SCENES: [Scene; 15] = [
    scene(
        "one-photon",
        "One photon",
        "ONE PHOTON, TWO WAYS",
        "interferometer",
    ),
    scene(
        "delayed-choice",
        "Delayed choice",
        "DELAYED CHOICE",
        "interferometer",
    ),
    scene("eraser", "Eraser", "QUANTUM ERASER", "photon pairs"),
    scene(
        "photons-meet",
        "Two photons meet",
        "TWO PHOTONS MEET",
        "Hong, Ou, Mandel",
    ),
    scene("bell", "Bell's test", "BELL'S TEST", "entangled pairs"),
    scene(
        "bomb",
        "Untouched bomb",
        "THE UNTOUCHED BOMB",
        "Elitzur, Vaidman",
    ),
    scene(
        "three-photons",
        "Three photons",
        "THREE PHOTONS",
        "entangled",
    ),
    scene(
        "teleport",
        "Teleportation",
        "TELEPORTATION",
        "of a polarisation",
    ),
    scene("sampler", "Boson sampler", "BOSON SAMPLER", "four photons"),
    scene("your-table", "Your own table", "YOUR OWN TABLE", "sandbox"),
    scene(
        "photon-slits-2d",
        "Slits",
        "ONE PHOTON, TWO SLITS",
        "2D wave",
    ),
    scene(
        "photon-slits-3d",
        "Slits 3D",
        "ONE PHOTON, TWO SLITS",
        "3D wave",
    ),
    scene(
        "photon-grating-2d",
        "Grating",
        "A PHOTON BEHIND A GRATING",
        "2D wave",
    ),
    scene("photon-lens-2d", "Lens", "A PHOTON IN A LENS", "2D wave"),
    scene(
        "photon-spot-3d",
        "Bright spot 3D",
        "LIGHT IN THE SHADOW",
        "3D wave",
    ),
];

pub const PRESETS: [Preset; SCENES.len()] = [
    Preset {
        build: bench::fringe,
        says: "Each photon clicks once, in A or in B, but how often each does depends on both ways. \
               What glows is how likely light is there and its phase, not a path that a photon took.",
        knobs: &[pulses(0.35)],
        switch: Some(("Count at every value of the curve", false)),
        ..TABLE
    },
    Preset {
        build: bench::choice,
        says: "A coin decides whether the last splitter is there when the photon is already inside. \
               The counts are the same as if it was decided before: nothing goes back in time.",
        switch: SWEEP,
        ..TABLE
    },
    Preset {
        build: bench::erase,
        camera: above([25.0, 15.0]),
        says: "The partner of each photon knows its way. Only the clicks of A that are sorted by what \
               happened to the partner have stripes. All of them together never do, so the past \
               doesn't change and no message is sent.",
        switch: SWEEP,
        ..TABLE
    },
    Preset {
        build: bench::meet,
        camera: above([22.0, 14.0]),
        says: "Two photons that are alike always leave the splitter together. This is no force between \
               them: the two ways to leave apart cancel. Delay one, and they part like balls.",
        switch: SWEEP,
        ..TABLE
    },
    Preset {
        build: bench::pairs,
        camera: above([25.0, 11.0]),
        says: "Without quantum physics, S can't be over 2 if nothing goes faster than light. Pairs \
               reach 2.828. Each side alone sees only noise, so this can't send a message.",
        picks: &["Entangled", "Not entangled"],
        ..TABLE
    },
    Preset {
        build: bench::touchy,
        says: "The bomb goes off if one photon hits it. If B clicks, it works, and no photon was found \
               at it. That needs luck: often it does go off. More rounds need less luck.",
        knobs: &[pulses(2.0), Knob::new("Rounds", [1.0, 6.0], 1.0).whole()],
        ..TABLE
    },
    Preset {
        build: bench::three,
        camera: above([22.0, 15.0]),
        says: "Three entangled photons, each measured in one of two ways. If each had its answers with \
               it from the start, the sum couldn't be over 2. Quantum physics says 4.",
        knobs: &[pulses(2000.0)],
        ..TABLE
    },
    Preset {
        build: bench::beam,
        camera: above([26.0, 15.0]),
        says: "The polarisation of one photon appears on another that never met it. For half of the \
               results it is right only after news from A to D came the normal way, so nothing goes \
               faster than light.",
        switch: Some(("Send the news", true)),
        knobs: &[
            pulses(300.0),
            Knob::new("Polarisation (°)", [0.0, 180.0], 30.0),
        ],
        ..TABLE
    },
    Preset {
        build: bench::sampler,
        camera: above([22.0, 17.0]),
        says: "Where four photons leave sixteen splitters is hard to work out: each chance is a \
               permanent. This one is small enough for exact numbers. It computes nothing useful.",
        knobs: &[pulses(1000.0)],
        ..TABLE
    },
    Preset {
        build: bench::empty,
        camera: above([20.0, 12.0]),
        says: "Put parts on the table with the right button. All chances are exact for up to 10 \
               photons and 14 detectors.",
        knobs: &[pulses(100.0)],
        ..TABLE
    },
    Preset {
        build: photon::slits,
        says: "A single photon goes through all slits as a wave, and still makes one dot. Send many, and \
               the dots draw the stripes. A mark that tells the slit takes them away, by exactly as \
               much as it tells.",
        picks: &["Two slits", "One slit", "Five slits"],
        live_picks: true,
        knobs: &[
            photons(0.5),
            Knob::new("Slit distance (λ)", [4.0, 12.0], 8.0).live(),
            Knob::new("Slit width (λ)", [0.5, 4.0], 1.5).live(),
            Knob::new("Mark tells (%)", [0.0, 100.0], 0.0).live(),
        ],
        switch: Some(("Mean paths (Kocsis and others, 2011)", false)),
        ..PHOTON
    },
    Preset {
        build: photon::deep_slits,
        camera: orbit([14.0, -1.0, 0.0], 78.0, 0.5, 0.30),
        says: "The same in space, cut open. Colour tells by how much the wave is ahead of a straight one, and \
               brightness how likely the photon is there. Nobody can see that: only the dots.",
        picks: &["Two slits", "One slit", "Five slits"],
        live_picks: true,
        knobs: &[
            photons(300.0),
            Knob::new("Slit distance (λ)", [3.0, 8.0], 5.0).live(),
            Knob::new("Slit width (λ)", [0.5, 4.0], 1.5).live(),
            Knob::new("Mark tells (%)", [0.0, 100.0], 0.0).live(),
        ],
        cells: Some([128, 256, 256]),
        ..PHOTON
    },
    Preset {
        build: photon::grating,
        says: "Close behind a grating, light makes images of it without any lens (Talbot, 1836), and \
               finer ones in between. A single photon does this too.",
        picks: &["Slits", "Ridges of glass"],
        live_picks: true,
        knobs: &[
            photons(300.0),
            Knob::new("Distance of lines (λ)", [2.0, 10.0], 4.0).live(),
        ],
        switch: Some(("Mean paths (Kocsis and others, 2011)", false)),
        ..PHOTON
    },
    Preset {
        build: photon::lens,
        says: "All ways through a lens take equally long, so the wave of a photon is strong in one place. \
               Rings that cover the wrong ways do the same, but only a tenth of the light gets there.",
        picks: &["Lens", "Zone plate"],
        live_picks: true,
        knobs: &[
            photons(300.0),
            Knob::new("Width (λ)", [8.0, 48.0], 36.0).live(),
            Knob::new("Focus (λ)", [20.0, 100.0], 52.0).live(),
        ],
        switch: Some(("Mean paths (Kocsis and others, 2011)", false)),
        ..PHOTON
    },
    Preset {
        build: photon::spot,
        camera: orbit([14.0, -1.0, 0.0], 78.0, 0.5, 0.30),
        says: "In the middle of the shadow of a disc it is as bright as if there was no disc: all ways \
               around the edge are equally long (Arago and Poisson, 1818). Photons that come one by one \
               land there too.",
        picks: &["Disc", "Hole", "Ring"],
        live_picks: true,
        knobs: &[
            photons(3000.0),
            Knob::new("Radius (λ)", [1.0, 12.0], 5.0).live(),
        ],
        cells: Some([128, 256, 256]),
        ..PHOTON
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_make_sense() {
        for (scene, preset) in SCENES.iter().zip(&PRESETS) {
            if let Some(all) = preset.cells {
                let [least, usual, most] = all;
                assert!(least <= usual && usual <= most, "{}", scene.slug);
                for cells in all {
                    assert_eq!(preset.allowed(cells), cells, "{}", scene.slug);
                }
            }
            assert!(preset.knobs.len() <= super::super::KNOBS, "{}", scene.slug);
            assert!(!preset.tools.is_empty(), "{}", scene.slug);
            assert!(!preset.says.is_empty(), "{}", scene.slug);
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
