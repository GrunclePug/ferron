//! What there is to see in the Quantum tab.

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_gpu::GpuContext;
use ferron_view::camera::Camera;

use super::atoms::MICROSECONDS;
use super::matter::{FEMTOSECONDS, PICOSECONDS};
use super::meeting::{self, MILLISECONDS};
use super::shells::NANOSECONDS;
use super::{Choices, Stage, Tool, atoms, bench, corral, matter, photon, shells};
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

const fn flat([x, y]: [f32; 2], height: f32) -> Camera {
    Camera::Flat {
        centre: Vec2::new(x, y),
        height,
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
    measures: "Clicks",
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
    camera: flat([44.5, 0.0], 66.0),
    picks: &[],
    knobs: &[photons(100.0)],
    cells: Some([256, 1024, 2048]),
    measures: "Light and Dots",
    tools: &[(Tool::Add, "Cover the plate"), (Tool::Remove, "Open it")],
    ..TABLE
};

/// Photons in a second, for a scene that starts with single ones or with many.
const fn photons(start: f32) -> Knob {
    Knob::new("Photons a second", [0.2, 20000.0], start)
        .log()
        .live()
}

const PUSH: &[(Tool, &str)] = &[(Tool::Move, "Push away"), (Tool::Pull, "Pull closer")];

/// What waves of matter share.
const MATTER: Preset = Preset {
    build: matter::hill,
    knobs: &[],
    camera: flat([20.0, 0.0], 128.0),
    cells: Some([256, 512, 1024]),
    pace: 60.0,
    steps: 64,
    time: Some(FEMTOSECONDS),
    measures: "Electron",
    tools: PUSH,
    random: false,
    ..TABLE
};

/// What light between mirrors shares.
const LIGHT: Preset = Preset {
    build: atoms::swing,
    camera: orbit([1.6, 0.0, 0.0], 17.0, 0.45, 0.62),
    cells: Some([64, 128, 256]),
    switch: Some(("Follow a single run", false)),
    pace: 1.0,
    time: Some(MICROSECONDS),
    measures: "Atom and Light",
    tools: &[(Tool::Move, "Push the light")],
    random: true,
    ..MATTER
};

const SWEEP: Option<(&str, bool)> = Some(("Count at every value of the curve", true));

/// Parts of the menu, each with its first scene.
pub const PARTS: [(&str, &str); 4] = [
    ("Optical table", "one-photon"),
    ("Waves of light", "photon-slits-2d"),
    ("Electrons", "tunnel-2d"),
    ("Atoms and light", "swing"),
];

pub const SCENES: [Scene; 29] = [
    scene(
        "one-photon",
        "One photon",
        "One Photon, Two Ways",
        "interferometer",
    ),
    scene(
        "delayed-choice",
        "Delayed choice",
        "Delayed Choice",
        "interferometer",
    ),
    scene("eraser", "Eraser", "Quantum Eraser", "photon pairs"),
    scene(
        "photons-meet",
        "Two photons meet",
        "Two Photons Meet",
        "Hong, Ou, Mandel",
    ),
    scene("bell", "Bell's test", "Bell's Test", "entangled pairs"),
    scene(
        "bomb",
        "Untouched bomb",
        "The Untouched Bomb",
        "Elitzur, Vaidman",
    ),
    scene(
        "three-photons",
        "Three photons",
        "Three Photons",
        "entangled",
    ),
    scene(
        "teleport",
        "Teleportation",
        "Teleportation",
        "of a polarisation",
    ),
    scene("sampler", "Boson sampler", "Boson Sampler", "four photons"),
    scene("your-table", "Your own table", "Your Own Table", "sandbox"),
    scene(
        "photon-slits-2d",
        "Slits",
        "One Photon, Two Slits",
        "2D wave",
    ),
    scene(
        "photon-slits-3d",
        "Slits 3D",
        "One Photon, Two Slits",
        "3D wave",
    ),
    scene(
        "photon-grating-2d",
        "Grating",
        "A Photon Behind a Grating",
        "2D wave",
    ),
    scene("photon-lens-2d", "Lens", "A Photon in a Lens", "2D wave"),
    scene(
        "photon-spot-3d",
        "Bright spot 3D",
        "Light in the Shadow",
        "3D wave",
    ),
    scene("tunnel-2d", "Tunnel", "Through the Hill", "electron"),
    scene("bowl-2d", "Quantum dot", "An Electron in a Dot", "2D wave"),
    scene("bowl-3d", "Bowl 3D", "An Electron in a Bowl", "3D wave"),
    scene("hydrogen-3d", "Hydrogen", "Hydrogen", "orbitals"),
    scene(
        "electrons-2d",
        "Electrons",
        "Electrons, Two Slits",
        "2D wave",
    ),
    scene(
        "bragg-2d",
        "Atoms in rows",
        "An Electron at a Crystal",
        "Davisson, Germer",
    ),
    scene(
        "coil-2d",
        "Hidden magnet",
        "The Hidden Magnet",
        "Aharonov, Bohm",
    ),
    scene(
        "corral-3d",
        "Corral",
        "Electrons in a Corral",
        "iron on copper",
    ),
    scene(
        "swing",
        "Atom and light",
        "One Atom, One Photon",
        "between mirrors",
    ),
    scene("revival", "Revival", "Gone and Back", "between mirrors"),
    scene("cat", "Cat", "SCHRÖDINGER'S CAT", "of light"),
    scene("squeezed", "Squeezed", "Squeezed Light", "of a laser"),
    scene(
        "fluorescence-3d",
        "One by one",
        "One Photon at a Time",
        "atom in a laser",
    ),
    scene("two-atoms", "Two atoms", "Two Atoms, One Wave", "on a line"),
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
    Preset {
        build: matter::hill,
        says: "This electron is too slow to get over the hill, and a part of its wave comes out behind it \
               anyway. Each single electron is found on one side or on the other, never on both.",
        knobs: &[
            Knob::new("Energy (eV)", [1.0, 8.0], 3.0),
            Knob::new("Hill (eV)", [0.5, 10.0], 4.0),
            Knob::new("Width (nm)", [0.02, 0.5], 0.1).log(),
        ],
        ..MATTER
    },
    Preset {
        build: matter::bowl,
        camera: flat([1.6, 0.0], 12.0),
        says: "Lines of equal height show the bowl, and the orange ring a ball that follows Newton. The \
               middle of the wave goes where the ball goes (Ehrenfest, 1927), until you push it.",
        picks: &["One packet", "Two halves meet", "Too narrow"],
        knobs: &[
            Knob::new("Starts at (nm)", [0.0, 80.0], 65.0),
            Knob::new("Steeper along y", [0.5, 3.0], 1.0),
            Knob::new("Magnet (T)", [-6.0, 6.0], 0.0).live(),
        ],
        cells: Some([64, 128, 256]),
        pace: 1.6,
        time: Some(PICOSECONDS),
        ..MATTER
    },
    Preset {
        build: matter::deep_bowl,
        camera: orbit([1.0, 0.0, 0.0], 24.0, 0.5, 0.45),
        says: "Two halves of one electron go around each other in a bowl. Where they meet they make \
               stripes, as light does. Colour is the phase, and brightness the chance.",
        picks: &["Two halves meet", "One packet", "Too narrow"],
        knobs: &[
            Knob::new("Starts at (nm)", [0.0, 65.0], 50.0),
            Knob::new("Steeper along y", [0.5, 2.0], 1.0),
            Knob::new("Magnet (T)", [-6.0, 6.0], 0.0).live(),
        ],
        cells: Some([32, 64, 128]),
        pace: 0.8,
        time: Some(PICOSECONDS),
        ..MATTER
    },
    Preset {
        build: matter::hydrogen,
        camera: orbit([5.0, 0.0, 0.0], 56.0, 0.6, 0.3),
        says: "The electron is in two states of hydrogen at once, so its cloud goes back and forth, which \
               is what sends out light. Skins show where the chance is equal. No electron flies along \
               a path in there.",
        picks: &["1s and 2p", "2s and 3p", "2p and 3d turn", "Light lifts it"],
        knobs: &[
            Knob::new("Light (V/nm)", [1.0, 40.0], 12.0).log(),
            Knob::new("Out of tune (%)", [-15.0, 15.0], 0.0),
        ],
        cells: Some([64, 128, 256]),
        pace: 6.0,
        time: Some(FEMTOSECONDS),
        ..MATTER
    },
    Preset {
        build: matter::slits,
        camera: flat([82.0, 0.0], 196.0),
        says: "Electrons make the same stripes as light, one dot after the other (Tonomura and others, \
               1989). Most of them hit the wall. The wave stands for each of them alone.",
        knobs: &[
            Knob::new("Electrons a wave", [1.0, 20000.0], 300.0)
                .log()
                .live()
                .whole(),
            Knob::new("Slit distance (nm)", [1.0, 3.0], 1.7),
            Knob::new("Slit width (nm)", [0.2, 1.0], 0.5),
        ],
        random: true,
        ..MATTER
    },
    Preset {
        build: matter::crystal,
        camera: flat([20.0, 0.0], 240.0),
        says: "A crystal sends an electron back only where the waves from all rows of atoms agree, which \
               showed in 1927 that it is a wave. Orange lines are the angles from the formula.",
        knobs: &[
            Knob::new("Energy (eV)", [8.0, 40.0], 20.0),
            Knob::new("Atoms apart (nm)", [0.2, 0.7], 0.42),
            Knob::new("Turned by (°)", [-25.0, 25.0], 0.0),
            Knob::new("Atoms pull (eV)", [5.0, 100.0], 60.0),
        ],
        ..MATTER
    },
    Preset {
        build: matter::coil,
        camera: flat([82.0, 0.0], 196.0),
        says: "A thin coil hides behind the wall, and its magnetic field stays inside. The electron never \
               gets there, and still the stripes move (Aharonov and Bohm, 1959). Whole turns do nothing.",
        knobs: &[
            Knob::new("Electrons a wave", [1.0, 20000.0], 1000.0)
                .log()
                .live()
                .whole(),
            Knob::new("Slit distance (nm)", [1.5, 3.0], 1.9),
            Knob::new("Slit width (nm)", [0.2, 1.0], 0.5),
            Knob::new("Magnet (h/e)", [-1.0, 1.0], 0.5).live(),
        ],
        random: true,
        ..MATTER
    },
    Preset {
        build: corral::Fence::boxed,
        camera: orbit([2.6, 0.0, 0.6], 25.0, 0.35, 0.72),
        says: "Iron atoms on copper keep its electrons in, and their waves stand (Crommie, Lutz and \
               Eigler, 1993). A needle feels how many there are. Waves are drawn far too high.",
        picks: &["Circle", "Ellipse", "Triangle", "One atom"],
        knobs: &[Knob::new("Energy (eV)", [0.03, 0.8], 0.44).live()],
        switch: Some(("Go through the energies", true)),
        cells: Some([64, 128, 256]),
        pace: 1.0,
        time: None,
        measures: "Below the Needle",
        tools: &[
            (Tool::Move, "Move atom"),
            (Tool::Add, "Add"),
            (Tool::Remove, "Take away"),
            (Tool::Look, "Needle"),
        ],
        ..MATTER
    },
    Preset {
        build: atoms::swing,
        says: "An excited atom gives its photon to the mirrors and takes it back. The picture shows \
               all amplitudes of the light at once. Where it is below zero, it can't be a chance.",
        knobs: &[
            Knob::new("Photons at start", [0.0, 6.0], 0.0).whole(),
            Knob::new("Leak", [0.0, 0.5], 0.0).live(),
            Knob::new("Decay to the side", [0.0, 0.5], 0.0).live(),
            Knob::new("Out of tune", [-6.0, 6.0], 0.0),
        ],
        tools: &[
            (Tool::Move, "Push the light"),
            (Tool::Look, "Look at the atom"),
        ],
        ..LIGHT
    },
    Preset {
        build: atoms::revival,
        says: "In the light of a laser the atom's swings stop and come back, because the number of \
               photons isn't sure but whole. In between, atom and light are entangled.",
        knobs: &[
            Knob::new("Photons on average", [4.0, 25.0], 16.0),
            Knob::new("Leak", [0.0, 0.1], 0.0).live(),
            Knob::new("Decay to the side", [0.0, 0.1], 0.0).live(),
        ],
        cells: Some([128, 256, 512]),
        pace: 2.0,
        tools: &[
            (Tool::Move, "Push the light"),
            (Tool::Look, "Look at the atom"),
        ],
        ..LIGHT
    },
    Preset {
        build: atoms::cat,
        says: "Light with two opposite phases at once. Each photon that gets out turns its stripes \
               over. Who doesn't count them loses the stripes, long before the light is gone.",
        picks: &["Even cat", "Odd cat", "Five photons"],
        knobs: &[
            Knob::new("Amplitude", [1.0, 3.2], 2.5),
            Knob::new("Leak", [0.0, 0.5], 0.03).live(),
        ],
        cells: Some([128, 256, 512]),
        time: None,
        ..LIGHT
    },
    Preset {
        build: atoms::squeezed,
        says: "Light that is quieter than a laser's, but louder a quarter turn later. A detector looks \
               at one phase after the other. Lost photons bring the noise back.",
        picks: &["No light", "Quiet amplitude", "Quiet phase"],
        knobs: &[
            Knob::new("Squeezed by (dB)", [0.0, 10.0], 8.0),
            Knob::new("Leak", [0.0, 0.5], 0.0).live(),
            Knob::new("Looks a second", [1.0, 5000.0], 300.0)
                .log()
                .live(),
        ],
        switch: None,
        time: None,
        ..LIGHT
    },
    Preset {
        build: shells::Shells::boxed,
        camera: orbit([3.8, 0.0, 0.0], 41.0, 0.35, 0.25),
        says: "It glows where a photon may be, given those before, and the colour starts again after \
               each. The laser has to lift the atom again first, so no two photons come together.",
        knobs: &[
            Knob::new("Laser", [0.3, 8.0], 3.0).log().live(),
            Knob::new("Out of tune", [-4.0, 4.0], 0.0).live(),
            Knob::new("Count a second", [1.0, 50000.0], 3000.0)
                .log()
                .live(),
        ],
        cells: Some([64, 128, 256]),
        pace: 0.6,
        time: Some(NANOSECONDS),
        measures: "Photons",
        tools: &[(Tool::Look, "Look at the atom")],
        random: true,
        ..MATTER
    },
    Preset {
        build: meeting::meeting,
        camera: flat([12.0, -3.0], 88.0),
        says: "Two atoms on a line are one wave in a plane. After they meet, each one is in two places, \
               but not on its own: look at the first, and you know where the second is. This is no \
               force between them, and it can't send a message.",
        picks: &["They meet once", "Again and again"],
        knobs: &[
            Knob::new("Speed (mm/s)", [2.0, 6.0], 4.4),
            Knob::new("Push (nK)", [0.0, 600.0], 208.0),
            Knob::new("Blur of a look (µm)", [0.5, 8.0], 2.0).live(),
        ],
        pace: 0.8,
        time: Some(MILLISECONDS),
        measures: "Both Atoms",
        tools: &[(Tool::Look, "Look at the first")],
        random: true,
        ..MATTER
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
