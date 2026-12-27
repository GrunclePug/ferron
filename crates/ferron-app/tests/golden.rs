//! Reference images: every scene is rendered on lavapipe and compared with the PNGs in
//! `tests/golden/`. `make golden` rewrites them; `make golden-ci RUN=<id>` takes CI's.
//!
//! Photon paths amplify rounding, so a different Mesa version moves some noise around. A few
//! pixels may differ a lot, but the image as a whole has to match closely. Where light goes through
//! water or many mirrors, rounding changes the whole grain: such an image may match in the averages
//! of its blocks instead. Ray reconstruction turns grain into faint blotches, so that its images
//! may be further apart on average.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// A pixel differs when one of its channels is off by more than this.
const CHANNEL_TOLERANCE: u8 = 24;
/// Largest share of pixels that may differ.
const MAX_DIFFERING: f64 = 0.01;
/// Largest mean absolute channel difference over the whole image.
const MAX_MEAN: f64 = 1.0;
/// The same for ray reconstruction. In the pool, two builds of lavapipe were 1.4 apart, with 0.35% of
/// the pixels differing. Other random numbers make that 3.1 and 2.7%.
const MAX_CLEAR_MEAN: f64 = 2.0;

/// Width of the blocks whose averages are compared in images with grain.
const BLOCK: u32 = 20;
/// Largest difference of a block's average in a channel, on average and at worst. Two builds of
/// lavapipe were 0.7 and 6.3 apart in the image with the most grain.
const MAX_BLOCK_MEAN: f64 = 1.5;
const MAX_BLOCK: f64 = 12.0;
/// Largest difference of a channel's average over the whole image, 0.07 between the two builds.
const MAX_WHOLE: f64 = 0.3;

/// Renders running at once. Lavapipe is already multithreaded within each one.
const WORKERS: usize = 4;

const PHOTONS: &str = "--width 240 --height 150 --frames 6 --photons 60000";
const KERR: &str = "render --width 160 --height 100";
const STUDIO: &str = "--width 640 --height 400 --frames 4";

/// Frames before the pictures of bodies: long enough for most things to land.
const FALLING: u32 = 100;

/// Frames before the pictures of orbits.
const ORBITING: u32 = 420;

/// Frames before the pictures of very many stars.
const CROWDED: u32 = 60;

/// Times that light is followed before the pictures of light in 3D: enough for little noise.
const PASSES: u32 = 48;

/// Dragging the camera around a little further in each frame.
const TURNING: &str = "2 cursor 240 150
3 press right
4 cursor 244 150
5 cursor 248 150
6 cursor 252 150
7 cursor 256 150
8 cursor 260 150
9 cursor 264 150
10 cursor 268 150
11 cursor 272 150
12 cursor 276 150
";

/// A pointer that goes over the film of the soap bubble, across its middle.
const STIRRING: &str = "2 cursor 200 125
3 press left
4 cursor 212 125
5 cursor 224 126
6 cursor 236 127
7 cursor 248 128
8 cursor 260 129
9 cursor 272 130
10 release left
";

/// Samples of each pixel before the pictures of the solar system in 3D.
const LOOKS: u32 = 16;

struct Case {
    name: String,
    args: String,
    /// The studio writes `studio.png` into a directory instead of a named file.
    studio: bool,
    /// What happens in the studio before the picture.
    script: Option<String>,
}

impl Case {
    fn is_clear(&self) -> bool {
        self.name.starts_with("clear-")
            || self.name.starts_with("lighting-")
            || self.name == "wave-stirred"
    }

    /// Whether the image shows random paths of light that rounding sends elsewhere.
    fn has_grain(&self) -> bool {
        !self.is_clear()
            && (self.args.starts_with("light view") || self.args.contains("--scene firelight"))
    }

    /// Largest mean difference from the reference.
    fn max_mean(&self) -> f64 {
        if self.is_clear() {
            MAX_CLEAR_MEAN
        } else {
            MAX_MEAN
        }
    }
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut add = |name: String, args: String, studio: bool| {
        cases.push(Case {
            name,
            args,
            studio,
            script: None,
        });
    };
    for scene in [
        "prism",
        "cardioid",
        "lens",
        "solar-system",
        "sandbox",
        "luneburg",
        "optical-bh",
        "mirage",
        "kerr-beam",
        "kerr-pulsar",
    ] {
        let args = format!("photons render --scene {scene} {PHOTONS}");
        add(format!("scene-{scene}"), args, false);
    }
    for focus in [
        "solar-eclipse",
        "lunar-eclipse",
        "saturn",
        "io-transit",
        "binary",
        "bh-lens",
        "jupiter",
    ] {
        let args = format!(
            "photons render --scene solar-system --solar-scale real --solar-focus {focus} {PHOTONS}"
        );
        add(format!("space-{focus}"), args, false);
    }
    for scene in ["prism", "solar-system"] {
        let args = format!("photons render --scene {scene} --mode pulse {PHOTONS}");
        add(format!("pulse-{scene}"), args, false);
    }
    add(
        "kerr-prograde".to_owned(),
        format!("{KERR} --spin 0.95"),
        false,
    );
    add(
        "kerr-retrograde".to_owned(),
        format!("{KERR} --spin -0.5 --inclination 60"),
        false,
    );
    add("studio-kerr".to_owned(), format!("view {STUDIO}"), true);
    for scene in ["sandbox", "solar-system"] {
        let args = format!("photons view --scene {scene} --photons 60000 {STUDIO}");
        add(format!("studio-{scene}"), args, true);
    }
    for scene in [
        "life-2d",
        "life-3d",
        "flock-2d",
        "flock-3d",
        "vicsek-2d",
        "vicsek-3d",
        "lenia-2d",
        "lenia-3d",
        "jelly-2d",
        "jelly-3d",
        "cloth-2d",
        "cloth-3d",
    ] {
        // Long enough for the first clumps and flocks, and for things to land on each other.
        let args = format!("particles view --scene {scene} --width 640 --height 400 --frames 60");
        add(format!("studio-{scene}"), args, true);
    }
    // Only the last frame is drawn, without the panels.
    let skipped: String = (1..FALLING)
        .map(|frame| format!("{frame} skip\n"))
        .collect();
    for scene in [
        "pyramid-2d",
        "pyramid-3d",
        "pile-2d",
        "pile-3d",
        "bridge-2d",
        "bridge-3d",
        "soft-2d",
        "soft-3d",
        "cradle-2d",
        "pendulums-2d",
        "wrecking-3d",
        "ragdolls-3d",
        "spin-3d",
        // On the GPU only what stands still, because a pile falls in another way with every driver.
        "pyramid-2d --count 55 --gpu",
        "pyramid-3d --count 55 --gpu",
    ] {
        let name = scene.replace(" --count 55 --", "-");
        cases.push(Case {
            name: format!("bodies-{name}"),
            args: format!(
                "bodies view --scene {scene} --width 640 --height 400 --frames {FALLING}"
            ),
            studio: true,
            script: Some(format!("1 key KeyH\n{skipped}")),
        });
    }
    // Long enough for the trails to show where things go.
    let skipped: String = (1..ORBITING)
        .map(|frame| format!("{frame} skip\n"))
        .collect();
    for scene in [
        "three-bodies",
        "pythagorean",
        "relativity",
        "planets",
        "passing-star",
        "tilted-triple",
        "trojans",
    ] {
        cases.push(Case {
            name: format!("gravity-{scene}"),
            args: format!(
                "gravity view --scene {scene} --width 640 --height 400 --frames {ORBITING}"
            ),
            studio: true,
            script: Some(format!("1 key KeyH\n{skipped}")),
        });
    }
    // Only as long as it takes for something to happen, because later on the smallest difference
    // between two drivers grows.
    for (scene, speed) in [
        ("galaxy", 180),
        ("collision", 240),
        ("cartwheel", 180),
        ("cosmic-web", 4000),
        ("cluster", 0),
        ("flat-collapse", 0),
    ] {
        let speed = match speed {
            0 => String::new(),
            speed => format!(" --speed {speed}"),
        };
        cases.push(Case {
            name: format!("gravity-{scene}"),
            args: format!(
                "gravity view --scene {scene}{speed} --count 6000 --width 640 --height 400 \
                 --frames {CROWDED}"
            ),
            studio: true,
            script: Some("1 key KeyH".to_owned()),
        });
    }
    // How many cells along the longest side, and how much has happened before.
    for (scene, cells, ahead) in [
        ("slits-2d", 240, 10.0),
        ("lens-2d", 240, 10.0),
        ("film-2d", 480, 8.0),
        ("crystal-2d", 320, 12.0),
        ("disc-2d", 240, 7.0),
        ("array-2d", 240, 6.0),
        ("radar-2d", 320, 3.5),
        ("antenna-3d", 48, 3.0),
        ("horn-3d", 80, 6.0),
        ("flat-2d", 240, 3.0),
        ("dishes-2d", 240, 6.0),
        ("room-3d", 60, 1.5),
        ("cooler-2d", 160, 3.0),
        ("cooler-3d", 45, 2.0),
        ("flood-2d", 500, 5.0),
        ("beach-2d", 500, 4.5),
        ("group-2d", 512, 3.0),
        ("tsunami-3d", 256, 8.0),
        ("pond-3d", 256, 2.0),
        ("boat-3d", 256, 20.0),
    ] {
        cases.push(Case {
            name: format!("field-{scene}"),
            args: format!(
                "fields view --scene {scene} --cells {cells} --ahead {ahead:?} --width 640 --height 400 --frames 4"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // Strong and fast light. Lasers start from noise and need many steps, so these are the first
    // moments in which they shine.
    for (scene, cells, ahead) in [
        ("laser-2d", 320, 1.2),
        ("pulses-2d", 320, 1.5),
        ("microdisc-2d", 320, 1.0),
        ("powder-2d", 320, 1.5),
        ("gap-2d", 320, 2.0),
        ("doubler-2d", 480, 9.0),
        ("mixing-2d", 480, 9.0),
        ("soliton-2d", 640, 2.2),
        ("timemirror-2d", 320, 2.6),
        ("timeslits-2d", 320, 5.0),
        ("timecrystal-2d", 320, 11.0),
        ("grating-2d", 320, 6.0),
        ("stir-2d", 256, 14.0),
        ("leapfrog-2d", 128, 4.0),
        ("snake-2d", 256, 11.0),
        ("horizon-2d", 512, 5.0),
        ("tank-3d", 64, 1.0),
        ("braid-3d", 64, 1.0),
        ("filament-3d", 64, 1.0),
        ("cloak-2d", 240, 5.0),
        ("backwards-2d", 240, 5.0),
        ("split-3d", 96, 9.0),
        ("tweezers-2d", 240, 2.0),
    ] {
        cases.push(Case {
            name: format!("strong-{scene}"),
            args: format!(
                "fields view --scene {scene} --cells {cells} --ahead {ahead:?} --width 640 --height 400 --frames 4"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // Scene, cells, frames, and how fast: a lot of steps in each frame, because every one is drawn.
    for (scene, cells, frames, speed) in [
        ("wind-tunnel", 192, 20, "24"),
        ("vortex-street", 192, 40, "75"),
        ("wing", 192, 20, "24"),
        ("cavity", 64, 50, "12"),
        ("wind-3d", 64, 10, "36"),
        ("wing-tips", 64, 10, "36"),
        ("waves", 128, 20, "13.5"),
        ("convection", 128, 20, "36"),
        ("smoke-2d", 96, 20, "10"),
        ("fire-2d", 96, 20, "7.5"),
        ("rings", 64, 6, "6"),
        ("smoke-3d", 48, 7, "16"),
        ("campfire", 48, 7, "7"),
        ("convection-3d", 48, 7, "50"),
    ] {
        cases.push(Case {
            name: format!("air-{scene}"),
            args: format!(
                "air view --scene {scene} --cells {cells} --speed {speed} --quick --width 640 \
                 --height 400 --frames {frames}"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // Before a splash depends on how a driver rounds. The panels are hidden, and every frame is
    // drawn, because the liquid only moves when it is.
    for (scene, count, frames) in [
        ("dam-2d", 3000, 20),
        ("drop-2d", 3000, 14),
        ("tap-2d", 1500, 30),
        ("honey-2d", 2000, 32),
        ("oil-2d", 3000, 28),
        ("waves-2d", 3000, 60),
        ("shake-2d", 2500, 60),
        ("wetting-2d", 800, 60),
        ("dam-3d", 8000, 25),
        ("drop-3d", 8000, 25),
        ("fountain-3d", 15000, 35),
        ("honey-3d", 8000, 30),
        ("oil-3d", 8000, 40),
        ("waves-3d", 8000, 50),
        ("shake-3d", 8000, 50),
        ("drops-3d", 6000, 50),
    ] {
        cases.push(Case {
            name: format!("liquid-{scene}"),
            args: format!(
                "liquids view --scene {scene} --count {count} --quick --width 640 --height 400 \
                 --frames {frames}"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // Four times as fast, up to where things happen but before rounding decides what does.
    for (scene, count, frames) in [
        ("column-2d", 6000, 7),
        ("column-3d", 12_000, 7),
        ("hourglass-2d", 5000, 24),
        ("hourglass-3d", 10_000, 28),
        ("snowball-2d", 6000, 9),
        ("snowball-3d", 12_000, 6),
        ("roller-2d", 5000, 24),
        ("roller-3d", 12_000, 26),
        ("sandpit-2d", 6000, 9),
        ("sandpit-3d", 12_000, 7),
        ("mud-2d", 6000, 9),
        ("mud-3d", 12_000, 8),
        ("stretch-2d", 4000, 30),
        ("stretch-3d", 10_000, 30),
        ("bucket-2d", 6000, 26),
        ("bucket-3d", 15_000, 28),
    ] {
        cases.push(Case {
            name: format!("material-{scene}"),
            args: format!(
                "materials view --scene {scene} --count {count} --speed 4 --quick --width 640 \
                 --height 400 --frames {frames}"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_string()),
        });
    }
    // Scene, detail, frames, and how fast.
    for (scene, detail, frames, speed) in [
        ("float-2d", 1500, 28, "1"),
        ("float-3d", 5000, 30, "1"),
        ("barge-2d", 1500, 40, "1"),
        ("barge-3d", 5000, 30, "1"),
        ("flag-2d", 24, 24, "4"),
        ("flag-3d", 12, 14, "4"),
        ("cards-2d", 160, 25, "0.4"),
        ("cards-3d", 40, 20, "0.8"),
        ("buggy-2d", 2500, 30, "1"),
        ("buggy-3d", 6000, 25, "1"),
    ] {
        cases.push(Case {
            name: format!("coupling-{scene}"),
            args: format!(
                "coupling view --scene {scene} --detail {detail} --speed {speed} --width 640 \
                 --height 400 --frames {frames}"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    cases.push(Case {
        name: "coupling-firelight".to_owned(),
        args: "coupling view --scene firelight --detail 32 --speed 6 --width 320 --height 200 \
               --frames 8 --raw"
            .to_owned(),
        studio: true,
        script: Some("1 key KeyH\n".to_owned()),
    });
    for scene in [
        "prism",
        "balls",
        "wine",
        "diamond",
        "rainbow",
        "pool",
        "disco",
        "telescope",
        "ring",
        "room",
        "metals",
    ] {
        cases.push(Case {
            name: format!("light-{scene}"),
            args: format!(
                "light view --scene {scene} --width 320 --height 200 --frames {PASSES} --raw"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // Light on its way, so many nanoseconds after a flash.
    for (scene, moment) in [("bottle", 0.75), ("race", 14.0), ("disco", 14.0)] {
        cases.push(Case {
            name: format!("slow-{scene}"),
            args: format!(
                "light view --scene {scene} --moment {moment} --width 320 --height 200 \
                 --frames {PASSES} --raw"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // Light as a wave. The last one is a film that a pointer stirs, with ray reconstruction.
    for scene in [
        "sheets", "pond", "bubble", "oil", "newton", "beetle", "lenses", "stress", "ruler",
        "calcite", "cross", "discs", "fog", "corona", "halo", "night", "laser",
    ] {
        cases.push(Case {
            name: format!("wave-{scene}"),
            args: format!(
                "light view --scene {scene} --width 320 --height 200 --frames {PASSES} --raw"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    cases.push(Case {
        name: "wave-stirred".to_owned(),
        args: "light view --scene bubble --width 480 --height 300 --frames 24".to_owned(),
        studio: true,
        script: Some(format!("1 key KeyH\n{STIRRING}")),
    });
    // The same with ray reconstruction: waves, a camera that turns, something at rest, and smoke,
    // fire, liquids and materials that move. Some of them stop on the way.
    for (name, view, frames, script) in [
        ("pool", "light view --scene pool", 12, "2 key Space\n"),
        ("metals", "light view --scene metals", 12, TURNING),
        ("room", "light view --scene room", 24, ""),
        // First from a path for each pixel, then from the film of all moments.
        ("bottle", "light view --scene bottle --moment 0.75", 4, ""),
        ("race", "light view --scene race --moment 14", 16, ""),
        (
            "firelight",
            "coupling view --scene firelight --detail 32 --speed 6",
            8,
            "",
        ),
        (
            "smoke-3d",
            "air view --scene smoke-3d --cells 32 --speed 16",
            9,
            "7 key Space\n",
        ),
        (
            "campfire",
            "air view --scene campfire --cells 32 --speed 8",
            7,
            "",
        ),
        ("dam", "liquids view --scene dam-3d --count 8000", 16, ""),
        ("oil", "liquids view --scene oil-3d --count 8000", 12, ""),
        (
            "bucket",
            "materials view --scene bucket-3d --count 12000 --speed 4",
            12,
            "",
        ),
        (
            "stretch",
            "materials view --scene stretch-3d --count 10000 --speed 4",
            12,
            "10 key Space\n",
        ),
    ] {
        cases.push(Case {
            name: format!("clear-{name}"),
            args: format!("{view} --width 480 --height 300 --frames {frames}"),
            studio: true,
            script: Some(format!("1 key KeyH\n{script}")),
        });
    }
    for (scene, frames, more) in [
        ("tank", 60, "--speed 105"),
        ("ice", 40, "--speed 4000 --energy 1e7"),
        ("crystal", 48, ""),
        ("shower", 50, "--speed 1.6 --energy 5000"),
        ("pool", 6, ""),
        ("x-ray", 30, ""),
        ("luggage", 4, ""),
        ("scanner", 64, "--cells 96 --turn 1"),
        ("chamber-2d", 50, "--speed 9"),
        ("tank-2d", 50, "--speed 60"),
        ("scanner-2d", 64, "--cells 128 --turn 1"),
        ("pet", 40, "--cells 64 --quick 1"),
        ("pet-2d", 30, "--cells 106 --quick 2"),
        ("neutrons", 160, "--speed 2"),
        ("neutrons-2d", 150, "--speed 2"),
    ] {
        cases.push(Case {
            name: format!("radiation-{scene}"),
            args: format!(
                "radiation view --scene {scene} {more} --width 640 --height 400 --frames {frames}"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // Long enough for the light to come to rest.
    for (name, more) in [
        ("room", ""),
        ("evening", "--hour 21 --view mirror"),
        ("fog", "--view door --fog 12"),
        ("fire", "--hour 21 --fire"),
    ] {
        cases.push(Case {
            name: format!("lighting-{name}"),
            args: format!("lighting view --scene room {more} --width 400 --height 250 --frames 48"),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    for scene in [
        "system",
        "earthrise",
        "shadow",
        "totality",
        "redmoon",
        "ring",
        "crescent",
        "transit",
        "jupiter",
        "saturn",
    ] {
        cases.push(Case {
            name: format!("space3d-{scene}"),
            args: format!("space view --scene {scene} --width 480 --height 300 --frames {LOOKS}"),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // Black holes: inside the horizon of one, and shortly before two of them merge.
    for (scene, more) in [
        ("disk", ""),
        ("stars", ""),
        ("fall", "--at 23.5"),
        ("m87", ""),
        ("sgr-a", ""),
        ("flare", ""),
        ("jet", ""),
        ("merger", "--at 1960"),
    ] {
        cases.push(Case {
            name: format!("hole-{scene}"),
            args: format!(
                "blackhole view --scene {scene} {more} --width 480 --height 300 --frames 3"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    // How long each has been going on, in seconds, shows what it is about.
    for (scene, more) in [
        ("one-photon", "--ahead 4"),
        ("delayed-choice", "--ahead 4"),
        ("eraser", "--ahead 4"),
        ("photons-meet", "--ahead 4"),
        ("bell", "--ahead 4"),
        ("bomb", "--ahead 4"),
        ("three-photons", "--ahead 4"),
        ("teleport", "--ahead 4"),
        ("sampler", "--ahead 4"),
        ("your-table", "--ahead 4"),
        ("photon-slits-2d", "--cells 512 --ahead 6.8"),
        ("photon-slits-3d", "--cells 64 --ahead 6"),
        ("photon-grating-2d", "--cells 256 --ahead 2"),
        ("photon-lens-2d", "--cells 256 --ahead 2"),
        ("photon-spot-3d", "--cells 64 --ahead 2"),
        ("tunnel-2d", "--cells 256 --ahead 2.6"),
        ("bowl-2d", "--cells 128 --ahead 0.6"),
        ("bowl-3d", "--cells 32 --ahead 0.6"),
        ("hydrogen-3d", "--cells 64 --ahead 0.6"),
        ("electrons-2d", "--cells 256 --ahead 3.2"),
        ("bragg-2d", "--cells 256 --ahead 3.2"),
        ("coil-2d", "--cells 256 --ahead 3.2"),
        ("corral-3d", "--cells 64"),
        ("swing", "--ahead 1.6"),
        ("revival", "--cells 128 --ahead 5"),
        ("cat", ""),
        ("squeezed", "--ahead 1"),
        ("fluorescence-3d", "--cells 64 --ahead 3"),
        ("two-atoms", "--cells 256 --ahead 5"),
    ] {
        cases.push(Case {
            name: format!("quantum-{scene}"),
            args: format!(
                "quantum view --scene {scene} --width 640 --height 400 --frames 4 {more}"
            ),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    for (scene, more) in [
        ("vortices-2d", "--cells 128 --ahead 0.4"),
        ("rotor-2d", "--cells 128 --ahead 0.15"),
        ("blast-2d", "--cells 128 --ahead 0.12"),
        ("blast-3d", "--cells 48 --ahead 0.05"),
        ("fast-jet-2d", "--cells 180 --ahead 20"),
        ("fast-jet-3d", "--cells 54 --ahead 14"),
        ("islands-2d", "--cells 160 --ahead 5"),
        ("arch-3d", "--cells 48 --ahead 6"),
        ("shear-2d", "--cells 48 --field 0.15 --ahead 16"),
        ("ring-2d", "--cells 64 --ahead 200"),
        ("ring-3d", "--cells 24 --ahead 120"),
        ("spokes-2d", "--cells 48 --ahead 40"),
        ("jets-2d", "--cells 48 --ahead 500"),
        ("strong-ring-3d", "--cells 24 --ahead 300"),
        ("gas-telescope-3d", "--cells 32 --ahead 60"),
    ] {
        cases.push(Case {
            name: format!("plasma-{scene}"),
            args: format!("plasma view --scene {scene} --width 640 --height 400 --frames 3 {more}"),
            studio: true,
            script: Some("1 key KeyH\n".to_owned()),
        });
    }
    cases
}

/// Render `case` into `dir` and return the image's path.
fn render(case: &Case, dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let actual = dir.join("actual.png");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ferron"));
    cmd.arg("--software").args(case.args.split_whitespace());
    if let Some(script) = &case.script {
        let path = dir.join("input.txt");
        std::fs::write(&path, script).map_err(|e| format!("write {}: {e}", path.display()))?;
        cmd.arg("--input").arg(path);
    }
    if case.studio {
        cmd.arg("--headless").arg(dir);
    } else {
        cmd.arg("--output").arg(&actual);
    }
    let out = cmd.output().map_err(|e| format!("spawn ferron: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("render failed: {}\n{stderr}", out.status));
    }
    if case.studio {
        std::fs::rename(dir.join("studio.png"), &actual)
            .map_err(|e| format!("rename studio.png: {e}"))?;
    }
    Ok(actual)
}

fn read_png(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let err = |e: &dyn std::fmt::Display| format!("read {}: {e}", path.display());
    let file = File::open(path).map_err(|e| err(&e))?;
    let mut reader = png::Decoder::new(BufReader::new(file))
        .read_info()
        .map_err(|e| err(&e))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| err(&"image too large"))?;
    let mut pixels = vec![0; size];
    let info = reader.next_frame(&mut pixels).map_err(|e| err(&e))?;
    if info.color_type != png::ColorType::Rgba {
        return Err(err(&"not an RGBA image"));
    }
    pixels.truncate(info.buffer_size());
    Ok((info.width, info.height, pixels))
}

/// Compare two images: a summary when they match, an error when they don't.
fn compare(case: &Case, actual: &Path, golden: &Path) -> Result<String, String> {
    let (aw, ah, a) = read_png(actual)?;
    let (gw, gh, g) = read_png(golden)?;
    if (aw, ah) != (gw, gh) {
        return Err(format!("size {aw}x{ah}, expected {gw}x{gh}"));
    }
    match compare_pixels((aw, ah), &a, &g, case.max_mean()) {
        Err(why) if case.has_grain() => match compare_blocks(aw, &a, &g) {
            Ok(summary) => Ok(format!("other grain: {why}, but {summary}")),
            Err(blocks) => Err(format!("{why}, {blocks}")),
        },
        result => result,
    }
}

fn compare_pixels(
    (aw, ah): (u32, u32),
    a: &[u8],
    g: &[u8],
    max_mean: f64,
) -> Result<String, String> {
    let mut differing = 0_u32;
    let mut total = 0_u32;
    for (pa, pg) in a.as_chunks::<4>().0.iter().zip(g.as_chunks::<4>().0) {
        let mut worst = 0;
        for (ca, cg) in pa.iter().zip(pg) {
            let d = ca.abs_diff(*cg);
            total += u32::from(d);
            worst = worst.max(d);
        }
        differing += u32::from(worst > CHANNEL_TOLERANCE);
    }
    let pixels = f64::from(aw) * f64::from(ah);
    let share = f64::from(differing) / pixels;
    let mean = f64::from(total) / (pixels * 4.0);
    let summary = format!("{:.3}% of pixels differ, mean {mean:.4}", share * 100.0);
    if share > MAX_DIFFERING || mean > max_mean {
        return Err(summary);
    }
    Ok(summary)
}

/// Compare the averages of blocks, and of the whole image.
fn compare_blocks(width: u32, a: &[u8], g: &[u8]) -> Result<String, String> {
    let across = width.div_ceil(BLOCK);
    // By block: the sum of what each channel differs by, and the number of pixels.
    let mut blocks: Vec<([i32; 3], u32)> = Vec::new();
    let pixels = a.as_chunks::<4>().0.iter().zip(g.as_chunks::<4>().0);
    for ((pa, pg), place) in pixels.zip(0_u32..) {
        let block = place / width / BLOCK * across + place % width / BLOCK;
        let block = usize::try_from(block).expect("fits");
        if blocks.len() <= block {
            blocks.resize(block + 1, ([0; 3], 0));
        }
        let (sums, count) = &mut blocks[block];
        for (sum, (ca, cg)) in sums.iter_mut().zip(pa.iter().zip(pg)) {
            *sum += i32::from(*ca) - i32::from(*cg);
        }
        *count += 1;
    }
    let (mut mean, mut worst) = (0.0_f64, 0.0_f64);
    let (mut whole, mut all) = ([0; 3], 0);
    for (sums, count) in &blocks {
        for (sum, whole) in sums.iter().zip(&mut whole) {
            let off = (f64::from(*sum) / f64::from(*count)).abs();
            mean += off;
            worst = worst.max(off);
            *whole += sum;
        }
        all += count;
    }
    mean /= f64::from(u32::try_from(blocks.len() * 3).expect("fits"));
    let whole = whole.map(|sum| (f64::from(sum) / f64::from(all)).abs());
    let whole = whole.into_iter().fold(0.0, f64::max);
    let summary =
        format!("blocks are {mean:.2} off, {worst:.1} at worst, and the whole {whole:.3}");
    if mean > MAX_BLOCK_MEAN || worst > MAX_BLOCK || whole > MAX_WHOLE {
        return Err(summary);
    }
    Ok(summary)
}

#[test]
fn scenes_match_reference_images() {
    let bless = std::env::var_os("FERRON_BLESS").is_some();
    let golden_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("golden");

    let mut cases = cases();
    if let Ok(only) = std::env::var("FERRON_ONLY") {
        cases.retain(|case| case.name.starts_with(&only));
    }
    let next = AtomicUsize::new(0);
    let run = || {
        let mut results = Vec::new();
        while let Some(case) = cases.get(next.fetch_add(1, Ordering::Relaxed)) {
            let golden = golden_dir.join(format!("{}.png", case.name));
            let result = render(case, &out_dir.join(&case.name)).and_then(|actual| {
                if bless {
                    std::fs::copy(&actual, &golden)
                        .map(|_| "written".to_owned())
                        .map_err(|e| format!("write {}: {e}", golden.display()))
                } else {
                    compare(case, &actual, &golden)
                }
            });
            results.push((case.name.as_str(), result));
        }
        results
    };
    let mut results: Vec<_> = thread::scope(|s| {
        let workers: Vec<_> = (0..WORKERS).map(|_| s.spawn(run)).collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("render worker panicked"))
            .collect()
    });
    results.sort_unstable_by_key(|(name, _)| *name);

    let mut failed = 0;
    for (name, result) in &results {
        match result {
            Ok(summary) => println!("ok      {name}: {summary}"),
            Err(why) => {
                failed += 1;
                println!("FAILED  {name}: {why}");
            }
        }
    }
    assert_eq!(
        failed,
        0,
        "{failed} of {} images don't match; renders are in {}",
        results.len(),
        out_dir.display()
    );
}

/// Other grain passes, as strong as in the image of the pool. Slightly brighter light or a new spot
/// doesn't.
#[test]
fn grain_hides_no_changes() {
    const WIDTH: u32 = 320;
    const HEIGHT: u32 = 200;
    // A number from 0 to 40 for each place.
    let noise = |place: u32, seed: u32| {
        let mut x = place.wrapping_mul(0x9e37_79b9) ^ seed.wrapping_mul(0x85eb_ca6b);
        x = (x ^ (x >> 15)).wrapping_mul(0x2c1b_3c6d);
        x = (x ^ (x >> 12)).wrapping_mul(0x297a_2d39);
        u8::try_from((x ^ (x >> 15)) % 41).expect("small")
    };
    let image = |seed: u32, change: fn(u32, u32) -> u8| -> Vec<u8> {
        let pixel = |place| 60 + noise(place, seed) + change(place % WIDTH, place / WIDTH);
        (0..WIDTH * HEIGHT)
            .flat_map(|place| [pixel(place), pixel(place), pixel(place), 255])
            .collect()
    };
    let golden = image(1, |_, _| 0);
    let grain = image(2, |_, _| 0);
    assert!(compare_pixels((WIDTH, HEIGHT), &grain, &golden, MAX_MEAN).is_err());
    let same = compare_blocks(WIDTH, &grain, &golden);
    let brighter = compare_blocks(WIDTH, &image(2, |_, _| 1), &golden);
    let spot = |x, y| if x < 20 && y < 20 { 20 } else { 0 };
    let spot = compare_blocks(WIDTH, &image(2, spot), &golden);
    assert!(
        same.is_ok() && brighter.is_err() && spot.is_err(),
        "{same:?} {brighter:?} {spot:?}"
    );
}
