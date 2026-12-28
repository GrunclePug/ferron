//! Scripted input: plays keys, clicks, drags and scrolls into the headless Studio and
//! compares the state dumps with the ones in `tests/input/`. `make golden` rewrites them.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Scripts running at once, if there are as many cores. Lavapipe needs minutes to translate the shaders of the
/// lighting. If all scripts ran at the same time, those would wait longer than `ferron_gpu::LONGEST_WAIT`.
const MOST_WORKERS: usize = 8;

/// Script name, the arguments that open the Studio, and how many frames to run.
const SCRIPTS: [(&str, &str, u32); 51] = [
    (
        "air",
        "air view --scene wind-tunnel --cells 96 --speed 12",
        34,
    ),
    (
        "air-ball",
        "air view --scene smoke-2d --cells 96 --speed 4",
        36,
    ),
    (
        "air-light",
        "air view --scene smoke-3d --cells 32 --speed 4 --quick",
        33,
    ),
    ("bodies", "bodies view --scene pyramid-3d --count 55", 300),
    (
        "bodies-gpu",
        "bodies view --scene pyramid-3d --count 55 --gpu",
        120,
    ),
    (
        "coupling",
        "coupling view --scene float-2d --detail 700",
        72,
    ),
    (
        "coupling-light",
        "coupling view --scene firelight --detail 32",
        14,
    ),
    ("field", "fields view --scene slits-2d --cells 160", 82),
    (
        "field-water",
        "fields view --scene tsunami-3d --cells 128 --ahead 2",
        80,
    ),
    ("flocks", "particles view --scene flock-2d --count 2000", 44),
    ("gravity", "gravity view --scene planets", 192),
    ("hole-fall", "blackhole view --scene fall", 50),
    ("hole-flare", "blackhole view --scene flare", 24),
    ("hole-merger", "blackhole view --scene merger", 40),
    ("kerr", "view", 17),
    ("liquids", "liquids view --scene dam-2d --count 1000", 40),
    (
        "liquids-light",
        "liquids view --scene drop-3d --count 2000",
        36,
    ),
    (
        "liquids-panel",
        "liquids view --scene drop-3d --count 2000 --quick",
        62,
    ),
    (
        "materials",
        "materials view --scene bucket-3d --count 2000 --quick",
        88,
    ),
    (
        "materials-light",
        "materials view --scene stretch-3d --count 3000",
        38,
    ),
    ("light", "light view --scene balls", 112),
    ("light-panel", "light view --scene metals", 30),
    ("light-slow", "light view --scene bottle", 40),
    ("lighting", "lighting view --scene room", 334),
    (
        "lighting-church",
        "lighting view --scene church --view altar",
        316,
    ),
    ("lighting-fire", "lighting view --scene room --hour 21", 106),
    ("lighting-fog", "lighting view --scene room", 48),
    ("modes", "view", 125),
    ("particles", "particles view --count 2000", 39),
    ("plasma", "plasma view --scene vortices-2d --cells 64", 100),
    ("plasma-hole", "plasma view --scene ring-3d --cells 24", 88),
    ("quantum", "quantum view --scene your-table --seed 3", 100),
    (
        "quantum-atoms",
        "quantum view --scene swing --cells 64 --seed 2",
        130,
    ),
    (
        "quantum-two",
        "quantum view --scene two-atoms --cells 256 --seed 2 --ahead 5",
        60,
    ),
    (
        "quantum-waves",
        "quantum view --scene photon-slits-2d --cells 256",
        100,
    ),
    ("radiation", "radiation view --scene chamber-2d", 65),
    (
        "radiation-neutrons",
        "radiation view --scene neutrons-2d --speed 1",
        150,
    ),
    ("radiation-xray", "radiation view --scene x-ray", 55),
    ("sandbox", "photons view --scene sandbox", 21),
    ("sandbox-panel", "photons view --scene sandbox", 50),
    ("stars", "gravity view --scene galaxy --count 1500", 60),
    ("soft", "particles view --scene jelly-2d --count 1500", 55),
    ("space", "photons view --scene solar-system", 19),
    ("space-guests", "photons view --scene solar-system", 20),
    (
        "space-real",
        "photons view --scene solar-system --solar-scale real --solar-focus inner",
        64,
    ),
    ("space3d", "space view --scene shadow", 266),
    (
        "strong",
        "fields view --scene tweezers-2d --cells 240 --ahead 1",
        60,
    ),
    (
        "strong-fluid",
        "fields view --scene leapfrog-2d --cells 128",
        46,
    ),
    (
        "strong-whole",
        "fields view --scene braid-3d --cells 64 --ahead 0.4",
        42,
    ),
    ("wave", "light view --scene bubble", 87),
    ("wave-ice", "light view --scene halo", 66),
];

/// Run a script and return the state it ends in, without the version lines.
fn play(dir: &Path, name: &str, args: &str, frames: u32) -> String {
    let out_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("input")
        .join(name);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ferron"));
    cmd.arg("--software")
        .args(args.split_whitespace())
        .args(["--width", "640", "--height", "400"])
        .args(["--frames", &frames.to_string()])
        .arg("--input")
        .arg(dir.join(format!("{name}.txt")))
        .arg("--headless")
        .arg(&out_dir);
    if args.contains("photons") {
        cmd.args(["--photons", "1000"]);
    }
    let out = cmd.output().expect("spawn ferron");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "{name} failed: {}\n{stderr}",
        out.status
    );
    std::fs::read_to_string(out_dir.join("studio-state.txt"))
        .expect("read state dump")
        .lines()
        .filter(|line| !line.starts_with("ferron "))
        .map(|line| format!("{line}\n"))
        .collect()
}

/// The lines that differ, and after how many frames. One change can shift many, so not all of them.
fn differences(actual: &str, expected: &str) -> Option<String> {
    const MOST: usize = 24;
    let mut frame = "";
    let mut found = Vec::new();
    let (mut a, mut e) = (actual.lines(), expected.lines());
    loop {
        match (a.next(), e.next()) {
            (None, None) => break,
            (a, e) if a == e => {
                frame = a.filter(|l| l.starts_with("frames: ")).unwrap_or(frame);
            }
            (a, e) => found.push(format!(
                "after {frame}\n  expected {}\n  got      {}",
                e.unwrap_or("the end"),
                a.unwrap_or("the end")
            )),
        }
    }
    let more = found.len().saturating_sub(MOST);
    found.truncate(MOST);
    if more > 0 {
        found.push(format!("and {more} more lines"));
    }
    (!found.is_empty()).then(|| found.join("\n"))
}

#[test]
fn scripts_end_in_the_recorded_state() {
    let bless = std::env::var_os("FERRON_BLESS").is_some();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/input");
    let only = std::env::var("FERRON_ONLY").unwrap_or_default();
    let mut scripts: Vec<_> = SCRIPTS
        .iter()
        .filter(|(name, ..)| name.starts_with(&only))
        .collect();
    // The longest first, so that nothing waits for them at the end.
    scripts.sort_by_key(|(_, args, _)| !args.starts_with("light"));
    let next = AtomicUsize::new(0);
    let run = || {
        let mut failures = Vec::new();
        while let Some(&&(name, args, frames)) = scripts.get(next.fetch_add(1, Ordering::Relaxed)) {
            let actual = play(&dir, name, args, frames);
            let recorded = dir.join(format!("{name}.state"));
            if bless {
                std::fs::write(&recorded, &actual).expect("write recorded state");
                continue;
            }
            let expected = std::fs::read_to_string(&recorded).unwrap_or_default();
            failures.extend(differences(&actual, &expected).map(|d| format!("{name}: {d}")));
        }
        failures
    };
    let count = thread::available_parallelism().map_or(1, |cores| cores.get().min(MOST_WORKERS));
    let failures: Vec<String> = thread::scope(|s| {
        let workers: Vec<_> = (0..count).map(|_| s.spawn(run)).collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("script run panicked"))
            .collect()
    });
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
