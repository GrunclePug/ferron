//! Offscreen Studio check on lavapipe: the full UI + simulation frame path renders a
//! screenshot, and two identical runs produce byte-identical state dumps.

use std::fs::File;
use std::path::Path;
use std::process::Command;

/// Run `ferron --software <args> --headless <dir>` and return the state dump.
fn run_headless(args: &[&str], dir: &Path) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_ferron"))
        .arg("--software")
        .args(args)
        .arg("--headless")
        .arg(dir)
        .output()
        .expect("spawn ferron");
    assert!(
        out.status.success(),
        "ferron {args:?} failed: {}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read_to_string(dir.join("studio-state.txt")).expect("read state dump")
}

/// Decode an RGBA image and check its size.
fn read_png(path: &Path, width: u32, height: u32) -> Vec<u8> {
    let file = File::open(path).expect("open PNG");
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().expect("read PNG header");
    let mut buf = vec![0; reader.output_buffer_size().expect("PNG buffer size fits")];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    assert_eq!((info.width, info.height), (width, height));
    assert_eq!(info.color_type, png::ColorType::Rgba);
    buf.truncate(info.buffer_size());
    buf
}

/// The number of distinct pixels in an image.
fn distinct_pixels(path: &Path, width: u32, height: u32) -> usize {
    let buf = read_png(path, width, height);
    let mut pixels: Vec<&[u8; 4]> = buf.as_chunks::<4>().0.iter().collect();
    pixels.sort_unstable();
    pixels.dedup();
    pixels.len()
}

fn check_deterministic(args: &[&str], width: u32, height: u32, expect_mode: &str) {
    let a = tempfile::tempdir().expect("create temp dir");
    let b = tempfile::tempdir().expect("create temp dir");
    let state_a = run_headless(args, a.path());
    let state_b = run_headless(args, b.path());
    assert_eq!(
        state_a, state_b,
        "state dumps differ between identical runs"
    );
    assert!(
        state_a.contains(&format!("size: {width}x{height}\n")),
        "{state_a}"
    );
    assert!(state_a.contains(expect_mode), "{state_a}");
    assert!(state_a.contains("show_ui: true\n"), "{state_a}");
    // The egui overlay must have produced geometry and uploaded the font atlas.
    let egui = state_a
        .lines()
        .find(|l| l.starts_with("egui: "))
        .expect("egui line in state dump");
    assert!(!egui.contains("shapes=0 "), "{egui}");
    assert!(!egui.ends_with("textures_set=0"), "{egui}");
    // Simulation plus UI text and panels give a frame far from uniform.
    let distinct = distinct_pixels(&a.path().join("studio.png"), width, height);
    assert!(
        distinct > 64,
        "only {distinct} distinct colors in screenshot"
    );
}

#[test]
fn photon_studio_headless_is_deterministic() {
    check_deterministic(
        &[
            "photons",
            "view",
            "--scene",
            "prism",
            "--photons",
            "20000",
            "--exposure",
            "1.239",
            "--width",
            "400",
            "--height",
            "260",
            "--frames",
            "24",
        ],
        400,
        260,
        "mode: Dispersive Prism [prism]\n",
    );
}

#[test]
fn photon_edit_debounce_uses_synthetic_clock() {
    // The first-frame exposure edit holds the interactive (lean) mode for 120 ms, which
    // is 8 synthetic frames; the remaining 16 of 24 frames then accumulate.
    let dir = tempfile::tempdir().expect("create temp dir");
    let state = run_headless(
        &[
            "photons",
            "view",
            "--scene",
            "prism",
            "--photons",
            "20000",
            "--exposure",
            "1.239",
            "--width",
            "200",
            "--height",
            "130",
            "--frames",
            "24",
        ],
        dir.path(),
    );
    assert!(state.contains("interactive_drag: false"), "{state}");
    assert!(state.contains("photon_accum_frames: 16\n"), "{state}");
}

#[test]
fn screenshot_key_saves_what_is_on_screen() {
    let dir = tempfile::tempdir().expect("create temp dir");
    std::fs::write(dir.path().join("keys.txt"), "1 key KeyH\n3 key KeyS\n").expect("write script");
    let out = Command::new(env!("CARGO_BIN_EXE_ferron"))
        .args(["--software", "view", "--width", "160", "--height", "100"])
        .args(["--frames", "4", "--input", "keys.txt", "--headless", "."])
        .current_dir(dir.path())
        .output()
        .expect("spawn ferron");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let shot = read_png(&dir.path().join("ferron-blackhole-3d-001.png"), 160, 100);
    let screen = read_png(&dir.path().join("studio.png"), 160, 100);
    assert!(shot == screen, "the screenshot differs from the screen");
}

#[test]
fn skipped_frames_keep_their_ui_textures() {
    // The black hole looks the same in every frame, so only a lost font or icon can make a
    // difference. Frame 1 sends the font atlas, and frame 3 the glyphs of another scene.
    let draw = |script: &str| {
        let dir = tempfile::tempdir().expect("create temp dir");
        std::fs::write(dir.path().join("script.txt"), script).expect("write script");
        let out = Command::new(env!("CARGO_BIN_EXE_ferron"))
            .args(["--software", "photons", "view", "--photons", "1000"])
            .args([
                "--scene",
                "solar-system",
                "--width",
                "640",
                "--height",
                "400",
            ])
            .args(["--frames", "5", "--input", "script.txt", "--headless", "."])
            .current_dir(dir.path())
            .output()
            .expect("spawn ferron");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        read_png(&dir.path().join("studio.png"), 640, 400)
    };
    let drawn = draw("3 key Digit0\n");
    let skipped = draw("1 skip\n3 key Digit0\n3 skip\n");
    assert!(drawn == skipped, "skipping frames changed the picture");
}

#[test]
fn headless_rejects_oversized_target() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let out = Command::new(env!("CARGO_BIN_EXE_ferron"))
        .args(["--software", "view", "--width", "100000", "--height", "1"])
        .args(["--frames", "1", "--headless"])
        .arg(dir.path())
        .output()
        .expect("spawn ferron");
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("texture limit"), "{stderr}");
}

#[test]
fn black_hole_studio_headless_is_deterministic() {
    check_deterministic(
        &[
            "view",
            "--width",
            "240",
            "--height",
            "160",
            "--max-steps",
            "512",
            "--frames",
            "3",
        ],
        240,
        160,
        "[blackhole-3d]\n",
    );
}
