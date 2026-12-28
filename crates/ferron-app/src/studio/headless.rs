//! Offscreen Studio rendering for verification without a window.
//!
//! Steps the same frame path as the interactive Studio (egui UI pass, simulation, egui
//! overlay) into an offscreen texture on a synthetic fixed-step clock, then writes a PNG
//! screenshot and a deterministic text state dump. Two runs with the same arguments on
//! the same adapter produce byte-identical state dumps.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use egui::{Pos2, Rect, Vec2};

use ferron_denoise::dlss::Opening;
use ferron_gpu::{GpuContext, block_on, read_rgba8_texture};
use ferron_view::image::{write_atomic, write_rgba8_png};

use super::script::{Script, egui_event};
use super::{StudioApp, StudioConfig, StudioGfx, UiClaims, ui_claims};

/// Synthetic frame step of the headless clock (60 Hz).
const FRAME_DT: Duration = Duration::from_nanos(16_666_667);

/// Offscreen target format: the one most windows get.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

/// Files written by [`run_studio_headless`].
#[derive(Debug)]
pub struct HeadlessOutput {
    /// Screenshot of the final frame, simulation and UI overlay included.
    pub png: PathBuf,
    /// Deterministic text dump of the Studio state after the final frame.
    pub state: PathBuf,
}

/// Egui geometry of the last frame, recorded for the state dump.
#[derive(Debug, Default)]
struct UiStats {
    shapes: usize,
    textures_set: usize,
}

/// Render `frames` Studio frames offscreen and write `studio.png` and `studio-state.txt`
/// into `out_dir`.
///
/// Uses a headless GPU context (lavapipe when `cfg.force_fallback` is set) at
/// `cfg.width` x `cfg.height` physical pixels and a pixels-per-point of 1. `input` is an
/// optional script of keys and pointer actions, described in [`script`](super::script).
///
/// If it is `timed`, the studio hurries as it does in a window, so that no two runs are the same, and
/// prints how long its frames take.
pub fn run_studio_headless(
    cfg: StudioConfig,
    frames: u32,
    input: Option<&str>,
    timed: bool,
    out_dir: &Path,
) -> Result<HeadlessOutput> {
    if frames == 0 {
        bail!("headless studio needs at least one frame");
    }
    let script = input.map(Script::parse).transpose()?.unwrap_or_default();
    let width = cfg.width.max(1);
    let height = cfg.height.max(1);
    let (gpu, dlss) = if cfg.dlss && !cfg.force_fallback {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        Opening::new(descriptor).open(None)?
    } else {
        (GpuContext::new_headless(cfg.force_fallback)?, None)
    };
    log::info!(
        "headless studio on {} ({:?}, {})",
        gpu.adapter_info.name,
        gpu.adapter_info.device_type,
        gpu.adapter_info.driver_info
    );
    let max_side = gpu.device.limits().max_texture_dimension_2d;
    if width > max_side || height > max_side {
        bail!("headless size {width}x{height} exceeds the adapter's {max_side} px texture limit");
    }
    // Report running out of memory instead of letting wgpu panic. Simulations allocate in
    // their first frame.
    let mut oom_scope = Some(gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory));

    // Only differences between clock readings matter, so any base instant gives the
    // same simulation; every later reading is base + n * FRAME_DT.
    let start = super::wall_now();
    let mut app = StudioApp::new(cfg, start)?;
    let mut times = vec![];
    let mut own = vec![];
    let mut steps = Vec::<(&str, Vec<Duration>)>::new();
    if timed {
        app.simulation().hold_size();
    }
    let gfx = StudioGfx::new(
        (gpu, dlss),
        egui::Context::default(),
        None,
        (width, height),
        FORMAT,
    );

    let target = gfx.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("studio-headless-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    app.gfx = Some(gfx);

    let mut stats = UiStats::default();
    let mut dump = String::new();
    for frame in 1..=frames {
        let elapsed = FRAME_DT * frame;
        let now = start + elapsed;
        app.frame_now = now;
        // Nobody wants to know how long it takes to do nothing until a scene is made.
        app.patient = !timed || frame <= frames / 2;
        let mut raw_input = frame_input(width, height, elapsed);
        for input in script.inputs(frame) {
            let claims = app
                .gfx
                .as_ref()
                .map_or(UiClaims::default(), |g| ui_claims(&g.egui_ctx));
            app.handle_input(input, claims);
            let (x, y) = app.cursor.unwrap_or_default();
            let pointer = Pos2::new(x as f32, y as f32);
            let shift = app.modifiers.shift_key();
            if !app.simulation().holds_pointer() {
                raw_input.events.extend(egui_event(input, pointer, shift));
            }
        }
        let before = super::wall_now();
        let output = app
            .run_frame(raw_input, now, |_| {
                (!script.skips(frame)).then(|| (view.clone(), ()))
            })
            .with_context(|| format!("draw the {width}x{height} headless studio"))?;
        stats.shapes = output.shapes;
        stats.textures_set += output.textures_set;
        if output.drawn.is_some()
            && let Some(scope) = oom_scope.take()
            && let Some(err) = block_on(scope.pop())
        {
            bail!("allocate {width}x{height} headless studio: {err}");
        }
        if let Some(gfx) = &app.gfx {
            let here = super::wall_now().duration_since(before);
            // Or many pictures would pile up, for a wait that has to end in time.
            gfx.gpu.wait_idle()?;
            if timed {
                times.push(super::wall_now().duration_since(before));
                own.push(here);
                for (i, (name, time)) in app.simulation().steps().iter().enumerate() {
                    if steps.len() == i {
                        steps.push((name, vec![]));
                    }
                    steps[i].1.push(Duration::from_secs_f64(time / 1e3));
                }
            }
        }
        if frame == frames || script.dumps(frame) {
            dump.push_str(&state_dump(&app, frame, &stats));
        }
    }

    if timed {
        print_times("each", &mut times);
        print_times("the processor's part of that", &mut own);
        for (name, times) in &mut steps {
            print_times(&format!("the graphics card for \"{name}\""), times);
        }
    }

    let Some(gfx) = &app.gfx else {
        bail!("studio GPU state missing before readback");
    };
    let rgba = read_rgba8_texture(&gfx.gpu, &target, width, height)
        .context("read back headless studio frame")?;

    let png = out_dir.join("studio.png");
    let state = out_dir.join("studio-state.txt");
    write_rgba8_png(&png, width, height, &rgba)
        .with_context(|| format!("write {}", png.display()))?;
    write_atomic(&state, dump.as_bytes()).with_context(|| format!("write {}", state.display()))?;
    Ok(HeadlessOutput { png, state })
}

/// Print how long the last half of the frames took. The first ones set everything up.
fn print_times(what: &str, times: &mut [Duration]) {
    let first = times.len() / 2;
    let times = &mut times[first..];
    times.sort_unstable();
    let at = |part: usize| times[(times.len() * part / 100).min(times.len() - 1)];
    let [half, most] = [50, 95].map(|part| at(part).as_secs_f64() * 1e3);
    let count = times.len();
    println!("{count} frames, {what}: median {half:.2} ms, 95 in 100 below {most:.2} ms");
}

/// Egui input for one headless frame: full-target screen rect, no events yet.
fn frame_input(width: u32, height: u32, elapsed: Duration) -> egui::RawInput {
    let mut input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(width as f32, height as f32),
        )),
        time: Some(elapsed.as_secs_f64()),
        predicted_dt: FRAME_DT.as_secs_f32(),
        focused: true,
        ..Default::default()
    };
    input
        .viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .native_pixels_per_point = Some(1.0);
    input
}

/// Deterministic text dump of the Studio state; adapter and driver names stay out so the
/// dump does not depend on the host.
fn state_dump(app: &StudioApp, frames: u32, stats: &UiStats) -> String {
    let mut s = String::new();
    let (width, height) = app.gfx.as_ref().map_or((0, 0), |g| (g.width, g.height));
    let scene = app.scene();
    // Writing to a String cannot fail.
    let _ = writeln!(
        s,
        "ferron {} studio headless state",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(s, "frames: {frames}");
    let _ = writeln!(s, "size: {width}x{height}");
    let _ = writeln!(s, "mode: {} [{}]", scene.title, scene.slug);
    let _ = writeln!(s, "show_ui: {}", app.show_ui);
    let _ = writeln!(s, "show_inspector: {}", app.show_inspector);
    app.simulations[app.current.simulation].dump(&mut s);
    let _ = writeln!(
        s,
        "egui: shapes={} textures_set={}",
        stats.shapes, stats.textures_set
    );
    s
}
