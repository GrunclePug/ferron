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

use ferron_gpu::{GpuContext, block_on, read_rgba8_texture};
use ferron_photons::scene::PhotonScene;
use ferron_view::image::{write_atomic, write_rgba8_png};

use super::script::{Script, egui_event};
use super::{StudioApp, StudioConfig, StudioMode, UiClaims, apply_minimal_theme, ui_claims};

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
pub fn run_studio_headless(
    cfg: StudioConfig,
    frames: u32,
    input: Option<&str>,
    out_dir: &Path,
) -> Result<HeadlessOutput> {
    if frames == 0 {
        bail!("headless studio needs at least one frame");
    }
    let script = input.map(Script::parse).transpose()?.unwrap_or_default();
    let width = cfg.width.max(1);
    let height = cfg.height.max(1);
    let gpu = GpuContext::new_headless(cfg.force_fallback)?;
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
    // Report running out of memory instead of letting wgpu panic.
    let oom_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    // Only differences between clock readings matter, so any base instant gives the
    // same simulation; every later reading is base + n * FRAME_DT.
    let start = super::wall_now();
    let mut app = StudioApp::new(cfg, start);
    let egui_ctx = egui::Context::default();
    apply_minimal_theme(&egui_ctx);
    let gfx = app
        .create_gfx(gpu, egui_ctx, None, width, height, FORMAT)
        .with_context(|| format!("allocate {width}x{height} headless studio"))?;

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
    if let Some(err) = block_on(oom_scope.pop()) {
        bail!("allocate {width}x{height} headless studio: {err}");
    }
    app.gfx = Some(gfx);

    let mut stats = UiStats::default();
    let mut dump = String::new();
    for frame in 1..=frames {
        let elapsed = FRAME_DT * frame;
        let now = start + elapsed;
        app.frame_now = now;
        let mut raw_input = frame_input(width, height, elapsed);
        for input in script.inputs(frame) {
            let claims = app
                .gfx
                .as_ref()
                .map_or(UiClaims::default(), |g| ui_claims(&g.egui_ctx));
            app.handle_input(input, claims);
            let (x, y) = app.last_cursor.unwrap_or_default();
            let pointer = Pos2::new(x as f32, y as f32);
            let shift = app.modifiers.shift_key();
            raw_input.events.extend(egui_event(input, pointer, shift));
        }
        let Some(output) = app.step_frame(raw_input, 1.0, now) else {
            bail!("studio GPU state missing after initialization");
        };
        let egui::FullOutput {
            mut textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = output;
        stats.shapes = shapes.len();
        stats.textures_set += textures_delta.set.len();

        if let Some(gfx) = &mut app.gfx {
            gfx.apply_texture_uploads(&mut textures_delta);
        }
        let submits = app.encode_frame(&view, shapes, pixels_per_point)?;
        let Some(gfx) = &mut app.gfx else {
            bail!("studio GPU state missing after encoding");
        };
        gfx.gpu.queue.submit(submits);
        gfx.apply_texture_frees(&mut textures_delta);
        if frame == frames || script.dumps(frame) {
            dump.push_str(&state_dump(&app, frame, &stats));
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
    let (width, height, accum_frames) = app.gfx.as_ref().map_or((0, 0, 0), |g| {
        (g.width, g.height, g.photon_pipeline.accum_frames())
    });
    // Writing to a String cannot fail.
    let _ = writeln!(
        s,
        "ferron {} studio headless state",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(s, "frames: {frames}");
    let _ = writeln!(s, "size: {width}x{height}");
    let _ = writeln!(s, "mode: {} [{}]", app.mode.display_name(), app.mode.slug());
    let _ = writeln!(s, "show_ui: {}", app.show_ui);
    let _ = writeln!(s, "show_inspector: {}", app.show_inspector);
    if app.mode == StudioMode::BlackHole3D {
        let _ = writeln!(s, "camera: {:?}", app.camera);
        let _ = writeln!(s, "params: {:?}", app.bh_params);
        let _ = writeln!(s, "settings: {:?}", app.bh_settings);
        let _ = writeln!(s, "full_res: {}", app.bh_full_res);
    } else {
        let _ = writeln!(s, "photon_settings: {:?}", app.photon_settings);
        let _ = writeln!(s, "photon_accum_frames: {accum_frames}");
        if app.mode == StudioMode::Space {
            dump_solar(&mut s, app);
        } else {
            let _ = writeln!(s, "selection: {:?}", app.selection);
            dump_scene(&mut s, &app.photon_scene);
        }
    }
    let _ = writeln!(
        s,
        "egui: shapes={} textures_set={}",
        stats.shapes, stats.textures_set
    );
    s
}

fn dump_scene(s: &mut String, scene: &PhotonScene) {
    let _ = writeln!(s, "scene: {}", scene.id.name());
    let _ = writeln!(
        s,
        "scene_view: center={:?} half_height={:?}",
        scene.view_center, scene.view_half_height
    );
    let _ = writeln!(
        s,
        "scene_counts: emitters={} elements={} segments={} circles={}",
        scene.emitters.len(),
        scene.elements.len(),
        scene.segments.len(),
        scene.circles.len()
    );
    for em in &scene.emitters {
        let _ = writeln!(
            s,
            "emitter: {:?} {:?} pos={:?} angle={:?} spread={:?} power={:?}",
            em.kind, em.spectrum, em.pos, em.angle, em.spread, em.power
        );
    }
    for el in &scene.elements {
        let _ = writeln!(
            s,
            "element: {} pos={:?} angle={:?} size={:?} material={:?}",
            el.name,
            el.pos,
            el.angle,
            el.kind.size(),
            el.material
        );
    }
    let _ = writeln!(
        s,
        "scene_physics: spin={:?} dispersion={:?} strength={:?}",
        scene.spin, scene.dispersion_scale, scene.grin_strength
    );
}

fn dump_solar(s: &mut String, app: &StudioApp) {
    let solar = &app.solar;
    let light = &app.solar_frame.light;
    let _ = writeln!(
        s,
        "solar_view: scale={:?} focus={:?} pan_au={:?} sun={:?}",
        solar.scale, solar.focus, solar.pan_offset_au, solar.sun_class
    );
    let _ = writeln!(
        s,
        "solar_counts: emitters={} segments={} circles={}",
        light.emitters.len(),
        light.segments.len(),
        light.circles.len()
    );
    let _ = writeln!(s, "companion: {:?}", solar.companion);
    let _ = writeln!(s, "black_hole: {:?}", solar.black_hole);
    let _ = writeln!(
        s,
        "solar: time_s={:?} warp={:?} view_half_height_au={:?} paused={}",
        solar.sim_time_s, solar.time_warp, solar.view_half_height_au, app.orbit_paused
    );
}
