//! The interactive studio: one window that can show any of the simulations.
//!
//! Each simulation is a module that implements [`Simulation`]. This file owns what they
//! share: the window, the clock, the scene menu, the panels and screenshots. To add a
//! simulation, write its module and add a line to [`simulations`].

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use egui::{
    Align2, Color32, CornerRadius, Frame, Id, LayerId, Margin, RichText, Stroke, Vec2, ViewportId,
};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use ferron_denoise::dlss::{Dlss, Opening};
use ferron_gpu::{GpuContext, read_rgba8_texture};
use ferron_photons::gpu_sim::PhotonSettings;
use ferron_photons::scene::{PhotonScene, PhotonSceneId};
use ferron_space::solar::SolarSystem;
use ferron_view::image::write_rgba8_png;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

mod air;
mod black_hole;
mod bodies;
mod cleaner;
mod clear;
mod clock;
mod coupling;
mod fields;
mod follow;
mod gravity;
mod headless;
mod light;
mod light3d;
mod lighting;
mod liquids;
mod lit;
mod materials;
mod particles;
mod plasma;
mod quantum;
mod radiation;
mod sandbox;
mod script;
mod simulation;
mod space;
mod space3d;
mod stars;
mod view;
mod widgets;
mod worker;

pub use air::AirSetup;
pub use black_hole::{APART as HOLES_APART, BlackHoleView, HoleSetup, SPEED as HOLE_SPEED};
pub use bodies::{BodySetup, most_things};
pub use coupling::CouplingSetup;
pub use fields::FieldSetup;
pub use gravity::GravitySetup;
pub use headless::run_studio_headless;
pub use light3d::LightSetup;
pub use lighting::LightingSetup;
pub use liquids::{FEWEST_PARTICLES, LiquidSetup, MOST_PARTICLES};
pub use materials::{GRAINS, MaterialSetup};
pub use particles::{MAX_PARTICLES, PARTICLE_RADIUS, ParticleSetup};
pub use plasma::PlasmaSetup;
pub use quantum::QuantumSetup;
pub use radiation::RadiationSetup;
pub use sandbox::build_elements;
pub use space3d::SkySetup;
pub use stars::{MAX_STARS, StarSetup, is_many};

use air::Flows;
use black_hole::BlackHole;
use coupling::Joins;
use fields::Fields;
use gravity::Gravity;
use light3d::Light3d;
use lighting::Lighting;
use plasma::Plasmas;
use quantum::Quantum;
use radiation::Radiation;
use sandbox::Sandbox;
use simulation::{Canvas, Input, Scene, Simulation, Target};
use space::Space;
use space3d::Space3d;
use widgets::{apply_minimal_theme, chip, pill_divider, section_label, subtle_rule};

/// Error for a frame or screenshot before the GPU is set up.
const NO_GPU: &str = "the GPU isn't ready";

/// Every simulation in the studio, in menu order. The first scene is the default one.
fn simulations(setup: Setup, aspect: f64) -> Vec<Box<dyn Simulation>> {
    let mut simulations: Vec<Box<dyn Simulation>> = vec![
        Box::new(Space::new(setup.solar, setup.photon_settings, aspect)),
        Box::new(BlackHole::new(setup.black_hole)),
        Box::new(Sandbox::new(setup.photon_scene, setup.photon_settings)),
        Box::new(Light3d::new(setup.light)),
        Box::new(Lighting::new(setup.lighting)),
        Box::new(Space3d::new(setup.sky)),
    ];
    simulations.extend(black_hole::worlds(setup.holes));
    simulations.extend(particles::worlds(setup.particles));
    simulations.extend(bodies::worlds(setup.bodies));
    simulations.push(Box::new(Flows::new(setup.air)));
    simulations.extend(liquids::worlds(setup.liquids));
    simulations.extend(materials::worlds(setup.materials));
    simulations.push(Box::new(Gravity::new(setup.gravity)));
    simulations.extend(stars::worlds(setup.stars));
    simulations.push(Box::new(Fields::new(setup.fields)));
    simulations.push(Box::new(Joins::new(setup.coupling)));
    simulations.push(Box::new(Quantum::new(setup.quantum)));
    simulations.push(Box::new(Radiation::new(setup.radiation)));
    simulations.push(Box::new(Plasmas::new(setup.plasma)));
    simulations
}

/// Starting state of the simulations that have options on the command line.
pub struct Setup {
    pub black_hole: BlackHoleView,
    pub holes: HoleSetup,
    pub solar: SolarSystem,
    pub photon_scene: PhotonScene,
    /// For the solar system and the sandbox.
    pub photon_settings: PhotonSettings,
    pub light: LightSetup,
    pub sky: SkySetup,
    pub air: AirSetup,
    pub liquids: LiquidSetup,
    pub materials: MaterialSetup,
    pub particles: ParticleSetup,
    pub bodies: BodySetup,
    pub gravity: GravitySetup,
    pub stars: StarSetup,
    pub fields: FieldSetup,
    pub coupling: CouplingSetup,
    pub quantum: QuantumSetup,
    pub radiation: RadiationSetup,
    pub lighting: LightingSetup,
    pub plasma: PlasmaSetup,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            black_hole: BlackHoleView::default(),
            holes: HoleSetup::default(),
            solar: SolarSystem::new(),
            air: AirSetup::default(),
            liquids: LiquidSetup::default(),
            materials: MaterialSetup::default(),
            photon_scene: PhotonScene::preset(PhotonSceneId::Prism),
            photon_settings: PhotonSettings::default(),
            light: LightSetup::default(),
            sky: SkySetup::default(),
            particles: ParticleSetup::default(),
            bodies: BodySetup::default(),
            gravity: GravitySetup::default(),
            stars: StarSetup::default(),
            fields: FieldSetup::default(),
            coupling: CouplingSetup::default(),
            quantum: QuantumSetup::default(),
            radiation: RadiationSetup::default(),
            lighting: LightingSetup::default(),
            plasma: PlasmaSetup::default(),
        }
    }
}

/// How to open the studio.
pub struct StudioConfig {
    /// Slug of the scene to show first. The first scene in the menu when `None`.
    pub scene: Option<&'static str>,
    pub setup: Setup,
    pub width: u32,
    pub height: u32,
    /// Use the software Vulkan driver.
    pub force_fallback: bool,
    /// Use DLSS where it is there.
    pub dlss: bool,
}

/// What the UI claims for itself, so the canvas leaves it alone.
#[derive(Debug, Clone, Copy, Default)]
struct UiClaims {
    pointer: bool,
    keyboard: bool,
}

/// A scene in the menu: which simulation it belongs to, and which of its scenes it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SceneRef {
    simulation: usize,
    scene: usize,
}

/// A tab in the top bar.
#[derive(Debug)]
struct Tab {
    name: &'static str,
    /// The scene it was left on.
    last: SceneRef,
}

/// Window, swapchain surface, and winit input state of the interactive studio.
struct WindowTarget {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    egui_state: egui_winit::State,
}

/// GPU device, egui renderer and render target, for the window or a headless run.
struct StudioGfx {
    /// `None` when rendering offscreen.
    win: Option<WindowTarget>,
    /// Render target size in physical pixels (always at least 1).
    width: u32,
    height: u32,
    /// Render target format, which the pipelines are built for.
    format: wgpu::TextureFormat,
    gpu: GpuContext,
    /// If the graphics card has it and it is wanted.
    dlss: Option<Dlss>,
    egui_ctx: egui::Context,
    egui_renderer: EguiRenderer,
}

impl StudioGfx {
    /// Set up drawing to a `width` x `height` target, with the studio's theme.
    fn new(
        (gpu, dlss): (GpuContext, Option<Dlss>),
        egui_ctx: egui::Context,
        win: Option<WindowTarget>,
        (width, height): (u32, u32),
        format: wgpu::TextureFormat,
    ) -> Self {
        apply_minimal_theme(&egui_ctx);
        let egui_renderer = EguiRenderer::new(&gpu.device, format, RendererOptions::default());
        Self {
            win,
            width,
            height,
            format,
            gpu,
            dlss,
            egui_ctx,
            egui_renderer,
        }
    }

    /// Drain and upload new or changed egui textures (font atlas, images).
    ///
    /// Runs before swapchain acquisition so a skipped frame never drops an update.
    fn apply_texture_uploads(&mut self, delta: &mut egui::TexturesDelta) {
        for (id, image_deltas) in delta.set.drain() {
            for image_delta in &image_deltas {
                self.egui_renderer.update_texture(
                    &self.gpu.device,
                    &self.gpu.queue,
                    id,
                    image_delta,
                );
            }
        }
    }

    /// Drain and free egui textures released this frame, whether or not it was presented.
    fn apply_texture_frees(&mut self, delta: &mut egui::TexturesDelta) {
        for id in delta.free.drain() {
            self.egui_renderer.free_texture(&id);
        }
    }
}

/// Wall-clock read for window frame pacing, input debounce, and status toasts.
///
/// Never feeds simulation state; the headless studio uses a synthetic fixed-step clock.
#[expect(
    clippy::disallowed_methods,
    reason = "window frame pacing and input debounce need the wall clock"
)]
fn wall_now() -> Instant {
    Instant::now()
}

struct StudioApp {
    simulations: Vec<Box<dyn Simulation>>,
    current: SceneRef,
    tabs: Vec<Tab>,

    init_width: u32,
    init_height: u32,
    force_fallback: bool,
    dlss: bool,
    gfx: Option<StudioGfx>,
    show_ui: bool,
    show_inspector: bool,
    cursor: Option<(f64, f64)>,
    modifiers: ModifiersState,
    last_frame_instant: Instant,
    smoothed_fps: f32,
    smoothed_ms: f32,
    last_title_update: Instant,
    /// Clock reading of the frame being built (wall clock, or synthetic when headless).
    frame_now: Instant,
    shot_counter: u32,
    status_toast: Option<(String, Instant)>,
    error: Option<anyhow::Error>,
    /// Set by the quit key; the window closes after the current event.
    quit: bool,
    /// Whether the window hides the pointer and keeps it.
    holds_pointer: bool,
    /// Whether every run has to do the same, however long it takes.
    patient: bool,
}

impl StudioApp {
    fn new(cfg: StudioConfig, now: Instant) -> Result<Self> {
        let init_width = cfg.width.max(1);
        let init_height = cfg.height.max(1);
        let aspect = f64::from(init_width) / f64::from(init_height);
        let simulations = simulations(cfg.setup, aspect);
        let menu = menu(&simulations);
        let current = match cfg.scene {
            None => menu.first(),
            Some(slug) => menu.iter().find(|(_, scene)| scene.slug == slug),
        };
        let &(current, open) = current
            .with_context(|| format!("no scene is called {}", cfg.scene.unwrap_or_default()))?;

        let mut tabs: Vec<Tab> = Vec::new();
        for &(last, scene) in &menu {
            if tabs.iter().all(|tab| tab.name != scene.tab) {
                tabs.push(Tab {
                    name: scene.tab,
                    last,
                });
            }
        }
        let mut app = Self {
            simulations,
            current,
            tabs,
            init_width,
            init_height,
            force_fallback: cfg.force_fallback,
            dlss: cfg.dlss,
            gfx: None,
            show_ui: true,
            show_inspector: true,
            cursor: None,
            modifiers: ModifiersState::empty(),
            last_frame_instant: now,
            smoothed_fps: 60.0,
            smoothed_ms: 16.0,
            last_title_update: now,
            frame_now: now,
            shot_counter: 0,
            status_toast: None,
            error: None,
            quit: false,
            holds_pointer: false,
            patient: false,
        };
        app.remember(open.tab);
        Ok(app)
    }

    /// The simulation on the canvas.
    fn simulation(&mut self) -> &mut dyn Simulation {
        self.simulations[self.current.simulation].as_mut()
    }

    /// The scene on the canvas.
    fn scene(&self) -> &'static Scene {
        &self.simulations[self.current.simulation].scenes()[self.current.scene]
    }

    /// Show another scene. `fresh` is false when the user returns to a tab.
    fn open(&mut self, next: SceneRef, fresh: bool) {
        let canvas = self.canvas();
        self.current = next;
        self.remember(self.scene().tab);
        self.simulation().open(next.scene, fresh, &canvas);
    }

    /// Come back to the current scene when the user returns to `tab`.
    fn remember(&mut self, tab: &str) {
        if let Some(tab) = self.tabs.iter_mut().find(|t| t.name == tab) {
            tab.last = self.current;
        }
    }

    fn canvas(&self) -> Canvas {
        let (width, height) = self
            .gfx
            .as_ref()
            .map_or((self.init_width, self.init_height), |g| (g.width, g.height));
        Canvas {
            width,
            height,
            cursor: self.cursor,
            shift: self.modifiers.shift_key(),
            now: self.clock_now(),
        }
    }

    /// Current clock reading: the wall clock for the window, the frame's synthetic
    /// fixed-step clock when rendering headless (keeps headless runs deterministic).
    fn clock_now(&self) -> Instant {
        if self.gfx.as_ref().is_some_and(|g| g.win.is_none()) {
            self.frame_now
        } else {
            wall_now()
        }
    }

    /// Save the simulation, without the UI, as a PNG in the current directory.
    fn save_screenshot(&mut self) {
        self.shot_counter += 1;
        let path = PathBuf::from(format!(
            "ferron-{}-{:03}.png",
            self.scene().slug,
            self.shot_counter
        ));
        let msg = match self.write_screenshot(&path) {
            Ok(()) => {
                let msg = format!("Saved {}", path.display());
                log::info!("{msg}");
                msg
            }
            Err(err) => {
                let msg = format!("Screenshot failed: {err:#}");
                log::error!("{msg}");
                msg
            }
        };
        self.status_toast = Some((msg, self.clock_now()));
    }

    fn write_screenshot(&mut self, path: &Path) -> Result<()> {
        let canvas = self.canvas();
        let gfx = self.gfx.as_ref().context(NO_GPU)?;
        let w = gfx.width;
        let h = gfx.height;
        let tex = gfx.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("studio-shot-tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: gfx.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = gfx
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("studio-shot-enc"),
            });
        self.simulations[self.current.simulation].redraw(
            Target {
                gpu: &gfx.gpu,
                dlss: gfx.dlss.as_ref(),
                encoder: &mut enc,
                view: &view,
                format: gfx.format,
                patient: self.patient,
            },
            &canvas,
        )?;
        gfx.gpu.queue.submit(Some(enc.finish()));
        let rgba = read_rgba8_texture(&gfx.gpu, &tex, w, h).context("read back frame")?;
        write_rgba8_png(path, w, h, &rgba).with_context(|| format!("write {}", path.display()))
    }

    /// Give an input to the UI, the studio or the simulation, in that order.
    fn handle_input(&mut self, input: Input, ui: UiClaims) {
        let canvas = self.canvas();
        if self.simulation().holds_pointer() && !matches!(input, Input::Modifiers(_)) {
            match input {
                Input::Key(KeyCode::KeyH) => self.show_ui = !self.show_ui,
                Input::Key(KeyCode::KeyP) => self.save_screenshot(),
                _ => self.simulation().input(input, &canvas),
            }
            return;
        }
        match input {
            Input::Modifiers(modifiers) => {
                self.modifiers = modifiers;
                return;
            }
            Input::Cursor(x, y) => self.cursor = Some((x, y)),
            // A release always gets through, so a drag can end over a panel.
            Input::Button { pressed, .. } => {
                if pressed && ui.pointer {
                    return;
                }
            }
            Input::Scroll(_) => {
                if ui.pointer {
                    return;
                }
            }
            Input::Key(code) => {
                if ui.keyboard || self.handle_key(code) {
                    return;
                }
            }
            // Those always get through as well.
            Input::KeyUp(_) | Input::Turn(..) | Input::Away => {}
        }
        self.simulation().input(input, &canvas);
    }

    /// Handle the keys that work everywhere. Returns whether `code` is one of them.
    fn handle_key(&mut self, code: KeyCode) -> bool {
        match code {
            KeyCode::Escape => self.quit = true,
            KeyCode::KeyH | KeyCode::Tab => self.show_ui = !self.show_ui,
            KeyCode::KeyS => self.save_screenshot(),
            KeyCode::KeyR => {
                let canvas = self.canvas();
                self.simulation().reset(&canvas);
            }
            _ => {
                let menu = menu(&self.simulations);
                let Some((next, _)) = menu.iter().find(|(_, s)| s.keys.contains(&code)) else {
                    return false;
                };
                self.open(*next, true);
            }
        }
        true
    }

    /// Hints, and what was just saved, in the bottom left corner. In one line, or in a small box.
    fn show_hints(&self, ctx: &egui::Context, hint: &'static str, in_line: bool) {
        let hint_frame = Frame::new()
            .fill(Color32::from_rgba_unmultiplied(11, 13, 18, 220))
            .stroke(Stroke::new(
                1.0,
                Color32::from_rgba_unmultiplied(255, 255, 255, 16),
            ))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(10, 5));
        egui::Area::new(Id::unique("ferron_hint"))
            .anchor(Align2::LEFT_BOTTOM, Vec2::new(14.0, -12.0))
            .interactable(false)
            .fade_in(false)
            .show(ctx, |ui| {
                hint_frame.show(ui, |ui| {
                    if let Some((msg, t)) = &self.status_toast
                        && self.frame_now.saturating_duration_since(*t) < Duration::from_secs(3)
                    {
                        ui.label(
                            RichText::new(msg)
                                .size(11.0)
                                .color(Color32::from_rgb(138, 198, 255)),
                        );
                    }
                    let hint = RichText::new(hint)
                        .size(10.5)
                        .color(Color32::from_rgba_unmultiplied(186, 198, 216, 190));
                    if in_line {
                        ui.add(egui::Label::new(hint).extend());
                    } else {
                        ui.label(hint);
                    }
                });
            });
    }

    /// Lay out the panels and the current simulation's controls.
    fn build_ui(&mut self, ui: &mut egui::Ui, canvas: &Canvas) -> UiActions {
        let mut actions = UiActions::default();
        let ctx = ui.ctx().clone();

        if !self.show_ui {
            return actions;
        }
        let menu = menu(&self.simulations);
        let scene = self.scene();
        let simulation = self.simulations[self.current.simulation].as_mut();
        let (scenes, parts) = (simulation.scenes(), simulation.parts());
        let part = |scene: usize| part_of(scenes, parts, scene);

        // 1. Handles and labels on the canvas.
        simulation.paint(&ctx.layer_painter(LayerId::background()), canvas);
        if simulation.holds_pointer() {
            // Nothing else can be clicked.
            let hint = simulation.hint();
            self.show_hints(&ctx, hint, true);
            return actions;
        }

        let glass_frame = Frame::new()
            .fill(Color32::from_rgba_unmultiplied(11, 13, 18, 238))
            .stroke(Stroke::new(
                1.0,
                Color32::from_rgba_unmultiplied(255, 255, 255, 22),
            ))
            .corner_radius(CornerRadius::same(11))
            .inner_margin(Margin::symmetric(10, 6));

        // 2. Top bar: tabs, frame rate and the inspector toggle. In a narrow window, the tabs are in a menu.
        let is_wide = canvas.width as f32 / ctx.pixels_per_point() >= 1000.0;
        egui::Area::new(Id::unique("ferron_top_bar"))
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 12.0))
            .fade_in(false)
            .show(&ctx, |ui| {
                glass_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label(
                            RichText::new("ferron")
                                .strong()
                                .size(12.5)
                                .color(Color32::from_rgb(236, 241, 249)),
                        );
                        pill_divider(ui);

                        let mut tabs = |ui: &mut egui::Ui| {
                            for tab in &self.tabs {
                                let active = tab.name == scene.tab;
                                if chip(ui, tab.name, active) && !active {
                                    actions.open = Some((tab.last, false));
                                }
                            }
                        };
                        if is_wide {
                            tabs(ui);
                            pill_divider(ui);
                            ui.label(
                                RichText::new(format!(
                                    "{:.0} fps · {:.1} ms",
                                    self.smoothed_fps, self.smoothed_ms
                                ))
                                .monospace()
                                .size(10.5)
                                .color(Color32::from_rgb(138, 150, 170)),
                            );
                        } else {
                            ui.menu_button(RichText::new(scene.tab).size(11.0), |ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                tabs(ui);
                            });
                        }
                        pill_divider(ui);
                        let toggle_lbl = if self.show_inspector {
                            "Hide"
                        } else {
                            "Controls"
                        };
                        if chip(ui, toggle_lbl, self.show_inspector) {
                            self.show_inspector = !self.show_inspector;
                        }
                    });
                });
            });

        // 3. Collapsible right floating inspector.
        if self.show_inspector {
            let panel_frame = Frame::new()
                .fill(Color32::from_rgba_unmultiplied(11, 13, 18, 238))
                .stroke(Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(255, 255, 255, 22),
                ))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::symmetric(14, 12));

            let max_panel_h = (canvas.height as f32 / ctx.pixels_per_point() - 96.0).max(260.0);

            egui::Area::new(Id::unique("ferron_inspector"))
                .anchor(Align2::RIGHT_TOP, Vec2::new(-14.0, 56.0))
                .fade_in(false)
                .show(&ctx, |ui| {
                    panel_frame.show(ui, |ui| {
                        ui.set_width(268.0);
                        egui::ScrollArea::vertical()
                            .max_height(max_panel_h)
                            .min_scrolled_height(max_panel_h)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 7.0;

                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(scene.title)
                                            .strong()
                                            .size(14.0)
                                            .color(Color32::from_rgb(240, 245, 252)),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                RichText::new(scene.badge)
                                                    .size(9.5)
                                                    .color(Color32::from_rgb(120, 176, 255)),
                                            );
                                        },
                                    );
                                });

                                if !parts.is_empty() {
                                    section_label(ui, "ABOUT");
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                                        ui.spacing_mut().button_padding = Vec2::new(5.5, 2.5);
                                        for (at, &(name, first)) in parts.iter().enumerate() {
                                            let active = Some(at) == part(self.current.scene);
                                            if chip(ui, name, active)
                                                && !active
                                                && let Some(&(first, _)) =
                                                    menu.iter().find(|(_, s)| s.slug == first)
                                            {
                                                actions.open = Some((first, true));
                                            }
                                        }
                                    });
                                }
                                section_label(ui, "PRESETS");
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                                    ui.spacing_mut().button_padding = Vec2::new(5.5, 2.5);
                                    for &(at, entry) in &menu {
                                        let active = at == self.current;
                                        if entry.tab == scene.tab
                                            && (parts.is_empty()
                                                || part(at.scene) == part(self.current.scene))
                                            && chip(ui, entry.label, active)
                                            && !active
                                        {
                                            actions.open = Some((at, true));
                                        }
                                    }
                                });
                                subtle_rule(ui);

                                simulation.controls(ui, canvas);

                                subtle_rule(ui);
                                ui.horizontal(|ui| {
                                    if ui.button("Reset").clicked() {
                                        actions.reset = true;
                                    }
                                    if ui.button("Save PNG").clicked() {
                                        actions.save_png = true;
                                    }
                                });
                            });
                    });
                });
        }

        // 4. Hints.
        let hint = simulation.hint();
        self.show_hints(&ctx, hint, false);
        actions
    }

    /// Advance clocks, run the egui UI pass, and apply its actions for one frame.
    ///
    /// `now` is the frame's clock reading: the wall clock in the window, a synthetic
    /// fixed-step clock in headless mode.
    fn step_frame(&mut self, raw_input: egui::RawInput, now: Instant) -> Result<egui::FullOutput> {
        let ctx = self.gfx.as_ref().context(NO_GPU)?.egui_ctx.clone();

        let dt_sec = now
            .saturating_duration_since(self.last_frame_instant)
            .as_secs_f32()
            .clamp(0.0, 0.1);
        let dt_ms = dt_sec * 1000.0;
        self.last_frame_instant = now;
        self.frame_now = now;
        if dt_ms > 0.05 && dt_ms < 2000.0 {
            self.smoothed_ms = self.smoothed_ms * 0.90 + dt_ms * 0.10;
            self.smoothed_fps = 1000.0 / self.smoothed_ms.max(0.1);
        }

        let canvas = Canvas {
            now,
            ..self.canvas()
        };
        self.simulation().step(dt_sec, &canvas);

        let mut actions = UiActions::default();
        let full_output = ctx.run_ui(raw_input, |ui| {
            actions = self.build_ui(ui, &canvas);
        });

        if let Some((next, fresh)) = actions.open {
            self.open(next, fresh);
        }
        if actions.reset {
            self.simulation().reset(&canvas);
        }
        if actions.save_png {
            self.save_screenshot();
        }
        Ok(full_output)
    }

    /// Draw the open simulation and the UI over it into `view`.
    ///
    /// The UI textures of this frame must already be uploaded.
    fn draw_frame(
        &mut self,
        view: &wgpu::TextureView,
        shapes: Vec<egui::epaint::ClippedShape>,
        pixels_per_point: f32,
    ) -> Result<()> {
        let canvas = Canvas {
            now: self.frame_now,
            ..self.canvas()
        };
        let gfx = self.gfx.as_mut().context(NO_GPU)?;
        let mut enc = gfx
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("studio-frame-enc"),
            });

        self.simulations[self.current.simulation].draw(
            Target {
                gpu: &gfx.gpu,
                dlss: gfx.dlss.as_ref(),
                encoder: &mut enc,
                view,
                format: gfx.format,
                patient: self.patient,
            },
            &canvas,
        )?;

        let screen_desc = ScreenDescriptor {
            size_in_pixels: [gfx.width, gfx.height],
            pixels_per_point,
        };
        let paint_jobs = gfx.egui_ctx.tessellate(shapes, pixels_per_point);
        let mut submits = gfx.egui_renderer.update_buffers(
            &gfx.gpu.device,
            &gfx.gpu.queue,
            &mut enc,
            &paint_jobs,
            &screen_desc,
        );
        {
            let mut rpass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("studio-egui-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            gfx.egui_renderer
                .render(&mut rpass, &paint_jobs, &screen_desc);
        }
        submits.push(enc.finish());
        gfx.gpu.queue.submit(submits);
        Ok(())
    }

    /// Run one frame: input, simulation, UI and drawing.
    ///
    /// `acquire` returns the texture to draw to, with something to hand back to the caller
    /// after drawing. It returns `None` when there is nothing to draw to, as with a hidden or
    /// just resized window. The frame then counts as skipped, but its UI textures still
    /// reach the GPU, because egui sends each one only once.
    fn run_frame<T>(
        &mut self,
        raw_input: egui::RawInput,
        now: Instant,
        acquire: impl FnOnce(&mut StudioGfx) -> Option<(wgpu::TextureView, T)>,
    ) -> Result<FrameOutput<T>> {
        let egui::FullOutput {
            platform_output,
            mut textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = self.step_frame(raw_input, now)?;
        let shape_count = shapes.len();
        let textures_set = textures_delta.set.len();

        let gfx = self.gfx.as_mut().context(NO_GPU)?;
        gfx.apply_texture_uploads(&mut textures_delta);
        let drawn = match acquire(gfx) {
            Some((view, drawn)) => self
                .draw_frame(&view, shapes, pixels_per_point)
                .map(|()| Some(drawn)),
            None => Ok(None),
        };
        // Also after an error, which egui would otherwise hide behind a panic.
        let gfx = self.gfx.as_mut().context(NO_GPU)?;
        gfx.apply_texture_frees(&mut textures_delta);
        Ok(FrameOutput {
            drawn: drawn?,
            platform_output,
            shapes: shape_count,
            textures_set,
        })
    }

    /// Hide and keep the pointer if the simulation wants that, and let it go if it doesn't any more.
    fn hold_pointer(&mut self) {
        let wanted = self.simulation().holds_pointer();
        if wanted == self.holds_pointer {
            return;
        }
        let Some(win) = self.gfx.as_ref().and_then(|g| g.win.as_ref()) else {
            return;
        };
        self.holds_pointer = wanted;
        let grab = |mode| win.window.set_cursor_grab(mode);
        let done = if wanted {
            // X11 can only keep it in the window.
            grab(CursorGrabMode::Locked).or_else(|_| grab(CursorGrabMode::Confined))
        } else {
            grab(CursorGrabMode::None)
        };
        if let Err(err) = done {
            log::warn!("can't hold the pointer: {err}");
        }
        win.window.set_cursor_visible(!wanted);
    }

    /// Run one frame in the window and present it.
    fn render_frame(&mut self) -> Result<()> {
        let now = wall_now();
        self.hold_pointer();
        let Some(win) = self.gfx.as_mut().and_then(|g| g.win.as_mut()) else {
            return Ok(());
        };
        let raw_input = win.egui_state.take_egui_input(&win.window);

        let output = self.run_frame(raw_input, now, |gfx| {
            let win = gfx.win.as_ref()?;
            let frame = match win.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(frame)
                | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                    win.surface.configure(&gfx.gpu.device, &win.surface_config);
                    return None;
                }
                wgpu::CurrentSurfaceTexture::Timeout
                | wgpu::CurrentSurfaceTexture::Occluded
                | wgpu::CurrentSurfaceTexture::Validation => return None,
            };
            let view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            Some((view, frame))
        })?;

        let title = self.scene().title;
        let gfx = self.gfx.as_mut().context(NO_GPU)?;
        let Some(win) = &mut gfx.win else {
            return Ok(());
        };
        win.egui_state
            .handle_platform_output(&win.window, output.platform_output);
        let Some(frame) = output.drawn else {
            return Ok(());
        };
        gfx.gpu.queue.present(frame);

        if now.saturating_duration_since(self.last_title_update) >= Duration::from_millis(400) {
            win.window
                .set_title(&format!("ferron · {title} · {:.0} fps", self.smoothed_fps));
            self.last_title_update = now;
        }
        Ok(())
    }
}

/// What came out of one frame.
struct FrameOutput<T> {
    /// What came with the texture, or `None` if the frame was skipped.
    drawn: Option<T>,
    platform_output: egui::PlatformOutput,
    /// Number of UI shapes.
    shapes: usize,
    /// Number of UI textures that were new or changed.
    textures_set: usize,
}

/// Every scene in the menu, in order.
fn menu(simulations: &[Box<dyn Simulation>]) -> Vec<(SceneRef, &'static Scene)> {
    simulations
        .iter()
        .enumerate()
        .flat_map(|(simulation, s)| {
            let scenes = s.scenes().iter().enumerate();
            scenes.map(move |(scene, entry)| (SceneRef { simulation, scene }, entry))
        })
        .collect()
}

/// The part of the menu that `scenes[scene]` is in.
fn part_of(scenes: &[Scene], parts: &[(&str, &str)], scene: usize) -> Option<usize> {
    scenes[..=scene]
        .iter()
        .rev()
        .find_map(|s| parts.iter().position(|(_, first)| *first == s.slug))
}

/// What the user clicked in the studio's own panels.
#[derive(Default)]
struct UiActions {
    /// Scene to open, and whether to start it afresh.
    open: Option<(SceneRef, bool)>,
    reset: bool,
    save_png: bool,
}

impl ApplicationHandler for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let init_res = (|| -> Result<StudioGfx> {
            let attrs = Window::default_attributes()
                .with_title("ferron")
                .with_inner_size(LogicalSize::new(self.init_width, self.init_height));
            let window = Arc::new(
                event_loop
                    .create_window(attrs)
                    .context("create studio window")?,
            );

            let display = event_loop.owned_display_handle();
            let mut inst_desc =
                wgpu::InstanceDescriptor::new_with_display_handle(Box::new(display));
            inst_desc.backends = wgpu::Backends::VULKAN;
            let surface_on = |instance: &wgpu::Instance| {
                instance
                    .create_surface(Arc::clone(&window))
                    .context("create wgpu surface")
            };
            let (surface, gpu, dlss) = if self.dlss && !self.force_fallback {
                let opening = Opening::new(inst_desc);
                let surface = surface_on(opening.instance())?;
                let (gpu, dlss) = opening.open(Some(&surface))?;
                (surface, gpu, dlss)
            } else {
                let instance = wgpu::Instance::new(inst_desc);
                let surface = surface_on(&instance)?;
                let gpu = GpuContext::new_for_surface(instance, &surface, self.force_fallback)?;
                (surface, gpu, None)
            };

            let size = window.inner_size();
            let w = size.width.max(1);
            let h = size.height.max(1);
            let caps = surface.get_capabilities(&gpu.adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(wgpu::TextureFormat::is_srgb)
                .unwrap_or(caps.formats[0]);
            let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
                wgpu::PresentMode::Mailbox
            } else {
                wgpu::PresentMode::Fifo
            };
            let surface_config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width: w,
                height: h,
                present_mode,
                desired_maximum_frame_latency: 1,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
            };
            surface.configure(&gpu.device, &surface_config);

            let egui_ctx = egui::Context::default();
            let egui_state = egui_winit::State::new(
                egui_ctx.clone(),
                ViewportId::ROOT,
                event_loop,
                Some(window.scale_factor() as f32),
                None,
                None,
            );
            let win = WindowTarget {
                window,
                surface,
                surface_config,
                egui_state,
            };
            Ok(StudioGfx::new(
                (gpu, dlss),
                egui_ctx,
                Some(win),
                (w, h),
                format,
            ))
        })();

        match init_res {
            Ok(gfx) => self.gfx = Some(gfx),
            Err(err) => {
                self.error = Some(err);
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let mut ui = UiClaims::default();
        // The panels don't get what is for the simulation alone.
        let is_input = matches!(
            event,
            WindowEvent::MouseInput { .. }
                | WindowEvent::MouseWheel { .. }
                | WindowEvent::CursorMoved { .. }
                | WindowEvent::KeyboardInput { .. }
        );
        if !(is_input && self.simulation().holds_pointer())
            && let Some(gfx) = &mut self.gfx
            && let Some(win) = &mut gfx.win
        {
            let resp = win.egui_state.on_window_event(&win.window, &event);
            ui = ui_claims(&gfx.egui_ctx);
            ui.pointer |= resp.consumed;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::ModifiersChanged(m) => {
                self.handle_input(Input::Modifiers(m.state()), ui);
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gfx) = &mut self.gfx
                    && let Some(win) = &mut gfx.win
                    && new_size.width > 0
                    && new_size.height > 0
                {
                    gfx.width = new_size.width;
                    gfx.height = new_size.height;
                    win.surface_config.width = new_size.width;
                    win.surface_config.height = new_size.height;
                    win.surface.configure(&gfx.gpu.device, &win.surface_config);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                self.handle_input(Input::Button { button, pressed }, ui);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.handle_input(Input::Cursor(position.x, position.y), ui);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 40.0) as f32,
                };
                self.handle_input(Input::Scroll(lines), ui);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let input = match event.state {
                        ElementState::Pressed => Input::Key(code),
                        ElementState::Released => Input::KeyUp(code),
                    };
                    self.handle_input(input, ui);
                }
            }
            WindowEvent::Focused(false) => self.handle_input(Input::Away, ui),
            WindowEvent::RedrawRequested => {
                if let Err(err) = self.render_frame() {
                    self.error = Some(err);
                }
            }
            _ => {}
        }
        if self.quit || self.error.is_some() {
            event_loop.exit();
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (x, y) } = event
            && self.holds_pointer
        {
            self.handle_input(Input::Turn(x, y), UiClaims::default());
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        event_loop.set_control_flow(ControlFlow::Poll);
        if let Some(win) = self.gfx.as_ref().and_then(|g| g.win.as_ref()) {
            win.window.request_redraw();
        }
    }
}

/// Whether the pointer is over the UI and whether a text field has the keyboard.
fn ui_claims(ctx: &egui::Context) -> UiClaims {
    UiClaims {
        pointer: ctx.egui_wants_pointer_input() || ctx.is_pointer_over_egui(),
        keyboard: ctx.egui_wants_keyboard_input(),
    }
}

/// Open the studio window and run until it is closed.
pub fn run_studio(cfg: StudioConfig) -> Result<()> {
    let event_loop = EventLoop::new().context("create winit event loop")?;
    let mut app = StudioApp::new(cfg, wall_now())?;
    event_loop
        .run_app(&mut app)
        .context("run winit event loop")?;
    if let Some(err) = app.error {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every part of a menu starts with a scene that exists, and no scene is without a part.
    #[test]
    fn parts_of_menus_cover_all_scenes() {
        for simulation in simulations(Setup::default(), 1.6) {
            let (scenes, parts) = (simulation.scenes(), simulation.parts());
            let firsts = parts.iter().map(|(name, first)| {
                let at = scenes.iter().position(|s| s.slug == *first);
                at.unwrap_or_else(|| panic!("{name} starts with {first}, which isn't a scene"))
            });
            let firsts: Vec<usize> = firsts.collect();
            assert!(firsts.is_sorted(), "{parts:?} are out of order");
            assert!(
                firsts.first().is_none_or(|first| *first == 0),
                "{parts:?} leave out the first scene"
            );
        }
    }
}
