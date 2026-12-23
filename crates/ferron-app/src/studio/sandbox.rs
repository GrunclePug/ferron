//! Flat scenes to shine light through: lenses, prisms, mirrors, bent space.

use std::fmt::Write as _;

use anyhow::Result;
use egui::{Color32, Painter, RichText, Stroke, Vec2};
use ferron_photons::gpu_sim::PhotonSettings;
use ferron_photons::scene::{
    ElementKind, EmitterKind, EmitterSpectrum, GlassMaterial, PhotonScene, PhotonSceneId,
    SceneCategory,
};
use ferron_space::planets;
use ferron_view::spectrum::cie_1931_xyz;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::light::{FlatView, Light};
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::widgets::{card_frame, checkbox, chip, labeled_slider, section_label, subtle_rule};

/// In the order of [`PhotonSceneId::ALL`].
static SCENES: [Scene; PhotonSceneId::ALL.len()] = [
    scene(PhotonSceneId::Prism, "Prism", &[KeyCode::Digit1]),
    scene(PhotonSceneId::Cardioid, "Cavity", &[KeyCode::Digit2]),
    scene(PhotonSceneId::Lens, "Lens", &[KeyCode::Digit3]),
    scene(PhotonSceneId::Sandbox, "Multi-Lab", &[KeyCode::Digit5]),
    scene(PhotonSceneId::GrinLuneburg, "Luneburg", &[KeyCode::Digit6]),
    scene(
        PhotonSceneId::GrinBlackHole,
        "Optical BH",
        &[KeyCode::Digit7],
    ),
    scene(PhotonSceneId::GrinMirage, "Mirage", &[KeyCode::Digit8]),
    scene(PhotonSceneId::KerrBeam, "Kerr Beam", &[KeyCode::Digit9]),
    scene(PhotonSceneId::KerrPulsar, "Kerr Pulsar", &[]),
];

const fn scene(id: PhotonSceneId, label: &'static str, keys: &'static [KeyCode]) -> Scene {
    let (tab, badge) = match (id, id.category()) {
        (PhotonSceneId::Sandbox, _) => ("Sandbox", "PLAYGROUND"),
        (_, SceneCategory::Optics) => ("Sandbox", "OPTICAL BENCH"),
        (_, SceneCategory::Grin) => ("Sandbox", "GRIN OPTICS"),
        (_, SceneCategory::Relativity) => ("Space", "2D RELATIVITY"),
    };
    Scene {
        slug: id.name(),
        tab,
        label,
        title: id.display_name(),
        badge,
        keys,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Selection {
    Emitter(usize),
    Element(usize),
}

#[derive(Debug, Clone, Copy)]
enum Drag {
    MoveEmitter { idx: usize },
    AimEmitter { idx: usize },
    MoveElement { idx: usize, offset: [f32; 2] },
    TurnElement { idx: usize },
}

/// What the controls changed in one frame.
#[derive(Debug, Default)]
struct Edit {
    /// The light looks different now.
    light: bool,
    /// Surfaces have to be built again.
    surfaces: bool,
}

pub struct Sandbox {
    scene: PhotonScene,
    light: Light,
    selection: Selection,
    drag: Option<Drag>,
}

impl Sandbox {
    pub fn new(mut scene: PhotonScene, settings: PhotonSettings) -> Self {
        build_elements(&mut scene);
        Self {
            scene,
            light: Light::new(settings),
            selection: Selection::Emitter(0),
            drag: None,
        }
    }

    fn view(&self) -> FlatView {
        FlatView {
            center: self.scene.view_center,
            half_height: self.scene.view_half_height,
        }
    }

    /// The selected emitter, or the first one while something else is selected.
    fn active_emitter(&self) -> usize {
        match self.selection {
            Selection::Emitter(i) if i < self.scene.emitters.len() => i,
            _ => 0,
        }
    }

    /// Start the exposure over after a change. `surfaces` builds the surfaces again first.
    fn changed(&mut self, surfaces: bool) {
        if surfaces {
            build_elements(&mut self.scene);
        }
        self.light.clear();
    }

    /// Like `changed`, for something the user may keep changing in the next frames.
    fn edited(&mut self, surfaces: bool, canvas: &Canvas) {
        self.changed(surfaces);
        self.light.touch(canvas.now);
    }

    fn press_left(&mut self, world: [f32; 2], canvas: &Canvas) {
        let px_world = (2.0 * self.scene.view_half_height) / (canvas.height as f32);
        let pick_r = px_world * 18.0;

        if let Some(idx) = self.scene.hit_test_emitter(world, pick_r) {
            self.selection = Selection::Emitter(idx);
            self.drag = Some(Drag::MoveEmitter { idx });
        } else if self.scene.id.is_optics()
            && let Some(idx) = self.scene.hit_test_element(world, pick_r)
        {
            self.selection = Selection::Element(idx);
            self.drag = Some(if canvas.shift {
                Drag::TurnElement { idx }
            } else {
                let h = self.scene.elements[idx].handle_pos();
                Drag::MoveElement {
                    idx,
                    offset: [h[0] - world[0], h[1] - world[1]],
                }
            });
        } else {
            // Empty space: the active emitter jumps here.
            let idx = self.active_emitter();
            self.selection = Selection::Emitter(idx);
            self.drag = Some(Drag::MoveEmitter { idx });
            self.move_emitter(idx, world, canvas);
        }
    }

    fn move_emitter(&mut self, idx: usize, world: [f32; 2], canvas: &Canvas) {
        if let Some(em) = self.scene.emitters.get_mut(idx) {
            em.pos = world;
            self.edited(false, canvas);
        }
    }

    fn aim_emitter(&mut self, idx: usize, world: [f32; 2], canvas: &Canvas) {
        if let Some(em) = self.scene.emitters.get_mut(idx)
            && let Some(angle) = angle_to(em.pos, world)
        {
            em.angle = angle;
            self.edited(false, canvas);
        }
    }

    fn drag_to(&mut self, drag: Drag, world: [f32; 2], canvas: &Canvas) {
        match drag {
            Drag::MoveEmitter { idx } => self.move_emitter(idx, world, canvas),
            Drag::AimEmitter { idx } => self.aim_emitter(idx, world, canvas),
            Drag::MoveElement { idx, offset } => {
                let sun = self.scene.emitters.first().map_or([0.0, 0.0], |e| e.pos);
                let Some(el) = self.scene.elements.get_mut(idx) else {
                    return;
                };
                let next = [world[0] + offset[0], world[1] + offset[1]];
                el.move_handle_to(next);
                // A planet that orbits keeps orbiting from where it is dropped.
                if let ElementKind::Planet {
                    orbit_radius,
                    orbit_phase,
                    parent_idx: None,
                    ..
                } = &mut el.kind
                    && *orbit_radius > 0.0
                {
                    let dx = next[0] - sun[0];
                    let dy = next[1] - sun[1];
                    *orbit_radius = (dx * dx + dy * dy).sqrt().max(1.5);
                    *orbit_phase = libm::atan2f(dy, dx);
                }
                self.edited(true, canvas);
            }
            Drag::TurnElement { idx } => {
                if let Some(el) = self.scene.elements.get_mut(idx)
                    && let Some(angle) = angle_to(el.pos, world)
                {
                    el.angle = angle;
                    self.edited(true, canvas);
                }
            }
        }
    }

    /// Turn the selection with the keyboard.
    fn turn_selection(&mut self, direction: f32, canvas: &Canvas) {
        match self.selection {
            Selection::Element(idx) if idx < self.scene.elements.len() => {
                self.scene.elements[idx].angle += direction * 0.08;
                self.edited(true, canvas);
            }
            Selection::Emitter(idx) if idx < self.scene.emitters.len() => {
                self.scene.emitters[idx].angle += direction * 0.06;
                self.edited(false, canvas);
            }
            _ => {}
        }
    }

    /// Remove the selection. The last emitter stays.
    fn delete_selection(&mut self) {
        match self.selection {
            Selection::Element(idx) if idx < self.scene.elements.len() => {
                self.scene.remove_element(idx);
                self.selection = Selection::Emitter(0);
                self.changed(true);
            }
            Selection::Emitter(idx) if self.scene.emitters.len() > 1 => {
                self.scene.remove_emitter(idx);
                self.selection = Selection::Emitter(0);
                self.changed(false);
            }
            _ => {}
        }
    }

    /// Change the spin of a black hole, or how strongly glass spreads colours.
    fn scale_physics(&mut self, direction: f32, canvas: &Canvas) {
        let scene = &mut self.scene;
        if scene.id.is_kerr() {
            scene.spin = (scene.spin + direction * 0.05).clamp(-0.998, 0.998);
            self.edited(false, canvas);
        } else {
            scene.dispersion_scale = (scene.dispersion_scale + direction * 0.15).clamp(0.0, 3.0);
            self.edited(self.scene.id.is_optics(), canvas);
        }
    }

    fn add_emitter_controls(&mut self, ui: &mut egui::Ui, edit: &mut Edit) {
        section_label(ui, "EMITTERS");
        ui.horizontal_wrapped(|ui| {
            let spawn_pos = [
                self.scene.view_center[0] - self.scene.view_half_height * 0.8,
                self.scene.view_center[1],
            ];
            if ui.small_button("+ Beam").clicked() {
                let idx = self.scene.add_emitter(
                    EmitterKind::Beam,
                    EmitterSpectrum::WhiteFlat,
                    spawn_pos,
                    0.0,
                    0.28,
                    1.0,
                );
                self.selection = Selection::Emitter(idx);
                edit.light = true;
            }
            if ui.small_button("+ Laser").clicked() {
                let idx = self.scene.add_emitter(
                    EmitterKind::Beam,
                    EmitterSpectrum::Laser(532.0),
                    [spawn_pos[0], spawn_pos[1] - 1.2],
                    0.15,
                    0.08,
                    0.6,
                );
                self.selection = Selection::Emitter(idx);
                edit.light = true;
            }
            if ui.small_button("+ Star").clicked() {
                let idx = self.scene.add_emitter(
                    EmitterKind::Disk,
                    EmitterSpectrum::Blackbody(5778.0),
                    self.scene.view_center,
                    0.0,
                    0.65,
                    1.0,
                );
                self.selection = Selection::Emitter(idx);
                edit.light = true;
            }
            if ui.small_button("+ Spot").clicked() {
                let idx = self.scene.add_emitter(
                    EmitterKind::Spot,
                    EmitterSpectrum::Blackbody(5778.0),
                    spawn_pos,
                    0.0,
                    0.35,
                    1.0,
                );
                self.selection = Selection::Emitter(idx);
                edit.light = true;
            }
        });
    }

    /// Card for the selected emitter.
    fn emitter_controls(&mut self, ui: &mut egui::Ui, edit: &mut Edit) {
        let id = self.scene.id;
        if let Selection::Emitter(eidx) = self.selection
            && eidx < self.scene.emitters.len()
        {
            let mut del_em = false;
            let can_del = self.scene.emitters.len() > 1;
            let em = &mut self.scene.emitters[eidx];
            let swatch = spectrum_preview_color(em.spectrum);

            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(9.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 4.5, swatch);
                    ui.label(
                        RichText::new(format!("Emitter #{} ({})", eidx + 1, em.kind.label()))
                            .strong()
                            .size(11.5)
                            .color(Color32::from_rgb(224, 234, 248)),
                    );
                    if can_del {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Delete").clicked() {
                                del_em = true;
                            }
                        });
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    for k in [
                        EmitterKind::Beam,
                        EmitterKind::Point,
                        EmitterKind::Spot,
                        EmitterKind::Disk,
                    ] {
                        if chip(ui, k.label(), em.kind == k) && em.kind != k {
                            em.kind = k;
                            em.spread = match k {
                                EmitterKind::Beam => {
                                    if id.is_kerr() {
                                        8.0
                                    } else {
                                        0.45
                                    }
                                }
                                EmitterKind::Point => std::f32::consts::PI,
                                EmitterKind::Spot => 0.35,
                                EmitterKind::Disk => 0.85,
                            };
                            edit.light = true;
                        }
                    }
                });

                // Around a black hole the colour shows the frequency shift instead.
                if !id.is_kerr() {
                    ui.horizontal_wrapped(|ui| {
                        let is_white = matches!(em.spectrum, EmitterSpectrum::WhiteFlat);
                        let is_bb = matches!(em.spectrum, EmitterSpectrum::Blackbody(_));
                        let is_laser = matches!(em.spectrum, EmitterSpectrum::Laser(_));
                        if chip(ui, "White", is_white) && !is_white {
                            em.spectrum = EmitterSpectrum::WhiteFlat;
                            edit.light = true;
                        }
                        if chip(ui, "Star / Sun", is_bb) && !is_bb {
                            em.spectrum = EmitterSpectrum::Blackbody(5778.0);
                            edit.light = true;
                        }
                        if chip(ui, "Laser", is_laser) && !is_laser {
                            em.spectrum = EmitterSpectrum::Laser(532.0);
                            edit.light = true;
                        }
                    });

                    match &mut em.spectrum {
                        EmitterSpectrum::Blackbody(temp) => {
                            if labeled_slider(ui, "Temp (K)", temp, 2000.0..=15000.0, true) {
                                edit.light = true;
                            }
                        }
                        EmitterSpectrum::Laser(nm) => {
                            if labeled_slider(ui, "Color (nm)", nm, 400.0..=700.0, false) {
                                edit.light = true;
                            }
                        }
                        EmitterSpectrum::WhiteFlat => {}
                    }
                }

                match em.kind {
                    EmitterKind::Beam => {
                        let max_w = if id.is_kerr() { 16.0 } else { 4.8 };
                        if labeled_slider(ui, "Width", &mut em.spread, 0.03..=max_w, false) {
                            edit.light = true;
                        }
                    }
                    EmitterKind::Spot => {
                        let mut deg = em.spread.to_degrees();
                        if labeled_slider(ui, "Cone", &mut deg, 2.0..=170.0, false) {
                            em.spread = deg.to_radians();
                            edit.light = true;
                        }
                    }
                    EmitterKind::Disk => {
                        if labeled_slider(ui, "Radius", &mut em.spread, 0.15..=2.5, false) {
                            edit.light = true;
                        }
                    }
                    EmitterKind::Point => {}
                }

                if can_del && labeled_slider(ui, "Power", &mut em.power, 0.1..=3.0, false) {
                    edit.light = true;
                }
            });

            if del_em {
                self.scene.remove_emitter(eidx);
                self.selection = Selection::Emitter(0);
                edit.light = true;
            }
        }
    }

    fn physics_controls(&mut self, ui: &mut egui::Ui, edit: &mut Edit) {
        let id = self.scene.id;
        section_label(ui, "PHYSICS");
        if id.is_kerr() {
            if labeled_slider(
                ui,
                "Kerr Spin a",
                &mut self.scene.spin,
                -0.998..=0.998,
                false,
            ) {
                edit.light = true;
            }
        } else {
            if labeled_slider(
                ui,
                "Dispersion",
                &mut self.scene.dispersion_scale,
                0.0..=3.0,
                false,
            ) {
                edit.light = true;
                edit.surfaces |= id.is_optics();
            }
            if id.is_grin()
                && labeled_slider(
                    ui,
                    "Strength",
                    &mut self.scene.grin_strength,
                    0.25..=2.2,
                    false,
                )
            {
                edit.light = true;
            }
        }
    }

    fn add_element_controls(&mut self, ui: &mut egui::Ui, edit: &mut Edit) {
        section_label(ui, "OBJECTS");
        ui.horizontal_wrapped(|ui| {
            let c = self.scene.view_center;
            if ui.small_button("+ Prism").clicked() {
                let idx = self.scene.add_element(
                    "Prism",
                    ElementKind::Prism { radius: 1.8 },
                    c,
                    0.0,
                    GlassMaterial::StudioFlint,
                );
                self.selection = Selection::Element(idx);
                edit.surfaces = true;
                edit.light = true;
            }
            if ui.small_button("+ Lens").clicked() {
                let idx = self.scene.add_element(
                    "Lens",
                    ElementKind::Lens {
                        radius: 3.4,
                        half_offset: 2.4,
                    },
                    c,
                    0.0,
                    GlassMaterial::CrownBk7,
                );
                self.selection = Selection::Element(idx);
                edit.surfaces = true;
                edit.light = true;
            }
            if ui.small_button("+ Mirror").clicked() {
                let idx = self.scene.add_element(
                    "Mirror",
                    ElementKind::FlatMirror { half_len: 1.8 },
                    c,
                    0.35,
                    GlassMaterial::CrownBk7,
                );
                self.selection = Selection::Element(idx);
                edit.surfaces = true;
                edit.light = true;
            }
            if ui.small_button("+ Arc").clicked() {
                let idx = self.scene.add_element(
                    "Curved Mirror",
                    ElementKind::CurvedMirror {
                        radius: 3.2,
                        arc_half_angle: 0.75,
                    },
                    [c[0] - 2.0, c[1]],
                    0.0,
                    GlassMaterial::CrownBk7,
                );
                self.selection = Selection::Element(idx);
                edit.surfaces = true;
                edit.light = true;
            }
            if ui.small_button("+ Splitter").clicked() {
                let idx = self.scene.add_element(
                    "Beam Splitter",
                    ElementKind::BeamSplitter { half_len: 1.8 },
                    c,
                    0.785,
                    GlassMaterial::CrownBk7,
                );
                self.selection = Selection::Element(idx);
                edit.surfaces = true;
                edit.light = true;
            }
            if ui.small_button("+ Wall").clicked() {
                let idx = self.scene.add_element(
                    "Matte Wall",
                    ElementKind::MatteWall {
                        half_len: 2.0,
                        color: [0.85, 0.85, 0.88],
                    },
                    [c[0] + 2.5, c[1]],
                    0.0,
                    GlassMaterial::CrownBk7,
                );
                self.selection = Selection::Element(idx);
                edit.surfaces = true;
                edit.light = true;
            }
            if ui.small_button("+ Planet").clicked() {
                let idx = self.scene.add_element(
                    "Planet",
                    ElementKind::Planet {
                        radius: 0.75,
                        albedo: [0.32, 0.55, 0.80],
                        atmo_thickness: 0.45,
                        atmo_density: 2.0,
                        ring_outer: 0.0,
                        orbit_radius: 0.0,
                        orbit_speed: 0.0,
                        orbit_phase: 0.0,
                        parent_idx: None,
                        image: None,
                    },
                    [c[0] + 1.5, c[1]],
                    0.0,
                    GlassMaterial::CrownBk7,
                );
                self.selection = Selection::Element(idx);
                edit.surfaces = true;
                edit.light = true;
            }
            if ui.small_button("+ Stop").clicked() {
                let idx = self.scene.add_element(
                    "Beam Stop",
                    ElementKind::Absorber { half_len: 1.4 },
                    c,
                    0.0,
                    GlassMaterial::CrownBk7,
                );
                self.selection = Selection::Element(idx);
                edit.surfaces = true;
                edit.light = true;
            }
            if !self.scene.elements.is_empty() && ui.small_button("Clear").clicked() {
                self.scene.clear_elements();
                self.selection = Selection::Emitter(0);
                edit.surfaces = true;
                edit.light = true;
            }
        });
    }

    /// Card for the selected object.
    fn element_controls(&mut self, ui: &mut egui::Ui, edit: &mut Edit) {
        if let Selection::Element(idx) = self.selection
            && idx < self.scene.elements.len()
        {
            let mut delete_it = false;
            let el_name = self.scene.elements[idx].name;
            let is_glass = self.scene.elements[idx].kind.is_glass();

            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(el_name)
                            .strong()
                            .size(11.5)
                            .color(Color32::from_rgb(224, 234, 248)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Delete").clicked() {
                            delete_it = true;
                        }
                    });
                });

                if is_glass {
                    ui.horizontal_wrapped(|ui| {
                        for mat in GlassMaterial::ALL {
                            let sel = self.scene.elements[idx].material == mat;
                            if chip(ui, mat.label(), sel) {
                                self.scene.elements[idx].material = mat;
                                edit.surfaces = true;
                                edit.light = true;
                            }
                        }
                    });
                }

                match &mut self.scene.elements[idx].kind {
                    ElementKind::Planet {
                        albedo,
                        atmo_thickness,
                        atmo_density,
                        ring_outer,
                        radius,
                        ..
                    } => {
                        ui.horizontal_wrapped(|ui| {
                            for (lbl, col, atmo_t, atmo_d) in [
                                ("Earth", [0.30, 0.52, 0.78], 0.48, 2.1),
                                ("Mars", [0.84, 0.36, 0.22], 0.24, 0.65),
                                ("Venus", [0.88, 0.78, 0.54], 0.42, 2.2),
                                ("Moon", [0.68, 0.67, 0.64], 0.0, 0.0),
                            ] {
                                if ui.small_button(lbl).clicked() {
                                    *albedo = col;
                                    *atmo_thickness = atmo_t;
                                    *atmo_density = atmo_d;
                                    edit.surfaces = true;
                                    edit.light = true;
                                }
                            }
                        });
                        if labeled_slider(ui, "Atmosphere", atmo_density, 0.0..=3.5, false) {
                            if *atmo_density > 0.02 && *atmo_thickness < 0.1 {
                                *atmo_thickness = 0.45;
                            }
                            edit.surfaces = true;
                            edit.light = true;
                        }
                        let mut has_ring = *ring_outer > *radius * 1.15;
                        if checkbox(ui, &mut has_ring, "Icy Rings").changed() {
                            *ring_outer = if has_ring { *radius * 2.15 } else { 0.0 };
                            edit.surfaces = true;
                            edit.light = true;
                        }
                    }
                    ElementKind::MatteWall { color, .. } => {
                        ui.horizontal_wrapped(|ui| {
                            for (lbl, col) in [
                                ("White", [0.88, 0.88, 0.90]),
                                ("Red", [0.88, 0.20, 0.16]),
                                ("Green", [0.20, 0.82, 0.28]),
                                ("Blue", [0.20, 0.44, 0.90]),
                                ("Gold", [0.92, 0.72, 0.22]),
                            ] {
                                if ui.small_button(lbl).clicked() {
                                    *color = col;
                                    edit.surfaces = true;
                                    edit.light = true;
                                }
                            }
                        });
                    }
                    _ => {}
                }

                let mut deg = self.scene.elements[idx]
                    .angle
                    .to_degrees()
                    .rem_euclid(360.0);
                if deg > 180.0 {
                    deg -= 360.0;
                }
                if labeled_slider(ui, "Angle", &mut deg, -180.0..=180.0, false) {
                    self.scene.elements[idx].angle = deg.to_radians();
                    edit.surfaces = true;
                    edit.light = true;
                }

                let mut sz = self.scene.elements[idx].kind.size();
                if labeled_slider(ui, "Size", &mut sz, 0.2..=6.5, false) {
                    self.scene.elements[idx].kind.set_size(sz);
                    edit.surfaces = true;
                    edit.light = true;
                }
            });

            if delete_it {
                self.scene.remove_element(idx);
                self.selection = Selection::Emitter(0);
                edit.surfaces = true;
                edit.light = true;
            }
        }
    }
}

impl Simulation for Sandbox {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, _fresh: bool, _canvas: &Canvas) {
        self.scene = PhotonScene::preset(PhotonSceneId::ALL[scene]);
        build_elements(&mut self.scene);
        self.selection = Selection::Emitter(0);
        self.drag = None;
        self.light.restart();
    }

    fn reset(&mut self, canvas: &Canvas) {
        let open = PhotonSceneId::ALL
            .iter()
            .position(|&id| id == self.scene.id)
            .expect("ALL lists every scene");
        self.open(open, true, canvas);
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button { pressed: false, .. } => self.drag = None,
            Input::Button {
                button: MouseButton::Left,
                ..
            } => {
                if let Some(at) = canvas.cursor {
                    self.press_left(self.view().to_world(at, canvas), canvas);
                }
            }
            Input::Button {
                button: MouseButton::Right,
                ..
            } => {
                let idx = self.active_emitter();
                self.selection = Selection::Emitter(idx);
                self.drag = Some(Drag::AimEmitter { idx });
                if let Some(at) = canvas.cursor {
                    self.aim_emitter(idx, self.view().to_world(at, canvas), canvas);
                }
            }
            Input::Cursor(x, y) => {
                if let Some(drag) = self.drag {
                    self.drag_to(drag, self.view().to_world((x, y), canvas), canvas);
                }
            }
            Input::Scroll(lines) => {
                self.scene.view_half_height =
                    (self.scene.view_half_height * libm::expf(-lines * 0.08)).clamp(1.0, 60.0);
                self.edited(false, canvas);
            }
            Input::Key(KeyCode::KeyQ) => self.turn_selection(1.0, canvas),
            Input::Key(KeyCode::KeyE) => self.turn_selection(-1.0, canvas),
            Input::Key(KeyCode::Delete | KeyCode::Backspace) => self.delete_selection(),
            Input::Key(KeyCode::BracketRight) => self.scale_physics(1.0, canvas),
            Input::Key(KeyCode::BracketLeft) => self.scale_physics(-1.0, canvas),
            Input::Key(code) => self.light.key(code),
            _ => {}
        }
    }

    /// Nothing moves here except light, and that moves when it is drawn.
    fn step(&mut self, _dt: f32, _canvas: &Canvas) {}

    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let ppp = painter.pixels_per_point();
        let view = self.view();
        for (i, em) in self.scene.emitters.iter().enumerate() {
            let selected = self.selection == Selection::Emitter(i);
            let em_pos = view.to_egui(em.pos, canvas, ppp);
            let dot_col = spectrum_preview_color(em.spectrum);

            if em.kind == EmitterKind::Disk {
                if selected {
                    painter.circle_stroke(
                        em_pos,
                        9.0,
                        Stroke::new(1.4, Color32::from_rgba_unmultiplied(128, 190, 255, 190)),
                    );
                }
            } else {
                let aim = Vec2::new(libm::cosf(em.angle), -libm::sinf(em.angle));
                painter.circle_filled(em_pos, if selected { 4.0 } else { 3.0 }, dot_col);
                painter.circle_stroke(
                    em_pos,
                    if selected { 7.5 } else { 5.5 },
                    Stroke::new(
                        if selected { 1.5 } else { 1.0 },
                        if selected {
                            Color32::from_rgba_unmultiplied(128, 190, 255, 220)
                        } else {
                            Color32::from_rgba_unmultiplied(210, 220, 235, 120)
                        },
                    ),
                );
                if matches!(em.kind, EmitterKind::Beam | EmitterKind::Spot) {
                    painter.line_segment(
                        [em_pos + aim * 7.5, em_pos + aim * 17.0],
                        Stroke::new(
                            1.4,
                            if selected {
                                Color32::from_rgba_unmultiplied(128, 190, 255, 210)
                            } else {
                                Color32::from_rgba_unmultiplied(210, 220, 235, 110)
                            },
                        ),
                    );
                }
            }
        }

        if let Selection::Element(idx) = self.selection
            && let Some(el) = self.scene.elements.get(idx)
        {
            let h_pos = view.to_egui(el.handle_pos(), canvas, ppp);
            let dir = Vec2::new(libm::cosf(el.angle), -libm::sinf(el.angle));
            painter.circle_stroke(
                h_pos,
                9.0,
                Stroke::new(1.6, Color32::from_rgb(122, 186, 255)),
            );
            painter.circle_filled(
                h_pos,
                3.0,
                Color32::from_rgba_unmultiplied(122, 186, 255, 220),
            );
            if !matches!(el.kind, ElementKind::Planet { ring_outer, .. } if ring_outer <= 0.0) {
                painter.line_segment(
                    [h_pos + dir * 9.0, h_pos + dir * 20.0],
                    Stroke::new(1.4, Color32::from_rgba_unmultiplied(122, 186, 255, 200)),
                );
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, canvas: &Canvas) {
        let mut edit = Edit::default();
        self.light.transport_controls(ui);
        subtle_rule(ui);
        self.add_emitter_controls(ui, &mut edit);
        self.emitter_controls(ui, &mut edit);
        subtle_rule(ui);
        self.physics_controls(ui, &mut edit);
        edit.light |= self.light.exposure_control(ui);
        if self.scene.id.is_optics() {
            subtle_rule(ui);
            self.add_element_controls(ui, &mut edit);
            self.element_controls(ui, &mut edit);
        }
        if edit.light || edit.surfaces {
            self.edited(edit.surfaces, canvas);
        }
    }

    fn hint(&self) -> &'static str {
        if self.scene.id.is_optics() {
            "LMB Drag Emitter / Object · Shift+LMB Rotate · RMB Aim · Scroll Zoom · H Hide UI"
        } else {
            "LMB Move Emitter · RMB Aim · Space Pulse · Scroll Zoom · H Hide UI"
        }
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let dragging = self.drag.is_some();
        self.light
            .draw(&self.scene.frame(), dragging, target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.light.redraw(target, canvas)
    }

    fn dump(&self, out: &mut String) {
        self.light.dump(out);
        let scene = &self.scene;
        // Writing to a String cannot fail.
        let _ = writeln!(out, "selection: {:?}", self.selection);
        let _ = writeln!(out, "scene: {}", scene.id.name());
        let _ = writeln!(
            out,
            "scene_view: center={:?} half_height={:?}",
            scene.view_center, scene.view_half_height
        );
        let _ = writeln!(
            out,
            "scene_counts: emitters={} elements={} segments={} circles={}",
            scene.emitters.len(),
            scene.elements.len(),
            scene.segments.len(),
            scene.circles.len()
        );
        for em in &scene.emitters {
            let _ = writeln!(
                out,
                "emitter: {:?} {:?} pos={:?} angle={:?} spread={:?} power={:?}",
                em.kind, em.spectrum, em.pos, em.angle, em.spread, em.power
            );
        }
        for el in &scene.elements {
            let _ = writeln!(
                out,
                "element: {} pos={:?} angle={:?} size={:?} material={:?}",
                el.name,
                el.pos,
                el.angle,
                el.kind.size(),
                el.material
            );
        }
        let _ = writeln!(
            out,
            "scene_physics: spin={:?} dispersion={:?} strength={:?}",
            scene.spin, scene.dispersion_scale, scene.grin_strength
        );
    }
}

/// Direction from one point to another, unless they are too close to tell.
fn angle_to(from: [f32; 2], to: [f32; 2]) -> Option<f32> {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    (dx * dx + dy * dy > 1e-6).then(|| libm::atan2f(dy, dx))
}

/// Turn the scene's elements into surfaces, giving each planet the picture that suits it best.
pub fn build_elements(scene: &mut PhotonScene) {
    for el in &mut scene.elements {
        if let ElementKind::Planet {
            radius,
            albedo,
            atmo_thickness,
            ring_outer,
            image,
            ..
        } = &mut el.kind
        {
            let ringed = *ring_outer > *radius * 1.15;
            *image = Some(planets::closest_image(*albedo, *atmo_thickness, ringed));
        }
    }
    scene.compile_elements();
}

/// Colour of an emitter's marker.
fn spectrum_preview_color(spec: EmitterSpectrum) -> Color32 {
    match spec {
        EmitterSpectrum::WhiteFlat => Color32::from_rgb(242, 246, 255),
        EmitterSpectrum::Blackbody(temp) => {
            let t = ((temp - 2400.0) / 9600.0).clamp(0.0, 1.0);
            if t < 0.35 {
                let f = t / 0.35;
                Color32::from_rgb(255, (130.0 + 112.0 * f) as u8, (55.0 + 150.0 * f) as u8)
            } else {
                let f = (t - 0.35) / 0.65;
                Color32::from_rgb(
                    (255.0 - 75.0 * f) as u8,
                    (242.0 - 20.0 * f) as u8,
                    (205.0 + 50.0 * f) as u8,
                )
            }
        }
        EmitterSpectrum::Laser(nm) => {
            let [x, y, z] = cie_1931_xyz(f64::from(nm));
            let r = (3.2404542 * x - 1.5371385 * y - 0.4985314 * z).max(0.0);
            let g = (-0.9692660 * x + 1.8760108 * y + 0.0415560 * z).max(0.0);
            let b = (0.0556434 * x - 0.2040259 * y + 1.0572252 * z).max(0.0);
            let m = r.max(g).max(b).max(1e-6);
            Color32::from_rgb(
                (libm::pow(r / m, 1.0 / 2.2) * 255.0) as u8,
                (libm::pow(g / m, 1.0 / 2.2) * 255.0) as u8,
                (libm::pow(b / m, 1.0 / 2.2) * 255.0) as u8,
            )
        }
    }
}
