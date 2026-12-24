//! The solar system: planets, moons and guests lit by their star.

use std::fmt::Write as _;

use anyhow::Result;
use egui::{Align2, Color32, FontId, Painter, Pos2, RichText, Stroke, Vec2};
use ferron_photons::gpu_sim::PhotonSettings;
use ferron_space::solar::{
    BODY_EARTH, BODY_EUROPA, BODY_IO, BODY_JUPITER, BODY_MARS, BODY_MERCURY, BODY_MOON,
    BODY_NEPTUNE, BODY_SATURN, BODY_SUN, BODY_URANUS, BODY_VENUS, SUN_RADIUS_AU, SolarFocus,
    SolarFrame, SolarScale, SolarSystem, StarClass, format_distance_au, format_duration_s,
    format_warp,
};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::light::{FlatView, Light};
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::widgets::{card_frame, chip, labeled_slider, section_label, subtle_rule};

static SCENES: [Scene; 1] = [Scene {
    slug: "solar-system",
    tab: "Space",
    label: "Solar System",
    title: "Solar System",
    badge: "SOLAR SYSTEM",
    keys: &[KeyCode::Digit4],
}];

#[derive(Debug, Clone, Copy)]
enum Drag {
    Pan,
    Companion,
    BlackHole,
}

/// What is under the pointer.
enum Hit {
    Guest(Drag),
    Body(usize),
}

pub struct Space {
    solar: SolarSystem,
    /// `solar` as last seen by the camera, on a canvas with this aspect ratio.
    frame: SolarFrame,
    aspect: f64,
    light: Light,
    drag: Option<Drag>,
    paused: bool,
}

impl Space {
    /// `aspect` is the width of the canvas over its height.
    pub fn new(solar: SolarSystem, settings: PhotonSettings, aspect: f64) -> Self {
        Self {
            frame: solar.frame(aspect),
            solar,
            aspect,
            light: Light::new(settings),
            drag: None,
            paused: false,
        }
    }

    fn view(&self) -> FlatView {
        FlatView {
            center: self.frame.light.view_center,
            half_height: self.frame.light.view_half_height,
        }
    }

    /// Look again after the view or the scene jumped, starting the exposure over.
    fn look_again(&mut self) {
        self.frame = self.solar.frame(self.aspect);
        self.light.clear();
    }

    /// Look again after the user changed something.
    fn edited(&mut self, canvas: &Canvas) {
        self.look_again();
        self.light.touch(canvas.now);
    }

    /// Look again after time passed, fading the old picture into the new one.
    fn follow(&mut self) {
        self.frame = self.solar.frame(self.aspect);
        // Zoomed out to the map, the Sun sits still at the origin and the planets are smaller
        // than a pixel. Only their markers move, so the picture can keep building up.
        let only_markers_move = self.frame.light.circles.is_empty()
            && self.frame.light.segments.is_empty()
            && !self.solar.companion.enabled
            && !self.solar.black_hole.enabled
            && !self.frame.far_sun_mode;
        if !only_markers_move {
            self.light.blend();
        }
    }

    fn hit_test(&self, (cx, cy): (f64, f64), canvas: &Canvas) -> Option<Hit> {
        let w = f64::from(canvas.width);
        let h = f64::from(canvas.height);
        let aspect = canvas.aspect();
        let distance_to = |p: [f64; 2]| {
            let x = (p[0] / aspect * 0.5 + 0.5) * w;
            let y = (0.5 - p[1] * 0.5) * h;
            libm::hypot(cx - x, cy - y)
        };

        if let Some((pos, mass)) = self.frame.black_hole_gpu
            && distance_to(pos) <= (1.866_025_4 * mass * h * 0.5 * 1.25).max(24.0)
        {
            return Some(Hit::Guest(Drag::BlackHole));
        }
        if let Some((pos, radius, _)) = self.frame.companion_gpu
            && distance_to(pos) <= (radius * h * 0.5 * 1.15).max(22.0)
        {
            return Some(Hit::Guest(Drag::Companion));
        }

        let inv_s = 1.0 / self.frame.view_half_height_au.max(1e-9);
        let mut best_d = 18.0_f64;
        let mut hit = None;
        for (i, b) in self.solar.bodies.iter().enumerate() {
            // Moons this close to their planet have no marker.
            if b.parent.is_some() && (b.semi_major_au * inv_s) * (h * 0.5) < 14.0 {
                continue;
            }
            let d = distance_to(self.frame.body_gpu_pos[i]);
            let pick = (self.frame.body_gpu_rad[i] * h * 0.5).max(16.0);
            if d <= pick && d < best_d.max(pick) {
                best_d = d;
                hit = Some(Hit::Body(i));
            }
        }
        hit
    }

    fn drag_to(&mut self, drag: Drag, (x, y): (f64, f64), canvas: &Canvas) {
        let w = f64::from(canvas.width);
        let h = f64::from(canvas.height);
        let half_h = self.solar.view_half_height_au;
        let under_pointer = || {
            let c = self.solar.view_center_au();
            let nx = (x / w) * 2.0 - 1.0;
            let ny = 1.0 - (y / h) * 2.0;
            [c[0] + nx * half_h * canvas.aspect(), c[1] + ny * half_h]
        };
        match drag {
            Drag::Pan => {
                let Some((px, py)) = canvas.cursor else {
                    return;
                };
                let au_per_px = (2.0 * half_h) / h;
                self.solar.pan_offset_au[0] -= (x - px) * au_per_px;
                self.solar.pan_offset_au[1] += (y - py) * au_per_px;
            }
            Drag::Companion => {
                let pos = under_pointer();
                self.solar.set_companion_pos_au(pos);
            }
            Drag::BlackHole => self.solar.black_hole.pos_au = under_pointer(),
        }
        self.edited(canvas);
    }

    fn scale_time_warp(&mut self, factor: f64) {
        let (lo, hi) = if self.solar.scale.is_orrery() {
            (0.1, 16.0)
        } else {
            (1.0, 5_000_000.0)
        };
        self.solar.time_warp = (self.solar.time_warp * factor).clamp(lo, hi);
    }

    /// Controls for the solar system itself. Returns whether the picture has to change.
    fn system_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.spacing_mut().item_spacing.y = 4.5;
        let is_orrery = self.solar.scale.is_orrery();
        ui.horizontal(|ui| {
            for sc in [SolarScale::Orrery, SolarScale::Real1To1] {
                if chip(ui, sc.label(), self.solar.scale == sc) && self.solar.scale != sc {
                    self.solar.set_scale(sc);
                    changed = true;
                }
            }
        });

        section_label(ui, "STARS & GRAVITY");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
            ui.spacing_mut().button_padding = Vec2::new(5.5, 2.5);
            for sc in StarClass::ALL {
                if chip(ui, sc.label(), self.solar.sun_class == sc) && self.solar.sun_class != sc {
                    self.solar.sun_class = sc;
                    changed = true;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
            ui.spacing_mut().button_padding = Vec2::new(6.0, 2.5);
            let has_comp = self.solar.companion.enabled;
            if chip(
                ui,
                if has_comp {
                    "Binary Star"
                } else {
                    "+ Binary Star"
                },
                has_comp,
            ) {
                self.solar.toggle_companion();
                changed = true;
            }
            let has_bh = self.solar.black_hole.enabled;
            if chip(
                ui,
                if has_bh { "Black Hole" } else { "+ Black Hole" },
                has_bh,
            ) {
                self.solar.toggle_black_hole();
                changed = true;
            }
        });
        if self.solar.companion.enabled {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Companion")
                        .size(10.5)
                        .color(Color32::from_rgb(154, 166, 186)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    ui.spacing_mut().button_padding = Vec2::new(5.5, 2.0);
                    for sc in StarClass::ALL.into_iter().rev() {
                        if chip(ui, sc.short_label(), self.solar.companion.class == sc)
                            && self.solar.companion.class != sc
                        {
                            self.solar.companion.class = sc;
                            changed = true;
                        }
                    }
                });
            });
        }
        if self.solar.black_hole.enabled
            && labeled_slider(
                ui,
                "BH Mass",
                &mut self.solar.black_hole.mass_scale,
                0.3..=2.5,
                false,
            )
        {
            changed = true;
        }

        section_label(ui, "EVENTS");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            if ui.small_button("Lunar Eclipse").clicked() {
                self.solar.stage_lunar_eclipse();
                changed = true;
            }
            if ui.small_button("Solar Eclipse").clicked() {
                self.solar.stage_solar_eclipse();
                changed = true;
            }
            if ui.small_button("Saturn Rings").clicked() {
                self.solar.stage_saturn_rings();
                changed = true;
            }
            if ui.small_button("Io Transit").clicked() {
                self.solar.stage_jupiter_io_transit();
                changed = true;
            }
            if ui.small_button("Binary Shadows").clicked() {
                self.solar.stage_binary_shadows();
                changed = true;
            }
            if ui.small_button("BH Lensing").clicked() {
                self.solar.stage_black_hole_lensing();
                changed = true;
            }
        });

        section_label(ui, "FOCUS");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.5, 2.5);
            ui.spacing_mut().button_padding = Vec2::new(5.0, 2.2);
            let targets = [
                ("System", SolarFocus::System),
                ("Inner", SolarFocus::Inner),
                ("Sun", SolarFocus::Body(BODY_SUN)),
                ("Mercury", SolarFocus::Body(BODY_MERCURY)),
                ("Venus", SolarFocus::Body(BODY_VENUS)),
                ("Earth", SolarFocus::Body(BODY_EARTH)),
                ("Moon", SolarFocus::Body(BODY_MOON)),
                ("Mars", SolarFocus::Body(BODY_MARS)),
                ("Jupiter", SolarFocus::Body(BODY_JUPITER)),
                ("Io", SolarFocus::Body(BODY_IO)),
                ("Europa", SolarFocus::Body(BODY_EUROPA)),
                ("Saturn", SolarFocus::Body(BODY_SATURN)),
                ("Uranus", SolarFocus::Body(BODY_URANUS)),
                ("Neptune", SolarFocus::Body(BODY_NEPTUNE)),
            ];
            for (lbl, tgt) in targets {
                let active = self.solar.focus == tgt;
                if chip(ui, lbl, active) {
                    self.solar.set_focus(tgt);
                    changed = true;
                }
            }
        });

        section_label(ui, "TIME WARP");
        ui.horizontal(|ui| {
            let lbl = if self.paused {
                "Resume [P]"
            } else {
                "Pause [P]"
            };
            if chip(ui, lbl, !self.paused) {
                self.paused = !self.paused;
                if self.paused {
                    changed = true;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format_warp(self.solar.time_warp, self.solar.scale))
                        .monospace()
                        .size(10.5)
                        .color(Color32::from_rgb(138, 196, 255)),
                );
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.5, 2.5);
            ui.spacing_mut().button_padding = Vec2::new(5.0, 2.2);
            let presets: &[(&str, f64)] = if is_orrery {
                &[
                    ("0.25x", 0.25),
                    ("0.5x", 0.5),
                    ("1x", 1.0),
                    ("2x", 2.0),
                    ("5x", 5.0),
                ]
            } else {
                &[
                    ("1x", 1.0),
                    ("1m", 60.0),
                    ("15m", 900.0),
                    ("1h", 3_600.0),
                    ("1d", 86_400.0),
                    ("30d", 30.0 * 86_400.0),
                ]
            };
            for &(lbl, wv) in presets {
                let sel = (self.solar.time_warp - wv).abs() / wv.max(0.01) < 0.12;
                if chip(ui, lbl, sel) {
                    self.solar.time_warp = wv;
                }
            }
        });

        let sf = &self.frame;
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            let rows: Vec<(&str, String)> = if is_orrery {
                vec![
                    ("Scale", "Orrery (Cartoon)".into()),
                    ("Bodies", "Sun + 8 Planets + 3 Moons".into()),
                ]
            } else {
                vec![
                    (
                        "View Height",
                        format_distance_au(2.0 * sf.view_half_height_au),
                    ),
                    ("Sun Dist", format_distance_au(sf.sun_dist_au)),
                    (
                        "Sun Angular Ø",
                        if sf.sun_dist_au <= SUN_RADIUS_AU * 1.05 {
                            "—".to_string()
                        } else {
                            format!("{:.4}°", sf.sun_angular_diam_deg)
                        },
                    ),
                    ("Light Time", format_duration_s(sf.light_time_s)),
                ]
            };
            for (k, v) in rows {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(k)
                            .size(10.0)
                            .color(Color32::from_rgb(146, 158, 178)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(v)
                                .monospace()
                                .size(10.0)
                                .color(Color32::from_rgb(228, 236, 248)),
                        );
                    });
                });
            }
        });
        subtle_rule(ui);
        changed
    }
}

impl Simulation for Space {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, _scene: usize, fresh: bool, canvas: &Canvas) {
        if fresh {
            self.solar = SolarSystem::new();
        }
        self.drag = None;
        self.paused = false;
        self.aspect = canvas.aspect();
        self.frame = self.solar.frame(self.aspect);
        self.light.restart();
    }

    fn reset(&mut self, canvas: &Canvas) {
        self.open(0, true, canvas);
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button { pressed: false, .. } => self.drag = None,
            Input::Button {
                button: MouseButton::Left,
                ..
            } => match canvas.cursor.and_then(|at| self.hit_test(at, canvas)) {
                Some(Hit::Guest(guest)) => self.drag = Some(guest),
                Some(Hit::Body(i)) => {
                    self.solar.set_focus(SolarFocus::Body(i));
                    self.edited(canvas);
                }
                None => self.drag = Some(Drag::Pan),
            },
            Input::Cursor(x, y) => {
                if let Some(drag) = self.drag {
                    self.drag_to(drag, (x, y), canvas);
                }
            }
            Input::Scroll(lines) => {
                let (min, max) = self.solar.zoom_bounds();
                let factor = libm::exp(-f64::from(lines) * 0.14);
                self.solar.view_half_height_au =
                    (self.solar.view_half_height_au * factor).clamp(min, max);
                self.edited(canvas);
            }
            Input::Key(KeyCode::KeyP) => {
                self.paused = !self.paused;
                if self.paused {
                    self.light.clear();
                }
            }
            Input::Key(KeyCode::BracketRight) => self.scale_time_warp(2.0),
            Input::Key(KeyCode::BracketLeft) => self.scale_time_warp(0.5),
            Input::Key(code) => self.light.key(code),
            _ => {}
        }
    }

    fn step(&mut self, dt: f32, canvas: &Canvas) {
        if self.aspect != canvas.aspect() {
            self.aspect = canvas.aspect();
            self.look_again();
        }
        if !self.paused && self.drag.is_none() && self.solar.step_time(f64::from(dt)) {
            self.follow();
        }
    }

    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let ppp = painter.pixels_per_point();
        let view = self.view();
        let sf = &self.frame;
        let solar = &self.solar;
        let half_h_au = sf.view_half_height_au.max(1e-9);
        let inv_s = 1.0 / half_h_au;
        let c_au = sf.view_center_au;
        let aspect = canvas.aspect();
        let px_per_gpu = canvas.height as f32 * 0.5 / ppp;

        // Crisp Keplerian orbit ellipses (planets in map view, moons when zoomed near host).
        for (i, b) in solar.bodies.iter().enumerate().skip(1) {
            let a_gpu = b.semi_major_au * inv_s;
            let a_px = (a_gpu as f32) * px_per_gpu;
            if !(12.0..=12_000.0).contains(&a_px) {
                continue;
            }
            let is_focused = solar.focus == SolarFocus::Body(i);
            let alpha = if is_focused { 155 } else { 82 };
            let col = Color32::from_rgba_unmultiplied(
                b.map_color[0],
                b.map_color[1],
                b.map_color[2],
                alpha,
            );
            let pts = solar.sample_orbit_ellipse_au(i, 96);
            let screen_pts: Vec<Pos2> = pts
                .into_iter()
                .map(|p| {
                    view.to_egui(
                        [
                            ((p[0] - c_au[0]) * inv_s) as f32,
                            ((p[1] - c_au[1]) * inv_s) as f32,
                        ],
                        canvas,
                        ppp,
                    )
                })
                .collect();
            let stroke_w = if is_focused { 1.5 } else { 1.15 };
            for seg in screen_pts.windows(2) {
                painter.line_segment([seg[0], seg[1]], Stroke::new(stroke_w, col));
            }
        }

        // KSP/KSA clickable body reticles & clean shadowed labels.
        for (i, b) in solar.bodies.iter().enumerate() {
            let Some(&gp) = sf.body_gpu_pos.get(i) else {
                continue;
            };
            if gp[0].abs() > aspect * 1.15 || gp[1].abs() > 1.15 {
                continue;
            }
            // Hide moon markers when zoomed way out so they don't overlap parent planets.
            if b.parent.is_some() {
                let orbit_px = ((b.semi_major_au * inv_s) as f32) * px_per_gpu;
                if orbit_px < 14.0 {
                    continue;
                }
            }
            let pos = view.to_egui([gp[0] as f32, gp[1] as f32], canvas, ppp);
            let r_px = (sf.body_gpu_rad[i] as f32) * px_per_gpu;
            let is_focused = solar.focus == SolarFocus::Body(i);
            let tint = Color32::from_rgb(b.map_color[0], b.map_color[1], b.map_color[2]);

            if r_px < 8.5 && i != BODY_SUN {
                painter.circle_filled(pos, 6.8, Color32::from_rgba_unmultiplied(8, 10, 15, 145));
                painter.circle_filled(pos, if is_focused { 3.2 } else { 2.5 }, tint);
                painter.circle_stroke(
                    pos,
                    if is_focused { 8.0 } else { 6.5 },
                    Stroke::new(
                        if is_focused { 1.6 } else { 1.25 },
                        if is_focused {
                            Color32::from_rgba_unmultiplied(136, 198, 255, 245)
                        } else {
                            Color32::from_rgba_unmultiplied(
                                b.map_color[0],
                                b.map_color[1],
                                b.map_color[2],
                                220,
                            )
                        },
                    ),
                );
            } else if is_focused && r_px < 90.0 {
                painter.circle_stroke(
                    pos,
                    r_px + 5.0,
                    Stroke::new(1.1, Color32::from_rgba_unmultiplied(136, 198, 255, 130)),
                );
            }

            let lbl_pos = pos + Vec2::new(0.0, r_px.max(7.0) + 5.0);
            let body_label = if i == BODY_SUN {
                solar.sun_class.label()
            } else {
                b.name
            };
            painter.text(
                lbl_pos + Vec2::new(1.0, 1.0),
                Align2::CENTER_TOP,
                body_label,
                FontId::proportional(10.0),
                Color32::from_rgba_unmultiplied(0, 0, 0, 220),
            );
            painter.text(
                lbl_pos,
                Align2::CENTER_TOP,
                body_label,
                FontId::proportional(10.0),
                if is_focused {
                    Color32::from_rgb(245, 249, 255)
                } else {
                    Color32::from_rgba_unmultiplied(222, 232, 246, 205)
                },
            );
        }

        // Optional Companion Star orbit guide, draggable reticle & label.
        if let Some((cgp, cgr, cclass)) = sf.companion_gpu {
            let mc = cclass.map_color();
            let comp_pts = solar.sample_companion_orbit_au(96);
            if !comp_pts.is_empty() {
                let c_col = Color32::from_rgba_unmultiplied(mc[0], mc[1], mc[2], 90);
                let spts: Vec<Pos2> = comp_pts
                    .into_iter()
                    .map(|p| {
                        view.to_egui(
                            [
                                ((p[0] - c_au[0]) * inv_s) as f32,
                                ((p[1] - c_au[1]) * inv_s) as f32,
                            ],
                            canvas,
                            ppp,
                        )
                    })
                    .collect();
                for seg in spts.windows(2) {
                    painter.line_segment([seg[0], seg[1]], Stroke::new(1.1, c_col));
                }
            }
            if cgp[0].abs() <= aspect * 1.15 && cgp[1].abs() <= 1.15 {
                let pos = view.to_egui([cgp[0] as f32, cgp[1] as f32], canvas, ppp);
                let r_px = (cgr as f32) * px_per_gpu;
                painter.circle_stroke(
                    pos,
                    r_px.max(7.0) + 4.0,
                    Stroke::new(
                        1.2,
                        Color32::from_rgba_unmultiplied(mc[0], mc[1], mc[2], 165),
                    ),
                );
                let lbl_pos = pos + Vec2::new(0.0, r_px.max(7.0) + 7.0);
                painter.text(
                    lbl_pos + Vec2::new(1.0, 1.0),
                    Align2::CENTER_TOP,
                    cclass.label(),
                    FontId::proportional(10.0),
                    Color32::from_rgba_unmultiplied(0, 0, 0, 220),
                );
                painter.text(
                    lbl_pos,
                    Align2::CENTER_TOP,
                    cclass.label(),
                    FontId::proportional(10.0),
                    Color32::from_rgb(mc[0], mc[1], mc[2]),
                );
            }
        }

        // Optional Rogue Black Hole draggable reticle & label.
        if let Some((bgp, bm)) = sf.black_hole_gpu
            && bgp[0].abs() <= aspect * 1.15
            && bgp[1].abs() <= 1.15
        {
            let pos = view.to_egui([bgp[0] as f32, bgp[1] as f32], canvas, ppp);
            let ph_px = ((1.866_025_4 * bm) as f32) * px_per_gpu;
            painter.circle_stroke(
                pos,
                ph_px.max(10.0) + 4.0,
                Stroke::new(1.2, Color32::from_rgba_unmultiplied(150, 190, 255, 140)),
            );
            let lbl_pos = pos + Vec2::new(0.0, ph_px.max(10.0) + 7.0);
            painter.text(
                lbl_pos + Vec2::new(1.0, 1.0),
                Align2::CENTER_TOP,
                "Black Hole",
                FontId::proportional(10.0),
                Color32::from_rgba_unmultiplied(0, 0, 0, 220),
            );
            painter.text(
                lbl_pos,
                Align2::CENTER_TOP,
                "Black Hole",
                FontId::proportional(10.0),
                Color32::from_rgb(174, 210, 255),
            );
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, canvas: &Canvas) {
        let changed = self.system_controls(ui);
        self.light.transport_controls(ui);
        let exposed = self.light.exposure_control(ui);
        if changed {
            self.edited(canvas);
        }
        if exposed {
            self.light.clear();
            self.light.touch(canvas.now);
        }
    }

    fn hint(&self) -> &'static str {
        "Click Body Focus · Drag Star/BH or Pan · Scroll Zoom · P Pause · M Wavefront · H Hide UI"
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let dragging = self.drag.is_some();
        self.light.draw(&self.frame.light, dragging, target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.light.redraw(target, canvas)
    }

    fn dump(&self, out: &mut String) {
        self.light.dump(out);
        let solar = &self.solar;
        let light = &self.frame.light;
        // Writing to a String cannot fail.
        let _ = writeln!(
            out,
            "solar_view: scale={:?} focus={:?} pan_au={:?} sun={:?}",
            solar.scale, solar.focus, solar.pan_offset_au, solar.sun_class
        );
        let _ = writeln!(
            out,
            "solar_counts: emitters={} segments={} circles={}",
            light.emitters.len(),
            light.segments.len(),
            light.circles.len()
        );
        let _ = writeln!(out, "companion: {:?}", solar.companion);
        let _ = writeln!(out, "black_hole: {:?}", solar.black_hole);
        let _ = writeln!(
            out,
            "solar: time_s={:?} warp={:?} view_half_height_au={:?} paused={}",
            solar.sim_time_s, solar.time_warp, solar.view_half_height_au, self.paused
        );
        if !solar.scale.is_orrery() {
            for (i, body) in solar.bodies.iter().enumerate() {
                let _ = writeln!(out, "{}: {:?}", body.name, solar.body_pos_au(i));
            }
        }
    }
}
