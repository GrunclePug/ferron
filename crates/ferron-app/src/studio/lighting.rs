//! Places to walk through, where all light is made of photons. Nothing is prepared: every lamp, door and
//! shutter can move, and so can the Sun.

use std::path::PathBuf;

use anyhow::Result;
use egui::{Align2, Color32, FontId, Painter, Pos2, RichText, Stroke};
use ferron_light::SightKind;
use ferron_light::craft::places::Kind;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::cleaner::Choice;
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::widgets::{card_frame, checkbox, chip, labeled_slider, section_label};
use super::worker::Worker;
use person::Wants;
use show::{Method, Show};
use visit::{Ball, Filled, Goal, Visit, Weather};

mod fire;
mod person;
mod show;
mod solids;
mod visit;

const fn scene(slug: &'static str, label: &'static str, title: &'static str) -> Scene {
    Scene {
        slug,
        tab: "Lighting",
        label,
        title,
        badge: "MADE OF PHOTONS",
        keys: &[],
    }
}

static SCENES: [Scene; 5] = [
    scene("lighting-house", "House", "A House in the South"),
    scene("lighting-church", "Church", "The Church of an Abbey"),
    scene("lighting-street", "Street", "A Street at Night After Rain"),
    scene("lighting-room", "Room", "A Small Room"),
    scene("lighting-file", "Your File", "A World from a glTF File"),
];

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Default)]
pub struct LightingSetup {
    /// The scene this is for.
    pub scene: Option<&'static str>,
    /// A glTF file for the scene that shows one.
    pub file: Option<PathBuf>,
    /// The hour of the day.
    pub hour: Option<f32>,
    /// The part of the sky with clouds.
    pub cover: Option<f32>,
    /// How far one can see in the fog, in metres. There is none by default.
    pub fog: Option<f32>,
    /// Light a camp fire where one looks at the start.
    pub fire: bool,
    /// A good place for a picture, by its name.
    pub view: Option<String>,
    /// Show light as it comes, without ray reconstruction.
    pub raw: bool,
    /// Follow light exactly, while everything stands still.
    pub exact: bool,
}

/// What the user can change apart from the place.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    raw: bool,
    way: Method,
    /// Radians for a step of the mouse.
    mouse: f32,
    glare: bool,
    night: bool,
    /// How much brighter the picture is than what the eye gets used to, in steps of two.
    brighter: f32,
}

/// Places to walk through.
pub struct Lighting {
    setup: LightingSetup,
    scene: usize,
    now: Choices,
    choice: Choice,
    maker: Worker<(Visit, Show)>,
    here: Option<Box<(Visit, Show)>>,
    problem: Option<String>,
    /// Whether the mouse turns the head.
    holds: bool,
    keys: Vec<KeyCode>,
    /// Whether the picture has to begin again.
    cut: bool,
    /// Whether light keeps its number of pixels, however long it takes.
    holds_size: bool,
}

/// Lamps, and everything that lets light in.
const LAMPS: [Kind; 1] = [Kind::Lamp];
const SHUTTERS: [Kind; 3] = [Kind::Shutter, Kind::Curtain, Kind::Blind];
const DOORS: [Kind; 2] = [Kind::Door, Kind::Window];

/// Hours of the day to jump to.
const HOURS: [(&str, f32); 5] = [
    ("Morning", 7.6),
    ("Noon", 12.6),
    ("Afternoon", 15.6),
    ("Sunset", 17.45),
    ("Night", 21.0),
];

impl Lighting {
    pub fn new(setup: LightingSetup) -> Self {
        let scene = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        Self {
            now: Choices {
                raw: setup.raw,
                way: if setup.exact {
                    Method::Exact
                } else {
                    Method::Live
                },
                mouse: 0.0022,
                glare: true,
                night: true,
                brighter: 0.0,
            },
            setup,
            scene: scene.unwrap_or(0),
            choice: Choice::default(),
            maker: Worker::default(),
            here: None,
            problem: None,
            holds: false,
            keys: vec![],
            cut: false,
            holds_size: false,
        }
    }

    fn weather(&self) -> Weather {
        // The street has lamps to show, and in the church the Sun shines along the nave.
        let usual = match self.goal() {
            Some(Goal::Street) => 21.0,
            Some(Goal::Church) => 10.6,
            _ => 14.2,
        };
        let mut weather = Weather::new(self.setup.hour.unwrap_or(usual));
        if let Some(cover) = self.setup.cover {
            weather.cover = cover;
        }
        if let Some(sight) = self.setup.fog {
            (weather.fog, weather.sight) = (Filled::Fog, sight);
        }
        weather
    }

    fn goal(&self) -> Option<Goal> {
        match SCENES[self.scene].slug {
            "lighting-house" => Some(Goal::House),
            "lighting-church" => Some(Goal::Church),
            "lighting-street" => Some(Goal::Street),
            "lighting-room" => Some(Goal::Room),
            _ => self.setup.file.clone().map(Goal::File),
        }
    }

    fn wants(&self, canvas: &Canvas) -> Wants {
        let is_down = |keys: &[KeyCode]| self.keys.iter().any(|key| keys.contains(key));
        let along = |more: &[KeyCode], less: &[KeyCode]| {
            f32::from(i8::from(is_down(more)) - i8::from(is_down(less)))
        };
        Wants {
            ahead: along(
                &[KeyCode::KeyW, KeyCode::ArrowUp],
                &[KeyCode::KeyS, KeyCode::ArrowDown],
            ),
            right: along(
                &[KeyCode::KeyD, KeyCode::ArrowRight],
                &[KeyCode::KeyA, KeyCode::ArrowLeft],
            ),
            run: canvas.shift,
            crouch: is_down(&[KeyCode::KeyC, KeyCode::ControlLeft]),
            jump: is_down(&[KeyCode::Space]),
        }
    }

    fn sight(&self) -> SightKind {
        SightKind {
            glare: if self.now.glare { 1.0 } else { 0.0 },
            night: self.now.night,
            ..SightKind::default()
        }
    }

    /// Go to a good place for a picture.
    fn go_to(&mut self, name: &str) {
        if let Some((visit, _)) = self.here.as_deref_mut() {
            visit.go_to(name);
            self.cut = true;
        }
    }

    /// Nobody walks any more.
    fn let_go(&mut self) {
        self.holds = false;
        self.keys.clear();
    }

    /// A dark canvas.
    fn clear(target: &mut Target<'_>) {
        target
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lighting-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.003,
                            g: 0.004,
                            b: 0.007,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
    }

    /// Make the place if it isn't there.
    fn make(&mut self, target: &Target<'_>) {
        if self.here.is_none() && self.problem.is_none() && !self.maker.is_busy() {
            let Some(goal) = self.goal() else {
                return;
            };
            let (gpu, dlss) = (target.gpu.clone(), self.choice.pick(target).cloned());
            let weather = self.weather();
            let (view, has_fire) = (self.setup.view.clone(), self.setup.fire);
            self.maker = Worker::new(move || {
                let mut visit = Visit::new(&goal, weather)?;
                if let Some(view) = view {
                    visit.go_to(&view);
                }
                if has_fire {
                    visit.switch_fire();
                }
                let show = Show::new(&gpu, dlss, &mut visit)?;
                Ok((visit, show))
            });
        }
        match self.maker.take(target.patient) {
            Ok(Some(made)) => {
                self.here = Some(Box::new(made));
                self.cut = true;
            }
            Ok(None) => {}
            Err(problem) => {
                log::error!("{problem:#}");
                self.problem = Some(format!("{problem:#}"));
            }
        }
    }

    fn show_time(weather: &mut Weather, ui: &mut egui::Ui) {
        section_label(ui, "TIME AND WEATHER");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
            ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
            for (name, hour) in HOURS {
                if chip(ui, name, (weather.hour - hour).abs() < 0.05) {
                    weather.hour = hour;
                }
            }
        });
        // The slider rounds what it shows, which would hold the time back.
        let mut hour = weather.hour;
        labeled_slider(ui, "Hour", &mut hour, 0.0..=23.99, false);
        if (hour - weather.hour).abs() > 0.006 {
            weather.hour = hour;
        }
        labeled_slider(ui, "Day of the year", &mut weather.day, 1..=365, false);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.5;
            for (name, speed) in [
                ("Stop", 0.0),
                ("Real time", 1.0),
                ("x 100", 100.0),
                ("x 1,000", 1_000.0),
            ] {
                if chip(ui, name, weather.speed == speed) {
                    weather.speed = speed;
                }
            }
        });
        labeled_slider(ui, "Clouds", &mut weather.cover, 0.0..=1.0, false);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.5;
            for (name, haziness) in [("Clear air", 0.25), ("Usual", 1.0), ("Hazy", 4.0)] {
                if chip(ui, name, weather.haziness == haziness) {
                    weather.haziness = haziness;
                }
            }
        });
        section_label(ui, "FOG");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
            ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
            for fog in Filled::ALL {
                if chip(ui, fog.name(), weather.fog == fog) && weather.fog != fog {
                    (weather.fog, weather.sight) = (fog, fog.usual());
                }
            }
        });
        if weather.fog != Filled::None {
            labeled_slider(
                ui,
                "One can see (m)",
                &mut weather.sight,
                5.0..=2000.0,
                true,
            );
        }
    }

    fn show_place(visit: &mut Visit, ui: &mut egui::Ui) {
        if !visit.place.parts.is_empty() {
            section_label(ui, "IN THIS PLACE");
        }
        for (name, kinds, [yes, no]) in [
            ("Lamps", &LAMPS[..], ["On", "Off"]),
            ("Shutters and curtains", &SHUTTERS[..], ["Open", "Close"]),
            ("Doors and windows", &DOORS[..], ["Open", "Close"]),
        ] {
            let [on, all] = visit.count(kinds);
            if all == 0 {
                continue;
            }
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("{name} {on}/{all}"))
                        .size(11.5)
                        .color(Color32::from_rgb(176, 186, 204)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if chip(ui, no, false) {
                        visit.set_all(kinds, 0.0);
                    }
                    if chip(ui, yes, false) {
                        visit.set_all(kinds, 1.0);
                    }
                });
            });
        }
        section_label(ui, "BALLS TO THROW");
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.5;
            for ball in Ball::ALL {
                if chip(ui, ball.name(), visit.ball == ball) {
                    visit.ball = ball;
                }
            }
        });
        let mut has_torch = visit.has_torch();
        if checkbox(ui, &mut has_torch, "Torch in the hand").changed() {
            visit.switch_torch();
        }
        let mut has_fire = visit.camp().is_some();
        if checkbox(ui, &mut has_fire, "Camp fire where you look").changed() {
            visit.switch_fire();
        }
    }

    fn show_facts(show: &Show, visit: &Visit, ui: &mut egui::Ui) {
        section_label(ui, "MEASURED");
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            let row = |ui: &mut egui::Ui, name: &str, value: &str| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(name).size(11.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new(value).size(11.0).monospace());
                    });
                });
            };
            for (name, value) in show.facts() {
                row(ui, name, &value);
            }
            let [seen, stored, things] = visit.place.counts();
            row(
                ui,
                "Triangles seen",
                &format!("{:.2} M", seen as f64 * 1e-6),
            );
            row(
                ui,
                "Triangles stored",
                &format!("{:.2} M", stored as f64 * 1e-6),
            );
            row(ui, "Things", &things.to_string());
            for (name, time) in show.times() {
                row(ui, &format!("  {name}"), &format!("{time:.2} ms"));
            }
        });
    }
}

impl Simulation for Lighting {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.let_go();
        if scene != self.scene || self.problem.is_some() {
            self.scene = scene;
            self.here = None;
            self.maker = Worker::default();
            self.problem = None;
        } else if fresh {
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        let weather = self.weather();
        if let Some((visit, _)) = self.here.as_deref_mut() {
            visit.reset(weather);
        }
        self.cut = true;
    }

    fn holds_pointer(&self) -> bool {
        self.holds
    }

    fn input(&mut self, input: Input, _canvas: &Canvas) {
        match input {
            Input::Away => self.let_go(),
            Input::KeyUp(key) => self.keys.retain(|down| *down != key),
            Input::Key(KeyCode::Escape | KeyCode::Tab) if self.holds => self.let_go(),
            _ if !self.holds => {
                if matches!(
                    input,
                    Input::Button {
                        button: MouseButton::Left,
                        pressed: true
                    }
                ) && self.here.is_some()
                {
                    self.holds = true;
                }
            }
            Input::Key(key) => {
                // Again and again while it is held.
                if self.keys.contains(&key) {
                    return;
                }
                self.keys.push(key);
                let Some((visit, _)) = self.here.as_deref_mut() else {
                    return;
                };
                match key {
                    KeyCode::KeyE => visit.use_it(),
                    KeyCode::KeyF => visit.switch_torch(),
                    KeyCode::KeyG => visit.switch_fire(),
                    KeyCode::Digit1 => visit.ball = Ball::ALL[0],
                    KeyCode::Digit2 => visit.ball = Ball::ALL[1],
                    KeyCode::Digit3 => visit.ball = Ball::ALL[2],
                    KeyCode::Digit4 => visit.ball = Ball::ALL[3],
                    _ => {}
                }
            }
            _ => {
                let mouse = self.now.mouse;
                let Some((visit, _)) = self.here.as_deref_mut() else {
                    return;
                };
                match input {
                    Input::Turn(x, y) => {
                        // Slower when things look larger.
                        let slow = *visit.person.fov() / 1.05;
                        visit
                            .person
                            .look(x as f32 * mouse * slow, y as f32 * mouse * slow);
                    }
                    Input::Button {
                        button: MouseButton::Left,
                        pressed: true,
                    } => visit.throw(),
                    Input::Button {
                        button: MouseButton::Right,
                        pressed: true,
                    } => visit.use_it(),
                    Input::Scroll(lines) => {
                        let fov = visit.person.fov();
                        *fov = (*fov * libm::exp2f(-0.12 * lines)).clamp(0.15, 1.6);
                    }
                    _ => {}
                }
            }
        }
    }

    fn step(&mut self, dt: f32, canvas: &Canvas) {
        let wants = self.wants(canvas);
        let Some((visit, _)) = self.here.as_deref_mut() else {
            return;
        };
        let went = if self.now.way == Method::Exact {
            // Everything stands still, but one can look around and change the time.
            visit.follow_sky()
        } else {
            visit.step(dt, wants)
        };
        if let Err(problem) = went {
            self.problem = Some(format!("{problem:#}"));
            self.here = None;
        }
    }

    fn paint(&self, painter: &Painter, _canvas: &Canvas) {
        let middle = painter.clip_rect().center();
        let text = |at: Pos2, what: &str, size| {
            let font = FontId::proportional(size);
            painter.text(
                at + egui::Vec2::splat(1.0),
                Align2::CENTER_CENTER,
                what,
                font.clone(),
                Color32::from_black_alpha(180),
            );
            painter.text(
                at,
                Align2::CENTER_CENTER,
                what,
                font,
                Color32::from_gray(235),
            );
        };
        let Some((visit, _)) = self.here.as_deref() else {
            let what = match (&self.problem, self.goal()) {
                (Some(problem), _) => problem.as_str(),
                (None, None) => "Start with `ferron lighting view --file world.glb`",
                (None, Some(_)) => "Building the place ...",
            };
            text(middle, what, 15.0);
            return;
        };
        if !self.holds {
            // Not in the middle, where one looks.
            let low = middle + egui::vec2(0.0, 0.3 * painter.clip_rect().height());
            text(low, "Click to walk around", 15.0);
            return;
        }
        painter.circle(
            middle,
            2.2,
            Color32::from_white_alpha(210),
            Stroke::new(1.0, Color32::from_black_alpha(150)),
        );
        if let Some(offer) = visit.seen().and_then(|seen| visit.offer(&seen)) {
            text(
                middle + egui::Vec2::new(0.0, 26.0),
                &format!("E  {offer}"),
                13.0,
            );
        }
        if visit.has_no_room() {
            text(
                middle - egui::Vec2::new(0.0, 26.0),
                "A fire needs level ground and more room",
                13.0,
            );
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        section_label(ui, "PICTURE");
        ui.horizontal(|ui| {
            for (name, way) in [("Live", Method::Live), ("Exact, at rest", Method::Exact)] {
                if chip(ui, name, self.now.way == way) && self.now.way != way {
                    self.now.way = way;
                    self.cut = true;
                }
            }
        });
        if self.now.way == Method::Live {
            self.choice.switch(ui, &mut self.now.raw);
        }
        ui.horizontal(|ui| {
            checkbox(ui, &mut self.now.glare, "Glare in the eye");
            checkbox(ui, &mut self.now.night, "Night vision");
        });
        let mut quick = self.now.mouse * 1000.0;
        if labeled_slider(ui, "Mouse", &mut quick, 0.5..=6.0, true) {
            self.now.mouse = quick / 1000.0;
        }
        let Some((visit, show)) = self.here.as_deref_mut() else {
            return;
        };
        if !visit.place.views.is_empty() {
            section_label(ui, "GO TO");
            let mut go = None;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
                ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
                for (name, _) in &visit.place.views {
                    if chip(ui, name, false) {
                        go = Some(*name);
                    }
                }
            });
            if let Some(name) = go {
                self.go_to(name);
                return;
            }
        }
        Self::show_time(&mut visit.weather, ui);
        Self::show_place(visit, ui);
        Self::show_facts(show, visit, ui);
    }

    fn hint(&self) -> &'static str {
        if self.holds {
            "WASD Walk · Shift Run · Space Jump · C Crouch · E Use or Take · LMB Throw · F Torch · G Camp Fire · 1-4 Ball · Scroll Zoom · Esc Let Go"
        } else {
            "Click Walk Around · H Hide UI"
        }
    }

    fn draw(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.make(&target);
        let kind = self.sight();
        let is_new = std::mem::take(&mut self.cut);
        let Some((visit, show)) = self.here.as_deref_mut() else {
            Self::clear(&mut target);
            return Ok(());
        };
        if is_new {
            show.cut();
        }
        show.holds_size = self.holds_size;
        visit.follow_air(target.patient)?;
        let choice = (!self.now.raw).then_some(&mut self.choice);
        show.draw(&mut target, canvas, visit, kind, choice, self.now.way)
    }

    fn redraw(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        Self::clear(&mut target);
        if let Some((visit, show)) = self.here.as_deref_mut() {
            show.show(&mut target, canvas, visit.person.eye(), 0.0);
        }
        Ok(())
    }

    fn hold_size(&mut self) {
        self.holds_size = true;
    }

    fn steps(&self) -> &[(&'static str, f64)] {
        (self.here.as_deref()).map_or(&[], |(_, show)| show.times())
    }

    fn dump(&self, out: &mut String) {
        use std::fmt::Write as _;
        // Writing to a String cannot fail.
        let _ = writeln!(out, "walks: {}", self.holds);
        let _ = writeln!(out, "picture: {:?}", self.now);
        if let Some((visit, _)) = self.here.as_deref() {
            for line in visit.dump() {
                let _ = writeln!(out, "{line}");
            }
        }
    }
}
