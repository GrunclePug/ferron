//! The solar system in 3D at its true scale, on real dates.

mod facts;
mod pilot;

use std::fmt::Write as _;
use std::ops::RangeInclusive;
use std::time::{Duration, Instant};

use anyhow::Result;
use egui::{Align2, Color32, FontId, Painter, Pos2, RichText, Shape, Stroke};
use ferron_core::glam::DVec3;
use ferron_gpu::{GpuContext, Pace};
use ferron_space::solar::{
    BODY_EARTH, BODY_EUROPA, BODY_IO, BODY_MARS, BODY_MERCURY, BODY_MOON, BODY_SUN, YEAR_S,
};
use ferron_space::volume::almanac::Stretch;
use ferron_space::volume::bodies::{BODIES, NAMES, on_surface};
use ferron_space::volume::eclipses::{
    Eclipse, Kind, Of, center_of_shadow, eclipse_at, next_eclipse,
};
use ferron_space::volume::orbits::{Orbit, parent};
use ferron_space::volume::picture::Look;
use ferron_space::volume::presets::{Gaze, Preset, Stand, presets};
use ferron_space::volume::{Almanac, Date, Moment, Picture, View};
use ferron_view::agx::AgxPresentPass;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use self::pilot::Pilot;
use super::light3d::rows;
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::widgets::{card_frame, checkbox, chip, exact_slider, section_label, short};

const HINT: &str = "Drag Orbit · Shift+Drag Look aside · Scroll Closer · Shift+Scroll Lens · Click Go there · Space Play · H Hide UI";

/// A frame may keep the graphics card busy for this many milliseconds.
const PIECE: f64 = 6.0;

/// After the last change, the picture stays small if it has to be, for this long.
const HURRY: Duration = Duration::from_millis(250);

/// The picture may be this many times smaller than the canvas while things move.
const COARSEST: u32 = 8;

/// After this many samples nothing changes that could be seen, so the graphics card rests.
const ENOUGH: u32 = 512;

/// Exposures in stops, from the Sun's own disc to the red Moon and further.
const STOPS: RangeInclusive<f64> = -18.0..=20.0;

/// How much time passes in a second.
const SPEEDS: [(f64, &str); 6] = [
    (1.0, "1 s/s"),
    (60.0, "1 min/s"),
    (3600.0, "1 h/s"),
    (86_400.0, "1 day/s"),
    (864_000.0, "10 days/s"),
    (YEAR_S, "1 year/s"),
];

/// Those on whose ground one can stand.
const SOLID: [usize; 6] = [
    BODY_EARTH,
    BODY_MOON,
    BODY_MERCURY,
    BODY_MARS,
    BODY_IO,
    BODY_EUROPA,
];

/// Colours of the orbits and names.
const COLOURS: [[u8; 3]; BODIES] = [
    [255, 226, 150],
    [190, 178, 166],
    [240, 214, 160],
    [120, 180, 255],
    [200, 204, 212],
    [240, 130, 92],
    [230, 190, 150],
    [240, 224, 120],
    [206, 214, 224],
    [236, 212, 160],
    [150, 226, 232],
    [110, 146, 255],
];

/// A scene in the Space tab.
const fn scene(slug: &'static str, label: &'static str, title: &'static str) -> Scene {
    Scene {
        slug,
        tab: "Space",
        label,
        title,
        badge: "SPACE IN 3D",
        keys: &[],
    }
}

/// In the order of [`presets`].
static SCENES: [Scene; 10] = [
    scene("space3d-system", "Planets 3D", "The Planets at True Scale"),
    scene("space3d-earthrise", "Earthrise", "Earthrise, December 1968"),
    scene("space3d-shadow", "Eclipse 1999", "The Moon's Shadow, 1999"),
    scene(
        "space3d-totality",
        "Eclipse 2026",
        "The Sun behind the Moon",
    ),
    scene("space3d-redmoon", "Red Moon", "The Moon in Shadow"),
    scene(
        "space3d-ring",
        "Ring of Sunsets",
        "That Eclipse from the Moon",
    ),
    scene("space3d-crescent", "Earthshine", "Light from the Earth"),
    scene("space3d-transit", "Venus Transit", "Venus before the Sun"),
    scene(
        "space3d-jupiter",
        "Jupiter and Io",
        "Io's Shadow on Jupiter",
    ),
    scene("space3d-saturn", "Saturn's Rings", "Saturn from Up Close"),
];

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SkySetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    /// Start of the random numbers.
    pub seed: Option<u32>,
    /// When, in Universal Time.
    pub date: Option<Date>,
    /// Latitude and longitude in degrees of a place on the Earth to stand on.
    pub place: Option<[f64; 2]>,
}

/// What the user can change apart from the time and the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    stops: f64,
    names: bool,
    orbits: bool,
    /// Whether to draw where the middle of the Moon's shadow goes.
    path: bool,
    playing: bool,
    /// An entry of [`SPEEDS`].
    speed: usize,
    backwards: bool,
}

/// What lives on the graphics card.
struct Bench {
    picture: Picture,
    pace: Pace,
    present: AgxPresentPass,
    /// The last picture that was finished.
    shown: Option<wgpu::BindGroup>,
    /// Whether that is the one that the picture has now.
    fresh: bool,
}

/// An eclipse, and the way of the middle of the shadow over the ground, seen from the middle of the
/// Earth in its own axes.
struct Dark {
    eclipse: Eclipse,
    path: Vec<DVec3>,
}

/// The scenes, with a camera and a clock.
pub struct Space3d {
    setup: SkySetup,
    scene: usize,
    now: Choices,
    look: Look,
    seed: u32,
    pilot: Pilot,
    almanac: Almanac,
    /// The moment to show. The almanac follows.
    moment: Moment,
    view: Option<View>,
    dark: Option<Dark>,
    /// What the exposure moves to during a flight.
    stops_to: Option<f64>,
    /// The date as the user types it.
    typed: String,
    /// Where a button went down, as long as the pointer stays there.
    click: Option<(f64, f64)>,
    hold: Option<MouseButton>,
    /// Whether the view is an old one.
    changed: bool,
    /// Whether the picture shows an old view.
    outdated: bool,
    moved: Option<Instant>,
    problem: Option<String>,
    /// Created by the first draw.
    bench: Option<Bench>,
}

fn preset(scene: usize) -> Preset {
    presets()[scene]
}

impl Space3d {
    pub fn new(setup: SkySetup) -> Self {
        let own = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        let preset = preset(scene);
        let mut space = Self {
            setup,
            scene,
            now: Self::choices(&preset),
            look: preset.look,
            seed: 0,
            pilot: Pilot::new(preset.stand, preset.gaze, preset.field),
            almanac: Almanac::new(),
            moment: Moment::from(preset.date),
            view: None,
            dark: None,
            stops_to: None,
            typed: String::new(),
            click: None,
            hold: None,
            changed: true,
            outdated: true,
            moved: None,
            problem: None,
            bench: None,
        };
        space.start();
        space
    }

    fn choices(preset: &Preset) -> Choices {
        let system = preset.slug == "system";
        Choices {
            stops: preset.stops,
            names: system,
            orbits: system,
            path: preset.slug == "shadow",
            playing: false,
            speed: if system { 4 } else { 1 },
            backwards: false,
        }
    }

    /// Put the scene back to how it starts.
    fn start(&mut self) {
        let own = self.setup.scene == Some(SCENES[self.scene].slug);
        let setup = if own { self.setup } else { SkySetup::default() };
        let mut preset = preset(self.scene);
        if let Some(date) = setup.date {
            preset.date = date;
        }
        if let Some(place) = setup.place {
            preset.stand = Stand::Ground {
                body: BODY_EARTH,
                place,
                height: 0.01,
            };
        }
        self.now = Self::choices(&preset);
        self.look = preset.look;
        self.seed = setup.seed.unwrap_or(0);
        self.pilot = Pilot::new(preset.stand, preset.gaze, preset.field);
        self.moment = Moment::from(preset.date).in_range();
        self.dark = None;
        self.stops_to = None;
        self.typed.clear();
        self.click = None;
        self.hold = None;
        self.problem = None;
        self.changed = true;
    }

    /// Follow the clock and the camera with everything that depends on them.
    fn refresh(&mut self) {
        if !std::mem::take(&mut self.changed) && self.view.is_some() {
            return;
        }
        if self.dark.is_none() && self.view.is_none() {
            self.find_dark();
        }
        if let Err(error) = self.almanac.go_to(self.moment) {
            self.problem = Some(error.to_string());
            self.now.playing = false;
        }
        self.view = Some(View::new(&self.almanac, self.pilot.camera(&self.almanac)));
        self.outdated = true;
        // An eclipse is over after some hours.
        if let Some(dark) = &self.dark
            && (self.moment.0 - dark.eclipse.greatest.0).abs() > 6.0 * 3600.0
        {
            self.dark = None;
        }
    }

    /// The eclipse that goes on now, if there is one.
    fn find_dark(&mut self) {
        for of in [Of::Sun, Of::Moon] {
            match eclipse_at(&mut self.almanac, of, self.moment) {
                Ok(Some(eclipse)) => {
                    self.set_dark(eclipse);
                    return;
                }
                Ok(None) => {}
                Err(error) => self.problem = Some(error.to_string()),
            }
        }
    }

    fn set_dark(&mut self, eclipse: Eclipse) {
        let mut path = Vec::new();
        if eclipse.of == Of::Sun {
            const HALF: f64 = 2.5 * 3600.0;
            let (from, to) = (eclipse.greatest.0 - HALF, eclipse.greatest.0 + HALF);
            if let Ok(stretch) = Stretch::new(&mut self.almanac, Moment(from), Moment(to), 30) {
                path = (0..=600)
                    .map(|i| Moment(from + (to - from) * f64::from(i) / 600.0))
                    .filter_map(|moment| center_of_shadow(&stretch.at(moment), moment))
                    .map(|[latitude, longitude]| on_surface(BODY_EARTH, latitude, longitude, 0.0))
                    .collect();
            }
        }
        self.dark = Some(Dark { eclipse, path });
    }

    /// Jump to the next eclipse, or back to the last one, and look at it.
    fn jump_to_eclipse(&mut self, of: Of, back: bool) {
        let eclipse = match next_eclipse(&mut self.almanac, of, self.moment, back) {
            Ok(eclipse) => eclipse,
            Err(error) => {
                self.problem = Some(error.to_string());
                return;
            }
        };
        self.moment = eclipse.greatest.in_range();
        if let Err(error) = self.almanac.go_to(self.moment) {
            self.problem = Some(error.to_string());
        }
        self.set_dark(eclipse);
        if let Err(error) = self.almanac.go_to(self.moment) {
            self.problem = Some(error.to_string());
        }
        self.now.playing = false;
        self.stops_to = None;
        let total = eclipse.kind == Kind::Total;
        let on_earth = matches!(
            self.pilot.stand,
            Stand::Ground {
                body: BODY_EARTH,
                ..
            }
        );
        let ground = Stand::Ground {
            body: BODY_EARTH,
            place: eclipse.place,
            height: 0.01,
        };
        let (stand, gaze, field, stops) = match (of, on_earth) {
            (Of::Sun, true) => {
                let stops = if total { 5.5 } else { -14.4 };
                (ground, Gaze::Body(BODY_SUN), 3.2, stops)
            }
            (Of::Moon, true) => {
                let stops = if total { 14.0 } else { 2.0 };
                (ground, Gaze::Body(BODY_MOON), 0.85, stops)
            }
            (Of::Sun, false) => {
                let stand = Pilot::above_the_day(BODY_EARTH, &self.almanac, 45_000.0);
                (stand, Gaze::Body(BODY_EARTH), 18.5, 0.6)
            }
            (Of::Moon, false) => {
                let stand = Pilot::before_the_moon(BODY_MOON, &self.almanac);
                let stops = if total { 14.0 } else { 2.0 };
                (stand, Gaze::Body(BODY_MOON), 30.0, stops)
            }
        };
        self.now.path = of == Of::Sun;
        self.pilot.stand_at(stand, gaze, field);
        self.now.stops = stops;
        self.look.steps = 16;
        self.changed = true;
    }

    /// Go to another moment.
    fn go_to(&mut self, moment: Moment) {
        self.moment = moment.in_range();
        self.changed = true;
    }

    /// Fly to a body, or turn to it from the ground.
    fn go_there(&mut self, body: usize) {
        if self.pilot.is_on_ground() {
            self.pilot.look_at(body);
        } else {
            self.pilot.fly_to(body, &self.almanac);
        }
        self.stops_to = self.view.as_ref().map(|view| fitting_stops(view, body));
        self.changed = true;
    }

    /// The body under a place on the canvas. Small ones are easier to hit than they look.
    fn under(&self, canvas: &Canvas, (x, y): (f64, f64)) -> Option<usize> {
        let view = self.view.as_ref()?;
        let height = f64::from(canvas.height);
        let mut found: Option<(f64, usize)> = None;
        for body in 0..BODIES {
            let away = view.bodies[body].away;
            let Some(at) = place_on(view, canvas, away) else {
                continue;
            };
            let size = view.size_of(body) / view.camera.field * height;
            let off = libm::hypot(f64::from(at.x) - x, f64::from(at.y) - y);
            // The closest one of those that are right under the pointer, or else the nearest by.
            let rank = if off <= size {
                away.length()
            } else if off < 14.0 {
                1e12 * (1.0 + off)
            } else {
                continue;
            };
            if found.is_none_or(|(before, _)| rank < before) {
                found = Some((rank, body));
            }
        }
        found.map(|(_, body)| body)
    }

    /// Draw some of the picture, for one frame.
    fn trace(&mut self, target: &mut Target<'_>, canvas: &Canvas) -> Result<()> {
        let gpu = target.gpu;
        let full = [canvas.width, canvas.height];
        if self.bench.is_none() {
            let mut picture = Picture::new(gpu, full[0], full[1])?;
            picture.set_seed(self.seed);
            self.bench = Some(Bench {
                picture,
                pace: Pace::new(gpu, PIECE, 1, 1 << 14, 1 << 15),
                present: AgxPresentPass::new(gpu, target.format),
                shown: None,
                fresh: false,
            });
            self.outdated = true;
        }
        let (Some(bench), Some(view)) = (&mut self.bench, &self.view) else {
            return Ok(());
        };
        let picture = &mut bench.picture;
        if self.outdated {
            self.moved = Some(canvas.now);
        }
        let hurry = !target.patient
            && self
                .moved
                .is_some_and(|moved| canvas.now.duration_since(moved) < HURRY);
        // On a slow graphics card, a picture takes some frames. It is finished first, so that
        // there is something to see.
        let busy = hurry && picture.samples() == 0 && bench.shown.is_some() && !bench.fresh;
        let size = if hurry {
            smaller(full, bench.pace.size(0))
        } else {
            full
        };
        let resting = !hurry && picture.size() != full;
        if (self.outdated && !busy) || resting {
            picture.resize(gpu, size[0], size[1])?;
            picture.show(view, &self.look);
            bench.fresh = false;
            self.outdated = false;
        }
        if picture.samples() >= ENOUGH {
            return Ok(());
        }
        if target.patient {
            // One sample for each frame, however fast the graphics card is.
            loop {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                bench.pace.start(&mut encoder);
                let piece = picture.encode(gpu, &mut encoder, bench.pace.size(0));
                bench.pace.stop(&mut encoder, 0, piece.pixels);
                gpu.queue.submit(Some(encoder.finish()));
                bench.pace.wait(gpu)?;
                if piece.whole {
                    break;
                }
            }
            bench.develop(gpu, target.encoder);
            return Ok(());
        }
        bench.pace.start(target.encoder);
        let [width, height] = picture.size();
        let (budget, mut done) = (bench.pace.size(0), 0);
        while done == 0 || done < budget {
            let piece = bench
                .picture
                .encode(gpu, target.encoder, budget.saturating_sub(done));
            done += piece.pixels;
            let last = budget.saturating_sub(done) < width * height;
            if piece.whole && (last || bench.picture.samples() >= ENOUGH) {
                bench.develop(gpu, target.encoder);
                if bench.picture.samples() >= ENOUGH {
                    break;
                }
            }
        }
        bench.pace.stop(target.encoder, 0, done);
        Ok(())
    }

    fn present(&self, target: Target<'_>) {
        if let Some(bench) = &self.bench
            && let Some(shown) = &bench.shown
        {
            let exposure = libm::exp2(self.now.stops) as f32;
            bench.present.encode(
                target.gpu,
                target.encoder,
                shown,
                target.view,
                exposure,
                None,
            );
        }
    }

    fn time_controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "TIME");
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("{} UT", self.moment.date()))
                    .monospace()
                    .size(12.5),
            );
        });
        ui.horizontal(|ui| {
            let text = if self.now.playing { "Pause" } else { "Play" };
            if chip(ui, text, self.now.playing) {
                self.now.playing = !self.now.playing;
            }
            checkbox(ui, &mut self.now.backwards, "Backwards");
            for (text, days) in [("-1 day", -1.0), ("+1 day", 1.0)] {
                if ui.small_button(text).clicked() {
                    self.go_to(Moment(self.moment.0 + days * 86_400.0));
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
            ui.spacing_mut().button_padding = egui::Vec2::new(4.0, 2.2);
            for (index, (_, name)) in SPEEDS.iter().enumerate() {
                if chip(ui, name, self.now.speed == index) {
                    self.now.speed = index;
                }
            }
        });
        ui.horizontal(|ui| {
            let field = egui::TextEdit::singleline(&mut self.typed)
                .hint_text("2026-08-12 17:46")
                .desired_width(120.0);
            let field = ui.add(field);
            let enter = field.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
            if ui.small_button("Go").clicked() || enter {
                match self.typed.trim().parse::<Date>() {
                    Ok(date) => {
                        self.go_to(Moment::from(date));
                        self.view = None;
                        self.dark = None;
                        self.problem = None;
                    }
                    Err(error) => self.problem = Some(error.to_string()),
                }
            }
        });
        section_label(ui, "ECLIPSES");
        ui.horizontal(|ui| {
            for (name, of) in [("Sun", Of::Sun), ("Moon", Of::Moon)] {
                ui.label(RichText::new(name).size(11.0));
                if ui.small_button("Last").clicked() {
                    self.jump_to_eclipse(of, true);
                }
                if ui.small_button("Next").clicked() {
                    self.jump_to_eclipse(of, false);
                }
            }
        });
        if let Some(dark) = &self.dark {
            ui.label(RichText::new(facts::title(&dark.eclipse)).size(10.5));
        }
    }

    fn camera_controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "LOOK AT");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
            ui.spacing_mut().button_padding = egui::Vec2::new(4.5, 2.2);
            for (body, name) in NAMES.iter().enumerate() {
                if chip(ui, name, self.pilot.subject() == body) {
                    self.go_there(body);
                }
            }
        });
        let body = self.pilot.stand.body();
        let ground = self.pilot.is_on_ground();
        if SOLID.contains(&body) {
            ui.horizontal(|ui| {
                if chip(ui, "In space", !ground) && ground {
                    self.pilot.land(false, &self.almanac);
                    self.stops_to = self.view.as_ref().map(|view| fitting_stops(view, body));
                    self.changed = true;
                }
                let text = format!("On the ground of {}", NAMES[body]);
                if chip(ui, &text, ground) && !ground && !self.pilot.is_flying() {
                    self.pilot.land(true, &self.almanac);
                    self.stops_to = self.view.as_ref().map(|view| fitting_stops(view, body));
                    self.changed = true;
                }
            });
        }
        if let Stand::Ground { place, height, .. } = &mut self.pilot.stand {
            ui.horizontal(|ui| {
                let [latitude, longitude] = place;
                let north = egui::DragValue::new(latitude).range(-89.9..=89.9);
                let east = egui::DragValue::new(longitude).range(-360.0..=360.0);
                self.changed |= ui
                    .add(north.speed(0.05).max_decimals(3).suffix("° N"))
                    .changed();
                self.changed |= ui
                    .add(east.speed(0.05).max_decimals(3).suffix("° E"))
                    .changed();
                let up = egui::DragValue::new(height).range(0.002..=1e5);
                self.changed |= ui
                    .add(up.speed(0.1).max_decimals(3).suffix(" km up"))
                    .changed();
            });
        }
        let field = &mut self.pilot.field;
        self.changed |= exact_slider(ui, "Lens (degrees)", field, 0.02..=110.0, true, short);
    }

    fn picture_controls(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "PICTURE");
        let stops = &mut self.now.stops;
        if exact_slider(ui, "Exposure (stops)", stops, STOPS, false, |stops| {
            format!("{stops:.1}")
        }) {
            self.stops_to = None;
        }
        let before = self.look;
        let look = &mut self.look;
        exact_slider(ui, "Stars", &mut look.stars, 0.0..=1e6, true, short);
        exact_slider(ui, "Glare", &mut look.glare, 0.0..=1.0, true, short);
        exact_slider(
            ui,
            "Volcanic dust",
            &mut look.dust.0,
            0.0..=0.3,
            true,
            short,
        );
        ui.horizontal(|ui| {
            checkbox(ui, &mut look.corona, "Corona");
            checkbox(ui, &mut self.now.names, "Names");
            checkbox(ui, &mut self.now.orbits, "Orbits");
            if self.dark.as_ref().is_some_and(|dark| !dark.path.is_empty()) {
                checkbox(ui, &mut self.now.path, "Path");
            }
        });
        self.outdated |= self.look != before;
    }

    fn rows(&self) -> Vec<(&'static str, String)> {
        let Some(view) = &self.view else {
            return Vec::new();
        };
        facts::of_view(
            view,
            &self.almanac,
            &self.pilot.stand,
            self.pilot.subject(),
            self.dark.as_ref().map(|dark| &dark.eclipse),
        )
    }

    fn paint_orbits(&self, view: &View, painter: &Painter, canvas: &Canvas) {
        let places = self.almanac.places();
        for (body, [r, g, b]) in COLOURS.into_iter().enumerate() {
            let Some(orbit) = Orbit::of(&places, body) else {
                continue;
            };
            let middle = places[orbit.around].at - view.camera.place;
            let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(r, g, b, 80));
            let line = orbit
                .points(160)
                .map(|point| place_on(view, canvas, middle + point));
            paint_line(painter, line, stroke);
        }
    }

    fn paint_path(&self, view: &View, path: &[DVec3], painter: &Painter, canvas: &Canvas) {
        let earth = &view.bodies[BODY_EARTH];
        let on_canvas = |point: &DVec3| {
            let point = earth.turn * *point;
            let away = earth.away + point;
            // Not through the Earth.
            (point.dot(away) < 0.0)
                .then(|| place_on(view, canvas, away))
                .flatten()
        };
        let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 196, 90, 150));
        paint_line(painter, path.iter().map(on_canvas), stroke);
        if let Some([latitude, longitude]) =
            center_of_shadow(&self.almanac.places(), self.almanac.moment())
            && let Some(at) = on_canvas(&on_surface(BODY_EARTH, latitude, longitude, 0.0))
        {
            painter.circle_stroke(at, 4.0, Stroke::new(1.0, Color32::from_rgb(255, 196, 90)));
        }
    }

    fn paint_names(&self, view: &View, painter: &Painter, canvas: &Canvas) {
        let mut taken: Vec<Pos2> = Vec::new();
        for body in names_first() {
            let seen = &view.bodies[body];
            let size = view.size_of(body) / view.camera.field * f64::from(canvas.height);
            let own = self.pilot.is_on_ground() && self.pilot.stand.body() == body;
            // What fills the picture needs no name, and what is behind something else isn't there.
            let hidden = (0..BODIES).any(|other| {
                let front = view.bodies[other].away;
                front.length() < seen.away.length()
                    && front.angle_between(seen.away) < view.size_of(other)
            });
            if own || hidden || size > 0.3 * f64::from(canvas.height) {
                continue;
            }
            let Some(at) = place_on(view, canvas, seen.away) else {
                continue;
            };
            let free = taken.iter().all(|other| {
                let away = *other - at;
                away.x.abs() > 45.0 || away.y.abs() > 12.0
            });
            if !free {
                continue;
            }
            taken.push(at);
            let [r, g, b] = COLOURS[body];
            painter.text(
                at + egui::Vec2::new(size as f32 + 6.0, -6.0),
                Align2::LEFT_CENTER,
                NAMES[body],
                FontId::proportional(11.0),
                Color32::from_rgba_unmultiplied(r, g, b, 220),
            );
        }
    }
}

/// Planets have their names before moons do.
fn names_first() -> impl Iterator<Item = usize> {
    let moon = |body: &usize| parent(*body).is_some_and(|around| around != BODY_SUN);
    let planets = (0..BODIES).filter(move |body| !moon(body));
    planets.chain((0..BODIES).filter(move |body| moon(body)))
}

/// Draw a line through points, with gaps where there are none.
fn paint_line(painter: &Painter, points: impl Iterator<Item = Option<Pos2>>, stroke: Stroke) {
    let far = 20_000.0;
    let mut line = Vec::new();
    let end = |line: &mut Vec<Pos2>| {
        if line.len() > 1 {
            painter.add(Shape::line(std::mem::take(line), stroke));
        }
        line.clear();
    };
    for point in points {
        match point {
            Some(at) if at.x.abs() < far && at.y.abs() < far => line.push(at),
            _ => end(&mut line),
        }
    }
    end(&mut line);
}

/// Where something is on the canvas, by its place from the camera.
fn place_on(view: &View, canvas: &Canvas, away: DVec3) -> Option<Pos2> {
    let (at, _) = view.camera.project(away)?;
    let half = 0.5 * f64::from(canvas.height);
    Some(Pos2::new(
        (0.5 * f64::from(canvas.width) + half * at.x) as f32,
        (half - half * at.y) as f32,
    ))
}

/// An exposure that shows the lit side of a body well.
fn fitting_stops(view: &View, body: usize) -> f64 {
    let bright = view.brightness_of(body);
    (-0.3 - libm::log2(bright)).clamp(*STOPS.start(), *STOPS.end())
}

/// The size of a picture that has no more pixels than there is time for.
fn smaller(full: [u32; 2], pixels: u32) -> [u32; 2] {
    (1..=COARSEST)
        .map(|by| full.map(|side| side.div_ceil(by).max(1)))
        .find(|[width, height]| width * height <= pixels)
        .unwrap_or(full.map(|side| side.div_ceil(COARSEST).max(1)))
}

impl Bench {
    /// Turn the samples so far into the picture that is shown.
    fn develop(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.picture.encode_picture(gpu, encoder);
        if !self.fresh || self.shown.is_none() {
            self.shown = Some(self.present.create_bind_group(gpu, self.picture.view()));
            self.fresh = true;
        }
    }
}

impl Simulation for Space3d {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.hold = None;
        self.click = None;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.start();
        self.view = None;
        if let Some(bench) = &mut self.bench {
            bench.picture.set_seed(self.seed);
            bench.pace.slow_down();
        }
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button,
                pressed: true,
            } => {
                self.hold = Some(button);
                self.click = canvas.cursor.filter(|_| button == MouseButton::Left);
            }
            Input::Button { pressed: false, .. } => {
                self.hold = None;
                if let Some(at) = self.click.take()
                    && let Some(body) = self.under(canvas, at)
                    && body != self.pilot.subject()
                {
                    self.go_there(body);
                }
            }
            Input::Cursor(x, y) => {
                if let Some((from_x, from_y)) = self.click {
                    if libm::hypot(x - from_x, y - from_y) <= 3.0 {
                        return;
                    }
                    self.click = None;
                }
                if let (Some(button), Some((from_x, from_y))) = (self.hold, canvas.cursor) {
                    let height = f64::from(canvas.height);
                    let aside = canvas.shift || button != MouseButton::Left;
                    let (right, down) = ((x - from_x) / height, (y - from_y) / height);
                    self.pilot.drag(right, down, aside, &self.almanac);
                    self.changed = true;
                }
            }
            Input::Scroll(lines) => {
                self.pilot.zoom(f64::from(lines), canvas.shift);
                self.changed = true;
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => {
                self.now.playing = !self.now.playing;
            }
            Input::Key(KeyCode::BracketRight) => {
                self.now.speed = (self.now.speed + 1).min(SPEEDS.len() - 1);
            }
            Input::Key(KeyCode::BracketLeft) => {
                self.now.speed = self.now.speed.saturating_sub(1);
            }
            Input::Key(KeyCode::Equal | KeyCode::NumpadAdd) => {
                self.now.stops = (self.now.stops + 0.5).min(*STOPS.end());
                self.stops_to = None;
            }
            Input::Key(KeyCode::Minus | KeyCode::NumpadSubtract) => {
                self.now.stops = (self.now.stops - 0.5).max(*STOPS.start());
                self.stops_to = None;
            }
            _ => {}
        }
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        let dt = f64::from(dt);
        if self.now.playing {
            let way = if self.now.backwards { -dt } else { dt };
            self.go_to(Moment(self.moment.0 + way * SPEEDS[self.now.speed].0));
        }
        self.changed |= self.pilot.step(dt);
        if let Some(to) = self.stops_to {
            // As fast as the flight.
            let step = to - self.now.stops;
            self.now.stops += step * (1.0 - libm::exp(-2.0 * dt));
            if step.abs() < 0.01 {
                self.now.stops = to;
                self.stops_to = None;
            }
        }
        self.refresh();
    }

    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let Some(view) = &self.view else {
            return;
        };
        if self.now.orbits {
            self.paint_orbits(view, painter, canvas);
        }
        if self.now.path
            && let Some(dark) = &self.dark
        {
            self.paint_path(view, &dark.path, painter, canvas);
        }
        if self.now.names {
            self.paint_names(view, painter, canvas);
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        ui.label(RichText::new(preset(self.scene).about).size(10.5));
        self.time_controls(ui);
        self.camera_controls(ui);
        self.picture_controls(ui);
        if let Some(problem) = &self.problem {
            ui.label(RichText::new(problem).size(10.5));
        }
        section_label(ui, "KNOWN AND MEASURED");
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            rows(ui, &self.rows());
        });
    }

    fn hint(&self) -> &'static str {
        HINT
    }

    fn draw(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.refresh();
        self.trace(&mut target, canvas)?;
        self.present(target);
        Ok(())
    }

    fn redraw(&mut self, target: Target<'_>, _canvas: &Canvas) -> Result<()> {
        self.present(target);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "sky: {:?}", self.now);
        let _ = writeln!(out, "look: {:?} seed {}", self.look, self.seed);
        let _ = writeln!(out, "pilot: {:?}", self.pilot);
        let _ = writeln!(out, "moment: {} ({})", self.moment.0, self.moment.date());
        if let Some(view) = &self.view {
            let _ = writeln!(out, "camera: {:?}", view.camera);
            let _ = writeln!(out, "sunlight: {}", view.sunlight);
        }
        for (name, value) in self.rows() {
            let _ = writeln!(out, "{name}: {value}");
        }
        let samples = self.bench.as_ref().map_or(0, |b| b.picture.samples());
        let _ = writeln!(out, "samples: {samples}");
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    #[test]
    fn the_names_belong_to_the_scenes() {
        let presets = presets();
        assert_eq!(presets.len(), SCENES.len());
        for (scene, preset) in SCENES.iter().zip(&presets) {
            assert_eq!(scene.slug.strip_prefix("space3d-"), Some(preset.slug));
        }
    }

    #[test]
    fn pictures_get_smaller_when_time_is_short() {
        assert_eq!(smaller([1600, 900], 2_000_000), [1600, 900]);
        assert_eq!(smaller([1600, 900], 400_000), [800, 450]);
        assert_eq!(smaller([1600, 900], 100), [200, 113]);
    }

    /// In a window, a picture that moves is small if it has to be, and one that rests is as large
    /// as the canvas. Each frame does a piece of the work.
    #[test]
    fn a_window_shows_something_at_once() {
        const SIZE: [u32; 2] = [640, 400];
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("window"),
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let mut space = Space3d::new(SkySetup {
            scene: Some("space3d-shadow"),
            ..SkySetup::default()
        });
        let mut canvas = Canvas {
            width: SIZE[0],
            height: SIZE[1],
            cursor: None,
            shift: false,
            now: crate::studio::wall_now(),
        };
        let mut frame = |space: &mut Space3d| {
            canvas.now += Duration::from_millis(20);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let target = Target {
                gpu: &gpu,
                dlss: None,
                encoder: &mut encoder,
                view: &view,
                format,
                patient: false,
            };
            space.step(0.02, &canvas);
            space.draw(target, &canvas).expect("draws a frame");
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle().expect("the work ends");
            let bench = space.bench.as_ref().expect("made by the first frame");
            (bench.picture.size(), bench.picture.samples())
        };
        space.now.playing = true;
        for _ in 0..12 {
            frame(&mut space);
        }
        // Some whole picture is there, however slow this computer is.
        let picture = read_rgba8_texture(&gpu, &texture, SIZE[0], SIZE[1]).expect("reads it");
        assert!(picture.chunks(4).any(|pixel| pixel[2] > 100));
        space.now.playing = false;
        let frames = (0..400)
            .map(|_| frame(&mut space))
            .take_while(|(size, samples)| *size != SIZE || *samples == 0)
            .count();
        println!("{frames} frames until the first whole sample at rest");
        let (size, samples) = frame(&mut space);
        assert!(size == SIZE && samples > 0);
    }
}
