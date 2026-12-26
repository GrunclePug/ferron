//! Two black holes that circle each other and become one, with the sky bent by both, and the
//! gravitational wave that they make.

use std::f64::consts::TAU;
use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, Vec2};
use ferron_blackhole::merger::{Merger, Start};
use ferron_blackhole::pair::Watcher;
use ferron_blackhole::pair_tracer::{PairTracer, PairView, SmallDisks};
use ferron_blackhole::synchrotron::SUN_SECONDS;
use ferron_blackhole::visible_tracer::{Colours, Writes};
use ferron_core::glam::{DVec2, DVec3};
use winit::keyboard::KeyCode;

use super::shared::{
    APART, Facts, Film, HoleSetup, SPEED, WHITE, chips, duration, note, orbit, scene, show_facts,
    sky, stars,
};
use crate::studio::simulation::{Canvas, Input, Scene, Simulation, Target};
use crate::studio::view::View;
use crate::studio::widgets::{checkbox, chip, labeled_slider, section_label, short};

static SCENES: [Scene; 1] = [scene("hole-merger", "Merger", "Two Holes Become One")];

/// Masses of both together to give times for, in suns: about those of the first wave that was
/// measured, and of holes in the middle of galaxies.
const MASSES: [(&str, f64); 2] = [("65 suns", 65.0), ("10 million", 1e7)];

/// The largest spins that the formulas for the orbit are good for.
const MOST_SPIN: f64 = 0.95;

/// The longest time that the curve of the wave shows, in units of the mass.
const SHOWN: f64 = 3000.0;

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    seed: u32,
    /// Mass of the lighter hole over that of the heavier one.
    ratio: f64,
    /// Of the heavier hole first, with the angles between their axes and that of the orbit in
    /// degrees.
    spins: [f64; 2],
    tilts: [f64; 2],
    apart: f64,
    disks: bool,
    /// Temperature in kelvin where the disk of the heavier hole is the hottest.
    kelvin: f64,
    clouds: f64,
    sky: f64,
    exposure: f32,
    /// The angle that the height of the picture shows, in degrees.
    field: f64,
    /// Time that goes by in a second, in units of the mass.
    speed: f64,
    /// Which of the [`MASSES`] times are given for.
    mass: usize,
}

impl Choices {
    /// The holes at the start.
    fn start(&self) -> Start {
        let spin = |index: usize, side: f64| {
            let (sin, cos) = libm::sincos(self.tilts[index].to_radians());
            DVec3::new(side * sin, 0.0, cos) * self.spins[index]
        };
        Start {
            ratio: self.ratio,
            spins: [spin(0, 1.0), spin(1, -1.0)],
            apart: self.apart,
        }
    }
}

pub struct Pair {
    setup: HoleSetup,
    now: Choices,
    merger: Merger,
    /// Goes up with each other merger, so that the graphics card gets it.
    version: u32,
    /// Why the last choice has no merger.
    trouble: Option<String>,
    /// For the eye, in units of the mass.
    time: f64,
    view: View,
    paused: bool,
    /// Whether the pointer holds the curve of the wave.
    holding: bool,
    /// Created by the first draw, with the stars of a seed and a version of the merger.
    tracer: Option<(u32, u32, PairTracer)>,
    /// What is in its picture.
    drawn: Option<PairView>,
    film: Film,
}

fn choices(setup: HoleSetup) -> Choices {
    let setup = setup.of(&SCENES[0]);
    let spin = setup.spin.unwrap_or(0.6).clamp(-MOST_SPIN, MOST_SPIN);
    Choices {
        seed: setup.seed.unwrap_or(1),
        ratio: setup.ratio.unwrap_or(0.7),
        spins: [spin; 2],
        tilts: [0.0; 2],
        apart: setup.apart.unwrap_or(13.0),
        disks: true,
        kelvin: 5000.0,
        clouds: 0.5,
        sky: 2.0,
        exposure: 1.0,
        field: 42.0,
        speed: setup.speed.unwrap_or(40.0),
        mass: 0,
    }
}

fn camera() -> View {
    View::new(orbit(34.0, 0.0, 0.2, 42.0), 12.0..=300.0)
}

impl Pair {
    pub fn new(setup: HoleSetup) -> Self {
        let now = choices(setup);
        let safe = choices(HoleSetup::default());
        let made = Merger::new(&now.start());
        let trouble = made.as_ref().err().map(ToString::to_string);
        let merger = made
            .or_else(|_| Merger::new(&safe.start()))
            .expect("the merger that the scene starts with is possible");
        Self {
            setup,
            now,
            merger,
            version: 0,
            trouble,
            time: setup.of(&SCENES[0]).at.unwrap_or(0.0),
            view: camera(),
            paused: false,
            holding: false,
            tracer: None,
            drawn: None,
            film: Film::default(),
        }
    }

    /// Start with other holes.
    fn restart(&mut self) {
        match Merger::new(&self.now.start()) {
            Ok(merger) => {
                self.merger = merger;
                self.version += 1;
                self.trouble = None;
            }
            Err(error) => self.trouble = Some(error.to_string()),
        }
        self.time = 0.0;
    }

    /// Everything is over for the eye once the light and the wave have come to it.
    fn end(&self) -> f64 {
        self.merger.last() + self.view.away()
    }

    /// The wave as it passes the eye.
    fn wave(&self, time: f64) -> DVec2 {
        let to = self.view.on_the_ball();
        let right = (-to).cross(DVec3::Z).normalize();
        self.merger.wave(time - self.view.away(), to, right)
    }

    fn look(&self) -> PairView {
        let now = &self.now;
        let holes = self.merger.holes(self.time);
        let to = self.view.on_the_ball();
        // A little further away where nobody can stay.
        let eye = (0..20).find_map(|step| {
            let away = self.view.away() + f64::from(step);
            Watcher::at_rest(&holes, self.time, to * away)
        });
        PairView {
            eye: eye.expect("there is a place to stay that far away"),
            field: now.field.to_radians(),
            disks: now.disks.then_some(SmallDisks {
                kelvin: now.kelvin,
                roughness: now.clouds,
            }),
            white: WHITE,
            sky: Some(sky(now.sky)),
            fineness: 1.0,
        }
    }

    fn render(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let size = [canvas.width, canvas.height];
        let (gpu, seed) = (target.gpu, self.now.seed);
        if self.tracer.as_ref().is_none_or(|(made, ..)| *made != seed) {
            let stars = stars(gpu, seed);
            let made = PairTracer::new(gpu, size, &self.merger, stars, Colours::Eye);
            self.tracer = Some((seed, self.version, made.context("set up two holes")?));
            self.drawn = None;
        }
        let view = self.look();
        let (_, version, tracer) = self.tracer.as_mut().expect("created above if missing");
        if *version != self.version {
            tracer.follow(gpu, &self.merger);
            *version = self.version;
            self.drawn = None;
        }
        if tracer.size() != size {
            tracer.resize(gpu, size)?;
            self.drawn = None;
        }
        // Light that is still right doesn't have to be gathered again.
        if self.drawn != Some(view) {
            tracer.encode(gpu, target.encoder, &view, Writes::default());
            self.drawn = Some(view);
        }
        self.film
            .show(&mut target, tracer.picture(), self.now.exposure);
        Ok(())
    }

    /// Where the curve of the wave is, in physical pixels: left, top, width and height.
    fn curve(canvas: &Canvas) -> [f64; 4] {
        let (width, height) = (f64::from(canvas.width), f64::from(canvas.height));
        // The panel covers the right side of a wide canvas, and the hint is below.
        let free = if width >= 900.0 { width - 306.0 } else { width };
        let high = (0.16 * height).clamp(40.0, 150.0);
        [14.0, height - high - 48.0, free - 28.0, high]
    }

    /// Which times it shows.
    fn shown(&self) -> [f64; 2] {
        let from = self.view.away();
        let end = self.end();
        if end - from <= SHOWN {
            return [from, end];
        }
        let left = (self.time - 0.6 * SHOWN).clamp(from, end - SHOWN);
        [left, left + SHOWN]
    }

    /// Go to the time under the pointer.
    fn hold(&mut self, x: f64, canvas: &Canvas) {
        let [left, _, width, _] = Self::curve(canvas);
        let [from, to] = self.shown();
        let part = ((x - left) / width).clamp(0.0, 1.0);
        self.time = from + (to - from) * part;
    }

    /// What can be said about both holes now, as the light and the wave that arrive show them.
    fn facts(&self) -> Facts {
        let then = self.time - self.view.away();
        let second = MASSES[self.now.mass].1 * SUN_SECONDS;
        let orbit = self.merger.orbit(then);
        let joined = self.merger.joined(then);
        let mut facts: Facts = vec![];
        if joined < 0.5 {
            let (apart, speed) = (orbit.apart, orbit.speed);
            let turning = apart.cross(speed).length() / apart.length_squared();
            facts.push(("Apart", format!("{:.2} M", apart.length())));
            facts.push(("Against each other", format!("{:.3} c", speed.length())));
            facts.push(("An orbit takes", duration(TAU / turning * second)));
            let waves = 2.0 * turning / TAU / second;
            facts.push(("The wave has", frequency(waves)));
            let left = (self.merger.time - then) * second;
            facts.push(("Until they are one", duration(left)));
        } else {
            let (omega, lasts) = self.merger.remnant.ringing();
            facts.push(("It rings with", frequency(omega / TAU / second)));
            facts.push(("  and gets quiet in", duration(lasts * second)));
            let since = (then - self.merger.time) * second;
            facts.push(("One hole since", duration(since)));
        }
        let left = &self.merger.remnant;
        facts.push(("Mass that is left", format!("{:.4} M", left.mass)));
        facts.push(("  and its spin", format!("{:.3}", left.spin.length())));
        let suns = (1.0 - left.mass) * MASSES[self.now.mass].1;
        facts.push(("Gone with the wave", format!("{} suns", short(suns))));
        facts
    }
}

/// Hz, or shorter for slow waves.
fn frequency(hertz: f64) -> String {
    match hertz {
        size if size >= 1.0 => format!("{hertz:.1} Hz"),
        size if size >= 1e-3 => format!("{:.2} mHz", hertz * 1e3),
        _ => format!("{:.2} µHz", hertz * 1e6),
    }
}

impl Simulation for Pair {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, _scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.holding = false;
        if fresh {
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = choices(self.setup);
        self.view = camera();
        self.paused = false;
        self.restart();
        self.time = self.setup.of(&SCENES[0]).at.unwrap_or(0.0);
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.paused = !self.paused,
            Input::Key(KeyCode::KeyC) => self.time = 0.0,
            Input::Key(KeyCode::KeyD) => self.now.disks = !self.now.disks,
            Input::Key(KeyCode::KeyN) => self.now.seed = self.now.seed.wrapping_add(1),
            Input::Button { pressed: true, .. } => {
                let [left, top, width, height] = Self::curve(canvas);
                if let Some((x, y)) = canvas.cursor
                    && (left..=left + width).contains(&x)
                    && (top..=top + height).contains(&y)
                {
                    self.holding = true;
                    self.hold(x, canvas);
                } else {
                    self.view.input(input, canvas);
                }
            }
            Input::Button { pressed: false, .. } => {
                self.holding = false;
                self.view.input(input, canvas);
            }
            Input::Cursor(x, _) if self.holding => self.hold(x, canvas),
            _ => self.view.input(input, canvas),
        }
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        if !self.paused && !self.holding {
            self.time = (self.time + f64::from(dt) * self.now.speed).min(self.end());
        }
    }

    /// The wave through all of it, with a line at the time that is shown.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let ppp = painter.pixels_per_point();
        let [left, top, width, height] = Self::curve(canvas).map(|part| part as f32 / ppp);
        let rect = Rect::from_min_size(Pos2::new(left, top), Vec2::new(width, height));
        let back = Color32::from_rgba_unmultiplied(8, 10, 15, 176);
        painter.rect_filled(rect, 6.0, back);
        let grey = Color32::from_rgb(150, 163, 184);
        let font = FontId::proportional(10.5);
        let title = "The gravitational wave here, two ways of stretching. Drag to go to a time";
        let at = rect.min + Vec2::new(9.0, 6.0);
        painter.text(at, Align2::LEFT_TOP, title, font, grey);

        // The curve stays below the title.
        let room = Rect::from_min_max(rect.min + Vec2::new(0.0, 18.0), rect.max);
        let [from, to] = self.shown();
        // Two points for each pixel would show the same.
        let count = (rect.width() as usize).clamp(2, 4000);
        let colours = [
            Color32::from_rgb(98, 120, 158),
            Color32::from_rgb(255, 178, 92),
        ];
        let waves: Vec<(f64, DVec2)> = (0..=count)
            .map(|index| {
                let time = from + (to - from) * index as f64 / count as f64;
                (time, self.wave(time))
            })
            .collect();
        let heights = waves.iter().map(|(_, wave)| wave.abs().max_element());
        let most = 1.1 * heights.fold(1e-3, f64::max);
        let place = |time: f64, value: f64| {
            let part = ((time - from) / (to - from)) as f32;
            let up = (value / most) as f32;
            room.left_center() + Vec2::new(part * room.width(), 0.5 * up * -room.height())
        };
        let line = Stroke::new(1.0, Color32::from_rgb(44, 52, 68));
        painter.line_segment([place(from, 0.0), place(to, 0.0)], line);
        for (axis, colour) in [1, 0].into_iter().zip(colours) {
            let points = waves.iter().map(|(time, wave)| place(*time, wave[axis]));
            painter.add(Shape::line(points.collect(), Stroke::new(1.5, colour)));
        }
        if self.time >= from {
            let now = place(self.time, self.wave(self.time).x);
            let ends = [Pos2::new(now.x, rect.min.y), Pos2::new(now.x, rect.max.y)];
            painter.line_segment(ends, Stroke::new(1.0, grey));
            painter.circle_filled(now, 3.5, Color32::WHITE);
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        ui.horizontal(|ui| {
            let text = if self.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.paused = !self.paused;
            }
            if ui.button("Start over").clicked() {
                self.time = 0.0;
            }
        });
        chips(ui, |ui| {
            for (index, (name, _)) in MASSES.iter().enumerate() {
                if chip(ui, name, self.now.mass == index) {
                    self.now.mass = index;
                }
            }
        });
        show_facts(ui, &self.facts());

        let before = self.now.start();
        let now = &mut self.now;
        section_label(ui, "THE HOLES");
        labeled_slider(ui, "Mass ratio", &mut now.ratio, 0.1..=1.0, false);
        labeled_slider(ui, "Start apart", &mut now.apart, APART, false);
        for (index, [spin, tilt]) in [["Heavy spin", "  tilt (°)"], ["Light spin", "  tilt (°)"]]
            .into_iter()
            .enumerate()
        {
            let range = -MOST_SPIN..=MOST_SPIN;
            labeled_slider(ui, spin, &mut now.spins[index], range, false);
            labeled_slider(ui, tilt, &mut now.tilts[index], 0.0..=180.0, false);
        }
        if now.start() != before {
            self.restart();
        }
        if let Some(trouble) = &self.trouble {
            note(ui, trouble);
        }

        section_label(ui, "VIEW");
        let now = &mut self.now;
        checkbox(ui, &mut now.disks, "Disks");
        if now.disks {
            labeled_slider(ui, "Hottest (K)", &mut now.kelvin, 2500.0..=20_000.0, true);
            labeled_slider(ui, "Clouds", &mut now.clouds, 0.0..=1.0, false);
        }
        labeled_slider(ui, "Stars", &mut now.sky, 0.05..=20.0, true);
        labeled_slider(ui, "Exposure", &mut now.exposure, 0.05..=8.0, true);
        labeled_slider(ui, "Field (°)", &mut now.field, 10.0..=120.0, false);
        labeled_slider(ui, "Time (M/s)", &mut now.speed, SPEED, true);
        note(
            ui,
            "Space around both is pieced together from two flying holes: nearly exact away from \
             them, a tenth off next to them in the end. The disks are chosen, and the wave between \
             contact and ringing is a smooth guess.",
        );
    }

    fn hint(&self) -> &'static str {
        "Drag Orbit · Scroll Zoom · Space Pause · C Start Over · D Disks · H Hide UI"
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas)
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "merger: {:?}", self.now);
        let _ = writeln!(out, "time: {:?} of {:?}", self.time, self.end());
        for (name, value) in self.facts() {
            let _ = writeln!(out, "{}: {value}", name.trim());
        }
        let wave = self.wave(self.time);
        let _ = writeln!(out, "wave: {:.9} {:.9}", wave.x, wave.y);
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "paused: {}", self.paused);
    }
}
