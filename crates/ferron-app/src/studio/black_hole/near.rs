//! One hole as an eye would see it: with a glowing disk, in front of the stars, and on the way in.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::fmt::Write as _;

use anyhow::{Context, Result};
use ferron_blackhole::gas::SoftDisk;
use ferron_blackhole::gas_tracer::Eye;
use ferron_blackhole::kerr::{MAX_SPIN, disk_omega, r_isco};
use ferron_blackhole::observer::{Fall, Motion, Observer};
use ferron_blackhole::rays::{Kerr, Place, Ray};
use ferron_blackhole::sources::{M87, SGR_A};
use ferron_blackhole::synchrotron::SUN_SECONDS;
use ferron_blackhole::visible_tracer::{Colours, VisibleTracer, VisibleView, Writes};
use ferron_core::glam::DVec3;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::shared::{
    Facts, Film, HoleSetup, SPEED, WHITE, chips, duration, note, orbit, scene, show_facts, sky,
    stars,
};
use crate::studio::simulation::{Canvas, Input, Scene, Simulation, Target};
use crate::studio::view::View;
use crate::studio::widgets::{checkbox, chip, labeled_slider, section_label};

static SCENES: [Scene; 3] = [
    scene("hole-disk", "Glowing Disk", "A Disk with Depth"),
    scene("hole-stars", "Bent Stars", "Stars behind a Hole"),
    scene("hole-fall", "Falling In", "Falling into a Hole"),
];

/// The scenes by their number above.
const DISK: usize = 0;
const STARS: usize = 1;
const FALL: usize = 2;

/// Masses to give times for, in suns.
const MASSES: [(&str, f64); 3] = [
    ("10 suns", 10.0),
    (SGR_A.name, SGR_A.suns),
    (M87.name, M87.suns),
];

/// Everything the user can change.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    seed: u32,
    spin: f64,
    disk: bool,
    /// Temperature of the disk in kelvin where it is the hottest.
    kelvin: f64,
    /// Height of the disk over its radius.
    height: f64,
    /// How much light it swallows from top to bottom.
    depth: f64,
    /// How rough its clouds are.
    clouds: f64,
    /// Light of the stars and the Milky Way.
    sky: f64,
    exposure: f32,
    /// How somebody near the hole moves, and the radius that they start at.
    motion: Motion,
    radius: f64,
    /// The angle that the height of the picture shows, in degrees.
    field: f64,
    /// Time that goes by in a second, in units of the mass.
    speed: f64,
    /// How fast the eye goes around, in degrees in a second.
    turn: f32,
    /// Which of the [`MASSES`] times are given for.
    mass: usize,
}

pub struct Near {
    setup: HoleSetup,
    scene: usize,
    now: Choices,
    view: View,
    /// Those who are near, with their clock. For the other scenes only the time counts.
    fall: Fall,
    /// Where they look: to the right of the hole and up, in radians.
    head: [f64; 2],
    turning: bool,
    paused: bool,
    /// Created by the first draw, with the stars of a seed.
    tracer: Option<(u32, VisibleTracer)>,
    /// What is in its picture.
    drawn: Option<VisibleView>,
    film: Film,
}

/// How a scene starts.
fn choices(setup: HoleSetup, scene: usize) -> Choices {
    let setup = setup.of(&SCENES[scene]);
    let (disk, speed) = match scene {
        DISK => (true, 8.0),
        FALL => (false, 1.5),
        _ => (false, 8.0),
    };
    Choices {
        seed: setup.seed.unwrap_or(1),
        spin: setup.spin.unwrap_or(0.9).clamp(-MAX_SPIN, MAX_SPIN),
        disk,
        kelvin: 6500.0,
        height: 0.03,
        depth: 5.0,
        clouds: 0.6,
        sky: if scene == STARS { 2.0 } else { 1.0 },
        exposure: 1.0,
        motion: Motion::Falling,
        radius: 14.0,
        field: if scene == FALL { 95.0 } else { 45.0 },
        speed: setup.speed.unwrap_or(speed),
        turn: if scene == STARS { 3.0 } else { 0.0 },
        mass: 1,
    }
}

fn camera(scene: usize) -> View {
    let (distance, elevation, azimuth) = if scene == DISK {
        (36.0, 0.14, 0.35)
    } else {
        (40.0, 0.1, 0.0)
    };
    View::new(orbit(distance, azimuth, elevation, 45.0), 2.2..=300.0)
}

impl Near {
    pub fn new(setup: HoleSetup) -> Self {
        let scene = setup.first_of(&SCENES);
        let now = choices(setup, scene);
        let mut near = Self {
            setup,
            scene,
            now,
            view: camera(scene),
            fall: Fall::new(Kerr { spin: now.spin }, Place::new(0.0, 10.0, 1.0, 0.0)),
            head: [0.0; 2],
            turning: false,
            paused: false,
            tracer: None,
            drawn: None,
            film: Film::default(),
        };
        near.restart();
        near
    }

    fn kerr(&self) -> Kerr {
        Kerr {
            spin: self.now.spin,
        }
    }

    /// Whether somebody is on the way in, with an end.
    fn falls(&self) -> bool {
        self.scene == FALL && self.now.motion == Motion::Falling
    }

    /// Where the way in ends: before the inner horizon, or before the middle without one.
    fn end(&self) -> f64 {
        (1.01 * self.kerr().inner_horizon()).max(0.05)
    }

    fn has_ended(&self) -> bool {
        self.falls() && self.fall.place.radius < self.end() * 1.001
    }

    /// The closest that somebody can stay with this way to move.
    fn closest(&self) -> f64 {
        match self.now.motion {
            // A little further out than where space is dragged along.
            Motion::AtRest => 2.02,
            Motion::Orbit => r_isco(self.now.spin),
            Motion::Dragged | Motion::Falling => 1.01 * self.kerr().horizon(),
        }
    }

    /// Put those who are near back to where they started.
    fn restart(&mut self) {
        self.now.radius = self.now.radius.max(self.closest());
        // A little above the disk, but in its plane where only that is an orbit.
        let theta = match self.now.motion {
            Motion::Orbit => FRAC_PI_2,
            _ => FRAC_PI_2 - 0.22,
        };
        // Another seed also has other clouds, which depend on the time.
        let time = 1000.0 * f64::from(self.now.seed);
        let place = Place::new(time, self.now.radius, theta, 0.0);
        self.fall = Fall::new(self.kerr(), place);
        let at = self.setup.of(&SCENES[self.scene]).at.unwrap_or(0.0);
        self.pass(at);
    }

    /// Let `own` pass on their clock.
    fn pass(&mut self, own: f64) {
        if self.falls() {
            let end = self.end();
            self.fall.pass(own, end);
            return;
        }
        let place = &mut self.fall.place;
        if self.scene == FALL
            && let Ok(velocity) = self.fall.kerr.velocity(place, self.now.motion)
        {
            place.time += own * velocity.x;
            let phi = place.phi() + own * velocity.w / place.width();
            let theta = libm::acos(place.direction.z);
            *place = Place::new(place.time, place.radius, theta, phi % TAU);
        } else {
            place.time += own;
        }
        self.fall.clock += own;
    }

    /// Who looks, straight at the hole.
    fn observer(&self) -> Observer {
        let (place, motion) = if self.scene == FALL {
            (self.fall.place, self.now.motion)
        } else {
            let direction = self.view.on_the_ball();
            let place = Place {
                time: self.fall.place.time,
                radius: self.view.away(),
                direction,
            };
            (place, Motion::AtRest)
        };
        // Close to a hole that spins, only those who go along with it can stay.
        let mut ways = [motion, Motion::Dragged, Motion::Falling].into_iter();
        ways.find_map(|motion| Observer::new(self.kerr(), place, motion).ok())
            .expect("it is possible to fall everywhere")
    }

    fn look(&self) -> VisibleView {
        let now = &self.now;
        VisibleView {
            kerr: self.kerr(),
            eye: Eye::Near {
                observer: self.observer().turned(self.head[0], self.head[1]),
                field: now.field.to_radians(),
            },
            disk: now.disk.then_some(SoftDisk {
                height: now.height,
                outer: 18.0,
                depth: now.depth,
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
        let seed = self.now.seed;
        if self.tracer.as_ref().is_none_or(|(made, _)| *made != seed) {
            let stars = stars(target.gpu, seed);
            let tracer = VisibleTracer::new(target.gpu, size, stars, Colours::Eye);
            self.tracer = Some((seed, tracer.context("set up the black hole")?));
            self.drawn = None;
        }
        let view = self.look();
        let (_, tracer) = self.tracer.as_mut().expect("created above if missing");
        if tracer.size() != size {
            tracer.resize(target.gpu, size)?;
            self.drawn = None;
        }
        // Light that is still right doesn't have to be gathered again.
        if self.drawn != Some(view) {
            tracer.encode(target.gpu, target.encoder, &view, Writes::default());
            self.drawn = Some(view);
        }
        self.film
            .show(&mut target, tracer.picture(), self.now.exposure);
        Ok(())
    }

    /// What can be said about the scene.
    fn facts(&self) -> Facts {
        let kerr = self.kerr();
        let eye = self.observer();
        let second = MASSES[self.now.mass].1 * SUN_SECONDS;
        let mut facts: Facts = vec![];
        if self.scene == FALL {
            facts.push(("Radius", format!("{:.3} M", self.fall.place.radius)));
            facts.push(("Horizon at", format!("{:.3} M", kerr.horizon())));
            facts.push(("Own clock", duration(self.fall.clock * second)));
            if self.falls() {
                let left = self.fall.until(self.end()) * second;
                facts.push(("Time left", duration(left)));
            } else {
                // How much time goes by far away for each unit of their own.
                let faster = format!("{:.3} times", eye.velocity.x);
                facts.push(("A clock far away runs", faster));
            }
            // Light arrives with the frequency 1, and left with this energy.
            let shift = 1.0 / eye.sees(-DVec3::Z).energy;
            facts.push(("Light from behind", format!("{shift:.3} of its frequency")));
        } else if self.now.disk {
            facts.push(("Time", duration(self.fall.clock * second)));
        }
        if self.now.disk {
            let inner = r_isco(kerr.spin);
            let around = TAU / disk_omega(inner, kerr.spin).abs() * second;
            facts.push(("Inner edge of the disk", format!("{inner:.3} M")));
            facts.push(("It goes around in", duration(around)));
        }
        if let Some([formula, rays]) = shadow(&eye) {
            let degrees = |width: f64| format!("{:.3}°", width.to_degrees());
            facts.push(("Width of the shadow", degrees(formula)));
            facts.push(("  by following rays", degrees(rays)));
        }
        facts
    }
}

/// How wide the shadow of the hole is in radians, by the formula and by following light.
fn shadow(eye: &Observer) -> Option<[f64; 2]> {
    let edges = eye.shadow(Ray::is_of_the_hole)?;
    let mut followed = edges;
    for (edge, inwards) in followed.iter_mut().zip([1.0, -1.0]) {
        // Rays only have to find it near there.
        let (mut inside, mut outside) = (*edge + 0.01 * inwards, *edge - 0.01 * inwards);
        for _ in 0..13 {
            let middle = 0.5 * (inside + outside);
            let (sin, cos) = libm::sincos(middle);
            if eye.sees(DVec3::new(sin, 0.0, cos)).origin(0.05).is_none() {
                inside = middle;
            } else {
                outside = middle;
            }
        }
        *edge = 0.5 * (inside + outside);
    }
    Some([edges, followed].map(|[left, right]| right - left))
}

impl Simulation for Near {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.turning = false;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = choices(self.setup, self.scene);
        self.view = camera(self.scene);
        self.head = [0.0; 2];
        self.paused = false;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.paused = !self.paused,
            Input::Key(KeyCode::KeyC) => self.restart(),
            Input::Key(KeyCode::KeyN) => {
                self.now.seed = self.now.seed.wrapping_add(1);
                self.restart();
            }
            Input::Key(KeyCode::KeyD) => self.now.disk = !self.now.disk,
            _ if self.scene != FALL => self.view.input(input, canvas),
            Input::Button { button, pressed } => {
                self.turning = pressed && button == MouseButton::Left;
            }
            Input::Cursor(x, y) => {
                if self.turning
                    && let Some((px, py)) = canvas.cursor
                {
                    // What is under the pointer comes along.
                    let pixel = self.now.field.to_radians() / f64::from(canvas.height);
                    self.head[0] = turn_by(self.head[0], (px - x) * pixel);
                    self.head[1] = (self.head[1] + (y - py) * pixel).clamp(-1.5, 1.5);
                }
            }
            Input::Scroll(lines) => {
                let factor = libm::exp(-0.1 * f64::from(lines));
                self.now.field = (self.now.field * factor).clamp(10.0, 150.0);
            }
            _ => {}
        }
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        if !self.paused {
            self.pass(f64::from(dt) * self.now.speed);
            self.view.go_around(dt * self.now.turn.to_radians());
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        ui.horizontal(|ui| {
            let text = if self.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.paused = !self.paused;
            }
            if ui.button("Start over").clicked() {
                self.restart();
            }
        });
        if labeled_slider(ui, "Spin", &mut self.now.spin, -MAX_SPIN..=MAX_SPIN, false) {
            self.restart();
        }
        if self.scene == FALL {
            self.choose_motion(ui);
        }
        let now = &mut self.now;
        checkbox(ui, &mut now.disk, "Glowing gas");
        if now.disk {
            labeled_slider(ui, "Hottest (K)", &mut now.kelvin, 2500.0..=20_000.0, true);
            labeled_slider(ui, "Height", &mut now.height, 0.01..=0.2, true);
            labeled_slider(ui, "Swallows", &mut now.depth, 0.1..=30.0, true);
            labeled_slider(ui, "Clouds", &mut now.clouds, 0.0..=1.0, false);
        }

        section_label(ui, "VIEW");
        labeled_slider(ui, "Stars", &mut now.sky, 0.05..=20.0, true);
        labeled_slider(ui, "Exposure", &mut now.exposure, 0.05..=8.0, true);
        labeled_slider(ui, "Field (°)", &mut now.field, 10.0..=150.0, false);
        if self.scene != STARS || now.disk {
            labeled_slider(ui, "Time (M/s)", &mut now.speed, SPEED, true);
        }
        if self.scene != FALL {
            labeled_slider(ui, "Turn (°/s)", &mut now.turn, -20.0..=20.0, false);
        }

        section_label(ui, "IN NUMBERS");
        chips(ui, |ui| {
            for (index, (name, _)) in MASSES.iter().enumerate() {
                if chip(ui, name, self.now.mass == index) {
                    self.now.mass = index;
                }
            }
        });
        show_facts(ui, &self.facts());
        if self.has_ended() {
            let text = if self.now.spin.abs() > 0.3 {
                "Below lies the inner horizon. In a real hole the light that falls in late would \
                 pile up there, so the known metric isn't what is there any more."
            } else {
                "Everything ends in the middle, and so does what is known."
            };
            note(ui, text);
        } else if self.now.disk {
            note(
                ui,
                "How warm the gas is follows from the light it has to give off. Its height, its \
                 clouds and how much light it swallows are chosen.",
            );
        }
    }

    fn hint(&self) -> &'static str {
        if self.scene == FALL {
            "Drag Look Around · Scroll Field · Space Pause · C Start Over · D Gas · H Hide UI"
        } else {
            "Drag Orbit · Scroll Zoom · Space Pause · N New Stars · D Gas · H Hide UI"
        }
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas)
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "hole: {:?}", self.now);
        for (name, value) in self.facts() {
            let _ = writeln!(out, "{}: {value}", name.trim());
        }
        let _ = writeln!(out, "place: {:?}", self.fall.place);
        let _ = writeln!(out, "clock: {:?}", self.fall.clock);
        let _ = writeln!(out, "head: {:?}", self.head);
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "paused: {}", self.paused);
    }
}

impl Near {
    /// How somebody near the hole moves, and where they look.
    fn choose_motion(&mut self, ui: &mut egui::Ui) {
        let before = (self.now.motion, self.now.radius);
        chips(ui, |ui| {
            for (name, motion) in [
                ("Falling", Motion::Falling),
                ("In Orbit", Motion::Orbit),
                ("At Rest", Motion::AtRest),
            ] {
                if chip(ui, name, self.now.motion == motion) {
                    self.now.motion = motion;
                }
            }
        });
        let closest = self.closest();
        let name = if self.falls() {
            "Start at (M)"
        } else {
            "Radius (M)"
        };
        self.now.radius = self.now.radius.max(closest);
        labeled_slider(ui, name, &mut self.now.radius, closest..=60.0, true);
        if before != (self.now.motion, self.now.radius) {
            self.restart();
        }
        chips(ui, |ui| {
            for (name, head) in [
                ("Look Ahead", [0.0, 0.0]),
                ("To the Side", [FRAC_PI_2, 0.0]),
                ("Behind", [PI, 0.0]),
            ] {
                if chip(ui, name, self.head == head) {
                    self.head = head;
                }
            }
        });
    }
}

/// An angle after a turn, between -π and π.
fn turn_by(angle: f64, by: f64) -> f64 {
    (angle + by + PI).rem_euclid(TAU) - PI
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formula and the rays that are followed agree on how wide the shadow is, all the way in.
    #[test]
    fn the_shadow_has_its_width() {
        let mut near = Near::new(HoleSetup::default());
        near.scene = FALL;
        near.now = choices(HoleSetup::default(), FALL);
        near.restart();
        let check = |near: &Near| {
            let widths = shadow(&near.observer()).expect("the hole is there");
            let radius = near.fall.place.radius;
            let [formula, rays] = widths.map(f64::to_degrees);
            println!("at {radius:.2}: {formula:.4}° and {rays:.4}°");
            assert!((formula - rays).abs() < 1e-3);
        };
        for _ in 0..8 {
            check(&near);
            near.pass(3.5);
        }
        assert!(near.has_ended());
        near.now.motion = Motion::Orbit;
        for radius in [2.4, 6.0, 14.0, 30.0] {
            near.now.radius = radius;
            near.restart();
            check(&near);
        }
    }
}
