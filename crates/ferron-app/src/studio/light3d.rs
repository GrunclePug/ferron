//! Light in 3D: lamps, glass and mirrors to move around, seen by a camera.

mod edit;
mod facts;
mod optics;
mod slow;
mod theory;
mod waves;

pub use edit::rows;

use std::f32::consts::TAU;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use anyhow::Result;
use egui::{Color32, Painter, RichText, Stroke};
use ferron_core::glam::{DVec3, Quat, Vec2, Vec3};
use ferron_photons::volume::clock::{Clock, Moment};
use ferron_photons::volume::presets::{Preset, PresetId};
use ferron_photons::volume::scene::{Eye, Met, Sky};
use ferron_photons::volume::shape::Shape;
use ferron_photons::volume::tracer::{Developer, Joints, Look, Method, TraceSettings, Tracer};
use ferron_photons::volume::{Pacer, presets};
use ferron_view::camera::Camera;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clear::{ClearLater, Shot};
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::View;
use super::widgets::{
    card_frame, checkbox, chip, exact_slider, labeled_slider, section_label, short,
};
use waves::Waves;

const HINT_SLOW: &str =
    "Space Stop or let time go on · , . Step · Drag Move or Orbit · Scroll Zoom · H Hide UI";

const STIR_HINT: &str =
    "Drag over the bubble Stir it · Space Flow · Drag Orbit · Scroll Zoom · H Hide UI";
const HINT: &str = "Drag Move or Orbit · Shift+Drag Turn · Shift+Scroll Raise · [ ] Size · Del Delete · Scroll Zoom · H Hide UI";

/// A piece of work for the graphics card may take this many milliseconds, so that the desktop
/// stays smooth.
const PIECE: f64 = 6.0;

/// After the last change, the picture stays small and quick for this long.
const HURRY: Duration = Duration::from_millis(250);

/// Milliseconds of each frame for the light of a clear picture.
const FRAME: f64 = 12.0;

/// The film is this many times smaller than the canvas while things move. It adapts to how fast
/// the graphics card is.
const COARSE: std::ops::RangeInclusive<u32> = 2..=8;

/// After this many passes nothing changes that could be seen, so the graphics card rests.
const ENOUGH: u32 = 20_000;
/// A scene in the tab for light in 3D.
/// A scene in the Sandbox tab.
const fn scene(slug: &'static str, label: &'static str, title: &'static str) -> Scene {
    Scene {
        slug,
        tab: "Light 3D",
        label,
        title,
        badge: "LIGHT IN 3D",
        keys: &[],
    }
}

/// In the order of [`PresetId::ALL`].
static SCENES: [Scene; PresetId::ALL.len()] = [
    scene("light-prism", "Prism 3D", "A Prism in Haze"),
    scene("light-balls", "Glass Balls", "Glass Balls and a Gold Ring"),
    scene("light-wine", "Wine", "Light through a Glass of Wine"),
    scene("light-diamond", "Diamond", "The Fire of a Diamond"),
    scene("light-rainbow", "Rainbow", "A Rainbow in a Cloud of Drops"),
    scene("light-pool", "Pool", "Sunlight on the Floor of a Pool"),
    scene("light-disco", "Disco Ball", "A Ball of Mirrors"),
    scene("light-telescope", "Telescope", "A Telescope of Two Lenses"),
    scene("light-ring", "Einstein Ring", "Light around a Mass"),
    scene("light-room", "Room", "One Lamp in a Closed Room"),
    scene("light-metals", "Metals", "Metals from Polished to Dull"),
    Scene {
        badge: "SLOW MOTION",
        ..scene("light-bottle", "Bottle", "A Flash in a Water Bottle")
    },
    Scene {
        badge: "SLOW MOTION",
        ..scene("light-race", "Race", "Flashes Race through Glass")
    },
    scene("light-sheets", "Polarisers", "Three Sheets and a Lamp"),
    scene("light-pond", "Pond", "A Filter against the Shine"),
    scene("light-bubble", "Soap Bubble", "A Soap Bubble that Flows"),
    scene("light-oil", "Oil", "Oil on a Wet Road"),
    scene(
        "light-newton",
        "Newton's Rings",
        "Newton's Rings below a Lens",
    ),
    scene("light-beetle", "Beetle", "The Layers of a Beetle"),
    scene(
        "light-lenses",
        "Coated Lens",
        "A Lens with a Coat and One Without",
    ),
    scene("light-stress", "Stress", "Plastic under Load"),
    scene("light-ruler", "Ruler", "Stress that Stayed in Plastic"),
    scene("light-calcite", "Calcite", "Everything Twice in Calcite"),
    scene(
        "light-cross",
        "Crystal Rings",
        "Rings and a Cross in a Crystal",
    ),
    scene("light-discs", "CD and DVD", "The Colours of a CD and a DVD"),
    scene("light-fog", "Fog Bow", "A White Bow in Fog"),
    scene("light-corona", "Corona", "Rings around the Moon"),
    scene("light-halo", "Ice Halos", "Halos of Ice around the Sun"),
    scene(
        "light-night",
        "Night Lamps",
        "Lamps at Night, and the Stars that a Camera Makes of Them",
    ),
    scene(
        "light-laser",
        "Laser Light",
        "Things in the Light of a Laser, and Its Grains",
    ),
];

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LightSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    /// Start of the random numbers.
    pub seed: Option<u32>,
    /// Follow paths from the eye only.
    pub plain: bool,
    /// Show light as it comes, without ray reconstruction.
    pub raw: bool,
    /// Most straight pieces from a lamp to the eye.
    pub bounces: Option<u32>,
    /// Stop in slow motion so many seconds after the lamps flash.
    pub moment: Option<f64>,
}

/// What the user can change apart from the things in the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choices {
    seed: u32,
    plain: bool,
    raw: bool,
    ways: Joints,
    bounces: u32,
    exposure: f32,
    /// Whether waves move and the ball of mirrors turns.
    moving: bool,
    /// Whether to draw where beams go.
    rays: bool,
}

/// How far clear pictures have come.
enum Progress {
    /// They aren't wanted or not ready yet, so the film is all there is.
    None,
    /// There are more to come.
    Working,
    /// Nothing moves, and more of them would show nothing new.
    Done,
}

/// What the pointer holds.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Hold {
    /// A thing, on a plane through a point. The thing is off from the point under the pointer.
    Move {
        thing: usize,
        off: Vec3,
        point: Vec3,
        normal: Vec3,
    },
    Turn {
        thing: usize,
    },
    /// The film of a bubble. The pointer was in this direction, seen from its middle.
    Stir {
        thing: usize,
        toward: Vec3,
    },
}

/// What lives on the graphics card.
struct Bench {
    tracer: Tracer,
    /// The change to the world that the tracer has seen.
    seen: Option<u32>,
    /// Clear pictures from few paths, the change that they have seen, and whether to show them.
    clear: ClearLater,
    clear_seen: Option<u32>,
    clear_shown: bool,
    /// The moment that clear pictures show, in slow motion.
    clear_moment: Option<(Clock, Moment)>,
    /// The film in slow motion, and what it should have shown in the last frame.
    slow: Option<slow::Film>,
    slow_wanted: Option<slow::Wanted>,
    pacer: Pacer,
    developer: Developer,
    /// How many times the film is smaller than the canvas while things move.
    coarse: u32,
    /// Frames that the pass has taken so far.
    frames: u32,
    /// Whether the film is a small one.
    small: bool,
    /// When the pass started, and how long the last one took, in the time of the wall clock.
    started: Instant,
    last_pass: Duration,
}

impl Bench {
    /// The film that becomes exactly right with time.
    fn film(&self) -> &Tracer {
        self.slow.as_ref().map_or(&self.tracer, slow::Film::film)
    }
}

/// The scenes, with a camera.
pub struct Light3d {
    setup: LightSetup,
    scene: usize,
    /// The scene as it is now.
    world: Preset,
    /// What scenes have that need light to be a wave.
    waves: Waves,
    now: Choices,
    slow: slow::Choices,
    view: View,
    chosen: Option<usize>,
    hold: Option<Hold>,
    /// Where a button went down, as long as the pointer stays there.
    click: Option<(f64, f64)>,
    /// How long things have been moving, in seconds.
    time: f32,
    /// Counts the changes to the world.
    changes: u32,
    /// Whether the picture before was of something else.
    cut: bool,
    /// When something last changed.
    moved: Option<Instant>,
    /// Why the scene can't be drawn.
    problem: Option<String>,
    /// Created by the first draw.
    bench: Option<Bench>,
}

impl Light3d {
    pub fn new(setup: LightSetup) -> Self {
        let own = SCENES.iter().position(|s| Some(s.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        let (world, waves) = waves::build(PresetId::ALL[scene]);
        Self {
            setup,
            scene,
            now: Self::choices(setup, scene, &world),
            slow: Self::slow_choices(setup, scene, &world),
            view: view_of(&world),
            world,
            waves,
            chosen: None,
            hold: None,
            click: None,
            time: 0.0,
            changes: 0,
            cut: false,
            moved: None,
            problem: None,
            bench: None,
        }
    }

    /// What a scene starts with.
    fn choices(setup: LightSetup, scene: usize, world: &Preset) -> Choices {
        let own = setup.scene == Some(SCENES[scene].slug);
        let setup = if own { setup } else { LightSetup::default() };
        Choices {
            seed: setup.seed.unwrap_or(0),
            plain: setup.plain,
            raw: setup.raw,
            ways: Joints {
                aim_eye: true,
                connect: true,
                merge: true,
            },
            bounces: setup.bounces.unwrap_or(world.bounces),
            exposure: world.exposure,
            moving: false,
            rays: false,
        }
    }

    /// What slow motion starts with. It is on where that is what the scene is for.
    fn slow_choices(setup: LightSetup, scene: usize, world: &Preset) -> slow::Choices {
        let on = matches!(PresetId::ALL[scene], PresetId::Bottle | PresetId::Race);
        let mut slow = slow::Choices::of(world.slow, on);
        if let Some(moment) = setup.moment
            && setup.scene == Some(SCENES[scene].slug)
        {
            slow.stop_at(moment);
        }
        slow
    }

    fn id(&self) -> PresetId {
        PresetId::ALL[self.scene]
    }

    fn eye(&self) -> Eye {
        let Camera::Orbit { fov, .. } = self.view.camera else {
            return self.world.eye();
        };
        Eye::from_view(self.view.camera.view(), fov)
    }

    fn settings(&self) -> TraceSettings {
        TraceSettings {
            method: if self.now.plain {
                Method::Plain { aim: true }
            } else {
                Method::Joined(self.now.ways)
            },
            bounces: self.now.bounces,
            seed: self.now.seed,
            radius: self.world.radius,
        }
    }

    /// The direction from the eye through a place on the canvas.
    fn toward(&self, canvas: &Canvas, (x, y): (f64, f64)) -> DVec3 {
        let at = Vec2::new(
            (2.0 * x / f64::from(canvas.width) - 1.0) as f32,
            (1.0 - 2.0 * y / f64::from(canvas.height)) as f32,
        );
        self.eye().direction(at, canvas.aspect() as f32)
    }

    /// The thing under a place on the canvas, and the point where it is.
    fn under(&self, canvas: &Canvas, at: (f64, f64)) -> Option<(Met, Vec3)> {
        let from = self.eye().place.as_dvec3();
        let along = self.toward(canvas, at);
        let met = self.world.scene.pick(from, along)?;
        Some((met, (from + met.at * along).as_vec3()))
    }

    /// Take hold of what is under the pointer. Returns whether there is something to move.
    fn grab(&mut self, canvas: &Canvas) -> bool {
        let Some((met, point)) = canvas.cursor.and_then(|at| self.under(canvas, at)) else {
            return false;
        };
        let thing = &self.world.scene.things[met.thing];
        if edit::is_ground(thing) {
            return false;
        }
        if self.waves.is_stirred(&self.world, met.thing) {
            self.hold = Some(Hold::Stir {
                thing: met.thing,
                toward: (point - thing.place).normalize_or(Vec3::Y),
            });
            return true;
        }
        self.chosen = Some(met.thing);
        self.hold = Some(if canvas.shift {
            Hold::Turn { thing: met.thing }
        } else {
            // Over the floor, unless the eye looks along it.
            let ahead = self.eye().ahead;
            let normal = if ahead.y.abs() > 0.2 { Vec3::Y } else { ahead };
            Hold::Move {
                thing: met.thing,
                off: thing.place - point,
                point,
                normal,
            }
        });
        true
    }

    /// Move or turn what the pointer holds.
    fn drag(&mut self, hold: Hold, (x, y): (f64, f64), canvas: &Canvas) {
        match hold {
            Hold::Move {
                thing,
                off,
                point,
                normal,
            } => {
                let from = self.eye().place;
                let along = self.toward(canvas, (x, y)).as_vec3();
                let slope = along.dot(normal);
                let at = (point - from).dot(normal) / slope;
                // Up to where the plane is far away.
                let far = 4.0 * point.distance(from);
                if slope != 0.0 && at > 0.0 && at < far {
                    self.world.scene.things[thing].place = from + along * at + off;
                    self.change();
                }
            }
            Hold::Turn { thing } => {
                let Some((from_x, from_y)) = canvas.cursor else {
                    return;
                };
                let eye = self.eye();
                let right = eye.ahead.cross(eye.up).normalize();
                let turn = Quat::from_rotation_y((x - from_x) as f32 * 0.01)
                    * Quat::from_axis_angle(right, (y - from_y) as f32 * 0.01);
                self.turn(thing, turn);
            }
            Hold::Stir { thing, toward } => {
                let ball = &self.world.scene.things[thing];
                let from = self.eye().place;
                let along = self.toward(canvas, (x, y)).as_vec3();
                // Where the pointer meets the ball, or passes closest to it.
                let (away, reach) = (from - ball.place, ball.shape.reach());
                let middle = -away.dot(along);
                let square = (away + along * middle).length_squared();
                let into = libm::sqrtf((reach * reach - square).max(0.0));
                let next = (away + along * (middle - into)).normalize_or(Vec3::Y);
                self.waves.stir(&self.world, toward, next);
                self.hold = Some(Hold::Stir {
                    thing,
                    toward: next,
                });
                self.now.moving = true;
            }
        }
    }

    fn turn(&mut self, thing: usize, turn: Quat) {
        let thing = &mut self.world.scene.things[thing];
        if matches!(thing.shape, Shape::Water { .. }) {
            return;
        }
        thing.turn = (turn * thing.turn).normalize();
        self.change();
    }

    /// The world isn't what it was.
    fn change(&mut self) {
        self.changes = self.changes.wrapping_add(1);
    }

    fn delete(&mut self) {
        if let Some(chosen) = self.chosen.take() {
            self.world.scene.things.remove(chosen);
            self.hold = None;
            self.change();
        }
    }

    fn resize(&mut self, by: f32) {
        if let Some(chosen) = self.chosen {
            let thing = &mut self.world.scene.things[chosen];
            if !matches!(thing.shape, Shape::Water { .. }) {
                thing.shape = thing.shape.scaled(by);
                self.change();
            }
        }
    }

    /// Let waves and mirrors move.
    fn animate(&mut self, dt: f32) {
        if self.waves.film().is_some() {
            if self.waves.flow(&mut self.world, dt) {
                self.time += dt;
                self.change();
            }
            return;
        }
        let water = (self.id() == PresetId::Pool).then(|| {
            presets::pool(self.time + dt)
                .scene
                .things
                .into_iter()
                .find_map(|thing| match thing.shape {
                    Shape::Water { waves, .. } => Some(waves),
                    _ => None,
                })
        });
        for thing in &mut self.world.scene.things {
            match &mut thing.shape {
                Shape::Water { waves, .. } => {
                    if let Some(Some(next)) = water {
                        *waves = next;
                    }
                }
                Shape::Tiled(..) => {
                    thing.turn = (Quat::from_rotation_y(0.25 * dt) * thing.turn).normalize();
                }
                _ => {}
            }
        }
        self.time += dt;
        self.change();
    }

    /// Whether something in the scene can move by itself.
    fn can_move(&self) -> Option<&'static str> {
        if self.waves.film().is_some() {
            return Some("Flow");
        }
        self.world
            .scene
            .things
            .iter()
            .find_map(|thing| match thing.shape {
                Shape::Water { .. } => Some("Waves"),
                Shape::Tiled(..) => Some("Turn"),
                _ => None,
            })
    }

    /// Follow some light, for one frame.
    fn trace(&mut self, target: &mut Target<'_>, canvas: &Canvas) -> Result<()> {
        let gpu = target.gpu;
        if self.bench.is_none() {
            let full = [canvas.width, canvas.height];
            self.bench = Some(Bench {
                tracer: Tracer::new(gpu, full[0], full[1], lamp_paths(full))?,
                seen: None,
                clear: ClearLater::default(),
                clear_seen: None,
                clear_shown: false,
                clear_moment: None,
                slow: None,
                slow_wanted: None,
                pacer: Pacer::new(gpu, PIECE),
                developer: Developer::new(gpu, target.format),
                coarse: 3,
                frames: 0,
                small: false,
                started: canvas.now,
                last_pass: Duration::ZERO,
            });
        }
        if let Some(bench) = &mut self.bench {
            bench.clear.set_moments(self.slow.on);
            if !self.slow.on {
                // It needs much memory.
                (bench.slow, bench.slow_wanted) = (None, None);
            }
        }
        if self.slow.on {
            return self.slow_down(target, canvas);
        }
        let progress = self.reconstruct(target, canvas)?;
        if let Some(bench) = &mut self.bench {
            bench.clear_shown = !matches!(progress, Progress::None);
        }
        match progress {
            Progress::None => self.expose(target, canvas, true),
            Progress::Working => Ok(()),
            Progress::Done => self.expose(target, canvas, false),
        }
    }

    /// Follow light in slow motion. While things move, and until the film of all moments has enough
    /// passes, there are clear pictures of the moment.
    fn slow_down(&mut self, target: &mut Target<'_>, canvas: &Canvas) -> Result<()> {
        let wanted = slow::Wanted {
            canvas: [canvas.width, canvas.height],
            eye: self.eye(),
            settings: self.settings(),
            clock: self.slow.clock(self.world.exposure),
            changes: self.changes,
        };
        let Some(bench) = &mut self.bench else {
            return Ok(());
        };
        if bench.slow.is_none() {
            bench.slow = Some(slow::Film::new(target.gpu)?);
        }
        if bench.slow_wanted.replace(wanted) != Some(wanted) {
            self.moved = Some(canvas.now);
        }
        let passes = bench.slow.as_ref().map_or(0, |film| film.passes(&wanted));
        let progress = if self.slow.kind == slow::Kind::Arrival || passes >= slow::ENOUGH {
            Progress::None
        } else {
            self.reconstruct(target, canvas)?
        };
        let hurry = !target.patient && Self::in_hurry(self.moved, canvas);
        let Some(bench) = &mut self.bench else {
            return Ok(());
        };
        bench.clear_shown = !matches!(progress, Progress::None);
        // Clear pictures need all of the time while things move.
        if let Some(film) = bench
            .slow
            .as_mut()
            .filter(|_| !(hurry && bench.clear_shown))
        {
            let (world, problem) = (&self.world, &mut self.problem);
            film.go_on(target, wanted, hurry, |tracer| {
                Self::set(world, tracer, problem);
            })?;
        }
        Ok(())
    }

    /// Whether light is shown as it comes. Around a mass, nobody knows where in the picture before
    /// a place was, and there isn't much noise either.
    fn is_raw(&self) -> bool {
        self.now.raw || self.world.scene.mass.is_some()
    }

    /// Whether something changed a short time ago.
    fn in_hurry(moved: Option<Instant>, canvas: &Canvas) -> bool {
        moved.is_some_and(|moved| canvas.now.duration_since(moved) < HURRY)
    }

    /// Show a tracer the world as it is now.
    fn set(world: &Preset, tracer: &mut Tracer, problem: &mut Option<String>) {
        *problem = tracer.set_scene(&world.scene).err().map(|e| e.to_string());
        tracer.set_films(&world.films);
        tracer.set_stresses(&world.stresses);
        tracer.set_filter(world.filter);
        tracer.set_opening(world.opening);
        tracer.set_laser(world.laser);
    }

    /// Follow a few paths and make a clear picture of them.
    fn reconstruct(&mut self, target: &mut Target<'_>, canvas: &Canvas) -> Result<Progress> {
        let gpu = target.gpu;
        let (eye, settings, look) = (self.eye(), self.settings(), self.look());
        let size = [canvas.width, canvas.height];
        let raw = self.is_raw();
        let slow = &self.slow;
        let moment = slow
            .on
            .then(|| (slow.clock(self.world.exposure), slow.moment()));
        let Some(bench) = self.bench.as_mut().filter(|_| !raw) else {
            return Ok(Progress::None);
        };
        let clear = match bench.clear.get(target) {
            Ok(Some(clear)) => clear,
            Ok(None) => return Ok(Progress::None),
            Err(error) => {
                self.problem = Some(format!("No ray reconstruction: {error}"));
                self.now.raw = true;
                return Ok(Progress::None);
            }
        };
        let mut changed =
            bench.clear_seen != Some(self.changes) || !clear.shows(size, eye, settings);
        if changed {
            self.moved = Some(canvas.now);
        }
        changed |= bench.clear_moment != moment;
        if !changed && clear.is_done() {
            return Ok(Progress::Done);
        }
        // A quick picture is finished first, so that there is something to see while things move.
        if clear.is_whole() || (changed && !clear.moves()) {
            if std::mem::take(&mut self.cut) {
                clear.cut();
            }
            let shot = Shot {
                canvas: size,
                moving: if target.patient {
                    changed
                } else {
                    slow.runs() || Self::in_hurry(self.moved, canvas)
                },
                patient: target.patient,
                lamps: !self.now.plain,
            };
            let tracer = clear.begin(gpu, shot)?;
            if bench.clear_seen != Some(self.changes) {
                Self::set(&self.world, tracer, &mut self.problem);
                bench.clear_seen = Some(self.changes);
                bench.pacer.slow_down();
            }
            tracer.set_eye(eye);
            tracer.set_settings(settings);
            if let Some((clock, moment)) = moment {
                clear.set_moment(clock, moment);
            }
            bench.clear_moment = moment;
        }
        // In slow motion, there is a film to go on with as well.
        let share = if moment.is_some() && !Self::in_hurry(self.moved, canvas) {
            0.5
        } else {
            1.0
        };
        clear.go_on(target, &mut bench.pacer, &look, share * FRAME)?;
        Ok(Progress::Working)
    }

    /// Add to the film, which becomes exactly right with time. If it is `alone`, it is small while
    /// things move, so that there is something to see.
    fn expose(&mut self, target: &mut Target<'_>, canvas: &Canvas, alone: bool) -> Result<()> {
        let gpu = target.gpu;
        let (eye, settings) = (self.eye(), self.settings());
        let full = [canvas.width, canvas.height];
        let Some(bench) = &mut self.bench else {
            return Ok(());
        };
        let tracer = &mut bench.tracer;

        // A new scene, eye or method starts the film over. A small film goes on to the end of
        // its pass first, so that there is something to see even if that takes a few frames.
        let changed = bench.seen != Some(self.changes)
            || !tracer.shows(eye, settings)
            || (!bench.small && tracer.size() != full);
        if changed && alone {
            self.moved = Some(canvas.now);
        }
        let hurry = alone && !target.patient && Self::in_hurry(self.moved, canvas);
        if tracer.is_whole() || (changed && !bench.small) {
            let size = if hurry {
                full.map(|side| side.div_ceil(bench.coarse).max(1))
            } else {
                full
            };
            tracer.resize(gpu, size[0], size[1], lamp_paths(size))?;
            if bench.seen != Some(self.changes) {
                Self::set(&self.world, tracer, &mut self.problem);
                bench.seen = Some(self.changes);
                bench.pacer.slow_down();
            }
            tracer.set_eye(eye);
            tracer.set_settings(settings);
            bench.small = hurry;
            bench.frames = 0;
            bench.started = canvas.now;
        }
        if tracer.passes() >= ENOUGH {
            return Ok(());
        }
        if target.patient {
            // Always the same number of passes, however fast the graphics card is.
            bench.pacer.pass(gpu, tracer)?;
            return Ok(());
        }
        bench.frames += 1;
        if bench.pacer.encode(gpu, target.encoder, tracer).whole {
            bench.last_pass = canvas.now.duration_since(bench.started);
            if bench.small {
                // About two frames for each picture while things move.
                let step = match bench.frames {
                    0 | 1 => bench.coarse - 1,
                    2 | 3 => bench.coarse,
                    _ => bench.coarse + 1,
                };
                bench.coarse = step.clamp(*COARSE.start(), *COARSE.end());
            }
        }
        Ok(())
    }

    fn look(&self) -> Look {
        let look = Look {
            exposure: self.now.exposure,
            white: self.world.white,
            chosen: self.chosen,
        };
        if self.slow.on {
            self.slow.look(look)
        } else {
            look
        }
    }

    fn show(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let (look, raw) = (self.look(), self.is_raw());
        let size = [canvas.width, canvas.height];
        let (eye, settings) = (self.eye(), self.settings());
        let Some(bench) = &mut self.bench else {
            return Ok(());
        };
        if let Some(clear) = bench.clear.view().filter(|_| bench.clear_shown) {
            // The film may still be one of another place.
            let same = clear.is_done()
                && bench.seen == bench.clear_seen
                && !bench.small
                && bench.tracer.size() == size
                && bench.tracer.shows(eye, settings);
            let film = same.then_some(&bench.tracer);
            let film = film.filter(|_| !self.slow.on);
            clear.show(&mut target, &mut bench.developer, film, &look, size);
        } else if let Some(film) = &mut bench.slow {
            let developer = &mut bench.developer;
            film.show(&mut target, developer, &self.slow, &look, raw, size)?;
        } else {
            bench.developer.encode(
                target.gpu,
                target.encoder,
                &bench.tracer,
                &look,
                target.view,
                size,
            );
        }
        Ok(())
    }

    /// How the light is followed.
    fn method(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "HOW LIGHT IS FOLLOWED");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(2.5);
            ui.spacing_mut().button_padding = egui::Vec2::new(5.0, 2.2);
            if chip(ui, "From eye and lamps", !self.now.plain) {
                self.now.plain = false;
            }
            if chip(ui, "From the eye only", self.now.plain) {
                self.now.plain = true;
            }
        });
        if !self.now.plain {
            let ways = &mut self.now.ways;
            ui.horizontal(|ui| {
                checkbox(ui, &mut ways.aim_eye, "Aim at eye");
                checkbox(ui, &mut ways.connect, "Lines");
                checkbox(ui, &mut ways.merge, "Meetings");
            });
        }
        labeled_slider(ui, "Bounces", &mut self.now.bounces, 1..=64, true);
        if self.world.scene.mass.is_none() {
            match &mut self.bench {
                Some(bench) => bench.clear.switch(ui, &mut self.now.raw),
                None => ClearLater::default().switch(ui, &mut self.now.raw),
            }
        }
    }

    fn show_facts(&self, ui: &mut egui::Ui, canvas: &Canvas) {
        section_label(ui, "KNOWN AND MEASURED");
        card_frame().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.5;
            let pointer = canvas.cursor.map(|at| self.toward(canvas, at));
            let mut rows =
                facts::of_scene(self.id(), &self.world, &self.waves, &self.eye(), pointer);
            if self.slow.on {
                rows.extend(self.slow.facts());
            }
            if let Some(bench) = &self.bench {
                if let Some(clear) = bench.clear.view().filter(|_| bench.clear_shown) {
                    let [input, output] = clear.sizes().map(|[w, h]| format!("{w} x {h}"));
                    rows.push(("Followed", input));
                    rows.push(("Made clear", output));
                    if clear.has_dlss() {
                        rows.push(("Made clear by", "NVIDIA DLSS".into()));
                    }
                }
                rows.push(("Passes", bench.film().passes().to_string()));
                if bench.slow.is_none() && !bench.last_pass.is_zero() {
                    let time = format!("{:.0} ms", bench.last_pass.as_secs_f64() * 1e3);
                    rows.push(("Time for a pass", time));
                }
            }
            edit::rows(ui, &rows);
        });
    }
}

/// Paths from the lamps for a film.
fn lamp_paths([width, height]: [u32; 2]) -> u32 {
    ((width * height / 4).clamp(1 << 13, 1 << 18)).next_multiple_of(64)
}

/// A camera for a scene.
fn view_of(world: &Preset) -> View {
    let [azimuth, elevation] = world.angles.map(f32::to_radians);
    let camera = Camera::Orbit {
        target: world.target,
        distance: world.distance,
        azimuth: azimuth.rem_euclid(TAU),
        elevation,
        fov: world.height.to_radians(),
    };
    let view = View::new(camera, 0.1 * world.distance..=4.0 * world.distance);
    // Under a floor there is nothing to see.
    if elevation > 0.05 {
        view.above_floor()
    } else {
        view
    }
}

impl Simulation for Light3d {
    fn scenes(&self) -> &'static [Scene] {
        &SCENES
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.hold = None;
        self.click = None;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        (self.world, self.waves) = waves::build(self.id());
        self.now = Self::choices(self.setup, self.scene, &self.world);
        self.slow = Self::slow_choices(self.setup, self.scene, &self.world);
        self.view = view_of(&self.world);
        self.chosen = None;
        self.hold = None;
        self.click = None;
        self.time = 0.0;
        self.problem = None;
        self.cut = true;
        self.change();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Left,
                pressed: true,
            } => {
                self.click = canvas.cursor;
                if self.grab(canvas) {
                    return;
                }
            }
            Input::Button {
                button: MouseButton::Left,
                pressed: false,
            } => {
                self.hold = None;
                if let Some(at) = self.click.take() {
                    self.chosen = self.under(canvas, at).map(|(met, _)| met.thing);
                }
            }
            Input::Cursor(x, y) => {
                if let Some((from_x, from_y)) = self.click {
                    if libm::hypot(x - from_x, y - from_y) <= 3.0 {
                        return;
                    }
                    self.click = None;
                }
                if let Some(hold) = self.hold {
                    self.drag(hold, (x, y), canvas);
                    return;
                }
            }
            Input::Scroll(lines) if canvas.shift => {
                if let Some(chosen) = self.chosen {
                    let step = 0.004 * self.world.distance;
                    self.world.scene.things[chosen].place.y += step * lines;
                    self.change();
                }
                return;
            }
            Input::Key(KeyCode::KeyQ | KeyCode::KeyE) => {
                if let Some(chosen) = self.chosen {
                    let angle = if input == Input::Key(KeyCode::KeyQ) {
                        5.0_f32
                    } else {
                        -5.0
                    };
                    self.turn(chosen, Quat::from_rotation_y(angle.to_radians()));
                }
            }
            Input::Key(KeyCode::Delete | KeyCode::Backspace) => self.delete(),
            Input::Key(KeyCode::BracketRight) => self.resize(1.05),
            Input::Key(KeyCode::BracketLeft) => self.resize(1.0 / 1.05),
            Input::Key(KeyCode::Equal | KeyCode::NumpadAdd) => self.now.exposure *= 1.15,
            Input::Key(KeyCode::Minus | KeyCode::NumpadSubtract) => self.now.exposure /= 1.15,
            Input::Key(KeyCode::Space | KeyCode::KeyP) if self.slow.on => {
                self.slow.playing = !self.slow.playing;
            }
            Input::Key(KeyCode::Period) if self.slow.on => self.slow.nudge(true),
            Input::Key(KeyCode::Comma) if self.slow.on => self.slow.nudge(false),
            Input::Key(KeyCode::Space | KeyCode::KeyP) if self.can_move().is_some() => {
                self.now.moving = !self.now.moving;
            }
            _ => {}
        }
        self.view.input(input, canvas);
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        self.slow.step(dt);
        if self.now.moving && self.can_move().is_some() {
            self.animate(dt);
        }
    }

    /// Where the beams go, in the colours of the rainbow.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        if !self.now.rays {
            return;
        }
        for (points, [r, g, b]) in facts::beams(&self.world.scene, self.chosen) {
            let colour = Color32::from_rgba_unmultiplied(r, g, b, 150);
            for ends in points.windows(2) {
                let [from, to] = [ends[0], ends[1]].map(|p| self.view.on_canvas(canvas, p));
                if let (Some(from), Some(to)) = (from, to) {
                    painter.line_segment([from, to], Stroke::new(1.0, colour));
                }
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, canvas: &Canvas) {
        let mut changed = false;
        if let Some(chosen) = self.chosen {
            section_label(ui, "CHOSEN THING");
            let mut delete = false;
            card_frame().show(ui, |ui| {
                let thing = &mut self.world.scene.things[chosen];
                (changed, delete) = edit::thing(ui, thing, self.now.exposure);
            });
            if delete {
                self.delete();
            }
        }
        section_label(ui, "ADD");
        let Camera::Orbit { target, .. } = self.view.camera else {
            return;
        };
        let (distance, exposure) = (self.world.distance, self.now.exposure);
        if let Some(thing) = edit::add(ui, &self.world.scene, target, distance, exposure) {
            self.world.scene.things.push(thing);
            match self.world.scene.check() {
                Ok(()) => {
                    self.chosen = Some(self.world.scene.things.len() - 1);
                    changed = true;
                }
                Err(error) => {
                    self.world.scene.things.pop();
                    self.problem = Some(error.to_string());
                }
            }
        }

        changed |= self.waves.controls(ui, self.id(), &mut self.world);
        section_label(ui, "TIME");
        self.slow.show(ui);

        section_label(ui, "LIGHT AND AIR");
        let world = &mut self.world.scene;
        if let Some(sun) = &mut world.sun {
            let mut height = libm::asinf(sun.toward.normalize().y).to_degrees();
            if exact_slider(
                ui,
                "Height of the Sun",
                &mut height,
                1.0..=89.0,
                false,
                short,
            ) {
                let flat = Vec3::new(sun.toward.x, 0.0, sun.toward.z).normalize_or(Vec3::Z);
                let (sin, cos) = libm::sincosf(height.to_radians());
                sun.toward = flat * cos + Vec3::Y * sin;
                changed = true;
            }
        }
        if let Sky::Even(light) = &mut world.sky {
            changed |= exact_slider(ui, "Light from the sky", light, 0.0..=1.0, true, short);
        }
        if world.mass.is_none() {
            changed |= exact_slider(ui, "Haze", &mut world.air.scatter, 0.0..=0.5, true, short);
        }
        if let Some(mass) = &mut world.mass {
            changed |= exact_slider(ui, "Mass", &mut mass.radius, 0.005..=0.3, true, short);
        }
        exact_slider(
            ui,
            "Exposure",
            &mut self.now.exposure,
            0.05..=50.0,
            true,
            short,
        );
        let moving = self.can_move();
        ui.horizontal(|ui| {
            checkbox(ui, &mut self.now.rays, "Draw beams");
            if let Some(name) = moving {
                checkbox(ui, &mut self.now.moving, name);
            }
        });
        let before = self.world.filter;
        waves::filter(ui, &mut self.world.filter);
        changed |= self.world.filter != before;
        let before = (self.world.opening, self.world.laser);
        waves::opening(ui, &mut self.world.opening);
        // Without an opening, its light has no grains.
        if self.world.opening.is_some() || self.world.laser.is_some() {
            waves::laser(ui, &mut self.world.laser);
        }
        changed |= (self.world.opening, self.world.laser) != before;
        self.method(ui);
        if let Some(problem) = &self.problem {
            ui.label(RichText::new(problem).size(10.5));
        }
        if changed {
            self.change();
        }
        self.show_facts(ui, canvas);
    }

    fn hint(&self) -> &'static str {
        if self.slow.on {
            return HINT_SLOW;
        }
        if self.waves.film().is_some() {
            return STIR_HINT;
        }
        HINT
    }

    fn draw(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.trace(&mut target, canvas)?;
        self.show(target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.show(target, canvas)
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "light: {:?}", self.now);
        if self.slow.on {
            let _ = writeln!(out, "slow motion: {:?}", self.slow);
        }
        for thing in &self.world.scene.things {
            let _ = writeln!(
                out,
                "thing: {} at {} turned {} size {:.4}",
                edit::name(thing),
                thing.place,
                thing.turn,
                thing.shape.reach()
            );
        }
        let _ = writeln!(out, "chosen: {:?}", self.chosen);
        let _ = writeln!(out, "time: {}", self.time);
        let _ = writeln!(out, "air: {:?}", self.world.scene.air);
        self.waves.dump(&self.world, out);
        for (name, value) in facts::of_scene(self.id(), &self.world, &self.waves, &self.eye(), None)
        {
            let _ = writeln!(out, "{name}: {value}");
        }
        let passes = self.bench.as_ref().map_or(0, |b| b.film().passes());
        let _ = writeln!(out, "passes: {passes}");
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::{GpuContext, read_rgba8_texture};

    use super::*;

    #[test]
    fn the_names_belong_to_the_scenes() {
        for (scene, id) in SCENES.iter().zip(PresetId::ALL) {
            assert_eq!(scene.slug.strip_prefix("light-"), Some(id.slug()));
            // The camera of the studio starts where the scene says.
            let world = id.build();
            let mut light = Light3d::new(LightSetup::default());
            light.view = view_of(&world);
            let (own, preset) = (light.eye(), world.eye());
            assert!(own.place.distance(preset.place) < 1e-3 * world.distance);
            assert!(own.ahead.distance(preset.ahead) < 1e-4);
        }
    }

    const SIZE: [u32; 2] = [160, 100];

    /// A window in which light in 3D is drawn.
    struct Window {
        gpu: GpuContext,
        texture: wgpu::Texture,
        light: Light3d,
        now: Instant,
    }

    impl Window {
        fn new(raw: bool) -> Self {
            let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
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
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            Self {
                gpu,
                texture,
                light: Light3d::new(LightSetup {
                    // Without a scene, it would keep its defaults.
                    scene: Some(SCENES[0].slug),
                    raw,
                    ..LightSetup::default()
                }),
                now: crate::studio::wall_now(),
            }
        }

        fn draw(&mut self) -> &Bench {
            self.now += Duration::from_millis(20);
            let canvas = Canvas {
                width: SIZE[0],
                height: SIZE[1],
                cursor: None,
                shift: false,
                now: self.now,
            };
            let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
            let target = Target {
                gpu: &self.gpu,
                dlss: None,
                encoder: &mut encoder,
                view: &self.texture.create_view(&Default::default()),
                format: self.texture.format(),
                patient: false,
            };
            self.light.draw(target, &canvas).expect("draws a frame");
            self.gpu.queue.submit(Some(encoder.finish()));
            self.gpu.wait_idle().expect("the work ends");
            self.light.bench.as_ref().expect("made by the first frame")
        }

        /// Move something, so that the picture has to start over.
        fn change(&mut self) {
            self.light.now.bounces = 40 - self.light.now.bounces;
        }

        /// Whether there is anything bright in it.
        fn shows_something(&self) -> bool {
            read_rgba8_texture(&self.gpu, &self.texture, SIZE[0], SIZE[1])
                .expect("reads it")
                .chunks(4)
                .any(|pixel| pixel[0] > 100)
        }
    }

    /// In a window, a picture that moves is small, and one that rests is as large as the canvas.
    /// Each frame does a piece of the work.
    #[test]
    fn a_window_shows_something_at_once() {
        let mut window = Window::new(true);
        // At first, and for as long as something moves. The small film has whole passes even so,
        // but how many frames one takes depends on how busy the computer is.
        let mut shown = false;
        for i in 0..1000 {
            if shown && i >= 10 {
                break;
            }
            window.change();
            let bench = window.draw();
            let size = bench.tracer.size();
            assert!(bench.small && size[0] < SIZE[0], "{size:?}");
            shown |= window.shows_something();
        }
        assert!(shown);
        let mut frames = 0;
        while frames < 2000 {
            let bench = window.draw();
            if !bench.small && bench.tracer.passes() > 0 {
                break;
            }
            frames += 1;
        }
        println!("{frames} frames until the first whole pass at rest");
        let bench = window.draw();
        assert!(!bench.small && bench.tracer.size() == SIZE && bench.tracer.passes() > 0);
        assert!(bench.clear.view().is_none(), "nobody asked for it");
    }

    /// The same with ray reconstruction. Until another thread has made it, there is the film.
    #[test]
    fn a_window_gets_clear() {
        let mut window = Window::new(false);
        let mut waited = 0;
        while window.draw().clear.view().is_none() {
            waited += 1;
            assert!(waited < 5000, "it never gets ready");
            window.change();
        }
        println!("{waited} frames until the first clear picture");
        assert!(window.shows_something());
        // The small film from before may have had time for some.
        let passes = window.draw().tracer.passes();
        for _ in 0..30 {
            window.change();
            let bench = window.draw();
            assert!(bench.clear_shown, "it stays while things move");
            assert_eq!(bench.tracer.passes(), passes, "the film waits");
        }
        assert!(window.shows_something());
        // At rest, the clear pictures come to an end, and the film goes on under them.
        let mut frames = 0;
        loop {
            let bench = window.draw();
            if !bench.small && bench.tracer.passes() >= 2 {
                break;
            }
            frames += 1;
            assert!(frames < 5000, "the film never goes on");
        }
        println!("{frames} frames until the film goes on");
        let bench = window.light.bench.as_ref().expect("there is one");
        let clear = bench.clear.view().expect("there is one");
        assert!(bench.clear_shown && clear.is_done() && bench.tracer.size() == SIZE);
        // Without it, the film is there at once.
        window.light.now.raw = true;
        assert!(!window.draw().clear_shown);
        assert!(window.shows_something());
    }

    /// In slow motion there is a small film at once, and at rest one of every moment.
    #[test]
    fn a_window_shows_light_in_slow_motion() {
        let mut window = Window::new(true);
        let slow = &mut window.light.slow;
        slow.stop_at(slow.time[1]);
        slow.kind = slow::Kind::On;
        let mut frames = 0;
        while !window.shows_something() {
            window.change();
            let bench = window.draw();
            assert!(!bench.clear_shown && bench.film().size()[0] < SIZE[0]);
            frames += 1;
            assert!(frames < 1000, "there is never anything to see");
        }
        println!("{frames} frames until the first small film");
        while window.draw().film().passes() < 2 || window.draw().film().size() != SIZE {
            frames += 1;
            assert!(frames < 5000, "the film never goes on");
        }
        assert!(window.shows_something());
        // Every moment is on the film, so another one needs no new light.
        let passes = window.draw().film().passes();
        let slow = &mut window.light.slow;
        slow.stop_at(0.0);
        assert!(window.draw().film().passes() >= passes);
        assert!(!window.shows_something(), "no light has come yet");

        // The same with ray reconstruction. The film waits while things move.
        window.light.now.raw = false;
        let slow = &mut window.light.slow;
        slow.stop_at(slow.time[1]);
        while !window.draw().clear_shown {
            window.change();
            frames += 1;
            assert!(frames < 9000, "it never gets clear");
        }
        while window.draw().clear_shown {
            frames += 1;
            assert!(frames < 15000, "the film never takes over");
        }
        let bench = window.draw();
        assert!(bench.film().passes() >= slow::ENOUGH && bench.film().size() == SIZE);
        assert!(window.shows_something());
        window.light.slow.on = false;
        assert!(window.draw().slow.is_none(), "it needs much memory");
    }
}
