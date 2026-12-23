//! Particles that attract, repel and follow each other, in 2D and in 3D.
//!
//! [`World`] does what they all need, and there is a [`Model`] for each kind.

mod flock;
mod lenia;
mod life;
mod soft;
mod vicsek;

use std::f32::consts::PI;
use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::{Color32, Painter, Stroke};
use ferron_core::glam::{DVec2, Vec2, Vec3};
use ferron_core::{D2, D3, Dim, Rng};
use ferron_particles::{Flock, GridSettings, Lenia, ParticleLife, Particles, Rules, Start, Vicsek};
use ferron_view::camera::{Camera, Picture};
use ferron_view::palette;
use ferron_view::points::{COLOURS, ColourBy, PointBuffers, PointRenderer, PointShape, PointStyle};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clock::Clock;
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, Hand, View};
use super::widgets::{checkbox, labeled_slider, section_label};
use soft::{Cloth, Jelly};

/// What the mouse and keys do in 2D and in 3D.
const PAN_HINT: &str = "Drag Pan · Scroll Zoom · Space Pause · N New Rules · C Scatter · H Hide UI";
const ORBIT_HINT: &str =
    "Drag Orbit · Scroll Zoom · Space Pause · N New Rules · C Scatter · H Hide UI";

/// Most particles the slider offers.
pub const MAX_PARTICLES: u32 = 1_000_000;

/// Smallest and largest radius on offer. The box wraps around, so a third of its side is the most
/// that works.
pub const PARTICLE_RADIUS: [f32; 2] = [0.001, 0.3];

/// Most pairs of particles that notice each other when they are spread evenly. Beyond this, a
/// step could keep a slow graphics card busy until its driver gives up.
const MAX_PAIRS: f32 = 3e8;

/// Largest radius for `count` particles in a box of `size`.
fn largest_radius<D: Dim>(count: u32, size: D::Vec) -> f32 {
    let space: f32 = (0..D::AXES).map(|axis| size[axis]).product();
    let neighbours = MAX_PAIRS / count as f32;
    // As much space as that many particles take up.
    let share = neighbours / count as f32 * space;
    let radius = if D::AXES == 2 {
        libm::sqrtf(share / PI)
    } else {
        libm::cbrtf(share * 0.75 / PI)
    };
    radius.min(PARTICLE_RADIUS[1])
}

/// `radius` for `new` particles instead of `old`, so that each still has as many neighbours.
fn same_crowd<D: Dim>(radius: f32, old: u32, new: u32) -> f32 {
    let ratio = old as f32 / new as f32;
    let scale = if D::AXES == 2 {
        libm::sqrtf(ratio)
    } else {
        libm::cbrtf(ratio)
    };
    (radius * scale).clamp(PARTICLE_RADIUS[0], PARTICLE_RADIUS[1])
}

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub count: Option<u32>,
    pub species: Option<u32>,
    pub radius: Option<f32>,
    pub seed: Option<u32>,
}

/// What a scene starts with.
struct Preset {
    count: u32,
    species: u32,
    radius: f32,
    seed: u32,
    /// Radius of a point, as a fraction of [`Model::apart`].
    size: f32,
    /// Whether the colours show directions instead of species.
    by_direction: bool,
}

/// A number of particles, and how far they notice each other then.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Crowd {
    count: u32,
    radius: f32,
}

/// How fast the hand follows the pointer, in heights of the canvas per second. Any faster, and it
/// would slip out of what it holds.
const HAND_SPEED: f64 = 1.5;

/// One kind of particles in the studio, with everything about it that the user can change. Pairs
/// are for 2D and 3D.
trait Model: Clone + std::fmt::Debug + PartialEq + 'static {
    type Dim: Dim;
    type Rules: Rules<Dim = Self::Dim>;

    /// The only scene.
    const SCENES: [&'static [Scene]; 2];
    const HINTS: [&'static str; 2];
    const PRESETS: [Preset; 2];
    const MAX_SPECIES: u32;
    /// What the slider for the species says.
    const SPECIES: &'static str = "Species";
    const SHAPE: PointShape;
    /// Whether the user can change how far particles notice each other.
    const RANGED: bool = true;
    /// Whether the box wraps around at first.
    const WRAPS: bool = true;
    /// Whether the right mouse button grabs particles.
    const GRABS: bool = false;
    /// Most steps in one frame.
    const MAX_STEPS: u32 = 8;

    fn new(grid: GridSettings<Self::Dim>, species: u32, seed: u32) -> Self;

    /// What the particles do.
    fn rules(&self, hand: Option<Hand>) -> Self::Rules;

    fn grid(&self) -> &GridSettings<Self::Dim>;

    fn grid_mut(&mut self) -> &mut GridSettings<Self::Dim>;

    /// Get ready for `count` particles, as crowded as `crowd`.
    fn set_count(&mut self, count: u32, crowd: Crowd) {
        self.grid_mut().radius = same_crowd::<Self::Dim>(crowd.radius, crowd.count, count);
    }

    /// The particles to start with.
    fn start(&self, count: u32, species: u32, seed: u32) -> Start<Self::Dim> {
        let mut rng = Rng::new(u64::from(seed), 1);
        Start::scattered(self.grid(), count, species, &mut rng).moving(self.start_speed(), &mut rng)
    }

    /// Get ready for another number of species.
    fn set_species(&mut self, _species: u32, _seed: u32) {}

    /// What [`Model::renew`] does, for its button.
    const RENEW: &'static str;

    /// Whether that needs other particles to start with.
    const RENEWS_START: bool = false;

    /// Other rules, chosen by the seed.
    fn renew(&mut self, seed: u32);

    /// Seconds that a step takes at normal speed.
    fn step_time(&self) -> f32;

    /// How far along their velocities to draw particles, `owed` seconds after the last step.
    fn ahead(&self, owed: f32) -> f32 {
        owed
    }

    /// How fast particles move at the start.
    fn start_speed(&self) -> f32 {
        0.0
    }

    /// About how far particles stay apart.
    fn apart(&self) -> f32;

    /// Sliders for the rules.
    fn controls(&mut self, ui: &mut egui::Ui);
}

/// A scene in the Particles tab.
const fn scene(
    slug: &'static str,
    label: &'static str,
    title: &'static str,
    badge: &'static str,
    keys: &'static [KeyCode],
) -> Scene {
    Scene {
        slug,
        tab: "Particles",
        label,
        title,
        badge,
        keys,
    }
}

/// The entry of a pair that is for `D`.
fn pick<D: Dim, T>([flat, deep]: [T; 2]) -> T {
    if D::AXES == 2 { flat } else { deep }
}

/// Everything the user can change.
#[derive(Debug, Clone, PartialEq)]
struct Choices<M> {
    model: M,
    count: u32,
    /// What the user chose last. The range follows from it when the count changes, so that
    /// changing it back brings back the same range.
    crowd: Crowd,
    species: u32,
    /// For the rules and the starting positions.
    seed: u32,
    /// Seconds of simulation in a second.
    speed: f32,
    /// Radius of a point, as a fraction of [`Model::apart`].
    size: f32,
    by_direction: bool,
}

impl<M: Model> Choices<M> {
    fn new(setup: ParticleSetup) -> Self {
        let preset = pick::<M::Dim, _>(M::PRESETS);
        let count = setup.count.unwrap_or(preset.count);
        let species = setup.species.unwrap_or(preset.species).min(M::MAX_SPECIES);
        let seed = setup.seed.unwrap_or(preset.seed);
        // As wide as most screens.
        let width = pick::<M::Dim, _>([1.6, 1.0]);
        let size = M::Dim::vec(|axis| if axis == 0 { width } else { 1.0 });
        let grid = GridSettings {
            lower: M::Dim::vec(|_| 0.0),
            size,
            wrap: M::Dim::per_axis(|_| M::WRAPS),
            radius: preset.radius,
        };
        let mut model = M::new(grid, species, seed);
        let mut crowd = Crowd {
            count: preset.count,
            radius: preset.radius,
        };
        model.set_count(count, crowd);
        let radius = &mut model.grid_mut().radius;
        if let Some(chosen) = setup.radius {
            *radius = chosen;
            crowd = Crowd {
                count,
                radius: chosen,
            };
        }
        *radius = radius.min(largest_radius::<M::Dim>(count, size));
        Self {
            model,
            count,
            crowd,
            species,
            seed,
            speed: 1.0,
            size: preset.size,
            by_direction: preset.by_direction,
        }
    }
}

/// What a [`World`] keeps on the GPU.
type Drawn<M> = (
    Particles<<M as Model>::Rules>,
    PointRenderer<<M as Model>::Dim>,
);

/// One kind of particles, with a camera and a clock.
struct World<M: Model> {
    start: Choices<M>,
    now: Choices<M>,
    view: View,
    /// The hand that follows the pointer while it grabs something.
    hand: Option<Grab>,
    clock: Clock,
    /// Steps to take before the next picture.
    due: u32,
    /// Steps since the particles were scattered.
    steps: u64,
    /// Scatter the particles before the next picture.
    scatter: bool,
    /// Created by the first draw.
    gpu: Option<Drawn<M>>,
}

/// Every kind of particles, for the list of simulations.
pub fn worlds(setup: ParticleSetup) -> Vec<Box<dyn Simulation>> {
    vec![
        Box::new(World::<ParticleLife<D2>>::new(setup)),
        Box::new(World::<ParticleLife<D3>>::new(setup)),
        Box::new(World::<Flock<D2>>::new(setup)),
        Box::new(World::<Flock<D3>>::new(setup)),
        Box::new(World::<Vicsek<D2>>::new(setup)),
        Box::new(World::<Vicsek<D3>>::new(setup)),
        Box::new(World::<Lenia<D2>>::new(setup)),
        Box::new(World::<Lenia<D3>>::new(setup)),
        Box::new(World::<Jelly<D2>>::new(setup)),
        Box::new(World::<Jelly<D3>>::new(setup)),
        Box::new(World::<Cloth<D2>>::new(setup)),
        Box::new(World::<Cloth<D3>>::new(setup)),
    ]
}

impl<M: Model> World<M> {
    fn new(setup: ParticleSetup) -> Self {
        let own = setup.scene == Some(pick::<M::Dim, _>(M::SCENES)[0].slug);
        let choices = Choices::new(if own { setup } else { ParticleSetup::default() });
        Self {
            start: choices.clone(),
            now: choices,
            view: view::<M::Dim>(),
            hand: None,
            clock: Clock::new(M::MAX_STEPS),
            due: 0,
            steps: 0,
            scatter: false,
            gpu: None,
        }
    }

    fn new_rules(&mut self) {
        self.now.seed = self.now.seed.wrapping_add(1);
        self.now.model.renew(self.now.seed);
        if M::RENEWS_START {
            self.restart();
        }
    }

    fn restart(&mut self) {
        self.scatter = true;
        self.steps = 0;
        self.due = 0;
        self.clock.owed = 0.0;
    }

    /// Bring the simulation up to date and draw it.
    fn render(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let Choices {
            model,
            count,
            species,
            seed,
            size,
            by_direction,
            ..
        } = &self.now;
        let hand = self.hand.map(|mut grab| {
            // A second in the simulation isn't one for the pointer.
            grab.velocity /= f64::from(self.now.speed);
            self.view.under(canvas, grab)
        });
        let rules = model.rules(hand);
        if self.scatter || self.gpu.is_none() {
            let start = model.start(*count, *species, *seed);
            let particles = Particles::new(target.gpu, rules.clone(), &start)
                .context("set up the particles")?;
            let points = match self.gpu.take() {
                Some((_, points)) => points,
                None => PointRenderer::new(target.gpu, target.format),
            };
            self.gpu = Some((particles, points));
            self.scatter = false;
        }
        let (particles, points) = self.gpu.as_mut().expect("created above if missing");
        if *particles.rules() != rules {
            particles.set_rules(target.gpu, rules)?;
        }
        if self.due > 0 {
            particles.encode(target.gpu, target.encoder, self.due);
            self.steps += u64::from(self.due);
            self.due = 0;
        }

        let mut colours = palette::wheel::<COLOURS>();
        if !by_direction {
            for (slot, colour) in colours.iter_mut().zip(palette::distinct(*species)) {
                *slot = colour;
            }
        }
        let far = match self.view.camera {
            Camera::Flat { .. } => [1.0, 2.0],
            Camera::Orbit { distance, .. } => [distance - 0.8, distance + 0.8],
        };
        points.encode(
            target.gpu,
            target.encoder,
            Picture {
                view: target.view,
                width: canvas.width,
                height: canvas.height,
            },
            &self.view.camera,
            &PointStyle {
                radius: size * model.apart(),
                shape: M::SHAPE,
                colours,
                colour_by: if *by_direction {
                    ColourBy::Direction
                } else {
                    ColourBy::Label
                },
                background: [0.002, 0.0025, 0.004],
                fade: far,
            },
            PointBuffers {
                positions: particles.positions(),
                velocities: particles.velocities(),
                labels: particles.labels(),
                count: particles.count(),
                ahead: model.ahead(self.clock.owed),
            },
        );
        Ok(())
    }
}

/// The whole box, with some room around it.
fn view<D: Dim>() -> View {
    if D::AXES == 2 {
        let camera = Camera::Flat {
            centre: Vec2::new(0.8, 0.5),
            height: 1.08,
        };
        View::new(camera, 0.02..=4.0)
    } else {
        let camera = Camera::Orbit {
            target: Vec3::splat(0.5),
            distance: 2.6,
            azimuth: 0.6,
            elevation: 0.35,
            fov: 0.7,
        };
        View::new(camera, 0.2..=8.0)
    }
}

impl<M: Model> Simulation for World<M> {
    fn scenes(&self) -> &'static [Scene] {
        pick::<M::Dim, _>(M::SCENES)
    }

    /// Carries on where it was.
    fn open(&mut self, _scene: usize, _fresh: bool, _canvas: &Canvas) {
        self.view.release();
        self.hand = None;
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = self.start.clone();
        self.view.reset();
        self.hand = None;
        self.clock.paused = false;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Right,
                pressed: true,
            } if M::GRABS => {
                self.hand = canvas.cursor.map(|(x, y)| Grab::still(DVec2::new(x, y)));
            }
            Input::Button { pressed: false, .. } => {
                self.view.input(input, canvas);
                self.hand = None;
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.clock.paused = !self.clock.paused,
            Input::Key(KeyCode::KeyN) => self.new_rules(),
            Input::Key(KeyCode::KeyC) => self.restart(),
            _ => self.view.input(input, canvas),
        }
    }

    fn step(&mut self, dt: f32, canvas: &Canvas) {
        if let (Some(grab), Some((x, y))) = (&mut self.hand, canvas.cursor)
            && dt > 0.0
        {
            let dt = f64::from(dt);
            let most = HAND_SPEED * f64::from(canvas.height);
            grab.velocity = ((DVec2::new(x, y) - grab.at) / dt).clamp_length_max(most);
            grab.at += grab.velocity * dt;
        }
        let step = self.now.model.step_time();
        let due = self.clock.pass(dt, self.now.speed, step);
        // Frames may go by without a picture.
        self.due = (self.due + due).min(self.clock.most);
    }

    /// The edges of the box.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let axes = M::Dim::AXES;
        let size = &self.now.model.grid().size;
        let corner = |bits: usize| {
            Vec3::from_array(std::array::from_fn(|axis| {
                if axis < axes && bits >> axis & 1 == 1 {
                    size[axis]
                } else {
                    0.0
                }
            }))
        };
        let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 170, 205, 46));
        for from in 0..1 << axes {
            for axis in 0..axes {
                let to = from | 1 << axis;
                if to != from
                    && let Some(a) = self.view.on_canvas(canvas, corner(from))
                    && let Some(b) = self.view.on_canvas(canvas, corner(to))
                {
                    painter.line_segment([a, b], stroke);
                }
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        ui.horizontal(|ui| {
            if ui
                .button(if self.clock.paused { "Play" } else { "Pause" })
                .clicked()
            {
                self.clock.paused = !self.clock.paused;
            }
            if ui.button(M::RENEW).clicked() {
                self.new_rules();
            }
            if ui.button("Scatter").clicked() {
                self.restart();
            }
        });
        let Choices {
            model,
            count,
            crowd,
            species,
            seed,
            speed,
            size,
            by_direction,
        } = &mut self.now;
        let mut restart = false;

        if labeled_slider(ui, "Particles", count, 1000..=MAX_PARTICLES, true) {
            model.set_count(*count, *crowd);
            restart = true;
        }
        if M::MAX_SPECIES > 1 && labeled_slider(ui, M::SPECIES, species, 1..=M::MAX_SPECIES, false)
        {
            model.set_species(*species, *seed);
            restart = true;
        }
        if M::RANGED {
            let grid = model.grid_mut();
            let [smallest, _] = PARTICLE_RADIUS;
            let largest = largest_radius::<M::Dim>(*count, grid.size);
            grid.radius = grid.radius.min(largest);
            if labeled_slider(ui, "Range", &mut grid.radius, smallest..=largest, true) {
                *crowd = Crowd {
                    count: *count,
                    radius: grid.radius,
                };
            }
        }
        model.controls(ui);

        section_label(ui, "VIEW");
        labeled_slider(ui, "Speed", speed, 0.1..=4.0, true);
        labeled_slider(ui, "Size", size, 0.1..=1.0, false);
        checkbox(ui, by_direction, "Colour by direction");
        let grid = model.grid_mut();
        let mut wrap = grid.wrap[0];
        if checkbox(ui, &mut wrap, "Edges wrap around").changed() {
            grid.wrap = M::Dim::per_axis(|_| wrap);
        }
        if restart {
            self.restart();
        }
    }

    fn hint(&self) -> &'static str {
        pick::<M::Dim, _>(M::HINTS)
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.render(target, canvas)
    }

    fn redraw(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let due = std::mem::take(&mut self.due);
        let result = self.render(target, canvas);
        self.due = due;
        result
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "particles: {:?}", self.now);
        if let Some(Grab { at, .. }) = self.hand {
            let _ = writeln!(out, "hand: {:.1} {:.1}", at.x, at.y);
        }
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "steps: {}", self.steps);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many pairs of particles notice each other when they are spread evenly.
    fn pairs<M: Model>(choices: &Choices<M>) -> f32 {
        let grid = choices.model.grid();
        let r = grid.radius;
        let ball = pick::<M::Dim, _>([PI * r * r, 4.0 / 3.0 * PI * r * r * r]);
        let space: f32 = (0..M::Dim::AXES).map(|axis| grid.size[axis]).product();
        let count = choices.count as f32;
        count * count * ball / space
    }

    fn check<M: Model>() {
        for count in [1, 1000, 300_000, MAX_PARTICLES] {
            for radius in [None, Some(PARTICLE_RADIUS[0]), Some(PARTICLE_RADIUS[1])] {
                let choices = Choices::<M>::new(ParticleSetup {
                    count: Some(count),
                    radius,
                    ..ParticleSetup::default()
                });
                let pairs = pairs(&choices);
                assert!(pairs < MAX_PAIRS * 1.001, "{count} {radius:?}: {pairs}");
            }
        }
    }

    #[test]
    fn no_setting_is_too_much_work() {
        check::<ParticleLife<D2>>();
        check::<ParticleLife<D3>>();
        check::<Flock<D2>>();
        check::<Flock<D3>>();
        check::<Vicsek<D2>>();
        check::<Vicsek<D3>>();
        check::<Lenia<D2>>();
        check::<Lenia<D3>>();
        check::<Jelly<D2>>();
        check::<Jelly<D3>>();
        check::<Cloth<D2>>();
        check::<Cloth<D3>>();
    }
}
