//! Particle life, in 2D and in 3D.

use std::f32::consts::{PI, TAU};
use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Sense, Stroke, StrokeKind};
use ferron_core::glam::{Vec2, Vec3, Vec4Swizzles as _};
use ferron_core::{Dim, Rng};
use ferron_particles::{
    Attraction, GridSettings, MAX_SPECIES, ParticleLife, ParticleLifeSettings, Start,
};
use ferron_view::palette;
use ferron_view::points::{
    COLOURS, PointBuffers, PointCamera, PointRenderer, PointStyle, PointTarget,
};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::widgets::{labeled_slider, section_label};

static FLAT: [Scene; 1] = [Scene {
    slug: "life-2d",
    tab: "Particles",
    label: "Life 2D",
    title: "Particle Life",
    badge: "2D",
    keys: &[KeyCode::KeyL],
}];

static DEEP: [Scene; 1] = [Scene {
    slug: "life-3d",
    tab: "Particles",
    label: "Life 3D",
    title: "Particle Life",
    badge: "3D",
    keys: &[KeyCode::KeyK],
}];

/// Most steps in one frame. If that isn't enough, the simulation runs slower than it should
/// instead of making the next frame even later.
const MAX_STEPS: u32 = 8;

/// Particles to start with.
const START: u32 = 20_000;

/// Most particles the slider offers.
pub const MAX_PARTICLES: u32 = 1_000_000;

/// Smallest and largest radius on offer. The box wraps around, so a third of its side is the most
/// that works.
pub const PARTICLE_RADIUS: [f32; 2] = [0.002, 0.3];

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

/// How to start particle life, with defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleSetup {
    pub count: Option<u32>,
    pub species: Option<u32>,
    pub radius: Option<f32>,
    pub seed: Option<u32>,
}

/// Everything the user can change.
#[derive(Debug, Clone, PartialEq)]
struct Rules<D: Dim> {
    settings: ParticleLifeSettings<D>,
    count: u32,
    /// For the attraction and the starting positions.
    seed: u32,
    /// Seconds of simulation in a second.
    speed: f32,
    /// Radius of a particle in the picture, as a fraction of the distance at which they repel.
    size: f32,
}

impl<D: Dim> Rules<D> {
    fn new(setup: ParticleSetup) -> Self {
        let flat = D::AXES == 2;
        let species = setup.species.unwrap_or(6);
        // These rules make cells with rings around them.
        let seed = setup.seed.unwrap_or(8);
        let count = setup.count.unwrap_or(START);
        // As wide as most screens.
        let size = D::vec(|axis| if flat && axis == 0 { 1.6 } else { 1.0 });
        let radius = setup
            .radius
            .unwrap_or_else(|| same_crowd::<D>(if flat { 0.03 } else { 0.09 }, START, count));
        Self {
            settings: ParticleLifeSettings {
                grid: GridSettings {
                    lower: D::vec(|_| 0.0),
                    size,
                    wrap: D::per_axis(|_| true),
                    radius: radius.min(largest_radius::<D>(count, size)),
                },
                core: 0.3,
                attraction: attraction(species, seed),
                strength: 10.0,
                half_life: 0.04,
                time_step: 0.01,
            },
            count,
            seed,
            speed: 1.0,
            size: 0.25,
        }
    }
}

/// The rules that belong to a seed.
fn attraction(species: u32, seed: u32) -> Attraction {
    Attraction::random(species, &mut Rng::new(u64::from(seed), 0))
}

/// `old` for a different number of species. New ones get rules that belong to the seed.
fn resized(old: &Attraction, species: u32, seed: u32) -> Attraction {
    let mut new = attraction(species, seed);
    let both = species.min(old.species());
    for who in 0..both {
        for whom in 0..both {
            new.set(who, whom, old.get(who, whom));
        }
    }
    new
}

pub struct Particles<D: Dim> {
    start: Rules<D>,
    rules: Rules<D>,
    camera: PointCamera,
    /// The button that holds the canvas.
    drag: Option<MouseButton>,
    paused: bool,
    /// Simulated seconds that have passed but were not enough for a step yet.
    owed: f32,
    /// Steps to take before the next picture.
    due: u32,
    /// Most steps in a frame for now. It drops when frames take long, so that the studio still
    /// answers on a slow computer.
    most: u32,
    /// Steps since the particles were scattered.
    steps: u64,
    /// Scatter the particles before the next picture.
    scatter: bool,
    /// Created by the first draw.
    gpu: Option<(ParticleLife<D>, PointRenderer<D>)>,
}

impl<D: Dim> Particles<D> {
    pub fn new(setup: ParticleSetup) -> Self {
        let rules = Rules::new(setup);
        Self {
            start: rules.clone(),
            rules,
            camera: camera::<D>(),
            drag: None,
            paused: false,
            owed: 0.0,
            due: 0,
            most: MAX_STEPS,
            steps: 0,
            scatter: false,
            gpu: None,
        }
    }

    fn new_rules(&mut self) {
        self.rules.seed = self.rules.seed.wrapping_add(1);
        let species = self.rules.settings.attraction.species();
        self.rules.settings.attraction = attraction(species, self.rules.seed);
    }

    fn restart(&mut self) {
        self.scatter = true;
        self.steps = 0;
        self.due = 0;
        self.owed = 0.0;
    }

    /// Let `dt` seconds pass, and work out how many steps that takes.
    fn pass(&mut self, dt: f32) {
        if self.paused {
            return;
        }
        if dt > 1.0 / 25.0 {
            self.most = (self.most / 2).max(1);
        } else if dt < 1.0 / 50.0 {
            self.most = (self.most + 1).min(MAX_STEPS);
        }
        let step = self.rules.settings.time_step;
        self.owed += dt * self.rules.speed;
        let due = (self.owed / step) as u32;
        self.owed -= due as f32 * step;
        // Frames may go by without a picture.
        self.due = (self.due + due).min(self.most);
    }

    /// Bring the simulation up to date and draw it.
    fn render(&mut self, target: Target<'_>, canvas: &Canvas) -> Result<()> {
        let Rules {
            settings,
            count,
            seed,
            size,
            ..
        } = &self.rules;
        if self.scatter || self.gpu.is_none() {
            let mut rng = Rng::new(u64::from(*seed), 1);
            let start = Start::scattered(settings, *count, &mut rng);
            let life = ParticleLife::new(target.gpu, settings.clone(), &start)
                .context("set up the particles")?;
            let points = match self.gpu.take() {
                Some((_, points)) => points,
                None => PointRenderer::new(target.gpu, target.format),
            };
            self.gpu = Some((life, points));
            self.scatter = false;
        }
        let (life, points) = self.gpu.as_mut().expect("created above if missing");
        if life.settings() != settings {
            life.set_settings(target.gpu, settings.clone())?;
        }
        if self.due > 0 {
            life.encode(target.gpu, target.encoder, self.due);
            self.steps += u64::from(self.due);
            self.due = 0;
        }

        let mut colours = [[0.0; 3]; COLOURS];
        for (slot, colour) in colours
            .iter_mut()
            .zip(palette::distinct(settings.attraction.species()))
        {
            *slot = colour;
        }
        let far = match self.camera {
            PointCamera::Flat { .. } => [1.0, 2.0],
            PointCamera::Orbit { distance, .. } => [distance - 0.8, distance + 0.8],
        };
        points.encode(
            target.gpu,
            target.encoder,
            PointTarget {
                view: target.view,
                width: canvas.width,
                height: canvas.height,
            },
            &self.camera,
            &PointStyle {
                radius: size * settings.core * settings.grid.radius,
                colours,
                background: [0.002, 0.0025, 0.004],
                fade: far,
            },
            PointBuffers {
                positions: life.positions(),
                velocities: life.velocities(),
                labels: life.labels(),
                count: life.count(),
                ahead: self.owed,
            },
        );
        Ok(())
    }
}

/// The whole box, with some room around it.
fn camera<D: Dim>() -> PointCamera {
    if D::AXES == 2 {
        PointCamera::Flat {
            centre: Vec2::new(0.8, 0.5),
            height: 1.08,
        }
    } else {
        PointCamera::Orbit {
            target: Vec3::splat(0.5),
            distance: 2.6,
            azimuth: 0.6,
            elevation: 0.35,
            fov: 0.7,
        }
    }
}

/// The place on the canvas of a point in the world, unless it is behind the camera.
fn on_canvas(camera: &PointCamera, canvas: &Canvas, point: Vec3) -> Option<Pos2> {
    let clip = camera.projection(canvas.aspect() as f32) * camera.view() * point.extend(1.0);
    (clip.w > 1e-3).then(|| {
        let at = clip.xy() / clip.w;
        Pos2::new(
            (at.x * 0.5 + 0.5) * canvas.width as f32,
            (0.5 - at.y * 0.5) * canvas.height as f32,
        )
    })
}

impl<D: Dim> Simulation for Particles<D> {
    fn scenes(&self) -> &'static [Scene] {
        if D::AXES == 2 { &FLAT } else { &DEEP }
    }

    /// Carries on where it was.
    fn open(&mut self, _scene: usize, _fresh: bool, _canvas: &Canvas) {
        self.drag = None;
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.rules = self.start.clone();
        self.camera = camera::<D>();
        self.paused = false;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        let height = canvas.height as f32;
        match input {
            Input::Button { pressed: false, .. } => self.drag = None,
            Input::Button { button, .. } => self.drag = Some(button),
            Input::Cursor(x, y) => {
                let (Some(_), Some((px, py))) = (self.drag, canvas.cursor) else {
                    return;
                };
                let moved = Vec2::new((x - px) as f32, (y - py) as f32);
                match &mut self.camera {
                    PointCamera::Flat {
                        centre,
                        height: shown,
                    } => {
                        let scale = *shown / height;
                        *centre += Vec2::new(-moved.x, moved.y) * scale;
                    }
                    PointCamera::Orbit {
                        azimuth, elevation, ..
                    } => {
                        *azimuth = (*azimuth - moved.x * 0.006).rem_euclid(TAU);
                        *elevation = (*elevation + moved.y * 0.006).clamp(-1.5, 1.5);
                    }
                }
            }
            Input::Scroll(lines) => {
                let factor = libm::expf(-lines * 0.1);
                match &mut self.camera {
                    PointCamera::Flat {
                        centre,
                        height: shown,
                    } => {
                        let zoomed = (*shown * factor).clamp(0.02, 4.0);
                        // Keep what is under the pointer there.
                        if let Some((x, y)) = canvas.cursor {
                            let from_middle = Vec2::new(
                                x as f32 - canvas.width as f32 / 2.0,
                                height / 2.0 - y as f32,
                            );
                            *centre += from_middle * (*shown - zoomed) / height;
                        }
                        *shown = zoomed;
                    }
                    PointCamera::Orbit { distance, .. } => {
                        *distance = (*distance * factor).clamp(0.2, 8.0);
                    }
                }
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.paused = !self.paused,
            Input::Key(KeyCode::KeyN) => self.new_rules(),
            Input::Key(KeyCode::KeyC) => self.restart(),
            _ => {}
        }
    }

    fn step(&mut self, dt: f32, _canvas: &Canvas) {
        self.pass(dt);
    }

    /// The edges of the box.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        let size = &self.rules.settings.grid.size;
        let corner = |bits: usize| {
            Vec3::from_array(std::array::from_fn(|axis| {
                if axis < D::AXES && bits >> axis & 1 == 1 {
                    size[axis]
                } else {
                    0.0
                }
            }))
        };
        let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 170, 205, 46));
        for from in 0..1 << D::AXES {
            for axis in 0..D::AXES {
                let to = from | 1 << axis;
                if to != from
                    && let Some(a) = on_canvas(&self.camera, canvas, corner(from))
                    && let Some(b) = on_canvas(&self.camera, canvas, corner(to))
                {
                    painter.line_segment([a, b], stroke);
                }
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        ui.horizontal(|ui| {
            if ui
                .button(if self.paused { "Play" } else { "Pause" })
                .clicked()
            {
                self.paused = !self.paused;
            }
            if ui.button("New rules").clicked() {
                self.new_rules();
            }
            if ui.button("Scatter").clicked() {
                self.restart();
            }
        });
        let Rules {
            settings,
            count,
            speed,
            size,
            seed,
        } = &mut self.rules;
        let mut restart = false;

        let before = *count;
        if labeled_slider(ui, "Particles", count, 1000..=MAX_PARTICLES, true) {
            settings.grid.radius = same_crowd::<D>(settings.grid.radius, before, *count);
            restart = true;
        }
        let mut species = settings.attraction.species();
        if labeled_slider(ui, "Species", &mut species, 1..=MAX_SPECIES, false) {
            settings.attraction = resized(&settings.attraction, species, *seed);
            restart = true;
        }

        section_label(ui, "RULES: ROWS ARE DRAWN TO COLUMNS, DRAG TO CHANGE");
        matrix(ui, &mut settings.attraction);
        labeled_slider(
            ui,
            "Range",
            &mut settings.grid.radius,
            PARTICLE_RADIUS[0]..=largest_radius::<D>(*count, settings.grid.size),
            true,
        );
        labeled_slider(ui, "Core", &mut settings.core, 0.05..=0.8, false);
        labeled_slider(ui, "Strength", &mut settings.strength, 0.0..=40.0, false);
        labeled_slider(
            ui,
            "Friction half-life",
            &mut settings.half_life,
            0.005..=1.0,
            true,
        );
        let mut wrap = settings.grid.wrap[0];
        if ui.checkbox(&mut wrap, "Edges wrap around").changed() {
            settings.grid.wrap = D::per_axis(|_| wrap);
        }

        section_label(ui, "VIEW");
        labeled_slider(ui, "Speed", speed, 0.1..=4.0, true);
        labeled_slider(ui, "Size", size, 0.1..=1.0, false);
        if restart {
            self.restart();
        }
    }

    fn hint(&self) -> &'static str {
        if D::AXES == 2 {
            "Drag Pan · Scroll Zoom · Space Pause · N New Rules · C Scatter · H Hide UI"
        } else {
            "Drag Orbit · Scroll Zoom · Space Pause · N New Rules · C Scatter · H Hide UI"
        }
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
        let _ = writeln!(out, "rules: {:?}", self.rules);
        let _ = writeln!(out, "camera: {:?}", self.camera);
        let _ = writeln!(out, "steps: {}", self.steps);
        let _ = writeln!(out, "paused: {}", self.paused);
    }
}

/// A table of who is drawn to whom. Dragging a cell up or down changes it.
fn matrix(ui: &mut egui::Ui, attraction: &mut Attraction) {
    let species = attraction.species();
    let colours: Vec<Color32> = palette::distinct(species)
        .into_iter()
        .map(|[r, g, b]| egui::Rgba::from_rgb(r, g, b).into())
        .collect();
    let cell = (ui.available_width() / (species + 1) as f32).min(24.0);
    let side = cell * (species + 1) as f32;
    let (area, _) = ui.allocate_exact_size(egui::Vec2::splat(side), Sense::hover());
    let place = |row: u32, column: u32| {
        Rect::from_min_size(
            area.min + egui::Vec2::new(column as f32, row as f32) * cell,
            egui::Vec2::splat(cell),
        )
        .shrink(1.0)
    };
    for (i, colour) in (0..species).zip(&colours) {
        for at in [place(i + 1, 0), place(0, i + 1)] {
            ui.painter()
                .circle_filled(at.center(), cell * 0.22, *colour);
        }
    }
    let mut pointed = None;
    for who in 0..species {
        for whom in 0..species {
            let at = place(who + 1, whom + 1);
            let id = ui.scope_id().with(("attraction", who, whom));
            let cell = ui.interact(at, id, Sense::click_and_drag());
            let mut value = attraction.get(who, whom);
            if cell.dragged() {
                value = (value - cell.drag_delta().y * 0.02).clamp(-1.0, 1.0);
                attraction.set(who, whom, value);
            }
            ui.painter().rect_filled(at, 2.0, attraction_colour(value));
            if cell.hovered() || cell.dragged() {
                pointed = Some((at, value));
            }
        }
    }
    if let Some((at, value)) = pointed {
        let painter = ui.painter();
        painter.rect_stroke(
            at,
            2.0,
            Stroke::new(1.0, Color32::WHITE),
            StrokeKind::Outside,
        );
        painter.text(
            Pos2::new(area.right() + 6.0, at.center().y),
            Align2::LEFT_CENTER,
            format!("{value:+.2}"),
            FontId::monospace(10.0),
            Color32::from_rgb(212, 220, 232),
        );
    }
}

/// Blue for attraction, orange for repulsion, dark in between.
fn attraction_colour(value: f32) -> Color32 {
    let strongest = if value > 0.0 {
        [86.0, 168.0, 255.0]
    } else {
        [255.0, 140.0, 56.0]
    };
    let neutral = [30.0, 34.0, 44.0];
    let [r, g, b] = std::array::from_fn(|i| {
        let amount = value.abs().min(1.0);
        (neutral[i] + (strongest[i] - neutral[i]) * amount) as u8
    });
    Color32::from_rgb(r, g, b)
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;

    /// How many pairs of particles notice each other when they are spread evenly.
    fn pairs<D: Dim>(rules: &Rules<D>) -> f32 {
        let grid = &rules.settings.grid;
        let r = grid.radius;
        let ball = if D::AXES == 2 {
            PI * r * r
        } else {
            4.0 / 3.0 * PI * r * r * r
        };
        let space: f32 = (0..D::AXES).map(|axis| grid.size[axis]).product();
        let count = rules.count as f32;
        count * count * ball / space
    }

    fn check<D: Dim>() {
        for count in [1, 1000, START, 300_000, MAX_PARTICLES] {
            for radius in [None, Some(0.002), Some(0.3)] {
                let rules = Rules::<D>::new(ParticleSetup {
                    count: Some(count),
                    radius,
                    ..ParticleSetup::default()
                });
                let pairs = pairs(&rules);
                assert!(pairs < MAX_PAIRS * 1.001, "{count} {radius:?}: {pairs}");
            }
            // Dragging the slider there and back changes nothing.
            if count >= 1000 {
                let there = same_crowd::<D>(0.03, START, count);
                let back = same_crowd::<D>(there, count, START);
                assert!((back - 0.03).abs() < 1e-6, "{count}: {back}");
            }
        }
    }

    #[test]
    fn no_setting_is_too_much_work() {
        check::<D2>();
        check::<D3>();
    }

    #[test]
    fn slow_frames_take_fewer_steps() {
        let mut particles = Particles::<D2>::new(ParticleSetup::default());
        let mut due = |dt| {
            particles.due = 0;
            particles.pass(dt);
            particles.due
        };
        assert_eq!([due(0.1), due(0.1), due(0.1), due(0.1)], [4, 2, 1, 1]);
        for _ in 0..MAX_STEPS {
            due(0.01);
        }
        assert_eq!(particles.most, MAX_STEPS);
    }
}
