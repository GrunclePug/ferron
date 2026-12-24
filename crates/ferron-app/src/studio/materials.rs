//! Sand, snow, mud, jelly and water, in 2D and in 3D.

mod light;
mod parts;
mod scenes;

use std::fmt::Write as _;

use anyhow::{Context as _, Result};
use egui::{Color32, Painter, RichText, Stroke};
use ferron_core::glam::{DVec2, Quat, Vec3};
use ferron_core::{D2, D3, Dim, Rng};
use ferron_gpu::GpuContext;
use ferron_grid::surface::Particles;
use ferron_materials::{
    Contact, Hand, Law, Material, Matter, MatterSettings, Obstacle, Piece, Shape, Start, Tool,
};
use ferron_view::camera::{Camera, Picture};
use ferron_view::matter::{LOOKS, Look, MatterBuffers, MatterRenderer, MatterStyle, Things};
use ferron_view::solids::{self, Batch, Solid};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use super::clock::Clock;
use super::lit::{Grid, Light, Matters};
use super::simulation::{Canvas, Input, Scene, Simulation, Target};
use super::view::{Grab, View};
use super::widgets::{checkbox, chip, labeled_slider, section_label};
use parts::Part;

pub(super) use scenes::SAND;
use scenes::{COUNT, Lump, Plan, Preset, Progress, Thing, preset};

/// Smallest and largest number of grains on offer.
pub const GRAINS: [u32; 2] = [500, 1_000_000];

/// Cells of the grid for two grains side by side.
const CELL: f32 = 2.0;

/// Most steps in a frame.
const MAX_STEPS: u32 = 128;

/// How irregular grains are at the start.
const JITTER: f32 = 0.6;

/// How quickly matter follows the hand, in 1 over seconds.
const GRIP: f32 = 60.0;

/// How fast a hand can move, in heights of the canvas per second.
const HAND_SPEED: f64 = 1.5;

/// Radius of the ball that pushes things, as a part of the reach of a hand, and how fast it can
/// be, in metres per second.
const PUSHER: f32 = 0.9;
const PUSH_SPEED: f32 = 4.0;

/// How wide a cut is at least, in metres.
const CUT: f32 = 0.02;

/// Pictures between two looks at the forces, which have to wait for the GPU.
const LOOK_EVERY: u32 = 10;

/// The speed with the brightest colour, in metres per second.
const TOP_SPEED: f32 = 4.0;

const BACKGROUND: [f32; 3] = [0.006, 0.0075, 0.011];

const PUSHER_COLOUR: [f32; 3] = [0.55, 0.30, 0.05];

const FLAT_HINT: &str = "Drag Pan · Right-Drag Grab, Push or Cut · Scroll Zoom · Space Pause · N New Start · C Start Over · H Hide UI";
const DEEP_HINT: &str = "Drag Orbit · Right-Drag Grab, Push or Cut · Scroll Zoom · Space Pause · N New Start · C Start Over · H Hide UI";

/// How to start one of the scenes, with its defaults for what is `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MaterialSetup {
    /// The scene this is for. All others start with their defaults.
    pub scene: Option<&'static str>,
    pub count: Option<u32>,
    pub seed: Option<u32>,
    /// Simulated seconds in a second.
    pub speed: Option<f32>,
    /// Draw matter in 3D the quick way, without following light through the scene.
    pub quick: bool,
    /// Show followed light as it comes, without ray reconstruction.
    pub raw: bool,
}

/// What the pointer does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pointer {
    Grab,
    Push,
    Cut,
}

/// Everything the user can change.
#[derive(Debug, Clone, PartialEq)]
struct Choices {
    count: u32,
    seed: u32,
    gravity: f32,
    materials: Vec<Material>,
    pointer: Pointer,
    /// Seconds of simulation in a second.
    speed: f32,
    /// Whether colours show how fast grains are.
    by_speed: bool,
}

/// A part of something solid, ready to draw.
struct Drawn {
    part: Part,
    shape: solids::Shape,
    /// The thing it belongs to, or a place of its own.
    on: Result<usize, Vec3>,
}

/// A scene on the GPU.
struct Stage<D: Dim> {
    matter: Matter<D>,
    /// For the number of each grain, its colour.
    colours: wgpu::Buffer,
    things: Vec<Thing<D>>,
    drawn: Vec<Drawn>,
    /// The distance between grains.
    spacing: f32,
}

/// The scenes in 2D or in 3D, with a camera and a clock.
struct World<D: Dim> {
    setup: MaterialSetup,
    scene: usize,
    now: Choices,
    view: View,
    clock: Clock,
    /// Steps to take before the next picture.
    due: u32,
    /// Steps since the start.
    steps: u64,
    /// Whether there was no time for all steps in the last frame.
    late: bool,
    progress: Progress,
    /// When the act happens on its own.
    next_act: f32,
    /// The hand that follows the pointer while a button is down.
    hand: Option<Grab>,
    /// The ball that pushes things: its place and its velocity.
    pusher: Option<(Vec3, Vec3)>,
    /// The force on the thing that is measured, in newtons, and pictures since the last look.
    force: Option<Vec3>,
    looked: u32,
    /// Created by the first draw.
    stage: Option<Stage<D>>,
    renderer: Option<MatterRenderer<D>>,
    /// Draw matter in 3D the quick way.
    quick: bool,
    light: Light,
}

/// The scenes in 2D and in 3D, for the list of simulations.
pub fn worlds(setup: MaterialSetup) -> [Box<dyn Simulation>; 2] {
    [
        Box::new(World::<D2>::new(setup)),
        Box::new(World::<D3>::new(setup)),
    ]
}

fn scenes<D: Dim>() -> &'static [Scene; COUNT] {
    if D::AXES == 2 {
        &scenes::FLAT
    } else {
        &scenes::DEEP
    }
}

/// The three coordinates of a vector, with a third one of 0 in 2D.
fn wide<D: Dim>(v: D::Vec) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|axis| {
        if axis < D::AXES { v[axis] } else { 0.0 }
    }))
}

fn vec<D: Dim>(v: Vec3) -> D::Vec {
    D::vec(|axis| v[axis])
}

/// How much room matter takes up, by trying places. An area in 2D.
fn volume<D: Dim>(lump: &Lump) -> f32 {
    const TRIES: u16 = 50;
    let size = lump.upper - lump.lower;
    let at = |i: u16| (f32::from(i) + 0.5) / f32::from(TRIES);
    let deep = D::AXES == 3;
    let mut inside = 0_u32;
    for z in 0..if deep { TRIES } else { 1 } {
        for y in 0..TRIES {
            for x in 0..TRIES {
                let part = Vec3::new(at(x), at(y), if deep { at(z) } else { 0.0 });
                let place = lump.lower + size * part;
                inside += u32::from((lump.inside)(flattened::<D>(place)));
            }
        }
    }
    let tries = f32::from(TRIES);
    let all = if deep {
        tries * tries * tries / size.z
    } else {
        tries * tries
    };
    size.x * size.y * inside as f32 / all
}

/// A place in 2D has no depth.
fn flattened<D: Dim>(place: Vec3) -> Vec3 {
    if D::AXES == 2 {
        place.with_z(0.0)
    } else {
        place
    }
}

/// The grains of a plan with their colours, and the distance between them.
fn fill<D: Dim>(plan: &Plan<D>, count: u32, seed: u32) -> (Start<D>, Vec<u32>, f32) {
    let all: f32 = plan.lumps.iter().map(volume::<D>).sum();
    let each = all / count as f32;
    let spacing = if D::AXES == 2 {
        libm::sqrtf(each)
    } else {
        libm::cbrtf(each)
    };
    let mut rng = Rng::new(u64::from(seed), 1);
    let mut start = Start::default();
    let mut colours = vec![];
    for lump in &plan.lumps {
        let piece = Piece {
            material: lump.stuff,
            lower: vec::<D>(lump.lower),
            upper: vec::<D>(lump.upper),
            spacing,
            velocity: vec::<D>(lump.velocity),
            jitter: JITTER,
        };
        start.fill(&piece, &mut rng, |at| (lump.inside)(wide::<D>(at)));
        let new = &start.positions[colours.len()..];
        let new: Vec<u32> = new.iter().map(|at| (lump.colour)(wide::<D>(*at))).collect();
        colours.extend(new);
    }
    (start, colours, spacing)
}

/// The box of a plan with cells for grains this far apart.
fn settings<D: Dim>(plan: &Plan<D>, now: &Choices, spacing: f32) -> MatterSettings<D> {
    let cell = CELL * spacing;
    let size = plan.upper - plan.lower;
    let cells = D::per_axis(|axis| (size[axis] / cell - 1e-3).ceil().max(1.0) as u32);
    let lower = D::vec(|axis| {
        // Cells that don't fit stick out on both sides, and at the top.
        let over = cells[axis] as f32 * cell - size[axis];
        plan.lower[axis] - if axis == 1 { 0.0 } else { over / 2.0 }
    });
    MatterSettings {
        lower,
        cell,
        cells,
        walls: D::per_axis(|axis| {
            Some(if axis == 1 {
                [plan.floor, Contact::SLIPPERY]
            } else {
                [plan.sides; 2]
            })
        }),
        gravity: D::vec(|axis| if axis == 1 { -now.gravity } else { 0.0 }),
        time_step: MatterSettings::<D>::longest_time_step(&now.materials, cell),
        materials: now.materials.clone(),
    }
}

/// What pushes things for the pointer.
fn pusher_shape<D: Dim>(preset: &Preset<D>) -> Shape<D> {
    Shape::Ball {
        radius: PUSHER * preset.hand,
    }
}

impl<D: Dim> Stage<D> {
    fn new(
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        preset: &Preset<D>,
        now: &Choices,
    ) -> Result<Self> {
        let plan = (preset.plan)();
        let (mut start, colours, spacing) = fill(&plan, now.count, now.seed);
        let settings = settings(&plan, now, spacing);
        pack(&mut start, &settings);
        let mut drawn = vec![];
        let mut add = |part: Part, on| {
            let shape = solids::Shape::new(gpu, &part.mesh);
            drawn.push(Drawn { part, shape, on });
        };
        if D::AXES == 2 {
            let (lower, upper) = (settings.lower, settings.upper());
            for (part, at) in parts::frame(wide::<D>(lower), wide::<D>(upper), preset.walls) {
                add(part, Err(at));
            }
        }
        for (i, thing) in plan.things.iter().enumerate() {
            for part in parts::parts(&thing.obstacle.shape, thing.colour, thing.glass) {
                add(part, Ok(i));
            }
        }
        // Drawn only while it pushes something.
        for part in parts::parts(&pusher_shape::<D>(preset), PUSHER_COLOUR, false) {
            add(part, Ok(plan.things.len()));
        }
        let matter = Matter::new(gpu, &settings, &start).context("set up the materials")?;
        let buffer = gpu.storage_buffer("material-colours", matter.count());
        gpu.record_write(encoder, &buffer, &colours);
        Ok(Self {
            matter,
            colours: buffer,
            things: plan.things,
            drawn,
            spacing,
        })
    }
}

/// Move grains into the box that are beside it, because its cells are a hair too small for it.
fn pack<D: Dim>(start: &mut Start<D>, settings: &MatterSettings<D>) {
    let (lower, upper) = (settings.lower, settings.upper());
    for place in &mut start.positions {
        *place = D::vec(|axis| place[axis].clamp(lower[axis], upper[axis]));
    }
}

/// How fast something has to move and turn to get from one pose to another in some time.
fn towards(from: (Vec3, Quat), to: (Vec3, Quat), time: f32) -> (Vec3, Vec3) {
    let turn = to.1 * from.1.inverse();
    // The shorter way around.
    let turn = if turn.w < 0.0 { -turn } else { turn };
    ((to.0 - from.0) / time, turn.to_scaled_axis() / time)
}

impl<D: Dim> World<D> {
    fn new(setup: MaterialSetup) -> Self {
        let own = scenes::<D>()
            .iter()
            .position(|scene| Some(scene.slug) == setup.scene);
        let scene = own.unwrap_or(0);
        let mut world = Self {
            setup,
            scene,
            now: Self::choices(setup, scene),
            view: preset::<D>(scene).view(),
            clock: Clock::new(MAX_STEPS),
            due: 0,
            steps: 0,
            late: false,
            progress: Progress::default(),
            next_act: f32::INFINITY,
            hand: None,
            pusher: None,
            force: None,
            looked: 0,
            stage: None,
            renderer: None,
            quick: setup.quick,
            light: Light::new(setup.raw),
        };
        world.restart();
        world
    }

    /// What a scene starts with.
    fn choices(setup: MaterialSetup, scene: usize) -> Choices {
        let own = setup.scene == Some(scenes::<D>()[scene].slug);
        let setup = if own { setup } else { MaterialSetup::default() };
        let preset = preset::<D>(scene);
        Choices {
            count: setup.count.unwrap_or(preset.count),
            seed: setup.seed.unwrap_or(1),
            gravity: 9.81,
            materials: preset.stuff.iter().map(|stuff| stuff.material).collect(),
            pointer: if preset.cut {
                Pointer::Cut
            } else {
                Pointer::Grab
            },
            speed: setup.speed.unwrap_or(1.0),
            by_speed: false,
        }
    }

    /// Whether the picture is made of light that is followed.
    fn follows(&self) -> bool {
        D::AXES == 3 && !self.quick && !self.now.by_speed
    }

    fn restart(&mut self) {
        self.stage = None;
        self.light.cut();
        self.due = 0;
        self.steps = 0;
        self.clock.owed = 0.0;
        self.progress = Progress::default();
        self.next_act = preset::<D>(self.scene)
            .act
            .map_or(f32::INFINITY, |act| act.first);
        self.hand = None;
        self.pusher = None;
        self.force = None;
        self.looked = 0;
    }

    fn renew(&mut self) {
        self.now.seed = self.now.seed.wrapping_add(1);
        self.restart();
    }

    /// Begin the act of the scene now.
    fn act(&mut self) {
        if let Some(act) = preset::<D>(self.scene).act {
            self.progress.acts += 1;
            self.progress.began = self.progress.time;
            self.next_act = self.progress.time + act.every;
        }
    }

    /// Where the ball that pushes should be.
    fn pushed_to(&self, canvas: &Canvas, grab: Grab, radius: f32) -> Option<Vec3> {
        let hand = self.view.under(canvas, grab);
        if D::AXES == 2 {
            return Some(hand.at);
        }
        // On the floor, where the pointer points.
        let down = -hand.along.y;
        (down > 1e-3).then(|| hand.at + hand.along * (hand.at.y - radius) / down)
    }

    /// Let the scene go on by the steps that are due.
    fn advance(&mut self, target: &mut Target<'_>, canvas: &Canvas) -> Result<()> {
        let preset = preset::<D>(self.scene);
        if self.stage.is_none() {
            let stage = Stage::new(target.gpu, target.encoder, &preset, &self.now)?;
            self.stage = Some(stage);
        }
        let due = std::mem::take(&mut self.due);
        if due == 0 {
            return Ok(());
        }
        let radius = PUSHER * preset.hand;
        let pushing = self.now.pointer == Pointer::Push && preset.push;
        let place = match self.hand {
            Some(grab) if pushing => self.pushed_to(canvas, grab, radius),
            _ => None,
        };
        let Some(stage) = &mut self.stage else {
            return Ok(());
        };
        let matter = &mut stage.matter;
        let mut settings = matter.settings().clone();
        settings.gravity = D::vec(|axis| if axis == 1 { -self.now.gravity } else { 0.0 });
        settings.materials.clone_from(&self.now.materials);
        settings.time_step =
            MatterSettings::<D>::longest_time_step(&settings.materials, settings.cell);
        if *matter.settings() != settings {
            matter
                .set_settings(&settings)
                .context("change the materials")?;
        }
        let time = settings.time_step * due as f32;
        self.progress.time += time;
        if self.progress.time >= self.next_act {
            self.act();
        }
        let Some(stage) = &mut self.stage else {
            return Ok(());
        };
        let matter = &mut stage.matter;

        let mut obstacles: Vec<Obstacle<D>> = vec![];
        for (i, thing) in stage.things.iter().enumerate() {
            let now = matter.obstacles().get(i).copied();
            let mut obstacle = now.unwrap_or_else(|| thing.at(Progress::default()));
            if thing.motion.is_some() {
                let to = thing.at(self.progress);
                let [from, to] = [obstacle, to].map(|at| (wide::<D>(at.place), at.turn));
                let (velocity, spin) = towards(from, to, time);
                obstacle.velocity = vec::<D>(velocity);
                obstacle.spin = spin;
            }
            obstacles.push(obstacle);
        }
        self.pusher = place.map(|place| {
            let (lower, upper) = (wide::<D>(settings.lower), wide::<D>(settings.upper()));
            let room = Vec3::splat(radius).min((upper - lower) / 2.0);
            let place = place.clamp(lower + room, upper - room);
            // It appears where the pointer is, and then follows it.
            let from = self.pusher.map_or(place, |(at, _)| at);
            let velocity = ((place - from) / time).clamp_length_max(PUSH_SPEED);
            (from, velocity)
        });
        if let Some((at, velocity)) = self.pusher {
            obstacles.push(Obstacle {
                velocity: vec::<D>(velocity),
                ..Obstacle::resting(
                    pusher_shape(&preset),
                    vec::<D>(at),
                    Contact::Slide { friction: 0.3 },
                )
            });
            self.pusher = Some((at + velocity * time, velocity));
        }
        matter
            .set_obstacles(&obstacles)
            .context("move the things")?;

        let tool = match self.now.pointer {
            Pointer::Grab => Some(Tool::Grab(GRIP)),
            Pointer::Cut => Some(Tool::Cut),
            Pointer::Push => None,
        };
        matter.set_hand(self.hand.zip(tool).map(|(mut grab, tool)| {
            // A second in the simulation isn't one for the pointer.
            grab.velocity /= f64::from(self.now.speed);
            let hand = self.view.under(canvas, grab);
            Hand {
                at: vec::<D>(hand.at),
                along: hand.along,
                velocity: vec::<D>(hand.velocity),
                reach: match tool {
                    Tool::Cut => CUT.max(1.5 * settings.cell),
                    Tool::Grab(_) => preset.hand,
                },
                tool,
            }
        }));

        // The forces in the last picture. The GPU is most likely done with it.
        self.looked += 1;
        if let Some((thing, _)) = preset.measured
            && self.looked >= LOOK_EVERY
            && self.steps > 0
        {
            self.looked = 0;
            let pushes = matter.read_pushes(target.gpu).context("read the forces")?;
            self.force = pushes.obstacles.get(thing).map(|push| push.force);
        }
        matter.encode(target.gpu, target.encoder, due);
        self.steps += u64::from(due);
        Ok(())
    }

    /// Follow light through the scene as it is, and draw that.
    fn follow(&mut self, target: &mut Target<'_>, canvas: &Canvas) -> Result<()> {
        let Some(stage) = &self.stage else {
            return Ok(());
        };
        let preset = preset::<D>(self.scene);
        let settings = stage.matter.settings();
        let room = [settings.lower, settings.upper()].map(wide::<D>);
        let grid = Grid::around(room, stage.spacing);
        let things = stage.things.iter().map(|thing| &thing.obstacle);
        let mut obstacles: Vec<_> = things.copied().collect();
        for (obstacle, now) in obstacles.iter_mut().zip(stage.matter.obstacles()) {
            *obstacle = *now;
        }
        let colours = stage.things.iter().map(|thing| thing.colour);
        let mut colours: Vec<_> = colours.collect();
        if let Some((at, _)) = self.pusher {
            let shape = pusher_shape(&preset);
            obstacles.push(Obstacle::resting(shape, vec::<D>(at), Contact::Stick));
            colours.push(PUSHER_COLOUR);
        }
        let solids = obstacles.iter().zip(&colours);
        let solids =
            solids.flat_map(|(obstacle, colour)| light::things(obstacle, *colour, stage.spacing));
        let (lit, kinds) = light::lit(preset.stuff, solids.collect(), &grid, room);
        let colours: Vec<_> = preset.stuff.iter().map(|stuff| stuff.look.colour).collect();
        let matters = Matters {
            grid,
            spacing: stage.spacing,
            walls: room,
            solids: &light::solids(&obstacles),
            particles: Particles {
                positions: stage.matter.positions(),
                velocities: stage.matter.velocities(),
                labels: stage.matter.labels(),
                colours: Some(&stage.colours),
                count: stage.matter.count(),
            },
            calm: light::CALM,
            ahead: 0.0,
            kind_bits: 0xf,
            kinds: &kinds,
            colours: Some(&colours),
            stained: light::stained(preset.stuff),
        };
        let time = f64::from(self.progress.time);
        let camera = &self.view.camera;
        self.light
            .draw(target, canvas, camera, &lit, &matters, time)
    }

    /// Draw the scene as it is.
    fn show(&mut self, target: &mut Target<'_>, canvas: &Canvas) -> Result<()> {
        if self.follows() {
            return self.follow(target, canvas);
        }
        self.light.cut();
        let Some(stage) = &self.stage else {
            return Ok(());
        };
        let preset = preset::<D>(self.scene);
        let place = |on: Result<usize, Vec3>| -> Option<(Vec3, Quat)> {
            match on {
                Err(place) => Some((place, Quat::IDENTITY)),
                Ok(i) if i < stage.things.len() => {
                    let resting = &stage.things[i].obstacle;
                    let now = stage.matter.obstacles().get(i).unwrap_or(resting);
                    Some((wide::<D>(now.place), now.turn))
                }
                Ok(_) => self.pusher.map(|(at, _)| (at, Quat::IDENTITY)),
            }
        };
        let solids: Vec<(&Drawn, Solid)> = stage
            .drawn
            .iter()
            .filter_map(|drawn| {
                let (at, turn) = place(drawn.on)?;
                Some((drawn, drawn.part.solid(at, turn)))
            })
            .collect();
        let batches = |glass: bool| -> Vec<Batch<'_>> {
            solids
                .iter()
                .filter(|(drawn, _)| drawn.part.glass == glass)
                .map(|(drawn, solid)| Batch {
                    shape: &drawn.shape,
                    solids: std::slice::from_ref(solid),
                })
                .collect()
        };
        let mut looks = [Look::PLAIN; LOOKS];
        for (look, stuff) in looks.iter_mut().zip(preset.stuff) {
            *look = stuff.look;
        }
        self.renderer
            .get_or_insert_with(|| MatterRenderer::new(target.gpu, target.format))
            .encode(
                target.gpu,
                target.encoder,
                Picture {
                    view: target.view,
                    width: canvas.width,
                    height: canvas.height,
                },
                &self.view.camera,
                &MatterStyle {
                    radius: stage.spacing / 2.0,
                    looks,
                    top_speed: self.now.by_speed.then_some(TOP_SPEED),
                    background: BACKGROUND,
                    floor: Some(0.0),
                    lines: 0.2,
                    stage: preset.stage,
                },
                MatterBuffers {
                    positions: stage.matter.positions(),
                    velocities: stage.matter.velocities(),
                    labels: stage.matter.labels(),
                    colours: &stage.colours,
                    count: stage.matter.count(),
                },
                Things {
                    solids: &batches(false),
                    glass: &batches(true),
                },
            );
        Ok(())
    }

    fn facts(&self) -> Vec<(&'static str, String)> {
        let Some(stage) = &self.stage else {
            return vec![];
        };
        let settings = stage.matter.settings();
        let mut facts = vec![
            ("Grains", stage.matter.count().to_string()),
            ("Cell of the grid", format!("{:.1} mm", settings.cell * 1e3)),
            ("Time step", format!("{:.3} ms", settings.time_step * 1e3)),
            ("Time", format!("{:.1} s", self.progress.time)),
        ];
        if let Some((_, name)) = preset::<D>(self.scene).measured {
            // In 2D for a slice one metre deep.
            let unit = if D::AXES == 2 { "N/m" } else { "N" };
            // Always there, so that nothing in the panel moves when the first one is known.
            let force = self
                .force
                .map_or("-".to_string(), |force| format!("{:.0}", force.length()));
            facts.push((name, format!("{force} {unit}")));
        }
        if self.follows() {
            facts.extend(self.light.follower.facts());
        }
        facts
    }
}

/// Sliders for a material.
fn change(ui: &mut egui::Ui, material: &mut Material) {
    match &mut material.law {
        Law::Elastic {
            stiffness,
            breaks_at,
            ..
        } => {
            let mut kilo = *stiffness / 1e3;
            if labeled_slider(ui, "Stiffness (kPa)", &mut kilo, 10.0..=1000.0, true) {
                *stiffness = kilo * 1e3;
            }
            let mut breaks = breaks_at.is_finite();
            if checkbox(ui, &mut breaks, "Can break").changed() {
                *breaks_at = if breaks { 1.6 } else { f32::INFINITY };
            }
            if breaks {
                labeled_slider(ui, "Breaks at", breaks_at, 1.05..=4.0, true);
            }
        }
        Law::Sand {
            friction, cohesion, ..
        } => {
            let mut angle = friction.to_degrees();
            if labeled_slider(ui, "Friction (°)", &mut angle, 5.0..=50.0, false) {
                *friction = angle.to_radians();
            }
            labeled_slider(ui, "Cohesion (Pa)", cohesion, 0.0..=4000.0, false);
        }
        Law::Snow {
            crumbles_at,
            hardening,
            ..
        } => {
            labeled_slider(ui, "Crumbles at", crumbles_at, 0.001..=0.05, true);
            labeled_slider(ui, "Hardening", hardening, 0.0..=20.0, false);
        }
        Law::Mud {
            yields_at,
            thickness,
            ..
        } => {
            labeled_slider(ui, "Flows at (Pa)", yields_at, 1.0..=4000.0, true);
            labeled_slider(ui, "Thickness", thickness, 0.0..=400.0, false);
        }
        Law::Liquid { viscosity, .. } => {
            labeled_slider(ui, "Viscosity (Pa s)", viscosity, 0.001..=100.0, true);
        }
    }
}

impl<D: Dim> Simulation for World<D> {
    fn scenes(&self) -> &'static [Scene] {
        scenes::<D>()
    }

    fn open(&mut self, scene: usize, fresh: bool, canvas: &Canvas) {
        self.view.release();
        self.hand = None;
        if fresh || scene != self.scene {
            self.scene = scene;
            self.reset(canvas);
        }
    }

    fn reset(&mut self, _canvas: &Canvas) {
        self.now = Self::choices(self.setup, self.scene);
        self.view = preset::<D>(self.scene).view();
        self.clock.paused = false;
        self.restart();
    }

    fn input(&mut self, input: Input, canvas: &Canvas) {
        match input {
            Input::Button {
                button: MouseButton::Right,
                pressed: true,
            } => {
                self.hand = canvas.cursor.map(|(x, y)| Grab::still(DVec2::new(x, y)));
            }
            Input::Button { pressed: false, .. } => {
                self.view.input(input, canvas);
                self.hand = None;
            }
            Input::Key(KeyCode::Space | KeyCode::KeyP) => self.clock.paused = !self.clock.paused,
            Input::Key(KeyCode::KeyN) => self.renew(),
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
        // Until the first picture there are no steps.
        let Some(stage) = &self.stage else {
            return;
        };
        let step = stage.matter.settings().time_step;
        let asked = ((self.clock.owed + dt * self.now.speed) / step) as u32;
        let due = self.clock.pass(dt, self.now.speed, step);
        self.late = !self.clock.paused && due < asked;
        // Frames may go by without a picture.
        self.due = (self.due + due).min(MAX_STEPS);
    }

    /// The edges of the box, and what the hand reaches.
    fn paint(&self, painter: &Painter, canvas: &Canvas) {
        if let Some(stage) = &self.stage
            && D::AXES == 3
        {
            let settings = stage.matter.settings();
            let (lower, upper) = (wide::<D>(settings.lower), wide::<D>(settings.upper()));
            let corner = |bits: usize| {
                Vec3::from_array(std::array::from_fn(|axis| {
                    if bits >> axis & 1 == 1 {
                        upper[axis]
                    } else {
                        lower[axis]
                    }
                }))
            };
            let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 170, 205, 40));
            for from in 0..8 {
                for axis in 0..3 {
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
        if let Some(grab) = self.hand
            && self.now.pointer != Pointer::Push
        {
            let reach = if self.now.pointer == Pointer::Cut {
                CUT
            } else {
                preset::<D>(self.scene).hand
            };
            let seen = match self.view.camera {
                Camera::Flat { height, .. } => height,
                Camera::Orbit { distance, fov, .. } => 2.0 * distance * libm::tanf(fov / 2.0),
            };
            let at = egui::Pos2::new(grab.at.x as f32, grab.at.y as f32);
            let stroke = Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 255, 255, 140));
            painter.circle_stroke(at, reach / seen * canvas.height as f32, stroke);
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, _canvas: &Canvas) {
        let preset = preset::<D>(self.scene);
        ui.horizontal(|ui| {
            let text = if self.clock.paused { "Play" } else { "Pause" };
            if ui.button(text).clicked() {
                self.clock.paused = !self.clock.paused;
            }
            if let Some(act) = preset.act
                && ui.button(act.name).clicked()
            {
                self.act();
            }
            if ui.button("Start over").clicked() {
                self.restart();
            }
        });
        let [fewest, most] = GRAINS;
        if labeled_slider(ui, "Grains", &mut self.now.count, fewest..=most, true) {
            self.restart();
        }
        labeled_slider(ui, "Gravity", &mut self.now.gravity, 0.0..=20.0, false);
        for (stuff, material) in preset.stuff.iter().zip(&mut self.now.materials) {
            section_label(ui, stuff.name);
            ui.push_id(stuff.name, |ui| change(ui, material));
        }

        section_label(ui, "POINTER");
        ui.horizontal(|ui| {
            let elastic = |stuff: &scenes::Stuff| matches!(stuff.material.law, Law::Elastic { .. });
            for (pointer, name, shown) in [
                (Pointer::Grab, "Grab", true),
                (Pointer::Push, "Push", preset.push),
                (Pointer::Cut, "Cut", preset.stuff.iter().any(elastic)),
            ] {
                if shown && chip(ui, name, self.now.pointer == pointer) {
                    self.now.pointer = pointer;
                }
            }
        });

        section_label(ui, "VIEW");
        labeled_slider(ui, "Speed", &mut self.now.speed, 0.05..=2.0, true);
        checkbox(ui, &mut self.now.by_speed, "Colour by speed");
        if D::AXES == 3 {
            section_label(ui, "LIGHT");
            let before = self.follows();
            let mut followed = before;
            self.light.follower.choose(ui, &mut followed);
            if followed != before {
                self.quick = !followed;
                self.now.by_speed &= !followed;
            }
        }

        section_label(ui, "SIMULATION");
        for (name, value) in self.facts() {
            ui.horizontal(|ui| {
                let grey = Color32::from_rgb(146, 158, 178);
                ui.label(RichText::new(name).size(10.0).color(grey));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(value).monospace().size(10.0));
                });
            });
        }
        if self.late {
            let text = "There are more steps than there is time for, so it goes slower.";
            ui.label(RichText::new(text).size(10.5));
        }
    }

    fn hint(&self) -> &'static str {
        if D::AXES == 2 { FLAT_HINT } else { DEEP_HINT }
    }

    fn draw(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.advance(&mut target, canvas)?;
        self.show(&mut target, canvas)
    }

    fn redraw(&mut self, mut target: Target<'_>, canvas: &Canvas) -> Result<()> {
        self.show(&mut target, canvas)
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "materials: {:?}", self.now);
        let _ = writeln!(out, "progress: {:?}", self.progress);
        if let Some(stage) = &self.stage {
            let _ = writeln!(out, "grains: {}", stage.matter.count());
            for obstacle in stage.matter.obstacles() {
                let (place, turn) = (wide::<D>(obstacle.place), obstacle.turn);
                let _ = writeln!(out, "obstacle: {place:.4} {turn:.4}");
            }
        }
        if let Some(Grab { at, .. }) = self.hand {
            let _ = writeln!(out, "hand: {:.1} {:.1}", at.x, at.y);
        }
        if D::AXES == 3 {
            let raw = self.light.follower.raw;
            let _ = writeln!(out, "quick: {}, raw: {raw}", self.quick);
            if self.follows() {
                for (name, value) in self.light.follower.facts() {
                    let _ = writeln!(out, "{name}: {value}");
                }
            }
        }
        let _ = writeln!(out, "camera: {:?}", self.view.camera);
        let _ = writeln!(out, "steps: {}", self.steps);
        let _ = writeln!(out, "paused: {}", self.clock.paused);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// About as many grains as asked for, in a box that the materials accept.
    fn check<D: Dim>() {
        for (i, scene) in scenes::<D>().iter().enumerate() {
            let few = (0..12).map(|i| 1000 + 370 * i);
            for count in few.chain([30_000]) {
                let now = World::<D>::choices(
                    MaterialSetup {
                        scene: Some(scene.slug),
                        count: Some(count),
                        ..MaterialSetup::default()
                    },
                    i,
                );
                let plan = (preset::<D>(i).plan)();
                let (mut start, colours, spacing) = fill(&plan, now.count, now.seed);
                let got = start.len() as f32 / count as f32;
                assert_eq!(colours.len(), start.len());
                let limit = if count > 10_000 { 0.08 } else { 0.35 };
                assert!((got - 1.0).abs() < limit, "{} {count}: {got}", scene.slug);
                let settings = settings(&plan, &now, spacing);
                settings.check().expect("settings that make sense");
                let before = start.positions.clone();
                pack(&mut start, &settings);
                for (old, new) in before.iter().zip(&start.positions) {
                    let way = wide::<D>(*old).distance(wide::<D>(*new));
                    assert!(way < 1e-3 * settings.cell, "{} {count}: {way}", scene.slug);
                }
                // All of it is in the box, and none of it in something solid.
                let (lower, upper) = (settings.lower, settings.upper());
                let things = plan.things.iter();
                let things: Vec<_> = things.map(|thing| thing.at(Progress::default())).collect();
                for place in &start.positions {
                    let inside = |axis| place[axis] >= lower[axis] && place[axis] <= upper[axis];
                    assert!((0..D::AXES).all(inside), "{} {place:?}", scene.slug);
                    for thing in &things {
                        let (_, away) = thing.surface(*place);
                        assert!(away > -0.5 * spacing, "{} {place:?}: {away}", scene.slug);
                    }
                }
            }
        }
    }

    #[test]
    fn scenes_have_the_grains_that_were_asked_for() {
        check::<D2>();
        check::<D3>();
    }

    #[test]
    fn things_get_where_they_should_be() {
        let from = (Vec3::new(1.0, 2.0, 3.0), Quat::from_rotation_z(0.4));
        let to = (Vec3::new(1.5, 1.0, 3.0), Quat::from_rotation_z(-2.6));
        let (velocity, spin) = towards(from, to, 0.25);
        let obstacle = Obstacle::<D3> {
            turn: from.1,
            velocity,
            spin,
            ..Obstacle::resting(Shape::Ground, from.0, Contact::Stick)
        };
        let there = obstacle.after(0.25);
        assert!(there.place.distance(to.0) < 1e-5);
        assert!(there.turn.dot(to.1).abs() > 0.999_999);
    }
}
