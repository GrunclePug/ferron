//! Wind around things, and a box with a moving lid.
//!
//! Lengths are in sizes of the thing in the wind, and speeds in those of the wind.

use std::collections::VecDeque;

use anyhow::Result;
use egui::Color32;
use ferron_core::Rng;
use ferron_core::glam::{EulerRot, Quat, Vec2, Vec3, Vec3Swizzles as _};
use ferron_fluids::air::{Air, AirSettings, Fan, Form, Motion, Shape, Side, Solid, turned};
use ferron_fluids::dust::{Dust, DustSettings};
use ferron_fluids::{D2, D3};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_view::camera::{Camera, Picture};
use ferron_view::flow::{FlowGrid, FlowLook, FlowRenderer, FlowStyle};
use ferron_view::smoke::{SmokeGrid, SmokeLook, SmokeRenderer, SmokeStyle, Thing};

use super::scenes::{BACKGROUND, distance_to_line};
use super::{
    BLUE, Brushes, Choices, Facts, HISTORY, Lines, Look, ORANGE, Obstacle, Stage, Touch, World,
    remember,
};
use crate::studio::simulation::Target;

/// The wind in cells per step. Air in a grid is like real air only much below the speed of sound,
/// which is 0.58.
const LATTICE: f32 = 0.075;

/// Lines of dust, and how many grains there are in each.
const DUST: [u32; 2] = [36, 260];

/// A line with round ends, or the inside of an outline.
enum Piece {
    Round([Vec2; 2], f32),
    Outline(Vec<Vec2>),
}

impl Piece {
    /// The distance to the edge, below zero inside. Far away it can be less than that.
    fn distance(&self, at: Vec2, near: f32) -> f32 {
        match self {
            Self::Round([a, b], radius) => distance_to_line(at, *a, *b) - radius,
            Self::Outline(corners) => {
                let low = corners.iter().fold(Vec2::MAX, |low, c| low.min(*c));
                let high = corners.iter().fold(Vec2::MIN, |high, c| high.max(*c));
                let out = (low - at).max(at - high).max(Vec2::ZERO).length();
                if out > near {
                    return out;
                }
                let mut inside = false;
                let mut closest = f32::MAX;
                for (i, &a) in corners.iter().enumerate() {
                    let b = corners[(i + 1) % corners.len()];
                    closest = closest.min(distance_to_line(at, a, b));
                    if (a.y > at.y) != (b.y > at.y)
                        && at.x < a.x + (at.y - a.y) / (b.y - a.y) * (b.x - a.x)
                    {
                        inside = !inside;
                    }
                }
                if inside { -closest } else { closest }
            }
        }
    }
}

/// The outline of a wing 1 long that is thickest at `thick`: NACA 0012 for 0.12 (Jacobs, Ward and
/// Pinkerton 1933), closed at the end.
fn wing(thick: f32) -> Vec<Vec2> {
    const POINTS: usize = 40;
    let half = |x: f32| {
        5.0 * thick * (0.2969 * x.sqrt() - x * (0.1260 + x * (0.3516 - x * (0.2843 - x * 0.1036))))
    };
    // More points in front, where it is round.
    let along = |i: usize| {
        let part = i as f32 / POINTS as f32;
        part * part
    };
    let top = (0..POINTS).rev().map(|i| (along(i), 1.0));
    let bottom = (1..POINTS).map(|i| (along(i), -1.0));
    std::iter::once((1.0, 0.0))
        .chain(top)
        .chain(bottom)
        .map(|(x, side)| Vec2::new(x - 0.5, side * half(x)))
        .collect()
}

/// What an obstacle consists of, around zero.
fn pieces(obstacle: Obstacle) -> Vec<Piece> {
    let outline = |corners: &[[f32; 2]]| {
        Piece::Outline(corners.iter().copied().map(Vec2::from_array).collect())
    };
    match obstacle {
        Obstacle::Nothing => vec![],
        Obstacle::Round => vec![Piece::Round([Vec2::ZERO; 2], 0.5)],
        Obstacle::Square => vec![outline(&[
            [-0.5, -0.5],
            [0.5, -0.5],
            [0.5, 0.5],
            [-0.5, 0.5],
        ])],
        Obstacle::Plate => vec![Piece::Round(
            [Vec2::new(-0.46, 0.0), Vec2::new(0.46, 0.0)],
            0.04,
        )],
        Obstacle::Wing => vec![Piece::Outline(wing(0.12))],
        Obstacle::Car => vec![
            outline(&[
                [-1.1, -0.28],
                [1.1, -0.28],
                [1.12, 0.12],
                [0.72, 0.16],
                [0.32, 0.46],
                [-0.3, 0.46],
                [-0.62, 0.12],
                [-1.08, 0.02],
            ]),
            Piece::Round([Vec2::new(-0.68, -0.26); 2], 0.2),
            Piece::Round([Vec2::new(0.68, -0.26); 2], 0.2),
        ],
    }
}

/// A push from the pointer that gets the air there to go along with it.
fn fan(at: Vec3, velocity: Vec3, radius: f32) -> (Vec3, Vec3, f32) {
    // As fast as twice the wind at most, within about the time to cross the fan.
    let wanted = velocity.clamp_length_max(2.0);
    (at, wanted * 2.0 / radius, radius)
}

/// Drag and lift after each frame, with the time.
#[derive(Default)]
struct Forces {
    times: VecDeque<f64>,
    values: VecDeque<[f32; 2]>,
}

impl Forces {
    fn push(&mut self, time: f64, drag: f64, lift: f64) {
        remember(&mut self.times, time);
        remember(&mut self.values, [drag as f32, lift as f32]);
    }

    /// The later half of them, when the air has settled a bit.
    fn later(&self) -> impl Iterator<Item = (f64, [f64; 2])> + Clone + '_ {
        let times = self.times.iter().copied();
        let values = self.values.iter().map(|value| value.map(f64::from));
        times.zip(values).skip(self.values.len() / 2)
    }

    fn means(&self) -> Option<[f64; 2]> {
        let count = self.later().count();
        (count > 20).then(|| {
            [0, 1].map(|i| self.later().map(|(_, value)| value[i]).sum::<f64>() / count as f64)
        })
    }

    /// How often the lift goes up and down in a unit of time, from when it passes its mean on its
    /// way up.
    fn beat(&self) -> Option<f64> {
        let [_, mean] = self.means()?;
        let off = |value: [f64; 2]| value[1] - mean;
        let most = self
            .later()
            .fold(0.0, |most, (_, v)| off(v).abs().max(most));
        if most < 0.02 {
            return None;
        }
        let mut passes = vec![];
        // It has to go well below the mean before it counts again.
        let mut low = false;
        for ((t, a), (u, b)) in self.later().zip(self.later().skip(1)) {
            low |= off(a) < -0.3 * most;
            if low && off(a) < 0.0 && off(b) >= 0.0 {
                passes.push(t + (u - t) * off(a) / (off(a) - off(b)));
                low = false;
            }
        }
        let (first, last) = (passes.first()?, passes.last()?);
        (passes.len() > 2).then(|| (passes.len() - 1) as f64 / (last - first))
    }
}

/// What a flat scene is about.
#[derive(Clone, Copy, PartialEq)]
pub enum Plan {
    /// Wind from the left, in a tunnel of this size.
    Tunnel(Vec2),
    /// A closed box of size 1 whose lid moves to the right.
    Lid,
}

/// Air in a flat scene.
pub struct Flat {
    plan: Plan,
    air: Air<D2>,
    dust: Dust<D2>,
    distances: wgpu::Buffer,
    size: Vec2,
    /// What the air knows about.
    known: World,
    /// Whether there is something new to read.
    moved: bool,
    forces: Forces,
    /// The fastest flow back in the middle of the box with a lid.
    back: Option<f32>,
    phase: f32,
}

impl Flat {
    pub fn build(
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        plan: Plan,
    ) -> Result<Box<dyn Stage>> {
        let now = &world.now;
        let size = match plan {
            Plan::Tunnel(size) => size,
            Plan::Lid => Vec2::ONE,
        };
        let cell = size.x / now.cells as f32;
        let cells = [now.cells, libm::roundf(size.y / cell) as u32];
        let mut settings = AirSettings::<D2>::new(cells, cell, LATTICE * cell, 1.0 / now.reynolds);
        match plan {
            Plan::Tunnel(_) => {
                let wind = Side::Wind {
                    velocity: Vec2::X,
                    duct: false,
                };
                // Between walls, sound would go back and forth.
                settings.sides = [[wind, Side::Open], [Side::Open; 2]];
                // As long as sound needs to get through.
                settings.settle_time = size.x * LATTICE / 0.577;
                settings.small_eddies = 0.08;
            }
            Plan::Lid => {
                let wall = |x: f32| Side::Wall {
                    velocity: Vec2::new(x, 0.0),
                };
                settings.sides = [[wall(0.0); 2], [wall(0.0), wall(1.0)]];
            }
        }
        let middle = Self::middle(size);
        let chance = Rng::new(u64::from(now.seed), 5).next_f32();
        let air = Air::new(gpu, settings, 1, |at| {
            if plan == Plan::Lid {
                return (Vec2::ZERO, 0.0);
            }
            // A gust behind the obstacle gets eddies going much sooner.
            let off = at - middle - Vec2::new(1.4, 0.0);
            let gust = 0.4 * (chance + 0.5) * libm::expf(-off.length_squared());
            (Vec2::new(1.0, gust), 0.0)
        })?;
        let [lines, grains] = DUST;
        let dust = Dust::new(
            gpu,
            cells,
            cell,
            air.flow(),
            DustSettings {
                count: lines * grains,
                line: [0.03, 0.97].map(|part| Vec2::new(0.02 * size.x, part * size.y)),
                places: if plan == Plan::Lid { 0 } else { lines },
                life: if plan == Plan::Lid {
                    6.0
                } else {
                    1.25 * size.x
                },
            },
        );
        let distances = gpu.storage_buffer("air-distances", cells[0] * cells[1]);
        let mut stage = Self {
            plan,
            air,
            dust,
            distances,
            size,
            known: world.clone(),
            moved: false,
            forces: Forces::default(),
            back: None,
            phase: 0.0,
        };
        stage.place_things(gpu, encoder);
        Ok(Box::new(stage))
    }

    /// Where the obstacle is.
    fn middle(size: Vec2) -> Vec2 {
        Vec2::new(0.27 * size.x, 0.5 * size.y)
    }

    /// Tell the air what is solid.
    fn place_things(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let settings = self.air.settings();
        let (cell, [across, up]) = (settings.cell_size, settings.cells);
        // Farther away than this, it doesn't matter how far.
        let near = 4.5 * cell;
        let mut distances = vec![near; (across * up) as usize];
        if self.plan != Plan::Lid {
            let now = &self.known.now;
            let mut things: Vec<(Piece, Vec2, f32)> = pieces(now.obstacle)
                .into_iter()
                .map(|piece| (piece, Self::middle(self.size), now.angle.to_radians()))
                .collect();
            let thick = (1.5 * cell).max(0.05);
            for &ends in &self.known.strokes {
                things.push((Piece::Round(ends, thick), Vec2::ZERO, 0.0));
            }
            for (i, distance) in distances.iter_mut().enumerate() {
                let i = i as u32;
                let at = (Vec2::new((i % across) as f32, (i / across) as f32) + 0.5) * cell;
                for (piece, middle, angle) in &things {
                    // Turned into the wind, its front goes up.
                    let own = Vec2::from_angle(*angle).rotate(at - middle);
                    *distance = distance.min(piece.distance(own, near));
                }
            }
        }
        gpu.record_write(encoder, &self.distances, &distances);
        self.air.set_solids(gpu, encoder, |at| {
            let [x, y] = (at / cell).to_array().map(|x| x as u32);
            Solid {
                distance: distances[(y * across + x) as usize],
                body: 0,
            }
        });
    }
}

impl Stage for Flat {
    fn step_time(&self) -> f32 {
        self.air.settings().time_step
    }

    fn read(&mut self, gpu: &GpuContext) -> Result<()> {
        if !std::mem::take(&mut self.moved) {
            return Ok(());
        }
        let settings = self.air.settings();
        let time = self.air.steps() as f64 * f64::from(settings.time_step);
        match self.plan {
            Plan::Tunnel(_) => {
                for force in self.air.read_forces(gpu)? {
                    // As a part of what the wind would do that hits an area of 1.
                    self.forces
                        .push(time, 2.0 * force.force.x, 2.0 * force.force.y);
                }
            }
            Plan::Lid => {
                let [across, up] = settings.cells.map(|n| n as usize);
                let flow: Vec<f32> = read_buffer(gpu, self.air.flow(), 3 * across * up)?;
                let x = |column: usize, row: usize| flow[3 * (row * across + column)];
                self.back = (0..up)
                    .map(|row| 0.5 * (x(across / 2 - 1, row) + x(across / 2, row)))
                    .min_by(f32::total_cmp);
            }
        }
        Ok(())
    }

    fn advance(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        steps: u32,
    ) -> Result<()> {
        if *world != self.known {
            let (old, new) = (self.known.now, world.now);
            let things = |now: &Choices| (now.obstacle, now.angle);
            let changed = things(&old) != things(&new) || self.known.strokes != world.strokes;
            self.known = world.clone();
            let mut settings = self.air.settings().clone();
            settings.viscosity = 1.0 / new.reynolds;
            settings.fans = world
                .touch
                .iter()
                .map(|Touch { hand, .. }| {
                    let (at, push, radius) = fan(hand.at, hand.velocity, 0.06 * self.size.y);
                    Fan {
                        centre: at.xy(),
                        radius,
                        push: push.xy(),
                    }
                })
                .collect();
            self.air.change(gpu, encoder, settings)?;
            if changed {
                self.place_things(gpu, encoder);
            }
        }
        self.air.encode(encoder, steps);
        self.air.encode_flow(encoder);
        let time = steps as f32 * self.step_time();
        if steps > 0 {
            self.dust.encode(gpu, encoder, time);
            self.moved = true;
            // About as fast as the wind: a streak is some 45 pixels long.
            self.phase = (self.phase + 0.02) % 1.0;
        }
        Ok(())
    }

    fn draw(
        &self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
        now: &Choices,
    ) {
        let settings = self.air.settings();
        let look = match now.look {
            Look::Swirls => FlowLook::Swirl { most: 5.0 },
            Look::Pressure => FlowLook::Pressure { most: 0.7 },
            _ if self.plan == Plan::Lid => FlowLook::Speed { most: 0.7 },
            _ => FlowLook::Speed { most: 1.8 },
        };
        let format = target.format;
        brushes
            .flat
            .get_or_insert_with(|| FlowRenderer::new(target.gpu, format))
            .encode(
                target.gpu,
                target.encoder,
                picture,
                camera,
                FlowGrid {
                    cells: settings.cells,
                    cell_size: settings.cell_size,
                    flow: Some(self.air.flow()),
                    stuff: None,
                    distances: Some(&self.distances),
                    dust: now
                        .dust
                        .then(|| (self.dust.grains(), self.dust.settings().count)),
                },
                &FlowStyle {
                    look,
                    streaks: if now.streaks { 0.75 } else { 0.0 },
                    phase: self.phase,
                    background: BACKGROUND,
                    solid: [0.055, 0.062, 0.078],
                    dust: ([0.9, 0.93, 1.0], 0.08),
                },
            );
    }

    fn facts(&self, now: &Choices) -> Facts {
        let settings = self.air.settings();
        let time = self.air.steps() as f32 * settings.time_step;
        let mut facts = vec![
            ("Time", format!("{time:.1}")),
            ("Reynolds number", format!("{:.0}", now.reynolds)),
        ];
        if self.plan == Plan::Lid {
            if let Some(back) = self.back {
                facts.push(("Fastest way back", format!("{:.4}", -back)));
            }
            // Table I of Ghia, Ghia and Shin (1982).
            let published = [(100.0, "0.2109"), (400.0, "0.3273"), (1000.0, "0.3829")];
            if let Some((_, value)) = published.iter().find(|(re, _)| *re == now.reynolds) {
                facts.push(("Published", (*value).to_owned()));
            }
        } else {
            if let Some([drag, lift]) = self.forces.means() {
                facts.push(("Drag, mean", format!("{drag:.2}")));
                facts.push(("Lift, mean", format!("{lift:.2}")));
            }
            if let Some(beat) = self.forces.beat() {
                facts.push(("Eddies in a time of 1", format!("{beat:.3}")));
            }
            let alone = now.obstacle == Obstacle::Round && self.known.strokes.is_empty();
            if alone && (49.0..=180.0).contains(&now.reynolds) {
                // Williamson (1989), for a cylinder far from everything.
                let re = f64::from(now.reynolds);
                let beat = -3.3265 / re + 0.1816 + 1.6e-4 * re;
                facts.push(("Published, no walls", format!("{beat:.3}")));
            }
            if now.obstacle == Obstacle::Wing && self.known.strokes.is_empty() {
                let lift = std::f32::consts::TAU * libm::sinf(now.angle.to_radians());
                facts.push(("Lift without friction", format!("{lift:.2}")));
            }
        }
        facts.push(("Cells", cells(&settings.cells)));
        facts.push(("Steps", self.air.steps().to_string()));
        facts
    }

    fn lines(&self) -> Option<Lines<'_>> {
        (self.plan != Plan::Lid).then_some(Lines {
            names: ["Drag", "Lift"],
            values: &self.forces.values,
        })
    }

    fn arrows(&self) -> Vec<(Vec3, Vec3, Color32, &'static str)> {
        let nothing = self.known.now.obstacle == Obstacle::Nothing && self.known.strokes.is_empty();
        match self.forces.values.back() {
            Some(&[drag, lift]) if !nothing => {
                let from = Self::middle(self.size).extend(0.0);
                arrows(from, Vec3::new(drag, lift, 0.0))
            }
            _ => vec![],
        }
    }
}

/// Drag and lift as arrows.
fn arrows(from: Vec3, force: Vec3) -> Vec<(Vec3, Vec3, Color32, &'static str)> {
    // One in which both are easy to compare, and never too long for the picture.
    let long = |x: f32| x.clamp(-2.5, 2.5) * 0.7;
    vec![
        (from, from + Vec3::X * long(force.x), ORANGE, "Drag"),
        (from, from + Vec3::Y * long(force.y), BLUE, "Lift"),
    ]
}

/// Numbers of cells for the user.
pub fn cells(cells: &[u32]) -> String {
    let all: Vec<_> = cells.iter().map(u32::to_string).collect();
    all.join(" x ")
}

/// Air around something in space.
pub struct Deep {
    air: Air<D3>,
    size: Vec3,
    known: World,
    moved: bool,
    forces: Forces,
    /// Where the obstacle is, and whether the pointer holds it.
    place: Vec3,
    held: bool,
}

impl Deep {
    pub fn build(
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        size: Vec3,
    ) -> Result<Box<dyn Stage>> {
        let now = &world.now;
        let cell = size.x / now.cells as f32;
        let cells = size.to_array().map(|size| libm::roundf(size / cell) as u32);
        let mut settings = AirSettings::<D3>::new(cells, cell, LATTICE * cell, 1.0 / now.reynolds);
        let wind = Side::Wind {
            velocity: Vec3::X,
            duct: false,
        };
        settings.sides = [[wind, Side::Open], [Side::Open; 2], [Side::Open; 2]];
        settings.settle_time = size.x * LATTICE / 0.577;
        settings.small_eddies = 0.08;
        let place = Vec3::new(0.25 * size.x, 0.5 * size.y, 0.5 * size.z);
        let chance = Rng::new(u64::from(now.seed), 5).next_f32();
        let air = Air::new(gpu, settings, 1, |at| {
            let off = at - place - Vec3::new(1.2, 0.0, 0.0);
            let gust = 0.1 * (chance + 0.5) * libm::expf(-2.0 * off.length_squared());
            (Vec3::new(1.0, gust, 0.5 * gust), 0.0)
        })?;
        let mut stage = Self {
            air,
            size,
            known: world.clone(),
            moved: false,
            forces: Forces::default(),
            place,
            held: false,
        };
        stage.place_things(gpu, encoder, Vec3::ZERO);
        Ok(Box::new(stage))
    }

    /// The obstacle, and its body moves with the hand.
    fn shape(&self) -> Option<Shape<D3>> {
        let now = &self.known.now;
        let form = match now.obstacle {
            Obstacle::Nothing => return None,
            Obstacle::Round => Form::Ball { radius: 0.5 },
            Obstacle::Square | Obstacle::Car => Form::Block {
                half: Vec3::splat(0.45),
                round: 0.04,
            },
            Obstacle::Plate => Form::Block {
                half: Vec3::new(0.05, 0.5, 0.5),
                round: 0.04,
            },
            Obstacle::Wing => Form::Block {
                half: Vec3::new(0.5, 0.05, 1.1),
                round: 0.05,
            },
        };
        Some(Shape {
            form,
            place: self.place,
            // Its front goes up.
            turn: turned(-now.angle.to_radians()),
            body: 0,
        })
    }

    fn place_things(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        velocity: Vec3,
    ) {
        let motion = Motion {
            velocity,
            centre: self.place,
            spin: [0.0; 3],
        };
        self.air.set_motions(gpu, encoder, &[motion]);
        let shapes: Vec<_> = self.shape().into_iter().collect();
        self.air.set_shapes(gpu, encoder, &shapes);
    }

    /// Where the pointer wants the obstacle to go, if it holds it.
    fn follow(&mut self, touch: Option<Touch>, time: f32) -> Option<Vec3> {
        let Some(Touch { hand, fresh }) = touch else {
            self.held = false;
            return None;
        };
        let to = hand.at + hand.along * (self.place - hand.at).dot(hand.along);
        if fresh {
            self.held = to.distance(self.place) < 0.75;
        }
        if !self.held || time <= 0.0 {
            return self.held.then_some(Vec3::ZERO);
        }
        // Not into the walls, and not faster than twice the wind.
        let edge = Vec3::splat(0.8);
        let to = to.clamp(edge, self.size - edge);
        let velocity = ((to - self.place) / time.max(0.1)).clamp_length_max(2.0);
        Some(velocity)
    }
}

impl Stage for Deep {
    fn step_time(&self) -> f32 {
        self.air.settings().time_step
    }

    fn read(&mut self, gpu: &GpuContext) -> Result<()> {
        if std::mem::take(&mut self.moved) {
            let time = self.air.steps() as f64 * f64::from(self.step_time());
            // What it holds against the wind, or how large a wing is seen from above.
            let area = match self.known.now.obstacle {
                Obstacle::Round => std::f64::consts::FRAC_PI_4,
                Obstacle::Wing => 2.2,
                Obstacle::Plate => 1.0,
                _ => 0.81,
            };
            for force in self.air.read_forces(gpu)? {
                let [drag, lift] = [force.force.x, force.force.y].map(|f| 2.0 * f / area);
                self.forces.push(time, drag, lift);
            }
        }
        Ok(())
    }

    fn advance(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        steps: u32,
    ) -> Result<()> {
        let time = steps as f32 * self.step_time();
        let was_held = self.held;
        let velocity = self.follow(world.touch, time);
        if *world != self.known {
            let mut settings = self.air.settings().clone();
            settings.viscosity = 1.0 / world.now.reynolds;
            let middle = 0.5 * self.size;
            settings.fans = world
                .touch
                .iter()
                .filter(|_| !self.held)
                .map(|Touch { hand, .. }| {
                    // As far away as the middle of the box.
                    let at = hand.at + hand.along * (middle - hand.at).dot(hand.along);
                    let (centre, push, radius) = fan(at, hand.velocity, 0.35);
                    Fan {
                        centre,
                        radius,
                        push,
                    }
                })
                .collect();
            self.air.change(gpu, encoder, settings)?;
        }
        let things = |now: &Choices| (now.obstacle, now.angle);
        let changed = things(&self.known.now) != things(&world.now);
        self.known = world.clone();
        if changed || velocity.is_some() || was_held {
            let velocity = velocity.unwrap_or(Vec3::ZERO);
            self.place += velocity * time;
            self.place_things(gpu, encoder, velocity);
        }
        self.air.encode(encoder, steps);
        self.air.encode_flow(encoder);
        self.moved = steps > 0;
        Ok(())
    }

    fn draw(
        &self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
        _now: &Choices,
    ) {
        let settings = self.air.settings();
        let format = target.format;
        let things: Vec<_> = self
            .shape()
            .iter()
            .map(|shape| thing(shape, [0.62, 0.64, 0.68]))
            .collect();
        brushes
            .deep
            .get_or_insert_with(|| SmokeRenderer::new(target.gpu, format))
            .encode(
                target.gpu,
                target.encoder,
                picture,
                camera,
                SmokeGrid {
                    cells: settings.cells,
                    cell_size: settings.cell_size,
                    values: self.air.flow(),
                },
                &SmokeStyle {
                    look: SmokeLook::Eddies {
                        weakest: 1.1,
                        fastest: 1.5,
                        thickness: 14.0,
                    },
                    background: BACKGROUND,
                    sun: (Vec3::new(-0.35, 0.9, 0.45), 1.5),
                    sky: [0.42, 0.46, 0.55],
                    floor: Some([0.0, 1.0]),
                    edges: 0.12,
                    exposure: 1.0,
                },
                &things,
            );
    }

    fn facts(&self, now: &Choices) -> Facts {
        let settings = self.air.settings();
        let time = self.air.steps() as f32 * settings.time_step;
        let mut facts = vec![
            ("Time", format!("{time:.1}")),
            ("Reynolds number", format!("{:.0}", now.reynolds)),
        ];
        if let Some([drag, lift]) = self.forces.means() {
            facts.push(("Drag, mean", format!("{drag:.2}")));
            facts.push(("Lift, mean", format!("{lift:.2}")));
        }
        if now.obstacle == Obstacle::Round && now.reynolds <= 1000.0 {
            // Schiller and Naumann (1933), for a ball far from everything.
            let re = f64::from(now.reynolds);
            let drag = 24.0 / re * (1.0 + 0.15 * libm::pow(re, 0.687));
            facts.push(("Published drag, no walls", format!("{drag:.2}")));
        }
        facts.push(("Cells", cells(&settings.cells)));
        facts.push(("Steps", self.air.steps().to_string()));
        facts
    }

    fn lines(&self) -> Option<Lines<'_>> {
        Some(Lines {
            names: ["Drag", "Lift"],
            values: &self.forces.values,
        })
    }

    fn arrows(&self) -> Vec<(Vec3, Vec3, Color32, &'static str)> {
        match self.forces.values.back() {
            Some(&[drag, lift]) if self.known.now.obstacle != Obstacle::Nothing => {
                arrows(self.place, Vec3::new(drag, lift, 0.0))
            }
            _ => vec![],
        }
    }
}

/// How to draw a shape.
pub fn thing(shape: &Shape<D3>, colour: [f32; 3]) -> Thing {
    let (half, round) = match shape.form {
        Form::Ball { radius } => (Vec3::ZERO, radius),
        Form::Block { half, round } => (half - round, round),
        Form::Capsule { half, radius } => (Vec3::Y * half, radius),
    };
    Thing {
        place: shape.place.to_array(),
        round,
        half: half.to_array(),
        _pad: 0.0,
        turn: shape.turn,
        colour,
        _pad2: 0.0,
    }
}

/// A turn by angles around x, then y, then z.
pub fn turn(x: f32, y: f32, z: f32) -> [f32; 4] {
    Quat::from_euler(EulerRot::ZYX, z, y, x).to_array()
}

const _: () = assert!(HISTORY > 100);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eddies_are_counted() {
        let mut forces = Forces::default();
        for i in 0..HISTORY {
            let time = 0.05 * i as f64;
            // With a mean, and with some noise of a higher pitch.
            let lift = 0.3
                + 0.5 * libm::sin(1.1 * std::f64::consts::TAU * time)
                + 0.05 * libm::sin(50.0 * time);
            forces.push(time, 1.5, lift);
        }
        let beat = forces.beat().expect("it goes up and down");
        assert!((beat - 1.1).abs() < 0.01, "{beat}");
        let [drag, lift] = forces.means().expect("there are enough");
        assert!((drag - 1.5).abs() < 1e-6 && (lift - 0.3).abs() < 0.02);
    }

    #[test]
    fn outlines_know_how_far_things_are() {
        let wing = Piece::Outline(wing(0.12));
        // Thickest at 0.3 of its length: 0.12 of it.
        for (x, y, distance) in [
            (-0.2, 0.0, -0.06),
            (-0.2, 0.1, 0.04),
            (-0.6, 0.0, 0.1),
            (0.7, 0.0, 0.2),
        ] {
            let found = wing.distance(Vec2::new(x, y), 1.0);
            assert!((found - distance).abs() < 0.002, "{x} {y}: {found}");
        }
        let far = wing.distance(Vec2::new(3.5, 0.0), 0.1);
        assert!((far - 3.0).abs() < 0.01);
    }
}
