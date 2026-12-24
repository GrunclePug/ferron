//! Smoke, fire and warm air, and flows that dye makes visible.

use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{Dim, Rng};
use ferron_fluids::smoke::{
    Border, Fire, Form, Motion, Shape, Smoke, SmokeSettings, Source, turned,
};
use ferron_fluids::totals::{Total, Totals};
use ferron_fluids::{D2, D3};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_view::camera::{Camera, Picture};
use ferron_view::flow::{FlowGrid, FlowLook, FlowRenderer, FlowStyle};
use ferron_view::smoke::{SmokeGrid, SmokeLook, SmokeRenderer, SmokeStyle, Thing};

use super::light::{self, Lit};
use super::scenes::BACKGROUND;
use super::wind::{cells, turn};
use super::{Brushes, Choices, Facts, Lines, Look, Obstacle, Stage, Touch, World, remember};
use crate::studio::simulation::Target;

/// Kelvin far away, which is what heat is measured in.
const KELVIN: f64 = 293.0;

/// Viscosity divided by how fast heat spreads, for air.
const PRANDTL: f32 = 0.71;

/// What a scene is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Two layers that slide along each other.
    Waves,
    /// Air between a hot floor and a cold ceiling.
    Convection,
    /// Hot smoke that rises past a ball, in metres and seconds.
    Plume,
    /// The same for a fire.
    Fire,
    /// Two rings, one behind the other.
    Rings,
}

/// Half as thick as the layer between the two flows in [`Plan::Waves`]: the one that makes waves of
/// a third of the box grow fastest, `0.4446 / k` (Michalke 1964).
const LAYER: f32 = 0.4446 / (3.0 * TAU / 2.0);

/// The rings: radius, thickness, distance and how much air turns around them.
const RING: [f32; 4] = [0.27, 0.05, 0.3, 1.0];

/// How high a fire is, in 2D and in 3D.
const BURNER: [f32; 2] = [0.42, 0.14];

/// Smoke, fire or warm air.
pub struct Drift<D: Dim> {
    plan: Plan,
    smoke: Smoke<D>,
    totals: Totals<D>,
    distances: wgpu::Buffer,
    size: D::Vec,
    known: World,
    shapes: Vec<Shape<D>>,
    /// Whether the pointer holds the ball.
    held: bool,
    moved: bool,
    /// The time that has gone by. The length of a step can change on the way.
    time: f64,
    /// The sums at the start, and the last ones.
    first: Option<Total<D>>,
    last: Option<Total<D>>,
    history: VecDeque<[f32; 2]>,
    /// The time and the energy of the waves in [`Plan::Waves`], as long as they are small.
    growth: Vec<[f64; 2]>,
    /// How much heat leaves the floor, compared with still air.
    floor: Option<f64>,
}

/// The sizes of the boxes.
fn size<D: Dim>(plan: Plan) -> D::Vec {
    let flat = D::AXES == 2;
    let size = match plan {
        Plan::Waves => [2.0, 1.0, 1.0],
        Plan::Convection if flat => [3.0, 1.0, 1.0],
        Plan::Convection => [2.0, 1.0, 2.0],
        Plan::Plume | Plan::Fire if flat => [2.0, 3.0, 1.0],
        Plan::Plume => [1.6, 2.4, 1.6],
        Plan::Fire => [1.6, 2.4, 1.6],
        Plan::Rings => [3.0, 1.5, 1.5],
    };
    D::vec(|axis| size[axis])
}

/// The settings of a scene. They change with what the user chooses and where the pointer is.
fn settings<D: Dim>(plan: Plan, now: &Choices, touch: Option<Touch>) -> SmokeSettings<D> {
    let size = size::<D>(plan);
    let longest = (0..D::AXES).map(|axis| size[axis]).fold(0.0, f32::max);
    let cell = longest / now.cells as f32;
    let cells = D::per_axis(|axis| libm::roundf(size[axis] / cell) as u32);
    // The highest speed to expect.
    let fast = match plan {
        Plan::Waves => 0.9,
        Plan::Convection => 0.9,
        Plan::Plume => 2.4,
        Plan::Fire => 6.0,
        Plan::Rings => 3.6,
    };
    // In 3D, where a step takes long, the fastest air goes about two cells in it. Most of the air
    // goes no farther than one then, and shorter steps are hardly more exact. In a round, smoke can
    // go one cell, and a spare one is for a moment that is faster than expected.
    let (far, rounds) = if D::AXES == 2 { (0.95, 2) } else { (1.9, 3) };
    let mut settings = SmokeSettings::<D>::new(cells, cell, far * cell / fast);
    settings.stuff_rounds = rounds;
    settings.pressure_rounds = 3;
    let up = |value: f32| D::vec(move |axis| if axis == 1 { value } else { 0.0 });
    let slip = Border::Wall {
        heat: None,
        sticky: false,
    };
    let at = |heat: f32| Border::Wall {
        heat: Some(heat),
        sticky: true,
    };
    let bottom = |height: f32| D::vec(|axis| if axis == 1 { height } else { 0.5 * size[axis] });
    match plan {
        Plan::Waves => {
            settings.sides = D::per_axis(|axis| [if axis == 1 { slip } else { Border::Wrap }; 2]);
        }
        Plan::Convection => {
            settings.sides = D::per_axis(|axis| {
                if axis == 1 {
                    [at(0.5), at(-0.5)]
                } else {
                    [Border::Wrap; 2]
                }
            });
            // Falling freely from the ceiling, air that is colder by 1 gets a speed of about 1.
            settings.gravity = up(-1.0);
            settings.viscosity = libm::sqrtf(PRANDTL / now.rayleigh);
            settings.spread = [0.0, 1.0 / libm::sqrtf(PRANDTL * now.rayleigh), 0.0];
        }
        Plan::Plume => {
            settings.sides =
                D::per_axis(|axis| [if axis == 1 { slip } else { Border::Open }, Border::Open]);
            settings.gravity = up(-9.81);
            settings.viscosity = 1.5e-5;
            settings.spread = [2e-5; 3];
            settings.sources = vec![Source {
                centre: bottom(0.14),
                radius: 0.2,
                smoke: 5.0,
                heat: if D::AXES == 2 { 0.3 } else { 0.9 } * now.strength,
                fuel: 0.0,
                push: up(0.0),
            }];
        }
        Plan::Fire => {
            // On the floor a flat fire gets its air from one side at a time and lies down. In 2D it
            // hangs in a basket, with air from below, and large eddies would never break up.
            settings.drag = [0.8, 0.0][D::AXES - 2];
            let floor = if D::AXES == 2 { Border::Open } else { slip };
            settings.sides =
                D::per_axis(|axis| [if axis == 1 { floor } else { Border::Open }, Border::Open]);
            settings.gravity = up(-9.81);
            settings.viscosity = 1.5e-5;
            settings.spread = [2e-5; 3];
            settings.thin = true;
            settings.fire = Some(Fire {
                ignition: 0.4,
                speed: 8.0,
                air: 5.0,
                heat: 30.0,
                smoke: 1.6,
            });
            settings.glow = 0.002;
            settings.fading = 0.25;
            settings.sources = vec![Source {
                centre: bottom(BURNER[D::AXES - 2]),
                radius: 0.2,
                smoke: 0.0,
                heat: 1.5,
                fuel: [0.7, 0.5][D::AXES - 2] * now.strength,
                push: up(0.0),
            }];
        }
        Plan::Rings => settings.sides = D::per_axis(|_| [Border::Wrap; 2]),
    }
    if let Some(Touch { hand, .. }) = touch {
        let radius = 0.09 * size[1];
        // As far away as the middle of the box.
        let middle = Vec3::from_array(three::<D>(size)) * 0.5;
        let at = hand.at + hand.along * (middle - hand.at).dot(hand.along);
        let wanted = hand.velocity.clamp_length_max(1.5 * fast);
        settings.sources.push(Source {
            centre: D::vec(|axis| at[axis]),
            radius,
            smoke: 0.0,
            heat: 0.0,
            fuel: 0.0,
            push: D::vec(|axis| wanted[axis] * wanted.length() * 2.0 / radius),
        });
    }
    settings.time_step = settings.time_step.min(settings.longest_time_step());
    settings
}

fn three<D: Dim>(value: D::Vec) -> [f32; 3] {
    std::array::from_fn(|axis| if axis < D::AXES { value[axis] } else { 0.0 })
}

/// The flow around rings of turning air whose axis is x, by distance along the axis and from it.
struct RingFlow {
    /// Speeds along and away from the axis, for a ring at zero.
    table: Vec<[f32; 2]>,
}

impl RingFlow {
    const COUNT: usize = 192;
    const FAR: f32 = 1.6;

    fn new() -> Self {
        const PIECES: usize = 48;
        let [radius, core, ..] = RING;
        let mut table = Vec::with_capacity(Self::COUNT * Self::COUNT);
        for row in 0..Self::COUNT {
            for column in 0..Self::COUNT {
                let [x, r] = [column, row].map(|i| i as f32 / (Self::COUNT - 1) as f32 * Self::FAR);
                // Biot and Savart for short pieces, as thick as the ring.
                let (mut along, mut away) = (0.0, 0.0);
                for i in 0..PIECES {
                    let cos = libm::cosf(i as f32 / PIECES as f32 * TAU);
                    let square = x * x + r * r + radius * radius - 2.0 * r * radius * cos;
                    let smooth = square + core * core;
                    let size = radius / (4.0 * PI) * TAU / PIECES as f32 / (smooth * smooth.sqrt());
                    along += size * (radius - r * cos);
                    away += size * x * cos;
                }
                table.push([along, away]);
            }
        }
        Self { table }
    }

    /// The speed along and away from the axis.
    fn at(&self, x: f32, r: f32) -> [f32; 2] {
        let scale = (Self::COUNT - 1) as f32 / Self::FAR;
        let last = Self::COUNT - 2;
        let [column, row] = [x.abs() * scale, r * scale];
        let [i, j] = [column, row].map(|at| (at as usize).min(last));
        let [a, b] = [column - i as f32, row - j as f32].map(|part| part.min(1.0));
        let read = |i: usize, j: usize| Vec2::from_array(self.table[j * Self::COUNT + i]);
        let found = read(i, j)
            .lerp(read(i + 1, j), a)
            .lerp(read(i, j + 1).lerp(read(i + 1, j + 1), a), b);
        [found.x, found.y * x.signum()]
    }
}

/// Velocity, and smoke, heat and fuel, at each place.
type Start<D> = Box<dyn Fn(<D as Dim>::Vec) -> (<D as Dim>::Vec, [f32; 3])>;

/// How a scene starts.
fn start<D: Dim>(plan: Plan, seed: u32) -> Start<D> {
    let size = size::<D>(plan);
    let mut rng = Rng::new(u64::from(seed), 6);
    match plan {
        Plan::Waves => {
            // The waves that grow fastest, and slower ones that join them later.
            let waves: Vec<[f32; 3]> = (1..=8)
                .map(|n| {
                    let size = if n == 3 {
                        0.004
                    } else {
                        0.0006 * rng.next_f32()
                    };
                    [n as f32 * TAU / size_of_waves(), size, rng.next_f32() * TAU]
                })
                .collect();
            Box::new(move |at| {
                let up = at[1] - 0.5 * size[1];
                let mut speed = [0.5 * libm::tanhf(up / LAYER), 0.0];
                for [k, size, phase] in &waves {
                    let (sin, cos) = libm::sincosf(k * at[0] + phase);
                    let near = size * libm::expf(-k * up.abs());
                    speed[0] -= near * sin * up.signum();
                    speed[1] += near * cos;
                }
                let part = 0.5 + 0.5 * libm::tanhf(3.0 * up / LAYER);
                let velocity = D::vec(|axis| if axis < 2 { speed[axis] } else { 0.0 });
                (velocity, [part, 0.0, 1.0 - part])
            })
        }
        Plan::Convection => {
            let waves: Vec<[f32; 4]> = (0..24)
                .map(|_| {
                    // A whole number of waves fits in the box.
                    let mut whole =
                        |most: f32| TAU * libm::roundf((2.0 * rng.next_f32() - 1.0) * most);
                    [
                        whole(4.0 * size[0]) / size[0],
                        whole(4.0 * size[0]) / size[0],
                        rng.next_f32() * TAU,
                        0.004,
                    ]
                })
                .collect();
            Box::new(move |at| {
                let deep = if D::AXES == 3 { at[2] } else { 0.0 };
                let bent = libm::sinf(PI * at[1]);
                let off: f32 = waves
                    .iter()
                    .map(|[x, z, phase, size]| size * libm::sinf(x * at[0] + z * deep + phase))
                    .sum();
                (D::vec(|_| 0.0), [0.0, 0.5 - at[1] + off * bent, 0.0])
            })
        }
        Plan::Plume | Plan::Fire => {
            // A breath of air, or both halves would stay the same.
            let phase = rng.next_f32() * TAU;
            Box::new(move |at| {
                let breath = 0.05 * libm::sinf(3.0 * at[1] + phase);
                let across = 0.05 * libm::sinf(4.0 * at[1] + 2.0 * phase);
                let velocity = D::vec(|axis| [breath, 0.0, across][axis]);
                (velocity, [0.0; 3])
            })
        }
        Plan::Rings => {
            let flow = RingFlow::new();
            let [radius, core, apart, turning] = RING;
            let shifts: [f32; 2] = std::array::from_fn(|_| 0.002 * (rng.next_f32() - 0.5));
            Box::new(move |at| {
                let across = [
                    at[1] - 0.5 * size[1],
                    if D::AXES == 3 {
                        at[2] - 0.5 * size[D::AXES - 1]
                    } else {
                        0.0
                    },
                ];
                let mut velocity = [0.0; 3];
                let mut stuff = [0.0; 2];
                for (i, stuff) in stuff.iter_mut().enumerate() {
                    let across = [across[0] + shifts[i], across[1]];
                    let r = libm::hypotf(across[0], across[1]);
                    let x = at[0] - 0.5 - i as f32 * apart;
                    // The rings in the boxes next to this one count, too.
                    let x = x - size[0] * libm::roundf(x / size[0]);
                    let [along, away] = flow.at(x, r);
                    velocity[0] += turning * along;
                    velocity[1] += turning * away * across[0] / r.max(1e-6);
                    velocity[2] += turning * away * across[1] / r.max(1e-6);
                    let near = libm::hypotf(x, r - radius) / core;
                    *stuff = 1.0 - smooth(near, 0.8, 1.3);
                }
                (D::vec(|axis| velocity[axis]), [stuff[0], 0.0, stuff[1]])
            })
        }
    }
}

/// How long the box of [`Plan::Waves`] is.
fn size_of_waves() -> f32 {
    2.0
}

/// From 0 below `low` to 1 above `high`.
fn smooth(x: f32, low: f32, high: f32) -> f32 {
    let part = ((x - low) / (high - low)).clamp(0.0, 1.0);
    part * part * (3.0 - 2.0 * part)
}

impl<D: Dim> Drift<D> {
    pub fn build(
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        plan: Plan,
    ) -> Result<Self> {
        let size = size::<D>(plan);
        let settings = settings::<D>(plan, &world.now, None);
        let start = start::<D>(plan, world.now.seed);
        let smoke = Smoke::new(gpu, settings, 1, start)?;
        let settings = smoke.settings();
        let totals = Totals::new(
            gpu,
            settings.cells,
            settings.cell_size,
            smoke.flow(),
            Some(smoke.stuff()),
        );
        let count = if D::AXES == 2 {
            (0..2).map(|axis| settings.cells[axis]).product()
        } else {
            1
        };
        let mut stage = Self {
            plan,
            totals,
            distances: gpu.storage_buffer("smoke-distances", count),
            size,
            known: world.clone(),
            shapes: vec![],
            held: false,
            moved: false,
            time: 0.0,
            first: None,
            last: None,
            history: VecDeque::new(),
            growth: vec![],
            floor: None,
            smoke,
        };
        stage.shapes = stage.things();
        stage.place_things(gpu, encoder, D::vec(|_| 0.0));
        Ok(stage)
    }

    /// What is in the way at the start.
    fn things(&self) -> Vec<Shape<D>> {
        let at = |x: f32, y: f32, z: f32| {
            D::vec(|axis| {
                [
                    0.5 * self.size[0] + x,
                    y,
                    0.5 * three::<D>(self.size)[2] + z,
                ][axis]
            })
        };
        let shape = |form, place, turn| Shape {
            form,
            place,
            turn,
            body: 0,
        };
        match self.plan {
            Plan::Plume if self.known.now.obstacle != Obstacle::Nothing => {
                let radius = if D::AXES == 2 { 0.3 } else { 0.24 };
                vec![shape(
                    Form::Ball { radius },
                    at(0.02, 0.46 * self.size[1], 0.0),
                    turned(0.0),
                )]
            }
            Plan::Fire => {
                let log = |half| Form::Capsule { half, radius: 0.05 };
                if D::AXES == 2 {
                    return vec![
                        shape(log(0.17), at(-0.13, BURNER[0] - 0.02, 0.0), turned(1.2)),
                        shape(log(0.17), at(0.13, BURNER[0] - 0.02, 0.0), turned(-1.2)),
                    ];
                }
                // Around the middle, and leaning against each other.
                (0..5)
                    .map(|i| {
                        let way = i as f32 / 5.0 * TAU + 0.3;
                        let (sin, cos) = libm::sincosf(way);
                        shape(
                            log(0.17),
                            at(0.15 * sin, BURNER[1] - 0.02, 0.15 * cos),
                            turn_towards(way, -1.05),
                        )
                    })
                    .collect()
            }
            _ => vec![],
        }
    }

    fn place_things(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        velocity: D::Vec,
    ) {
        if self.shapes.is_empty() && self.plan != Plan::Plume {
            return;
        }
        let motion = Motion {
            velocity,
            centre: self.shapes.first().map_or(velocity, |shape| shape.place),
            spin: [0.0; 3],
        };
        self.smoke.set_motions(gpu, encoder, &[motion]);
        self.smoke.set_shapes(gpu, encoder, &self.shapes);
        if D::AXES == 3 {
            return;
        }
        let settings = self.smoke.settings();
        let across = settings.cells[0];
        let distances: Vec<f32> = (0..across * settings.cells[1])
            .map(|i| {
                let at = [i % across, i / across].map(|x| (x as f32 + 0.5) * settings.cell_size);
                self.shapes
                    .iter()
                    .map(|shape| distance_to_shape(shape, at))
                    .fold(1e3, f32::min)
            })
            .collect();
        gpu.record_write(encoder, &self.distances, &distances);
    }

    /// Where the pointer wants the ball to go, if it holds it.
    fn follow(&mut self, touch: Option<Touch>, time: f32) -> Option<D::Vec> {
        let (Some(Touch { hand, fresh }), Plan::Plume, Some(ball)) =
            (touch, self.plan, self.shapes.first())
        else {
            self.held = false;
            return None;
        };
        let at = Vec3::from_array(three::<D>(ball.place));
        let to = hand.at + hand.along * (at - hand.at).dot(hand.along);
        if fresh {
            self.held = to.distance(at) < 0.35;
        }
        if !self.held {
            return None;
        }
        let edge = 0.3;
        let to = Vec3::from_array(std::array::from_fn(|axis| {
            to[axis].clamp(edge, (three::<D>(self.size)[axis] - edge).max(edge))
        }));
        let velocity = ((to - at) / time.max(0.03)).clamp_length_max(3.0);
        Some(D::vec(|axis| if time > 0.0 { velocity[axis] } else { 0.0 }))
    }

    /// How much more heat is carried than still air would conduct (Nusselt's number), in the
    /// middle of the air.
    fn carried(&self, total: &Total<D>) -> f64 {
        1.0 + total.heat_flow[1] / f64::from(self.smoke.settings().spread[1])
    }

    /// The mean of both numbers for the heat, when the air has settled a bit.
    fn heat(&self) -> Option<[f64; 2]> {
        let later = || self.history.iter().skip(self.history.len() / 2);
        let count = later().count() as f64;
        (count > 20.0)
            .then(|| [0, 1].map(|i| later().map(|both| f64::from(both[i])).sum::<f64>() / count))
    }

    /// How fast the waves grow, from the part of the energy that is up and down, while they are
    /// small enough not to change the flow.
    fn growth(&self) -> Option<f64> {
        let [first, last] = [self.growth.first()?, self.growth.last()?];
        (self.growth.len() > 8).then(|| 0.5 * libm::log(last[1] / first[1]) / (last[0] - first[0]))
    }
}

/// The turn of something along y that leans over by an angle, in this direction around y.
fn turn_towards(way: f32, lean: f32) -> [f32; 4] {
    turn(lean, way, 0.0)
}

fn distance_to_shape<D: Dim>(shape: &Shape<D>, at: [f32; 2]) -> f32 {
    let off = Vec2::new(at[0] - shape.place[0], at[1] - shape.place[1]);
    match shape.form {
        Form::Capsule { half, radius } => {
            let along =
                Vec2::from_angle(2.0 * libm::atan2f(shape.turn[2], shape.turn[3])).rotate(Vec2::Y);
            let near = along * off.dot(along).clamp(-half, half);
            (off - near).length() - radius
        }
        Form::Ball { radius } => off.length() - radius,
        Form::Block { .. } => f32::MAX,
    }
}

impl<D: Dim> Drift<D> {
    fn read_sums(&mut self, gpu: &GpuContext) -> Result<()> {
        if !std::mem::take(&mut self.moved) {
            return Ok(());
        }
        let total = self.totals.read(gpu)?;
        let settings = self.smoke.settings();
        let time = self.time;
        let first = *self.first.get_or_insert(total);
        self.last = Some(total);
        match self.plan {
            Plan::Waves => {
                let waves = total.energy[1];
                let all = first.energy[0];
                // From when only the ones that grow are left until they are large.
                if time > 0.6 && waves < 2e-3 * all {
                    self.growth.push([time, waves]);
                }
            }
            Plan::Convection => {
                // The heat of the air next to the floor, where only spreading moves it.
                let [across, deep] = [
                    settings.cells[0] as usize,
                    (2..D::AXES)
                        .map(|axis| settings.cells[axis] as usize)
                        .product(),
                ];
                if D::AXES == 2 {
                    let row: Vec<[f32; 4]> = read_buffer(gpu, self.smoke.stuff(), across * deep)?;
                    let mean =
                        row.iter().map(|cell| f64::from(cell[1])).sum::<f64>() / row.len() as f64;
                    self.floor = Some((0.5 - mean) / (0.5 * f64::from(settings.cell_size)));
                }
                let numbers = [
                    self.carried(&total) as f32,
                    self.floor.unwrap_or(0.0) as f32,
                ];
                remember(&mut self.history, numbers);
            }
            _ => {}
        }
        Ok(())
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        steps: u32,
    ) -> Result<()> {
        let time = steps as f32 * self.smoke.settings().time_step;
        let was_held = self.held;
        let velocity = self.follow(world.touch, time);
        let changed = world.now.obstacle != self.known.now.obstacle;
        if *world != self.known {
            let touch = world.touch.filter(|_| !self.held);
            self.smoke
                .change(gpu, encoder, settings::<D>(self.plan, &world.now, touch))?;
            self.known = world.clone();
        }
        if changed {
            self.shapes = self.things();
        }
        if changed || velocity.is_some() || was_held {
            let velocity = velocity.unwrap_or(D::vec(|_| 0.0));
            if let Some(ball) = self.shapes.first_mut() {
                ball.place = ball.place + velocity * time;
            }
            self.place_things(gpu, encoder, velocity);
        }
        self.smoke.encode(encoder, steps);
        self.smoke.encode_flow(encoder);
        self.totals.encode(encoder);
        self.moved = steps > 0;
        self.time += f64::from(steps) * f64::from(self.smoke.settings().time_step);
        Ok(())
    }

    fn sums(&self, now: &Choices) -> Facts {
        let settings = self.smoke.settings();
        let time = self.time;
        let mut facts = vec![(
            "Time",
            match self.plan {
                Plan::Plume | Plan::Fire => format!("{time:.2} s"),
                _ => format!("{time:.2}"),
            },
        )];
        if let (Some(first), Some(last)) = (&self.first, &self.last) {
            let energy = |total: &Total<D>| (0..D::AXES).map(|i| total.energy[i]).sum::<f64>();
            let left = |now: f64, before: f64| format!("{:.2} %", 100.0 * now / before);
            match self.plan {
                Plan::Waves => {
                    if let Some(growth) = self.growth() {
                        facts.push(("Waves grow by", format!("{growth:.2}")));
                    }
                    // Michalke (1964): 0.1897 for a speed and a thickness of 1.
                    let theory = 0.1897 * 0.5 / f64::from(LAYER);
                    facts.push(("In theory", format!("{theory:.2}")));
                    facts.push(("Energy left", left(energy(last), energy(first))));
                    facts.push(("Dye left", left(last.stuff[0], first.stuff[0])));
                }
                Plan::Rings => {
                    facts.push(("Energy left", left(energy(last), energy(first))));
                    facts.push(("Smoke left", left(last.stuff[0], first.stuff[0])));
                }
                Plan::Convection => {
                    facts.push(("Rayleigh number", format!("{:.1e}", now.rayleigh)));
                    if let Some([middle, floor]) = self.heat() {
                        facts.push(("Heat carried up", format!("{middle:.2}")));
                        if D::AXES == 2 {
                            facts.push(("Heat from the floor", format!("{floor:.2}")));
                        }
                    }
                    facts.push(("Air stays still below", "1708".to_owned()));
                }
                Plan::Plume | Plan::Fire => {
                    let celsius = KELVIN * (1.0 + last.hottest) - 273.0;
                    facts.push(("Hottest", format!("{celsius:.0} °C")));
                }
            }
            let unit = if matches!(self.plan, Plan::Plume | Plan::Fire) {
                " m/s"
            } else {
                ""
            };
            facts.push(("Fastest", format!("{:.2}{unit}", last.fastest)));
        }
        if self.plan == Plan::Fire {
            facts.push(("Fuel makes up to", format!("{:.0} kW", power(settings))));
        }
        let shown: Vec<u32> = (0..D::AXES).map(|axis| settings.cells[axis]).collect();
        facts.push(("Cells", cells(&shown)));
        facts.push(("Steps", self.smoke.steps().to_string()));
        facts
    }
}

/// The power of a fire if all of its fuel burns and comes into cold air. Hot air is thinner, so there
/// is less of it. In 2D the fire is a metre deep.
fn power<D: Dim>(settings: &SmokeSettings<D>) -> f64 {
    let (Some(fire), Some(source)) = (settings.fire, settings.sources.first()) else {
        return 0.0;
    };
    // The integral of what a source gives: all of it in the inner half, and a smooth fall from
    // there. Added up in shells.
    let radius = f64::from(source.radius);
    let shells = 200;
    let room: f64 = (0..shells)
        .map(|i| {
            let part = (f64::from(i) + 0.5) / f64::from(shells);
            let around = if D::AXES == 2 {
                2.0 * std::f64::consts::PI * part
            } else {
                4.0 * std::f64::consts::PI * part * part
            };
            let given = 1.0 - f64::from(smooth(part as f32, 0.5, 1.0));
            around * given / f64::from(shells)
        })
        .sum::<f64>()
        * if D::AXES == 2 {
            radius * radius
        } else {
            radius * radius * radius
        };
    // Air at 293 K: 1.2 kg/m3 and 1.006 kJ/(kg K).
    f64::from(source.fuel * fire.heat) * KELVIN * 1.2 * 1.006 * room
}

/// The colours of the two kinds of smoke, how thick it is, and how bright fire is.
fn smoke_look(plan: Plan, flat: bool) -> ([[f32; 3]; 2], f32, f32) {
    match plan {
        Plan::Waves => ([[0.93, 0.36, 0.09], [0.03, 0.13, 0.36]], 1.0, 0.0),
        Plan::Rings => ([[0.95, 0.42, 0.13], [0.12, 0.42, 0.95]], 26.0, 0.0),
        Plan::Fire if flat => ([[0.16; 3], [0.10, 0.09, 0.08]], 5.0, 16.0),
        Plan::Fire => ([[0.22; 3], [0.10, 0.09, 0.08]], 9.0, 70.0),
        _ if flat => ([[0.72, 0.74, 0.78]; 2], 5.0, 0.0),
        _ => ([[0.88, 0.89, 0.92]; 2], 11.0, 0.0),
    }
}

impl Stage for Drift<D2> {
    fn step_time(&self) -> f32 {
        self.smoke.settings().time_step
    }

    fn read(&mut self, gpu: &GpuContext) -> Result<()> {
        self.read_sums(gpu)
    }

    fn advance(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        steps: u32,
    ) -> Result<()> {
        self.encode(gpu, encoder, world, steps)
    }

    fn draw(
        &self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
        now: &Choices,
    ) {
        let settings = self.smoke.settings();
        let look = match (now.look, self.plan) {
            (Look::Speed, Plan::Plume | Plan::Fire) => FlowLook::Speed { most: 3.0 },
            (Look::Speed, _) => FlowLook::Speed { most: 0.8 },
            (Look::Swirls, Plan::Plume | Plan::Fire) => FlowLook::Swirl { most: 30.0 },
            (Look::Swirls, _) => FlowLook::Swirl { most: 12.0 },
            (Look::Heat, Plan::Convection) => FlowLook::Heat {
                cold: -0.5,
                hot: 0.5,
            },
            (Look::Heat, Plan::Fire) => FlowLook::Embers {
                cold: 0.0,
                hot: 6.0,
            },
            (Look::Heat, _) => FlowLook::Embers {
                cold: 0.0,
                hot: 0.2 * now.strength.max(0.1),
            },
            (_, Plan::Waves) => FlowLook::Dye {
                colours: smoke_look(self.plan, true).0,
            },
            _ => {
                let (colours, thickness, flame) = smoke_look(self.plan, true);
                FlowLook::Smoke {
                    colours,
                    thickness,
                    flame,
                }
            }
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
                    flow: Some(self.smoke.flow()),
                    stuff: Some(self.smoke.stuff()),
                    distances: (!self.shapes.is_empty()).then_some(&self.distances),
                    dust: None,
                },
                &FlowStyle {
                    look,
                    streaks: if now.streaks { 0.6 } else { 0.0 },
                    phase: self.smoke.steps() as f32 * 0.01 % 1.0,
                    background: BACKGROUND,
                    solid: if self.plan == Plan::Fire {
                        [0.028, 0.017, 0.011]
                    } else {
                        [0.09, 0.1, 0.12]
                    },
                    dust: ([1.0; 3], 0.1),
                },
            );
    }

    fn facts(&self, now: &Choices) -> Facts {
        self.sums(now)
    }

    fn lines(&self) -> Option<Lines<'_>> {
        (self.plan == Plan::Convection).then_some(Lines {
            names: ["Heat carried", "From the floor"],
            values: &self.history,
        })
    }
}

impl Stage for Drift<D3> {
    fn step_time(&self) -> f32 {
        self.smoke.settings().time_step
    }

    fn read(&mut self, gpu: &GpuContext) -> Result<()> {
        self.read_sums(gpu)
    }

    fn advance(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        steps: u32,
    ) -> Result<()> {
        self.encode(gpu, encoder, world, steps)
    }

    fn draw(
        &self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
        now: &Choices,
    ) {
        let settings = self.smoke.settings();
        let swirls = now.look == Look::Swirls;
        let look = if swirls {
            // The weakest eddies that show, and what is fast.
            let [weakest, fastest] = match self.plan {
                Plan::Plume => [9.0, 3.0],
                Plan::Fire => [30.0, 7.0],
                Plan::Rings => [12.0, 3.0],
                Plan::Waves | Plan::Convection => [2.0, 0.5],
            };
            SmokeLook::Eddies {
                weakest,
                fastest,
                thickness: 40.0,
            }
        } else if self.plan == Plan::Convection {
            SmokeLook::Heat {
                cold: -0.5,
                hot: 0.5,
                thickness: 24.0,
            }
        } else {
            let (colours, thickness, flame) = smoke_look(self.plan, false);
            SmokeLook::Smoke {
                colours,
                thickness,
                flame,
            }
        };
        let night = self.plan == Plan::Fire && !swirls;
        let colour = if night {
            [0.12, 0.07, 0.045]
        } else {
            [0.62, 0.64, 0.68]
        };
        let things: Vec<Thing> = self
            .shapes
            .iter()
            .map(|shape| super::wind::thing(shape, colour))
            .collect();
        let floor = matches!(self.plan, Plan::Plume | Plan::Fire | Plan::Rings);
        let format = target.format;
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
                    values: if swirls {
                        self.smoke.flow()
                    } else {
                        self.smoke.stuff()
                    },
                },
                &SmokeStyle {
                    look,
                    background: BACKGROUND,
                    sun: (Vec3::new(0.7, 0.75, 0.35), if night { 0.02 } else { 1.7 }),
                    sky: if night {
                        [0.012, 0.014, 0.02]
                    } else {
                        [0.34, 0.38, 0.46]
                    },
                    floor: floor.then_some([0.0, 0.5]),
                    edges: if night { 0.0 } else { 0.12 },
                    exposure: 1.0,
                },
                &things,
            );
    }

    fn lit(&self) -> Option<(Lit, &wgpu::Buffer)> {
        let lit = light::lit(self.plan, self.smoke.settings(), &self.shapes)?;
        Some((lit, self.smoke.stuff()))
    }

    fn facts(&self, now: &Choices) -> Facts {
        self.sums(now)
    }
}
