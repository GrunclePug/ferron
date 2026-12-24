//! Bodies that a liquid, the air or sand push around. The modules for 2D and for 3D each have their
//! own copy, with the vectors of their own Rapier.

use anyhow::{Context, Result};
use ferron_core::glam::{Quat, Vec3};
use ferron_core::{Dim, Rng};
use ferron_fluids::air::{Air, AirSettings, Side};
use ferron_fluids::liquid::{self, Fill, Liquid, LiquidSettings, Substance};
use ferron_gpu::GpuContext;
use ferron_materials::{Contact, Matter, MatterSettings, Piece, Start};
use ferron_view::camera::{Camera, Picture};
use ferron_view::liquid::{LOOKS, LiquidBuffers, LiquidStyle};
use ferron_view::matter::{self, MatterBuffers, MatterStyle, Things};
use ferron_view::solids::{Batch, Shape, Solid};

use super::rapier::prelude::*;
use super::{
    D, Flights, Floats, Treads, axle, form, liquid_brush, matter_brush, meshes, narrow, pick, pose,
    quaternion, spin, wide,
};
use crate::studio::coupling::{BACKGROUND, Brushes, Choices, Facts, Stage};
use crate::studio::liquids::{WATER, frame};
use crate::studio::materials::SAND;
use crate::studio::simulation::Target;
use crate::studio::view::Hand;

const GRAVITY: f32 = 9.81;

/// How hard a hand pulls: a spring that would swing this often in a second on the clock.
const GRIP: f32 = 4.0;

const WOOD: [f32; 3] = [0.42, 0.21, 0.09];
const CRATE: [f32; 3] = [0.75, 0.42, 0.12];
const RUBBER: [f32; 3] = [0.08, 0.08, 0.09];
const PAINT: [f32; 3] = [0.6, 0.09, 0.05];
const COLOURS: [[f32; 3]; 6] = [
    [0.82, 0.76, 0.62],
    [0.75, 0.42, 0.12],
    [0.60, 0.16, 0.08],
    [0.35, 0.45, 0.18],
    [0.30, 0.32, 0.36],
    [0.12, 0.13, 0.16],
];

type Vector = <D as Dim>::Vec;

/// The first two or all three of the coordinates.
fn flat(v: Vec3) -> Vector {
    D::vec(|axis| v[axis])
}

/// Coordinates that a world with two axes doesn't have are 0.
fn used(v: Vec3) -> Vec3 {
    let mut v = v;
    for axis in D::AXES..3 {
        v[axis] = 0.0;
    }
    v
}

/// A piece of a body: a box, or a ball if it has no size but a radius.
#[derive(Clone, Copy)]
struct Part {
    at: Vec3,
    /// Around z.
    turn: f32,
    half: Vec3,
    radius: f32,
}

impl Part {
    fn block(at: Vec3, size: Vec3) -> Self {
        Self {
            at,
            turn: 0.0,
            half: size / 2.0,
            radius: 0.0,
        }
    }

    fn ball(radius: f32) -> Self {
        Self {
            at: Vec3::ZERO,
            turn: 0.0,
            half: Vec3::ZERO,
            radius,
        }
    }
}

/// A body of one or more parts.
struct Item {
    place: Vec3,
    turn: f32,
    parts: Vec<Part>,
    /// In kilograms for each cubic metre.
    density: f32,
    /// Whether the slider of the scene multiplies the density.
    chosen: bool,
    friction: f32,
    colour: [f32; 3],
}

impl Item {
    fn new(place: Vec3, parts: Vec<Part>, density: f32, colour: [f32; 3]) -> Self {
        Self {
            place,
            turn: 0.0,
            parts,
            density,
            chosen: false,
            friction: 0.6,
            colour,
        }
    }

    fn chosen(self) -> Self {
        Self {
            chosen: true,
            ..self
        }
    }

    /// Whether a place is in the box around it, or closer to it than `near`. For things that aren't
    /// turned.
    fn is_near(&self, place: Vec3, near: f32) -> bool {
        let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
        for part in &self.parts {
            let half = part.half + part.radius + near;
            low = low.min(self.place + part.at - half);
            high = high.max(self.place + part.at + half);
        }
        (0..D::AXES).all(|axis| (low[axis]..=high[axis]).contains(&place[axis]))
    }

    /// Samples of its surface for a liquid.
    fn samples(&self, spacing: f32) -> Vec<Vector> {
        let mut all = vec![];
        for part in &self.parts {
            let solid = if part.radius > 0.0 {
                liquid::Solid::<D>::ball(part.radius, spacing)
            } else {
                liquid::Solid::<D>::block(flat(2.0 * part.half), spacing)
            };
            all.extend(solid.samples.into_iter().map(|at| at + flat(part.at)));
        }
        all
    }
}

/// What a hand holds.
struct Held {
    body: RigidBodyHandle,
    /// Where, as seen from the body.
    own: super::rapier::math::Vector,
    to: super::rapier::math::Vector,
}

/// The bodies of a scene.
struct Crew {
    world: PhysicsWorld,
    /// What to draw, and in which colour.
    shown: Vec<(ColliderHandle, [f32; 3])>,
    /// What the slider makes heavier, and how heavy it is for a 1.
    chosen: Vec<(ColliderHandle, f32)>,
    factor: f32,
    held: Option<Held>,
    /// How often in a second the spring of the hand would swing.
    grip: f32,
}

impl Crew {
    fn new(now: &Choices, time: f32) -> Self {
        let mut world = PhysicsWorld::new();
        world.gravity = narrow(Vec3::NEG_Y * GRAVITY);
        world.integration_parameters.dt = time;
        Self {
            world,
            shown: vec![],
            chosen: vec![],
            factor: 1.0,
            held: None,
            grip: GRIP / now.speed,
        }
    }

    /// A floor, walls and a ceiling around a box.
    fn within(&mut self, upper: Vec3) {
        let thick = upper.max_element();
        for axis in 0..D::AXES {
            for side in [-0.5 * thick, upper[axis] + 0.5 * thick] {
                let mut middle = 0.5 * upper;
                let mut half = upper;
                middle[axis] = side;
                half[axis] = 0.5 * thick;
                let wall = form(used(half), 0.0).position(pose(used(middle), 0.0));
                self.world.insert_collider(wall.friction(0.5), None);
            }
        }
    }

    fn add(&mut self, item: &Item) -> RigidBodyHandle {
        let body = RigidBodyBuilder::dynamic()
            .pose(pose(used(item.place), item.turn))
            .can_sleep(false);
        let body = self.world.insert_body(body);
        for part in &item.parts {
            let shape = form(used(part.half), part.radius)
                .position(pose(used(part.at), part.turn))
                .density(item.density)
                .friction(item.friction);
            let collider = self.world.insert_collider(shape, Some(body));
            self.shown.push((collider, item.colour));
            if item.chosen {
                self.chosen.push((collider, item.density));
            }
        }
        self.weigh(body);
        body
    }

    /// Bodies are as heavy as their parts from now on, not only from the next step.
    fn weigh(&mut self, body: RigidBodyHandle) {
        let world = &mut self.world;
        world.bodies[body].recompute_mass_properties_from_colliders(&world.colliders);
    }

    fn choose(&mut self, factor: f32) {
        if self.factor == factor {
            return;
        }
        self.factor = factor;
        for (collider, density) in self.chosen.clone() {
            let collider = &mut self.world.colliders[collider];
            collider.set_density(density * factor);
            if let Some(body) = collider.parent() {
                self.weigh(body);
            }
        }
    }

    fn grab(&mut self, hand: Hand) -> Option<Vec3> {
        let (collider, at) = pick(&self.world, hand)?;
        let body = self.world.colliders[collider].parent()?;
        let own = self.world.bodies[body]
            .position()
            .inverse_transform_point(at);
        self.held = Some(Held { body, own, to: at });
        Some(wide(at))
    }

    fn pull(&mut self, to: Vec3) {
        if let Some(held) = &mut self.held {
            held.to = narrow(to);
        }
    }

    fn release(&mut self) {
        if let Some(held) = self.held.take() {
            self.world.bodies[held.body].reset_forces(true);
        }
    }

    /// Set the force of the hand for the next step.
    fn tug(&mut self) {
        let Some(Held { body, own, to }) = &self.held else {
            return;
        };
        let body = &mut self.world.bodies[*body];
        let at = *body.position() * *own;
        let speed = self.grip * std::f32::consts::TAU;
        let faster = speed * speed * (*to - at) - 2.0 * speed * body.velocity_at_point(at);
        body.reset_forces(true);
        body.add_force_at_point(faster * body.mass(), at, true);
    }

    fn solids(&self) -> Vec<Solid> {
        let shown = self.shown.iter().filter_map(|(collider, colour)| {
            let collider = self.world.colliders.get(*collider)?;
            let (half, radius) = match collider.shape().as_typed_shape() {
                TypedShape::Ball(ball) => (Vec3::ZERO, ball.radius),
                TypedShape::Cuboid(cuboid) => {
                    let half = wide(cuboid.half_extents);
                    let round = if D::AXES == 3 {
                        0.1 * half.min_element()
                    } else {
                        0.0
                    };
                    (half - round, round)
                }
                _ => return None,
            };
            Some(Solid {
                position: wide(collider.position().translation).to_array(),
                radius,
                rotation: quaternion(collider.position().rotation),
                half: half.to_array(),
                border: 0.006,
                colour: *colour,
                _pad: 0.0,
            })
        });
        shown.collect()
    }

    /// How fast a body moves.
    fn velocity(&self, body: RigidBodyHandle) -> Vec3 {
        wide(self.world.bodies[body].linvel())
    }

    fn weight(&self, body: RigidBodyHandle) -> f32 {
        self.world.bodies[body].mass() * GRAVITY
    }
}

/// Kilograms are for a slice one metre deep in 2D.
fn newtons(force: f32) -> String {
    let unit = if D::AXES == 2 { "N/m" } else { "N" };
    format!("{force:.1} {unit}")
}

/// Bodies in a tank of water.
struct Afloat {
    crew: Crew,
    liquid: Liquid<D>,
    floats: Floats,
    upper: Vec3,
    tank: Vec<Solid>,
}

impl Afloat {
    /// A tank up to `upper` with water up to `deep`, apart from where things are.
    fn new(
        gpu: &GpuContext,
        now: &Choices,
        upper: Vec3,
        deep: f32,
        items: &[Item],
    ) -> Result<Self> {
        let wet = upper.with_y(deep);
        let volume: f32 = (0..D::AXES).map(|axis| wet[axis]).product();
        let spacing = libm::powf(volume / now.detail as f32, 1.0 / D::AXES as f32);
        let mut settings = LiquidSettings::<D>::new(
            flat(Vec3::ZERO),
            flat(upper),
            spacing,
            vec![Substance::WATER],
        );
        // As in the scenes with nothing but liquids.
        settings.time_step = settings.good_time_step(libm::sqrtf(GRAVITY * upper.y) / 1.5);
        let mut fill = Fill::default();
        fill.shape(spacing, flat(Vec3::ZERO), flat(wet), |at: Vector| {
            let mut place = Vec3::ZERO;
            for axis in 0..D::AXES {
                place[axis] = at[axis];
            }
            let taken = items.iter().any(|item| item.is_near(place, 0.5 * spacing));
            (!taken).then_some(0)
        });
        let mut solids = vec![liquid::Solid::tank(flat(Vec3::ZERO), flat(upper), spacing)];
        let mut crew = Crew::new(now, settings.time_step);
        crew.within(upper);
        let mut floats = Floats::new();
        for item in items {
            let solid = liquid::Solid::new(item.samples(spacing));
            solids.push(solid.at(flat(item.place)));
            floats.add(crew.add(item), solids.len() - 1);
        }
        crew.choose(now.strength);
        let liquid = Liquid::new(gpu, settings, &fill, &solids).context("fill the tank")?;
        let tank = frame::<D>(flat(upper))
            .map(|(middle, half, colour)| Solid {
                position: middle.to_array(),
                radius: 0.0,
                rotation: Quat::IDENTITY.to_array(),
                half: half.to_array(),
                border: 0.004,
                colour,
                _pad: 0.0,
            })
            .collect();
        Ok(Self {
            crew,
            liquid,
            floats,
            upper,
            tank,
        })
    }
}

impl Stage for Afloat {
    fn step_time(&self) -> f32 {
        self.liquid.settings().time_step
    }

    fn step(&mut self, gpu: &GpuContext, steps: u32, now: &Choices) -> Result<()> {
        self.crew.choose(now.strength);
        for _ in 0..steps {
            self.crew.tug();
            self.floats
                .step(gpu, &mut self.crew.world, &mut self.liquid)?;
        }
        Ok(())
    }

    fn grab(&mut self, hand: Hand) -> Option<Vec3> {
        self.crew.grab(hand)
    }

    fn pull(&mut self, to: Vec3) {
        self.crew.pull(to);
    }

    fn release(&mut self) {
        self.crew.release();
    }

    fn draw(
        &mut self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    ) -> Result<()> {
        let mut colours = [[0.0; 3]; LOOKS];
        colours[0] = WATER;
        let size = self.upper;
        let style = LiquidStyle {
            spacing: self.liquid.settings().spacing,
            colours,
            deep: 0.45 * size.y,
            haze: 0.35,
            fast: 1.2 * libm::sqrtf(GRAVITY * size.y),
            background: BACKGROUND,
            floor: Some(-0.006 * size.max_element()),
            tile: size.max_element() / 10.0,
            stage: (used(size) / 2.0, 0.6 * used(size).length()),
        };
        let buffers = LiquidBuffers {
            positions: self.liquid.positions(),
            velocities: self.liquid.velocities(),
            labels: self.liquid.labels(),
            count: self.liquid.count(),
            ahead: 0.0,
        };
        let things = [self.tank.clone(), self.crew.solids()].concat();
        liquid_brush(brushes, target).encode(
            target.gpu,
            target.encoder,
            picture,
            camera,
            &style,
            buffers,
            &things,
        );
        Ok(())
    }

    fn facts(&self) -> Facts {
        let mut facts = vec![("Particles", self.liquid.count().to_string())];
        // The scenes with a barge have it first.
        let Some((barge, load)) = self.floats.bodies().zip(self.floats.loads()).next() else {
            return facts;
        };
        if self.crew.world.bodies[barge].colliders().len() > 1 {
            let loads = self.floats.bodies().skip(1);
            let all: f32 = loads.map(|body| self.crew.weight(body)).sum();
            let hull = self.crew.weight(barge);
            facts.push(("Weight of the barge", newtons(hull)));
            facts.push(("Weight of its load", newtons(all)));
            facts.push(("The water carries", newtons(wide(load.force).y)));
        }
        facts
    }
}

/// How large the tank for [`floating`] is.
pub const FLOATING: Vec3 = Vec3::new(1.8, 0.8, 0.5);

/// Things from much lighter to heavier than water.
pub fn floating(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let upper = FLOATING;
    let densities = [80.0, 300.0, 500.0, 700.0, 900.0, 1300.0];
    let items: Vec<Item> = densities
        .iter()
        .zip(COLOURS)
        .enumerate()
        .map(|(i, (density, colour))| {
            let place = Vec3::new(0.24 + 0.264 * i as f32, 0.62, 0.5 * upper.z);
            let part = if i % 2 == 0 {
                Part::block(Vec3::ZERO, Vec3::new(0.15, 0.1, 0.15))
            } else {
                Part::ball(0.065)
            };
            Item::new(place, vec![part], *density, colour).chosen()
        })
        .collect();
    Ok(Box::new(Afloat::new(gpu, now, upper, 0.42, &items)?))
}

/// How large the tank for [`barge`] is.
pub const BARGE: Vec3 = if D::AXES == 2 {
    Vec3::new(1.8, 0.8, 0.0)
} else {
    Vec3::new(1.3, 0.62, 0.8)
};

/// A barge that is open at the top, with boxes in it.
pub fn barge(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let (upper, deep) = (BARGE, if D::AXES == 2 { 0.42 } else { 0.32 });
    // Length, height and width, and how thick its planks are.
    let (size, thick) = (Vec3::new(0.66, 0.19, 0.34), 0.032);
    let low = 0.5 * (thick - size.y);
    let wall = Vec3::new(thick, size.y, size.z);
    let mut parts = vec![Part::block(
        Vec3::new(0.0, low, 0.0),
        Vec3::new(size.x - 2.0 * thick, thick, size.z),
    )];
    for side in [-0.5, 0.5] {
        parts.push(Part::block(Vec3::X * side * (size.x - thick), wall));
        if D::AXES == 3 {
            parts.push(Part::block(
                Vec3::new(0.0, 0.5 * thick, side * (size.z - thick)),
                Vec3::new(size.x - 2.0 * thick, size.y - thick, thick),
            ));
        }
    }
    // As deep in the water as it gets with what is in it at first.
    let place = Vec3::new(0.5 * upper.x, deep + 0.03, 0.5 * upper.z);
    let mut items = vec![Item::new(place, parts, 450.0, WOOD)];
    let deck = place.y + low + 0.5 * thick;
    let side = 0.12;
    for (x, level) in [
        (-0.17, 0.0),
        (0.0, 0.0),
        (0.17, 0.0),
        (-0.085, 1.0),
        (0.085, 1.0),
    ] {
        let at = Vec3::new(x, deck - place.y + side * (level + 0.5) + 0.002, 0.0);
        let part = Part::block(Vec3::ZERO, Vec3::splat(side));
        items.push(Item::new(place + at, vec![part], 1.0, CRATE).chosen());
    }
    Ok(Box::new(Afloat::new(gpu, now, upper, deep, &items)?))
}

/// Bodies in a box of air.
pub struct Flying {
    crew: Crew,
    pub air: Air<D>,
    flights: Flights,
    /// How often the streaks have moved, for pictures.
    pub steps: u64,
}

impl Flying {
    /// The highest speed to expect, in cells for each step of the air.
    const SPEED: f32 = 0.09;
    /// Steps of the air in one of the bodies.
    const PARTS: u32 = 4;

    fn new(
        gpu: &GpuContext,
        now: &Choices,
        upper: Vec3,
        fast: f32,
        items: &[Item],
    ) -> Result<Self> {
        let cell = upper.x / now.detail as f32;
        let cells = D::per_axis(|axis| libm::roundf(upper[axis] / cell) as u32);
        let time = Self::SPEED * cell / fast;
        let mut settings = AirSettings::<D>::new(cells, cell, time, 1.5e-5);
        settings.density = 1.2;
        settings.small_eddies = 0.12;
        settings.sides = D::per_axis(|_| {
            [Side::Wall {
                velocity: D::vec(|_| 0.0),
            }; 2]
        });
        let still = |_| (D::vec(|_| 0.0), 0.0);
        let air = Air::new(gpu, settings, items.len() as u32, still).context("make the air")?;
        let mut crew = Crew::new(now, time * Self::PARTS as f32);
        crew.within(upper);
        let mut flights = Flights::new();
        for item in items {
            let body = crew.add(item);
            flights.add(&crew.world, body)?;
        }
        crew.choose(now.strength);
        Ok(Self {
            crew,
            air,
            flights,
            steps: 0,
        })
    }

    pub fn solids(&self) -> Vec<Solid> {
        self.crew.solids()
    }
}

impl Stage for Flying {
    fn step_time(&self) -> f32 {
        self.crew.world.integration_parameters.dt
    }

    fn step(&mut self, gpu: &GpuContext, steps: u32, now: &Choices) -> Result<()> {
        self.crew.choose(now.strength);
        for _ in 0..steps {
            self.crew.tug();
            self.flights
                .step(gpu, &mut self.crew.world, &mut self.air)?;
        }
        self.steps += u64::from(steps);
        Ok(())
    }

    fn grab(&mut self, hand: Hand) -> Option<Vec3> {
        self.crew.grab(hand)
    }

    fn pull(&mut self, to: Vec3) {
        self.crew.pull(to);
    }

    fn release(&mut self) {
        self.crew.release();
    }

    fn draw(
        &mut self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    ) -> Result<()> {
        self.air.encode_flow(target.encoder);
        super::draw_air(self, brushes, target, picture, camera);
        Ok(())
    }

    fn facts(&self) -> Facts {
        let bodies: Vec<_> = self.flights.bodies().collect();
        let count = bodies.len().max(1) as f32;
        let weight: f32 = bodies.iter().map(|body| self.crew.weight(*body)).sum();
        let push: f32 = self.flights.loads().iter().map(|l| wide(l.force).y).sum();
        let speeds = bodies.iter().map(|body| self.crew.velocity(*body).y);
        let speed = speeds.sum::<f32>() / count;
        vec![
            ("Weight of all cards", newtons(weight)),
            ("The air pushes up", newtons(push)),
            ("Speed up or down", format!("{speed:.2} m/s")),
        ]
    }
}

/// How large the box for [`cards`] is.
pub const CARDS: Vec3 = if D::AXES == 2 {
    Vec3::new(0.9, 1.1, 0.0)
} else {
    Vec3::new(1.0, 1.4, 1.0)
};

/// Cards that start in different ways, so that one glides, one flutters and one turns over.
pub fn cards(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let upper = CARDS;
    // Where they are, as parts of the box, and how they are turned.
    let (size, starts): (Vec3, &[([f32; 3], f32)]) = if D::AXES == 2 {
        let starts = &[
            ([0.22, 0.9, 0.0], 0.15),
            ([0.52, 0.8, 0.0], 0.7),
            ([0.8, 0.92, 0.0], -0.35),
            ([0.7, 0.62, 0.0], 1.3),
        ];
        (Vec3::new(0.1, 0.0075, 0.0), starts)
    } else {
        let starts = &[
            ([0.28, 0.88, 0.3], 0.2),
            ([0.68, 0.9, 0.35], 0.75),
            ([0.35, 0.75, 0.7], -0.4),
            ([0.72, 0.7, 0.72], 1.2),
        ];
        (Vec3::new(0.24, 0.03, 0.17), starts)
    };
    let items: Vec<Item> = starts
        .iter()
        .zip(COLOURS)
        .map(|((at, turn), colour)| Item {
            turn: *turn,
            ..Item::new(
                Vec3::from_array(*at) * upper,
                vec![Part::block(Vec3::ZERO, size)],
                1.0,
                colour,
            )
            .chosen()
        })
        .collect();
    let fast = if D::AXES == 2 { 2.4 } else { 3.2 };
    Ok(Box::new(Flying::new(gpu, now, upper, fast, &items)?))
}

/// A vehicle in sand.
struct Driven {
    crew: Crew,
    matter: Matter<D>,
    treads: Treads,
    upper: Vec3,
    /// The distance between grains.
    spacing: f32,
    colours: wgpu::Buffer,
    /// Of balls and of boxes.
    shapes: [Shape; 2],
    body: RigidBodyHandle,
    motors: Vec<ImpulseJointHandle>,
    wheels: Vec<RigidBodyHandle>,
    /// 1 to the right, and -1 to the left.
    way: f32,
    motor: f32,
}

/// How large the box for [`buggy`] is.
pub const DUNES: Vec3 = if D::AXES == 2 {
    Vec3::new(3.0, 1.0, 0.0)
} else {
    Vec3::new(2.4, 0.8, 1.0)
};

/// How high the dunes are.
fn dunes(x: f32, z: f32) -> f32 {
    let wave = libm::sinf(5.2 * x + 0.8 * libm::sinf(4.0 * z));
    0.13 + 0.035 * wave
}

/// From the middle of a wheel to its rim.
const WHEEL: f32 = 0.13;

/// Steps of the sand in one of the bodies.
const SAND_STEPS: u32 = 4;

/// A buggy that drives back and forth.
pub fn buggy(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let upper = DUNES;
    let sand = upper.with_y(0.13);
    let volume: f32 = (0..D::AXES).map(|axis| sand[axis]).product();
    let spacing = libm::powf(volume / now.detail as f32, 1.0 / D::AXES as f32);
    let cell = 2.0 * spacing;
    let materials = vec![SAND.material];
    let walls = Contact::Slide { friction: 0.5 };
    let settings = MatterSettings::<D> {
        lower: flat(Vec3::ZERO),
        cell,
        cells: D::per_axis(|axis| libm::ceilf(upper[axis] / cell - 1e-3) as u32),
        walls: D::per_axis(|_| Some([walls; 2])),
        gravity: flat(Vec3::NEG_Y * GRAVITY),
        time_step: MatterSettings::<D>::longest_time_step(&materials, cell),
        materials,
    };
    let piece = Piece {
        material: 0,
        lower: flat(Vec3::ZERO),
        upper: flat(upper.with_y(0.2)),
        spacing,
        velocity: flat(Vec3::ZERO),
        jitter: 0.6,
    };
    let mut start = Start::default();
    start.fill(&piece, &mut Rng::new(1, 1), |at: Vector| {
        let z = if D::AXES == 3 { at[D::AXES - 1] } else { 0.0 };
        at[1] < dunes(at[0], z)
    });
    let matter = Matter::<D>::new(gpu, &settings, &start).context("pile up the sand")?;

    let mut crew = Crew::new(now, settings.time_step * SAND_STEPS as f32);
    crew.within(upper);
    let mut treads = Treads::new();
    let middle = Vec3::new(0.55, 0.36, 0.5 * upper.z);
    let body = Item::new(
        middle,
        vec![
            Part::block(Vec3::ZERO, Vec3::new(0.5, 0.09, 0.2)),
            Part::block(Vec3::new(-0.06, 0.09, 0.0), Vec3::new(0.2, 0.09, 0.16)),
        ],
        300.0,
        PAINT,
    );
    let body = crew.add(&body);
    treads.add(&crew.world, body)?;
    // Three crossed bars, whose ends dig into the sand, around a ball that keeps it from sinking.
    let bar = Vec3::new(2.0 * WHEEL, 0.05, 0.09);
    let bars = (0..3).map(|i| Part {
        turn: i as f32 * std::f32::consts::FRAC_PI_3,
        ..Part::block(Vec3::ZERO, bar)
    });
    let parts: Vec<Part> = bars.chain([Part::ball(0.1)]).collect();
    let sides: &[f32] = if D::AXES == 2 { &[0.0] } else { &[-1.0, 1.0] };
    let (mut motors, mut wheels) = (vec![], vec![]);
    for x in [-0.19, 0.19] {
        for side in sides {
            let at = Vec3::new(x, -0.09, side * 0.2);
            let wheel = Item {
                friction: 0.9,
                ..Item::new(middle + at, parts.clone(), 500.0, RUBBER)
            };
            let wheel = crew.add(&wheel);
            treads.add(&crew.world, wheel)?;
            let joint = axle()
                .local_anchor1(narrow(at))
                .contacts_enabled(false)
                .motor_model(MotorModel::ForceBased);
            motors.push(crew.world.insert_impulse_joint(body, wheel, joint));
            wheels.push(wheel);
        }
    }
    let all: f32 = crew.world.bodies.iter().map(|(_, body)| body.mass()).sum();
    // Enough to climb a dune on the ends of the bars.
    let most = 1.3 * all * GRAVITY * WHEEL / motors.len() as f32;
    for motor in &motors {
        if let Some(joint) = crew.world.impulse_joints.get_mut(*motor, true) {
            joint.data.set_motor_max_force(JointAxis::AngX, most);
        }
    }
    let colours = gpu.storage_buffer("coupling-grain-colours", matter.count());
    Ok(Box::new(Driven {
        crew,
        matter,
        treads,
        upper,
        spacing,
        colours,
        shapes: meshes().map(|mesh| Shape::new(gpu, &mesh)),
        body,
        motors,
        wheels,
        way: 1.0,
        motor: 0.0,
    }))
}

impl Driven {
    /// Turn around before the walls, and set the motors.
    fn drive(&mut self, now: &Choices) {
        let x = wide(self.crew.world.bodies[self.body].translation()).x;
        let room = 0.42;
        if x > self.upper.x - room {
            self.way = -1.0;
        } else if x < room {
            self.way = 1.0;
        }
        // A wheel that goes to the right turns clockwise.
        let speed = -self.way * now.strength;
        if speed != self.motor {
            self.motor = speed;
            for motor in &self.motors {
                if let Some(joint) = self.crew.world.impulse_joints.get_mut(*motor, true) {
                    // This many newton metres for each radian per second that it is too slow.
                    let grip = if D::AXES == 2 { 20.0 } else { 2.0 };
                    joint.data.set_motor_velocity(JointAxis::AngX, speed, grip);
                }
            }
        }
    }
}

impl Stage for Driven {
    fn step_time(&self) -> f32 {
        self.crew.world.integration_parameters.dt
    }

    fn step(&mut self, gpu: &GpuContext, steps: u32, now: &Choices) -> Result<()> {
        for _ in 0..steps {
            self.drive(now);
            self.crew.tug();
            self.treads
                .step(gpu, &mut self.crew.world, &mut self.matter)?;
        }
        Ok(())
    }

    fn grab(&mut self, hand: Hand) -> Option<Vec3> {
        self.crew.grab(hand)
    }

    fn pull(&mut self, to: Vec3) {
        self.crew.pull(to);
    }

    fn release(&mut self) {
        self.crew.release();
    }

    fn draw(
        &mut self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    ) -> Result<()> {
        let solids = self.crew.solids();
        let (balls, boxes): (Vec<Solid>, Vec<Solid>) =
            solids.into_iter().partition(|solid| solid.half == [0.0; 3]);
        let batches = [balls, boxes];
        let batches: Vec<Batch<'_>> = self
            .shapes
            .iter()
            .zip(&batches)
            .map(|(shape, solids)| Batch { shape, solids })
            .collect();
        let mut looks = [matter::Look::PLAIN; matter::LOOKS];
        looks[0] = SAND.look;
        matter_brush(brushes, target).encode(
            target.gpu,
            target.encoder,
            picture,
            camera,
            &MatterStyle {
                radius: 0.5 * self.spacing,
                looks,
                top_speed: None,
                background: BACKGROUND,
                floor: Some(0.0),
                lines: 0.2,
                stage: (used(self.upper) / 2.0, 0.6 * used(self.upper).length()),
            },
            MatterBuffers {
                positions: self.matter.positions(),
                velocities: self.matter.velocities(),
                labels: self.matter.labels(),
                colours: &self.colours,
                count: self.matter.count(),
            },
            Things {
                solids: &batches,
                glass: &[],
            },
        );
        Ok(())
    }

    fn facts(&self) -> Facts {
        let velocity = self.crew.velocity(self.body);
        let count = self.wheels.len() as f32;
        let spins = self
            .wheels
            .iter()
            .map(|wheel| spin(&self.crew.world.bodies[*wheel]));
        // To the right if it doesn't slip.
        let rolls = -spins.sum::<f32>() / count * WHEEL;
        vec![
            ("Grains", self.matter.count().to_string()),
            ("Speed", format!("{:.2} m/s", velocity.x)),
            ("Speed of the rims", format!("{rolls:.2} m/s")),
        ]
    }
}
