//! What one can bump into, stand on, open and throw in a place: its bodies.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use ferron_bodies::dim3::rapier::parry::query::intersection_test;
use ferron_bodies::dim3::{self, rapier::prelude::*};
use ferron_light::craft::places::{Kind, Place, Solid, Water};
use ferron_light::glam::{Affine3A, Mat3A, Quat, Vec3};
use ferron_light::{Mesh, MeshId, Thing, ThingId, World};

/// Seconds of a step.
pub const STEP: f32 = 1.0 / 120.0;

/// Boxes in the way of people, the shapes that one sees, what can be thrown, people, what gives way to all
/// of them, and the eyes that look for something.
const WALLS: Group = Group::GROUP_1;
const SHAPES: Group = Group::GROUP_2;
const LOOSE: Group = Group::GROUP_3;
const PEOPLE: Group = Group::GROUP_4;
const SOFT: Group = Group::GROUP_5;
const EYES: Group = Group::GROUP_6;
/// What loose things meet.
const ALL: Group = SHAPES.union(LOOSE).union(PEOPLE).union(EYES);

/// Shapes with fewer triangles than this are made smooth, so that nothing jumps where they meet.
const SMOOTH: usize = 4096;
/// Shapes with more triangles than this aren't checked for hollows.
const PLAIN: usize = 512;
/// Metres below everything where nothing comes back from.
const LOST: f32 = 5.0;

const fn groups(is: Group, meets: Group) -> InteractionGroups {
    InteractionGroups::new(is, meets, InteractionTestMode::And)
}

/// Something that can be thrown.
struct Loose {
    body: RigidBodyHandle,
    collider: ColliderHandle,
    /// Its things, as seen from the body.
    things: Vec<(ThingId, Affine3A)>,
    /// The part of the place that it is, or nothing if it was thrown in.
    part: Option<usize>,
    start: Pose,
    /// Cubic metres.
    volume: f32,
}

/// What someone looks at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seen {
    /// How far away it is in metres.
    pub far: f32,
    /// The part of the place that it belongs to.
    pub part: Option<usize>,
    /// The body, if it is loose.
    pub loose: Option<RigidBodyHandle>,
}

/// Everything solid in a place.
pub struct Solids {
    world: PhysicsWorld,
    /// Boxes in the way of people, in the order of `Walk::solids`.
    walls: Vec<(ColliderHandle, Solid)>,
    /// Whether people walk on the shapes, because there are no boxes.
    on_shapes: bool,
    /// Things that parts move, with their bodies.
    movers: BTreeMap<ThingId, RigidBodyHandle>,
    loose: Vec<Loose>,
    /// The part of each thing.
    parts: BTreeMap<ThingId, usize>,
    /// The thing of each collider with user data, which is one more than the number here.
    things: Vec<ThingId>,
    person: RigidBodyHandle,
    held: Option<RigidBodyHandle>,
    /// The lowest point of everything.
    bottom: f32,
}

/// What a shape is made from: a mesh, and the bits of what stretches or mirrors it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Form {
    mesh: MeshId,
    stretch: Option<[u32; 9]>,
}

/// A place without stretching, and what is left of it for the corners.
fn split(place: Affine3A) -> (Pose, Option<Mat3A>) {
    let turn = place.matrix3;
    let even = turn * turn.transpose();
    let at = Vector::from_array(Vec3::from(place.translation).to_array());
    if even.abs_diff_eq(Mat3A::IDENTITY, 1e-3) && turn.determinant() > 0.0 {
        let turn = Quat::from_mat3a(&turn).normalize();
        (
            Pose::from_parts(at, Rotation::from_array(turn.to_array())),
            None,
        )
    } else {
        (Pose::from_translation(at), Some(turn))
    }
}

fn place_of(pose: &Pose) -> Affine3A {
    Affine3A::from_rotation_translation(
        Quat::from_array(pose.rotation.to_array()),
        Vec3::from_array(pose.translation.to_array()),
    )
}

fn vector(v: Vec3) -> Vector {
    Vector::from_array(v.to_array())
}

/// Whether a shape is closed and has no hollows, like a box, so that it is full inside for bodies as well.
fn is_plain(mesh: &Mesh) -> bool {
    if mesh.faces.len() > PLAIN || !mesh.is_closed() {
        return false;
    }
    let (low, high) = mesh
        .points
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(low, high), point| {
            (low.min(*point), high.max(*point))
        });
    let near = 1e-4 * (high - low).length();
    mesh.faces.iter().all(|face| {
        let [a, b, c] = face.map(|corner| mesh.points[corner as usize]);
        let out = (b - a).cross(c - a).normalize_or_zero();
        mesh.points.iter().all(|point| out.dot(*point - a) <= near)
    })
}

/// A shape as the bodies need it.
fn shape(world: &World, form: Form) -> Option<SharedShape> {
    let mesh = world.mesh(form.mesh);
    let stretch = (form.stretch).map(|m| Mat3A::from_cols_array(&m.map(f32::from_bits)));
    let points = mesh.points.iter().map(|point| {
        let point = stretch.map_or(*point, |stretch| stretch * *point);
        vector(point)
    });
    if is_plain(mesh)
        && let Some(hull) = SharedShape::convex_hull(&points.clone().collect::<Vec<_>>())
    {
        return Some(hull);
    }
    let flags = if mesh.faces.len() < SMOOTH {
        TriMeshFlags::FIX_INTERNAL_EDGES | TriMeshFlags::DELETE_DEGENERATE_TRIANGLES
    } else {
        TriMeshFlags::empty()
    };
    SharedShape::trimesh_with_flags(points.collect(), mesh.faces.clone(), flags).ok()
}

/// The box around a thing, as a shape and its place.
fn box_around(world: &World, thing: &Thing) -> (Pose, SharedShape) {
    let (low, high) = world
        .mesh(thing.mesh)
        .points
        .iter()
        .map(|point| thing.place.transform_point3(*point))
        .fold((Vec3::MAX, Vec3::MIN), |(low, high), point| {
            (low.min(point), high.max(point))
        });
    let half = ((high - low) / 2.0).max(Vec3::splat(0.004));
    (
        Pose::from_translation(vector((low + high) / 2.0)),
        SharedShape::cuboid(half.x, half.y, half.z),
    )
}

fn wall_place(solid: &Solid) -> Pose {
    let turn = Rotation::from_rotation_y(libm::atan2f(-solid.along.y, solid.along.x));
    Pose::from_parts(vector(solid.middle), turn)
}

/// The shapes of all these, made by many threads.
fn shapes(world: &World, wanted: &[Form]) -> Vec<Option<SharedShape>> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(vec![None; wanted.len()]);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(wanted.len()) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(form) = wanted.get(i) else {
                        return;
                    };
                    let made = shape(world, *form);
                    if let Ok(mut done) = done.lock() {
                        done[i] = made;
                    }
                }
            });
        }
    });
    done.into_inner().unwrap_or_default()
}

/// The middle of something never goes through a surface, however hard it is pressed. What fell out of the
/// world, far below its `bottom`, comes back.
fn keep_in(world: &mut PhysicsWorld, loose: &Loose, before: Pose, bottom: f32) {
    let body = &world.bodies[loose.body];
    let now = *body.position();
    if now.translation.y < bottom - LOST {
        let body = &mut world.bodies[loose.body];
        body.set_position(loose.start, true);
        body.set_linvel(Vector::ZERO, true);
        return;
    }
    let own = body.mass_properties().local_mprops.local_com;
    let (from, to) = (before * own, now * own);
    let way = to - from;
    let filter = QueryFilter::new()
        .exclude_sensors()
        .groups(groups(LOOSE, SHAPES));
    let ray = Ray::new(from, way);
    if way.length() < 1e-6 || world.cast_ray(&ray, 1.0, false, filter).is_none() {
        return;
    }
    let body = &mut world.bodies[loose.body];
    body.set_position(before, true);
    let speed = body.linvel() * -0.2;
    body.set_linvel(speed, true);
}

impl Solids {
    /// Make bodies for everything in a place.
    pub fn new(place: &Place) -> Self {
        let world = &place.world;
        let mut parts = BTreeMap::new();
        for (number, part) in place.parts.iter().enumerate() {
            for thing in &part.things {
                parts.entry(*thing).or_insert(number);
            }
        }
        let on_shapes = place.walk.solids.is_empty();
        let mut solids = Self {
            world: PhysicsWorld::new(),
            walls: vec![],
            on_shapes,
            movers: BTreeMap::new(),
            loose: vec![],
            parts,
            things: vec![],
            person: RigidBodyHandle::invalid(),
            held: None,
            bottom: 0.0,
        };
        solids.world.integration_parameters.dt = STEP;
        for solid in &place.walk.solids {
            let half = solid.half.max(Vec3::splat(1e-3));
            let collider = ColliderBuilder::cuboid(half.x, half.y, half.z)
                .position(wall_place(solid))
                .collision_groups(groups(WALLS, PEOPLE));
            let handle = solids.world.insert_collider(collider, None);
            solids.walls.push((handle, *solid));
        }
        for slope in &place.walk.slopes {
            let corner = |x: bool, z: bool, down: f32| {
                let at = |far, low, high| if far { high } else { low };
                let up = at(
                    if slope.along_x { x } else { z },
                    slope.heights[0],
                    slope.heights[1],
                );
                Vector::new(
                    at(x, slope.low.x, slope.high.x),
                    up - down,
                    at(z, slope.low.y, slope.high.y),
                )
            };
            let points: Vec<Vector> = (0..8)
                .map(|i| corner(i & 1 > 0, i & 2 > 0, if i & 4 > 0 { 0.2 } else { 0.0 }))
                .collect();
            if let Some(collider) = ColliderBuilder::convex_hull(&points) {
                let collider = collider.collision_groups(groups(WALLS, PEOPLE));
                solids.world.insert_collider(collider, None);
            }
        }
        solids.add_shapes(place);
        for (number, part) in place.parts.iter().enumerate() {
            if part.kind == Kind::Loose {
                solids.add_part(world, number, &part.things, part.mass);
            }
        }
        // Someone who pushes what is loose. Where they can go is worked out with the boxes.
        let (person, _) = solids.world.insert(
            RigidBodyBuilder::kinematic_position_based(),
            ColliderBuilder::capsule_y(0.55, 0.24)
                .translation(Vector::new(0.0, 0.85, 0.0))
                .friction(0.2)
                .collision_groups(groups(PEOPLE, LOOSE)),
        );
        solids.person = person;
        // So that one can look at something before the first step.
        solids.world.detect_collisions(&(), &());
        solids
    }

    /// Bodies for all things but the loose ones.
    fn add_shapes(&mut self, place: &Place) {
        let world = &place.world;
        let mut wanted: Vec<Form> = vec![];
        let mut known: BTreeMap<Form, usize> = BTreeMap::new();
        let mut fixed = vec![];
        for (id, thing) in world.things() {
            let kind = self.parts.get(&id).map(|part| place.parts[*part].kind);
            let matter = world.matter(thing.matter);
            let is_water = place.water.as_ref().is_some_and(|water| water.thing == id);
            if kind == Some(Kind::Loose) || is_water {
                continue;
            }
            self.things.push(id);
            let data = self.things.len() as u128;
            if matches!(kind, Some(Kind::Curtain | Kind::Blind)) {
                // Cloth gives way. One can only take it.
                let (at, around) = box_around(world, thing);
                let (body, _) = self.world.insert(
                    RigidBodyBuilder::kinematic_position_based().pose(at),
                    ColliderBuilder::new(around)
                        .sensor(true)
                        .collision_groups(groups(SOFT, EYES))
                        .user_data(data),
                );
                self.movers.insert(id, body);
                continue;
            }
            // Leaves give way as well.
            if matter.cut > 0.0 || matter.thin && matter.through.luminance() > 0.0 {
                self.things.pop();
                continue;
            }
            let (at, stretch) = split(thing.place);
            let form = Form {
                mesh: thing.mesh,
                stretch: stretch.map(|m| m.to_cols_array().map(f32::to_bits)),
            };
            let number = *known.entry(form).or_insert_with(|| {
                wanted.push(form);
                wanted.len() - 1
            });
            fixed.push((id, at, number, kind, data));
        }
        let made = shapes(world, &wanted);
        for (id, at, number, kind, data) in fixed {
            let Some(shape) = made[number].clone() else {
                continue;
            };
            self.bottom = self.bottom.min(shape.compute_aabb(&at).mins.y);
            let meets = if self.on_shapes { ALL } else { LOOSE | EYES };
            let collider = ColliderBuilder::new(shape)
                .friction(0.6)
                .collision_groups(groups(SHAPES, meets))
                .user_data(data);
            if matches!(
                kind,
                Some(Kind::Door | Kind::Window | Kind::Shutter | Kind::Slats)
            ) {
                let body = RigidBodyBuilder::kinematic_position_based().pose(at);
                let (body, _) = self.world.insert(body, collider);
                self.movers.insert(id, body);
            } else {
                self.world.insert_collider(collider.position(at), None);
            }
        }
    }

    /// A body for a loose part of the place.
    fn add_part(&mut self, world: &World, part: usize, things: &[ThingId], mass: f32) {
        let Some(first) = things.first().and_then(|id| world.thing(*id)) else {
            return;
        };
        let start = split(first.place).0;
        let from = place_of(&start).inverse();
        let things: Vec<(ThingId, Affine3A)> = things
            .iter()
            .filter_map(|id| Some((*id, from * world.thing(*id)?.place)))
            .collect();
        let points: Vec<Vector> = things
            .iter()
            .filter_map(|(id, own)| Some((world.thing(*id)?.mesh, own)))
            .flat_map(|(mesh, own)| {
                let points = &world.mesh(mesh).points;
                points
                    .iter()
                    .map(move |point| vector(own.transform_point3(*point)))
            })
            .collect();
        let Some(collider) = ColliderBuilder::convex_hull(&points) else {
            return;
        };
        let body = RigidBodyBuilder::dynamic().pose(start).sleeping(true);
        self.add_loose(body, collider.friction(0.5).mass(mass), things, Some(part));
    }

    fn add_loose(
        &mut self,
        body: RigidBodyBuilder,
        collider: ColliderBuilder,
        things: Vec<(ThingId, Affine3A)>,
        part: Option<usize>,
    ) -> RigidBodyHandle {
        // The air slows light things down.
        let body = body
            .linear_damping(0.02)
            .angular_damping(0.3)
            .ccd_enabled(true);
        let start = body.position;
        let collider = collider.collision_groups(groups(LOOSE, ALL)).build();
        let volume = collider.shape().mass_properties(1.0).mass();
        let (body, collider) = self.world.insert(body, collider);
        self.loose.push(Loose {
            body,
            collider,
            things,
            part,
            start,
            volume,
        });
        body
    }

    /// Throw a ball in.
    pub fn throw(
        &mut self,
        thing: ThingId,
        (radius, mass, bounce): (f32, f32, f32),
        at: Vec3,
        speed: Vec3,
    ) {
        let body = RigidBodyBuilder::dynamic()
            .translation(vector(at))
            .linvel(vector(speed));
        let collider = ColliderBuilder::ball(radius)
            .mass(mass)
            .friction(0.5)
            .restitution(bounce)
            .restitution_combine_rule(CoefficientCombineRule::Max);
        self.add_loose(body, collider, vec![(thing, Affine3A::IDENTITY)], None);
    }

    /// Balls that were thrown in.
    pub fn balls(&self) -> usize {
        self.loose.iter().filter(|it| it.part.is_none()).count()
    }

    /// Take the oldest ball away, and say which thing it was.
    pub fn take_away(&mut self) -> Option<ThingId> {
        let i = self.loose.iter().position(|it| it.part.is_none())?;
        let ball = self.loose.remove(i);
        if self.held == Some(ball.body) {
            self.held = None;
        }
        self.world.remove_body(ball.body);
        ball.things.first().map(|(thing, _)| *thing)
    }

    /// Put everything loose back to where it was.
    pub fn reset(&mut self, world: &mut World) {
        self.held = None;
        for loose in &self.loose {
            let body = &mut self.world.bodies[loose.body];
            body.set_position(loose.start, false);
            body.set_linvel(Vector::ZERO, false);
            body.set_angvel(Default::default(), false);
            body.sleep();
            let to = place_of(&loose.start);
            for (thing, own) in &loose.things {
                world.move_thing(*thing, to * *own);
            }
            self.world.colliders[loose.collider].set_collision_groups(groups(LOOSE, ALL));
        }
    }

    /// Bring the bodies to where a part of the place has moved its things. At once, or within the next step.
    pub fn follow(&mut self, place: &Place, part: usize, at_once: bool) {
        for thing in place.moved_by(part) {
            let Some(body) = self.movers.get(&thing) else {
                continue;
            };
            let Some(it) = place.world.thing(thing) else {
                continue;
            };
            let body = &mut self.world.bodies[*body];
            let kind = self.parts.get(&thing).map(|part| place.parts[*part].kind);
            let to = if matches!(kind, Some(Kind::Curtain | Kind::Blind)) {
                let (to, around) = box_around(&place.world, it);
                if let Some(collider) = body.colliders().first() {
                    self.world.colliders[*collider].set_shape(around);
                }
                to
            } else {
                split(it.place).0
            };
            if at_once {
                body.set_position(to, true);
            } else {
                body.set_next_kinematic_position(to);
            }
        }
        for ((handle, known), solid) in self.walls.iter_mut().zip(&place.walk.solids) {
            if known != solid {
                *known = *solid;
                self.world.colliders[*handle].set_position(wall_place(solid));
            }
        }
    }

    /// Whether one of the boxes that a part would move is where a person stands.
    pub fn is_in_the_way(&self, place: &Place, feet: Vec3, tall: f32) -> bool {
        let person = Capsule::new_y((tall / 2.0 - 0.24).max(0.01), 0.24);
        let at = Pose::from_translation(vector(feet + Vec3::Y * (tall / 2.0 + 0.02)));
        self.walls
            .iter()
            .zip(&place.walk.solids)
            .filter(|((_, known), solid)| known != *solid)
            .any(|(_, solid)| {
                let half = solid.half;
                let leaf = Cuboid::new(Vector::new(half.x, half.y, half.z));
                intersection_test(&wall_place(solid), &leaf, &at, &person)
                    .is_ok_and(|test| test.intersecting)
            })
    }

    /// Where someone can go.
    pub fn ways(&self) -> QueryPipeline<'_> {
        let meets = if self.on_shapes {
            WALLS | SHAPES
        } else {
            WALLS
        };
        let filter = QueryFilter::new()
            .exclude_sensors()
            .groups(groups(PEOPLE, meets));
        self.world.query_pipeline_with_filter(filter)
    }

    /// What is there in a direction.
    pub fn look(&self, from: Vec3, along: Vec3, reach: f32) -> Option<Seen> {
        let ray = Ray::new(vector(from), vector(along));
        let held = self.held;
        let is_other =
            |_: ColliderHandle, collider: &Collider| held.is_none() || collider.parent() != held;
        let filter = QueryFilter::new()
            .groups(groups(EYES, SHAPES | LOOSE | SOFT))
            .predicate(&is_other);
        let (handle, far) = self.world.cast_ray(&ray, reach, false, filter)?;
        let loose = self.loose.iter().find(|loose| loose.collider == handle);
        let number = self.world.colliders[handle].user_data as usize;
        Some(Seen {
            far,
            part: match loose {
                Some(loose) => loose.part,
                None => {
                    let thing = self.things.get(number.wrapping_sub(1))?;
                    self.parts.get(thing).copied()
                }
            },
            loose: loose.map(|loose| loose.body),
        })
    }

    /// Take something loose, unless it is too heavy. Says whether that worked.
    pub fn take(&mut self, body: RigidBodyHandle) -> bool {
        const STRONG: f32 = 25.0;
        let Some(loose) = self.loose.iter().find(|loose| loose.body == body) else {
            return false;
        };
        if self.world.bodies[body].mass() > STRONG {
            return false;
        }
        self.world.colliders[loose.collider]
            .set_collision_groups(groups(LOOSE, SHAPES | LOOSE | EYES));
        self.world.wake_up(body, true);
        self.held = Some(body);
        true
    }

    /// Whether something is in the hands.
    pub fn holds(&self) -> bool {
        self.held.is_some()
    }

    /// Let go of what is in the hands. `along` is where it is thrown, or nothing to put it down.
    pub fn let_go(&mut self, along: Option<Vec3>) {
        // An arm gives something light about as much speed as it can have itself, and something heavy
        // about this much energy in joules.
        const ENERGY: f32 = 60.0;
        const QUICK: f32 = 11.0;
        let Some(body) = self.held.take() else {
            return;
        };
        if let Some(loose) = self.loose.iter().find(|loose| loose.body == body) {
            self.world.colliders[loose.collider].set_collision_groups(groups(LOOSE, ALL));
        }
        let body = &mut self.world.bodies[body];
        if let Some(along) = along {
            let speed = libm::sqrtf(2.0 * ENERGY / body.mass().max(0.01)).min(QUICK);
            body.set_linvel(vector(along * speed), true);
        }
    }

    /// Take one step. Someone stands at `feet`, and holds things at `hands`. Things in the world follow
    /// their bodies.
    pub fn step(
        &mut self,
        world: &mut World,
        water: Option<(&Water, f32)>,
        feet: Vec3,
        hands: Vec3,
    ) {
        self.world.bodies[self.person]
            .set_next_kinematic_position(Pose::from_translation(vector(feet)));
        if let Some(body) = self.held.map(|held| &mut self.world.bodies[held]) {
            let away = vector(hands) - body.center_of_mass();
            // Far too far: it got stuck somewhere.
            if away.length() > 1.6 {
                self.let_go(None);
            } else {
                body.set_linvel((away * 14.0).clamp_length_max(9.0), true);
                let spin = body.angvel() * 0.9;
                body.set_angvel(spin, true);
            }
        }
        if let Some((water, seconds)) = water {
            self.float(water, seconds);
        }
        let before: Vec<Pose> = self
            .loose
            .iter()
            .map(|loose| *self.world.bodies[loose.body].position())
            .collect();
        dim3::step(&mut self.world);
        for (loose, before) in self.loose.iter().zip(before) {
            if self.world.bodies[loose.body].is_sleeping() {
                continue;
            }
            keep_in(&mut self.world, loose, before, self.bottom);
            let to = place_of(self.world.bodies[loose.body].position());
            for (thing, own) in &loose.things {
                world.move_thing(*thing, to * *own);
            }
        }
    }

    /// Water lifts what is in it by the weight of the water that would be there otherwise, and slows it
    /// down. Each thing counts as a ball with its volume.
    fn float(&mut self, water: &Water, seconds: f32) {
        const DENSE: f32 = 1000.0;
        // The drag coefficient of a ball at these speeds.
        const DRAG: f32 = 0.47;
        let [low, high] = water.corners();
        for loose in &self.loose {
            let body = &mut self.world.bodies[loose.body];
            if body.is_sleeping() {
                continue;
            }
            body.reset_forces(false);
            let at = body.center_of_mass();
            if at.x < low.x || at.x > high.x || at.z < low.z || at.z > high.z || at.y < low.y {
                continue;
            }
            let radius = libm::cbrtf(loose.volume * 0.75 / std::f32::consts::PI);
            let here = ferron_light::glam::Vec2::new(at.x, at.z);
            let (up, _) = water.height(here, seconds);
            let deep = (high.y + up - (at.y - radius)).clamp(0.0, 2.0 * radius);
            if deep <= 0.0 {
                continue;
            }
            // The part of a ball below a plane (Archimedes).
            let part = deep * deep * (3.0 * radius - deep) / (4.0 * radius * radius * radius);
            let lift = Vector::Y * (9.81 * DENSE * loose.volume * part);
            let speed = body.linvel();
            let area = std::f32::consts::PI * radius * radius;
            let drag = speed * (-0.5 * DENSE * DRAG * area * part * speed.length());
            // Never so much that it turns around within a step.
            let most = body.mass() * speed.length() / STEP * 0.5;
            body.add_force(lift + drag.clamp_length_max(most), false);
            let spin = body.angvel() * (1.0 - 3.0 * part * STEP);
            body.set_angvel(spin, false);
        }
    }

    /// Where everything loose is, for tests.
    pub fn places(&self) -> impl Iterator<Item = (Option<usize>, Vec3)> {
        self.loose.iter().map(|loose| {
            let at = self.world.bodies[loose.body].translation();
            (loose.part, Vec3::from_array(at.to_array()))
        })
    }
}
