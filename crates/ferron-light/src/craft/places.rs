//! Places to walk through: a [`house`], a [`street`] at night, a [`hall`], the church of an abbey, and
//! a small [`room`]. Each is a function that returns the world, where to begin, where one can walk, and
//! what one can switch, open or take.

mod building;
mod hall;
mod house;
mod land;
mod room;
mod skies;
mod street;
mod walk;
mod water;

use glam::{Affine3A, Quat, Vec2, Vec3};

use crate::craft::fittings::blind_places;
use crate::craft::kit::{Assembly, Kit};
use crate::craft::lamps::Lamp;
use crate::craft::{Skin, Surface};
use crate::{Bands, Eye, LightError, Matter, MatterId, Mesh, ThingId, World};

pub use hall::hall;
pub use house::{Hour, house};
pub use room::room;
pub use skies::{clear_sky, moonlit_sky};
pub use street::street;
pub use walk::{EYES, Slope, Solid, TALL, Walk};
pub use water::Water;

/// What a [`Part`] is, and what its amount means.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// From 0 for dark to 1 for its full light.
    Lamp,
    /// From 0 for closed to 1 for open.
    Door,
    /// A window that opens, from 0 to 1.
    Window,
    /// Leaves before a window, from 0 for closed to 1 for open.
    Shutter,
    /// Slats of shutters or blinds that turn, from 0 for flat to 1 for closed.
    Slats,
    /// From 0 for down to 1 for pulled up.
    Blind,
    /// From 0 for drawn over the window to 1 for open.
    Curtain,
    /// Something to take and to throw. It has no amount.
    Loose,
}

/// Something that one can change.
#[derive(Clone, Debug)]
pub struct Part {
    /// What it is called, such as "desk lamp".
    pub name: String,
    /// What it is.
    pub kind: Kind,
    /// The things that belong to it.
    pub things: Vec<ThingId>,
    /// Its middle when the place was made.
    pub at: Vec3,
    /// How it is now: see [`Kind`].
    pub amount: f32,
    /// Its mass in kilograms, for what is loose.
    pub mass: f32,
    /// Its width, height and depth, for what is loose. Its things have their origin in the middle of
    /// its lower side.
    pub size: Vec3,
    glows: Vec<(MatterId, Matter)>,
    moving: Vec<usize>,
}

/// How things move together.
#[derive(Clone, Debug)]
enum Way {
    /// Around a hinge along `y`, between two angles in degrees.
    Turn { closed: f32, open: f32 },
    /// Pushed together along `x`, towards the hinge.
    Gather,
    /// Pulled up: a blind for a window of this size.
    Lift(Vec2),
}

#[derive(Clone, Debug)]
struct Moving {
    way: Way,
    hinge: Affine3A,
    /// Things with their places as seen from the hinge.
    things: Vec<(ThingId, Affine3A)>,
    /// The same for slats, which also turn around `x`.
    slats: Vec<(ThingId, Affine3A)>,
    open: f32,
    slant: f32,
    /// A box in the way of people, with its middle as seen from the hinge.
    solid: Option<(usize, Vec3)>,
}

/// Slats go from lying flat to this many degrees.
const SLANT: f32 = 68.0;

impl Moving {
    /// Where everything is now.
    fn places(&self) -> Vec<(ThingId, Affine3A)> {
        let to = match self.way {
            Way::Turn { closed, open } => {
                let degrees = closed + (open - closed) * self.open;
                self.hinge * Affine3A::from_rotation_y(degrees.to_radians())
            }
            Way::Gather => {
                self.hinge * Affine3A::from_scale(Vec3::new(1.0 - 0.74 * self.open, 1.0, 1.0))
            }
            Way::Lift(size) => {
                return blind_places(size, SLANT * self.slant, self.open)
                    .into_iter()
                    .zip(&self.slats)
                    .map(|(place, (thing, _))| (*thing, self.hinge * place))
                    .collect();
            }
        };
        let slant = Affine3A::from_rotation_x((SLANT * self.slant).to_radians());
        let things = self.things.iter().map(|(thing, own)| (*thing, to * *own));
        let slats = self
            .slats
            .iter()
            .map(|(thing, own)| (*thing, to * *own * slant));
        things.chain(slats).collect()
    }
}

/// A place to look at from everywhere. See [`house`].
#[derive(Clone, Debug)]
pub struct Place {
    /// Everything that light can meet.
    pub world: World,
    /// Where a visit begins.
    pub eye: Eye,
    /// The luminance in cd/m² that looks white at first.
    pub white: f32,
    /// The colour of light that looks white to an eye that has got used to the place. Cameras call it
    /// white balance.
    pub tint: Bands,
    /// Where one can walk.
    pub walk: Walk,
    /// What one can change.
    pub parts: Vec<Part>,
    /// Water that moves.
    pub water: Option<Water>,
    /// Good places for pictures, by name.
    pub views: Vec<(&'static str, Eye)>,
    moving: Vec<Moving>,
}

impl Place {
    /// A world from somewhere else, such as a file, without anything to switch. See the fields for `eye`
    /// and `white`.
    pub fn of_world(world: World, eye: Eye, white: f32) -> Self {
        Self {
            world,
            eye,
            white,
            tint: Bands::of_light(crate::daylight),
            walk: Walk::default(),
            parts: vec![],
            water: None,
            views: vec![],
            moving: vec![],
        }
    }

    /// The number of a part by its name.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.parts.iter().position(|part| part.name == name)
    }

    /// The part that a thing belongs to.
    pub fn part_of(&self, thing: ThingId) -> Option<usize> {
        self.parts
            .iter()
            .position(|part| part.things.contains(&thing))
    }

    /// Switch, open or turn a part: see [`Kind`] for what `amount` means. What is loose stays as it
    /// is: move it with [`World::move_thing`].
    ///
    /// # Panics
    ///
    /// Panics if there is no part with this number.
    pub fn set(&mut self, part: usize, amount: f32) {
        let amount = amount.clamp(0.0, 1.0);
        let part = &mut self.parts[part];
        if part.kind == Kind::Loose || part.amount == amount {
            return;
        }
        part.amount = amount;
        for (id, matter) in &part.glows {
            let glow = matter.glow * amount;
            self.world.set_matter(*id, Matter { glow, ..*matter });
        }
        for i in &part.moving {
            let moving = &mut self.moving[*i];
            if part.kind == Kind::Slats {
                moving.slant = amount;
            } else {
                moving.open = amount;
            }
            for (thing, place) in moving.places() {
                self.world.move_thing(thing, place);
            }
            if let (Some((solid, middle)), Way::Turn { closed, open }) =
                (&moving.solid, &moving.way)
            {
                let turn = Affine3A::from_rotation_y(
                    (closed + (open - closed) * moving.open).to_radians(),
                );
                self.walk.solids[*solid].put(moving.hinge * turn, *middle);
            }
        }
    }

    /// All things that move when this part does. The slats of a shutter move with it, although they are a part
    /// of their own.
    pub fn moved_by(&self, part: usize) -> Vec<ThingId> {
        self.parts[part]
            .moving
            .iter()
            .flat_map(|i| {
                let moving = &self.moving[*i];
                moving.things.iter().chain(&moving.slats)
            })
            .map(|(thing, _)| *thing)
            .collect()
    }

    /// All triangles in the world, where copies count as often as they are there, those that take
    /// memory, and all things.
    pub fn counts(&self) -> [usize; 3] {
        let of = |mesh: &Mesh| mesh.faces.len();
        let things = || self.world.things.iter().flatten();
        [
            things()
                .map(|thing| of(&self.world.meshes[thing.mesh.0 as usize]))
                .sum(),
            self.world.meshes.iter().map(of).sum(),
            things().count(),
        ]
    }
}

/// Puts a place together.
#[derive(Default)]
struct Site {
    kit: Kit,
    parts: Vec<Part>,
    moving: Vec<Moving>,
    walk: Walk,
}

impl Site {
    fn part(&mut self, name: &str, kind: Kind, at: Vec3, amount: f32) -> &mut Part {
        self.parts.push(Part {
            name: name.into(),
            kind,
            things: vec![],
            at,
            amount,
            mass: 0.0,
            size: Vec3::ZERO,
            glows: vec![],
            moving: vec![],
        });
        let last = self.parts.len() - 1;
        &mut self.parts[last]
    }

    /// A lamp with a shape that shines at each of its lights, and gives `lumens` in all.
    fn lamp(
        &mut self,
        name: &str,
        lamp: Lamp,
        (shape, light, lumens): (Mesh, Bands, f32),
        place: Affine3A,
    ) -> Result<(), LightError> {
        let area = shape.area() * lamp.lights.len() as f32;
        let mut things = self.kit.build(lamp.body, place)?;
        let middle = lamp
            .lights
            .iter()
            .map(|light| Vec3::from((place * *light).translation))
            .sum::<Vec3>()
            / lamp.lights.len() as f32;
        things.extend(self.glow(
            name,
            (shape, lamp.lights, area),
            (light, lumens),
            place,
            middle,
        )?);
        let last = self.parts.len() - 1;
        self.parts[last].things = things;
        Ok(())
    }

    /// Shapes that shine without anything around them.
    fn glow(
        &mut self,
        name: &str,
        (shape, lights, area): (Mesh, Vec<Affine3A>, f32),
        (light, lumens): (Bands, f32),
        place: Affine3A,
        middle: Vec3,
    ) -> Result<Vec<ThingId>, LightError> {
        let matter = Matter::lamp(light, lumens, area);
        let skin = self.kit.plain(matter);
        let mut shapes = Assembly::new();
        shapes.copies(skin, shape, lights);
        let things = self.kit.build(shapes, place)?;
        let part = self.part(name, Kind::Lamp, middle, 1.0);
        part.glows.push((skin.matter, matter));
        part.things.clone_from(&things);
        Ok(things)
    }

    /// Something that turns around `y` at `hinge`, by `closed` to `open` degrees. `solid` is a box in
    /// the way of people. It belongs to the part with this name, which may have several.
    fn hinged(
        &mut self,
        (name, kind): (&str, Kind),
        assembly: Assembly,
        slats: Option<Assembly>,
        hinge: Affine3A,
        (closed, open): (f32, f32),
        solid: Option<Vec3>,
    ) -> Result<(), LightError> {
        let mut own = |assembly: Assembly| -> Result<Vec<(ThingId, Affine3A)>, LightError> {
            let things = self.kit.build(assembly, Affine3A::IDENTITY)?;
            Ok(things
                .into_iter()
                .filter_map(|id| self.kit.world.thing(id).map(|thing| (id, thing.place)))
                .collect())
        };
        let things = own(assembly)?;
        let slats = slats.map(own).transpose()?.unwrap_or_default();
        let solid = solid.map(|size| {
            let middle = Vec3::new(size.x / 2.0, size.y / 2.0, 0.0);
            self.walk.solids.push(Solid::new(middle, size));
            (self.walk.solids.len() - 1, middle)
        });
        self.moves(
            (name, kind),
            Moving {
                way: Way::Turn { closed, open },
                hinge,
                things,
                slats,
                open: 0.0,
                slant: 0.35,
                solid,
            },
        );
        Ok(())
    }

    fn moves(&mut self, (name, kind): (&str, Kind), moving: Moving) {
        let at = Vec3::from(moving.hinge.translation);
        let number = self.moving.len();
        let places = moving.places();
        for (thing, place) in &places {
            self.kit.world.move_thing(*thing, *place);
        }
        if let (Some((solid, middle)), Way::Turn { closed, .. }) = (&moving.solid, &moving.way) {
            self.walk.solids[*solid].put(
                moving.hinge * Affine3A::from_rotation_y(closed.to_radians()),
                *middle,
            );
        }
        let slats: Vec<ThingId> = moving.slats.iter().map(|(thing, _)| *thing).collect();
        let things: Vec<ThingId> = moving.things.iter().map(|(thing, _)| *thing).collect();
        let slant = moving.slant;
        self.moving.push(moving);
        let i = self
            .parts
            .iter()
            .position(|part| part.name == name)
            .unwrap_or_else(|| {
                self.part(name, kind, at, 0.0);
                self.parts.len() - 1
            });
        self.parts[i].things.extend(&things);
        self.parts[i].moving.push(number);
        if !slats.is_empty() {
            let name = format!("{name}: slats");
            let i = self
                .parts
                .iter()
                .position(|part| part.name == name)
                .unwrap_or_else(|| {
                    self.part(&name, Kind::Slats, at, slant);
                    self.parts.len() - 1
                });
            self.parts[i].things.extend(&slats);
            self.parts[i].moving.push(number);
        }
    }

    /// A curtain whose rings are on a rod at `hinge`. It hangs to the right of it, and is pushed
    /// together to the left.
    fn curtain(
        &mut self,
        name: &str,
        skin: Skin,
        mesh: Mesh,
        hinge: Affine3A,
    ) -> Result<(), LightError> {
        let thing = self.kit.set(skin, mesh, hinge)?;
        self.moves(
            (name, Kind::Curtain),
            Moving {
                way: Way::Gather,
                hinge,
                things: vec![(thing, Affine3A::IDENTITY)],
                slats: vec![],
                open: 0.0,
                slant: 0.0,
                solid: None,
            },
        );
        Ok(())
    }

    /// Something that can be taken and thrown. Its origin is in the middle of its lower side.
    fn loose(
        &mut self,
        name: &str,
        assembly: Assembly,
        place: Affine3A,
        mass: f32,
        size: Vec3,
    ) -> Result<(), LightError> {
        let things = self.kit.build(assembly, place)?;
        let part = self.part(name, Kind::Loose, place.translation.into(), 0.0);
        part.things = things;
        part.mass = mass;
        part.size = size;
        Ok(())
    }

    /// A box that one can't walk through, between two corners.
    fn solid(&mut self, low: Vec3, high: Vec3) {
        self.walk.solids.push(Solid::between(low, high));
    }

    /// The place, with everything set as the names and amounts say.
    fn finish(self, eye: Eye, white: f32, amounts: &[(&str, f32)]) -> Place {
        let mut place = Place {
            world: self.kit.world,
            eye,
            white,
            tint: Bands::of_light(crate::daylight),
            walk: self.walk,
            parts: self.parts,
            water: None,
            views: vec![],
            moving: self.moving,
        };
        for (name, amount) in amounts {
            let numbers: Vec<usize> = (0..place.parts.len())
                .filter(|i| {
                    place.parts[*i].name.starts_with(name) && place.parts[*i].kind != Kind::Slats
                })
                .collect();
            debug_assert!(!numbers.is_empty(), "there is no {name}");
            for i in numbers {
                place.set(i, *amount);
            }
        }
        place
    }
}

/// Make many surfaces at the same time and add them in their order.
fn skins<const N: usize>(
    kit: &mut Kit,
    make: [Box<dyn Fn() -> Surface + Send + Sync>; N],
) -> Result<[Skin; N], LightError> {
    let made: Vec<Surface> = std::thread::scope(|scope| {
        let threads: Vec<_> = make.iter().map(|make| scope.spawn(make)).collect();
        threads
            .into_iter()
            .map(|thread| match thread.join() {
                Ok(surface) => surface,
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect()
    });
    let mut skins = [Skin {
        matter: MatterId(0),
        metres: Vec2::ONE,
    }; N];
    for (skin, surface) in skins.iter_mut().zip(made) {
        *skin = kit.skin(surface)?;
    }
    Ok(skins)
}

/// A turn around `x` after one around `y`, both in degrees, at a place.
fn leaning(at: Vec3, turn: f32, lean: f32) -> Affine3A {
    Affine3A::from_rotation_translation(
        Quat::from_rotation_y(turn.to_radians()) * Quat::from_rotation_x(lean.to_radians()),
        at,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::craft::check::{gains, world_faults};

    fn is_whole(place: &Place) {
        let mut faults = world_faults(&place.world);
        faults.extend(gains(&place.world));
        assert!(
            faults.is_empty(),
            "{} faults:\n{}",
            faults.len(),
            faults[..faults.len().min(150)].join("\n")
        );
    }

    #[test]
    fn the_room_is_whole_and_its_parts_move() {
        let mut place = room().unwrap();
        is_whole(&place);
        for name in ["door", "shutters", "ceiling lamp", "desk lamp", "crate"] {
            assert!(place.find(name).is_some(), "there is no {name}");
        }
        // The door is in the way as long as it is closed.
        let door = place.find("door").unwrap();
        let walk = |place: &Place| {
            place
                .walk
                .step(Vec3::new(-2.0, 0.0, -1.05), Vec2::new(-1.2, 0.0))
        };
        assert!(walk(&place).x > -2.5);
        let moved = place.moved_by(door);
        let before = *place.world.thing(moved[0]).unwrap();
        place.set(door, 1.0);
        assert_ne!(*place.world.thing(moved[0]).unwrap(), before);
        assert!(walk(&place).x < -3.0, "{}", walk(&place));
    }

    /// Whether two places are the same, except for what the graphics card has to know.
    fn same(a: &World, b: &World) -> bool {
        a.meshes == b.meshes
            && a.matters == b.matters
            && a.things == b.things
            && a.pictures == b.pictures
            && a.sky() == b.sky()
    }

    /// Where someone gets to who tries all ways from the start: squares of 25 cm.
    fn reached(place: &Place) -> BTreeSet<[i32; 3]> {
        let square = |p: Vec3| (p * Vec3::new(4.0, 2.0, 4.0)).round().as_ivec3().to_array();
        let start = place.eye.at - Vec3::Y * EYES;
        let mut seen = BTreeSet::from([square(start)]);
        let mut open = vec![start];
        while let Some(at) = open.pop() {
            for (x, z) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                let next = place.walk.step(at, Vec2::new(x, z) * 0.25);
                if next.abs().max_element() < 40.0 && seen.insert(square(next)) {
                    open.push(next);
                }
            }
        }
        seen
    }

    /// Everything that has to be true for a place that someone visits. With all doors open, one has to get
    /// to these spots.
    fn is_ready(make: impl Fn(u32) -> Place + Sync, spots: &[(&str, [f32; 3])]) {
        let (mut place, again, other) = std::thread::scope(|scope| {
            let again = scope.spawn(|| make(1));
            let other = scope.spawn(|| make(2));
            (make(1), again.join().unwrap(), other.join().unwrap())
        });
        is_whole(&place);
        assert!(same(&place.world, &again.world), "the seed isn't all");
        assert!(place.world.meshes != other.world.meshes);
        assert!(place.world.pictures != other.world.pictures);
        let names: BTreeSet<&String> = place.parts.iter().map(|part| &part.name).collect();
        assert_eq!(names.len(), place.parts.len(), "two parts have one name");
        // Everything moves or glows, and goes back.
        let first: Vec<f32> = place.parts.iter().map(|part| part.amount).collect();
        for (i, amount) in first.iter().enumerate() {
            if place.parts[i].kind == Kind::Loose {
                continue;
            }
            place.set(i, if *amount > 0.5 { 0.0 } else { 1.0 });
            assert!(
                place.world.things != again.world.things
                    || place.world.matters != again.world.matters,
                "nothing happens with {}",
                place.parts[i].name
            );
            place.set(i, *amount);
            assert!(place.world.things == again.world.things);
            assert!(place.world.matters == again.world.matters);
        }
        for i in 0..place.parts.len() {
            if place.parts[i].kind == Kind::Door {
                place.set(i, 1.0);
            }
        }
        let reached = reached(&place);
        for (name, [x, y, z]) in spots {
            let near = reached.iter().any(|p| {
                let p = Vec3::from(p.map(|v| v as f32)) / Vec3::new(4.0, 2.0, 4.0);
                p.distance(Vec3::new(*x, *y, *z)) < 0.6
            });
            assert!(near, "one doesn't get to {name}");
        }
        for part in &place.parts {
            let far = part.at.abs().max_element();
            assert!(far < 60.0, "{} is far away", part.name);
        }
    }

    #[test]
    fn the_house_is_ready() {
        is_ready(
            |seed| house(Hour::Day, seed).unwrap(),
            &[
                ("the fireplace", [-5.2, 0.0, 2.6]),
                ("the stove", [4.0, 0.0, 1.4]),
                ("the front door", [-1.2, 0.0, -4.2]),
                ("the study", [-3.0, 3.15, 1.8]),
                ("the bathroom", [3.0, 3.15, 1.6]),
                ("the terrace", [2.5, 0.0, 6.5]),
                ("the other side of the pool", [-3.0, 0.0, 11.5]),
                ("the way to the house", [-1.2, 0.0, -12.0]),
            ],
        );
    }

    #[test]
    fn the_hall_is_ready() {
        is_ready(
            |seed| hall(Hour::Day, seed).unwrap(),
            &[
                ("the north aisle", [-7.8, 0.0, -18.0]),
                ("the south aisle", [7.8, 0.0, -18.0]),
                ("the choir", [0.0, 0.5, -28.0]),
                ("the outside", [0.0, 0.0, 6.0]),
            ],
        );
    }

    #[test]
    fn the_street_is_ready() {
        is_ready(
            |seed| street(seed).unwrap(),
            &[
                ("the bar", [-8.0, 0.0, 7.0]),
                ("the lobby", [-8.0, 0.0, -4.0]),
                ("the bridge", [0.0, 0.0, 20.0]),
                ("the cinema", [0.0, 0.0, -14.0]),
            ],
        );
    }
}
