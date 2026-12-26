//! Things with several materials, and how they get into a world.

use std::collections::BTreeMap;

use glam::{Affine3A, Quat, Vec2, Vec3};

use crate::craft::{Skin, Surface};
use crate::{Bands, LightError, Matter, MatterId, Mesh, MeshId, Thing, ThingId, World};

/// A place without a turn.
pub fn at(x: f32, y: f32, z: f32) -> Affine3A {
    Affine3A::from_translation(Vec3::new(x, y, z))
}

/// A place, turned around the vertical axis by so many degrees to the left.
pub fn turned(x: f32, y: f32, z: f32, degrees: f32) -> Affine3A {
    Affine3A::from_rotation_translation(
        Quat::from_rotation_y(degrees.to_radians()),
        Vec3::new(x, y, z),
    )
}

/// Shapes with the surfaces that they are made of, such as a chair with its legs and its cushion.
#[derive(Clone, Debug, Default)]
pub struct Assembly {
    parts: Vec<(Skin, Vec<Mesh>)>,
    copies: Vec<(Skin, Mesh, Vec<Affine3A>)>,
}

impl Assembly {
    /// Nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a shape. All that have the same skin become one thing.
    pub fn add(&mut self, skin: Skin, mesh: Mesh) -> &mut Self {
        match self.parts.iter_mut().find(|(other, _)| *other == skin) {
            Some((_, meshes)) => meshes.push(mesh),
            None => self.parts.push((skin, vec![mesh])),
        }
        self
    }

    /// Add many copies of a shape, which take the room of one.
    pub fn copies(&mut self, skin: Skin, mesh: Mesh, places: Vec<Affine3A>) -> &mut Self {
        self.copies.push((skin, mesh, places));
        self
    }

    /// The same somewhere else.
    pub fn moved_by(self, place: Affine3A) -> Self {
        let mut all = Self::new();
        all.include(self, place);
        all
    }

    /// Add another one at a place in this.
    pub fn include(&mut self, other: Self, place: Affine3A) -> &mut Self {
        for (skin, meshes) in other.parts {
            for mesh in meshes {
                self.add(skin, mesh.placed(place));
            }
        }
        for (skin, mesh, places) in other.copies {
            self.copies
                .push((skin, mesh, places.iter().map(|p| place * *p).collect()));
        }
        self
    }
}

/// Things that are in a world and wait for their places. It can be put anywhere, any number of times.
#[derive(Clone, Debug, Default)]
pub struct Model(Vec<(MeshId, MatterId, Affine3A)>);

impl Model {
    /// The shape and the material of the first part.
    pub fn first(&self) -> (MeshId, MatterId) {
        (self.0[0].0, self.0[0].1)
    }
}

/// Puts things into a world. A shape that comes a second time takes no more room.
#[derive(Clone, Debug, Default)]
pub struct Kit {
    /// The world so far.
    pub world: World,
    /// The shapes by a number that follows from their corners.
    known: BTreeMap<u64, Vec<MeshId>>,
}

/// A number that two shapes only share if they are most probably the same (FNV-1a, by words).
fn number_of(mesh: &Mesh) -> u64 {
    let mut number = 0xcbf2_9ce4_8422_2325_u64 ^ mesh.faces.len() as u64;
    for point in &mesh.points {
        for side in point.to_array() {
            number = (number ^ u64::from(side.to_bits())).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    number
}

impl Kit {
    fn shape(&mut self, mesh: Mesh) -> Result<MeshId, LightError> {
        let mesh = mesh.complete()?;
        let number = number_of(&mesh);
        let known = self.known.entry(number).or_default();
        if let Some(same) = known
            .iter()
            .find(|id| self.world.meshes[id.0 as usize] == mesh)
        {
            return Ok(*same);
        }
        let id = self.world.add_mesh(mesh)?;
        known.push(id);
        Ok(id)
    }

    /// Take the pictures of a surface.
    ///
    /// # Errors
    ///
    /// See [`Surface::add_to`].
    pub fn skin(&mut self, surface: Surface) -> Result<Skin, LightError> {
        surface.add_to(&mut self.world)
    }

    /// A material without pictures.
    pub fn plain(&mut self, matter: Matter) -> Skin {
        Skin {
            matter: self.world.add_matter(matter),
            metres: Vec2::ONE,
        }
    }

    /// A material for a lamp of this shape that sends out so many lumens. See [`Matter::lamp`].
    pub fn lamp(&mut self, light: Bands, lumens: f32, shape: &Mesh) -> Skin {
        self.plain(Matter::lamp(light, lumens, shape.area()))
    }

    /// The same pictures with other numbers, such as another roughness.
    pub fn like(&mut self, skin: Skin, change: impl Fn(Matter) -> Matter) -> Skin {
        let matter = change(*self.world.matter(skin.matter));
        Skin {
            matter: self.world.add_matter(matter),
            ..skin
        }
    }

    /// Bring over the shapes of an assembly.
    ///
    /// # Errors
    ///
    /// See [`World::add_mesh`].
    pub fn model(&mut self, assembly: Assembly) -> Result<Model, LightError> {
        let mut model = vec![];
        for (skin, meshes) in assembly.parts {
            let mesh = self.shape(Mesh::joined(meshes).for_skin(&skin))?;
            model.push((mesh, skin.matter, Affine3A::IDENTITY));
        }
        for (skin, mesh, places) in assembly.copies {
            let mesh = self.shape(mesh.for_skin(&skin))?;
            model.extend(places.into_iter().map(|place| (mesh, skin.matter, place)));
        }
        Ok(Model(model))
    }

    /// How many triangles there are in the world, where copies count as often as they are there.
    pub fn triangles(&self) -> usize {
        self.world
            .things
            .iter()
            .flatten()
            .map(|thing| self.world.meshes[thing.mesh.0 as usize].faces.len())
            .sum()
    }

    /// Put it somewhere.
    pub fn put(&mut self, model: &Model, place: Affine3A) -> Vec<ThingId> {
        model
            .0
            .iter()
            .map(|(mesh, matter, own)| {
                self.world.add_thing(Thing {
                    mesh: *mesh,
                    matter: *matter,
                    place: place * *own,
                })
            })
            .collect()
    }

    /// Bring over an assembly and put it somewhere.
    ///
    /// # Errors
    ///
    /// See [`World::add_mesh`].
    pub fn build(
        &mut self,
        assembly: Assembly,
        place: Affine3A,
    ) -> Result<Vec<ThingId>, LightError> {
        let model = self.model(assembly)?;
        Ok(self.put(&model, place))
    }

    /// The same for one shape.
    ///
    /// # Errors
    ///
    /// See [`World::add_mesh`].
    pub fn set(&mut self, skin: Skin, mesh: Mesh, place: Affine3A) -> Result<ThingId, LightError> {
        let mesh = self.shape(mesh.for_skin(&skin))?;
        Ok(self.world.add_thing(Thing {
            mesh,
            matter: skin.matter,
            place,
        }))
    }
}
