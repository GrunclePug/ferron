//! Worlds and things from files in glTF 2.0, the format in which modelling programs save them.
//!
//! [`Model::open`] reads a file, [`Model::put`] puts it into a [`World`], and [`Placed`] moves it there. Nothing in
//! a file is trusted: what doesn't fit together is an error that says what is wrong.

mod data;
mod json;
mod matters;
mod motion;
mod pictures;
mod shapes;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use glam::{Affine3A, Mat3, Mat4, Quat, Vec3, Vec3A};
use thiserror::Error;

pub use motion::{Motion, Pose};

use crate::{
    Bands, Eye, LightError, Matter, MatterId, Mesh, MeshId, Picture, PictureId, Sun, Thing,
    ThingId, World,
};
use json::Root;
use shapes::{Finish, Part, Raw, Tables};

/// Why a file can't be used.
#[derive(Debug, Error)]
pub enum FileError {
    /// It can't be read from the disk.
    #[error("can't read {}: {why}", path.display())]
    Read {
        /// The file.
        path: PathBuf,
        /// What the system says.
        why: std::io::Error,
    },
    /// It isn't a glTF file, or not a whole one.
    #[error("this isn't a file in glTF 2.0: {0}")]
    Format(String),
    /// Its text can't be understood.
    #[error("the text of the file is wrong: {0}")]
    Text(#[from] serde_json::Error),
    /// Something in it doesn't fit together.
    #[error("{place}: {what}")]
    Broken {
        /// Where in the file.
        place: String,
        /// What is wrong there.
        what: String,
    },
    /// It can't be shown right without an extension of the format that isn't known here.
    #[error("the file needs {0}, which can't be read")]
    Needs(String),
    /// It would take too much memory.
    #[error("the file is too large: {0}")]
    TooLarge(String),
}

type Found<T> = Result<T, FileError>;

fn broken<T>(place: &str, what: impl Into<String>) -> Found<T> {
    Err(FileError::Broken {
        place: place.to_owned(),
        what: what.into(),
    })
}

/// What a file says and we can't show, each only once.
#[derive(Default)]
struct Notes(Vec<String>);

impl Notes {
    fn add(&mut self, note: String) {
        if self.0.len() < 1000 && !self.0.contains(&note) {
            self.0.push(note);
        }
    }
}

/// What a file leaves open.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// The luminance in cd/m² of a surface that shines with 1. The format says 1 cd/m², but hardly any file means
    /// that: it would be invisible in a lit room. 300 is a bright screen.
    pub glow: f32,
    /// The radius in metres of lamps. In a file they are points, and no real light comes from a point. In small
    /// models they are smaller: at most 1/500 of the size of everything together.
    pub lamp: f32,
    /// The most pixels on a side of a picture. Larger ones get smaller. 4096 is the most there can be.
    pub picture: u32,
}

impl Default for Reading {
    fn default() -> Self {
        Self {
            glow: 300.0,
            lamp: 0.03,
            picture: 4096,
        }
    }
}

/// A part of a [`Model`] that has a place: a thing, a lamp, a camera, or a group of others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct NodeId(u32);

#[derive(Clone, Debug, Default)]
struct Node {
    name: String,
    parent: Option<usize>,
    /// Numbers of shapes.
    parts: Vec<usize>,
    /// Shapes that keep their size whatever the node does.
    lamps: Vec<usize>,
    skin: Option<usize>,
    /// More than one of the same.
    copies: Vec<Affine3A>,
    sun: Option<Bands>,
    /// The angle of a camera from top to bottom.
    eye: Option<f32>,
}

#[derive(Clone, Debug)]
struct Skin {
    joints: Vec<usize>,
    binds: Vec<Affine3A>,
}

/// What is in a glTF file.
///
/// Metals, matte and glossy matter, bumps, pictures, light, glass that bends and takes light, varnish, sheets with
/// holes, lamps, cameras, motions, skins and targets all get here as far as [`Matter`] can show them.
/// [`Model::notes`] says what can't be shown.
#[derive(Clone, Debug)]
pub struct Model {
    nodes: Vec<Node>,
    /// Parents before their children.
    order: Vec<usize>,
    parts: Vec<Part>,
    /// Their pictures have the numbers of ours.
    matters: Vec<Matter>,
    pictures: Vec<Picture>,
    skins: Vec<Skin>,
    motions: Vec<Motion>,
    rest: Pose,
    notes: Vec<String>,
}

/// Extensions that are understood, or that need nothing to be done.
const KNOWN: [&str; 18] = [
    "KHR_lights_punctual",
    "KHR_materials_clearcoat",
    "KHR_materials_diffuse_transmission",
    "KHR_materials_dispersion",
    "KHR_materials_emissive_strength",
    "KHR_materials_ior",
    "KHR_materials_specular",
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_mesh_quantization",
    "KHR_node_visibility",
    "KHR_texture_transform",
    "EXT_mesh_gpu_instancing",
    // Notes about the file itself.
    "KHR_xmp",
    "KHR_xmp_json_ld",
    // These come with the same thing in the usual way, or aren't needed to see something. Where that is missing,
    // it is noticed.
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_meshopt_compression",
];

impl Model {
    /// Read a file: a `.glb`, or a `.gltf` with others beside it.
    ///
    /// # Errors
    ///
    /// If it can't be read, something in it doesn't fit together, or it needs what can't be read here.
    pub fn open(path: impl AsRef<Path>, reading: &Reading) -> Result<Self, FileError> {
        let path = path.as_ref();
        let bytes = data::read_first(path)?;
        Self::from_bytes(&bytes, path.parent(), reading)
    }

    /// The same for a file in memory. Files that belong to it are looked for in `folder`.
    ///
    /// # Errors
    ///
    /// The same as for [`Model::open`].
    pub fn from_bytes(
        bytes: &[u8],
        folder: Option<&Path>,
        reading: &Reading,
    ) -> Result<Self, FileError> {
        let (text, binary) = data::split(bytes)?;
        let text = text.strip_prefix(b"\xef\xbb\xbf").unwrap_or(text);
        let root: Root = serde_json::from_slice(text)?;
        let mut notes = Notes::default();
        check_version(&root, &mut notes)?;
        let mut data = data::Data::new(folder.map(Path::to_owned), bytes.len() as u64);
        data.load(&root, binary)?;
        let mut model = Self {
            nodes: Vec::new(),
            order: Vec::new(),
            parts: Vec::new(),
            matters: Vec::new(),
            pictures: Vec::new(),
            skins: Vec::new(),
            motions: Vec::new(),
            rest: Pose::new(&root)?,
            notes: Vec::new(),
        };
        model.read_nodes(&root, &data, &mut notes)?;
        for (i, skin) in root.skins.iter().enumerate() {
            model.skins.push(read_skin(&root, &data, i, skin)?);
        }
        for (i, animation) in root.animations.iter().enumerate() {
            let motion = motion::read(&root, &data, i, animation, &mut notes)?;
            model.motions.push(motion);
        }
        model.read_shapes(&root, data, reading, &mut notes)?;
        model.read_lamps(&root, reading, &mut notes)?;
        model.notes = notes.0;
        Ok(model)
    }

    /// What the file has and we show differently or not at all.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// The motions in the file.
    pub fn motions(&self) -> &[Motion] {
        &self.motions
    }

    /// The first node with a name.
    pub fn node(&self, name: &str) -> Option<NodeId> {
        let i = self.nodes.iter().position(|node| node.name == name)?;
        Some(NodeId(i as u32))
    }

    /// All nodes with their names, which can be empty.
    pub fn nodes(&self) -> impl Iterator<Item = (NodeId, &str)> {
        let nodes = self.nodes.iter().enumerate();
        nodes.map(|(i, node)| (NodeId(i as u32), node.name.as_str()))
    }

    /// Everything as it is without a motion.
    pub fn rest(&self) -> Pose {
        self.rest.clone()
    }

    /// Everything as it is so many seconds after the start of a motion. For one that goes on forever, give the rest
    /// of the time by [`Motion::seconds`].
    ///
    /// # Panics
    ///
    /// If there is no motion with this number.
    pub fn pose(&self, motion: usize, seconds: f32) -> Pose {
        let mut pose = self.rest();
        self.motions[motion].apply(seconds, &mut pose);
        pose
    }

    /// Where all nodes are in the world, if the model is at `place`.
    fn places(&self, pose: &Pose, place: Affine3A) -> Vec<Affine3A> {
        let mut places = vec![place; self.nodes.len()];
        for i in &self.order {
            let parent = self.nodes[*i].parent.map_or(place, |parent| places[parent]);
            places[*i] = parent * pose.step_of(*i);
        }
        places
    }

    /// Where a node is in the world, if the model is at `place`.
    pub fn place(&self, pose: &Pose, place: Affine3A, node: NodeId) -> Affine3A {
        self.places(pose, place)[node.0 as usize]
    }

    /// The cameras of the file, if the model is at `place`.
    pub fn eyes(&self, pose: &Pose, place: Affine3A) -> Vec<(NodeId, Eye)> {
        let places = self.places(pose, place);
        let nodes = self.nodes.iter().zip(places).enumerate();
        nodes
            .filter_map(|(i, (node, place))| {
                let eye = Eye {
                    at: place.translation.into(),
                    ahead: (-place.matrix3.z_axis).normalize_or_zero().into(),
                    up: place.matrix3.y_axis.normalize_or_zero().into(),
                    fov: node.eye?,
                };
                Some((NodeId(i as u32), eye))
            })
            .collect()
    }

    /// The suns of the file, for a [`Sky`](crate::Sky). They get the size of ours.
    pub fn suns(&self, pose: &Pose, place: Affine3A) -> Vec<(NodeId, Sun)> {
        let places = self.places(pose, place);
        let nodes = self.nodes.iter().zip(places).enumerate();
        nodes
            .filter_map(|(i, (node, place))| {
                let sun = Sun {
                    towards: place.matrix3.z_axis.normalize_or(Vec3::Y.into()).into(),
                    light: node.sun?,
                    radius: 0.004_65,
                };
                Some((NodeId(i as u32), sun))
            })
            .collect()
    }

    /// The box around everything, if the model is at `place`: its lowest and its highest corner. `None` if there is
    /// nothing.
    pub fn bounds(&self, pose: &Pose, place: Affine3A) -> Option<(Vec3, Vec3)> {
        let places = self.places(pose, place);
        let inside = self.places(pose, Affine3A::IDENTITY);
        let mut found: Option<(Vec3, Vec3)> = None;
        for piece in self.pieces() {
            let moved;
            let part = &self.parts[piece.part];
            let mesh = if piece.moves {
                moved = self.shape(&piece, &self.bent(&piece, pose, &inside));
                &moved
            } else {
                &part.mesh
            };
            let to = self.place_of(&piece, &places, place);
            for point in &mesh.points {
                let point = to.transform_point3(*point);
                let (low, high) = found.get_or_insert((point, point));
                (*low, *high) = (low.min(point), high.max(point));
            }
        }
        found
    }

    /// Everything that becomes a thing.
    fn pieces(&self) -> Vec<Piece> {
        let mut pieces = Vec::new();
        for i in &self.order {
            let node = &self.nodes[*i];
            for copy in &node.copies {
                for part in &node.parts {
                    let moves = self.parts[*part].moves();
                    pieces.push(Piece {
                        node: *i,
                        part: *part,
                        copy: *copy,
                        moves,
                        kind: if moves && node.skin.is_some() {
                            Kind::Skinned
                        } else {
                            Kind::Usual
                        },
                    });
                }
            }
            for part in &node.lamps {
                pieces.push(Piece {
                    node: *i,
                    part: *part,
                    copy: Affine3A::IDENTITY,
                    moves: false,
                    kind: Kind::Lamp,
                });
            }
        }
        pieces
    }

    fn place_of(&self, piece: &Piece, places: &[Affine3A], place: Affine3A) -> Affine3A {
        match piece.kind {
            Kind::Usual => with_size(places[piece.node] * piece.copy),
            // The joints say where it is.
            Kind::Skinned => place,
            Kind::Lamp => {
                let (_, turn, at) = places[piece.node].to_scale_rotation_translation();
                let turn = if turn.is_finite() {
                    turn
                } else {
                    Quat::IDENTITY
                };
                Affine3A::from_rotation_translation(turn, at)
            }
        }
    }

    /// What bends something that moves by itself. `places` are those of the nodes inside of the model.
    fn bent(&self, piece: &Piece, pose: &Pose, places: &[Affine3A]) -> Bent {
        let joints = match (piece.kind, self.nodes[piece.node].skin) {
            (Kind::Skinned, Some(skin)) => {
                let skin = &self.skins[skin];
                let pairs = skin.joints.iter().zip(&skin.binds);
                pairs.map(|(joint, bind)| places[*joint] * *bind).collect()
            }
            _ => Vec::new(),
        };
        let weights = pose.weights_of(piece.node).to_vec();
        Bent { weights, joints }
    }

    fn shape(&self, piece: &Piece, bent: &Bent) -> Mesh {
        self.parts[piece.part].moved(&bent.weights, &bent.joints)
    }

    /// Put everything into a world. `place` says where it is, and how large: this can turn centimetres into metres.
    ///
    /// # Errors
    ///
    /// The same as for [`World::add_mesh`].
    pub fn put(&self, world: &mut World, place: Affine3A) -> Result<Placed, LightError> {
        self.put_as(world, place, &self.rest)
    }

    /// The same for everything as a pose has it.
    ///
    /// # Errors
    ///
    /// The same as for [`World::add_mesh`].
    pub fn put_as(
        &self,
        world: &mut World,
        place: Affine3A,
        pose: &Pose,
    ) -> Result<Placed, LightError> {
        let mut pictures = Vec::with_capacity(self.pictures.len());
        for picture in &self.pictures {
            pictures.push(world.add_picture(picture.clone())?);
        }
        let matters: Vec<MatterId> = self
            .matters
            .iter()
            .map(|matter| {
                let mut matter = *matter;
                let ours = &mut matter.pictures;
                for id in [
                    &mut ours.colour,
                    &mut ours.surface,
                    &mut ours.bumps,
                    &mut ours.glow,
                ] {
                    *id = id.map(|PictureId(i)| pictures[i as usize]);
                }
                world.add_matter(matter)
            })
            .collect();
        let mut meshes = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            meshes.push(if part.moves() {
                None
            } else {
                Some(world.add_mesh(part.mesh.clone())?)
            });
        }
        self.put_things(world, place, pose, meshes, matters)
    }

    /// Put another one into the same world, which shares its shapes and pictures with the first.
    ///
    /// # Errors
    ///
    /// The same as for [`World::add_mesh`].
    pub fn put_again(
        &self,
        world: &mut World,
        first: &Placed,
        place: Affine3A,
    ) -> Result<Placed, LightError> {
        let (meshes, matters) = (first.meshes.clone(), first.matters.clone());
        self.put_things(world, place, &self.rest, meshes, matters)
    }

    fn put_things(
        &self,
        world: &mut World,
        place: Affine3A,
        pose: &Pose,
        meshes: Vec<Option<MeshId>>,
        matters: Vec<MatterId>,
    ) -> Result<Placed, LightError> {
        let places = self.places(pose, place);
        let inside = self.places(pose, Affine3A::IDENTITY);
        let mut things = Vec::new();
        for piece in self.pieces() {
            let mut bent = Bent::default();
            let mesh = match meshes[piece.part] {
                Some(mesh) => mesh,
                None => {
                    bent = self.bent(&piece, pose, &inside);
                    world.add_mesh(self.shape(&piece, &bent))?
                }
            };
            let thing = world.add_thing(Thing {
                mesh,
                matter: matters[self.parts[piece.part].matter],
                place: self.place_of(&piece, &places, place),
            });
            things.push(Put {
                piece,
                thing,
                mesh,
                bent,
            });
        }
        Ok(Placed {
            place,
            meshes,
            matters,
            things,
        })
    }
}

/// The same with a tiny size where it has none. Files hide things by making them as small as nothing, and rays need
/// a way back from a thing's place.
fn with_size(place: Affine3A) -> Affine3A {
    if place.inverse().is_finite() {
        return place;
    }
    let at = place.translation.into();
    let sides = [0, 1, 2].map(|i| place.matrix3.col(i));
    let longest = sides
        .map(|side| side.length())
        .into_iter()
        .fold(0.0, f32::max);
    let tiny = 1e-5 * longest.max(1.0);
    // Each side that is missing goes across the others.
    let side = |side: Vec3A, a: Vec3A, b: Vec3A| {
        if side.length() > 1e-6 * longest {
            return side;
        }
        let along = (a + b).normalize_or(Vec3A::X);
        a.normalize_or_zero()
            .cross(b.normalize_or_zero())
            .normalize_or(along.any_orthonormal_vector())
            * tiny
    };
    let [x, y, z] = sides;
    let x = side(x, y, z);
    let y = side(y, z, x);
    let z = side(z, x, y);
    let found = Affine3A::from_mat3_translation(Mat3::from_cols(x.into(), y.into(), z.into()), at);
    if found.inverse().is_finite() {
        found
    } else {
        Affine3A::from_scale_rotation_translation(Vec3::splat(tiny), Quat::IDENTITY, at)
    }
}

/// How something follows its node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Usual,
    Skinned,
    Lamp,
}

/// Something that becomes a thing.
#[derive(Clone, Copy, Debug)]
struct Piece {
    node: usize,
    part: usize,
    copy: Affine3A,
    moves: bool,
    kind: Kind,
}

/// What a shape that moves by itself depends on.
#[derive(Clone, Debug, Default, PartialEq)]
struct Bent {
    weights: Vec<f32>,
    joints: Vec<Affine3A>,
}

/// A piece in a world.
#[derive(Clone, Debug)]
struct Put {
    piece: Piece,
    thing: ThingId,
    mesh: MeshId,
    bent: Bent,
}

/// A [`Model`] in a [`World`].
#[derive(Clone, Debug)]
pub struct Placed {
    /// Where all of it is.
    pub place: Affine3A,
    meshes: Vec<Option<MeshId>>,
    matters: Vec<MatterId>,
    things: Vec<Put>,
}

impl Placed {
    /// Every thing that it has in the world.
    pub fn things(&self) -> impl Iterator<Item = ThingId> {
        self.things.iter().map(|put| put.thing)
    }

    /// The things of a node and of all below it.
    pub fn things_of(&self, model: &Model, node: NodeId) -> Vec<ThingId> {
        let mut inside = vec![false; model.nodes.len()];
        for i in &model.order {
            let parent = model.nodes[*i].parent.is_some_and(|parent| inside[parent]);
            inside[*i] = parent || *i == node.0 as usize;
        }
        let things = self.things.iter().filter(|put| inside[put.piece.node]);
        things.map(|put| put.thing).collect()
    }

    /// The materials of the model in the order of the file, for example to switch a lamp on.
    pub fn matters(&self) -> &[MatterId] {
        &self.matters
    }

    /// Move everything in the world to where a pose has it, and bend what has a skin or targets.
    ///
    /// # Errors
    ///
    /// The same as for [`World::bend`]. That happens when a pose has places that no number can say.
    pub fn set(&mut self, world: &mut World, model: &Model, pose: &Pose) -> Result<(), LightError> {
        let places = model.places(pose, self.place);
        let inside = model.places(pose, Affine3A::IDENTITY);
        for put in &mut self.things {
            let piece = &put.piece;
            world.move_thing(put.thing, model.place_of(piece, &places, self.place));
            if !piece.moves {
                continue;
            }
            let bent = model.bent(piece, pose, &inside);
            if bent != put.bent {
                let mesh = model.shape(piece, &bent);
                world.bend(put.mesh, &mesh.points, &mesh.normals, &mesh.tangents)?;
                put.bent = bent;
            }
        }
        Ok(())
    }

    /// The shapes of all things with skins or targets as a pose has them, for example for the physics. Their corners
    /// and triangles are the same ones, only their places, normals and tangents change.
    pub fn shapes(&self, model: &Model, pose: &Pose) -> Vec<(MeshId, Mesh)> {
        let inside = model.places(pose, Affine3A::IDENTITY);
        let moving = self.things.iter().filter(|put| put.piece.moves);
        moving
            .map(|put| {
                let bent = model.bent(&put.piece, pose, &inside);
                (put.mesh, model.shape(&put.piece, &bent))
            })
            .collect()
    }

    /// Take everything out of the world. Its shapes and pictures stay for others.
    pub fn remove(self, world: &mut World) {
        for put in self.things {
            world.remove_thing(put.thing);
        }
    }
}

fn check_version(root: &Root, notes: &mut Notes) -> Found<()> {
    let version: String = root.asset.version.chars().take(20).collect();
    if !version.starts_with("2.") {
        return Err(FileError::Format(format!(
            "it has version {version:?}, and only 2 can be read"
        )));
    }
    if let Some(least) = &root.asset.min_version
        && least != "2.0"
    {
        let least: String = least.chars().take(20).collect();
        return Err(FileError::Needs(format!("version {least:?} of the format")));
    }
    let shown = |name: &String| name.chars().take(80).collect::<String>();
    for name in &root.extensions_required {
        if !KNOWN.contains(&name.as_str()) {
            return Err(FileError::Needs(shown(name)));
        }
    }
    for name in &root.extensions_used {
        if !KNOWN.contains(&name.as_str()) {
            notes.add(format!("{} is left out", shown(name)));
        }
    }
    Ok(())
}

fn read_skin(root: &Root, data: &data::Data, index: usize, skin: &json::Skin) -> Found<Skin> {
    let place = format!("skin {index}");
    if let Some(joint) = skin.joints.iter().find(|i| **i >= root.nodes.len()) {
        return broken(&place, format!("there is no node {joint}"));
    }
    if skin.joints.is_empty() {
        return broken(&place, "it has no joints");
    }
    let binds = match skin.inverse_bind_matrices {
        Some(binds) => data
            .numbers::<16>(root, binds, &place)?
            .iter()
            .map(|m| Affine3A::from_mat4(Mat4::from_cols_array(m)))
            .collect(),
        None => vec![Affine3A::IDENTITY; skin.joints.len()],
    };
    if binds.len() < skin.joints.len() {
        return broken(
            &place,
            format!("{} matrices for {} joints", binds.len(), skin.joints.len()),
        );
    }
    Ok(Skin {
        joints: skin.joints.clone(),
        binds,
    })
}

impl Model {
    /// Read how nodes hang together, and what isn't a shape.
    fn read_nodes(&mut self, root: &Root, data: &data::Data, notes: &mut Notes) -> Found<()> {
        let count = root.nodes.len();
        let mut parents = vec![None; count];
        for (i, node) in root.nodes.iter().enumerate() {
            for child in &node.children {
                let place = format!("node {i}");
                match parents.get_mut(*child) {
                    None => return broken(&place, format!("there is no node {child}")),
                    Some(Some(_)) => {
                        return broken(&place, format!("node {child} hangs on two others"));
                    }
                    Some(parent) => *parent = Some(i),
                }
            }
        }
        // From the top, one level after the other. What goes around in a circle has no top.
        let mut order: Vec<usize> = (0..count).filter(|i| parents[*i].is_none()).collect();
        let mut at = 0;
        while at < order.len() {
            order.extend(&root.nodes[order[at]].children);
            at += 1;
        }
        if order.len() != count {
            return broken("nodes", "some of them hang on each other in a circle");
        }
        // Only one scene is shown.
        let mut shown = vec![root.scenes.is_empty(); count];
        let scene = root.scene.unwrap_or(0);
        match root.scenes.get(scene) {
            Some(scene) => {
                for i in &scene.nodes {
                    match shown.get_mut(*i) {
                        Some(shown) => *shown = true,
                        None => return broken("scene", format!("there is no node {i}")),
                    }
                }
            }
            None if root.scenes.is_empty() => {}
            None => return broken("scene", format!("there is no scene {scene}")),
        }
        if root.scenes.len() > 1 {
            notes.add(format!(
                "only scene {scene} of {} is shown",
                root.scenes.len()
            ));
        }
        let mut hidden = vec![false; count];
        for i in &order {
            let above = parents[*i];
            shown[*i] |= above.is_some_and(|above: usize| shown[above]);
            let own = &root.nodes[*i].extensions.visibility;
            hidden[*i] = above.is_some_and(|above| hidden[above])
                || own.as_ref().is_some_and(|own| !own.visible);
        }
        if hidden.contains(&true) {
            notes.add("some nodes are hidden, so they are left out".to_owned());
        }
        for (i, node) in root.nodes.iter().enumerate() {
            let place = format!("node {i}");
            let mut found = Node {
                name: node.name.clone(),
                parent: parents[i],
                copies: vec![Affine3A::IDENTITY],
                ..Node::default()
            };
            if let Some(skin) = node.skin {
                if skin >= root.skins.len() {
                    return broken(&place, format!("there is no skin {skin}"));
                }
                found.skin = Some(skin);
            }
            if let Some(camera) = node.camera {
                match root.cameras.get(camera) {
                    None => return broken(&place, format!("there is no camera {camera}")),
                    Some(camera) => match &camera.perspective {
                        Some(eye) => found.eye = Some(eye.yfov.clamp(0.01, 3.0)),
                        None => notes.add(format!(
                            "{place}: a camera without perspective can't be shown"
                        )),
                    },
                }
            }
            if let Some(copies) = &node.extensions.copies {
                found.copies = read_copies(root, data, &copies.attributes, &place)?;
            }
            if !shown[i] || hidden[i] {
                // It may still be a joint.
                found.copies.clear();
                found.eye = None;
            }
            self.nodes.push(found);
        }
        self.order = order;
        Ok(())
    }

    /// Read all shapes and materials that are used.
    fn read_shapes(
        &mut self,
        root: &Root,
        data: data::Data,
        reading: &Reading,
        notes: &mut Notes,
    ) -> Found<()> {
        // Each mesh has to be there once, however many nodes use it.
        let mut used = vec![false; root.meshes.len()];
        for (i, node) in root.nodes.iter().enumerate() {
            if let Some(mesh) = node.mesh {
                match used.get_mut(mesh) {
                    Some(used) => *used |= !self.nodes[i].copies.is_empty(),
                    None => {
                        return broken(&format!("node {i}"), format!("there is no mesh {mesh}"));
                    }
                }
            }
        }
        let mut raws: Vec<Vec<Raw>> = Vec::new();
        {
            let mut tables = Tables::new(root, &data);
            for (i, mesh) in root.meshes.iter().enumerate() {
                let mut found = Vec::new();
                for (k, primitive) in mesh.primitives.iter().enumerate() {
                    if used[i] {
                        let name: String = mesh.name.chars().take(80).collect();
                        let place = format!("mesh {i} ({name}), part {k}");
                        found.extend(shapes::read(&mut tables, primitive, &place, notes)?);
                    }
                }
                raws.push(found);
            }
        }
        // Where each material is in its pictures. The last one is for shapes that name none.
        let mut uses = vec![matters::Uses::default(); root.materials.len() + 1];
        let mut seen = vec![false; uses.len()];
        let last = root.materials.len();
        for raw in raws.iter().flatten() {
            let material = raw.material.unwrap_or(last);
            let Some(uses) = uses.get_mut(material) else {
                return broken("meshes", format!("there is no material {material}"));
            };
            raw.grow(uses);
            seen[material] = true;
        }
        let mut gallery = pictures::Gallery::new(root, data, reading.picture);
        let materials = root.materials.iter().zip(&seen);
        gallery.read_ahead(materials.filter_map(|(material, seen)| seen.then_some(material)));
        let usual = json::Material::default();
        let mut looks = Vec::new();
        for (i, uses) in uses.iter().enumerate() {
            looks.push(if seen[i] {
                let material = root.materials.get(i).unwrap_or(&usual);
                let glow = reading.glow.max(0.0);
                Some(matters::look_of(
                    material,
                    i,
                    uses,
                    glow,
                    &mut gallery,
                    notes,
                )?)
            } else {
                None
            });
        }
        self.pictures = std::mem::take(&mut gallery.pictures);
        let mut parts_of: Vec<Vec<usize>> = Vec::new();
        for raws in &raws {
            let mut numbers = Vec::new();
            for raw in raws {
                let Some(look) = &looks[raw.material.unwrap_or(last)] else {
                    continue;
                };
                if look.gone {
                    continue;
                }
                let (tint, differ) = raw.tint();
                if differ {
                    notes.add(
                        "corners with different colours all get the mean of their shape".to_owned(),
                    );
                }
                let matters = look.on(raw.is_closed(), tint, notes);
                let marks = look.marked.as_ref();
                let holds = marks.map(|marked| |corners| marked.holds(corners));
                let parts = raw.finish(&Finish {
                    set: look.set,
                    place: look.place,
                    bumps: look.matter.pictures.bumps.is_some(),
                    marked: marks
                        .zip(holds.as_ref())
                        .map(|(marked, holds)| (marked.set(), holds as _)),
                });
                for (part, matter) in parts.into_iter().zip(matters) {
                    if let Some(mut part) = part {
                        part.matter = self.matter(matter);
                        self.parts.push(part);
                        numbers.push(self.parts.len() - 1);
                    }
                }
            }
            parts_of.push(numbers);
        }
        for (node, from) in self.nodes.iter_mut().zip(&root.nodes) {
            if let Some(mesh) = from.mesh {
                node.parts.clone_from(&parts_of[mesh]);
            }
        }
        for (i, node) in self.nodes.iter().enumerate() {
            let Some(skin) = node.skin else {
                continue;
            };
            let has = self.skins[skin].joints.len();
            let needs = node
                .parts
                .iter()
                .map(|part| self.parts[*part].joints())
                .max();
            if needs.is_some_and(|needs| needs > has) {
                return broken(
                    &format!("node {i}"),
                    format!("its corners follow more joints than the {has} of its skin"),
                );
            }
        }
        let things: usize = self
            .nodes
            .iter()
            .map(|node| node.copies.len() * node.parts.len())
            .sum();
        if things > 1_000_000 {
            return Err(FileError::TooLarge(format!("{things} things")));
        }
        Ok(())
    }

    /// The number of a material. Those that are the same are there once.
    fn matter(&mut self, matter: Matter) -> usize {
        let old = self.matters.iter().position(|old| *old == matter);
        old.unwrap_or_else(|| {
            self.matters.push(matter);
            self.matters.len() - 1
        })
    }

    /// Turn points of light into small balls and discs.
    fn read_lamps(&mut self, root: &Root, reading: &Reading, notes: &mut Notes) -> Found<()> {
        // In a model of a firefly, they have to be smaller than in a hall.
        let size = match self.bounds(&self.rest, Affine3A::IDENTITY) {
            Some((low, high)) => 0.002 * (high - low).length(),
            None => f32::INFINITY,
        };
        let radius = reading.lamp.min(size).clamp(1e-4, 10.0);
        let empty = json::Lights::default();
        let lights = &root.extensions.lights.as_ref().unwrap_or(&empty).lights;
        let mut made: Vec<Option<usize>> = vec![None; lights.len()];
        for i in 0..self.nodes.len() {
            let Some(light) = &root.nodes[i].extensions.light else {
                continue;
            };
            let number = light.light;
            let Some(light) = lights.get(number) else {
                return broken(&format!("node {i}"), format!("there is no light {number}"));
            };
            if self.nodes[i].copies.is_empty() {
                continue;
            }
            let much = light.color.map(|c| c.max(0.0) * light.intensity.max(0.0));
            let bands = Bands::of_lit_colour(much.map(|v| v.min(1e12)));
            if light.kind == "directional" {
                self.nodes[i].sun = Some(bands);
                notes.add(
                    "light from far away is a Sun for the sky, which isn't set by itself"
                        .to_owned(),
                );
                continue;
            }
            if light.kind != "point" && light.kind != "spot" {
                let kind: String = light.kind.chars().take(40).collect();
                return broken(
                    &format!("light {number}"),
                    format!("there is no kind {kind:?}"),
                );
            }
            if light.range.is_some() {
                notes.add(
                    "light goes on for ever, whatever range a lamp has in the file".to_owned(),
                );
            }
            if bands == Bands::NONE {
                continue;
            }
            let part = match made[number] {
                Some(part) => part,
                None => {
                    let (mesh, matter) = lamp(light, bands, radius);
                    let matter = self.matter(matter);
                    self.parts.push(Part::still(mesh, matter));
                    made[number] = Some(self.parts.len() - 1);
                    self.parts.len() - 1
                }
            };
            self.nodes[i].lamps.push(part);
            notes.add(format!(
                "lamps are points in the file, and balls or discs with a radius of {:.1} mm here",
                1000.0 * radius
            ));
        }
        Ok(())
    }
}

/// A ball for light in all directions, or a disc for light in a cone, with as many candela in the middle and as many
/// lumens as in the file.
fn lamp(light: &json::Light, candela: Bands, radius: f32) -> (Mesh, Matter) {
    // Nothing is reflected by something that small.
    let shines = |glow: Bands, beam: f32| Matter {
        beam,
        ..Matter::glowing(glow, 1.0)
    };
    if light.kind == "point" {
        let ball = Mesh::ball(radius, 24);
        // From all sides, one sees a quarter of the surface on average.
        let seen = ball.area() / 4.0;
        return (ball, shines(candela * (1.0 / seen), 0.0));
    }
    let spot = light.spot.as_ref();
    let half = std::f32::consts::FRAC_PI_2;
    let outer = spot
        .and_then(|spot| spot.outer_cone_angle)
        .unwrap_or(half / 2.0)
        .clamp(0.01, half);
    let inner = spot
        .map_or(0.0, |spot| spot.inner_cone_angle)
        .clamp(0.0, outer);
    let (inner, outer) = (libm::cosf(inner), libm::cosf(outer));
    // Lumens over the candela in the middle and 2π. The cone of the file has the square of a line between its
    // two angles.
    let much = 1.0 - inner + (inner - outer) / 3.0;
    let beam = (1.0 / much.max(1e-6) - 2.0).max(0.0);
    let mut disc = Mesh::default();
    let around = 24;
    disc.points.push(Vec3::ZERO);
    for i in 0..around {
        let (sin, cos) = libm::sincosf(i as f32 / around as f32 * std::f32::consts::TAU);
        disc.points.push(Vec3::new(cos, sin, 0.0) * radius);
        // Its front is where z is negative.
        disc.faces.push([0, 1 + (i + 1) % around, 1 + i]);
    }
    let area = disc.area();
    (disc, shines(candela * (1.0 / area), beam))
}

fn read_copies(
    root: &Root,
    data: &data::Data,
    from: &json::CopiesOf,
    place: &str,
) -> Found<Vec<Affine3A>> {
    let at = from
        .translation
        .map(|i| data.numbers::<3>(root, i, place))
        .transpose()?;
    let turn = from
        .rotation
        .map(|i| data.numbers::<4>(root, i, place))
        .transpose()?;
    let scale = from
        .scale
        .map(|i| data.numbers::<3>(root, i, place))
        .transpose()?;
    let counts = [
        at.as_ref().map(Vec::len),
        turn.as_ref().map(Vec::len),
        scale.as_ref().map(Vec::len),
    ];
    let mut some = counts.into_iter().flatten();
    let Some(count) = some.next() else {
        return Ok(vec![Affine3A::IDENTITY]);
    };
    if some.any(|other| other != count) || count > 1_000_000 {
        return broken(
            place,
            "the lists of its copies don't fit together, or are too long",
        );
    }
    Ok((0..count)
        .map(|i| {
            let turn = turn.as_ref().map_or(Quat::IDENTITY, |all| {
                let turn = glam::Quat::from_array(all[i]);
                if turn.length_squared() > 0.0 {
                    turn.normalize()
                } else {
                    Quat::IDENTITY
                }
            });
            Affine3A::from_scale_rotation_translation(
                scale.as_ref().map_or(Vec3::ONE, |all| Vec3::from(all[i])),
                turn,
                at.as_ref().map_or(Vec3::ZERO, |all| Vec3::from(all[i])),
            )
        })
        .collect())
}
