//! Shapes in a glTF file: triangles, what is missing on them, and how skins and targets move them.

use std::rc::Rc;

use glam::{Affine2, Affine3A, Mat3A, Vec2, Vec3, Vec3A, Vec4};

use super::data::Data;
use super::json::{Primitive, Root};
use super::matters::Uses;
use super::{FileError, Found, Notes, broken};
use crate::{Bands, Mesh};

/// The most triangles that all shapes may have together.
const MOST_FACES: usize = 60_000_000;
const NONE: u32 = u32::MAX;

/// Tables of numbers that several shapes may share.
pub struct Tables<'a> {
    pub root: &'a Root,
    pub data: &'a Data,
    read: Vec<Option<Table>>,
    faces_left: usize,
}

/// How many numbers there are for each element, and all of them.
type Table = Rc<(usize, Vec<f32>)>;

/// Tells for a triangle, from where its corners are in a picture, whether it is marked.
type Marks<'a> = &'a dyn Fn([Vec2; 3]) -> bool;

impl<'a> Tables<'a> {
    pub fn new(root: &'a Root, data: &'a Data) -> Self {
        Self {
            root,
            data,
            read: vec![None; root.accessors.len()],
            faces_left: MOST_FACES,
        }
    }

    /// A table with `wide` numbers for each of `count` corners.
    fn get(
        &mut self,
        index: Option<usize>,
        wide: usize,
        count: Option<usize>,
        place: &str,
    ) -> Found<Option<Table>> {
        let Some(index) = index else {
            return Ok(None);
        };
        let table = match self.read.get(index) {
            Some(Some(table)) => table.clone(),
            _ => {
                let table = Rc::new(self.data.any(self.root, index, place)?);
                self.read[index] = Some(table.clone());
                table
            }
        };
        let (has, numbers) = (table.0, table.1.len() / table.0);
        if has != wide {
            return broken(
                place,
                format!("accessor {index} has {has} numbers in each element instead of {wide}"),
            );
        }
        if let Some(count) = count
            && count != numbers
        {
            return broken(
                place,
                format!("accessor {index} has {numbers} elements for {count} corners"),
            );
        }
        Ok(Some(table))
    }
}

fn vec3(table: &Table, i: u32) -> Vec3 {
    Vec3::from_slice(&table.1[3 * i as usize..])
}

fn vec2(table: &Table, i: u32) -> Vec2 {
    Vec2::from_slice(&table.1[2 * i as usize..])
}

/// A shape as it is in the file.
pub struct Raw {
    pub material: Option<usize>,
    faces: Vec<[u32; 3]>,
    points: Table,
    normals: Option<Table>,
    tangents: Option<Table>,
    places: [Option<Table>; 4],
    colours: Option<Table>,
    joints: Vec<(Vec<u32>, Table)>,
    targets: Vec<[Option<Table>; 3]>,
}

/// How corners follow the joints of a skin: up to eight joints for each corner, and how much each counts.
#[derive(Clone, Debug, Default)]
struct Skinned {
    wide: usize,
    joints: Vec<(u32, f32)>,
}

/// How far a target moves each corner. Lists can be empty.
#[derive(Clone, Debug, Default)]
struct Target {
    points: Vec<Vec3>,
    normals: Vec<Vec3>,
    tangents: Vec<Vec3>,
}

/// A shape of one material.
#[derive(Clone, Debug)]
pub struct Part {
    pub mesh: Mesh,
    pub matter: usize,
    /// Triangles are flat, so their normals have to be made anew when they move.
    flat: bool,
    skinned: Skinned,
    targets: Vec<Target>,
}

/// Read a shape. `None` is one without triangles, such as points or lines.
pub fn read(
    tables: &mut Tables,
    primitive: &Primitive,
    place: &str,
    notes: &mut Notes,
) -> Found<Option<Raw>> {
    let mode = primitive.mode.unwrap_or(4);
    if mode < 4 {
        notes.add(format!(
            "{place}: points and lines have no surface, so they are left out"
        ));
        return Ok(None);
    }
    if mode > 6 {
        return broken(place, format!("there are no triangles of kind {mode}"));
    }
    let from = &primitive.attributes;
    let Some(points) = from.points else {
        notes.add(format!("{place}: it has no corners, so it is left out"));
        return Ok(None);
    };
    if primitive.extensions.draco.is_some()
        && tables
            .root
            .accessors
            .get(points)
            .is_some_and(|accessor| accessor.buffer_view.is_none())
    {
        return Err(FileError::Needs("KHR_draco_mesh_compression".to_owned()));
    }
    let Some(points) = tables.get(Some(points), 3, None, place)? else {
        return Ok(None);
    };
    let count = points.1.len() / 3;
    let order: Vec<u32> = match primitive.indices {
        Some(indices) => {
            let (wide, order) = tables.data.whole(tables.root, indices, place)?;
            if wide != 1 {
                return broken(place, "its triangles aren't a plain list");
            }
            if let Some(index) = order.iter().find(|i| **i as usize >= count) {
                return broken(
                    place,
                    format!("a triangle names corner {index}, but there are {count}"),
                );
            }
            order
        }
        None => (0..count as u32).collect(),
    };
    let mut faces: Vec<[u32; 3]> = match mode {
        4 => order.as_chunks::<3>().0.to_vec(),
        5 => order
            .windows(3)
            .enumerate()
            .map(|(i, w)| {
                if i % 2 == 0 {
                    [w[0], w[1], w[2]]
                } else {
                    [w[1], w[0], w[2]]
                }
            })
            .collect(),
        _ => order
            .windows(2)
            .skip(1)
            .map(|w| [order[0], w[0], w[1]])
            .collect(),
    };
    // Strips use triangles without an area to jump.
    faces.retain(|[a, b, c]| a != b && b != c && c != a);
    if faces.is_empty() {
        notes.add(format!("{place}: it has no triangles, so it is left out"));
        return Ok(None);
    }
    if faces.len() > tables.faces_left {
        return Err(FileError::TooLarge(format!(
            "its shapes have more than {MOST_FACES} triangles"
        )));
    }
    tables.faces_left -= faces.len();

    let all = Some(count);
    let mut places = [None, None, None, None];
    for (found, index) in
        places
            .iter_mut()
            .zip([from.places_0, from.places_1, from.places_2, from.places_3])
    {
        *found = tables.get(index, 2, all, place)?;
    }
    let colours = match from.colours {
        Some(index) => {
            // They may have three or four parts.
            let wide = tables
                .root
                .accessors
                .get(index)
                .map_or(3, |a| if a.kind == "VEC4" { 4 } else { 3 });
            tables.get(Some(index), wide, all, place)?
        }
        None => None,
    };
    let mut joints = Vec::new();
    for (which, weights) in [
        (from.joints_0, from.weights_0),
        (from.joints_1, from.weights_1),
    ] {
        let (Some(which), Some(weights)) = (which, weights) else {
            continue;
        };
        let (wide, found) = tables.data.whole(tables.root, which, place)?;
        if wide != 4 || found.len() != 4 * count {
            return broken(place, "its joints don't fit its corners");
        }
        if let Some(weights) = tables.get(Some(weights), 4, all, place)? {
            joints.push((found, weights));
        }
    }
    if from.joints_2.is_some() {
        notes.add(format!(
            "{place}: corners follow the first eight joints, and it has more"
        ));
    }
    let mut targets = Vec::new();
    for target in &primitive.targets {
        targets.push([
            tables.get(target.points, 3, all, place)?,
            tables.get(target.normals, 3, all, place)?,
            tables.get(target.tangents, 3, all, place)?,
        ]);
    }
    Ok(Some(Raw {
        material: primitive.material,
        faces,
        normals: tables.get(from.normals, 3, all, place)?,
        tangents: tables.get(from.tangents, 4, all, place)?,
        points,
        places,
        colours,
        joints,
        targets,
    }))
}

/// How a shape is finished.
pub struct Finish<'a> {
    /// The list of places for its pictures, and where they are in these.
    pub set: usize,
    pub place: Affine2,
    /// Whether there are bumps, which need a direction.
    pub bumps: bool,
    /// Whether a triangle belongs to the second of two materials, and the list of places that tells it.
    pub marked: Option<(usize, Marks<'a>)>,
}

impl Raw {
    /// Grow the boxes around all places in pictures.
    pub fn grow(&self, uses: &mut Uses) {
        for (table, found) in self.places.iter().zip(uses) {
            let Some(table) = table else {
                continue;
            };
            for i in self.faces.iter().flatten() {
                let place = vec2(table, *i);
                let (low, high) = found.get_or_insert((place, place));
                (*low, *high) = (low.min(place), high.max(place));
            }
        }
    }

    /// The mean colour of its corners, and whether they differ.
    pub fn tint(&self) -> (Bands, bool) {
        let Some(colours) = &self.colours else {
            return (Bands::ALL, false);
        };
        let of = |i: u32| Vec3::from_slice(&colours.1[colours.0 * i as usize..]);
        let (mut sum, mut all) = (Vec3::ZERO, 0.0);
        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for face in &self.faces {
            let [a, b, c] = face.map(|i| vec3(&self.points, i));
            let area = (b - a).cross(c - a).length().max(1e-12);
            for i in face {
                sum += of(*i) * area;
                (low, high) = (low.min(of(*i)), high.max(of(*i)));
            }
            all += 3.0 * area;
        }
        let mean = (sum / all).clamp(Vec3::ZERO, Vec3::ONE);
        (
            Bands::of_colour(mean.to_array()),
            (high - low).max_element() > 0.02,
        )
    }

    /// Whether it has an inside. Many programs write corners at a seam that are almost at the same place.
    pub fn is_closed(&self) -> bool {
        let mut mesh = Mesh {
            points: self
                .points
                .1
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| Vec3::from(*p))
                .collect(),
            faces: self.faces.clone(),
            ..Mesh::default()
        };
        mesh.is_closed() || {
            join(&mut mesh);
            mesh.is_closed()
        }
    }

    /// Make shapes for the usual and the marked triangles.
    pub fn finish(&self, how: &Finish) -> [Option<Part>; 2] {
        let marked = |face: &[u32; 3]| {
            how.marked.as_ref().is_some_and(|(set, marked)| {
                let table = self.places.get(*set).and_then(|t| t.as_ref());
                table.is_some_and(|table| marked(face.map(|i| vec2(table, i))))
            })
        };
        let (marked, usual): (Vec<_>, Vec<_>) = self.faces.iter().copied().partition(marked);
        [usual, marked].map(|faces| (!faces.is_empty()).then(|| self.part(&faces, how)))
    }

    fn part(&self, old: &[[u32; 3]], how: &Finish) -> Part {
        let places = self.places.get(how.set).and_then(|table| table.as_ref());
        let flat = self.normals.is_none();
        // Which corner of the file each of ours is. Flat triangles have their own.
        let mut from: Vec<u32> = Vec::new();
        let mut faces: Vec<[u32; 3]> = Vec::with_capacity(old.len());
        // Tangents of the file are for its own places, so they are wrong if a picture is turned.
        let m = how.place.matrix2;
        let turned = m.x_axis.y != 0.0 || m.y_axis.x != 0.0 || m.x_axis.x < 0.0 || m.y_axis.y < 0.0;
        let given = self.tangents.as_ref().filter(|_| !flat && !turned);
        let split = how.bumps && given.is_none() && places.is_some();
        if flat {
            for face in old {
                let first = from.len() as u32;
                from.extend(face);
                faces.push([first, first + 1, first + 2]);
            }
        } else {
            // Where a picture is mirrored, its corners have to be apart from those of the other side.
            let mut new = vec![[NONE; 2]; self.points.1.len() / 3];
            for face in old {
                let side = match places {
                    Some(places) if split => usize::from(is_mirrored(
                        face.map(|i| how.place.transform_point2(vec2(places, i))),
                    )),
                    _ => 0,
                };
                faces.push(face.map(|i| {
                    let new = &mut new[i as usize][side];
                    if *new == NONE {
                        *new = from.len() as u32;
                        from.push(i);
                    }
                    *new
                }));
            }
        }
        let all = |table: &Table| from.iter().map(|i| vec3(table, *i)).collect::<Vec<_>>();
        let mut mesh = Mesh {
            points: all(&self.points),
            normals: self.normals.as_ref().map(all).unwrap_or_default(),
            places: places.map_or(Vec::new(), |table| {
                from.iter()
                    .map(|i| how.place.transform_point2(vec2(table, *i)))
                    .collect()
            }),
            tangents: Vec::new(),
            faces,
        };
        fix_normals(&mut mesh);
        if let Some(given) = given {
            mesh.tangents = from
                .iter()
                .zip(&mesh.normals)
                .map(|(i, normal)| {
                    let given = Vec4::from_slice(&given.1[4 * *i as usize..]);
                    let along = given
                        .truncate()
                        .normalize_or(normal.any_orthonormal_vector());
                    // In the file, the other direction goes up in a picture. Ours goes down.
                    along.extend(if given.w < 0.0 { 1.0 } else { -1.0 })
                })
                .collect();
        } else if split {
            mesh.tangents = tangents(&mesh);
        } else {
            mesh.tangents = mesh
                .normals
                .iter()
                .map(|n| n.any_orthonormal_vector().extend(-1.0))
                .collect();
        }
        let wide = 4 * self.joints.len();
        let mut joints = Vec::with_capacity(wide * from.len());
        for i in &from {
            let first = joints.len();
            for (which, weights) in &self.joints {
                let range = 4 * *i as usize..4 * *i as usize + 4;
                joints.extend(
                    which[range.clone()]
                        .iter()
                        .zip(&weights.1[range])
                        .map(|(joint, weight)| (*joint, weight.max(0.0))),
                );
            }
            let sum: f32 = joints[first..].iter().map(|(_, weight)| weight).sum();
            for (_, weight) in &mut joints[first..] {
                *weight = if sum > 0.0 { *weight / sum } else { 0.0 };
            }
            if sum <= 0.0 && wide > 0 {
                joints[first].1 = 1.0;
            }
        }
        let some = |table: &Option<Table>| table.as_ref().map(all).unwrap_or_default();
        Part {
            matter: 0,
            flat,
            skinned: Skinned { wide, joints },
            targets: self
                .targets
                .iter()
                .map(|[points, normals, tangents]| Target {
                    points: some(points),
                    normals: if flat { Vec::new() } else { some(normals) },
                    tangents: if flat || given.is_none() {
                        Vec::new()
                    } else {
                        some(tangents)
                    },
                })
                .collect(),
            mesh,
        }
    }
}

/// Bring corners to the same place that are nearer to each other than a millionth of the shape's size.
fn join(mesh: &mut Mesh) {
    let low = mesh.points.iter().fold(Vec3::INFINITY, |a, p| a.min(*p));
    let high = mesh
        .points
        .iter()
        .fold(Vec3::NEG_INFINITY, |a, p| a.max(*p));
    let near = 1e-6 * (high - low).max_element().max(1e-20);
    // Corners in boxes that are larger. A neighbour is in the same box or in one next to it.
    let wide = 4.0 * near;
    let box_of = |p: Vec3| ((p - low) / wide).floor().as_ivec3();
    let mut order: Vec<(glam::IVec3, u32)> = mesh
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| (box_of(*p), i as u32))
        .collect();
    let key = |b: glam::IVec3| [b.x, b.y, b.z];
    order.sort_unstable_by_key(|(b, i)| (key(*b), *i));
    // The first corner of the file that is near is the place for all.
    let old = mesh.points.clone();
    for (i, point) in mesh.points.iter_mut().enumerate() {
        let (from, to) = (box_of(old[i] - near), box_of(old[i] + near));
        let mut first = i as u32;
        for x in from.x..=to.x {
            for y in from.y..=to.y {
                for z in from.z..=to.z {
                    let there = [x, y, z];
                    let at = order.partition_point(|(b, _)| key(*b) < there);
                    first = order[at..]
                        .iter()
                        .take_while(|(b, _)| key(*b) == there)
                        .filter(|(_, k)| old[*k as usize].distance(old[i]) <= near)
                        .map(|(_, k)| *k)
                        .fold(first, u32::min);
                }
            }
        }
        *point = old[first as usize];
    }
}

fn is_mirrored([a, b, c]: [Vec2; 3]) -> bool {
    (b - a).perp_dot(c - a) > 0.0
}

/// Make normals that are missing, and all of them as long as 1.
fn fix_normals(mesh: &mut Mesh) {
    let across = |mesh: &Mesh, face: &[u32; 3]| {
        let [a, b, c] = face.map(|i| mesh.points[i as usize]);
        // Tiny triangles still have a direction.
        let (side, other) = (b - a, c - a);
        let size = side.abs().max(other.abs()).max_element().max(1e-30);
        (side / size).cross(other / size).normalize_or_zero()
    };
    if mesh.normals.is_empty() {
        mesh.normals = vec![Vec3::Y; mesh.points.len()];
        for face in &mesh.faces {
            let normal = across(mesh, face);
            if normal != Vec3::ZERO {
                for i in face {
                    mesh.normals[*i as usize] = normal;
                }
            }
        }
        return;
    }
    let mut empty = false;
    for normal in &mut mesh.normals {
        *normal = normal.normalize_or_zero();
        empty |= *normal == Vec3::ZERO;
    }
    if empty {
        for face in &mesh.faces {
            let normal = across(mesh, face);
            for i in face {
                let old = &mut mesh.normals[*i as usize];
                if *old == Vec3::ZERO {
                    *old = normal;
                }
            }
        }
        for normal in &mut mesh.normals {
            if *normal == Vec3::ZERO {
                *normal = Vec3::Y;
            }
        }
    }
}

/// The directions of pictures, as the tools that bake bumps make them (Mikkelsen 2008): each triangle counts at
/// a corner as much as its angle there, and corners that are the same count as one.
fn tangents(mesh: &Mesh) -> Vec<Vec4> {
    let bits = |i: u32| {
        let i = i as usize;
        let (p, n, t) = (mesh.points[i], mesh.normals[i], mesh.places[i]);
        [p.x, p.y, p.z, n.x, n.y, n.z, t.x, t.y].map(|v| (v + 0.0).to_bits())
    };
    let count = mesh.points.len();
    let mut mirrored = vec![false; count];
    for face in &mesh.faces {
        let is = is_mirrored(face.map(|i| mesh.places[i as usize]));
        for i in face {
            mirrored[*i as usize] = is;
        }
    }
    let key = |i: u32| (bits(i), mirrored[i as usize]);
    let mut order: Vec<u32> = (0..count as u32).collect();
    order.sort_unstable_by_key(|i| key(*i));
    let mut same = vec![0_u32; count];
    let mut first = 0;
    for (at, i) in order.iter().enumerate() {
        if at == 0 || key(*i) != key(order[at - 1]) {
            first = *i;
        }
        same[*i as usize] = first;
    }
    let mut sums = vec![Vec3::ZERO; count];
    for face in &mesh.faces {
        let p = face.map(|i| mesh.points[i as usize]);
        let t = face.map(|i| mesh.places[i as usize]);
        let (s, o) = (t[1] - t[0], t[2] - t[0]);
        let turned = s.perp_dot(o);
        // The direction in which x grows.
        let along = ((p[1] - p[0]) * o.y - (p[2] - p[0]) * s.y) * turned.signum();
        if turned == 0.0 {
            continue;
        }
        for k in 0..3 {
            let i = face[k] as usize;
            let n = mesh.normals[i];
            let on = |v: Vec3| (v - n * n.dot(v)).normalize_or_zero();
            let (a, b) = (on(p[(k + 1) % 3] - p[k]), on(p[(k + 2) % 3] - p[k]));
            let angle = libm::acosf(a.dot(b).clamp(-1.0, 1.0));
            sums[same[i] as usize] += on(along) * angle;
        }
    }
    (0..count)
        .map(|i| {
            let n = mesh.normals[i];
            let sum = sums[same[i] as usize];
            let along = (sum - n * n.dot(sum)).normalize_or(n.any_orthonormal_vector());
            along.extend(if mirrored[i] { 1.0 } else { -1.0 })
        })
        .collect()
}

impl Part {
    /// A shape that always is the same.
    pub fn still(mesh: Mesh, matter: usize) -> Self {
        Self {
            mesh,
            matter,
            flat: false,
            skinned: Skinned::default(),
            targets: Vec::new(),
        }
    }

    /// How many joints its skin has to have.
    pub fn joints(&self) -> usize {
        let used = self
            .skinned
            .joints
            .iter()
            .filter(|(_, weight)| *weight > 0.0);
        used.map(|(joint, _)| *joint as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// Whether it has another shape at another time.
    pub fn moves(&self) -> bool {
        self.skinned.wide > 0 || !self.targets.is_empty()
    }

    /// Its shape when targets count so much, and joints have moved it so.
    pub fn moved(&self, weights: &[f32], joints: &[Affine3A]) -> Mesh {
        let mut mesh = self.mesh.clone();
        for (target, weight) in self.targets.iter().zip(weights) {
            if *weight == 0.0 {
                continue;
            }
            for (point, by) in mesh.points.iter_mut().zip(&target.points) {
                *point += *by * *weight;
            }
            for (normal, by) in mesh.normals.iter_mut().zip(&target.normals) {
                *normal += *by * *weight;
            }
            for (tangent, by) in mesh.tangents.iter_mut().zip(&target.tangents) {
                *tangent += (*by * *weight).extend(0.0);
            }
        }
        if self.skinned.wide > 0 && !joints.is_empty() {
            for (i, all) in self
                .skinned
                .joints
                .chunks_exact(self.skinned.wide)
                .enumerate()
            {
                let mut turn = Mat3A::ZERO;
                let mut at = Vec3A::ZERO;
                for (joint, weight) in all {
                    if *weight > 0.0
                        && let Some(joint) = joints.get(*joint as usize)
                    {
                        turn += joint.matrix3 * *weight;
                        at += joint.translation * *weight;
                    }
                }
                mesh.points[i] = Vec3::from(turn * Vec3A::from(mesh.points[i]) + at);
                // Normals are turned by the matrix of the cofactors.
                let (x, y, z) = (turn.x_axis, turn.y_axis, turn.z_axis);
                let across = Mat3A::from_cols(y.cross(z), z.cross(x), x.cross(y));
                mesh.normals[i] = Vec3::from(across * Vec3A::from(mesh.normals[i]));
                let tangent = mesh.tangents[i];
                let along = Vec3::from(turn * Vec3A::from(tangent.truncate()));
                mesh.tangents[i] = along.extend(tangent.w);
            }
        }
        if self.flat {
            mesh.normals.clear();
        }
        fix_normals(&mut mesh);
        for (tangent, normal) in mesh.tangents.iter_mut().zip(&mesh.normals) {
            let along = tangent.truncate();
            let along =
                (along - *normal * normal.dot(along)).normalize_or(normal.any_orthonormal_vector());
            *tangent = along.extend(tangent.w);
        }
        mesh
    }
}
