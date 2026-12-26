//! Shapes made of triangles.

use glam::{Vec2, Vec3, Vec4};

use crate::{Bands, LightError};

/// Triangles that share corners. The front of a triangle is where its corners go around to the left
/// (counterclockwise).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// Where the corners are, in metres.
    pub points: Vec<Vec3>,
    /// Which way the surface faces at each corner. If this is empty, all triangles are flat.
    pub normals: Vec<Vec3>,
    /// Where each corner is in a picture on the surface: `x` to the right and `y` down, from 0 to 1,
    /// and on from there with the next copy of it. May be empty.
    pub places: Vec<Vec2>,
    /// The direction of `x` in pictures, and in `w` -1 if `y` is mirrored. May be empty: then they
    /// follow from `places`.
    pub tangents: Vec<Vec4>,
    /// What the colour of the material is multiplied with at each corner, from 0 to 1 in each band. If this is empty,
    /// it stays as it is.
    pub colours: Vec<Bands>,
    /// The three corners of each triangle.
    pub faces: Vec<[u32; 3]>,
}

impl Mesh {
    /// Check that everything fits together, and fill in what is missing.
    pub(crate) fn complete(mut self) -> Result<Self, LightError> {
        let count = self.points.len();
        let wrong = |what: &str| Err(LightError::Mesh(what.to_owned()));
        if self.faces.is_empty() {
            return wrong("it has no triangles");
        }
        if self.faces.iter().flatten().any(|i| *i as usize >= count) {
            return wrong("a triangle has a corner that isn't there");
        }
        for (what, length) in [
            ("normals", self.normals.len()),
            ("places", self.places.len()),
            ("tangents", self.tangents.len()),
            ("colours", self.colours.len()),
        ] {
            if length != 0 && length != count {
                return wrong(&format!("it has {length} {what} for {count} corners"));
            }
        }
        let finite = self
            .points
            .iter()
            .chain(&self.normals)
            .all(|v| v.is_finite())
            && self.places.iter().all(|v| v.is_finite())
            && self.tangents.iter().all(|v| v.is_finite())
            && self.colours.iter().flat_map(|c| c.0).all(f32::is_finite);
        if !finite {
            return wrong("a number isn't finite");
        }
        if self.normals.is_empty() {
            self = self.flat();
        }
        if self.places.is_empty() {
            self.places = vec![Vec2::ZERO; self.points.len()];
        }
        if self.tangents.is_empty() {
            self.tangents = self.tangents_of_places();
        }
        Ok(self)
    }

    /// Move the corners of one that is complete.
    pub(crate) fn bend(
        &mut self,
        points: &[Vec3],
        normals: &[Vec3],
        tangents: &[Vec4],
    ) -> Result<(), LightError> {
        let count = self.points.len();
        let fits = |length: usize| length == 0 || length == count;
        if points.len() != count || !fits(normals.len()) || !fits(tangents.len()) {
            return Err(LightError::Mesh(format!(
                "it has {count} corners, and can't get more or fewer"
            )));
        }
        if !points.iter().chain(normals).all(|v| v.is_finite())
            || !tangents.iter().all(|v| v.is_finite())
        {
            return Err(LightError::Mesh("a number isn't finite".to_owned()));
        }
        self.points.copy_from_slice(points);
        if normals.is_empty() {
            self.normals = self.smooth_normals();
        } else {
            self.normals.copy_from_slice(normals);
        }
        if tangents.is_empty() {
            self.tangents = self.tangents_of_places();
        } else {
            self.tangents.copy_from_slice(tangents);
        }
        Ok(())
    }

    /// The same with corners of its own for each triangle, whose normals are those of the triangle.
    pub fn flat(&self) -> Self {
        let mut flat = Self::default();
        for face in &self.faces {
            let corners = face.map(|i| i as usize);
            let normal = self.across(face).normalize_or(Vec3::Y);
            let first = flat.points.len() as u32;
            for i in corners {
                flat.points.push(self.points[i]);
                flat.normals.push(normal);
                if let Some(place) = self.places.get(i) {
                    flat.places.push(*place);
                }
                if let Some(tangent) = self.tangents.get(i) {
                    flat.tangents.push(*tangent);
                }
                if let Some(colour) = self.colours.get(i) {
                    flat.colours.push(*colour);
                }
            }
            flat.faces.push([first, first + 1, first + 2]);
        }
        flat
    }

    /// The same with normals that change evenly across the triangles.
    pub fn smooth(mut self) -> Self {
        self.normals = self.smooth_normals();
        self
    }

    fn smooth_normals(&self) -> Vec<Vec3> {
        let mut normals = vec![Vec3::ZERO; self.points.len()];
        for face in &self.faces {
            // Longer for larger triangles, which count more.
            let across = self.across(face);
            for i in face {
                normals[*i as usize] += across;
            }
        }
        normals.iter().map(|n| n.normalize_or(Vec3::Y)).collect()
    }

    /// The same, seen from the other side.
    pub fn inside_out(mut self) -> Self {
        for face in &mut self.faces {
            face.swap(1, 2);
        }
        for normal in &mut self.normals {
            *normal = -*normal;
        }
        self
    }

    /// At a right angle to a triangle, and twice as long as its area.
    fn across(&self, face: &[u32; 3]) -> Vec3 {
        let [a, b, c] = face.map(|i| self.points[i as usize]);
        (b - a).cross(c - a)
    }

    /// Area in square metres.
    pub fn area(&self) -> f32 {
        self.faces
            .iter()
            .map(|face| self.across(face).length() / 2.0)
            .sum()
    }

    /// The directions of `x` in pictures.
    fn tangents_of_places(&self) -> Vec<Vec4> {
        let mut along = vec![[Vec3::ZERO; 2]; self.points.len()];
        for face in &self.faces {
            let [a, b, c] = face.map(|i| i as usize);
            let (side, other) = (
                self.points[b] - self.points[a],
                self.points[c] - self.points[a],
            );
            let (s, o) = (
                self.places[b] - self.places[a],
                self.places[c] - self.places[a],
            );
            let turned = s.perp_dot(o);
            if turned == 0.0 {
                continue;
            }
            let x = (side * o.y - other * s.y) / turned;
            let y = (other * s.x - side * o.x) / turned;
            for i in [a, b, c] {
                along[i][0] += x;
                along[i][1] += y;
            }
        }
        along
            .iter()
            .zip(&self.normals)
            .map(|([x, y], n)| {
                let flat = (*x - *n * n.dot(*x)).normalize_or(n.any_orthonormal_vector());
                let hand = if n.cross(flat).dot(*y) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                flat.extend(hand)
            })
            .collect()
    }

    /// Add a sheet of `counts` squares. `at` gives the point and the normal for a place from 0 to 1.
    /// The front is where `x` goes to the right and `y` goes up.
    fn sheet(&mut self, counts: [u32; 2], at: impl Fn(Vec2) -> (Vec3, Vec3)) {
        let first = self.points.len() as u32;
        let [wide, high] = counts;
        for y in 0..=high {
            for x in 0..=wide {
                let place = Vec2::new(x as f32 / wide as f32, y as f32 / high as f32);
                let (point, normal) = at(place);
                self.points.push(point);
                self.normals.push(normal);
                self.places.push(Vec2::new(place.x, 1.0 - place.y));
            }
        }
        for y in 0..high {
            for x in 0..wide {
                let a = first + y * (wide + 1) + x;
                let [b, c, d] = [a + 1, a + wide + 2, a + wide + 1];
                self.faces.extend([[a, b, c], [a, c, d]]);
            }
        }
    }

    /// A rectangle around the origin, which faces up. A picture on it has its top at the far side,
    /// where z is negative, and is repeated every `tile` metres.
    pub fn floor(size: Vec2, tile: f32) -> Self {
        let mut mesh = Self::default();
        mesh.sheet([1, 1], |p| {
            let flat = (p - 0.5) * size;
            (Vec3::new(flat.x, 0.0, -flat.y), Vec3::Y)
        });
        for place in &mut mesh.places {
            *place *= size / tile;
        }
        mesh
    }

    /// A rectangle around the origin, which faces towards z.
    pub fn wall(size: Vec2, tile: f32) -> Self {
        let mut mesh = Self::floor(size, tile);
        for v in mesh.points.iter_mut().chain(&mut mesh.normals) {
            *v = Vec3::new(v.x, -v.z, v.y);
        }
        mesh
    }

    /// A block around the origin. Pictures are repeated every `tile` metres.
    pub fn block(size: Vec3, tile: f32) -> Self {
        let mut mesh = Self::default();
        for (normal, right) in [
            (Vec3::X, Vec3::NEG_Z),
            (Vec3::NEG_X, Vec3::Z),
            (Vec3::Y, Vec3::X),
            (Vec3::NEG_Y, Vec3::X),
            (Vec3::Z, Vec3::X),
            (Vec3::NEG_Z, Vec3::NEG_X),
        ] {
            let up = normal.cross(right);
            let first = mesh.places.len();
            mesh.sheet([1, 1], |p| {
                let point = normal * 0.5 + right * (p.x - 0.5) + up * (p.y - 0.5);
                (point * size, normal)
            });
            let sides = Vec2::new((right * size).length(), (up * size).length()) / tile;
            for place in &mut mesh.places[first..] {
                *place *= sides;
            }
        }
        mesh
    }

    /// A ball around the origin with `around` triangles in a circle.
    pub fn ball(radius: f32, around: u32) -> Self {
        let mut mesh = Self::default();
        let around = around.max(3);
        mesh.sheet([around, (around / 2).max(2)], |p| {
            let (sin, cos) = turned_by(p.x);
            // Exactly at the poles, all corners are at the same place, so that the ball has no holes.
            let (up, out) = match p.y {
                0.0 => (-1.0, 0.0),
                1.0 => (1.0, 0.0),
                y => libm::sincosf((y - 0.5) * std::f32::consts::PI),
            };
            let normal = Vec3::new(sin * out, up, cos * out);
            (normal * radius, normal)
        });
        mesh.without_empty_faces()
    }

    /// An upright cylinder around the origin with flat ends.
    pub fn cylinder(radius: f32, height: f32, around: u32) -> Self {
        Self::turned(
            &[
                Vec2::new(0.0, -height / 2.0),
                Vec2::new(radius, -height / 2.0),
                Vec2::new(radius, height / 2.0),
                Vec2::new(0.0, height / 2.0),
            ],
            around,
            0.6,
        )
    }

    /// What a line makes when it turns around the axis `y`, as on a lathe or a potter's wheel. `line`
    /// has the distance from the axis in `x`. It goes up for a front that faces outwards. Bends of less
    /// than `edge` radians look smooth.
    pub fn turned(line: &[Vec2], around: u32, edge: f32) -> Self {
        let mut mesh = Self::default();
        let outwards = |i: usize| {
            let along = (line[i + 1] - line[i]).normalize_or(Vec2::Y);
            Vec2::new(along.y, -along.x)
        };
        let mut far = 0.0;
        let whole: f32 = line.windows(2).map(|w| w[0].distance(w[1])).sum();
        for i in 0..line.len().saturating_sub(1) {
            let normal = outwards(i);
            // With the next stretch of the line, if there is one that goes on nearly straight.
            let shared = |j: Option<usize>| {
                let other = j.filter(|j| j + 1 < line.len()).map(outwards);
                match other {
                    Some(other) if libm::acosf(normal.dot(other).clamp(-1.0, 1.0)) < edge => {
                        (normal + other).normalize()
                    }
                    _ => normal,
                }
            };
            let ends = [shared(i.checked_sub(1)), shared(Some(i + 1))];
            let first = mesh.places.len();
            let length = line[i].distance(line[i + 1]);
            mesh.sheet([around, 1], |p| {
                let (sin, cos) = turned_by(p.x);
                let turn = |v: Vec2| Vec3::new(sin * v.x, v.y, cos * v.x);
                let normal = ends[0].lerp(ends[1], p.y);
                (turn(line[i].lerp(line[i + 1], p.y)), turn(normal))
            });
            for place in &mut mesh.places[first..] {
                place.y = 1.0 - (far + (1.0 - place.y) * length) / whole;
            }
            far += length;
        }
        mesh.without_empty_faces()
    }

    /// The same without triangles that have no area.
    fn without_empty_faces(mut self) -> Self {
        let mut faces = std::mem::take(&mut self.faces);
        faces.retain(|face| {
            let [a, b, c] = face.map(|i| self.points[i as usize]);
            let longest = a
                .distance_squared(b)
                .max(b.distance_squared(c))
                .max(c.distance_squared(a));
            self.across(face).length() > 1e-4 * longest
        });
        self.faces = faces;
        self
    }

    /// The middle of the box around it.
    pub(crate) fn middle(&self) -> Vec3 {
        let low = self.points.iter().fold(Vec3::INFINITY, |a, p| a.min(*p));
        let high = self
            .points
            .iter()
            .fold(Vec3::NEG_INFINITY, |a, p| a.max(*p));
        (low + high) / 2.0
    }

    /// How far it goes from there.
    pub(crate) fn radius(&self) -> f32 {
        let middle = self.middle();
        let far = |a: f32, p: &Vec3| a.max(p.distance_squared(middle));
        libm::sqrtf(self.points.iter().fold(0.0, far))
    }

    /// Whether it has an inside: each edge of a triangle belongs to another one as well.
    pub fn is_closed(&self) -> bool {
        // Corners at the same place count as one, because pictures and normals can split them.
        let mut order: Vec<u32> = (0..self.points.len() as u32).collect();
        let bits = |i: u32| {
            self.points[i as usize]
                .to_array()
                .map(|v| (v + 0.0).to_bits())
        };
        order.sort_unstable_by_key(|i| bits(*i));
        let mut same = vec![0; self.points.len()];
        let mut first = 0;
        for i in 0..order.len() {
            if i == 0 || bits(order[i]) != bits(order[i - 1]) {
                first = order[i];
            }
            same[order[i] as usize] = first;
        }
        let mut edges: Vec<(u32, u32, i32)> = self
            .faces
            .iter()
            .flat_map(|face| {
                let [a, b, c] = face.map(|i| same[i as usize]);
                [(a, b), (b, c), (c, a)]
            })
            .filter(|(a, b)| a != b)
            .map(|(a, b)| if a < b { (a, b, 1) } else { (b, a, -1) })
            .collect();
        edges.sort_unstable();
        edges
            .chunk_by(|a, b| (a.0, a.1) == (b.0, b.1))
            .all(|edge| edge.iter().map(|e| e.2).sum::<i32>() == 0)
    }

    /// The same after a function has moved each point. Its normals are made anew.
    pub fn moved(mut self, to: impl Fn(Vec3) -> Vec3) -> Self {
        for point in &mut self.points {
            *point = to(*point);
        }
        self.tangents.clear();
        self.smooth()
    }
}

/// The sine and cosine of a part of a whole turn, which ends exactly where it began.
fn turned_by(part: f32) -> (f32, f32) {
    let part = if part == 1.0 { 0.0 } else { part };
    libm::sincosf(part * std::f32::consts::TAU)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_face_outwards() {
        let shapes = [
            ("block", Mesh::block(Vec3::new(1.0, 2.0, 3.0), 1.0), 22.0),
            ("ball", Mesh::ball(1.0, 64), 12.566),
            ("cylinder", Mesh::cylinder(1.0, 2.0, 64), 18.85),
        ];
        for (name, mesh, area) in shapes {
            let mesh = mesh.complete().expect("shapes are fine");
            let close = (mesh.area() / area - 1.0).abs();
            assert!(close < 0.004, "{name}: {}", mesh.area());
            for face in &mesh.faces {
                let [a, b, c] = face.map(|i| i as usize);
                let across = mesh.across(face);
                let middle = (mesh.points[a] + mesh.points[b] + mesh.points[c]) / 3.0;
                assert!(across.dot(middle) > 0.0, "{name} at {middle}");
                assert!(across.dot(mesh.normals[a]) > 0.0, "{name} at {middle}");
            }
        }
        for (mesh, closed) in [
            (Mesh::block(Vec3::ONE, 1.0), true),
            (Mesh::block(Vec3::ONE, 1.0).inside_out(), true),
            (Mesh::ball(0.3, 24), true),
            (Mesh::cylinder(0.2, 1.0, 17), true),
            (Mesh::floor(Vec2::ONE, 1.0), false),
            (Mesh::wall(Vec2::ONE, 1.0), false),
            (Mesh::ball(0.3, 7), true),
            (Mesh::ball(1.7, 96), true),
        ] {
            assert_eq!(mesh.is_closed(), closed);
        }
        let floor = Mesh::floor(Vec2::ONE, 1.0);
        assert!(floor.faces.iter().all(|face| floor.across(face).y > 0.0));
        let wall = Mesh::wall(Vec2::ONE, 1.0);
        assert!(wall.faces.iter().all(|face| wall.across(face).z > 0.0));
    }

    #[test]
    fn pictures_on_surfaces_know_their_direction() {
        let mesh = Mesh::wall(Vec2::ONE, 1.0).complete().expect("it is fine");
        for (tangent, normal) in mesh.tangents.iter().zip(&mesh.normals) {
            assert!(tangent.truncate().abs_diff_eq(Vec3::X, 1e-6));
            // Down in the picture is down on the wall.
            let down = normal.cross(tangent.truncate()) * tangent.w;
            assert!(down.abs_diff_eq(Vec3::NEG_Y, 1e-6), "{down}");
        }
    }

    #[test]
    fn broken_meshes_are_refused() {
        let good = Mesh::ball(1.0, 8);
        assert!(good.clone().complete().is_ok());
        assert!(Mesh::default().complete().is_err());
        let mut broken = good.clone();
        broken.faces[0][1] = 9999;
        assert!(broken.complete().is_err());
        let mut broken = good.clone();
        broken.normals.pop();
        assert!(broken.complete().is_err());
        let mut broken = good;
        broken.points[3].x = f32::NAN;
        assert!(broken.complete().is_err());
    }
}
