//! Shapes to build with. All of them that aren't sheets are closed, and their places in pictures are
//! in metres, so that [`Mesh::for_skin`] fits them to any surface. Grain runs along `x` of a picture,
//! which is the longest side of a [`rounded`] box and the way along a [`sweep`].

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{Affine3A, Mat3, Quat, Vec2, Vec3};

use crate::craft::Skin;
use crate::craft::noise::{mix, smooth, waves};
use crate::{Bands, Mesh};

impl Mesh {
    /// Several shapes as one. They all need normals and places.
    pub fn joined(parts: impl IntoIterator<Item = Self>) -> Self {
        let mut all = Self::default();
        for part in parts {
            let first = all.points.len() as u32;
            all.points.extend(part.points);
            all.normals.extend(part.normals);
            all.places.extend(part.places);
            if !(all.colours.is_empty() && part.colours.is_empty()) {
                all.colours.resize(first as usize, Bands::ALL);
                all.colours.extend(part.colours);
                all.colours.resize(all.points.len(), Bands::ALL);
            }
            all.faces
                .extend(part.faces.iter().map(|face| face.map(|i| i + first)));
        }
        all
    }

    /// The same shape somewhere else, turned or stretched.
    pub fn placed(mut self, place: Affine3A) -> Self {
        let across = Mat3::from(place.matrix3).inverse().transpose();
        for point in &mut self.points {
            *point = place.transform_point3(*point);
        }
        for normal in &mut self.normals {
            *normal = (across * *normal).normalize_or(Vec3::Y);
        }
        if place.matrix3.determinant() < 0.0 {
            for face in &mut self.faces {
                face.swap(1, 2);
            }
        }
        self.tangents.clear();
        self
    }

    /// The same at another place.
    pub fn at(self, x: f32, y: f32, z: f32) -> Self {
        self.placed(Affine3A::from_translation(Vec3::new(x, y, z)))
    }

    /// The same, turned around the vertical axis by so many degrees to the left.
    pub fn turned_by(self, degrees: f32) -> Self {
        self.placed(Affine3A::from_rotation_y(degrees.to_radians()))
    }

    /// The same with its pictures moved, so that two boards don't look alike.
    pub fn shifted(mut self, by: Vec2) -> Self {
        for place in &mut self.places {
            *place += by;
        }
        self
    }

    /// The same with pictures turned by a right angle, for grain that runs the other way.
    pub fn across_grain(mut self) -> Self {
        for place in &mut self.places {
            *place = Vec2::new(place.y, -place.x);
        }
        self
    }

    /// The same with places that go to 1, as in a picture, stretched to so many metres.
    pub fn for_metres(mut self, metres: f32) -> Self {
        for place in &mut self.places {
            *place *= metres;
        }
        self
    }

    /// Places in metres as parts of the pictures of a surface.
    pub fn for_skin(mut self, skin: &Skin) -> Self {
        for place in &mut self.places {
            *place /= skin.metres;
        }
        self
    }

    /// Cubic metres inside of a closed shape. Less than nothing if it is inside out.
    pub fn volume(&self) -> f32 {
        let middle = self.middle();
        let sum: f64 = self
            .faces
            .iter()
            .map(|face| {
                let [a, b, c] = face.map(|i| self.points[i as usize] - middle);
                f64::from(a.dot(b.cross(c)))
            })
            .sum();
        (sum / 6.0) as f32
    }

    /// Turn it inside out if it is the wrong way around.
    pub(crate) fn outwards(self) -> Self {
        if self.volume() < 0.0 {
            self.inside_out()
        } else {
            self
        }
    }

    /// The same with normals that change evenly, also where corners at one place are apart because of
    /// their pictures.
    fn smooth_all(mut self) -> Self {
        let mut all = std::collections::BTreeMap::<[u32; 3], Vec3>::new();
        let key = |p: Vec3| p.to_array().map(|v| (v + 0.0).to_bits());
        for face in &self.faces {
            let [a, b, c] = face.map(|i| self.points[i as usize]);
            let across = (b - a).cross(c - a);
            for p in [a, b, c] {
                *all.entry(key(p)).or_default() += across;
            }
        }
        self.normals = self
            .points
            .iter()
            .map(|p| {
                all.get(&key(*p))
                    .copied()
                    .unwrap_or_default()
                    .normalize_or(Vec3::Y)
            })
            .collect();
        self
    }

    /// Add a triangle, unless two of its corners are at the same place.
    fn face(&mut self, face: [u32; 3]) {
        let [a, b, c] = face.map(|i| self.points[i as usize]);
        if a != b && b != c && c != a {
            self.faces.push(face);
        }
    }

    fn corner(&mut self, point: Vec3, normal: Vec3, place: Vec2) -> u32 {
        self.points.push(point);
        self.normals.push(normal);
        self.places.push(place);
        self.points.len() as u32 - 1
    }

    /// Four corners, in a circle.
    pub(crate) fn quad(&mut self, points: [Vec3; 4], normals: [Vec3; 4], places: [Vec2; 4]) {
        let [a, b, c, d] = std::array::from_fn(|i| self.corner(points[i], normals[i], places[i]));
        self.face([a, b, c]);
        self.face([a, c, d]);
    }

    /// Triangles between rows of corners that are already there.
    fn between(&mut self, first: u32, wide: u32, rows: u32) {
        for y in 0..rows {
            for x in 0..wide {
                let a = first + y * (wide + 1) + x;
                let [b, c, d] = [a + 1, a + wide + 2, a + wide + 1];
                self.face([a, b, c]);
                self.face([a, c, d]);
            }
        }
    }
}

/// A box around the origin whose edges are round, as those of all real things. `edge` is their radius:
/// 2 mm for furniture. Its corners have `steps` squares for each half of an edge.
pub fn rounded_fine(size: Vec3, edge: f32, steps: u32) -> Mesh {
    rounded_lines(size, edge, steps, 1)
}

/// The same with each side in `parts` between its edges.
fn rounded_lines(size: Vec3, edge: f32, steps: u32, parts: u32) -> Mesh {
    let half = size / 2.0;
    let edge = edge.min(half.min_element() * 0.999);
    let steps = steps.max(1);
    // The same numbers on both sides of an edge, so that it is closed.
    let lines = |half: f32| -> Vec<f32> {
        let bow = (0..=steps).map(|i| edge * libm::tanf(i as f32 / steps as f32 * PI / 4.0));
        let mut up: Vec<f32> = bow.map(|b| half - edge + b).collect();
        if let Some(last) = up.last_mut() {
            *last = half;
        }
        let between = (1..parts).map(|i| (half - edge) * (2.0 * i as f32 / parts as f32 - 1.0));
        let between: Vec<f32> = between.collect();
        up.iter()
            .rev()
            .map(|v| -v)
            .chain(between)
            .chain(up.iter().copied())
            .collect()
    };
    let lines = [lines(half.x), lines(half.y), lines(half.z)];
    let longest = if size.x >= size.y && size.x >= size.z {
        0
    } else if size.y >= size.z {
        1
    } else {
        2
    };
    let mut mesh = Mesh::default();
    for axis in 0..3 {
        let (mut u, mut v) = ((axis + 1) % 3, (axis + 2) % 3);
        if v == longest {
            std::mem::swap(&mut u, &mut v);
        }
        for sign in [1.0, -1.0] {
            let first = mesh.points.len() as u32;
            let count = lines[u].len() as u32;
            for y in &lines[v] {
                for x in &lines[u] {
                    let mut q = Vec3::ZERO;
                    q[axis] = half[axis] * sign;
                    q[u] = *x;
                    q[v] = *y;
                    let inner = q.clamp(edge - half, half - edge);
                    let normal = (q - inner).normalize_or(Vec3::Y);
                    let shift = axis as f32 * 0.37 + sign * 0.11;
                    mesh.corner(
                        inner + normal * edge,
                        normal,
                        Vec2::new(*x + shift, -*y + shift * 1.7),
                    );
                }
            }
            // Which way around depends on the axes.
            let right_handed = (u + 1) % 3 == v;
            for y in 0..lines[v].len() as u32 - 1 {
                for x in 0..count - 1 {
                    let a = first + y * count + x;
                    let (b, c, d) = (a + 1, a + count + 1, a + count);
                    if right_handed == (sign > 0.0) {
                        mesh.faces.extend([[a, b, c], [a, c, d]]);
                    } else {
                        mesh.faces.extend([[a, c, b], [a, d, c]]);
                    }
                }
            }
        }
    }
    mesh
}

/// [`rounded_fine`] with as many triangles as things need that one doesn't look at from very close.
pub fn rounded(size: Vec3, edge: f32) -> Mesh {
    rounded_fine(size, edge, 1)
}

/// The same between two corners.
pub fn rounded_between(low: Vec3, high: Vec3, edge: f32) -> Mesh {
    let middle = (low + high) / 2.0;
    rounded(high - low, edge).at(middle.x, middle.y, middle.z)
}

/// A way for a pipe: straight from corner to corner, with bends of this radius that have `steps` pieces.
pub fn bent(corners: &[Vec3], radius: f32, steps: u32) -> Vec<Vec3> {
    let mut path = vec![corners[0]];
    for w in corners.windows(3) {
        let back = (w[0] - w[1]).normalize_or_zero();
        let on = (w[2] - w[1]).normalize_or_zero();
        let along = -back;
        let turn = libm::acosf(along.dot(on).clamp(-1.0, 1.0));
        let inside = (on - along * on.dot(along)).normalize_or_zero();
        if turn < 1e-3 || inside == Vec3::ZERO {
            path.push(w[1]);
            continue;
        }
        let start = w[1] + back * (radius * libm::tanf(turn / 2.0));
        for i in 0..=steps.max(1) {
            let (sin, cos) = libm::sincosf(turn * i as f32 / steps.max(1) as f32);
            path.push(start + along * (radius * sin) + inside * (radius * (1.0 - cos)));
        }
    }
    path.extend(corners.last());
    path
}

/// A line that goes smoothly through all points, with `steps` pieces between two of them (Catmull and
/// Rom 1974).
pub fn curve<V>(points: &[V], steps: u32) -> Vec<V>
where
    V: Copy
        + std::ops::Add<Output = V>
        + std::ops::Sub<Output = V>
        + std::ops::Mul<f32, Output = V>,
{
    let count = points.len();
    let mut line = vec![];
    for i in 0..count.saturating_sub(1) {
        let b = points[i];
        let c = points[i + 1];
        let a = if i > 0 { points[i - 1] } else { b + b - c };
        let d = if i + 2 < count {
            points[i + 2]
        } else {
            c + c - b
        };
        for step in 0..steps {
            let t = step as f32 / steps as f32;
            let (t2, t3) = (t * t, t * t * t);
            line.push(
                a * (0.5 * (-t + 2.0 * t2 - t3))
                    + b * (0.5 * (2.0 - 5.0 * t2 + 3.0 * t3))
                    + c * (0.5 * (t + 4.0 * t2 - 3.0 * t3))
                    + d * (0.5 * (t3 - t2)),
            );
        }
    }
    line.extend(points.last());
    line
}

/// Something hollow from a lathe, `thick` metres thick: a glass, a bowl or a lamp shade. `line` is its
/// outside, from below to its rim. If it begins at the axis, the shape has a floor.
pub fn shell(line: &[Vec2], thick: f32, around: u32, crease: f32) -> Mesh {
    let last = line.len() - 1;
    let out = |i: usize| {
        let along = (line[i + 1] - line[i]).normalize_or(Vec2::Y);
        Vec2::new(along.y, -along.x)
    };
    let mut all = line.to_vec();
    for i in (0..=last).rev() {
        let (a, b) = (out(i.saturating_sub(1)), out(i.min(last - 1)));
        let normal = (a + b).normalize_or(a);
        let mut p = line[i] - normal * (thick / normal.dot(a).max(0.5));
        p.x = p.x.max(0.0);
        if line[i].x == 0.0 {
            p = Vec2::new(0.0, line[i].y - normal.y.signum() * thick);
        }
        all.push(p);
    }
    if line[0].x > 0.0 {
        all.push(line[0]);
    }
    lathe(&all, around, crease)
}

/// What a line makes when it turns around the axis `y`, as on a lathe. `line` has the distance from the
/// axis in `x`, and goes up for a front that faces outwards. For a closed shape it begins and ends at
/// the axis, or goes back to where it began. Bends of less than `crease` radians look smooth.
pub fn lathe(line: &[Vec2], around: u32, crease: f32) -> Mesh {
    let around = around.max(3);
    let turns: Vec<Vec2> = (0..=around)
        .map(|i| {
            let (sin, cos) = libm::sincosf((i % around) as f32 / around as f32 * TAU);
            Vec2::new(sin, cos)
        })
        .collect();
    let out = |i: usize| {
        let along = (line[i + 1] - line[i]).normalize_or(Vec2::Y);
        Vec2::new(along.y, -along.x)
    };
    let last = line.len() - 1;
    let ring = line[0] == line[last] && line[0].x > 0.0;
    let widest = line.iter().fold(0.0_f32, |a, p| a.max(p.x));
    let mut mesh = Mesh::default();
    let mut far = 0.0;
    for i in 0..last {
        let normal = out(i);
        let shared = |other: Option<usize>| match other.map(out) {
            Some(other) if normal.dot(other) > libm::cosf(crease) => (normal + other).normalize(),
            _ => normal,
        };
        let before = if i > 0 {
            Some(i - 1)
        } else {
            ring.then(|| last - 1)
        };
        let after = if i + 1 < last {
            Some(i + 1)
        } else {
            ring.then_some(0)
        };
        let first = mesh.points.len() as u32;
        let length = line[i].distance(line[i + 1]);
        for (p, n, y) in [
            (line[i], shared(before), far),
            (line[i + 1], shared(after), far + length),
        ] {
            for (j, turn) in turns.iter().enumerate() {
                let at = Vec3::new(turn.x * p.x, p.y, turn.y * p.x);
                let normal = Vec3::new(turn.x * n.x, n.y, turn.y * n.x);
                let x = j as f32 / around as f32 * TAU * widest;
                mesh.corner(at, normal, Vec2::new(x, -y));
            }
        }
        mesh.between(first, around, 1);
        far += length;
    }
    mesh
}

/// Which corners of a polygon make up its triangles.
fn triangles(outline: &[Vec2]) -> Vec<[u32; 3]> {
    let mut left: Vec<usize> = (0..outline.len()).collect();
    let area: f32 = (0..outline.len())
        .map(|i| outline[i].perp_dot(outline[(i + 1) % outline.len()]))
        .sum();
    if area < 0.0 {
        left.reverse();
    }
    let mut all = vec![];
    while left.len() > 3 {
        let count = left.len();
        let ear = (0..count).find(|i| {
            let [a, b, c] = [
                left[(i + count - 1) % count],
                left[*i],
                left[(i + 1) % count],
            ];
            let [p, q, r] = [a, b, c].map(|i| outline[i]);
            if (q - p).perp_dot(r - q) <= 1e-12 {
                return false;
            }
            left.iter().all(|&j| {
                let v = outline[j];
                j == a
                    || j == b
                    || j == c
                    || v == p
                    || v == q
                    || v == r
                    || (q - p).perp_dot(v - p) < 0.0
                    || (r - q).perp_dot(v - q) < 0.0
                    || (p - r).perp_dot(v - r) < 0.0
            })
        });
        // A polygon that crosses itself has no ear left. Then any corner will do.
        let i = ear.unwrap_or(0);
        all.push([
            left[(i + count - 1) % count] as u32,
            left[i] as u32,
            left[(i + 1) % count] as u32,
        ]);
        left.remove(i);
    }
    all.push([left[0] as u32, left[1] as u32, left[2] as u32]);
    all
}

/// A rectangle with round corners, as one of the rings of a [`loft`]. It lies flat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    /// Its middle.
    pub middle: Vec3,
    /// How far it goes along `x` and `z`. At 0 in both, it is a point.
    pub size: Vec2,
    /// Radius of its corners.
    pub radius: f32,
}

impl Ring {
    /// One above the origin.
    pub fn new(y: f32, x: f32, z: f32, radius: f32) -> Self {
        Self {
            middle: Vec3::Y * y,
            size: Vec2::new(x, z),
            radius,
        }
    }

    /// A point above the origin, to begin and to end with.
    pub fn point(y: f32) -> Self {
        Self::new(y, 0.0, 0.0, 0.0)
    }

    /// The same ring somewhere else.
    pub fn moved(mut self, x: f32, z: f32) -> Self {
        self.middle += Vec3::new(x, 0.0, z);
        self
    }
}

/// A skin over rings, one after the other: tubs, sinks, soap and hulls. For a closed shape it begins
/// and ends with a point. Bends of less than `crease` radians from ring to ring look smooth.
pub fn loft(rings: &[Ring], steps: u32, crease: f32) -> Mesh {
    let around = 4 * (steps + 1);
    let outline: Vec<(Vec2, Vec2)> = (0..=around)
        .map(|i| {
            let i = i % around;
            let corner = i / (steps + 1);
            let to = [
                Vec2::new(1.0, 1.0),
                Vec2::new(-1.0, 1.0),
                Vec2::new(-1.0, -1.0),
                Vec2::new(1.0, -1.0),
            ];
            (to[corner as usize], quarter(corner, i % (steps + 1), steps))
        })
        .collect();
    let at = |ring: &Ring, i: usize| {
        let radius = ring.radius.min(ring.size.min_element() / 2.0);
        let p = outline[i].0 * (ring.size / 2.0 - radius) + outline[i].1 * radius;
        ring.middle + Vec3::new(p.x, 0.0, p.y)
    };
    let across = |band: usize, i: usize| {
        let along = at(&rings[band + 1], i) - at(&rings[band], i);
        let out = outline[i].1;
        Vec3::new(-out.y, 0.0, out.x)
            .cross(along)
            .normalize_or(Vec3::Y)
    };
    let bands = rings.len() - 1;
    let widest = rings
        .iter()
        .fold(0.0_f32, |a, ring| a.max(ring.size.x + ring.size.y))
        * 2.0;
    let mut mesh = Mesh::default();
    let mut far = 0.0;
    for band in 0..bands {
        let first = mesh.points.len() as u32;
        let long = (at(&rings[band + 1], 0) - at(&rings[band], 0)).length();
        for (ring, next, y) in [
            (band, band.checked_sub(1), far),
            (band + 1, (band + 1 < bands).then_some(band + 1), far + long),
        ] {
            for i in 0..=around as usize {
                let own = across(band, i);
                let normal = match next.map(|other| across(other, i)) {
                    Some(other) if own.dot(other) > libm::cosf(crease) => (own + other).normalize(),
                    _ => own,
                };
                let x = i as f32 / around as f32 * widest;
                mesh.corner(at(&rings[ring], i), normal, Vec2::new(x, -y));
            }
        }
        mesh.between(first, around, 1);
        far += long;
    }
    mesh.outwards()
}

/// Move an outline along a path: mouldings, rails, frames and ribs. `section` is a closed outline
/// whose `x` goes to the right and `y` up, seen along the path, for a path that begins with this `up`.
/// A path that ends where it began becomes a ring with mitred corners. Bends of less than `crease`
/// radians look smooth, in the path and in the outline.
pub fn sweep(path: &[Vec3], section: &[Vec2], up: Vec3, crease: f32) -> Mesh {
    let mut section = section.to_vec();
    let turns: f32 = (0..section.len())
        .map(|i| section[i].perp_dot(section[(i + 1) % section.len()]))
        .sum();
    if turns < 0.0 {
        section.reverse();
    }
    let count = path.len() - 1;
    let ring = path[0].distance(path[count]) < 1e-5;
    let along: Vec<Vec3> = path
        .windows(2)
        .map(|w| (w[1] - w[0]).normalize_or(Vec3::Y))
        .collect();
    // The frame of each stretch: that of the one before, turned as little as possible.
    let mut frames = vec![];
    let mut right = along[0]
        .cross(up)
        .try_normalize()
        .unwrap_or_else(|| along[0].any_orthonormal_vector());
    let mut last = along[0];
    for d in &along {
        right = Quat::from_rotation_arc(last, *d) * right;
        right = (right - *d * d.dot(right)).normalize();
        frames.push((right, right.cross(*d)));
        last = *d;
    }
    let before = |i: usize| {
        if ring {
            Some((i + count - 1) % count)
        } else {
            i.checked_sub(1)
        }
    };
    let after = |i: usize| {
        if ring {
            Some((i + 1) % count)
        } else {
            Some(i + 1).filter(|i| *i < count)
        }
    };
    let sides = section.len();
    // Corners of the outline at each joint, on the plane between both stretches.
    let joint = |i: usize| -> Vec<Vec3> {
        let next = if ring { i % count } else { i.min(count - 1) };
        let old = before(i).unwrap_or(0);
        let across = along[old] + along[next];
        let (right, up) = frames[next];
        let d = along[next];
        section
            .iter()
            .map(|p| {
                let off = right * p.x + up * p.y;
                path[if ring { i % count } else { i }] + off
                    - d * (off.dot(across) / d.dot(across).max(1e-3))
            })
            .collect()
    };
    let joints: Vec<Vec<Vec3>> = (0..=count).map(joint).collect();
    let out = |j: usize| {
        let edge = section[(j + 1) % sides] - section[j];
        Vec2::new(edge.y, -edge.x).normalize_or(Vec2::X)
    };
    let sharp = libm::cosf(crease);
    let mut around = vec![0.0];
    for j in 0..sides {
        around.push(around[j] + section[j].distance(section[(j + 1) % sides]));
    }
    let mut mesh = Mesh::default();
    let mut far = 0.0;
    for i in 0..count {
        let length = path[i].distance(path[i + 1]);
        let ends = [before(i), after(i)].map(|k| k.filter(|k| along[*k].dot(along[i]) > sharp));
        for j in 0..sides {
            let next = (j + 1) % sides;
            let flat = out(j);
            let bend = |other: usize| {
                let n = out(other);
                if n.dot(flat) > sharp {
                    (n + flat).normalize()
                } else {
                    flat
                }
            };
            let corners = [bend((j + sides - 1) % sides), bend(next)];
            let normal = |n: Vec2, end: Option<usize>| {
                let of = |k: usize| frames[k].0 * n.x + frames[k].1 * n.y;
                end.map_or_else(|| of(i), |other| (of(i) + of(other)).normalize_or(of(i)))
            };
            mesh.quad(
                [
                    joints[i][j],
                    joints[i + 1][j],
                    joints[i + 1][next],
                    joints[i][next],
                ],
                [
                    normal(corners[0], ends[0]),
                    normal(corners[0], ends[1]),
                    normal(corners[1], ends[1]),
                    normal(corners[1], ends[0]),
                ],
                [
                    Vec2::new(far, around[j]),
                    Vec2::new(far + length, around[j]),
                    Vec2::new(far + length, around[j + 1]),
                    Vec2::new(far, around[j + 1]),
                ],
            );
        }
        far += length;
    }
    if !ring {
        let faces = triangles(&section);
        for (joint, normal, front) in [
            (&joints[0], -along[0], true),
            (&joints[count], along[count - 1], false),
        ] {
            let first = mesh.points.len() as u32;
            for (p, q) in joint.iter().zip(&section) {
                mesh.corner(*p, normal, *q);
            }
            for [a, b, c] in &faces {
                let face = if front { [a, b, c] } else { [a, c, b] };
                mesh.faces.push(face.map(|i| i + first));
            }
        }
    }
    mesh
}

/// A board or a plate of any outline, `thick` along `z` and in the middle of it.
pub fn extrude(outline: &[Vec2], thick: f32, crease: f32) -> Mesh {
    sweep(
        &[
            Vec3::new(0.0, 0.0, thick / 2.0),
            Vec3::new(0.0, 0.0, -thick / 2.0),
        ],
        outline,
        Vec3::Y,
        crease,
    )
}

/// A direction in one of the four quarters of a circle, exact at their ends.
fn quarter(corner: u32, step: u32, steps: u32) -> Vec2 {
    let p = if step == 0 {
        Vec2::X
    } else if step == steps {
        Vec2::Y
    } else {
        let (sin, cos) = libm::sincosf(step as f32 / steps as f32 * FRAC_PI_2);
        Vec2::new(cos, sin)
    };
    (0..corner).fold(p, |p, _| p.perp())
}

/// An outline with round corners: a rectangle of `size` around the origin.
pub fn round_rectangle(size: Vec2, radius: f32, steps: u32) -> Vec<Vec2> {
    let half = size / 2.0 - radius;
    let mut line = vec![];
    for (i, corner) in [
        Vec2::new(1.0, 1.0),
        Vec2::new(-1.0, 1.0),
        Vec2::new(-1.0, -1.0),
        Vec2::new(1.0, -1.0),
    ]
    .into_iter()
    .enumerate()
    {
        for step in 0..=steps {
            line.push(corner * half + quarter(i as u32, step, steps) * radius);
        }
    }
    line
}

/// A circle as an outline.
pub fn circle(radius: f32, around: u32) -> Vec<Vec2> {
    (0..around)
        .map(|i| {
            let (sin, cos) = libm::sincosf(i as f32 / around as f32 * TAU);
            Vec2::new(cos, sin) * radius
        })
        .collect()
}

/// A round pipe along a path, with round ends. `radius` gets how far along it is, from 0 to 1.
pub fn tube(path: &[Vec3], radius: impl Fn(f32) -> f32, around: u32) -> Mesh {
    let count = path.len();
    let mut lengths = vec![0.0];
    for w in path.windows(2) {
        lengths.push(lengths[lengths.len() - 1] + w[0].distance(w[1]));
    }
    let whole = lengths[count - 1].max(1e-9);
    let direction = |i: usize| {
        let (a, b) = (path[i.saturating_sub(1)], path[(i + 1).min(count - 1)]);
        (b - a).normalize_or(Vec3::Y)
    };
    let turns: Vec<Vec2> = (0..=around)
        .map(|i| {
            let (sin, cos) = libm::sincosf((i % around) as f32 / around as f32 * TAU);
            Vec2::new(cos, sin)
        })
        .collect();
    let mut last = direction(0);
    let mut right = last.any_orthonormal_vector();
    let mut mesh = Mesh::default();
    let mut rows = 0;
    let mut row = |mesh: &mut Mesh,
                   middle: Vec3,
                   right: Vec3,
                   up: Vec3,
                   along: Vec3,
                   r: f32,
                   lift: f32,
                   y: f32| {
        for (j, turn) in turns.iter().enumerate() {
            let out = right * turn.x + up * turn.y;
            let normal = (out + along * lift).normalize_or(along);
            let x = j as f32 / around as f32 * TAU * r.max(1e-4);
            // The tip is one point.
            let at = if r == 0.0 { middle } else { middle + out * r };
            mesh.corner(at, normal, Vec2::new(y, x));
        }
        rows += 1;
    };
    for i in 0..count {
        let d = direction(i);
        right = Quat::from_rotation_arc(last, d) * right;
        right = (right - d * d.dot(right)).normalize();
        last = d;
        let up = d.cross(right);
        let r = radius(lengths[i] / whole);
        // A half ball at each end, as three rings.
        const CAP: [(f32, f32); 2] = [(0.0, 1.0), (0.707, 0.707)];
        if i == 0 {
            for (wide, long) in CAP {
                let lift = if wide > 0.0 { -long / wide } else { -1e6 };
                row(
                    &mut mesh,
                    path[i] - d * r * long,
                    right,
                    up,
                    d,
                    r * wide,
                    lift,
                    -r * long,
                );
            }
        }
        row(&mut mesh, path[i], right, up, d, r, 0.0, lengths[i]);
        if i == count - 1 {
            for (wide, long) in CAP.into_iter().rev() {
                let lift = if wide > 0.0 { long / wide } else { 1e6 };
                row(
                    &mut mesh,
                    path[i] + d * r * long,
                    right,
                    up,
                    d,
                    r * wide,
                    lift,
                    lengths[i] + r * long,
                );
            }
        }
    }
    mesh.between(0, around, rows - 1);
    mesh.outwards()
}

/// Points on a bow around the origin in the plane of `x` and `y`, from one angle in degrees to another.
pub fn bow(radius: f32, from: f32, to: f32, steps: u32) -> Vec<Vec2> {
    (0..=steps)
        .map(|i| {
            let turn = mix(from, to, i as f32 / steps as f32).to_radians();
            let (sin, cos) = libm::sincosf(turn);
            Vec2::new(cos, sin) * radius
        })
        .collect()
}

/// The same shape with flat triangles and sharp edges, such as a column with eight sides.
pub fn facets(mesh: &Mesh) -> Mesh {
    let mut out = Mesh::default();
    for face in &mesh.faces {
        let corners = face.map(|i| mesh.points[i as usize]);
        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        let first = out.points.len() as u32;
        for (i, point) in face.iter().zip(corners) {
            out.points.push(point);
            out.normals.push(normal.normalize_or(Vec3::Y));
            out.places.push(mesh.places[*i as usize]);
        }
        out.faces.push([first, first + 1, first + 2]);
    }
    out
}

/// A sheet with a function for its points: it gets places from 0 to 1 to the right and up. The front
/// is where that is so. `size` is how large the cloth is, for its pictures. Sheets need a matter that
/// is `thin`.
pub fn sheet(counts: [u32; 2], size: Vec2, at: impl Fn(Vec2) -> Vec3) -> Mesh {
    let [wide, high] = counts;
    let mut mesh = Mesh::default();
    let step = Vec2::new(0.3 / wide as f32, 0.3 / high as f32);
    for y in 0..=high {
        for x in 0..=wide {
            let p = Vec2::new(x as f32 / wide as f32, y as f32 / high as f32);
            let right = at(p + Vec2::X * step) - at(p - Vec2::X * step);
            let up = at(p + Vec2::Y * step) - at(p - Vec2::Y * step);
            let normal = right.cross(up).normalize_or(Vec3::Z);
            mesh.corner(at(p), normal, Vec2::new(p.x, 1.0 - p.y) * size);
        }
    }
    mesh.between(0, wide, high);
    mesh
}

/// The same, but `thick` metres to the back, with a border: a rug, a mattress or a vault.
pub fn thick_sheet(counts: [u32; 2], size: Vec2, thick: f32, at: impl Fn(Vec2) -> Vec3) -> Mesh {
    let front = sheet(counts, size, &at);
    let [wide, high] = counts;
    let mut back = front.clone();
    for (point, normal) in back.points.iter_mut().zip(&front.normals) {
        *point -= *normal * thick;
    }
    let mut mesh = Mesh::default();
    let row = wide + 1;
    let edge: Vec<u32> = (0..wide)
        .chain((0..high).map(|y| y * row + wide))
        .chain((0..wide).map(|x| high * row + wide - x))
        .chain((0..high).map(|y| (high - y) * row))
        .collect();
    let mut far = 0.0;
    for (i, from) in edge.iter().enumerate() {
        let to = edge[(i + 1) % edge.len()];
        let [a, b] = [*from, to].map(|i| front.points[i as usize]);
        let [c, d] = [to, *from].map(|i| back.points[i as usize]);
        let normal = (d - a).cross(b - a).normalize_or(Vec3::Y);
        let next = far + a.distance(b);
        mesh.quad(
            [a, d, c, b],
            [normal; 4],
            [
                Vec2::new(far, 0.0),
                Vec2::new(far, thick),
                Vec2::new(next, thick),
                Vec2::new(next, 0.0),
            ],
        );
        far = next;
    }
    Mesh::joined([front, back.inside_out(), mesh]).outwards()
}

/// A cushion around the origin, with corners that are thinner than the middle. It lies flat.
pub fn cushion(size: Vec3, soft: f32, seed: u32) -> Mesh {
    let steps = 14;
    let half = |p: Vec2, sign: f32| {
        let q = p * 2.0 - 1.0;
        let x = q.x.abs();
        let y = q.y.abs();
        // Pulled in between the corners.
        let pull = |along: f32| 1.0 - 0.07 * soft * (1.0 - along * along);
        let full = libm::powf(((1.0 - x * x * x) * (1.0 - y * y * y)).max(0.0), 0.36);
        let wrinkle = 0.035 * soft * waves(p * 3.0 + 9.0, glam::IVec2::splat(64), seed) * full
            + 0.02
                * soft
                * waves(p * 8.0 + 3.0, glam::IVec2::splat(64), seed ^ 3)
                * (1.0 - full)
                * full
                * 4.0;
        Vec3::new(
            q.x * size.x / 2.0 * pull(q.y),
            sign * size.y / 2.0 * (full + wrinkle * if full > 0.0 { 1.0 } else { 0.0 }),
            -q.y * size.z / 2.0 * pull(q.x),
        )
    };
    let flat = Vec2::new(size.x, size.z);
    let top = sheet([steps, steps], flat, |p| {
        half(p.clamp(Vec2::ZERO, Vec2::ONE), 1.0)
    });
    let below = sheet([steps, steps], flat, |p| {
        half(p.clamp(Vec2::ZERO, Vec2::ONE), -1.0)
    })
    .inside_out();
    Mesh::joined([top, below])
}

/// A box with soft sides, such as the seat of a sofa: `puff` metres higher in the middle of each side.
pub fn soft(size: Vec3, edge: f32, puff: f32, seed: u32) -> Mesh {
    let half = size / 2.0;
    let mut mesh = rounded_lines(size, edge, 3, 7);
    for point in &mut mesh.points {
        let q = *point / half;
        let flat = |v: f32| (1.0 - v * v).max(0.0);
        // Nothing moves at the edges, so that all sides still fit together.
        let much = Vec3::new(
            flat(q.y) * flat(q.z),
            flat(q.x) * flat(q.z),
            flat(q.x) * flat(q.y),
        );
        let wave = |a: f32, b: f32, s: u32| {
            waves(
                Vec2::new(a * 5.0 + 50.0, b * 5.0 + 50.0),
                glam::IVec2::splat(1 << 12),
                seed ^ s,
            )
        };
        let fold = Vec3::new(
            wave(point.y, point.z, 1),
            wave(point.x, point.z, 2),
            wave(point.x, point.y, 3),
        );
        let out = Vec3::new(edge_of(q.x), edge_of(q.y), edge_of(q.z));
        *point += out * much * puff * (Vec3::ONE + 0.5 * fold);
    }
    mesh.smooth_all()
}

/// -1 and 1 at two opposite sides, and 0 between them.
fn edge_of(v: f32) -> f32 {
    v.signum() * smooth(0.6, 1.0, v.abs())
}

/// The top of an opening in a wall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    /// Flat.
    Flat,
    /// Half a circle, or a part of an ellipse.
    Round,
    /// Two bows that meet in a point.
    Pointed,
}

/// An opening in a wall: from its lower left to its upper right corner, with the top of its arch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hole {
    /// In metres from the lower left corner of the wall.
    pub low: Vec2,
    /// The other corner.
    pub high: Vec2,
    /// The shape of its top.
    pub arch: Arch,
}

impl Hole {
    /// A window or a door with a flat top.
    pub fn flat(x: f32, y: f32, wide: f32, high: f32) -> Self {
        Self {
            low: Vec2::new(x, y),
            high: Vec2::new(x + wide, y + high),
            arch: Arch::Flat,
        }
    }

    /// The same with an arch.
    pub fn arched(x: f32, y: f32, wide: f32, high: f32, arch: Arch) -> Self {
        Self {
            arch,
            ..Self::flat(x, y, wide, high)
        }
    }

    /// How high the bow is.
    fn rise(&self) -> f32 {
        let wide = self.high.x - self.low.x;
        match self.arch {
            Arch::Flat => 0.0,
            Arch::Round => wide / 2.0,
            Arch::Pointed => wide * 0.866_025_4,
        }
    }

    /// The edge of the arch from the left to the right.
    pub fn bow(&self, steps: u32) -> Vec<Vec2> {
        let wide = self.high.x - self.low.x;
        let spring = self.high.y - self.rise();
        let middle = (self.low.x + self.high.x) / 2.0;
        let steps = steps.next_multiple_of(2);
        (0..=steps)
            .map(|i| {
                let t = i as f32 / steps as f32;
                if i == 0 {
                    return Vec2::new(self.low.x, spring);
                }
                if i == steps {
                    return Vec2::new(self.high.x, spring);
                }
                match self.arch {
                    Arch::Flat => Vec2::new(mix(self.low.x, self.high.x, t), self.high.y),
                    Arch::Round => {
                        let (sin, cos) = libm::sincosf(PI * (1.0 - t));
                        Vec2::new(middle + wide / 2.0 * cos, spring + wide / 2.0 * sin)
                    }
                    Arch::Pointed => {
                        // Each bow has its middle at the foot of the other one: 60 degrees.
                        let left = t <= 0.5;
                        let turn = if left { t } else { 1.0 - t } * 2.0 * PI / 3.0;
                        let (sin, cos) = libm::sincosf(turn);
                        let x = if left {
                            self.high.x - wide * cos
                        } else {
                            self.low.x + wide * cos
                        };
                        Vec2::new(if i * 2 == steps { middle } else { x }, spring + wide * sin)
                    }
                }
            })
            .collect()
    }
}

/// A wall with openings. It goes from the origin to `size` and is `thick` along `z`, with the origin in
/// its middle. It is one closed shape without cracks.
pub fn pierced(size: Vec2, thick: f32, holes: &[Hole]) -> Mesh {
    const STEPS: u32 = 20;
    let bows: Vec<Vec<Vec2>> = holes
        .iter()
        .map(|hole| {
            if hole.arch == Arch::Flat {
                vec![Vec2::new(hole.low.x, hole.high.y), hole.high]
            } else {
                hole.bow(STEPS)
            }
        })
        .collect();
    // Lines through all corners.
    let mut across = vec![0.0, size.x];
    let mut up = vec![0.0, size.y];
    for (hole, bow) in holes.iter().zip(&bows) {
        across.extend(bow.iter().map(|p| p.x));
        up.extend([hole.low.y, hole.high.y]);
        if hole.arch != Arch::Flat {
            up.push(hole.high.y - hole.rise());
        }
    }
    let sorted = |line: &mut Vec<f32>| {
        line.sort_by(f32::total_cmp);
        line.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
    };
    sorted(&mut across);
    sorted(&mut up);
    let near = |line: &[f32], v: f32| {
        line.iter()
            .copied()
            .min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs()))
            .unwrap_or(v)
    };
    let half = thick / 2.0;
    let mut mesh = Mesh::default();
    let flat = |mesh: &mut Mesh, corners: [Vec2; 4]| {
        for (z, normal) in [(half, Vec3::Z), (-half, Vec3::NEG_Z)] {
            let mut points = corners.map(|p| p.extend(z));
            if z < 0.0 {
                points.reverse();
            }
            let places = points.map(|p| Vec2::new(p.x, -p.y));
            mesh.quad(points, [normal; 4], places);
        }
    };
    // The side of an opening or of the wall, from one point to another. The front is to the right.
    let side = |mesh: &mut Mesh, a: Vec2, b: Vec2, ends: [Vec2; 2]| {
        let points = [
            a.extend(half),
            a.extend(-half),
            b.extend(-half),
            b.extend(half),
        ];
        let normals = [ends[0], ends[0], ends[1], ends[1]].map(|n| n.extend(0.0));
        let long = if (b - a).x.abs() > (b - a).y.abs() {
            [a.x, b.x]
        } else {
            [a.y, b.y]
        };
        let places = [
            Vec2::new(long[0], half),
            Vec2::new(long[0], -half),
            Vec2::new(long[1], -half),
            Vec2::new(long[1], half),
        ];
        mesh.quad(points, normals, places);
    };
    #[derive(Clone, Copy, PartialEq)]
    enum Part {
        Wall,
        Open,
        /// Between the bow of this opening and its top.
        Above(usize),
    }
    let part = |i: usize, j: usize| {
        let (x, y) = ((across[i] + across[i + 1]) / 2.0, (up[j] + up[j + 1]) / 2.0);
        let hole = holes
            .iter()
            .position(|h| x > h.low.x && x < h.high.x && y > h.low.y && y < h.high.y);
        match hole {
            None => Part::Wall,
            Some(h) if y > holes[h].high.y - holes[h].rise() => Part::Above(h),
            Some(_) => Part::Open,
        }
    };
    let (columns, rows) = (across.len() - 1, up.len() - 1);
    for i in 0..columns {
        let (l, r) = (across[i], across[i + 1]);
        for j in 0..rows {
            let (b, t) = (up[j], up[j + 1]);
            let corners = [
                Vec2::new(l, b),
                Vec2::new(r, b),
                Vec2::new(r, t),
                Vec2::new(l, t),
            ];
            let top = j + 1 == rows;
            match part(i, j) {
                Part::Open => {}
                Part::Wall => {
                    let [lb, rb, rt, lt] = corners;
                    flat(&mut mesh, corners);
                    for (free, from, to, n) in [
                        (i == 0 || part(i - 1, j) == Part::Open, lt, lb, Vec2::NEG_X),
                        (
                            i + 1 == columns || part(i + 1, j) == Part::Open,
                            rb,
                            rt,
                            Vec2::X,
                        ),
                        (j == 0 || part(i, j - 1) == Part::Open, lb, rb, Vec2::NEG_Y),
                        (top || part(i, j + 1) == Part::Open, rt, lt, Vec2::Y),
                    ] {
                        if free {
                            side(&mut mesh, from, to, [n; 2]);
                        }
                    }
                }
                Part::Above(h) => {
                    let hole = &holes[h];
                    if t < hole.high.y - 1e-5 {
                        continue;
                    }
                    let spring = near(&up, hole.high.y - hole.rise());
                    let bow = &bows[h];
                    let height = |x: f32| {
                        let y = bow
                            .windows(2)
                            .find(|w| x <= w[1].x + 1e-5)
                            .map_or(spring, |w| {
                                mix(
                                    w[0].y,
                                    w[1].y,
                                    ((x - w[0].x) / (w[1].x - w[0].x)).clamp(0.0, 1.0),
                                )
                            });
                        let known = near(&up, y);
                        if (known - y).abs() < 1e-5 { known } else { y }
                    };
                    let (p, q) = (Vec2::new(l, height(l)), Vec2::new(r, height(r)));
                    // Up both sides at once, with a stop at each line of the wall.
                    let stops = |x: f32, from: f32| -> Vec<Vec2> {
                        std::iter::once(from)
                            .chain(up.iter().copied().filter(|y| *y > from + 1e-5 && *y <= t))
                            .map(|y| Vec2::new(x, y))
                            .collect()
                    };
                    let (left, right) = (stops(l, p.y), stops(r, q.y));
                    let (mut a, mut b) = (0, 0);
                    while a + 1 < left.len() || b + 1 < right.len() {
                        let step_left = b + 1 >= right.len()
                            || a + 1 < left.len() && left[a + 1].y <= right[b + 1].y;
                        let third = if step_left { left[a + 1] } else { right[b + 1] };
                        flat(&mut mesh, [left[a], right[b], third, third]);
                        if step_left { a += 1 } else { b += 1 }
                    }
                    let middle = (hole.low.x + hole.high.x) / 2.0;
                    let normal = |p: Vec2| {
                        let from = match hole.arch {
                            Arch::Round => middle,
                            _ if (l + r) / 2.0 < middle => hole.high.x,
                            _ => hole.low.x,
                        };
                        (Vec2::new(from, spring) - p).normalize_or(Vec2::NEG_Y)
                    };
                    side(&mut mesh, p, q, [normal(p), normal(q)]);
                    if top {
                        side(&mut mesh, Vec2::new(r, t), Vec2::new(l, t), [Vec2::Y; 2]);
                    }
                }
            }
        }
    }
    mesh
}

/// How far a point is along a soft fold: for curtains and tablecloths.
pub(crate) fn fold(x: f32, sharp: f32) -> f32 {
    let wave = libm::sinf(x * TAU);
    wave * (1.0 - sharp) + sharp * smooth(-1.0, 1.0, wave) * 2.0 - sharp
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed, with its front outside, and normals on the side of their triangles.
    fn check(name: &str, mesh: &Mesh, volume: f32) {
        assert!(mesh.is_closed(), "{name} has a hole");
        let found = mesh.volume();
        assert!(
            (found / volume - 1.0).abs() < 0.03,
            "{name}: {found} for {volume} m³"
        );
        for face in &mesh.faces {
            let [a, b, c] = face.map(|i| mesh.points[i as usize]);
            let across = (b - a).cross(c - a);
            for i in face {
                let cosine = across.normalize_or_zero().dot(mesh.normals[*i as usize]);
                assert!(
                    across.length() < 1e-9 || cosine > 0.2,
                    "{name}: {cosine} at {a}"
                );
            }
        }
    }

    #[test]
    fn shapes_are_closed_and_face_outwards() {
        check("box", &rounded(Vec3::new(0.4, 0.2, 1.0), 0.004), 0.08);
        check("soft box", &rounded_fine(Vec3::splat(0.4), 0.05, 4), 0.0626);
        let ball: Vec<Vec2> = bow(1.0, -90.0, 90.0, 40)
            .into_iter()
            .map(|p| if p.x < 1e-4 { Vec2::new(0.0, p.y) } else { p })
            .collect();
        check("ball", &lathe(&ball, 64, 0.5), 4.0 / 3.0 * PI);
        let ring = [
            Vec2::new(1.0, 0.0),
            Vec2::new(1.2, 0.0),
            Vec2::new(1.2, 0.1),
            Vec2::new(1.0, 0.1),
            Vec2::new(1.0, 0.0),
        ];
        check("ring", &lathe(&ring, 96, 0.5), PI * (1.44 - 1.0) * 0.1);
        let square = [
            Vec2::new(-0.1, -0.1),
            Vec2::new(0.1, -0.1),
            Vec2::new(0.1, 0.1),
            Vec2::new(-0.1, 0.1),
        ];
        let back: Vec<Vec2> = square.iter().rev().copied().collect();
        for outline in [&square[..], &back[..]] {
            check(
                "bar",
                &sweep(
                    &[Vec3::ZERO, Vec3::new(1.0, 2.0, 2.0)],
                    outline,
                    Vec3::Y,
                    0.5,
                ),
                0.12,
            );
            let frame = [
                Vec3::ZERO,
                Vec3::X,
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::Y,
                Vec3::ZERO,
            ];
            check("frame", &sweep(&frame, outline, Vec3::Z, 0.5), 0.16);
            let corner = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 0.0, 1.0)];
            check("corner", &sweep(&corner, outline, Vec3::Y, 0.5), 0.08);
        }
        let star: Vec<Vec2> = circle(1.0, 10)
            .iter()
            .enumerate()
            .map(|(i, p)| if i % 2 == 0 { *p } else { *p * 0.5 })
            .collect();
        check("star", &extrude(&star, 0.1, 0.2), 0.1469);
        let path = curve(
            &[
                Vec3::ZERO,
                Vec3::Y,
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(1.0, 2.0, 1.0),
            ],
            12,
        );
        let long: f32 = path.windows(2).map(|w| w[0].distance(w[1])).sum();
        check("pipe", &tube(&path, |_| 0.05, 24), PI * 0.0025 * long);
        let rug = thick_sheet([20, 20], Vec2::ONE, 0.01, |p| {
            Vec3::new(p.x, p.y, 0.02 * libm::sinf(p.x * 9.0))
        });
        assert!(rug.is_closed() && rug.volume() > 0.0);
        check(
            "soft",
            &soft(Vec3::new(0.8, 0.2, 0.7), 0.04, 0.0, 1),
            0.1105,
        );
        let puffed = soft(Vec3::new(0.8, 0.2, 0.7), 0.04, 0.05, 1);
        assert!(puffed.is_closed() && puffed.volume() > 0.12);
        let pillow = cushion(Vec3::new(0.5, 0.16, 0.5), 1.0, 4);
        assert!(
            pillow.is_closed() && pillow.volume() > 0.015,
            "{}",
            pillow.volume()
        );
    }

    #[test]
    fn walls_have_openings_without_cracks() {
        let size = Vec2::new(6.0, 3.0);
        check("wall", &pierced(size, 0.2, &[]), 3.6);
        let door = Hole::flat(1.0, 0.0, 1.0, 2.0);
        let window = Hole::flat(3.0, 0.9, 1.0, 1.3);
        check(
            "with a door",
            &pierced(size, 0.2, &[door, window]),
            3.6 - 0.4 - 0.26,
        );
        let round = Hole::arched(4.4, 0.0, 1.0, 2.5, Arch::Round);
        let whole = 0.2 * (2.0 + PI / 8.0);
        check(
            "with an arch",
            &pierced(size, 0.2, &[door, window, round]),
            3.6 - 0.66 - whole,
        );
        // A pointed arch is two bows of 60 degrees.
        let pointed = Hole::arched(4.4, 0.3, 1.0, 2.0, Arch::Pointed);
        let area = 2.0 - 0.866 + PI / 3.0 - libm::sqrtf(3.0) / 4.0;
        check(
            "with a point",
            &pierced(size, 0.2, &[door, window, pointed]),
            3.6 - 0.66 - 0.2 * area,
        );
    }

    #[test]
    fn everything_fits_after_it_was_turned() {
        let mesh = rounded(Vec3::new(0.4, 0.2, 1.0), 0.004);
        let mirror = Affine3A::from_scale(Vec3::new(-1.0, 1.0, 2.0));
        check("mirrored", &mesh.clone().placed(mirror), 0.16);
        check("turned", &mesh.turned_by(30.0).at(3.0, 2.0, 1.0), 0.08);
    }
}
