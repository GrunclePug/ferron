//! Shapes from a function that says how far a point is from their surface: bodies that flow into each
//! other, such as those of cars and statues.

use std::collections::BTreeMap;

use glam::{IVec3, Vec2, Vec3};

use crate::Mesh;

/// Something round and something else, that flow into each other over `soft` metres.
pub fn melt(a: f32, b: f32, soft: f32) -> f32 {
    let h = (soft - (a - b).abs()).max(0.0) / soft;
    a.min(b) - h * h * soft / 4.0
}

/// What is in both, with an edge that is `soft` metres round.
pub fn both(a: f32, b: f32, soft: f32) -> f32 {
    -melt(-a, -b, soft)
}

/// The first without the second, with an edge that is `soft` metres round.
pub fn without(a: f32, b: f32, soft: f32) -> f32 {
    both(a, -b, soft)
}

/// The distance to a box around the origin with round edges.
pub fn block(p: Vec3, half: Vec3, edge: f32) -> f32 {
    let q = p.abs() - (half - edge);
    q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - edge
}

/// The distance to a rectangle around the origin with round corners.
pub fn plate_of(p: Vec2, half: Vec2, edge: f32) -> f32 {
    let q = p.abs() - (half - edge);
    q.max(Vec2::ZERO).length() + q.max_element().min(0.0) - edge
}

/// The distance to a stick from `a` to `b` that is `from` and `to` metres thick at its ends.
pub fn stick(p: Vec3, a: Vec3, b: Vec3, from: f32, to: f32) -> f32 {
    let along = b - a;
    let t = ((p - a).dot(along) / along.length_squared().max(1e-12)).clamp(0.0, 1.0);
    p.distance(a + along * t) - (from + (to - from) * t)
}

/// About the distance to an egg around the origin with these half axes.
pub fn egg(p: Vec3, half: Vec3) -> f32 {
    let (a, b) = ((p / half).length(), (p / (half * half)).length());
    if b < 1e-9 {
        -half.min_element()
    } else {
        a * (a - 1.0) / b
    }
}

/// Which way the function grows.
pub fn slope(f: &impl Fn(Vec3) -> f32, p: Vec3, step: f32) -> Vec3 {
    let d = |axis: Vec3| f(p + axis * step) - f(p - axis * step);
    Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)) / (2.0 * step)
}

/// Where a ray meets the surface that has gone from outside to inside, or `None` if it doesn't within
/// `far` metres.
pub fn meet(f: &impl Fn(Vec3) -> f32, from: Vec3, along: Vec3, far: f32) -> Option<Vec3> {
    const STEPS: usize = 400;
    let at = |i: usize| from + along * (far * i as f32 / STEPS as f32);
    let first = (0..=STEPS).find(|i| f(at(*i)) < 0.0)?;
    if first == 0 {
        return None;
    }
    let (mut out, mut inside) = (at(first - 1), at(first));
    for _ in 0..24 {
        let middle = (out + inside) / 2.0;
        if f(middle) < 0.0 {
            inside = middle;
        } else {
            out = middle;
        }
    }
    Some((out + inside) / 2.0)
}

/// The surface where `f` is zero, between two corners, in cells of this size. `f` is about the
/// distance in metres, and less than zero inside. The shape is closed if it doesn't touch the corners'
/// box.
///
/// The method is that of surface nets (Gibson 1998): one corner in each cell that the surface goes
/// through. The corners then move onto the surface, and take their normals from the function, so that
/// what reflects in it looks smooth. Pictures lie on it from the side that each part faces most.
pub fn sculpt(low: Vec3, high: Vec3, cell: f32, f: impl Fn(Vec3) -> f32 + Sync) -> Mesh {
    let count = ((high - low) / cell).ceil().as_ivec3() + 1;
    let (wide, layer) = (count.x as usize, (count.x * count.y) as usize);
    let at = |p: IVec3| low + p.as_vec3() * cell;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut field = vec![0.0_f32; layer * count.z as usize];
    let some = (count.z as usize).div_ceil(threads);
    std::thread::scope(|scope| {
        for (part, values) in field.chunks_mut(some * layer).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (i, value) in values.iter_mut().enumerate() {
                    let (z, rest) = (i / layer, i % layer);
                    let p = IVec3::new(
                        (rest % wide) as i32,
                        (rest / wide) as i32,
                        (part * some + z) as i32,
                    );
                    *value = f(at(p));
                }
            });
        }
    });
    let index = |p: IVec3| p.x as usize + p.y as usize * wide + p.z as usize * layer;
    const NONE: u32 = u32::MAX;
    let mut numbers = vec![NONE; field.len()];
    let mut points = vec![];
    for z in 0..count.z - 1 {
        for y in 0..count.y - 1 {
            for x in 0..count.x - 1 {
                let cell_at = IVec3::new(x, y, z);
                let corner = |i: i32| cell_at + IVec3::new(i & 1, i >> 1 & 1, i >> 2 & 1);
                let values: [f32; 8] = std::array::from_fn(|i| field[index(corner(i as i32))]);
                let inside = values.iter().filter(|v| **v < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut sum, mut some) = (Vec3::ZERO, 0.0);
                for i in 0..8 {
                    for axis in [1, 2, 4] {
                        let j = i | axis;
                        if i == j || (values[i] < 0.0) == (values[j] < 0.0) {
                            continue;
                        }
                        let t = values[i] / (values[i] - values[j]);
                        sum += at(corner(i as i32)).lerp(at(corner(j as i32)), t);
                        some += 1.0;
                    }
                }
                numbers[index(cell_at)] = points.len() as u32;
                points.push(sum / some);
            }
        }
    }
    // Onto the surface, without leaving the cell by much.
    let starts = points.clone();
    let mut normals = vec![Vec3::Y; points.len()];
    let some = points.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (points, normals) in points.chunks_mut(some).zip(normals.chunks_mut(some)) {
            let f = &f;
            scope.spawn(move || {
                for (point, normal) in points.iter_mut().zip(normals) {
                    let start = *point;
                    for _ in 0..4 {
                        let up = slope(f, *point, cell * 0.05);
                        let step = up * (f(*point) / up.length_squared().max(1e-6));
                        let to = *point - step.clamp_length_max(cell * 0.5);
                        *point = start + (to - start).clamp_length_max(cell * 0.7);
                    }
                    *normal = slope(f, *point, cell * 0.12).normalize_or(Vec3::Y);
                }
            });
        }
    });
    let mut mesh = Mesh {
        points,
        normals,
        ..Mesh::default()
    };
    for z in 1..count.z - 1 {
        for y in 1..count.y - 1 {
            for x in 1..count.x - 1 {
                let p = IVec3::new(x, y, z);
                let here = field[index(p)] < 0.0;
                for (axis, a, b) in [
                    (IVec3::X, IVec3::Y, IVec3::Z),
                    (IVec3::Y, IVec3::Z, IVec3::X),
                    (IVec3::Z, IVec3::X, IVec3::Y),
                ] {
                    let next = p + axis;
                    if next.cmpge(count - 1).any() && next.dot(axis) >= (count - 1).dot(axis) {
                        continue;
                    }
                    if here == (field[index(next)] < 0.0) {
                        continue;
                    }
                    let ring = [p - a - b, p - b, p, p - a].map(|q| numbers[index(q)]);
                    let ring = if here {
                        ring
                    } else {
                        [ring[3], ring[2], ring[1], ring[0]]
                    };
                    // The shorter way across.
                    let far = |i: usize, j: usize| {
                        mesh.points[ring[i] as usize].distance(mesh.points[ring[j] as usize])
                    };
                    let [i, j, k, l] = ring;
                    if far(0, 2) <= far(1, 3) {
                        mesh.faces.extend([[i, j, k], [i, k, l]]);
                    } else {
                        mesh.faces.extend([[i, j, l], [j, k, l]]);
                    }
                }
            }
        }
    }
    // Normals that don't fit to what the triangles really do, at edges finer than a cell.
    for round in 0..8 {
        let mut sums = vec![Vec3::ZERO; mesh.points.len()];
        let mut around = vec![(Vec3::ZERO, 0.0); mesh.points.len()];
        let front = |mesh: &Mesh, face: &[u32; 3]| {
            let [a, b, c] = face.map(|i| mesh.points[i as usize]);
            ((b - a).cross(c - a).normalize_or_zero(), (a + b + c) / 3.0)
        };
        for face in &mesh.faces {
            let (way, middle) = front(&mesh, face);
            for i in face {
                sums[*i as usize] += way;
                around[*i as usize].0 += middle;
                around[*i as usize].1 += 1.0;
            }
        }
        let mut wrong = vec![false; mesh.points.len()];
        for face in &mesh.faces {
            let (way, _) = front(&mesh, face);
            for i in face.map(|i| i as usize) {
                wrong[i] |= mesh.normals[i].dot(way) < 0.05;
            }
        }
        for (i, sum) in sums.iter().enumerate() {
            let own = sum.normalize_or(mesh.normals[i]);
            if wrong[i] || mesh.normals[i].dot(own) < 0.75 {
                mesh.normals[i] = own;
            }
        }
        // Triangles that were folded over go back to where they came from, and then between their
        // neighbours.
        let mut folded = false;
        for face in &mesh.faces {
            let (way, _) = front(&mesh, face);
            let face = face.map(|i| i as usize);
            if way != Vec3::ZERO && face.iter().any(|i| mesh.normals[*i].dot(way) < 0.0) {
                folded = true;
                for i in face {
                    mesh.points[i] = if round == 0 {
                        starts[i]
                    } else {
                        around[i].0 / around[i].1
                    };
                }
            }
        }
        if !folded {
            break;
        }
    }
    // Two sheets that go through one cell share its corner. There each triangle gets corners of its own.
    for k in 0..mesh.faces.len() {
        let face = mesh.faces[k].map(|i| i as usize);
        let [a, b, c] = face.map(|i| mesh.points[i]);
        let way = (b - a).cross(c - a).normalize_or_zero();
        if face.iter().any(|i| mesh.normals[*i].dot(way) < 0.0) {
            let first = mesh.points.len() as u32;
            mesh.points.extend([a, b, c]);
            mesh.normals.extend([way; 3]);
            mesh.faces[k] = [first, first + 1, first + 2];
        }
    }
    without_crumbs(&mut mesh, cell);
    boxed(mesh)
}

/// Leave out pieces that are hardly larger than a cell, and holes inside that nobody sees.
fn without_crumbs(mesh: &mut Mesh, cell: f32) {
    let mut ids = BTreeMap::<[u32; 3], usize>::new();
    let ids: Vec<usize> = mesh
        .points
        .iter()
        .map(|p| {
            let next = ids.len();
            *ids.entry(p.to_array().map(f32::to_bits)).or_insert(next)
        })
        .collect();
    let mut group: Vec<usize> = (0..mesh.points.len()).collect();
    fn root(group: &mut [usize], mut i: usize) -> usize {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    }
    for face in &mesh.faces {
        let [a, b, c] = face.map(|i| root(&mut group, ids[i as usize]));
        group[a] = b;
        let b = root(&mut group, b);
        group[b] = root(&mut group, c);
    }
    let mut volumes = BTreeMap::<usize, (f32, Vec3)>::new();
    for face in &mesh.faces {
        let piece = root(&mut group, ids[face[0] as usize]);
        let sum = volumes
            .entry(piece)
            .or_insert((0.0, mesh.points[face[0] as usize]));
        let [a, b, c] = face.map(|i| mesh.points[i as usize] - sum.1);
        sum.0 += a.dot(b.cross(c)) / 6.0;
    }
    let least = 4.0 * cell * cell * cell;
    mesh.faces
        .retain(|face| volumes[&root(&mut group, ids[face[0] as usize])].0 > least);
}

/// Places for pictures from the side that each triangle faces most, in metres.
fn boxed(mesh: Mesh) -> Mesh {
    let mut out = Mesh::default();
    let mut numbers = vec![[u32::MAX; 3]; mesh.points.len()];
    for face in &mesh.faces {
        let [a, b, c] = face.map(|i| mesh.points[i as usize]);
        let across = (b - a).cross(c - a).abs();
        let axis = if across.x >= across.y && across.x >= across.z {
            0
        } else if across.y >= across.z {
            1
        } else {
            2
        };
        out.faces.push(face.map(|i| {
            let i = i as usize;
            if numbers[i][axis] == u32::MAX {
                numbers[i][axis] = out.points.len() as u32;
                let p = mesh.points[i];
                out.points.push(p);
                out.normals.push(mesh.normals[i]);
                out.places.push(match axis {
                    0 => Vec2::new(p.z, -p.y),
                    1 => Vec2::new(p.x, p.z),
                    _ => Vec2::new(p.x, -p.y),
                });
            }
            numbers[i][axis]
        }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::craft::check::faults;

    #[test]
    fn a_ball_from_a_function_is_a_ball() {
        let ball = sculpt(Vec3::splat(-0.6), Vec3::splat(0.6), 0.04, |p| {
            p.length() - 0.5
        });
        assert_eq!(faults(&ball), Vec::<String>::new());
        for (point, normal) in ball.points.iter().zip(&ball.normals) {
            assert!((point.length() - 0.5).abs() < 1e-4);
            assert!(normal.dot(point.normalize()) > 0.999);
        }
        let whole = 4.0 / 3.0 * std::f32::consts::PI * 0.125;
        assert!((ball.volume() / whole - 1.0).abs() < 0.02);
    }

    #[test]
    fn what_was_cut_out_is_closed() {
        let f = |p: Vec3| {
            let hull = block(p, Vec3::new(0.5, 0.3, 0.4), 0.05);
            let hole = stick(p, Vec3::new(-1.0, 0.0, 0.0), Vec3::X, 0.15, 0.15);
            without(hull, hole, 0.03)
        };
        let shape = sculpt(Vec3::splat(-0.6), Vec3::splat(0.6), 0.03, f);
        assert_eq!(faults(&shape), Vec::<String>::new());
        let hit = meet(&f, Vec3::new(0.0, 1.0, 0.0), -Vec3::Y, 2.0).unwrap();
        assert!((hit.y - 0.3).abs() < 1e-3);
    }
}
