//! What the solid things in the scenes look like.

use std::f32::consts::TAU;

use ferron_core::Dim;
use ferron_core::glam::{Quat, Vec3};
use ferron_materials::Shape;
use ferron_view::solids::{Mesh, Solid, Vertex};

/// Width of the border of things in 2D.
const BORDER: f32 = 0.018;

/// How thick the glass of an hourglass looks. Matter stays as far away from it as it should, but
/// the glass that keeps it there is thicker than this.
const PANE: f32 = 0.022;

const WOOD: [f32; 3] = [0.30, 0.15, 0.07];

/// Steps around something round, and along the glass of an hourglass.
const AROUND: u16 = 64;
const ALONG: u16 = 64;

/// A piece of something solid.
pub struct Part {
    pub mesh: Mesh,
    /// Where it is on the thing, and how large.
    at: Vec3,
    half: Vec3,
    radius: f32,
    colour: [f32; 3],
    pub glass: bool,
}

impl Part {
    fn new(mesh: Mesh, half: Vec3, radius: f32, colour: [f32; 3]) -> Self {
        Self {
            mesh,
            at: Vec3::ZERO,
            half,
            radius,
            colour,
            glass: false,
        }
    }

    fn glass(mesh: Mesh, colour: [f32; 3]) -> Self {
        Self {
            glass: true,
            ..Self::new(mesh, Vec3::ONE, 0.0, colour)
        }
    }

    fn at(self, at: Vec3) -> Self {
        Self { at, ..self }
    }

    /// Itself, as a part of something at `place` that is turned.
    pub fn solid(&self, place: Vec3, turn: Quat) -> Solid {
        Solid {
            position: (place + turn * self.at).to_array(),
            radius: self.radius,
            rotation: turn.to_array(),
            half: self.half.to_array(),
            border: BORDER,
            colour: self.colour,
            _pad: 0.0,
        }
    }
}

/// The shell that a line makes when it turns around y. The line goes along places given as
/// distances from the axis and heights, and what is on its right is outside.
fn turned(line: &[[f32; 2]], smooth: bool) -> Mesh {
    let normal = |from: [f32; 2], to: [f32; 2]| {
        let [out, up] = [to[0] - from[0], to[1] - from[1]];
        let long = libm::hypotf(out, up).max(f32::MIN_POSITIVE);
        [up / long, -out / long]
    };
    let normals: Vec<_> = line
        .windows(2)
        .map(|ends| normal(ends[0], ends[1]))
        .collect();
    let mut mesh = Mesh::default();
    for (i, ends) in line.windows(2).enumerate() {
        // Between two pieces of a smooth line the normal is in the middle.
        let shared = |other: Option<&[f32; 2]>| {
            let own = normals[i];
            match other {
                Some(other) if smooth => [own[0] + other[0], own[1] + other[1]],
                _ => own,
            }
        };
        let before = shared(i.checked_sub(1).and_then(|i| normals.get(i)));
        let after = shared(normals.get(i + 1));
        for step in 0..AROUND {
            let first = mesh.vertices.len() as u32;
            for (end, normal) in [(ends[0], before), (ends[1], after)] {
                for step in [step, step + 1] {
                    let (sin, cos) = libm::sincosf(TAU * f32::from(step) / f32::from(AROUND));
                    let around = |[out, up]: [f32; 2]| Vec3::new(out * cos, up, out * sin);
                    mesh.vertices.push(Vertex {
                        core: around(end).to_array(),
                        round: [0.0; 3],
                        normal: around(normal).normalize().to_array(),
                        part: 2.0,
                    });
                }
            }
            mesh.triangles
                .extend([[0, 2, 3], [0, 3, 1]].map(|corners| corners.map(|i| first + i)));
        }
    }
    mesh
}

/// A strip in 2D between two lines that go the same way, with the first one on its left.
fn strip(left: &[[f32; 2]], right: &[[f32; 2]]) -> Mesh {
    let count = left.len() as u32;
    let corners: Vec<_> = right.iter().chain(left.iter().rev()).copied().collect();
    let triangles: Vec<_> = (1..count)
        .flat_map(|i| {
            let [a, b] = [i - 1, i];
            let [c, d] = [2 * count - 1 - a, 2 * count - 1 - b];
            [[a, b, d], [a, d, c]]
        })
        .collect();
    let outline: Vec<_> = (0..2 * count).map(|i| [i, (i + 1) % (2 * count)]).collect();
    Mesh::sheet(&corners, &triangles, &outline)
}

/// The parts of an obstacle.
pub fn parts<D: Dim>(shape: &Shape<D>, colour: [f32; 3], glass: bool) -> Vec<Part> {
    let flat = D::AXES == 2;
    match *shape {
        // The studio draws the floor.
        Shape::Ground => vec![],
        Shape::Ball { radius } => {
            let mesh = if flat { Mesh::disc() } else { Mesh::ball() };
            vec![Part::new(mesh, Vec3::ZERO, radius, colour)]
        }
        Shape::Block { half } => {
            let half = Vec3::from_array(std::array::from_fn(|axis| {
                if axis < D::AXES { half[axis] } else { 0.0 }
            }));
            vec![if flat {
                Part::new(Mesh::rectangle(), half, 0.0, colour)
            } else {
                let round = 0.012;
                Part::new(Mesh::cuboid(), half - round, round, colour)
            }]
        }
        Shape::Capsule {
            radius,
            half_length,
        } => {
            let mesh = if flat {
                Mesh::stadium()
            } else {
                Mesh::capsule()
            };
            vec![Part::new(mesh, Vec3::Y * half_length, radius, colour)]
        }
        Shape::Cup {
            radius,
            half_height: high,
            wall,
        } => {
            let inner = radius - wall;
            let low = wall - high;
            vec![if flat {
                let corners = [
                    [-radius, -high],
                    [radius, -high],
                    [radius, high],
                    [inner, high],
                    [inner, low],
                    [-inner, low],
                    [-inner, high],
                    [-radius, high],
                ];
                let triangles = [
                    [0, 1, 4],
                    [0, 4, 5],
                    [1, 2, 3],
                    [1, 3, 4],
                    [0, 5, 6],
                    [0, 6, 7],
                ];
                let outline: Vec<_> = (0..8).map(|i| [i, (i + 1) % 8]).collect();
                Part::glass(Mesh::sheet(&corners, &triangles, &outline), colour)
            } else {
                let line = [
                    [0.0, -high],
                    [radius, -high],
                    [radius, high],
                    [inner, high],
                    [inner, low],
                    [0.0, low],
                ];
                Part {
                    glass,
                    ..Part::glass(turned(&line, false), colour)
                }
            }]
        }
        Shape::Hourglass {
            radius,
            neck,
            half_height,
            slope,
            ..
        } => {
            // The same surface as in `Obstacle::surface`.
            let line = |away: f32| -> Vec<[f32; 2]> {
                (0..=ALONG)
                    .map(|i| {
                        let up = half_height * (2.0 * f32::from(i) / f32::from(ALONG) - 1.0);
                        let wide = libm::sqrtf(neck * neck + slope * slope * up * up);
                        [wide.min(radius) + away, up]
                    })
                    .collect()
            };
            let end = half_height + 0.025;
            let wide = radius + 0.09;
            let mut parts = vec![];
            if flat {
                let mirrored = |line: Vec<[f32; 2]>| -> Vec<[f32; 2]> {
                    line.into_iter().map(|[x, y]| [-x, y]).collect()
                };
                parts.push(Part::glass(strip(&line(0.0), &line(PANE)), colour));
                let left = strip(&mirrored(line(PANE)), &mirrored(line(0.0)));
                parts.push(Part::glass(left, colour));
            } else {
                parts.push(Part::glass(turned(&line(PANE), true), colour));
                for i in 0..3_u8 {
                    let (sin, cos) = libm::sincosf(TAU * (f32::from(i) / 3.0 + 0.08));
                    let place = Vec3::new(cos, 0.0, sin) * (radius + 0.055);
                    let post = Part::new(Mesh::capsule(), Vec3::Y * end, 0.018, WOOD);
                    parts.push(post.at(place));
                }
            }
            for side in [-1.0, 1.0] {
                let cap = if flat {
                    Part::new(Mesh::rectangle(), Vec3::new(wide, 0.025, 0.0), 0.0, WOOD)
                } else {
                    Part::new(Mesh::cylinder(), Vec3::new(wide, 0.025, wide), 0.0, WOOD)
                };
                parts.push(cap.at(Vec3::Y * side * end));
            }
            parts
        }
    }
}

/// The floor of a box in 2D, and its walls. In 3D the studio draws a floor, and no walls.
pub fn frame(lower: Vec3, upper: Vec3, walls: bool) -> Vec<(Part, Vec3)> {
    const THICK: f32 = 0.03;
    const COLOUR: [f32; 3] = [0.13, 0.145, 0.18];
    let half = (upper - lower) / 2.0;
    let slab = |half: Vec3| Part::new(Mesh::rectangle(), half, 0.0, COLOUR);
    let side = |x: f32| {
        (
            slab(Vec3::new(THICK, half.y, 0.0)),
            Vec3::new(x, lower.y + half.y, 0.0),
        )
    };
    let mut frame = vec![(
        slab(Vec3::new(half.x + 2.0 * THICK, THICK, 0.0)),
        Vec3::new(lower.x + half.x, lower.y - THICK, 0.0),
    )];
    if walls {
        frame.extend([side(lower.x - THICK), side(upper.x + THICK)]);
    }
    frame
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;

    /// Six times the volume inside a mesh, or twice the area in 2D.
    fn content(mesh: &Mesh) -> f32 {
        let corner = |i: u32| Vec3::from_array(mesh.vertices[i as usize].core);
        mesh.triangles
            .iter()
            .map(|triangle| {
                let [a, b, c] = triangle.map(corner);
                a.dot(b.cross(c))
            })
            .sum()
    }

    #[test]
    fn cups_are_closed_and_point_outwards() {
        let shape = Shape::<D3>::Cup {
            radius: 0.5,
            half_height: 0.6,
            wall: 0.1,
        };
        let part = &parts(&shape, [1.0; 3], true)[0];
        let pi = std::f32::consts::PI;
        let expected = pi * (0.25 * 1.2 - 0.16 * 1.1);
        let volume = content(&part.mesh) / 6.0;
        assert!((volume / expected - 1.0).abs() < 0.01, "{volume}");
        for triangle in &part.mesh.triangles {
            let [a, b, c] = triangle.map(|i| Vec3::from_array(part.mesh.vertices[i as usize].core));
            let normal = Vec3::from_array(part.mesh.vertices[triangle[0] as usize].normal);
            assert!((b - a).cross(c - a).dot(normal) > -1e-6);
        }
    }

    #[test]
    fn flat_parts_go_around_to_the_left() {
        let cup = Shape::<D2>::Cup {
            radius: 0.5,
            half_height: 0.6,
            wall: 0.1,
        };
        let glass = Shape::<D2>::Hourglass {
            radius: 0.5,
            neck: 0.05,
            half_height: 0.7,
            slope: 1.5,
            wall: 0.1,
        };
        let area = |part: &Part| -> f32 {
            let corner = |i: u32| part.mesh.vertices[i as usize];
            part.mesh
                .triangles
                .iter()
                .map(|triangle| {
                    // The border has no area as long as it has no width.
                    let [a, b, c] = triangle.map(|i| Vec3::from_array(corner(i).core));
                    let twice = (b - a).cross(c - a).z;
                    assert!(twice > -1e-6, "a triangle goes the other way");
                    twice / 2.0
                })
                .sum()
        };
        let cup = area(&parts(&cup, [1.0; 3], true)[0]);
        assert!((cup - (1.2 - 0.8 * 1.1)).abs() < 1e-5, "{cup}");
        for part in &parts(&glass, [1.0; 3], true)[..2] {
            let area = area(part);
            assert!((area - PANE * 1.4).abs() < 1e-4, "{area}");
        }
    }
}
