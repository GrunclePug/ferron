//! A car with two doors, as they were built around 1960: 4.3 m long and 1.4 m high. It isn't one that
//! anybody sold.

use glam::{Affine3A, Vec2, Vec3};

use crate::Mesh;
use crate::craft::Skin;
use crate::craft::furniture::plate;
use crate::craft::kit::{Assembly, at};
use crate::craft::lamps::{neon_lines, ring};
use crate::craft::letters::words;
use crate::craft::sculpt::{block, both, meet, melt, plate_of, sculpt, slope, stick, without};
use crate::craft::shapes::{
    curve, lathe, round_rectangle, rounded, rounded_fine, soft, sweep, tube,
};

/// What a [`car`] is made of.
#[derive(Clone, Copy, Debug)]
pub struct CarSkins {
    /// The body.
    pub paint: Skin,
    /// Bumpers, grille and all trims.
    pub chrome: Skin,
    /// Panes: thin.
    pub glass: Skin,
    /// The glass of the rear lamps: thin and red.
    pub red: Skin,
    /// Tyres.
    pub rubber: Skin,
    /// The white part of the tyres, and the plate with the number.
    pub white: Skin,
    /// Seats.
    pub leather: Skin,
    /// Gaps, wipers and the letters on the plates.
    pub dark: Skin,
}

/// A car without its lights, and where these belong: discs of 3 cm that shine along their `y`.
#[derive(Clone, Debug)]
pub struct Car {
    /// Everything that doesn't shine. The front is towards `z`, and the wheels stand on the ground at
    /// `y = 0`.
    pub body: Assembly,
    /// The two lamps in front.
    pub front: Vec<Affine3A>,
    /// The two at the back.
    pub back: Vec<Affine3A>,
}

const FRONT_AXLE: f32 = 1.30;
const REAR_AXLE: f32 = -1.22;
const WHEEL: f32 = 0.32;
/// Above this height the body is glass and its pillars.
const BELT: f32 = 1.0;

/// A smooth line through points that are sorted by their first number.
fn line(points: &[[f32; 2]], x: f32) -> f32 {
    let last = points.len() - 1;
    let x = x.clamp(points[0][0], points[last][0]);
    let i = points[1..last].iter().take_while(|p| p[0] < x).count();
    let [a, b] = [points[i], points[i + 1]];
    let wide = b[0] - a[0];
    // The slope at a point follows from its neighbours, so that the line has no bends.
    let slope = |i: usize| {
        let (low, high) = (points[i.saturating_sub(1)], points[(i + 1).min(last)]);
        (high[1] - low[1]) / (high[0] - low[0])
    };
    let (t, m, n) = ((x - a[0]) / wide, slope(i) * wide, slope(i + 1) * wide);
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * a[1]
        + (t3 - 2.0 * t2 + t) * m
        + (3.0 * t2 - 2.0 * t3) * b[1]
        + (t3 - t2) * n
}

/// About the distance to an oval that is nearly a rectangle.
fn oval(p: Vec2, half: Vec2, power: f32) -> f32 {
    let q = (p / half).abs().max(Vec2::splat(1e-4));
    let sum = libm::powf(q.x, power) + libm::powf(q.y, power);
    let far = libm::powf(sum, 1.0 / power);
    let part = |v: f32| libm::powf(v / far, power - 1.0);
    let slope = Vec2::new(part(q.x), part(q.y)) / half;
    (far - 1.0) / slope.length().max(1e-4)
}

/// The lower part of the body, without fenders.
fn hull(p: Vec3) -> f32 {
    let wide = line(
        &[
            [-2.14, 0.68],
            [-1.8, 0.75],
            [-1.2, 0.80],
            [0.0, 0.815],
            [1.2, 0.79],
            [1.8, 0.74],
            [2.14, 0.67],
        ],
        p.z,
    );
    let top = line(
        &[
            [-2.14, 0.80],
            [-1.8, 0.885],
            [-1.2, 0.945],
            [0.0, 0.965],
            [0.9, 0.950],
            [1.5, 0.895],
            [1.95, 0.80],
            [2.14, 0.735],
        ],
        p.z,
    );
    let low = line(
        &[
            [-2.14, 0.36],
            [-1.7, 0.25],
            [0.0, 0.195],
            [1.7, 0.23],
            [2.14, 0.34],
        ],
        p.z,
    );
    let middle = (top + low) / 2.0;
    let around = oval(
        Vec2::new(p.x, p.y - middle),
        Vec2::new(wide, (top - low) / 2.0),
        3.4,
    );
    let q = p.x / 0.75;
    let h = (p.y - 0.60) / 0.3;
    let front = p.z - (2.12 - 0.20 * q * q - 0.05 * h * h);
    let back = -p.z - (2.12 - 0.14 * q * q - 0.06 * h * h);
    both(both(around, front, 0.16), back, 0.16)
}

/// The roof with its pillars, smaller by `inset` on all sides.
fn cabin(p: Vec3, inset: f32) -> f32 {
    let half = Vec3::new(0.70, 0.565, 1.30) - inset;
    let q = ((p - Vec3::new(0.0, 0.86, -0.32)) / half)
        .abs()
        .max(Vec3::splat(1e-4));
    let powers = Vec3::new(2.8, 2.6, 3.0);
    let part = |v: f32, power: f32| libm::powf(v, power);
    let sum = part(q.x, powers.x) + part(q.y, powers.y) + part(q.z, powers.z);
    let steep = Vec3::new(
        powers.x * part(q.x, powers.x - 1.0),
        powers.y * part(q.y, powers.y - 1.0),
        powers.z * part(q.z, powers.z - 1.0),
    ) / half;
    // The sum grows with the power, so its root comes closer to a distance far away.
    let far = libm::powf(sum, 1.0 / 2.8);
    (far - 1.0) / (steep.length() * far / (2.8 * sum)).max(1e-4)
}

/// The openings of the side windows, seen from the side.
fn side_window(z: f32, y: f32, which: usize) -> f32 {
    let whole = oval(Vec2::new(z + 0.42, y - 0.86), Vec2::new(0.95, 0.488), 2.7);
    let above = BELT + 0.005 - y;
    let post = if which == 0 { -0.395 - z } else { z + 0.445 };
    both(both(whole, above, 0.05), post, 0.05)
}

/// The opening of the windscreen or of the rear window, seen from the front.
fn end_window(x: f32, y: f32, front: bool) -> f32 {
    // Above the place where the hood goes over into the pillars.
    let (wide, low) = if front { (0.565, 1.022) } else { (0.52, 1.03) };
    let whole = oval(Vec2::new(x, y - 0.86), Vec2::new(wide, 0.488), 2.8);
    both(whole, low - y, 0.07)
}

/// Everything that is painted, before anything was cut out.
fn solid(p: Vec3) -> f32 {
    let q = Vec3::new(p.x.abs(), p.y, p.z);
    let pod = |a: [f32; 3], b: [f32; 3], from: f32, to: f32| {
        stick(q, Vec3::from(a), Vec3::from(b), from, to)
    };
    let front = both(
        pod([0.585, 0.665, 0.1], [0.612, 0.705, 1.95], 0.17, 0.185),
        q.z - 2.055,
        0.03,
    );
    let rear = both(
        pod([0.60, 0.72, -0.35], [0.625, 0.745, -2.0], 0.13, 0.155),
        -q.z - 2.09,
        0.03,
    );
    let low = melt(melt(hull(p), front, 0.11), rear, 0.11);
    melt(low, cabin(p, 0.0), 0.05)
}

fn body(p: Vec3) -> f32 {
    let q = Vec3::new(p.x.abs(), p.y, p.z);
    let whole = solid(p);
    if whole > 0.05 {
        return whole;
    }
    let mut far = whole;
    // Room for people.
    let above = both(cabin(p, 0.042), BELT - 0.02 - p.y, 0.02);
    let below = block(
        p - Vec3::new(0.0, 0.64, -0.28),
        Vec3::new(0.67, 0.36, 1.0),
        0.06,
    );
    // The skin is 3 cm thick everywhere.
    far = without(
        far,
        both(melt(above, below, 0.03), whole + 0.032, 0.01),
        0.012,
    );
    if p.y > BELT - 0.05 && whole > -0.05 {
        // The edges of the windows go straight through the skin.
        let on = p - slope(&solid, p, 0.002).normalize_or(Vec3::Y) * whole;
        for which in 0..2 {
            let hole = both(side_window(on.z, on.y, which), 0.3 - q.x, 0.01);
            far = without(far, hole, 0.012);
        }
        let screen = both(end_window(on.x, on.y, true), 0.25 - p.z, 0.01);
        let rear = both(end_window(on.x, on.y, false), p.z + 0.95, 0.01);
        far = without(without(far, screen, 0.012), rear, 0.012);
    }
    for axle in [FRONT_AXLE, REAR_AXLE] {
        let round = Vec2::new(p.z - axle, p.y - WHEEL).length() - 0.362;
        far = without(far, both(round, 0.50 - q.x, 0.02), 0.022);
    }
    // The mouth of the grille, and the lamps.
    let mouth = plate_of(Vec2::new(p.x, p.y - 0.525), Vec2::new(0.44, 0.088), 0.075);
    far = without(far, both(mouth, 1.97 - p.z, 0.01), 0.025);
    let lamp = Vec2::new(q.x - 0.612, p.y - 0.705).length();
    far = without(far, both(lamp - 0.098, 1.96 - p.z, 0.01), 0.012);
    let tail = Vec2::new(q.x - 0.625, p.y - 0.735).length();
    without(far, both(tail - 0.062, p.z + 2.02, 0.01), 0.01)
}

/// A closed line around an opening, as seen from its middle, on the plane of its two directions.
fn rim(middle: Vec2, opening: impl Fn(Vec2) -> f32, count: usize) -> Vec<Vec2> {
    (0..count)
        .map(|i| {
            let (sin, cos) = libm::sincosf(i as f32 / count as f32 * std::f32::consts::TAU);
            let way = Vec2::new(cos, sin);
            let (mut near, mut far) = (0.0, 1.6);
            for _ in 0..26 {
                let t = (near + far) / 2.0;
                if opening(middle + way * t) < 0.0 {
                    near = t;
                } else {
                    far = t;
                }
            }
            middle + way * near
        })
        .collect()
}

/// A pane that fills a rim, on a surface that a ray from each point meets. `out` is the way out of the
/// surface.
fn pane(middle: Vec2, rim: &[Vec2], on: impl Fn(Vec2) -> Vec3, out: impl Fn(Vec3) -> Vec3) -> Mesh {
    const RINGS: u32 = 5;
    let count = rim.len() as u32;
    let mut mesh = Mesh::default();
    let mut add = |place: Vec2| {
        let p = on(place);
        mesh.points.push(p);
        mesh.normals.push(out(p).normalize_or(Vec3::Y));
        mesh.places.push(place);
    };
    add(middle);
    for ring in 1..=RINGS {
        for edge in rim {
            // It ends inside the frame.
            add(middle.lerp(*edge, 1.03 * ring as f32 / RINGS as f32));
        }
    }
    for i in 0..count {
        let next = (i + 1) % count;
        mesh.faces.push([0, 1 + i, 1 + next]);
        for ring in 0..RINGS - 1 {
            let (a, b) = (1 + ring * count, 1 + (ring + 1) * count);
            mesh.faces.push([a + i, b + i, b + next]);
            mesh.faces.push([a + i, b + next, a + next]);
        }
    }
    let [a, b, c] = mesh.faces[0].map(|i| mesh.points[i as usize]);
    if (b - a).cross(c - a).dot(mesh.normals[0]) < 0.0 {
        for face in &mut mesh.faces {
            face.swap(1, 2);
        }
    }
    mesh
}

fn wheel(s: &CarSkins) -> Assembly {
    // Outside is up.
    let mut all = Assembly::new();
    let side = 0.080;
    let mut tyre = vec![Vec2::new(0.205, -0.055), Vec2::new(0.225, -side)];
    tyre.extend([[0.285, -side - 0.004], [0.308, -0.066], [0.319, -0.050]].map(Vec2::from));
    // Grooves.
    for y in [-0.032_f32, -0.011, 0.011, 0.032] {
        let r = WHEEL;
        tyre.extend(
            [
                [r, y - 0.005],
                [r - 0.007, y - 0.003],
                [r - 0.007, y + 0.003],
                [r, y + 0.005],
            ]
            .map(Vec2::from),
        );
    }
    tyre.extend([[0.319, 0.050], [0.308, 0.066], [0.285, side + 0.004]].map(Vec2::from));
    tyre.extend([[0.225, side], [0.205, 0.055], [0.205, -0.055]].map(Vec2::from));
    all.add(s.rubber, lathe(&tyre, 64, 0.6));
    let white = [
        [0.222, 0.070],
        [0.262, 0.074],
        [0.268, 0.0850],
        [0.262, 0.0862],
        [0.230, 0.0838],
        [0.222, 0.0815],
        [0.222, 0.070],
    ];
    all.add(s.white, lathe(&white.map(Vec2::from), 64, 0.4));
    let rim = [
        [0.0, 0.0],
        [0.200, -0.060],
        [0.214, -0.060],
        [0.214, 0.074],
        [0.208, 0.080],
        [0.200, 0.076],
        [0.192, 0.050],
        [0.150, 0.040],
        [0.0, 0.046],
    ];
    all.add(s.paint, lathe(&rim.map(Vec2::from), 48, 0.6));
    let cap = [
        [0.0, 0.040],
        [0.146, 0.036],
        [0.150, 0.042],
        [0.144, 0.050],
        [0.120, 0.062],
        [0.095, 0.066],
        [0.080, 0.062],
        [0.070, 0.066],
        [0.050, 0.078],
        [0.025, 0.085],
        [0.0, 0.087],
    ];
    all.add(s.chrome, lathe(&cap.map(Vec2::from), 48, 0.6));
    all
}

fn plate_with_number(s: &CarSkins) -> Assembly {
    let mut all = Assembly::new();
    all.add(s.white, rounded(Vec3::new(0.34, 0.125, 0.006), 0.002));
    let (wide, lines) = words("FN 1960", 0.24);
    let high = 0.054;
    let lines: Vec<Vec<Vec2>> = lines
        .into_iter()
        .map(|line| {
            line.into_iter()
                .map(|p| p * high - Vec2::new(wide * high / 2.0, high / 2.0))
                .collect()
        })
        .collect();
    all.add(s.dark, neon_lines(&lines, 0.0042).at(0.0, 0.0, 0.0022));
    all
}

/// A car with everything one can see through its windows: seats, a wheel and a dashboard.
pub fn car(s: &CarSkins) -> Car {
    let mut all = Assembly::new();
    let shell = sculpt(
        Vec3::new(-0.92, 0.12, -2.26),
        Vec3::new(0.92, 1.50, 2.26),
        0.020,
        body,
    );
    all.add(s.paint, shell);
    // Where the skin of the body is, from outside.
    let from_side = |side: f32, y: f32, z: f32| {
        meet(&solid, Vec3::new(side * 1.2, y, z), Vec3::X * -side, 1.2).unwrap_or(Vec3::new(
            side * 0.8,
            y,
            z,
        ))
    };
    let from_above = |x: f32, z: f32| {
        meet(&solid, Vec3::new(x, 1.8, z), -Vec3::Y, 1.7).unwrap_or(Vec3::new(x, 0.9, z))
    };
    let from_end = |x: f32, y: f32, front: bool| {
        let way = if front { 1.0 } else { -1.0 };
        meet(&solid, Vec3::new(x, y, way * 2.6), Vec3::Z * -way, 2.6).unwrap_or(Vec3::new(
            x,
            y,
            way * 2.1,
        ))
    };
    // Gaps of the doors, the hood and the trunk.
    let gap = |path: Vec<Vec3>| {
        let path: Vec<Vec3> = path
            .iter()
            .map(|p| *p - slope(&solid, *p, 0.002).normalize_or(Vec3::Y) * 0.0012)
            .collect();
        tube(&path, |_| 0.0022, 6)
    };
    for side in [-1.0_f32, 1.0] {
        let corners = [
            [0.985, 0.70],
            [0.80, 0.735],
            [0.50, 0.725],
            [0.30, 0.66],
            [0.262, 0.55],
            [0.255, 0.0],
            [0.262, -0.30],
            [0.32, -0.40],
            [0.55, -0.43],
            [0.985, -0.42],
        ];
        let path = curve(&corners.map(Vec2::from), 6);
        all.add(
            s.dark,
            gap(path.iter().map(|p| from_side(side, p.x, p.y)).collect()),
        );
        // A trim along the whole side.
        let trim: Vec<Vec3> = (0..=48)
            .map(|i| {
                let z = -1.93 + 3.84 * i as f32 / 48.0;
                from_side(side, 0.655 + 0.012 * z, z)
            })
            .collect();
        all.add(
            s.chrome,
            tube(
                &trim,
                |t| 0.0085 * libm::sqrtf((t.min(1.0 - t) * 12.0).min(1.0)).max(0.25),
                10,
            ),
        );
        // Below the windows, the length of the cabin.
        let belt: Vec<Vec3> = (0..=30)
            .map(|i| from_side(side, 0.978, -1.36 + 2.02 * i as f32 / 30.0))
            .collect();
        all.add(s.chrome, tube(&belt, |_| 0.005, 8));
        let hold = from_side(side, 0.86, -0.27);
        all.add(
            s.chrome,
            rounded_fine(Vec3::new(0.014, 0.020, 0.135), 0.006, 3).placed(at(
                hold.x + side * 0.026,
                hold.y,
                hold.z,
            )),
        );
        for z in [-0.055, 0.055] {
            let foot = from_side(side, 0.86, -0.27 + z);
            all.add(
                s.chrome,
                tube(
                    &[foot - Vec3::X * side * 0.004, foot + Vec3::X * side * 0.024],
                    |_| 0.0065,
                    10,
                ),
            );
        }
        // A mirror on a stalk.
        let foot = from_side(side, 0.955, 0.60);
        let head = foot + Vec3::new(side * 0.085, 0.085, -0.02);
        all.add(
            s.chrome,
            tube(
                &[
                    foot - Vec3::X * side * 0.01,
                    foot.lerp(head, 0.6) + Vec3::Y * 0.02,
                    head,
                ],
                |_| 0.006,
                10,
            ),
        );
        let cup = [
            [0.0, 0.030],
            [0.030, 0.026],
            [0.052, 0.010],
            [0.060, -0.010],
            [0.057, -0.012],
            [0.0, -0.009],
        ];
        all.add(
            s.chrome,
            lathe(&cup.map(|p| Vec2::new(p[0], -p[1])), 32, 0.6).placed(
                Affine3A::from_translation(head)
                    * Affine3A::from_rotation_x(-std::f32::consts::FRAC_PI_2),
            ),
        );
    }
    let hood = [
        [0.50, 1.86],
        [0.545, 1.70],
        [0.55, 1.20],
        [0.56, 0.98],
        [0.50, 0.91],
        [0.0, 0.955],
        [-0.50, 0.91],
        [-0.56, 0.98],
        [-0.55, 1.20],
        [-0.545, 1.70],
        [-0.50, 1.86],
    ];
    let trunk = [
        [0.52, -1.97],
        [0.54, -1.80],
        [0.53, -1.66],
        [0.44, -1.585],
        [0.0, -1.665],
        [-0.44, -1.585],
        [-0.53, -1.66],
        [-0.54, -1.80],
        [-0.52, -1.97],
    ];
    for outline in [&hood[..], &trunk[..]] {
        let points: Vec<Vec2> = outline.iter().copied().map(Vec2::from).collect();
        let path = curve(&points, 6);
        all.add(
            s.dark,
            gap(path.iter().map(|p| from_above(p.x, p.y)).collect()),
        );
    }
    // A strip on the hood with a wing at its end.
    let strip: Vec<Vec3> = (0..=20)
        .map(|i| from_above(0.0, 1.10 + 0.86 * i as f32 / 20.0))
        .collect();
    all.add(s.chrome, tube(&strip, |t| 0.004 + 0.006 * t * t, 10));
    // Panes in chrome rims.
    for side in [-1.0_f32, 1.0] {
        for which in 0..2 {
            let middle = Vec2::new([0.02, -0.80][which], 1.13);
            let edge = rim(middle, |p| side_window(p.x, p.y, which), 64);
            let mut path: Vec<Vec3> = edge.iter().map(|p| from_side(side, p.y, p.x)).collect();
            path.push(path[0]);
            all.add(s.chrome, loop_of(&path, 0.0065));
            let inner = |p: Vec3| cabin(p, 0.018);
            let on = |p: Vec2| {
                let from = Vec3::new(side * 1.2, p.y, p.x);
                meet(&inner, from, Vec3::X * -side, 1.2).unwrap_or(Vec3::new(side * 0.6, p.y, p.x))
            };
            let mesh = pane(middle, &edge, on, |p| slope(&inner, p, 0.002));
            all.add(s.glass, mesh);
        }
    }
    for front in [true, false] {
        let middle = Vec2::new(0.0, 1.16);
        let edge = rim(middle, |p| end_window(p.x, p.y, front), 72);
        let way = if front { 1.0 } else { -1.0 };
        let mut path: Vec<Vec3> = edge.iter().map(|p| from_end(p.x, p.y, front)).collect();
        path.push(path[0]);
        all.add(s.chrome, loop_of(&path, 0.0075));
        let inner = |p: Vec3| cabin(p, 0.018);
        all.add(
            s.glass,
            pane(
                middle,
                &edge,
                |p| {
                    meet(&inner, Vec3::new(p.x, p.y, way * 2.2), Vec3::Z * -way, 2.2)
                        .unwrap_or(Vec3::new(p.x, p.y, way * 0.6))
                },
                |p| slope(&inner, p, 0.002),
            ),
        );
    }
    // Wipers lie on the windscreen.
    for x in [-0.30_f32, 0.12] {
        let on = |x: f32, y: f32| {
            let p = from_end(x, y, true);
            let inner = |p: Vec3| cabin(p, 0.018);
            let p = meet(&inner, Vec3::new(p.x, p.y, 2.2), -Vec3::Z, 2.2).unwrap_or(p);
            p + slope(&inner, p, 0.002).normalize_or(Vec3::Z) * 0.009
        };
        let arm: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                on(x + 0.02 * t, 1.030 + 0.04 * t)
            })
            .collect();
        all.add(s.chrome, tube(&arm, |_| 0.004, 8));
        let blade: Vec<Vec3> = (0..=14)
            .map(|i| {
                let t = i as f32 / 14.0;
                on(x - 0.10 + 0.36 * t, 1.060 + 0.035 * t)
            })
            .collect();
        all.add(s.dark, tube(&blade, |_| 0.0045, 6));
    }
    // Bumpers, bent around the corners, with two horns each.
    let bumper = |front: bool| {
        let (way, y, far) = if front {
            (1.0, 0.405, 2.215)
        } else {
            (-1.0, 0.43, 2.215)
        };
        let mut half: Vec<Vec3> = [
            [0.0, 0.0],
            [0.30, -0.018],
            [0.58, -0.085],
            [0.76, -0.180],
            [0.838, -0.290],
            [0.852, -0.45],
        ]
        .map(|[x, z]| Vec3::new(x, y, way * (far + z)))
        .to_vec();
        let mut path: Vec<Vec3> = half.iter().skip(1).rev().map(|p| p.with_x(-p.x)).collect();
        path.append(&mut half);
        if !front {
            path.reverse();
        }
        // A blade that bulges outwards.
        let section: Vec<Vec2> = [
            [-0.010, -0.052],
            [0.006, -0.050],
            [0.019, -0.034],
            [0.025, -0.012],
            [0.025, 0.012],
            [0.019, 0.034],
            [0.006, 0.050],
            [-0.010, 0.052],
            [-0.004, 0.030],
            [0.002, 0.0],
            [-0.004, -0.030],
        ]
        .map(|[x, y]| Vec2::new(-x, y))
        .to_vec();
        sweep(&curve(&path, 6), &section, Vec3::Y, 0.7)
    };
    for front in [true, false] {
        let way = if front { 1.0 } else { -1.0 };
        all.add(s.chrome, bumper(front));
        let y = if front { 0.405 } else { 0.43 };
        for x in [-0.26_f32, 0.26] {
            all.add(
                s.chrome,
                rounded_fine(Vec3::new(0.046, 0.165, 0.050), 0.020, 4).at(
                    x,
                    y + 0.012,
                    way * 2.215,
                ),
            );
            all.add(
                s.dark,
                rounded(Vec3::new(0.04, 0.03, 0.22), 0.004).at(x, y, way * 2.10),
            );
        }
        let plate_y = if front { 0.300 } else { 0.585 };
        let z = if front {
            2.19
        } else {
            -from_end(0.0, 0.585, false).z + 0.012
        };
        let turn = if front { 0.0 } else { std::f32::consts::PI };
        all.include(
            plate_with_number(s),
            at(0.0, plate_y, way * z) * Affine3A::from_rotation_y(turn),
        );
    }
    // Bars of the grille in their frame.
    let mouth = round_rectangle(Vec2::new(0.88, 0.176), 0.075, 8);
    let mut frame: Vec<Vec3> = mouth
        .iter()
        .map(|p| from_end(p.x, p.y + 0.525, true) - Vec3::Z * 0.004)
        .collect();
    frame.push(frame[0]);
    all.add(s.chrome, loop_of(&frame, 0.011));
    for i in 0..6 {
        let y = 0.525 + 0.0265 * (i as f32 - 2.5);
        let half = (0..60)
            .map(|k| 0.44 - 0.004 * k as f32)
            .find(|x| plate_of(Vec2::new(*x, y - 0.525), Vec2::new(0.44, 0.088), 0.075) < -0.002)
            .unwrap_or(0.36);
        let bar: Vec<Vec3> = (0..=16)
            .map(|k| {
                let x = half * (k as f32 / 8.0 - 1.0);
                from_end(x, y, true) - Vec3::Z * 0.024
            })
            .collect();
        all.add(s.chrome, tube(&bar, |_| 0.0055, 8));
    }
    all.add(
        s.dark,
        rounded(Vec3::new(0.92, 0.19, 0.012), 0.003).at(0.0, 0.525, 1.968),
    );
    // Lamps with a mirror behind the bulb and a pane before it.
    let mut lamp = Assembly::new();
    let bowl = crate::craft::shapes::shell(
        &[
            Vec2::new(0.0, 0.004),
            Vec2::new(0.030, 0.008),
            Vec2::new(0.058, 0.024),
            Vec2::new(0.076, 0.045),
            Vec2::new(0.086, 0.068),
        ],
        0.002,
        40,
        0.7,
    );
    lamp.add(s.chrome, bowl);
    let hoop = [
        [0.080, 0.062],
        [0.098, 0.060],
        [0.108, 0.066],
        [0.106, 0.078],
        [0.094, 0.086],
        [0.084, 0.080],
        [0.080, 0.062],
    ];
    lamp.add(s.chrome, lathe(&hoop.map(Vec2::from), 48, 0.9));
    let dome: Vec<Vec2> = (0..=8)
        .rev()
        .map(|i| {
            let r = 0.084 * i as f32 / 8.0;
            Vec2::new(r, 0.092 - 1.6 * r * r)
        })
        .collect();
    lamp.add(s.glass, lathe(&dome, 40, 0.9));
    let mut front = vec![];
    let forward = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    for x in [-0.612, 0.612] {
        let place = at(x, 0.705, 1.975) * forward;
        all.include(lamp.clone(), place);
        front.push(place * at(0.0, 0.030, 0.0));
    }
    let mut tail = Assembly::new();
    let hoop = [
        [0.052, 0.010],
        [0.066, 0.010],
        [0.070, 0.016],
        [0.066, 0.024],
        [0.056, 0.026],
        [0.052, 0.010],
    ];
    tail.add(s.chrome, lathe(&hoop.map(Vec2::from), 40, 0.9));
    let dome: Vec<Vec2> = (0..=8)
        .rev()
        .map(|i| {
            let r = 0.055 * i as f32 / 8.0;
            Vec2::new(r, 0.052 - 9.0 * r * r)
        })
        .collect();
    tail.add(s.red, lathe(&dome, 40, 0.9));
    let mut back = vec![];
    for x in [-0.625, 0.625] {
        let place = at(x, 0.735, -2.068) * Affine3A::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        all.include(tail.clone(), place);
        back.push(place * at(0.0, -0.030, 0.0));
    }
    // Wheels.
    let one = wheel(s);
    for (x, z) in [
        (0.688, FRONT_AXLE),
        (-0.688, FRONT_AXLE),
        (0.688, REAR_AXLE),
        (-0.688, REAR_AXLE),
    ] {
        let turn = if x > 0.0 { -90.0_f32 } else { 90.0 };
        all.include(
            one.clone(),
            at(x, WHEEL, z) * Affine3A::from_rotation_z(turn.to_radians()),
        );
    }
    // Inside.
    for x in [-0.33, 0.33] {
        all.add(
            s.leather,
            soft(Vec3::new(0.56, 0.17, 0.50), 0.05, 0.02, 7).at(x, 0.50, -0.08),
        );
        all.add(
            s.leather,
            soft(Vec3::new(0.56, 0.62, 0.13), 0.05, 0.02, 8)
                .placed(at(x, 0.80, -0.40) * Affine3A::from_rotation_x(-0.22)),
        );
    }
    all.add(
        s.leather,
        soft(Vec3::new(1.20, 0.17, 0.46), 0.05, 0.02, 9).at(0.0, 0.50, -0.92),
    );
    all.add(
        s.leather,
        soft(Vec3::new(1.18, 0.50, 0.12), 0.05, 0.02, 10)
            .placed(at(0.0, 0.76, -1.17) * Affine3A::from_rotation_x(-0.25)),
    );
    let column = at(0.33, 0.93, 0.40) * Affine3A::from_rotation_x(-1.15);
    all.add(s.white, ring(0.19, 0.011, 48, 10).placed(column));
    all.add(s.chrome, plate(0.045).placed(column * at(0.0, -0.01, 0.0)));
    for turn in [0.0_f32, 2.2, 4.1] {
        let (sin, cos) = libm::sincosf(turn);
        all.add(
            s.chrome,
            tube(
                &[
                    Vec3::new(sin * 0.02, -0.008, cos * 0.02),
                    Vec3::new(sin * 0.186, 0.0, cos * 0.186),
                ],
                |_| 0.006,
                8,
            )
            .placed(column),
        );
    }
    all.add(
        s.dark,
        tube(
            &[Vec3::new(0.0, -0.012, 0.0), Vec3::new(0.0, -0.34, 0.0)],
            |_| 0.018,
            12,
        )
        .placed(column),
    );
    for x in [0.25, 0.41] {
        let dial = at(x, 0.90, 0.700) * Affine3A::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        all.add(s.chrome, ring(0.052, 0.005, 32, 8).placed(dial));
        all.add(s.dark, plate(0.050).placed(dial));
    }
    Car {
        body: all,
        front,
        back,
    }
}

/// A closed loop of a round bar.
fn loop_of(path: &[Vec3], radius: f32) -> Mesh {
    let section = crate::craft::shapes::circle(radius, 8);
    let up = {
        let (a, b, c) = (path[0], path[path.len() / 3], path[2 * path.len() / 3]);
        (b - a).cross(c - a).normalize_or(Vec3::Y)
    };
    sweep(path, &section, up, 1.2)
}
