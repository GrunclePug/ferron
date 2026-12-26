//! What a cathedral is built of: vaults with ribs, piers with shafts and capitals, and windows with
//! tracery.

use glam::{Affine3A, Vec2, Vec3};

use crate::Mesh;
use crate::craft::noise::smooth;
use crate::craft::shapes::{Arch, Hole, curve, lathe, sweep, thick_sheet, tube};
use crate::craft::surfaces::ROSE;

/// A skin over a net of points, whose front is where rows go up and points to the right. Bends of less
/// than `crease` radians look smooth. `ring` says that the last point of each row is its first.
fn net(rows: &[Vec<Vec3>], ring: bool, crease: f32) -> Mesh {
    let (high, wide) = (rows.len() - 1, rows[0].len() - 1);
    let across = |i: usize, j: usize| {
        let [a, b, c, d] = [
            rows[i][j],
            rows[i][j + 1],
            rows[i + 1][j + 1],
            rows[i + 1][j],
        ];
        (c - a).cross(d - b) / 2.0
    };
    let fronts: Vec<Vec<Vec3>> = (0..high)
        .map(|i| (0..wide).map(|j| across(i, j)).collect())
        .collect();
    let sharp = libm::cosf(crease);
    // The normal of the square `i, j` at one of its corners.
    let normal = |i: usize, j: usize, up: usize, right: usize| {
        let own = fronts[i][j].normalize_or_zero();
        let mut sum = Vec3::ZERO;
        for row in [i + up, (i + up).wrapping_sub(1)] {
            for column in [j + right, (j + right).wrapping_sub(1)] {
                let column = match column {
                    usize::MAX if ring => wide - 1,
                    c if c == wide && ring => 0,
                    c => c,
                };
                if row < high && column < wide {
                    let other = fronts[row][column];
                    if own.dot(other.normalize_or_zero()) > sharp {
                        sum += other;
                    }
                }
            }
        }
        sum.normalize_or(if own == Vec3::ZERO { Vec3::Y } else { own })
    };
    // Metres along the longest row and the longest column.
    let along = |points: &mut dyn Iterator<Item = Vec3>| {
        let mut far = vec![0.0];
        let mut last = points.next();
        for p in points {
            far.push(far[far.len() - 1] + last.map_or(0.0, |q| q.distance(p)));
            last = Some(p);
        }
        far
    };
    let longest = |all: Vec<Vec<f32>>| {
        all.into_iter()
            .max_by(|a, b| a[a.len() - 1].total_cmp(&b[b.len() - 1]))
            .unwrap_or_default()
    };
    let us = longest(
        rows.iter()
            .map(|row| along(&mut row.iter().copied()))
            .collect(),
    );
    let vs = longest(
        (0..=wide)
            .map(|j| along(&mut rows.iter().map(|row| row[j])))
            .collect(),
    );
    let mut mesh = Mesh::default();
    for i in 0..high {
        for j in 0..wide {
            mesh.quad(
                [
                    rows[i][j],
                    rows[i][j + 1],
                    rows[i + 1][j + 1],
                    rows[i + 1][j],
                ],
                [
                    normal(i, j, 0, 0),
                    normal(i, j, 0, 1),
                    normal(i, j, 1, 1),
                    normal(i, j, 1, 0),
                ],
                [
                    Vec2::new(us[j], -vs[i]),
                    Vec2::new(us[j + 1], -vs[i]),
                    Vec2::new(us[j + 1], -vs[i + 1]),
                    Vec2::new(us[j], -vs[i + 1]),
                ],
            );
        }
    }
    mesh
}

/// The bow of a vault: it rises from the capitals to its highest line, in a bow that has a point there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vault {
    /// Where it begins.
    pub spring: f32,
    /// How much higher its top is.
    pub rise: f32,
    /// How pointed it is: 0 for half a circle, and more for a sharper point.
    pub point: f32,
}

impl Vault {
    /// How high it is, where `t` goes from 0 for its top to 1 for its foot.
    pub fn height(&self, t: f32) -> f32 {
        let k = self.point;
        let t = t.abs().min(1.0) + k;
        self.spring
            + self.rise * libm::sqrtf(((1.0 + k) * (1.0 + k) - t * t).max(0.0) / (1.0 + 2.0 * k))
    }

    /// Values from 1 for the foot to 0 for the top, with even steps along the bow.
    fn steps(&self, count: u32) -> Vec<f32> {
        let k = self.point;
        let most = libm::acosf(k / (1.0 + k));
        (0..=count)
            .map(|i| match i {
                0 => 1.0,
                i if i == count => 0.0,
                i => (1.0 + k) * libm::cosf(most * i as f32 / count as f32) - k,
            })
            .collect()
    }

    /// The path of a rib from one capital over the top to another, seen from above.
    pub fn arch(&self, from: Vec2, to: Vec2, count: u32) -> Vec<Vec3> {
        let steps = self.steps(count);
        let there = steps.iter().map(|t| 0.5 - 0.5 * t);
        let back = steps.iter().rev().skip(1).map(|t| 0.5 + 0.5 * t);
        there
            .chain(back)
            .map(|s| {
                let p = from.lerp(to, s);
                Vec3::new(p.x, self.height(2.0 * s - 1.0), p.y)
            })
            .collect()
    }

    /// One of the webs between ribs: from the top at `middle` to the wall between the capitals `a` and
    /// `b`, seen from above. It is `thick`, and its stones lie in slightly bent rows. Two vaults that
    /// share a rib fit together without a gap.
    pub fn web(&self, middle: Vec2, [a, b]: [Vec2; 2], thick: f32) -> Mesh {
        const ROWS: u32 = 22;
        const ALONG: u32 = 8;
        let wall = (a + b) / 2.0;
        let steps = self.steps(ROWS);
        let half = |corner: Vec2| {
            let at = |t: f32, i: u32, up: f32| {
                let s = i as f32 / ALONG as f32;
                let u = t + (1.0 - t) * s;
                let p = if i == ALONG {
                    wall + (corner - wall) * t
                } else {
                    middle + (wall - middle) * u + (corner - wall) * t
                };
                let bend = 0.09 * 4.0 * s * (1.0 - s) * (1.0 - t);
                Vec3::new(p.x, self.height(t) + bend + up, p.y)
            };
            let rows = |up: f32| -> Vec<Vec<Vec3>> {
                steps
                    .iter()
                    .map(|t| (0..=ALONG).map(|i| at(*t, i, up)).collect())
                    .collect()
            };
            let (inner, outer) = (rows(0.0), rows(thick));
            let last = steps.len() - 1;
            let across =
                |line: &dyn Fn(&[Vec<Vec3>], usize) -> Vec3, count: usize| -> [Vec<Vec3>; 2] {
                    [&inner, &outer].map(|side| (0..=count).map(|i| line(side, i)).collect())
                };
            let turned = |rows: &[Vec<Vec3>]| -> Vec<Vec<Vec3>> {
                rows.iter()
                    .map(|row| row.iter().rev().copied().collect())
                    .collect()
            };
            let along = ALONG as usize;
            let rib = across(&|side, i| side[i][0], last);
            let end = across(&|side, i| side[i][along], last);
            let top = across(&|side, i| side[last][i], along);
            let foot = across(&|side, i| side[0][i], along);
            Mesh::joined([
                net(&inner, false, 0.6),
                net(&turned(&outer), false, 0.6),
                net(&rib, false, 0.6),
                net(&turned(&end), false, 0.6),
                net(&top, false, 0.6),
                net(&turned(&foot), false, 0.6),
            ])
            .outwards()
        };
        Mesh::joined([half(a), half(b).shifted(Vec2::new(0.4, 0.15))])
    }
}

/// The outline of a rib, `wide` and `deep` below the web that lies on it at `y = 0`: a round bar with
/// hollows at its sides.
pub fn rib_outline(wide: f32, deep: f32) -> Vec<Vec2> {
    let side: [[f32; 2]; 15] = [
        [1.0, 0.24],
        [1.0, -0.12],
        [0.93, -0.18],
        [0.74, -0.21],
        [0.58, -0.28],
        [0.50, -0.38],
        [0.49, -0.46],
        [0.62, -0.50],
        [0.64, -0.60],
        [0.60, -0.72],
        [0.50, -0.83],
        [0.36, -0.91],
        [0.20, -0.955],
        [0.16, -1.0],
        [0.0, -1.0],
    ];
    let half = |x: f32| move |p: &[f32; 2]| Vec2::new(x * p[0] * wide / 2.0, p[1] * deep);
    let mut line: Vec<Vec2> = side.iter().map(half(1.0)).collect();
    line.extend(side.iter().rev().skip(1).map(half(-1.0)));
    line
}

/// A rib along an [`Vault::arch`].
pub fn rib(path: &[Vec3], outline: &[Vec2]) -> Mesh {
    let along = path[path.len() - 1] - path[0];
    let out = Vec3::new(-along.x, 0.0, -along.z).normalize_or(Vec3::Y);
    sweep(path, outline, out, 0.55)
}

/// The outline of round shafts around a core: the circles that a pier consists of, by their middles
/// and radii. The origin has to be in it, and see all of it.
pub fn shafts(circles: &[(Vec2, f32)], around: u32) -> Vec<Vec2> {
    (0..around)
        .map(|i| {
            let (sin, cos) = libm::sincosf(i as f32 / around as f32 * std::f32::consts::TAU);
            let way = Vec2::new(cos, sin);
            let far = circles
                .iter()
                .filter_map(|(middle, radius)| {
                    let along = middle.dot(way);
                    let off = middle.perp_dot(way);
                    let rest = radius * radius - off * off;
                    (rest > 0.0).then(|| along + libm::sqrtf(rest))
                })
                .fold(0.0, f32::max);
            way * far
        })
        .collect()
}

/// A pier or a part of one that consists of round [`shafts`], from the bottom up: `rings` has heights,
/// and how much thicker the shafts are there.
pub fn stack(circles: &[(Vec2, f32)], around: u32, rings: &[[f32; 2]]) -> Mesh {
    let count = around as usize;
    let row = |y: f32, off: f32| -> Vec<Vec3> {
        let thicker: Vec<(Vec2, f32)> = circles.iter().map(|(p, r)| (*p, r + off)).collect();
        let outline = shafts(&thicker, around);
        (0..=count)
            .map(|i| Vec3::new(outline[i % count].x, y, outline[i % count].y))
            .rev()
            .collect()
    };
    let point = |y: f32| vec![Vec3::Y * y; count + 1];
    let mut rows = vec![point(rings[0][0])];
    rows.extend(rings.iter().map(|[y, off]| row(*y, *off)));
    rows.push(point(rings[rings.len() - 1][0]));
    // From the circle to its middle, a picture would be drawn together.
    let mut mesh = net(&rows, true, 0.55);
    for (place, (point, normal)) in mesh
        .places
        .iter_mut()
        .zip(mesh.points.iter().zip(&mesh.normals))
    {
        if normal.y.abs() > 0.99 {
            *place = Vec2::new(point.x, point.z);
        }
    }
    mesh.outwards()
}

/// Rings for the foot of a pier: a plinth and two round bars, from 0 to `high`.
pub fn foot_rings(high: f32, wide: f32) -> Vec<[f32; 2]> {
    [
        [0.0, 1.0],
        [0.52, 1.0],
        [0.55, 0.94],
        [0.56, 0.80],
        [0.585, 0.88],
        [0.625, 0.91],
        [0.665, 0.88],
        [0.69, 0.78],
        [0.71, 0.60],
        [0.75, 0.50],
        [0.80, 0.52],
        [0.84, 0.60],
        [0.88, 0.62],
        [0.92, 0.55],
        [0.945, 0.36],
        [0.95, 0.12],
        [1.0, 0.0],
    ]
    .map(|[y, off]| [y * high, off * wide])
    .to_vec()
}

/// Rings for a capital between `low` and `high`: a neck, a bell, and the plate on it.
pub fn capital_rings(low: f32, high: f32, wide: f32) -> Vec<[f32; 2]> {
    [
        [-0.06, 0.0],
        [-0.04, 0.16],
        [0.0, 0.24],
        [0.04, 0.16],
        [0.05, 0.02],
        [0.20, 0.04],
        [0.38, 0.12],
        [0.54, 0.28],
        [0.66, 0.50],
        [0.70, 0.58],
        [0.71, 0.76],
        [0.78, 0.86],
        [0.84, 0.90],
        [0.86, 1.0],
        [0.98, 1.0],
        [1.0, 0.96],
    ]
    .map(|[y, off]| [low + y * (high - low), off * wide])
    .to_vec()
}

/// A leaf that bends outwards and rolls in at its tip, as on capitals. It grows from the origin up,
/// `high` metres, with its front towards `z`.
pub fn crocket(high: f32) -> Mesh {
    // The stem follows the bell, bends outwards more and more, and ends in a roll.
    let stem = |t: f32| {
        const STEPS: u32 = 24;
        let mut p = Vec2::ZERO;
        for i in 0..STEPS {
            let at = t * (i as f32 + 0.5) / STEPS as f32;
            let (sin, cos) = libm::sincosf(0.45 * at + 3.5 * smooth(0.45, 1.25, at));
            p += Vec2::new(sin, cos) * (1.22 * t / STEPS as f32);
        }
        p
    };
    // Small ones need fewer triangles.
    let grid = if high < 0.11 { [4, 9] } else { [6, 12] };
    thick_sheet(grid, Vec2::splat(high), high * 0.045, |p| {
        let (x, t) = (2.0 * p.x - 1.0, 1.0 - p.y);
        let on = stem(t);
        let lobes = 1.0 + 0.12 * libm::cosf(t * 17.0);
        let wide = (0.12 + 0.22 * libm::sinf((t * 0.80 + 0.12) * std::f32::consts::PI)) * lobes;
        // The middle is hollow.
        Vec3::new(x * wide, on.y, on.x + 0.02 - 0.07 * x * x * (1.0 - t)) * high
    })
}

/// Copies of a leaf in a circle or along an outline: one at every `step` metres of it, moved outwards
/// by `off`.
pub fn wreath(outline: &[Vec2], step: f32, off: f32, y: f32) -> Vec<Affine3A> {
    let count = outline.len();
    let whole: f32 = (0..count)
        .map(|i| outline[i].distance(outline[(i + 1) % count]))
        .sum();
    let some = libm::roundf(whole / step).max(3.0);
    let step = whole / some;
    let mut places = vec![];
    let (mut far, mut next) = (0.0, step / 2.0);
    for i in 0..count {
        let (a, b) = (outline[i], outline[(i + 1) % count]);
        let long = a.distance(b);
        while next < far + long {
            let p = a.lerp(b, (next - far) / long);
            // Between the way out of the edge and away from the middle, so that they don't meet.
            let d = (b - a).normalize_or_zero();
            let out = (Vec2::new(d.y, -d.x) + p.normalize_or_zero()).normalize_or(Vec2::X);
            let p = p + out * off;
            places.push(
                Affine3A::from_translation(Vec3::new(p.x, y, p.y))
                    * Affine3A::from_rotation_y(libm::atan2f(out.x, out.y)),
            );
            next += step;
        }
        far += long;
    }
    places
}

/// The outline of a bar of tracery: `wide` as one sees it, and `deep`.
pub fn bar_outline(wide: f32, deep: f32) -> Vec<Vec2> {
    let side: [[f32; 2]; 5] = [
        [1.0, 0.22],
        [0.72, 0.40],
        [0.52, 0.62],
        [0.30, 0.92],
        [0.16, 1.0],
    ];
    let corner =
        |x: f32, y: f32| move |p: &[f32; 2]| Vec2::new(x * p[0] * wide, y * p[1] * deep) / 2.0;
    let mut line: Vec<Vec2> = side.iter().map(corner(1.0, 1.0)).collect();
    line.extend(side.iter().rev().map(corner(-1.0, 1.0)));
    line.extend(side.iter().map(corner(-1.0, -1.0)));
    line.extend(side.iter().rev().map(corner(1.0, -1.0)));
    line
}

fn circle_path(middle: Vec2, radius: f32, count: u32) -> Vec<Vec3> {
    (0..=count)
        .map(|i| {
            let (sin, cos) =
                libm::sincosf((i % count) as f32 / count as f32 * std::f32::consts::TAU);
            (middle + Vec2::new(cos, sin) * radius).extend(0.0)
        })
        .collect()
}

/// Bars of stone in a pointed window of this size: two lights with a round one above. The origin is in
/// the middle of its lower edge, and the glass lies at `z = 0`. It fits [`crate::craft::leaded`].
pub fn tracery(size: Vec2, bar: f32, deep: f32) -> Mesh {
    let wide = size.x;
    let spring = size.y - wide * 0.866_025_4;
    let outline = bar_outline(bar, deep);
    let thin = bar_outline(bar * 0.9, deep * 0.96);
    let bow = |x: f32, low: f32| -> Vec<Vec3> {
        let hole = Hole::arched(
            x,
            0.0,
            wide / 2.0,
            spring + wide * 0.433_012_7,
            Arch::Pointed,
        );
        let mut path = vec![Vec3::new(x, low, 0.0)];
        path.extend(hole.bow(24).into_iter().map(|p| p.extend(0.0)));
        path.push(Vec3::new(x + wide / 2.0, low, 0.0));
        path
    };
    let round = Vec2::new(0.0, spring + wide * 0.559_017);
    Mesh::joined([
        sweep(&bow(-wide / 2.0, -0.03), &outline, Vec3::Z, 0.5),
        sweep(
            &bow(0.0, -0.032),
            &bar_outline(bar * 0.98, deep * 0.985),
            Vec3::Z,
            0.5,
        ),
        sweep(&circle_path(round, wide / 4.0, 48), &thin, Vec3::Z, 0.5),
    ])
}

/// Bars of stone in a round window, around its middle: they fit [`crate::craft::Window::Rose`].
pub fn rose_tracery(radius: f32, bar: f32, deep: f32) -> Mesh {
    let mut parts = vec![];
    let ring = |middle: Vec2, r: f32, count: u32, scale: f32| {
        sweep(
            &circle_path(middle, r, count),
            &bar_outline(bar * scale, deep * (0.93 + 0.07 * scale)),
            Vec3::Z,
            0.5,
        )
    };
    parts.push(ring(Vec2::ZERO, radius * ROSE[0], 64, 1.3));
    parts.push(ring(Vec2::ZERO, radius, 128, 1.7));
    let post = curve(
        &[
            [0.0, 0.0],
            [0.075, 0.0],
            [0.075, 0.05],
            [0.058, 0.09],
            [0.043, 0.12],
            [0.043, 0.80],
            [0.052, 0.83],
            [0.046, 0.86],
            [0.085, 0.95],
            [0.090, 1.0],
            [0.0, 1.0],
        ]
        .map(Vec2::from),
        1,
    );
    for i in 0..12 {
        let turn = Affine3A::from_rotation_z(-(i as f32) * std::f32::consts::FRAC_PI_6);
        let half = Affine3A::from_rotation_z(-(i as f32 + 0.5) * std::f32::consts::FRAC_PI_6);
        // Little columns between the petals, and a bow over each.
        let (low, high) = (radius * (ROSE[0] + 0.004), radius * 0.545);
        let long = high - low;
        let line: Vec<Vec2> = post
            .iter()
            .map(|p| Vec2::new(p.x * bar / 0.10, low + p.y * long))
            .collect();
        parts.push(lathe(&line, 14, 0.6).placed(half));
        let reach = high * libm::sinf(std::f32::consts::PI / 12.0);
        let y = high * libm::cosf(std::f32::consts::PI / 12.0);
        let top = radius * (ROSE[1] - 0.006);
        let path: Vec<Vec3> = (0..=20)
            .map(|k| {
                let (sin, cos) = libm::sincosf(std::f32::consts::PI * (1.0 - k as f32 / 20.0));
                Vec3::new(reach * cos, y + (top - y) * sin, 0.0)
            })
            .collect();
        parts.push(
            sweep(
                &path,
                &bar_outline(
                    bar * (0.92 + 0.004 * i as f32),
                    deep * (0.90 + 0.003 * i as f32),
                ),
                Vec3::Z,
                0.5,
            )
            .placed(turn),
        );
        let round = Vec2::new(0.0, radius * ROSE[2]);
        parts.push(ring(round, radius * ROSE[3], 40, 0.94 + 0.003 * i as f32).placed(half));
    }
    Mesh::joined(parts)
}

/// A ring of round bars around an opening of a wall, along the bow of its top and down its sides to
/// `low`. The wall's face is at `z = 0`.
pub fn hood(hole: &Hole, low: f32, off: f32, outline: &[Vec2]) -> Mesh {
    let wide = hole.high.x - hole.low.x;
    let bow = Hole {
        low: hole.low - Vec2::new(off, 0.0),
        high: hole.high
            + Vec2::new(
                off,
                match hole.arch {
                    Arch::Flat => off,
                    Arch::Round => off,
                    Arch::Pointed => 2.0 * off * 0.866_025_4,
                },
            ),
        arch: hole.arch,
    };
    debug_assert!(wide > 0.0);
    let mut path = vec![Vec3::new(bow.low.x, low, 0.0)];
    path.extend(bow.bow(24).into_iter().map(|p| p.extend(0.0)));
    path.push(Vec3::new(bow.high.x, low, 0.0));
    sweep(&path, outline, Vec3::Z, 0.5)
}

/// A finial: a stem with leaves around it and a bud on top, `high` metres high.
pub fn finial(high: f32) -> Mesh {
    let line = curve(
        &[
            [0.0, 0.0],
            [0.10, 0.0],
            [0.075, 0.18],
            [0.055, 0.40],
            [0.10, 0.46],
            [0.055, 0.52],
            [0.045, 0.66],
            [0.10, 0.80],
            [0.085, 0.92],
            [0.02, 1.0],
            [0.0, 1.0],
        ]
        .map(|[x, y]| Vec2::new(x, y) * high),
        2,
    )
    .into_iter()
    .map(|p| Vec2::new(p.x.max(0.0), p.y))
    .collect::<Vec<_>>();
    let mut parts = vec![lathe(&line, 12, 0.7)];
    for i in 0..4 {
        parts.push(crocket(high * 0.42).placed(
            Affine3A::from_rotation_y((i as f32 * 90.0_f32).to_radians())
                * Affine3A::from_translation(Vec3::new(0.0, high * 0.42, high * 0.05)),
        ));
    }
    Mesh::joined(parts)
}

/// A chain of links from the origin down.
pub fn chain(long: f32, link: f32) -> Mesh {
    let count = libm::ceilf(long / (link * 0.78)) as u32;
    let step = long / count as f32;
    let thick = link * 0.085;
    // Thin chains need fewer triangles.
    let (around, sides) = if link < 0.05 { (8, 4) } else { (14, 6) };
    let mut parts = vec![];
    for i in 0..count {
        let path: Vec<Vec3> = (0..=around)
            .map(|k| {
                let (sin, cos) =
                    libm::sincosf((k % around) as f32 / around as f32 * std::f32::consts::TAU);
                Vec3::new(cos * link * 0.22, sin * (step / 2.0 + thick * 1.6), 0.0)
            })
            .collect();
        parts.push(
            sweep(
                &path,
                &crate::craft::shapes::circle(thick, sides),
                Vec3::Z,
                1.2,
            )
            .placed(
                Affine3A::from_translation(Vec3::Y * -(i as f32 + 0.5) * step)
                    * Affine3A::from_rotation_y(std::f32::consts::FRAC_PI_2 * (i % 2) as f32),
            ),
        );
    }
    Mesh::joined(parts)
}

/// Bars of iron before a window that hold its glass, `size` wide and high, one every `step` metres.
pub fn saddle_bars(size: Vec2, step: f32, thick: f32) -> Mesh {
    let count = libm::floorf(size.y / step) as u32;
    Mesh::joined((1..=count).map(|i| {
        let y = i as f32 * step;
        tube(
            &[
                Vec3::new(-size.x / 2.0 - 0.04, y, 0.0),
                Vec3::new(size.x / 2.0 + 0.04, y, 0.0),
            ],
            |_| thick,
            6,
        )
    }))
}
