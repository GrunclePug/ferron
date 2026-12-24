//! Solids and flat things in 3D with exact surfaces, and where a ray crosses them.
//!
//! Nothing here is made of triangles. A ball, a gem, a lens and a wine glass are described by
//! planes and by surfaces of second degree, so a ray meets the true surface and its true normal.
//! That matters for caustics, where a wrong normal shows as a wrong pattern.
//!
//! This is the `f64` version. The shader has the same functions in `f32`, and a test compares
//! them.

use glam::{DVec2, DVec3, Vec3, Vec4};

use super::level::Level;

/// Number of waves that [`Shape::Water`] adds up.
pub const WAVES: usize = 12;

/// A piece of the outline of a turned solid, in the plane of the distance from the axis and the
/// height `y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Piece {
    /// Between two heights, with `radius² = a + b y + c y²`. This covers cylinders, cones,
    /// spheres, ellipsoids, paraboloids and hyperboloids exactly.
    Side {
        /// Lower end.
        low: f32,
        /// Upper end.
        high: f32,
        /// Coefficients of the squared radius.
        square: [f32; 3],
        /// Whether the glass is on the axis side of this piece, not outside of it.
        outer: bool,
    },
    /// Flat ring at one height, between two radii.
    Flat {
        /// Height.
        at: f32,
        /// Inner radius.
        from: f32,
        /// Outer radius.
        to: f32,
        /// Whether the outside is above it.
        up: bool,
    },
}

/// One wave on [`Shape::Water`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Wave {
    /// Wave numbers along `x` and `z`.
    pub number: [f32; 2],
    /// Height of the crest.
    pub height: f32,
    /// Phase.
    pub phase: f32,
}

/// The shape of a thing, around its own centre.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// Ball with a radius.
    Ball(f32),
    /// What is on the inner side of every plane: `(normal, distance)`. Blocks, prisms and gems.
    Cut(Vec<Vec4>),
    /// Solid turned around `y`. The pieces must close the outline.
    Turned(Vec<Piece>),
    /// Block of water with waves on top: half its size, and the waves.
    Water {
        /// Half the size of the block at rest.
        half: Vec3,
        /// Waves on the upper side.
        waves: [Wave; WAVES],
    },
    /// Flat sheet facing `z`, half as wide and high as this says.
    Sheet([f32; 2]),
    /// Flat disc facing `z`, with an outer and an inner radius.
    Disc(f32, f32),
    /// Ball covered in flat tiles: radius, and the number of rows from pole to pole.
    Tiled(f32, u32),
    /// Where the numbers on a grid are below zero. They are on the GPU
    /// ([`super::Tracer::set_levels`]), so nothing on the processor can meet this shape or be in it.
    Level(Level),
}

/// Where a ray crosses a surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crossing {
    /// Distance along the ray.
    pub at: f64,
    /// Unit normal, pointing out of the solid.
    pub normal: DVec3,
}

impl Shape {
    /// Block with half its size along each axis.
    pub fn block(half: Vec3) -> Self {
        Self::Cut(vec![
            Vec4::new(1.0, 0.0, 0.0, half.x),
            Vec4::new(-1.0, 0.0, 0.0, half.x),
            Vec4::new(0.0, 1.0, 0.0, half.y),
            Vec4::new(0.0, -1.0, 0.0, half.y),
            Vec4::new(0.0, 0.0, 1.0, half.z),
            Vec4::new(0.0, 0.0, -1.0, half.z),
        ])
    }

    /// Half the size of a [`Shape::block`], or `None` for other shapes.
    pub fn half_block(&self) -> Option<Vec3> {
        let Self::Cut(planes) = self else {
            return None;
        };
        let half = Vec3::new(planes.first()?.w, planes.get(2)?.w, planes.get(4)?.w);
        (*self == Self::block(half)).then_some(half)
    }

    /// Standing bar with `sides` equal sides, `radius` from its axis to its edges. Three sides
    /// make a prism.
    pub fn bar(sides: u32, radius: f32, half_height: f32) -> Self {
        let inner = radius * libm::cosf(std::f32::consts::PI / sides as f32);
        let mut planes = vec![
            Vec4::new(0.0, 1.0, 0.0, half_height),
            Vec4::new(0.0, -1.0, 0.0, half_height),
        ];
        planes.extend((0..sides).map(|side| {
            let (sin, cos) = libm::sincosf(std::f32::consts::TAU * side as f32 / sides as f32);
            Vec4::new(sin, 0.0, cos, inner)
        }));
        Self::Cut(planes)
    }

    /// Round brilliant, the cut of most diamonds, with its table up. The angles are those that
    /// Tolkowsky worked out in 1919: 34.5° for the crown and 40.75° for the pavilion.
    pub fn brilliant(radius: f32) -> Self {
        let r = f64::from(radius);
        let around = |angle: f64, distance: f64, height: f64| {
            let (sin, cos) = libm::sincos(angle.to_radians());
            DVec3::new(distance * sin, height, distance * cos)
        };
        let (crown, pavilion) = (
            libm::tan(34.5_f64.to_radians()),
            libm::tan(40.75_f64.to_radians()),
        );
        let step = 22.5_f64;
        let narrow = libm::cos(step.to_radians());
        let girdle = 0.02 * r;
        let table = 0.55 * r;
        // On the plane of a crown or pavilion main facet, at a distance halfway between two.
        let on_crown = |distance: f64| girdle + (r - distance * narrow) * crown;
        let on_pavilion = |distance: f64| -girdle - (r - distance * narrow) * pavilion;
        let star = 0.5 * (table * narrow + r);
        let tail = 0.22 * r;
        let table_height = girdle + (r - table) * crown;
        let mut planes = vec![Vec4::new(0.0, 1.0, 0.0, table_height as f32)];
        let mut through = |a: DVec3, b: DVec3, c: DVec3| {
            let normal = (b - a).cross(c - a).normalize();
            let normal = if normal.dot(a) < 0.0 { -normal } else { normal };
            planes.push(normal.as_vec3().extend(normal.dot(a) as f32));
        };
        for eighth in 0..8 {
            let at = 45.0 * f64::from(eighth);
            for (side, distance) in [(1.0, 0.0), (-1.0, 0.0)] {
                let edge = at + side * step;
                let middle = at + side * 0.5 * step;
                // The upper and lower halves, which meet the girdle.
                through(
                    around(at, r, girdle),
                    around(edge, r, girdle),
                    around(edge, star, on_crown(star)),
                );
                through(
                    around(at, r, -girdle),
                    around(edge, r, -girdle),
                    around(edge, tail, on_pavilion(tail)),
                );
                // The girdle.
                through(
                    around(at, r, girdle),
                    around(edge, r, girdle),
                    around(middle, r * libm::cos((0.5 * step).to_radians()), distance),
                );
            }
            // Star, kite and pavilion main.
            through(
                around(at, table, table_height),
                around(at + 45.0, table, table_height),
                around(at + step, star, on_crown(star)),
            );
            through(
                around(at, table, table_height),
                around(at + step, star, on_crown(star)),
                around(at - step, star, on_crown(star)),
            );
            through(
                around(at, r, -girdle),
                around(at + step, tail, on_pavilion(tail)),
                around(at - step, tail, on_pavilion(tail)),
            );
        }
        Self::Cut(planes)
    }

    /// Standing cylinder.
    pub fn cylinder(radius: f32, half_height: f32) -> Self {
        Self::Turned(vec![
            Piece::Flat {
                at: -half_height,
                from: 0.0,
                to: radius,
                up: false,
            },
            Piece::Side {
                low: -half_height,
                high: half_height,
                square: [radius * radius, 0.0, 0.0],
                outer: true,
            },
            Piece::Flat {
                at: half_height,
                from: 0.0,
                to: radius,
                up: true,
            },
        ])
    }

    /// Standing pipe, or a flat ring if it is low.
    pub fn pipe(outer: f32, inner: f32, half_height: f32) -> Self {
        let side = |radius: f32, outer| Piece::Side {
            low: -half_height,
            high: half_height,
            square: [radius * radius, 0.0, 0.0],
            outer,
        };
        let end = |at, up| Piece::Flat {
            at,
            from: inner,
            to: outer,
            up,
        };
        Self::Turned(vec![
            side(outer, true),
            side(inner, false),
            end(half_height, true),
            end(-half_height, false),
        ])
    }

    /// Lens with its axis along `y`. `lower` and `upper` are the radii of the spheres that bound
    /// it, positive where the lens bulges and negative where it is hollow. `middle` is its
    /// thickness on the axis.
    pub fn lens(radius: f32, lower: f32, upper: f32, middle: f32) -> Self {
        let mut pieces = Vec::new();
        // A sphere through (0, tip) with its centre on the axis: r² = R² - (y - c)².
        let mut face = |curve: f32, side: f32| {
            let tip = side * 0.5 * middle;
            let sag = curve.abs() - libm::sqrtf(curve * curve - radius * radius);
            let rim = tip - side * sag * curve.signum();
            let centre = tip - side * curve;
            // A little past the tip, where the squared radius is negative, so that a ray along
            // the axis can't slip through.
            let past = tip + 0.01 * (tip - rim);
            pieces.push(Piece::Side {
                low: past.min(rim),
                high: past.max(rim),
                square: [curve * curve - centre * centre, 2.0 * centre, -1.0],
                outer: curve > 0.0,
            });
            rim
        };
        let low = face(lower, -1.0);
        let high = face(upper, 1.0);
        pieces.push(Piece::Side {
            low,
            high,
            square: [radius * radius, 0.0, 0.0],
            outer: true,
        });
        Self::Turned(pieces)
    }

    /// Wine glass, `height` tall, around the middle of its height. [`Shape::wine`] fills it.
    pub fn wine_glass(height: f32) -> Self {
        let h = height;
        let [outer, inner] = bowl(h);
        let foot = 0.17 * h;
        let stem = 0.02 * h;
        // The foot is a thin plate that rises to the stem as a hyperboloid, whose waist is the stem.
        let plate = 0.006 * h;
        let waist = 0.06 * h;
        let steep = (foot * foot - stem * stem) / ((waist - plate) * (waist - plate));
        let curve = |a: f32, b: f32| [a + b * waist * waist, -2.0 * b * waist, b];
        Self::Turned(lower(
            0.5 * h,
            vec![
                Piece::Flat {
                    at: 0.0,
                    from: 0.0,
                    to: foot,
                    up: false,
                },
                Piece::Side {
                    low: 0.0,
                    high: plate,
                    square: [foot * foot, 0.0, 0.0],
                    outer: true,
                },
                Piece::Side {
                    low: plate,
                    high: waist,
                    square: curve(stem * stem, steep),
                    outer: true,
                },
                Piece::Side {
                    low: waist,
                    high: outer.meets(stem),
                    square: [stem * stem, 0.0, 0.0],
                    outer: true,
                },
                Piece::Side {
                    low: outer.meets(stem),
                    high: h,
                    square: outer.square(),
                    outer: true,
                },
                Piece::Flat {
                    at: h,
                    from: inner.radius(h),
                    to: outer.radius(h),
                    up: true,
                },
                Piece::Side {
                    low: inner.bottom(),
                    high: h,
                    square: inner.square(),
                    outer: false,
                },
            ],
        ))
    }

    /// The wine in [`Shape::wine_glass`], up to a part of its height. It reaches a little into
    /// the glass, so there is no gap between them: where the two overlap, the glass counts.
    pub fn wine(height: f32, level: f32) -> Self {
        let [_, inner] = bowl(height);
        let inside = Ellipse {
            wide: inner.wide * 1.008,
            tall: inner.tall * 1.008,
            ..inner
        };
        let top = level * height;
        Self::Turned(lower(
            0.5 * height,
            vec![
                Piece::Side {
                    low: inside.bottom(),
                    high: top,
                    square: inside.square(),
                    outer: true,
                },
                Piece::Flat {
                    at: top,
                    from: 0.0,
                    to: inside.radius(top),
                    up: true,
                },
            ],
        ))
    }

    /// Waves on water that is `depth` deep, at a time in seconds. Their directions are spread
    /// around `x`, their lengths go from `longest` down, and each moves at the speed that gravity
    /// gives it: `ω² = g k tanh(k depth)`.
    pub fn waves(longest: f32, steepness: f32, depth: f32, time: f32) -> [Wave; WAVES] {
        std::array::from_fn(|index| {
            let i = index as f32;
            // The golden angle spreads the directions without a pattern.
            let angle = 2.399_963 * i;
            let length = longest * libm::powf(0.82, i);
            let k = std::f32::consts::TAU / length;
            let speed = libm::sqrtf(9.81 * k * libm::tanhf(k * depth));
            Wave {
                number: [k * libm::cosf(angle), k * libm::sinf(angle)],
                height: steepness / k * libm::powf(0.92, i),
                phase: 1.7 * i * i - speed * time,
            }
        })
    }

    /// The same shape, this many times as large.
    pub fn scaled(&self, by: f32) -> Self {
        match self {
            Self::Ball(radius) => Self::Ball(radius * by),
            Self::Tiled(radius, rows) => Self::Tiled(radius * by, *rows),
            Self::Level(level) => Self::Level(Level {
                half: level.half * by,
                ..*level
            }),
            Self::Disc(outer, inner) => Self::Disc(outer * by, inner * by),
            Self::Sheet(half) => Self::Sheet(half.map(|half| half * by)),
            Self::Cut(planes) => Self::Cut(
                planes
                    .iter()
                    .map(|plane| plane.truncate().extend(plane.w * by))
                    .collect(),
            ),
            Self::Turned(pieces) => Self::Turned(
                pieces
                    .iter()
                    .map(|piece| match *piece {
                        Piece::Side {
                            low,
                            high,
                            square: [a, b, c],
                            outer,
                        } => Piece::Side {
                            low: low * by,
                            high: high * by,
                            square: [a * by * by, b * by, c],
                            outer,
                        },
                        Piece::Flat { at, from, to, up } => Piece::Flat {
                            at: at * by,
                            from: from * by,
                            to: to * by,
                            up,
                        },
                    })
                    .collect(),
            ),
            Self::Water { half, waves } => Self::Water {
                half: *half * by,
                waves: waves.map(|wave| Wave {
                    number: wave.number.map(|number| number / by),
                    height: wave.height * by,
                    phase: wave.phase,
                }),
            },
        }
    }

    /// Whether the shape encloses a volume that light can be in.
    pub fn is_solid(&self) -> bool {
        !matches!(self, Self::Sheet(_) | Self::Disc(..))
    }

    /// Radius of a ball around the centre that holds the whole shape.
    pub fn reach(&self) -> f32 {
        match self {
            Self::Ball(radius) | Self::Tiled(radius, _) => *radius,
            Self::Disc(radius, _) => *radius,
            Self::Sheet([x, y]) => libm::hypotf(*x, *y),
            Self::Water { half, waves } => {
                let top = waves.iter().map(|wave| wave.height).sum::<f32>();
                (*half + Vec3::new(0.0, top, 0.0)).length()
            }
            Self::Turned(pieces) => pieces
                .iter()
                .map(|piece| match *piece {
                    Piece::Flat { at, to, .. } => libm::hypotf(at, to),
                    Piece::Side {
                        low, high, square, ..
                    } => (0..=16)
                        .map(|i| {
                            let y = low + (high - low) * i as f32 / 16.0;
                            let r2 = square[0] + y * (square[1] + y * square[2]);
                            // A little more, because the widest place may be between two steps.
                            1.005 * libm::sqrtf(r2.max(0.0) + y * y)
                        })
                        .fold(0.0, f32::max),
                })
                .fold(0.0, f32::max),
            Self::Cut(planes) => corners(planes).into_iter().fold(0.0, f32::max),
            Self::Level(level) => level.half.length(),
        }
    }

    /// Whether a point is inside. Flat things have no inside.
    pub fn contains(&self, point: DVec3) -> bool {
        match self {
            Self::Ball(radius) | Self::Tiled(radius, _) => {
                point.length_squared() < f64::from(*radius) * f64::from(*radius)
            }
            Self::Cut(planes) => planes
                .iter()
                .all(|plane| plane.truncate().as_dvec3().dot(point) < f64::from(plane.w)),
            Self::Turned(pieces) => {
                let square = point.x * point.x + point.z * point.z;
                let around = pieces.iter().filter(|piece| match piece {
                    Piece::Side {
                        low,
                        high,
                        square: [a, b, c],
                        ..
                    } => {
                        let y = point.y;
                        let bound = f64::from(*a) + y * (f64::from(*b) + y * f64::from(*c));
                        f64::from(*low) <= y && y < f64::from(*high) && bound > square
                    }
                    Piece::Flat { .. } => false,
                });
                around.count() % 2 == 1
            }
            Self::Water { half, waves } => {
                let half = half.as_dvec3();
                point.x.abs() < half.x
                    && point.z.abs() < half.z
                    && point.y > -half.y
                    && point.y < half.y + swell(waves, point).0
            }
            Self::Sheet(_) | Self::Disc(..) | Self::Level(_) => false,
        }
    }

    /// First place where a ray leaves the solid, for a ray that starts `inside` it, or enters
    /// it, for one that doesn't. `along` is a unit vector.
    pub fn cross(&self, from: DVec3, along: DVec3, inside: bool) -> Option<Crossing> {
        match self {
            Self::Ball(radius) => cross_ball(f64::from(*radius), from, along, inside),
            Self::Tiled(radius, rows) => {
                let hit = cross_ball(f64::from(*radius), from, along, inside)?;
                Some(Crossing {
                    normal: tile(hit.normal, *rows),
                    ..hit
                })
            }
            Self::Cut(planes) => cross_planes(
                planes
                    .iter()
                    .map(|plane| (plane.truncate().as_dvec3(), f64::from(plane.w))),
                from,
                along,
                inside,
            ),
            Self::Turned(pieces) => cross_turned(pieces, from, along, inside),
            Self::Water { half, waves } => cross_water(half.as_dvec3(), waves, from, along, inside),
            Self::Sheet([x, y]) => cross_flat(from, along, |at| {
                at.x.abs() <= f64::from(*x) && at.y.abs() <= f64::from(*y)
            }),
            Self::Disc(outer, inner) => cross_flat(from, along, |at| {
                (f64::from(*inner)..=f64::from(*outer)).contains(&at.length())
            }),
            Self::Level(_) => None,
        }
    }
}

/// Move an outline down.
fn lower(by: f32, mut pieces: Vec<Piece>) -> Vec<Piece> {
    for piece in &mut pieces {
        match piece {
            Piece::Flat { at, .. } => *at -= by,
            Piece::Side {
                low,
                high,
                square: [a, b, c],
                ..
            } => {
                *low -= by;
                *high -= by;
                *a += by * (*b + by * *c);
                *b += 2.0 * by * *c;
            }
        }
    }
    pieces
}

/// An ellipse around the axis, `centre` above the ground.
#[derive(Clone, Copy)]
struct Ellipse {
    centre: f32,
    wide: f32,
    tall: f32,
}

impl Ellipse {
    fn square(&self) -> [f32; 3] {
        let ratio = self.wide * self.wide / (self.tall * self.tall);
        [
            self.wide * self.wide - ratio * self.centre * self.centre,
            2.0 * ratio * self.centre,
            -ratio,
        ]
    }

    fn radius(&self, y: f32) -> f32 {
        let up = (y - self.centre) / self.tall;
        self.wide * libm::sqrtf((1.0 - up * up).max(0.0))
    }

    /// A little below the lowest point, where the squared radius is negative, so that a ray
    /// along the axis can't slip through.
    fn bottom(&self) -> f32 {
        self.centre - 1.001 * self.tall
    }

    /// Height below the centre at which it is this wide.
    fn meets(&self, radius: f32) -> f32 {
        let across = radius / self.wide;
        self.centre - self.tall * libm::sqrtf(1.0 - across * across)
    }
}

/// Outside and inside of the bowl of a wine glass.
fn bowl(height: f32) -> [Ellipse; 2] {
    let wall = 0.008 * height;
    let outer = Ellipse {
        centre: 0.69 * height,
        wide: 0.21 * height,
        tall: 0.36 * height,
    };
    let inner = Ellipse {
        centre: outer.centre,
        wide: outer.wide - wall,
        tall: outer.tall - 2.0 * wall,
    };
    [outer, inner]
}

/// Distances of the corners of a solid between planes.
fn corners(planes: &[Vec4]) -> Vec<f32> {
    let mut found = Vec::new();
    for (i, a) in planes.iter().enumerate() {
        for (j, b) in planes.iter().enumerate().skip(i + 1) {
            for c in planes.iter().skip(j + 1) {
                let [na, nb, nc] = [a, b, c].map(|plane| plane.truncate().as_dvec3());
                let volume = na.dot(nb.cross(nc));
                if volume.abs() < 1e-6 {
                    continue;
                }
                let corner = (f64::from(a.w) * nb.cross(nc)
                    + f64::from(b.w) * nc.cross(na)
                    + f64::from(c.w) * na.cross(nb))
                    / volume;
                let holds = planes.iter().all(|plane| {
                    let past = plane.truncate().as_dvec3().dot(corner) - f64::from(plane.w);
                    past < 1e-4 * (1.0 + corner.length())
                });
                if holds {
                    found.push(corner.length() as f32);
                }
            }
        }
    }
    found
}

fn cross_ball(radius: f64, from: DVec3, along: DVec3, inside: bool) -> Option<Crossing> {
    let middle = -from.dot(along);
    // The distance of the ray from the centre, which keeps its precision far away.
    let nearest = from + middle * along;
    let square = radius * radius - nearest.length_squared();
    if square < 0.0 && !inside {
        return None;
    }
    let half = square.max(0.0).sqrt();
    let at = if inside { middle + half } else { middle - half };
    if at < 0.0 && !inside {
        return None;
    }
    let at = at.max(0.0);
    Some(Crossing {
        at,
        normal: (from + at * along).normalize(),
    })
}

fn cross_planes(
    planes: impl Iterator<Item = (DVec3, f64)>,
    from: DVec3,
    along: DVec3,
    inside: bool,
) -> Option<Crossing> {
    let mut enter = (f64::NEG_INFINITY, DVec3::ZERO);
    let mut leave = (f64::INFINITY, DVec3::ZERO);
    for (normal, distance) in planes {
        let speed = normal.dot(along);
        let room = distance - normal.dot(from);
        if speed > 0.0 {
            let at = room / speed;
            if at < leave.0 {
                leave = (at, normal);
            }
        } else if speed < 0.0 {
            let at = room / speed;
            if at > enter.0 {
                enter = (at, normal);
            }
        } else if room < 0.0 && !inside {
            return None;
        }
    }
    let (at, normal) = if inside {
        (leave.0.max(0.0), leave.1)
    } else if enter.0 < leave.0 && enter.0 >= 0.0 {
        enter
    } else {
        return None;
    };
    at.is_finite().then_some(Crossing { at, normal })
}

fn cross_turned(pieces: &[Piece], from: DVec3, along: DVec3, inside: bool) -> Option<Crossing> {
    let mut best: Option<Crossing> = None;
    let mut offer = |at: f64, normal: DVec3| {
        let leaves = normal.dot(along) > 0.0;
        if leaves == inside && at > -1e-9 && best.is_none_or(|best| at < best.at) {
            best = Some(Crossing {
                at: at.max(0.0),
                normal,
            });
        }
    };
    for piece in pieces {
        match *piece {
            Piece::Flat {
                at: height,
                from: inner,
                to: outer,
                up,
            } => {
                if along.y != 0.0 {
                    let at = (f64::from(height) - from.y) / along.y;
                    let place = from + at * along;
                    let distance = libm::hypot(place.x, place.z);
                    if (f64::from(inner)..=f64::from(outer)).contains(&distance) {
                        offer(at, if up { DVec3::Y } else { DVec3::NEG_Y });
                    }
                }
            }
            Piece::Side {
                low,
                high,
                square,
                outer,
            } => {
                let [a, b, c] = square.map(f64::from);
                // x² + z² - a - b y - c y² = 0 along the ray.
                let second = along.x * along.x + along.z * along.z - c * along.y * along.y;
                let first = from.x * along.x + from.z * along.z - along.y * (0.5 * b + c * from.y);
                let zeroth = from.x * from.x + from.z * from.z - a - from.y * (b + c * from.y);
                for at in roots(second, first, zeroth) {
                    let place = from + at * along;
                    if place.y < f64::from(low) || place.y > f64::from(high) {
                        continue;
                    }
                    let normal =
                        DVec3::new(place.x, -0.5 * b - c * place.y, place.z).normalize_or_zero();
                    offer(at, if outer { normal } else { -normal });
                }
            }
        }
    }
    best
}

/// Real roots of `a t² + 2 b t + c`.
fn roots(a: f64, b: f64, c: f64) -> impl Iterator<Item = f64> {
    let square = b * b - a * c;
    let q = -(b + square.max(0.0).sqrt().copysign(b));
    let found = if square < 0.0 {
        [f64::NAN; 2]
    } else {
        [q / a, c / q]
    };
    found.into_iter().filter(|root| root.is_finite())
}

/// Height of the waves above the level of the water at rest, and its slopes along `x` and `z`.
fn swell(waves: &[Wave], at: DVec3) -> (f64, DVec2) {
    let mut height = 0.0;
    let mut slope = DVec2::ZERO;
    for wave in waves {
        let number = DVec2::new(f64::from(wave.number[0]), f64::from(wave.number[1]));
        let (sin, cos) = libm::sincos(number.dot(DVec2::new(at.x, at.z)) + f64::from(wave.phase));
        height += f64::from(wave.height) * sin;
        slope += f64::from(wave.height) * cos * number;
    }
    (height, slope)
}

fn cross_water(
    half: DVec3,
    waves: &[Wave],
    from: DVec3,
    along: DVec3,
    inside: bool,
) -> Option<Crossing> {
    let crest: f64 = waves.iter().map(|wave| f64::from(wave.height)).sum();
    let steepest: f64 = waves
        .iter()
        .map(|wave| {
            f64::from(wave.height) * libm::hypot(wave.number[0].into(), wave.number[1].into())
        })
        .sum();
    // The block up to the highest crest holds the water. Its lid isn't a surface.
    let walls = [
        (DVec3::X, half.x),
        (DVec3::NEG_X, half.x),
        (DVec3::Z, half.z),
        (DVec3::NEG_Z, half.z),
        (DVec3::NEG_Y, half.y),
        (DVec3::Y, half.y + crest),
    ];
    let holds = walls
        .iter()
        .all(|(normal, distance)| normal.dot(from) < distance + 1e-9);
    let start = if holds {
        Crossing {
            at: 0.0,
            normal: DVec3::ZERO,
        }
    } else {
        cross_planes(walls.into_iter(), from, along, false)?
    };
    let end = cross_planes(walls.into_iter(), from + start.at * along, along, true)?;
    let end_at = start.at + end.at;
    let above = |at: f64| {
        let place = from + at * along;
        place.y - half.y - swell(waves, place).0
    };
    let first = above(start.at);
    if !inside && !holds && first < 0.0 && start.normal != DVec3::Y {
        return Some(start);
    }
    // Step by what the steepest slope allows, so no crossing is missed, then close in on it.
    let speed = along.y.abs() + steepest * libm::hypot(along.x, along.z);
    let wanted = if inside { -1.0 } else { 1.0 };
    let shortest = 1e-4 * half.max_element();
    let mut at = start.at;
    let mut before = at;
    // Rounding can put a ray that starts on the surface a little to the wrong side of it.
    let mut clear = false;
    loop {
        let gap = wanted * above(at);
        if gap < 0.0 && clear {
            let (mut low, mut high) = (before, at);
            for _ in 0..50 {
                let middle = 0.5 * (low + high);
                if wanted * above(middle) < 0.0 {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            let at = 0.5 * (low + high);
            let slope = swell(waves, from + at * along).1;
            return Some(Crossing {
                at,
                normal: DVec3::new(-slope.x, 1.0, -slope.y).normalize(),
            });
        }
        if at >= end_at {
            break;
        }
        clear |= gap > 0.0;
        before = at;
        at = (at + (gap / speed).max(shortest)).min(end_at);
    }
    (inside && end.normal != DVec3::Y).then_some(Crossing {
        at: end_at,
        normal: end.normal,
    })
}

fn cross_flat(from: DVec3, along: DVec3, holds: impl Fn(DVec2) -> bool) -> Option<Crossing> {
    let at = -from.z / along.z;
    let place = from + at * along;
    (at > 1e-9 && at.is_finite() && holds(place.truncate())).then_some(Crossing {
        at,
        normal: DVec3::Z,
    })
}

/// Normal of the tile of a [`Shape::Tiled`] at a point of the ball, given by its direction.
fn tile(direction: DVec3, rows: u32) -> DVec3 {
    use std::f64::consts::{PI, TAU};
    let rows = f64::from(rows);
    let polar = libm::acos(direction.y.clamp(-1.0, 1.0));
    let row = (polar / PI * rows).floor().min(rows - 1.0);
    let (sin, cos) = libm::sincos((row + 0.5) / rows * PI);
    let columns = (2.0 * rows * sin).round().max(3.0);
    let around = libm::atan2(direction.z, direction.x);
    let column = ((around / TAU + 0.5) * columns).floor().min(columns - 1.0);
    let (turn_sin, turn_cos) = libm::sincos(((column + 0.5) / columns - 0.5) * TAU);
    DVec3::new(sin * turn_cos, cos, sin * turn_sin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferron_core::Rng;

    fn shapes() -> Vec<(&'static str, Shape)> {
        vec![
            ("ball", Shape::Ball(1.0)),
            ("block", Shape::block(Vec3::new(1.0, 0.5, 0.7))),
            ("prism", Shape::bar(3, 1.0, 0.8)),
            ("brilliant", Shape::brilliant(1.0)),
            ("cylinder", Shape::cylinder(0.6, 0.9)),
            ("pipe", Shape::pipe(0.9, 0.7, 0.3)),
            ("bulging lens", Shape::lens(0.8, 1.5, 1.2, 0.6)),
            ("hollow lens", Shape::lens(0.8, -1.5, -1.2, 0.2)),
            ("wine glass", Shape::wine_glass(1.0)),
            ("wine", Shape::wine(1.0, 0.7)),
            (
                "water",
                Shape::Water {
                    half: Vec3::new(1.0, 0.4, 0.9),
                    waves: Shape::waves(0.8, 0.06, 0.8, 0.3),
                },
            ),
        ]
    }

    /// Walking through a shape from surface to surface must agree with asking whether points
    /// are inside, and must end outside.
    #[test]
    fn crossings_agree_with_the_inside() {
        for (name, shape) in shapes() {
            let reach = f64::from(shape.reach());
            let mut rng = Rng::new(7, 1);
            let mut hits = 0;
            for _ in 0..4000 {
                let mut any = || {
                    DVec3::from_array(std::array::from_fn(|_| {
                        f64::from(rng.next_f32()) * 2.0 - 1.0
                    }))
                };
                let from = any() * 1.6 * reach;
                let along = (any() * reach - from).normalize();
                let mut inside = shape.contains(from);
                let mut place = from;
                let mut walked = 0.0;
                for _ in 0..40 {
                    let Some(hit) = shape.cross(place, along, inside) else {
                        assert!(!inside, "{name}: no way out from {place}");
                        break;
                    };
                    hits += 1;
                    let middle = place + 0.5 * hit.at * along;
                    if hit.at > 1e-3 {
                        assert_eq!(shape.contains(middle), inside, "{name} at {middle}");
                    }
                    assert_eq!(hit.normal.dot(along) > 0.0, inside, "{name}");
                    place += hit.at * along;
                    walked += hit.at;
                    inside = !inside;
                    assert!(place.length() < 1.001 * reach, "{name} reaches {place}");
                }
                assert!(!inside, "{name} stays inside after {walked}");
            }
            assert!(hits > 700, "{name}: only {hits} crossings");
        }
    }

    #[test]
    fn a_larger_shape_is_met_later() {
        let shapes = [
            Shape::Ball(0.3),
            Shape::brilliant(0.4),
            Shape::wine_glass(0.8),
            Shape::lens(0.5, 2.0, 3.0, 0.2),
            Shape::Disc(0.5, 0.1),
            Shape::Water {
                half: Vec3::new(1.0, 0.5, 1.0),
                waves: Shape::waves(0.8, 0.1, 1.0, 0.3),
            },
        ];
        for shape in shapes {
            let large = shape.scaled(2.5);
            assert!((large.reach() / shape.reach() - 2.5).abs() < 1e-4);
            for (x, z) in [(0.11, 0.23), (-0.2, 0.05), (0.31, -0.17)] {
                let from = DVec3::new(x, 2.0, z);
                let along = DVec3::new(0.03, -1.0, 0.02).normalize();
                let small = shape.cross(from, along, false);
                let met = large.cross(from * 2.5, along, false);
                let off = match (small, met) {
                    (None, None) => 0.0,
                    (Some(a), Some(b)) => (2.5 * a.at - b.at)
                        .abs()
                        .max((a.normal - b.normal).length()),
                    _ => f64::INFINITY,
                };
                assert!(off < 1e-5, "{shape:?}: {off}");
            }
        }
    }

    /// The angle between two mains of the brilliant on opposite sides, and the size of the table.
    #[test]
    fn the_brilliant_has_the_right_facets() {
        let Shape::Cut(planes) = Shape::brilliant(1.0) else {
            panic!("a brilliant is cut");
        };
        assert_eq!(planes.len(), 1 + 8 * 9);
        let angle = |plane: &Vec4| libm::acosf(plane.y.abs()).to_degrees();
        let count = |wanted: f32, up: bool| {
            planes
                .iter()
                .filter(|plane| (plane.y > 0.0) == up && (angle(plane) - wanted).abs() < 0.01)
                .count()
        };
        assert_eq!(count(34.5, true), 8);
        assert_eq!(count(40.75, false), 8);
        for (index, a) in planes.iter().enumerate() {
            for b in &planes[index + 1..] {
                assert!(a.truncate().dot(b.truncate()) < 0.99999, "{a} twice");
            }
        }
    }

    /// The focal length of a thin lens is `1 / ((n - 1)(1/R₁ + 1/R₂))`.
    #[test]
    fn a_lens_is_as_thick_as_asked() {
        let lens = Shape::lens(0.5, 2.0, 3.0, 0.2);
        let up = lens
            .cross(DVec3::new(0.0, -2.0, 0.0), DVec3::Y, false)
            .expect("hits the lens");
        assert!((up.at - 1.9).abs() < 1e-6, "{up:?}");
        let through = lens
            .cross(DVec3::new(0.0, -0.1, 0.0), DVec3::Y, true)
            .expect("leaves the lens");
        assert!((through.at - 0.2).abs() < 1e-6, "{through:?}");
    }
}
